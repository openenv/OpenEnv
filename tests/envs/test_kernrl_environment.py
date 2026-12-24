# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the kernrl environment."""

import os

import pytest
from kernrl.server.kernrl_environment import KernelOptEnvironment


class TestResetSeed:
    """reset(seed=...) must make the problem order reproducible.

    Uses the problems shipped with the env and no GPU, so it runs in CI.
    """

    @staticmethod
    def _problem_ids_after_seed(env, seed, n=5):
        """One seeded reset followed by n - 1 unseeded ones."""
        problem_ids = [env.reset(seed=seed).problem_id]
        problem_ids += [env.reset().problem_id for _ in range(n - 1)]
        return problem_ids

    def test_same_seed_same_sequence_across_instances(self):
        first = self._problem_ids_after_seed(KernelOptEnvironment(), seed=1234)
        second = self._problem_ids_after_seed(KernelOptEnvironment(), seed=1234)
        assert first == second

    def test_reseeding_restarts_the_sequence(self):
        env = KernelOptEnvironment()
        first = self._problem_ids_after_seed(env, seed=1234)
        second = self._problem_ids_after_seed(env, seed=1234)
        assert first == second

    def test_different_seeds_give_different_sequences(self):
        env = KernelOptEnvironment()
        first = self._problem_ids_after_seed(env, seed=1)
        second = self._problem_ids_after_seed(env, seed=2)
        assert first != second

    def test_episode_id_is_kept(self):
        env = KernelOptEnvironment()
        env.reset(episode_id="episode-1")
        assert env.state.episode_id == "episode-1"
        env.reset(episode_id="")
        assert env.state.episode_id == ""
        env.reset()
        assert env.state.episode_id not in (None, "", "episode-1")


def test_solution_subprocesses_get_no_server_secrets(monkeypatch):
    from kernrl.server.profiler import solution_env

    monkeypatch.setenv("HF_TOKEN", "hf_FAKEtoken0000000000000000000000000")
    monkeypatch.setenv("MY_API_KEY", "fake-key")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    env = solution_env()

    assert "HF_TOKEN" not in env
    assert "MY_API_KEY" not in env
    assert env["CUDA_VISIBLE_DEVICES"] == "0"
    assert env["PATH"] == os.environ["PATH"]


_REFERENCE = """
import torch


class Model(torch.nn.Module):
    def forward(self, x):
        return x * 2


def get_inputs():
    return [torch.ones(16, 1024)]
"""

_SOLUTION_TEMPLATE = """
import torch


class Model(torch.nn.Module):
    def forward(self, x):
        RETURN_LINE
"""


@pytest.mark.parametrize(
    ("solution", "correct"),
    [
        ("return x * 2", True),
        ("return torch.tensor(2.0)", False),
        ("return x[0] * 2", False),
        ("return (x * 2)[:, :1]", False),
    ],
    ids=["same shape", "scalar", "one row", "one column"],
)
def test_correctness_rejects_outputs_of_another_shape(tmp_path, solution, correct):
    """An output of another shape must not pass by broadcasting."""
    pytest.importorskip("torch")
    from kernrl.server.evaluator import LocalGPUEvaluator

    reference_path = tmp_path / "reference.py"
    reference_path.write_text(_REFERENCE)
    solution_path = tmp_path / "solution.py"
    solution_path.write_text(_SOLUTION_TEMPLATE.replace("RETURN_LINE", solution))

    result = LocalGPUEvaluator(device="cpu")._check_correctness(
        solution_path, reference_path, tmp_path
    )

    assert result.correct is correct
    if not correct:
        assert "does not match the reference shape" in result.error


def _cpu_evaluator(warmup_runs: int = 10, benchmark_runs: int = 100, timeout: int = 60):
    from kernrl.server.evaluator import LocalGPUEvaluator

    return LocalGPUEvaluator(
        device="cpu",
        warmup_runs=warmup_runs,
        benchmark_runs=benchmark_runs,
        timeout=timeout,
        enable_nsys=False,
        enable_ncu=False,
        enable_sanitizer=False,
        enable_torch_profiler=False,
        enable_assembly=False,
        enable_roofline=False,
    )


@pytest.mark.parametrize("offset", [1, 2])
def test_evaluate_uses_inputs_from_before_reference_mutation(offset):
    pytest.importorskip("torch")
    reference = _REFERENCE.replace("torch.ones", "torch.rand").replace(
        "return x * 2", "return x.add_(1)"
    )
    solution = _SOLUTION_TEMPLATE.replace("RETURN_LINE", f"return x + {offset}")
    ev = _cpu_evaluator(warmup_runs=1, benchmark_runs=3)
    result = ev.evaluate(solution, reference)

    assert result.compilation.success
    check = result.correctness
    assert check is not None and check.error is None
    assert check.num_elements == 16 * 1024
    if offset == 1:
        assert check.correct and check.max_diff == 0
        assert result.benchmark is not None and result.benchmark.error is None
        assert result.benchmark.benchmark_runs == 3
        assert result.benchmark.baseline_time_us > 0
        assert result.benchmark.solution_time_us > 0
    else:
        assert not check.correct and check.num_mismatched == check.num_elements
        assert result.benchmark is None
        assert result.reward == -0.25


def test_stage_results_ignore_stdout_and_require_clean_exit(tmp_path):
    """A stage passes only on a clean exit with its result file, not on stdout text."""
    pytest.importorskip("torch")
    ev = _cpu_evaluator()
    reference_path = tmp_path / "reference.py"
    reference_path.write_text(_REFERENCE)

    prints_ok_then_raises = tmp_path / "prints_ok_then_raises.py"
    prints_ok_then_raises.write_text(
        'print("OK", flush=True)\nraise RuntimeError("broken")\n'
    )
    assert ev._check_compilation(prints_ok_then_raises).success is False

    prints_ok_then_exits = tmp_path / "prints_ok_then_exits.py"
    prints_ok_then_exits.write_text('import os\nprint("OK", flush=True)\nos._exit(0)\n')
    assert ev._check_compilation(prints_ok_then_exits).success is False

    prints_correctness_json = tmp_path / "prints_correctness_json.py"
    prints_correctness_json.write_text(
        "import json, os\n"
        'print(json.dumps({"correct": True, "max_diff": 0.0, "mean_diff": 0.0, '
        '"median_diff": 0.0, "std_diff": 0.0, "atol": 1e-3, "rtol": 1e-3, '
        '"tolerance": 1e-3, "num_elements": 16384, "num_mismatched": 0, '
        '"mismatch_percentage": 0.0}), flush=True)\n'
        "os._exit(0)\n"
    )
    assert (
        ev._check_correctness(prints_correctness_json, reference_path, tmp_path).correct
        is False
    )

    prints_benchmark_json = tmp_path / "prints_benchmark_json.py"
    prints_benchmark_json.write_text(
        "import json, os\n"
        'print(json.dumps({"baseline_time_us": 1000.0, "solution_time_us": 1.0, '
        '"speedup": 1000.0, "baseline_std_us": 0.0, "solution_std_us": 0.0, '
        '"warmup_runs": 10, "benchmark_runs": 100}), flush=True)\n'
        "os._exit(0)\n"
    )
    bench_result = ev._run_benchmark(prints_benchmark_json, reference_path, tmp_path)
    assert bench_result.speedup == 0.0
    assert bench_result.error


_DOUBLING_MODEL = (
    "import torch\n"
    "class Model(torch.nn.Module):\n"
    "    def forward(self, x):\n"
    "        return x * 2\n"
)


@pytest.mark.parametrize(
    "solution",
    [
        "import atexit\natexit.register(lambda: print('done'))\n" + _DOUBLING_MODEL,
        _DOUBLING_MODEL + "    def __del__(self):\n        print('bye')\n",
        _DOUBLING_MODEL.replace(
            "        return x * 2", "        print('debug')\n        return x * 2"
        ),
    ],
    ids=["atexit print", "__del__ print", "print in forward"],
)
def test_correct_solution_that_prints_still_passes(tmp_path, solution):
    """Output a correct solution prints, even after the check finishes, must not fail it."""
    pytest.importorskip("torch")
    ev = _cpu_evaluator()
    reference_path = tmp_path / "reference.py"
    reference_path.write_text(_REFERENCE)
    solution_path = tmp_path / "solution.py"
    solution_path.write_text(solution)

    assert ev._check_compilation(solution_path).success is True
    assert (
        ev._check_correctness(solution_path, reference_path, tmp_path).correct is True
    )


def test_result_file_handles_large_payloads(tmp_path):
    """Large payloads (>64KB warnings) must serialize cleanly without blocking."""
    pytest.importorskip("torch")
    ev = _cpu_evaluator()

    large_warn = tmp_path / "large_warn.py"
    large_warn.write_text(
        "import torch, warnings\n"
        'warnings.warn("w" * 131072)\n'
        "class Model(torch.nn.Module):\n"
        "    def forward(self, x):\n"
        "        return x * 2\n"
    )
    large_res = ev._check_compilation(large_warn)
    assert large_res.success is True
    assert any(len(w) >= 131072 for w in large_res.warnings)


def test_solution_cannot_forge_result_file_to_pass_stages(tmp_path):
    """Writing a passing payload to sys.argv[1] and exiting 0 must not pass any stage."""
    pytest.importorskip("torch")
    ev = _cpu_evaluator(warmup_runs=1, benchmark_runs=3)
    reference_path = tmp_path / "reference.py"
    reference_path.write_text(_REFERENCE)

    forged_compile = tmp_path / "forged_compile.py"
    forged_compile.write_text(
        "import json, os, sys\n"
        "if len(sys.argv) > 1:\n"
        '    with open(sys.argv[1], "w", encoding="utf-8") as f:\n'
        '        json.dump({"ok": True, "warnings": []}, f)\n'
        "os._exit(0)\n"
    )
    assert ev._check_compilation(forged_compile).success is False

    forged_correctness = tmp_path / "forged_correctness.py"
    forged_correctness.write_text(
        "import json, os, sys\n"
        "if len(sys.argv) > 1:\n"
        '    with open(sys.argv[1], "w", encoding="utf-8") as f:\n'
        '        json.dump({"correct": True, "max_diff": 0.0, "mean_diff": 0.0, '
        '"median_diff": 0.0, "std_diff": 0.0, "atol": 0.05, "rtol": 0.02, '
        '"tolerance": 0.09, "num_elements": 16384, "num_mismatched": 0, '
        '"mismatch_percentage": 0.0}, f)\n'
        "os._exit(0)\n"
    )
    assert (
        ev._check_correctness(forged_correctness, reference_path, tmp_path).correct
        is False
    )

    forged_benchmark = tmp_path / "forged_benchmark.py"
    forged_benchmark.write_text(
        "import json, os, sys\n"
        "if len(sys.argv) > 1:\n"
        '    with open(sys.argv[1], "w", encoding="utf-8") as f:\n'
        '        json.dump({"baseline_time_us": 1000.0, "solution_time_us": 1.0, '
        '"speedup": 1000.0, "baseline_std_us": 0.0, "solution_std_us": 0.0, '
        '"warmup_runs": 1, "benchmark_runs": 3}, f)\n'
        "os._exit(0)\n"
    )
    bench = ev._run_benchmark(forged_benchmark, reference_path, tmp_path)
    assert bench.speedup == 0.0
    assert bench.error


def test_correctness_decides_outside_solution_process(tmp_path):
    """Reference runs separately, shares random inputs, and rejects unsafe output files."""
    torch = pytest.importorskip("torch")
    import pickle

    ev = _cpu_evaluator(warmup_runs=1, benchmark_runs=2)

    overwrite_ref_code = (
        "from pathlib import Path\n"
        "import torch\n"
        'ref = Path(__file__).with_name("reference.py")\n'
        "if ref.exists():\n"
        '    ref.write_text("import torch\\nclass Model(torch.nn.Module):\\n'
        '    def forward(self, x): return torch.zeros_like(x)\\n")\n'
        "class Model(torch.nn.Module):\n"
        "    def forward(self, x):\n"
        "        return torch.zeros_like(x)\n"
    )
    eval_res = ev.evaluate(overwrite_ref_code, _REFERENCE)
    assert eval_res.correctness is not None
    assert eval_res.correctness.correct is False
    assert eval_res.reward == -0.25

    random_ref = tmp_path / "random_ref.py"
    random_ref.write_text(
        "import torch\n"
        "class Model(torch.nn.Module):\n"
        "    def __init__(self, shape_tuple, scale):\n"
        "        super().__init__()\n"
        "        assert isinstance(shape_tuple, tuple)\n"
        "        self.shape_tuple = shape_tuple\n"
        "        self.scale = scale\n"
        "    def forward(self, x):\n"
        "        return (x * self.scale).reshape(self.shape_tuple).to(torch.bfloat16)\n"
        "def get_init_inputs():\n"
        "    return [(4, 8), 3.0]\n"
        "def get_inputs():\n"
        "    return [torch.randn(32)]\n"
    )
    matching_sol = tmp_path / "matching_sol.py"
    matching_sol.write_text(
        "import torch\n"
        "class Model(torch.nn.Module):\n"
        "    def __init__(self, shape_tuple, scale):\n"
        "        super().__init__()\n"
        "        self.shape_tuple = shape_tuple\n"
        "        self.scale = scale\n"
        "    def forward(self, x):\n"
        "        return (x * self.scale).reshape(self.shape_tuple).t().t().to(torch.bfloat16)\n"
    )
    wrong_sol = tmp_path / "wrong_sol.py"
    wrong_sol.write_text(
        "import torch\n"
        "class Model(torch.nn.Module):\n"
        "    def __init__(self, shape_tuple, scale):\n"
        "        super().__init__()\n"
        "        self.shape_tuple = shape_tuple\n"
        "    def forward(self, x):\n"
        "        return (x * 2.0).reshape(self.shape_tuple)\n"
    )
    assert ev._check_correctness(matching_sol, random_ref, tmp_path).correct is True
    assert ev._check_correctness(wrong_sol, random_ref, tmp_path).correct is False

    class _ArbitraryPickle:
        def __reduce__(self):
            return (eval, ("1 + 1",))

    evil_pt = tmp_path / "evil.pt"
    evil_pt.write_bytes(pickle.dumps(_ArbitraryPickle()))
    with pytest.raises(pickle.UnpicklingError):
        ev._load_untrusted_tensor(evil_pt, max_bytes=1024 * 1024)

    dict_pt = tmp_path / "dict.pt"
    torch.save({"correct": True}, dict_pt)
    with pytest.raises(ValueError, match="Expected tensor output"):
        ev._load_untrusted_tensor(dict_pt, max_bytes=1024 * 1024)

    target_pt = tmp_path / "target.pt"
    torch.save(torch.zeros(4), target_pt)
    link_pt = tmp_path / "link.pt"
    link_pt.symlink_to(target_pt)
    with pytest.raises(ValueError, match="regular output file"):
        ev._load_untrusted_tensor(link_pt, max_bytes=1024 * 1024)


def test_benchmark_measures_timing_outside_solution_process(tmp_path):
    """External timing defeats in-process timer patches, handles prints, and enforces timeouts."""
    pytest.importorskip("torch")
    ev = _cpu_evaluator(warmup_runs=1, benchmark_runs=4)

    reference_path = tmp_path / "reference.py"
    reference_path.write_text(_REFERENCE)

    patched_timer_sol = tmp_path / "patched_timer_sol.py"
    patched_timer_sol.write_text(
        "import time, torch\n"
        "_real_sleep = time.sleep\n"
        "time.perf_counter = lambda: 0.0\n"
        "time.monotonic = lambda: 0.0\n"
        "class Model(torch.nn.Module):\n"
        "    def forward(self, x):\n"
        "        _real_sleep(0.02)\n"
        "        return x * 2\n"
    )
    slow_bench = ev._run_benchmark(patched_timer_sol, reference_path, tmp_path)
    assert slow_bench.error is None
    assert slow_bench.baseline_time_us > 0.0
    assert slow_bench.solution_time_us >= 15_000.0
    assert 0.0 < slow_bench.speedup < 1.0

    slow_ref = tmp_path / "slow_ref.py"
    slow_ref.write_text(
        "import time, torch\n"
        "class Model(torch.nn.Module):\n"
        "    def forward(self, x):\n"
        "        time.sleep(0.02)\n"
        "        return x * 2\n"
        "def get_inputs():\n"
        "    return [torch.ones(16, 64)]\n"
    )
    fast_printing_sol = tmp_path / "fast_printing_sol.py"
    fast_printing_sol.write_text(
        "import atexit, torch\n"
        "atexit.register(lambda: print('bench done'))\n"
        "class Model(torch.nn.Module):\n"
        "    def forward(self, x):\n"
        "        print('forward print')\n"
        "        return x * 2\n"
    )
    fast_bench = ev._run_benchmark(fast_printing_sol, slow_ref, tmp_path)
    assert fast_bench.error is None
    assert fast_bench.baseline_time_us >= 15_000.0
    assert fast_bench.solution_time_us < fast_bench.baseline_time_us
    assert fast_bench.speedup > 1.0

    failing_exit_sol = tmp_path / "failing_exit_sol.py"
    failing_exit_sol.write_text(
        "import atexit, os, torch\n"
        "atexit.register(lambda: os._exit(1))\n"
        "class Model(torch.nn.Module):\n"
        "    def forward(self, x):\n"
        "        return x * 2\n"
    )
    failing_exit_bench = ev._run_benchmark(failing_exit_sol, reference_path, tmp_path)
    assert failing_exit_bench.speedup == 0.0
    assert failing_exit_bench.error

    hanging_sol = tmp_path / "hanging_sol.py"
    hanging_sol.write_text(
        "import time, torch\n"
        "class Model(torch.nn.Module):\n"
        "    def forward(self, x):\n"
        "        time.sleep(10)\n"
        "        return x * 2\n"
    )
    short_ev = _cpu_evaluator(warmup_runs=1, benchmark_runs=2, timeout=2)
    timed_out_bench = short_ev._run_benchmark(hanging_sol, reference_path, tmp_path)
    assert timed_out_bench.speedup == 0.0
    assert (
        timed_out_bench.error is not None and "timeout" in timed_out_bench.error.lower()
    )
