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


def _cpu_evaluator():
    from kernrl.server.evaluator import LocalGPUEvaluator

    return LocalGPUEvaluator(
        device="cpu",
        enable_nsys=False,
        enable_ncu=False,
        enable_sanitizer=False,
        enable_torch_profiler=False,
        enable_assembly=False,
        enable_roofline=False,
    )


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
    assert ev._check_compilation(prints_ok_then_raises, reference_path).success is False

    prints_ok_then_exits = tmp_path / "prints_ok_then_exits.py"
    prints_ok_then_exits.write_text('import os\nprint("OK", flush=True)\nos._exit(0)\n')
    assert ev._check_compilation(prints_ok_then_exits, reference_path).success is False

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

    assert ev._check_compilation(solution_path, reference_path).success is True
    assert (
        ev._check_correctness(solution_path, reference_path, tmp_path).correct is True
    )


def test_result_file_handles_large_payloads(tmp_path):
    """Large payloads (>64KB warnings) must serialize cleanly without blocking."""
    pytest.importorskip("torch")
    ev = _cpu_evaluator()
    reference_path = tmp_path / "reference.py"
    reference_path.write_text(_REFERENCE)

    large_warn = tmp_path / "large_warn.py"
    large_warn.write_text(
        "import torch, warnings\n"
        'warnings.warn("w" * 131072)\n'
        "class Model(torch.nn.Module):\n"
        "    def forward(self, x):\n"
        "        return x * 2\n"
    )
    large_res = ev._check_compilation(large_warn, reference_path)
    assert large_res.success is True
    assert any(len(w) >= 131072 for w in large_res.warnings)


_SWISH_SOLUTION = """
import torch
import torch.nn.functional as F


class Model(torch.nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super().__init__()
        self.matmul = torch.nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return F.silu(self.matmul(x)) * self.scaling_factor
"""


@pytest.mark.parametrize(
    ("old", "new", "compiles", "correct"),
    [
        ("", "", True, True),
        (" * self.scaling_factor", "", True, False),
        ("F.silu", "F.gelu", True, False),
        ("in_features, out_features, scaling_factor):", "in_features):", False, None),
    ],
    ids=["same output", "no scaling", "other activation", "other constructor"],
)
def test_problem_with_constructor_arguments_and_weights(old, new, compiles, correct):
    """The solution gets the reference's constructor arguments and initial weights."""
    pytest.importorskip("torch")
    env = KernelOptEnvironment(levels=[2])
    reference_code = env.reset(problem_id="L2_59_Matmul_Swish_Scaling").reference_code

    result = _cpu_evaluator().evaluate(
        _SWISH_SOLUTION.replace(old, new) if old else _SWISH_SOLUTION, reference_code
    )

    assert result.compilation.success is compiles, result.compilation.error
    assert (result.correctness and result.correctness.correct) is correct


def test_compilation_reports_only_the_solution_warnings(tmp_path):
    """Loading the reference for its constructor arguments adds no warnings."""
    pytest.importorskip("torch")
    reference_path = tmp_path / "reference.py"
    reference_path.write_text(
        'import warnings\nwarnings.warn("reference")\n' + _REFERENCE
    )
    solution_path = tmp_path / "solution.py"
    solution_path.write_text(
        'import warnings\nwarnings.warn("solution")\n' + _DOUBLING_MODEL
    )

    result = _cpu_evaluator()._check_compilation(solution_path, reference_path)

    assert result.success is True
    assert result.warnings == ["solution"]
