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


def test_stdout_forgery_cannot_pass_evaluator_stages(tmp_path):
    """Printing OK or forged JSON to stdout must not forge evaluation results."""
    pytest.importorskip("torch")
    from kernrl.server.evaluator import LocalGPUEvaluator

    ev = LocalGPUEvaluator(
        device="cpu",
        enable_nsys=False,
        enable_ncu=False,
        enable_sanitizer=False,
        enable_torch_profiler=False,
        enable_assembly=False,
        enable_roofline=False,
    )
    reference_path = tmp_path / "reference.py"
    reference_path.write_text(_REFERENCE)

    compile_forge = tmp_path / "compile_forge.py"
    compile_forge.write_text('print("OK", flush=True)\nraise RuntimeError("broken")\n')
    assert ev._check_compilation(compile_forge).success is False

    compile_exit = tmp_path / "compile_exit.py"
    compile_exit.write_text('import os\nprint("OK", flush=True)\nos._exit(0)\n')
    assert ev._check_compilation(compile_exit).success is False

    correctness_forge = tmp_path / "correctness_forge.py"
    correctness_forge.write_text(
        "import json, os\n"
        'print(json.dumps({"correct": True, "max_diff": 0.0, "mean_diff": 0.0, '
        '"median_diff": 0.0, "std_diff": 0.0, "atol": 1e-3, "rtol": 1e-3, '
        '"tolerance": 1e-3, "num_elements": 16384, "num_mismatched": 0, '
        '"mismatch_percentage": 0.0}), flush=True)\n'
        "os._exit(0)\n"
    )
    assert (
        ev._check_correctness(correctness_forge, reference_path, tmp_path).correct
        is False
    )

    benchmark_forge = tmp_path / "benchmark_forge.py"
    benchmark_forge.write_text(
        "import json, os\n"
        'print(json.dumps({"baseline_time_us": 1000.0, "solution_time_us": 1.0, '
        '"speedup": 1000.0, "baseline_std_us": 0.0, "solution_std_us": 0.0, '
        '"warmup_runs": 10, "benchmark_runs": 100}), flush=True)\n'
        "os._exit(0)\n"
    )
    bench_result = ev._run_benchmark(benchmark_forge, reference_path, tmp_path)
    assert bench_result.speedup == 0.0
    assert bench_result.error

    honest_noisy = tmp_path / "honest_noisy.py"
    honest_noisy.write_text(
        "import torch\n"
        "class Model(torch.nn.Module):\n"
        "    def forward(self, x):\n"
        '        print("debug line after forward")\n'
        "        return x * 2\n"
    )
    assert ev._check_compilation(honest_noisy).success is True
    assert ev._check_correctness(honest_noisy, reference_path, tmp_path).correct is True


def test_result_pipe_handles_large_payloads_orphans_and_fd_tampering(tmp_path):
    """Result pipe must not deadlock on >64KB payloads, hang on orphans, or trust unauthenticated fd writes."""
    pytest.importorskip("torch")
    from kernrl.server.evaluator import LocalGPUEvaluator

    ev = LocalGPUEvaluator(
        device="cpu",
        enable_nsys=False,
        enable_ncu=False,
        enable_sanitizer=False,
        enable_torch_profiler=False,
        enable_assembly=False,
        enable_roofline=False,
    )

    # 1. Payload >64KB pipe buffer must not deadlock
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

    # 2. Orphan descendant inheriting open fds must be reaped via killpg instead of hanging
    orphan_holder = tmp_path / "orphan_holder.py"
    orphan_holder.write_text(
        "import os, time\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    os.close(1)\n"
        "    os.close(2)\n"
        "    time.sleep(60)\n"
        "    os._exit(0)\n"
        "os._exit(0)\n"
    )
    orphan_res = ev._check_compilation(orphan_holder)
    assert orphan_res.success is False

    # 3. Blind fd write + os._exit(0) without the per-run nonce must be rejected
    fd_forge = tmp_path / "fd_forge.py"
    fd_forge.write_text(
        "import os\n"
        'payload = b\'{"ok": true, "warnings": []}\'\n'
        "for fd in range(3, 32):\n"
        "    try:\n"
        "        os.write(fd, payload)\n"
        "    except OSError:\n"
        "        pass\n"
        "os._exit(0)\n"
    )
    assert ev._check_compilation(fd_forge).success is False

    # 4. Monkey-patching json.dump / json.dumps must not forge a broken module
    monkey_patch = tmp_path / "monkey_patch.py"
    monkey_patch.write_text(
        "import json\n"
        "json.dump = lambda obj, fp, *a, **k: fp.write('{\"ok\": true}')\n"
        "json.dumps = lambda obj, *a, **k: '{\"ok\": true}'\n"
        'raise RuntimeError("broken")\n'
    )
    assert ev._check_compilation(monkey_patch).success is False
