"""
Local GPU Evaluator for KernelBench

Runs kernels on local GPU with comprehensive profiling:
- Compilation check with error capture
- Correctness check with atol/rtol statistics
- Benchmark with warmup and timing statistics
- NSight Systems profiling (system-level)
- NSight Compute profiling (kernel-level)
- Compute Sanitizer (correctness bugs)
- torch.profiler (PyTorch-level)
- Assembly analysis (PTX/SASS)
- Roofline metrics (arithmetic intensity, theoretical vs achieved)

All feedback is curated to be actionable for LLM agents.
"""

import io
import json
import os
import secrets
import signal
import stat
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .profiler import (
    AssemblyAnalysis,
    GPUProfiler,
    NcuProfile,
    NsysProfile,
    RooflineMetrics,
    SanitizerResult,
    solution_env,
    TorchProfile,
)


def _spawn_in_process_group(cmd, **kwargs):
    """Start a subprocess in its own process group so its descendants can be killed."""
    if os.name == "posix":
        kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, **kwargs)
    pgid = None
    if os.name == "posix":
        try:
            pgid = os.getpgid(proc.pid)
        except OSError:
            pgid = None
    return proc, pgid


def _kill_process_group(proc, pgid):
    """Kill the subprocess and any descendants that outlived the subprocess."""
    if os.name == "posix" and pgid is not None:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except OSError:
            pass
    try:
        proc.kill()
    except OSError:
        pass


def _run_in_process_group(cmd, *, timeout, input_data=None, **kwargs):
    """Run a subprocess with a timeout and kill its whole process group afterwards."""
    proc, pgid = _spawn_in_process_group(cmd, **kwargs)
    try:
        out, _ = proc.communicate(input=input_data, timeout=timeout)
    except BaseException:
        _kill_process_group(proc, pgid)
        proc.communicate()
        raise
    finally:
        _kill_process_group(proc, pgid)
    return proc, out


_SUBPROCESS_HELPERS = r"""
import importlib.util as _importlib_util
import json as _json
import os as _os
import sys as _sys
import traceback as _traceback


def _redirect_stdout():
    ctrl_fd = _os.dup(1)
    _os.dup2(2, 1)
    return _os.fdopen(ctrl_fd, "w", encoding="utf-8", buffering=1)


def _load_module(path, name):
    spec = _importlib_util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    mod = _importlib_util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _detach_cpu(torch_mod, value):
    if isinstance(value, torch_mod.Tensor):
        return value.detach().to("cpu").clone()
    if isinstance(value, tuple):
        return tuple(_detach_cpu(torch_mod, v) for v in value)
    if isinstance(value, list):
        return [_detach_cpu(torch_mod, v) for v in value]
    return value


def _move_to_device(torch_mod, inputs, device):
    return [x.to(device) if isinstance(x, torch_mod.Tensor) else x for x in inputs]


def _save_reference_inputs(torch_mod, ref_mod, inputs_path):
    init_inputs = (
        list(ref_mod.get_init_inputs()) if hasattr(ref_mod, "get_init_inputs") else []
    )
    raw_inputs = (
        list(ref_mod.get_inputs())
        if hasattr(ref_mod, "get_inputs")
        else [torch_mod.randn(16, 1024)]
    )
    # Save inputs before invoking the model so in-place ops cannot skew either side.
    # The reloaded copy is what both reference and solution use, so they see identical
    # values regardless of how the reference module built its original objects.
    torch_mod.save(
        (_detach_cpu(torch_mod, init_inputs), _detach_cpu(torch_mod, raw_inputs)),
        inputs_path,
    )
    return torch_mod.load(inputs_path, map_location="cpu", weights_only=False)
"""

_COMPILE_CHILD_SCRIPT = (
    _SUBPROCESS_HELPERS
    + r"""
import warnings as _warnings

_cfg = _json.loads(_sys.stdin.read())
_ctrl_out = _redirect_stdout()
_captured_warnings = []


def _warn_handler(message, category, filename, lineno, file=None, line=None):
    _captured_warnings.append(str(message))


_warnings.showwarning = _warn_handler

try:
    import torch as _torch  # noqa: F401

    _mod = _load_module(_cfg["solution_path"], "solution")
    assert hasattr(_mod, "Model"), "Missing Model class"
    _model = _mod.Model()
    assert hasattr(_model, "forward"), "Model missing forward method"
    _payload = {"ok": True, "warnings": _captured_warnings}
except Exception as _exc:
    _payload = {"ok": False, "error": f"ERROR: {_exc}\n{_traceback.format_exc()}"}

_ctrl_out.write(_json.dumps(_payload))
_ctrl_out.flush()
"""
)

_COMPILE_SCRIPT = (
    _SUBPROCESS_HELPERS
    + "\n_CHILD_SOURCE = "
    + repr(_COMPILE_CHILD_SCRIPT)
    + r"""

import subprocess as _subprocess

_ctrl_out = _redirect_stdout()
_cfg = _sys.stdin.read()
_child = _subprocess.Popen(
    [_sys.executable, "-c", _CHILD_SOURCE],
    stdin=_subprocess.PIPE,
    stdout=_subprocess.PIPE,
    stderr=_sys.stderr,
    text=True,
)
_out, _ = _child.communicate(input=_cfg)
if _child.returncode == 0 and _out.strip():
    _ctrl_out.write(_out)
else:
    _ctrl_out.write(
        _json.dumps(
            {
                "ok": False,
                "error": "Compilation subprocess exited without reporting a result",
            }
        )
    )
_ctrl_out.flush()
"""
)

_REF_CORRECTNESS_SCRIPT = (
    _SUBPROCESS_HELPERS
    + r"""
import torch as _torch

_cfg = _json.loads(_sys.stdin.read())
_device = _cfg["device"]
_is_cuda = _device.startswith("cuda") and _torch.cuda.is_available()

_ref_mod = _load_module(_cfg["reference_path"], "reference")
_init_inputs, _raw_inputs = _save_reference_inputs(_torch, _ref_mod, _cfg["inputs_path"])

_ref_model = _ref_mod.Model(*_init_inputs).to(_device).eval()
with _torch.no_grad():
    _ref_out = _ref_model(*_move_to_device(_torch, _raw_inputs, _device))
if _is_cuda:
    _torch.cuda.synchronize(_device)

_ref_tensor = (
    _ref_out if isinstance(_ref_out, _torch.Tensor) else _torch.tensor(_ref_out)
)
_torch.save(_detach_cpu(_torch, _ref_tensor), _cfg["ref_out_path"])
"""
)

_SOL_CORRECTNESS_SCRIPT = (
    _SUBPROCESS_HELPERS
    + r"""
import torch as _torch

_cfg = _json.loads(_sys.stdin.read())
_device = _cfg["device"]
_is_cuda = _device.startswith("cuda") and _torch.cuda.is_available()
_cuda_sync = _torch.cuda.synchronize
_no_grad = _torch.no_grad

_init_inputs, _raw_inputs = _torch.load(
    _cfg["inputs_path"], map_location="cpu", weights_only=False
)
_sol_mod = _load_module(_cfg["solution_path"], "solution")
_sol_model = _sol_mod.Model(*_init_inputs).to(_device).eval()
with _no_grad():
    _sol_out = _sol_model(*_move_to_device(_torch, _raw_inputs, _device))
if _is_cuda:
    _cuda_sync(_device)

_sol_tensor = (
    _sol_out if isinstance(_sol_out, _torch.Tensor) else _torch.tensor(_sol_out)
)
_torch.save(_detach_cpu(_torch, _sol_tensor), _cfg["output_path"])
"""
)

_BENCHMARK_CHILD_SCRIPT = (
    _SUBPROCESS_HELPERS
    + r"""
_ctrl_out = _redirect_stdout()
import torch as _torch

_cfg = _json.loads(_sys.stdin.readline())
_device = _cfg["device"]
_is_cuda = _device.startswith("cuda") and _torch.cuda.is_available()
_cuda_sync = _torch.cuda.synchronize
_no_grad = _torch.no_grad


def _sync():
    if _is_cuda:
        _cuda_sync(_device)


if _cfg["mode"] == "reference":
    _mod = _load_module(_cfg["module_path"], "reference")
    _init_inputs, _raw_inputs = _save_reference_inputs(
        _torch, _mod, _cfg["inputs_path"]
    )
else:
    _init_inputs, _raw_inputs = _torch.load(
        _cfg["inputs_path"], map_location="cpu", weights_only=False
    )
    _mod = _load_module(_cfg["module_path"], "solution")

_model = _mod.Model(*_init_inputs).to(_device).eval()
_inputs = _move_to_device(_torch, _raw_inputs, _device)

with _no_grad():
    for _ in range(int(_cfg["warmup_runs"])):
        _model(*_inputs)
_sync()

_ctrl_out.write("READY\n")
_ctrl_out.flush()

while _line := _sys.stdin.readline():
    _parts = _line.strip().split()
    if not _parts or _parts[0] == "QUIT":
        break
    if _parts[0] != "RUN" or len(_parts) != 2:
        _sys.exit(1)
    _count = int(_parts[1])
    with _no_grad():
        for _ in range(_count):
            _model(*_inputs)
    _sync()
    _ctrl_out.write("DONE\n")
    _ctrl_out.flush()
"""
)

_BENCHMARK_WORKER_SCRIPT = (
    _SUBPROCESS_HELPERS
    + "\n_CHILD_SOURCE = "
    + repr(_BENCHMARK_CHILD_SCRIPT)
    + r"""

import subprocess as _subprocess

_ctrl_out = _redirect_stdout()
_cfg = _json.loads(_sys.stdin.readline())
_child_cfg = {
    "mode": _cfg["mode"],
    "module_path": _cfg["module_path"],
    "inputs_path": _cfg["inputs_path"],
    "device": _cfg["device"],
    "warmup_runs": _cfg["warmup_runs"],
}
_child = _subprocess.Popen(
    [_sys.executable, "-c", _CHILD_SOURCE],
    stdin=_subprocess.PIPE,
    stdout=_subprocess.PIPE,
    stderr=_sys.stderr,
    text=True,
)
try:
    _child.stdin.write(_json.dumps(_child_cfg) + "\n")
    _child.stdin.flush()
    if _child.stdout.readline().strip() != "READY":
        raise SystemExit(1)
    _ctrl_out.write(f"READY {_cfg['ready_token']}\n")
    _ctrl_out.flush()
    _clean_quit = False
    while _line := _sys.stdin.readline():
        _parts = _line.strip().split()
        if not _parts:
            continue
        if _parts[0] == "QUIT":
            _clean_quit = True
            break
        if _parts[0] != "RUN" or len(_parts) != 3:
            raise SystemExit(1)
        _child.stdin.write(f"RUN {int(_parts[1])}\n")
        _child.stdin.flush()
        if _child.stdout.readline().strip() != "DONE":
            raise SystemExit(1)
        _ctrl_out.write(f"DONE {_parts[2]}\n")
        _ctrl_out.flush()
    if _clean_quit:
        _child.stdin.write("QUIT\n")
        _child.stdin.flush()
        _child.stdin.close()
        if _child.wait() != 0:
            raise SystemExit(1)
finally:
    if _child.poll() is None:
        try:
            _child.kill()
        except Exception:
            pass
        _child.wait()
"""
)


def _benchmark_batch_sizes(total_runs: int, max_batches: int = 10) -> list[int]:
    """Split benchmark iterations into batches so IPC overhead is amortized."""
    num_batches = min(total_runs, max_batches)
    base, rem = divmod(total_runs, num_batches)
    return [base + (1 if i < rem else 0) for i in range(num_batches)]


def _read_stderr_tail(path: Path, limit: int = 2000) -> str:
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")[:limit]


@dataclass
class CompilationResult:
    """Result of compilation check."""

    success: bool
    error: Optional[str] = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class CorrectnessResult:
    """Result of correctness check."""

    correct: bool
    max_diff: float = 0.0
    mean_diff: float = 0.0
    median_diff: float = 0.0
    std_diff: float = 0.0
    atol: float = 0.05
    rtol: float = 0.02
    tolerance: float = 0.0  # atol + rtol * max_ref
    num_elements: int = 0
    num_mismatched: int = 0
    mismatch_percentage: float = 0.0
    error: Optional[str] = None


@dataclass
class BenchmarkResult:
    """Result of benchmark."""

    baseline_time_us: float = 0.0
    solution_time_us: float = 0.0
    speedup: float = 0.0
    baseline_std_us: float = 0.0
    solution_std_us: float = 0.0
    warmup_runs: int = 10
    benchmark_runs: int = 100
    error: Optional[str] = None


@dataclass
class EvalResult:
    """Complete evaluation result with all profiling data."""

    # Step info
    step: int = 0
    problem_id: str = ""

    # Compilation
    compilation: CompilationResult = field(
        default_factory=lambda: CompilationResult(success=False)
    )

    # Correctness (only if compiled)
    correctness: Optional[CorrectnessResult] = None

    # Benchmark (only if correct)
    benchmark: Optional[BenchmarkResult] = None

    # Profiling - all enabled by default
    nsys: Optional[NsysProfile] = None
    ncu: Optional[NcuProfile] = None
    sanitizer: Optional[SanitizerResult] = None
    torch_profile: Optional[TorchProfile] = None
    assembly: Optional[AssemblyAnalysis] = None
    roofline: Optional[RooflineMetrics] = None

    # Overall
    reward: float = 0.0

    def to_agent_feedback(self) -> str:
        """Format as actionable feedback string for the agent."""
        lines = [f"{'=' * 60}", f"EVALUATION RESULT - Step {self.step}", f"{'=' * 60}"]

        # Compilation
        lines.append("\n## COMPILATION")
        if self.compilation.success:
            lines.append("Status: PASS")
            if self.compilation.warnings:
                lines.append(f"Warnings ({len(self.compilation.warnings)}):")
                for w in self.compilation.warnings[:2]:
                    lines.append(f"  - {w[:100]}")
        else:
            lines.append("Status: FAIL")
            lines.append(f"Error:\n{self.compilation.error}")
            lines.append(f"\n{'=' * 60}")
            lines.append(f"REWARD: {self.reward:.3f}")
            lines.append(f"{'=' * 60}")
            return "\n".join(lines)

        # Compute Sanitizer (early - shows correctness bugs)
        if self.sanitizer and self.sanitizer.success:
            lines.append("")
            lines.append(self.sanitizer.to_agent_summary())

        # Correctness
        lines.append("\n## CORRECTNESS")
        if self.correctness:
            c = self.correctness
            lines.append(f"Status: {'PASS' if c.correct else 'FAIL'}")
            lines.append(f"  max_diff:    {c.max_diff:.6e}")
            lines.append(f"  mean_diff:   {c.mean_diff:.6e}")
            lines.append(
                f"  tolerance:   {c.tolerance:.6e} (atol={c.atol}, rtol={c.rtol})"
            )
            lines.append(
                f"  mismatched:  {c.num_mismatched:,}/{c.num_elements:,} ({c.mismatch_percentage:.2f}%)"
            )
            if c.error:
                lines.append(f"  Error: {c.error[:200]}")

        # Benchmark
        lines.append("\n## BENCHMARK")
        if self.benchmark:
            b = self.benchmark
            lines.append(
                f"  Baseline: {b.baseline_time_us:>8.2f} +/- {b.baseline_std_us:.2f} us"
            )
            lines.append(
                f"  Solution: {b.solution_time_us:>8.2f} +/- {b.solution_std_us:.2f} us"
            )
            lines.append(
                f"  Speedup:  {b.speedup:.2f}x {'(FASTER)' if b.speedup > 1 else '(SLOWER)'}"
            )
            if b.error:
                lines.append(f"  Error: {b.error[:200]}")
        else:
            lines.append("  Skipped (correctness check failed)")

        # NSight Systems
        if self.nsys and self.nsys.success:
            lines.append("")
            lines.append(self.nsys.to_agent_summary())

        # NSight Compute
        if self.ncu and self.ncu.success:
            lines.append("")
            lines.append(self.ncu.to_agent_summary())

        # Roofline Analysis
        if self.roofline and self.roofline.success:
            lines.append("")
            lines.append(self.roofline.to_agent_summary())

        # torch.profiler
        if self.torch_profile and self.torch_profile.success:
            lines.append("")
            lines.append(self.torch_profile.to_agent_summary())

        # Assembly Analysis
        if self.assembly and self.assembly.success:
            lines.append("")
            lines.append(self.assembly.to_agent_summary())

        # Final reward
        lines.append(f"\n{'=' * 60}")
        lines.append(f"REWARD: {self.reward:.3f}")
        lines.append(f"{'=' * 60}")

        return "\n".join(lines)


class LocalGPUEvaluator:
    """
    Evaluates kernel submissions on local GPU with comprehensive profiling.

    Features:
    - Compilation check with detailed error messages
    - Correctness check with statistical breakdown
    - Benchmark with proper warmup and timing
    - NSight Systems profiling (system-level)
    - NSight Compute profiling (kernel-level)
    - Compute Sanitizer (memory/sync errors)
    - torch.profiler (PyTorch operators)
    - Assembly analysis (PTX/SASS)
    - Roofline metrics (arithmetic intensity)

    All output is formatted to be actionable for LLM agents.
    """

    def __init__(
        self,
        device: str = "cuda:0",
        atol: float = 0.05,
        rtol: float = 0.02,
        warmup_runs: int = 10,
        benchmark_runs: int = 100,
        # Profiling toggles - all enabled by default
        enable_nsys: bool = True,
        enable_ncu: bool = False,  # NCU is slow, opt-in
        enable_sanitizer: bool = True,
        enable_torch_profiler: bool = True,
        enable_assembly: bool = True,
        enable_roofline: bool = True,
        timeout: int = 60,
    ):
        self.device = device
        self.atol = atol
        self.rtol = rtol
        self.warmup_runs = warmup_runs
        self.benchmark_runs = benchmark_runs
        self.timeout = timeout

        # Create profiler with all tools
        self.profiler = GPUProfiler(
            enable_nsys=enable_nsys,
            enable_ncu=enable_ncu,
            enable_sanitizer=enable_sanitizer,
            enable_torch_profiler=enable_torch_profiler,
            enable_assembly=enable_assembly,
            enable_roofline=enable_roofline,
            nsys_timeout=timeout,
            ncu_timeout=timeout * 2,
            sanitizer_timeout=timeout,
        )

    def evaluate(
        self,
        solution_code: str,
        reference_code: str,
        problem_id: str = "",
        step: int = 0,
    ) -> EvalResult:
        """
        Fully evaluate a solution with all profiling.

        Returns EvalResult with all profiling data.
        """
        result = EvalResult(step=step, problem_id=problem_id)

        with tempfile.TemporaryDirectory() as tmpdir_str:
            tmpdir = Path(tmpdir_str)
            solution_path = tmpdir / "solution.py"
            reference_path = tmpdir / "reference.py"

            solution_path.write_text(solution_code)

            # Step 1: Compilation check
            result.compilation = self._check_compilation(solution_path)
            if not result.compilation.success:
                return result

            # Step 2: Compute Sanitizer (early - catches memory bugs)
            if self.profiler.enable_sanitizer:
                profiler_ref_path = tmpdir / "profile_reference.py"
                profiler_ref_path.write_text(reference_code)
                runner_path = self._create_runner_script(
                    solution_path, profiler_ref_path, tmpdir
                )
                result.sanitizer = self.profiler.run_sanitizer(runner_path, tmpdir)

            # Step 3: Correctness check. Write the reference fresh after any
            # earlier stage that ran untrusted code; each stage copies it into
            # a private directory and deletes that copy before running solution.
            reference_path.write_text(reference_code)
            result.correctness = self._check_correctness(
                solution_path, reference_path, tmpdir
            )

            # Step 4: Benchmark (only if correct)
            if result.correctness and result.correctness.correct:
                reference_path.write_text(reference_code)
                result.benchmark = self._run_benchmark(
                    solution_path, reference_path, tmpdir
                )

            # Step 5: All profiling (if compiled)
            if result.compilation.success:
                profiler_ref_path = tmpdir / "profile_reference.py"
                profiler_ref_path.write_text(reference_code)
                runner_path = self._create_runner_script(
                    solution_path, profiler_ref_path, tmpdir
                )

                # NSight Systems
                if self.profiler.enable_nsys:
                    result.nsys = self.profiler.run_nsys(runner_path, tmpdir)

                # NSight Compute
                if self.profiler.enable_ncu:
                    result.ncu = self.profiler.run_ncu(runner_path, tmpdir)

                # torch.profiler
                if self.profiler.enable_torch_profiler:
                    result.torch_profile = self.profiler.run_torch_profiler(
                        solution_path, tmpdir
                    )

                # Assembly analysis
                if self.profiler.enable_assembly:
                    result.assembly = self.profiler.run_assembly_analysis(
                        solution_path, tmpdir
                    )

                # Roofline metrics (needs NCU data)
                if self.profiler.enable_roofline and result.ncu and result.ncu.success:
                    benchmark_time = (
                        result.benchmark.solution_time_us
                        if result.benchmark
                        else 1000.0
                    )
                    result.roofline = self.profiler.compute_roofline(
                        result.ncu, benchmark_time
                    )

        # Calculate reward
        result.reward = self._compute_reward(result)

        return result

    def _create_runner_script(
        self,
        solution_path: Path,
        reference_path: Path,
        tmpdir: Path,
    ) -> Path:
        """Create a runner script for profiling."""
        runner_path = tmpdir / "profile_runner.py"
        runner_path.write_text(f'''
import torch
import importlib.util

def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

ref_mod = load_module("{reference_path}", "reference")
sol_mod = load_module("{solution_path}", "solution")

device = "{self.device}"

if hasattr(ref_mod, "get_init_inputs"):
    init_inputs = ref_mod.get_init_inputs()
else:
    init_inputs = []

model = sol_mod.Model(*init_inputs).to(device).eval()

if hasattr(ref_mod, "get_inputs"):
    inputs = [x.to(device) if isinstance(x, torch.Tensor) else x for x in ref_mod.get_inputs()]
else:
    inputs = [torch.randn(16, 1024, device=device)]

# Warmup
with torch.no_grad():
    for _ in range(5):
        model(*inputs)

torch.cuda.synchronize()

# Profile this
with torch.no_grad():
    for _ in range(10):
        model(*inputs)

torch.cuda.synchronize()
''')
        return runner_path

    def _check_compilation(self, solution_path: Path) -> CompilationResult:
        """Check if solution compiles and has required interface."""
        try:
            with tempfile.TemporaryDirectory() as work_dir_str:
                stderr_path = Path(work_dir_str) / "stderr.log"
                cfg = json.dumps({"solution_path": str(solution_path)})
                with stderr_path.open("wb") as err_file:
                    try:
                        proc, stdout_text = _run_in_process_group(
                            [sys.executable, "-c", _COMPILE_SCRIPT],
                            stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE,
                            stderr=err_file,
                            env=solution_env(),
                            text=True,
                            timeout=30,
                            input_data=cfg,
                        )
                    except subprocess.TimeoutExpired:
                        return CompilationResult(
                            success=False, error="Compilation timeout (30s)"
                        )

                stderr_text = _read_stderr_tail(stderr_path)
                if proc.returncode != 0:
                    return CompilationResult(
                        success=False,
                        error=f"Subprocess exited with code {proc.returncode}: {stderr_text}"[
                            :2000
                        ],
                    )
                if not stdout_text.strip():
                    return CompilationResult(
                        success=False,
                        error=f"Subprocess exited without reporting a result: {stderr_text}"[
                            :2000
                        ],
                    )
                data = json.loads(stdout_text)
                if not isinstance(data, dict):
                    return CompilationResult(
                        success=False,
                        error=f"Invalid evaluator result format: {stderr_text}"[:2000],
                    )
                if data.get("ok") is True:
                    return CompilationResult(
                        success=True, warnings=list(data.get("warnings", []))
                    )
                return CompilationResult(
                    success=False, error=str(data.get("error", ""))[:2000]
                )
        except Exception as e:
            return CompilationResult(success=False, error=str(e))

    @staticmethod
    def _load_untrusted_tensor(path: Path, max_bytes: int) -> Any:
        """Load a tensor dumped by a solution subprocess without arbitrary unpickling."""
        import torch

        flags = os.O_RDONLY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        if hasattr(os, "O_NONBLOCK"):
            flags |= os.O_NONBLOCK
        try:
            fd = os.open(path, flags)
        except OSError as e:
            raise ValueError(
                "Solution subprocess did not write a regular output file"
            ) from e
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(
                    "Solution subprocess did not write a regular output file"
                )
            if info.st_size > max_bytes:
                raise ValueError(
                    f"Solution output file ({info.st_size} bytes) exceeds limit"
                )
            chunks = []
            remaining = max_bytes + 1
            with os.fdopen(fd, "rb", closefd=False) as f:
                while remaining > 0:
                    chunk = f.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    chunks.append(chunk)
                    remaining -= len(chunk)
            data = b"".join(chunks)
            if len(data) > max_bytes:
                raise ValueError("Solution output file exceeds limit")
        finally:
            os.close(fd)

        if zipfile.is_zipfile(io.BytesIO(data)):
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                if sum(info.file_size for info in zf.infolist()) > max_bytes:
                    raise ValueError(
                        "Solution output archive exceeds uncompressed size limit"
                    )
        tensor = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"Expected tensor output, got {type(tensor).__name__}")
        return tensor

    def _compare_outputs(self, ref_out: Any, sol_out: Any) -> CorrectnessResult:
        """Compare reference and solution CPU tensors outside the solution process."""
        ref_f = ref_out.float()
        sol_f = sol_out.float()

        # An output of another shape could broadcast against the reference below.
        if sol_f.shape != ref_f.shape:
            return CorrectnessResult(
                correct=False,
                error=(
                    f"Output shape {tuple(sol_f.shape)} does not match "
                    f"the reference shape {tuple(ref_f.shape)}"
                ),
            )

        diff = (ref_f - sol_f).abs()
        total = diff.numel()
        max_diff = diff.max().item() if total > 0 else 0.0
        mean_diff = diff.mean().item() if total > 0 else 0.0
        median_diff = diff.median().item() if total > 0 else 0.0
        std_diff = diff.std().item() if total > 1 else 0.0

        max_ref = ref_f.abs().max().item() if total > 0 else 0.0
        tolerance = self.atol + self.rtol * max_ref
        threshold = self.atol + self.rtol * ref_f.abs()
        mismatched = (diff > threshold).sum().item() if total > 0 else 0

        return CorrectnessResult(
            correct=bool(max_diff < tolerance),
            max_diff=max_diff,
            mean_diff=mean_diff,
            median_diff=median_diff,
            std_diff=std_diff,
            atol=self.atol,
            rtol=self.rtol,
            tolerance=tolerance,
            num_elements=total,
            num_mismatched=mismatched,
            mismatch_percentage=100.0 * mismatched / total if total > 0 else 0.0,
        )

    def _check_correctness(
        self,
        solution_path: Path,
        reference_path: Path,
        tmpdir: Path,
    ) -> CorrectnessResult:
        """Run reference and solution in separate processes, then compare in parent."""
        import torch

        deadline = time.monotonic() + self.timeout

        try:
            with tempfile.TemporaryDirectory() as sol_dir_str:
                sol_dir = Path(sol_dir_str)
                inputs_path = sol_dir / "inputs.pt"
                sol_out_path = sol_dir / "sol_out.pt"

                # Step 1: Run reference in its own subprocess (never imports solution).
                # The reference file is copied into a private directory and deleted
                # before the solution subprocess starts.
                with tempfile.TemporaryDirectory() as ref_dir_str:
                    ref_dir = Path(ref_dir_str)
                    ref_private_path = ref_dir / "reference.py"
                    ref_private_path.write_text(
                        reference_path.read_text(encoding="utf-8")
                    )
                    ref_out_path = ref_dir / "ref_out.pt"
                    ref_err_path = ref_dir / "ref_stderr.log"
                    ref_cfg = {
                        "reference_path": str(ref_private_path),
                        "device": self.device,
                        "inputs_path": str(inputs_path),
                        "ref_out_path": str(ref_out_path),
                    }
                    with ref_err_path.open("wb") as err_file:
                        ref_proc, _ = _run_in_process_group(
                            [sys.executable, "-c", _REF_CORRECTNESS_SCRIPT],
                            stdin=subprocess.PIPE,
                            stdout=err_file,
                            stderr=err_file,
                            env=solution_env(),
                            timeout=max(0.1, deadline - time.monotonic()),
                            input_data=json.dumps(ref_cfg).encode("utf-8"),
                        )
                    if ref_proc.returncode != 0 or not ref_out_path.is_file():
                        err = _read_stderr_tail(ref_err_path)
                        return CorrectnessResult(
                            correct=False,
                            error=f"Reference subprocess failed (code {ref_proc.returncode}): {err}"[
                                :2000
                            ],
                        )
                    ref_out = torch.load(
                        ref_out_path, map_location="cpu", weights_only=False
                    )

                # Step 2: Run untrusted solution with materialized inputs only.
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return CorrectnessResult(
                        correct=False, error=f"Timeout ({self.timeout}s)"
                    )
                sol_err_path = sol_dir / "sol_stderr.log"
                sol_cfg = {
                    "solution_path": str(solution_path),
                    "device": self.device,
                    "inputs_path": str(inputs_path),
                    "output_path": str(sol_out_path),
                }
                with sol_err_path.open("wb") as err_file:
                    sol_proc, _ = _run_in_process_group(
                        [sys.executable, "-c", _SOL_CORRECTNESS_SCRIPT],
                        stdin=subprocess.PIPE,
                        stdout=err_file,
                        stderr=err_file,
                        env=solution_env(),
                        timeout=remaining,
                        input_data=json.dumps(sol_cfg).encode("utf-8"),
                    )
                if sol_proc.returncode != 0:
                    err = _read_stderr_tail(sol_err_path)
                    return CorrectnessResult(
                        correct=False,
                        error=f"Solution subprocess exited with code {sol_proc.returncode}: {err}"[
                            :2000
                        ],
                    )

                max_bytes = max(64 * 1024 * 1024, ref_out.numel() * 16 + 1024 * 1024)
                sol_out = self._load_untrusted_tensor(sol_out_path, max_bytes=max_bytes)

            # Step 3: Decide correctness in the evaluator process (never imports solution).
            return self._compare_outputs(ref_out, sol_out)

        except subprocess.TimeoutExpired:
            return CorrectnessResult(correct=False, error=f"Timeout ({self.timeout}s)")
        except Exception as e:
            return CorrectnessResult(correct=False, error=str(e))

    def _measure_subprocess(
        self,
        *,
        mode: str,
        module_path: Path,
        inputs_path: Path,
        stderr_path: Path,
        batch_sizes: list[int],
        deadline: float,
    ) -> tuple[Optional[float], Optional[float], Optional[str]]:
        """Run one model in a subprocess and measure batch timings in the parent."""
        ready_token = secrets.token_hex(8)
        cfg = {
            "mode": mode,
            "module_path": str(module_path),
            "inputs_path": str(inputs_path),
            "device": self.device,
            "warmup_runs": self.warmup_runs,
            "ready_token": ready_token,
        }

        timed_out = threading.Event()
        with stderr_path.open("wb") as err_file:
            proc, pgid = _spawn_in_process_group(
                [sys.executable, "-c", _BENCHMARK_WORKER_SCRIPT],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err_file,
                env=solution_env(),
                text=True,
            )

            def _kill_on_timeout() -> None:
                timed_out.set()
                _kill_process_group(proc, pgid)

            timer = threading.Timer(
                max(0.01, deadline - time.monotonic()), _kill_on_timeout
            )
            timer.daemon = True
            timer.start()
            try:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(json.dumps(cfg) + "\n")
                proc.stdin.flush()

                ready_line = proc.stdout.readline().strip()
                if timed_out.is_set():
                    raise TimeoutError("Benchmark timed out")
                if ready_line != f"READY {ready_token}":
                    err = _read_stderr_tail(stderr_path)
                    return (
                        None,
                        None,
                        f"{mode.capitalize()} benchmark failed: {err}"[:2000],
                    )

                total_us = 0.0
                samples: list[float] = []
                for batch_size in batch_sizes:
                    token = secrets.token_hex(8)
                    start = time.perf_counter()
                    proc.stdin.write(f"RUN {batch_size} {token}\n")
                    proc.stdin.flush()
                    done_line = proc.stdout.readline().strip()
                    end = time.perf_counter()
                    if timed_out.is_set():
                        raise TimeoutError("Benchmark timed out")
                    if done_line != f"DONE {token}":
                        err = _read_stderr_tail(stderr_path)
                        return (
                            None,
                            None,
                            f"{mode.capitalize()} benchmark stopped unexpectedly: {err}"[
                                :2000
                            ],
                        )
                    elapsed_us = (end - start) * 1e6
                    total_us += elapsed_us
                    samples.append(elapsed_us / batch_size)

                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                proc.stdin.close()
                proc.wait()
                if timed_out.is_set():
                    raise TimeoutError("Benchmark timed out")
            except BrokenPipeError:
                if timed_out.is_set():
                    raise TimeoutError("Benchmark timed out") from None
                err = _read_stderr_tail(stderr_path)
                return (
                    None,
                    None,
                    f"{mode.capitalize()} benchmark exited unexpectedly: {err}"[:2000],
                )
            finally:
                timer.cancel()
                for pipe in (proc.stdin, proc.stdout):
                    if pipe is not None and not pipe.closed:
                        pipe.close()
                if proc.poll() is None:
                    _kill_process_group(proc, pgid)
                    proc.wait()
                else:
                    _kill_process_group(proc, pgid)

        if proc.returncode != 0:
            err = _read_stderr_tail(stderr_path)
            return (
                None,
                None,
                f"{mode.capitalize()} benchmark exited with code {proc.returncode}: {err}"[
                    :2000
                ],
            )

        mean_us = total_us / sum(batch_sizes)
        std_us = statistics.stdev(samples) if len(samples) > 1 else 0.0
        return mean_us, std_us, None

    def _run_benchmark(
        self,
        solution_path: Path,
        reference_path: Path,
        tmpdir: Path,
    ) -> BenchmarkResult:
        """Run baseline and solution in separate processes with external timing."""
        if self.benchmark_runs <= 0:
            return BenchmarkResult(error="benchmark_runs must be positive")

        deadline = time.monotonic() + self.timeout * 2
        batch_sizes = _benchmark_batch_sizes(self.benchmark_runs)

        try:
            with tempfile.TemporaryDirectory() as bench_dir_str:
                bench_dir = Path(bench_dir_str)
                inputs_path = bench_dir / "inputs.pt"

                # The reference file exists on disk only while the reference
                # measurement runs; it is deleted before solution starts.
                with tempfile.TemporaryDirectory() as ref_dir_str:
                    ref_private_path = Path(ref_dir_str) / "reference.py"
                    ref_private_path.write_text(
                        reference_path.read_text(encoding="utf-8")
                    )
                    ref_mean, ref_std, ref_err = self._measure_subprocess(
                        mode="reference",
                        module_path=ref_private_path,
                        inputs_path=inputs_path,
                        stderr_path=bench_dir / "ref_stderr.log",
                        batch_sizes=batch_sizes,
                        deadline=deadline,
                    )
                if ref_err is not None or ref_mean is None or ref_std is None:
                    return BenchmarkResult(
                        error=ref_err or "Reference benchmark failed"
                    )

                sol_mean, sol_std, sol_err = self._measure_subprocess(
                    mode="solution",
                    module_path=solution_path,
                    inputs_path=inputs_path,
                    stderr_path=bench_dir / "sol_stderr.log",
                    batch_sizes=batch_sizes,
                    deadline=deadline,
                )
                if sol_err is not None or sol_mean is None or sol_std is None:
                    return BenchmarkResult(error=sol_err or "Solution benchmark failed")

                speedup = ref_mean / sol_mean if sol_mean > 0 else 0.0
                return BenchmarkResult(
                    baseline_time_us=ref_mean,
                    solution_time_us=sol_mean,
                    speedup=speedup,
                    baseline_std_us=ref_std,
                    solution_std_us=sol_std,
                    warmup_runs=self.warmup_runs,
                    benchmark_runs=self.benchmark_runs,
                )

        except (TimeoutError, subprocess.TimeoutExpired):
            return BenchmarkResult(error=f"Benchmark timeout ({self.timeout * 2}s)")
        except Exception as e:
            return BenchmarkResult(error=str(e))

    def _compute_reward(self, result: EvalResult) -> float:
        """
        Compute reward from evaluation result.

        Reward structure:
        - Compilation failure: -0.5 (penalty)
        - Correctness failure: -0.25 (penalty)
        - Correct but slower than baseline: small negative (speedup - 1.0) * 0.5
        - Correct and faster: positive reward = min(speedup - 1.0, 2.0)

        Key principle: Only positive reward when speedup > 1.0x baseline.
        Compilation + correctness alone does NOT give positive reward.
        """
        # Compilation failure: penalty
        if not result.compilation.success:
            return -0.5

        # Correctness failure: penalty
        if result.correctness and not result.correctness.correct:
            return -0.25

        # Benchmark available: reward based on speedup
        if result.benchmark and result.benchmark.speedup:
            speedup = result.benchmark.speedup
            if speedup > 1.0:
                # Positive reward only when beating baseline, capped at 2.0
                return min(speedup - 1.0, 2.0)
            else:
                # Small penalty for being slower than baseline
                return (speedup - 1.0) * 0.5

        # Correct but no benchmark (edge case): no reward
        return 0.0
