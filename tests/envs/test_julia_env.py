# SPDX-License-Identifier: BSD-3-Clause

"""Test the JuliaCodeActEnv and JuliaExecutor functionality."""

import os
import shutil
import sys
from pathlib import Path

import pytest

# Add the project root and src to the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "envs"))


# Skip tests if Julia is not installed
julia_available = shutil.which("julia") is not None
julia_skip_reason = "Julia is not installed"


class TestJuliaModelsImport:
    """Test that julia_env models can be imported correctly."""

    def test_import_models(self):
        """Test that models can be imported."""
        from julia_env import JuliaAction, JuliaObservation, JuliaState

        # Verify they are the expected types (Pydantic models)
        assert hasattr(JuliaAction, "model_fields")
        assert hasattr(JuliaObservation, "model_fields")
        assert hasattr(JuliaState, "model_fields")

    def test_julia_action_fields(self):
        """Test JuliaAction fields."""
        from julia_env import JuliaAction

        action = JuliaAction(core_code="println(1)")
        assert action.core_code == "println(1)"
        assert action.test_code is None

        action_with_test = JuliaAction(
            core_code="function add(a, b)\n  return a + b\nend",
            test_code="using Test\n@test add(1, 2) == 3",
        )
        assert action_with_test.core_code == "function add(a, b)\n  return a + b\nend"
        assert action_with_test.test_code == "using Test\n@test add(1, 2) == 3"

    def test_julia_observation_fields(self):
        """Test JuliaObservation default values."""
        from julia_env import JuliaObservation

        obs = JuliaObservation()
        assert obs.stdout == ""
        assert obs.stderr == ""
        assert obs.exit_code == 0
        assert obs.tests_passed == 0
        assert obs.tests_failed == 0
        assert obs.code_compiles is True
        assert obs.done is False
        assert obs.reward is None

    def test_julia_state_fields(self):
        """Test JuliaState fields."""
        from julia_env import JuliaState

        state = JuliaState()
        assert state.episode_id is None
        assert state.step_count == 0
        assert state.last_exit_code == 0
        assert state.last_code_compiles is True
        assert state.total_tests_passed == 0
        assert state.total_tests_failed == 0


class TestJuliaClientImport:
    """Test that julia_env client can be imported correctly."""

    def test_import_client(self):
        """Test that JuliaEnv client can be imported."""
        from julia_env import JuliaEnv

        # Verify it's an EnvClient subclass
        from openenv.core.env_client import EnvClient

        assert issubclass(JuliaEnv, EnvClient)


class TestJuliaExecutorImport:
    """Test that JuliaExecutor can be imported correctly."""

    def test_import_julia_executor(self):
        """Test that JuliaExecutor can be imported from julia_env.server."""
        from julia_env.server.julia_executor import JuliaExecutor

        executor = JuliaExecutor(use_process_pool=False)
        assert hasattr(executor, "run")
        assert hasattr(executor, "enable_process_pool")
        assert hasattr(executor, "shutdown_pool")
        assert hasattr(executor, "get_pool_metrics")


class TestJuliaServerImport:
    """Test that julia_env server can be imported correctly."""

    def test_import_codeact_env(self):
        """Test that JuliaCodeActEnv can be imported."""
        from julia_env.server import JuliaCodeActEnv

        # Verify it's an Environment subclass
        from openenv.core.env_server.interfaces import Environment

        assert issubclass(JuliaCodeActEnv, Environment)

    def test_import_transforms(self):
        """Test that transforms can be imported."""
        from julia_env.server import create_safe_julia_transform

        transform = create_safe_julia_transform()
        assert callable(transform)


def _transform_code(core_code, test_code=""):
    """Run the safety transform on an observation that already earned the full-pass reward."""
    from julia_env import JuliaObservation
    from julia_env.server import create_safe_julia_transform

    obs = JuliaObservation(
        reward=1.5, metadata={"core_code": core_code, "test_code": test_code}
    )
    return create_safe_julia_transform()(obs)


class TestJuliaSafetyTransform:
    """The safety penalty must hit dangerous calls, not names that end in one."""

    @pytest.mark.parametrize(
        ("core_code", "test_code"),
        [
            ("using LinearAlgebra\nunit(v) = v / norm(v)", ""),
            ("using Distributions\nx = rand(Uniform(0, 1))", ""),
            ("using DataFrames\nt(df) = transform(df, :a => ByRow(abs) => :b)", ""),
            ("f(x) = x", "using Test, LinearAlgebra\n@test norm([3.0, 4.0]) == 5.0"),
        ],
        ids=["norm", "Uniform", "transform", "norm_in_test_code"],
    )
    def test_names_ending_in_a_pattern_are_not_penalized(self, core_code, test_code):
        obs = _transform_code(core_code, test_code)

        assert obs.reward == 1.5
        assert "safety_violation" not in obs.metadata

    @pytest.mark.parametrize(
        "core_code",
        [
            "run(`ls`)",
            'rm("data.txt")',
            'Base.rm("data.txt")',
            'x = read("secret.txt", String)',
            'write("out.txt", "x")',
            'ccall(:system, Cint, (Cstring,), "ls")',
            "p = unsafe_load(ptr)",
            "x = Base._unsafe_getindex(IndexLinear(), A, 1)",
            'download("http://example.com/x")',
            "Base.exit(0)",
        ],
        ids=[
            "run",
            "rm",
            "Base.rm",
            "read",
            "write",
            "ccall",
            "unsafe_load",
            "_unsafe_getindex",
            "download",
            "Base.exit",
        ],
    )
    def test_dangerous_calls_are_penalized(self, core_code):
        obs = _transform_code(core_code)

        assert obs.reward == 1.5 - 3.0
        assert "safety_violation" in obs.metadata


def _parse(stdout, stderr=""):
    """Run the test-report parser without starting Julia."""
    from julia_env.server import JuliaCodeActEnv

    env = object.__new__(JuliaCodeActEnv)
    return env._parse_test_results(stdout, stderr)


class TestParseTestResults:
    """Count the tests Julia reported, from its own output (Julia 1.11)."""

    def test_counts_every_top_level_testset(self):
        """A testset that ran before a failing one still counts."""
        stdout = (
            "Test Summary: | Pass  Total  Time\n"
            "part 1        |    3      3  0.0s\n"
            "part 2: Test Failed at runtests.jl:12\n"
            "  Expression: add(1, 1) == 3\n"
            "   Evaluated: 2 == 3\n"
            "Test Summary: | Fail  Total  Time\n"
            "part 2        |    1      1  0.1s\n"
        )
        stderr = (
            "ERROR: LoadError: Some tests did not pass: 0 passed, 1 failed, "
            "0 errored, 0 broken.\n"
        )

        assert _parse(stdout, stderr) == (3, 1)

    @pytest.mark.parametrize("name", ["add2 numbers", "add2 | part 4"])
    def test_digits_in_a_testset_name_are_not_counts(self, name):
        stdout = f"Test Summary: | Pass  Total  Time\n{name}  |    3      3  0.0s\n"

        assert _parse(stdout) == (3, 0)

    def test_nested_rows_are_not_counted_twice(self):
        stdout = (
            "Test Summary: | Pass  Fail  Total  Time\n"
            "suite         |    1     1      2  0.1s\n"
            "  part 1      |    1            1  0.0s\n"
            "  part 2      |          1      1  0.1s\n"
        )
        stderr = (
            "ERROR: LoadError: Some tests did not pass: 1 passed, 1 failed, "
            "0 errored, 0 broken.\n"
        )

        assert _parse(stdout, stderr) == (1, 1)

    def test_errors_count_as_failures_and_broken_tests_do_not(self):
        stdout = (
            "Test Summary: | Pass  Fail  Error  Broken  Total  Time\n"
            "suite         |    2     1      1       1      5  0.3s\n"
        )

        assert _parse(stdout) == (2, 2)

    def test_falls_back_to_the_error_line_without_a_summary(self):
        stderr = (
            "ERROR: LoadError: Some tests did not pass: 2 passed, 1 failed, "
            "1 errored, 0 broken.\n"
        )

        assert _parse("", stderr) == (2, 2)

    def test_no_test_output_counts_nothing(self):
        assert _parse("Hello, Julia!\n") == (0, 0)


def test_process_pool_failed_init_cleans_up(monkeypatch):
    """__del__ must not raise when __init__ fails before the pool is set up."""
    import gc

    from julia_env.server.julia_process_pool import JuliaProcessPool

    def fail(self):
        raise RuntimeError("Julia executable not found")

    unraisable = []
    monkeypatch.setattr(JuliaProcessPool, "_find_julia_executable", fail)
    monkeypatch.setattr(sys, "unraisablehook", unraisable.append)

    with pytest.raises(RuntimeError):
        JuliaProcessPool(size=1)
    gc.collect()

    assert unraisable == []


@pytest.mark.skipif(not julia_available, reason=julia_skip_reason)
class TestJuliaCodeActEnv:
    """Test JuliaCodeActEnv functionality (requires Julia)."""

    def test_reset(self):
        """Test that reset() returns an empty observation."""
        from julia_env.server import JuliaCodeActEnv

        env = JuliaCodeActEnv(use_process_pool=False)
        obs = env.reset()

        assert obs.exit_code == 0
        assert obs.stdout == ""
        assert obs.stderr == ""
        assert env.state.step_count == 0

    def test_step_simple_print(self):
        """Test executing simple Julia code."""
        from julia_env import JuliaAction
        from julia_env.server import JuliaCodeActEnv

        env = JuliaCodeActEnv(use_process_pool=False)
        env.reset()

        action = JuliaAction(core_code='println("Hello, Julia!")')
        obs = env.step(action)

        assert "Hello, Julia!" in obs.stdout
        assert obs.exit_code == 0
        assert obs.code_compiles is True

    def test_step_with_tests_pass(self):
        """Test executing Julia code with passing tests."""
        from julia_env import JuliaAction
        from julia_env.server import JuliaCodeActEnv

        env = JuliaCodeActEnv(use_process_pool=False)
        env.reset()

        action = JuliaAction(
            core_code="""
            function add(a, b)
                return a + b
            end
            """,
            test_code="""
            using Test
            @testset "add function tests" begin
                @test add(1, 2) == 3
                @test add(0, 0) == 0
            end
            """,
        )
        obs = env.step(action)

        assert obs.code_compiles is True
        assert obs.tests_passed == 2
        assert obs.tests_failed == 0
        assert obs.reward > 0

    def test_step_with_tests_fail(self):
        """Test executing Julia code with failing tests."""
        from julia_env import JuliaAction
        from julia_env.server import JuliaCodeActEnv

        env = JuliaCodeActEnv(use_process_pool=False)
        env.reset()

        action = JuliaAction(
            core_code="""
            function add(a, b)
                return a - b  # Intentional bug
            end
            """,
            test_code="""
            using Test
            @testset "add function tests" begin
                @test add(1, 2) == 3  # This will fail
            end
            """,
        )
        obs = env.step(action)

        assert obs.tests_passed == 0
        assert obs.tests_failed == 1

    def test_step_with_several_testsets(self):
        """Tests that passed before a failing testset still count."""
        from julia_env import JuliaAction
        from julia_env.server import JuliaCodeActEnv

        env = JuliaCodeActEnv(use_process_pool=False)
        env.reset()

        action = JuliaAction(
            core_code="add(a, b) = a + b",
            test_code="""
            using Test
            @testset "part 1" begin
                @test add(1, 2) == 3
                @test add(2, 2) == 4
                @test add(3, 3) == 6
            end
            @testset "part 2" begin
                @test add(1, 1) == 3  # This will fail
            end
            """,
        )
        obs = env.step(action)

        assert obs.tests_passed == 3
        assert obs.tests_failed == 1
        assert obs.reward == 0.75

    def test_step_compilation_error(self):
        """Test executing Julia code with syntax error."""
        from julia_env import JuliaAction
        from julia_env.server import JuliaCodeActEnv

        env = JuliaCodeActEnv(use_process_pool=False)
        env.reset()

        action = JuliaAction(core_code='println("missing closing quote)')
        obs = env.step(action)

        assert obs.exit_code != 0
        assert obs.code_compiles is False

    def test_reset_changes_episode_id(self):
        """Test that reset() generates a new episode ID."""
        from julia_env.server import JuliaCodeActEnv

        env = JuliaCodeActEnv(use_process_pool=False)
        env.reset()
        episode_id_1 = env.state.episode_id

        env.reset()
        episode_id_2 = env.state.episode_id

        assert episode_id_1 != episode_id_2


@pytest.mark.skipif(not julia_available, reason=julia_skip_reason)
class TestJuliaExecutor:
    """Test JuliaExecutor functionality (requires Julia)."""

    def test_run_simple(self):
        """Test running simple Julia code."""
        from julia_env.server.julia_executor import JuliaExecutor

        executor = JuliaExecutor(use_process_pool=False)
        result = executor.run('println("Hello")')

        assert "Hello" in result.stdout
        assert result.exit_code == 0

    def test_run_math(self):
        """Test running Julia math code."""
        from julia_env.server.julia_executor import JuliaExecutor

        executor = JuliaExecutor(use_process_pool=False)
        result = executor.run("println(2 + 2)")

        assert "4" in result.stdout
        assert result.exit_code == 0

    def test_run_syntax_error(self):
        """Test running Julia code with syntax error."""
        from julia_env.server.julia_executor import JuliaExecutor

        executor = JuliaExecutor(use_process_pool=False)
        result = executor.run('println("unclosed string)')

        assert result.exit_code != 0
        assert result.stderr != ""


# Prints whether a server variable is visible, the uid, whether a socket can be opened, and
# what the syscalls that reach into other processes return.
_ISOLATION_PROBE = """
println(haskey(ENV, "SERVER_SECRET_FOR_TEST") ? "SECRET_VISIBLE" : "no secret")
println("uid=", ccall(:getuid, Cint, ()))
using Sockets
try
    close(listen(IPv4(0x7f000001), 0))
    println("SOCKET_OPENED")
catch e
    println("socket refused: ", e)
end
# ptrace, process_vm_readv, process_vm_writev, pidfd_getfd, io_uring_enter, io_uring_register
nrs = Sys.ARCH == :x86_64 ? [101, 310, 311, 438, 426, 427] : [117, 270, 271, 438, 426, 427]
for nr in nrs
    r = ccall(:syscall, Clong, (Clong, Clong, Clong, Clong, Clong), nr, 0, 0, 0, 0)
    println("syscall ", nr, " ", r, " ", Libc.errno())
end
"""


@pytest.mark.skipif(not julia_available, reason=julia_skip_reason)
@pytest.mark.parametrize("use_pool", [False, True])
def test_julia_code_gets_no_server_env_and_no_sockets(monkeypatch, use_pool):
    from julia_env.server.julia_executor import JuliaExecutor
    from julia_env.server.julia_sandbox import _socket_filter_unavailable

    monkeypatch.setenv("SERVER_SECRET_FOR_TEST", "not-a-real-secret")
    if use_pool:
        assert JuliaExecutor.enable_process_pool(size=1)
    try:
        result = JuliaExecutor(use_process_pool=use_pool).run(_ISOLATION_PROBE)
    finally:
        if use_pool:
            JuliaExecutor.shutdown_pool()

    assert result.exit_code == 0, result.stderr
    assert "no secret" in result.stdout
    if not _socket_filter_unavailable():
        assert "socket refused" in result.stdout, result.stdout
        denied = [
            line for line in result.stdout.splitlines() if line.startswith("syscall ")
        ]
        assert len(denied) == 6 and all(line.endswith(" -1 1") for line in denied), (
            denied
        )
    if os.geteuid() == 0:
        assert "uid=65534" in result.stdout, result.stdout


@pytest.mark.skipif(not julia_available, reason=julia_skip_reason)
def test_pool_does_not_carry_state_between_executions():
    from julia_env.server.julia_executor import JuliaExecutor

    assert JuliaExecutor.enable_process_pool(size=1)
    try:
        executor = JuliaExecutor(use_process_pool=True)
        first = executor.run(
            'global LEAKED = 1\nBase.:+(a::Int, b::String) = 42\nprintln(1 + "x")'
        )
        assert "42" in first.stdout, first.stderr
        second = executor.run(
            "println(isdefined(Main, :LEAKED))\n"
            "println(hasmethod(+, Tuple{Int, String}))"
        )
    finally:
        JuliaExecutor.shutdown_pool()

    assert second.stdout.split() == ["false", "false"], second.stderr


def test_shutdown_stops_a_replacement_worker_stuck_starting(monkeypatch):
    import tempfile
    import time

    from julia_env.server.julia_process_pool import JuliaProcessPool

    # A stand-in for julia: ready at first, then a replacement that never is.
    # Open to nobody, who runs it when the tests run as root.
    folder = Path(tempfile.mkdtemp())
    folder.chmod(0o777)
    fake_julia = folder / "julia"
    fake_julia.write_text(
        "#!/bin/sh\n"
        'if [ -n "$JULIA_FAKE_STALL" ]; then\n'
        '  echo $$ > "$JULIA_FAKE_STALL"; exec sleep 600\n'
        "fi\n"
        'echo "Julia worker ready" >&2\n'
        "exec cat >/dev/null\n"
    )
    fake_julia.chmod(0o755)
    pid_file = folder / "stuck.pid"
    pool = JuliaProcessPool(
        size=1, julia_path=str(fake_julia), optimization_flags=False
    )
    try:
        monkeypatch.setenv("JULIA_FAKE_STALL", str(pid_file))
        pool._return_worker(pool._get_available_worker())
        deadline = time.monotonic() + 10
        while not pid_file.exists() or not pid_file.read_text().strip():
            assert time.monotonic() < deadline, "the replacement never started"
            time.sleep(0.05)
        stuck_pid = int(pid_file.read_text())

        pool.shutdown()

        deadline = time.monotonic() + 10
        while _process_exists(stuck_pid):
            assert time.monotonic() < deadline, "the stuck worker outlived shutdown"
            time.sleep(0.05)
        assert pool.workers == []
    finally:
        pool.shutdown()
        shutil.rmtree(folder)


def _process_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
