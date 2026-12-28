# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import pytest
from coding_env.models import CodeAction
from coding_env.server.python_codeact_env import PythonCodeActEnv
from coding_env.server.python_executor import DEFAULT_SAFE_IMPORTS
from openenv.core.env_server.interfaces import Observation, Transform

# `json` is authorized through DEFAULT_SAFE_IMPORTS, `base64` only when the
# caller asks for it; neither is part of the smolagents base allowlist.
IMPORT_JSON = "import json\nprint(json.dumps({'a': 1}))"
IMPORT_BASE64 = "import base64\nprint(base64.b64encode(b'a').decode())"


class RecordingTransform(Transform):
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, observation: Observation) -> Observation:
        self.calls += 1
        return observation


@pytest.fixture
def make_env():
    """Build envs and stop their worker processes after the test."""
    envs = []

    def factory(**kwargs) -> PythonCodeActEnv:
        envs.append(PythonCodeActEnv(**kwargs))
        return envs[-1]

    yield factory
    for env in envs:
        env.close()


def test_additional_imports_keep_the_default_safe_imports(make_env):
    env = make_env(additional_imports=["base64"])
    env.reset()

    for code in (IMPORT_JSON, IMPORT_BASE64):
        observation = env.step(CodeAction(code=code))
        assert observation.exit_code == 0, observation.stderr


def test_additional_imports_survive_reset(make_env):
    env = make_env(additional_imports=["base64"])
    env.reset()
    env.reset()

    for code in (IMPORT_JSON, IMPORT_BASE64):
        observation = env.step(CodeAction(code=code))
        assert observation.exit_code == 0, observation.stderr


def test_default_constructor_authorizes_only_the_safe_imports(make_env):
    env = make_env()
    env.reset()

    assert DEFAULT_SAFE_IMPORTS == ["json"]
    assert env.step(CodeAction(code=IMPORT_JSON)).exit_code == 0
    assert env.step(CodeAction(code=IMPORT_BASE64)).exit_code == 1


def test_explicit_transform_survives_reset(make_env):
    transform = RecordingTransform()
    env = make_env(transform=transform)
    env.reset()

    assert env.transform is transform


def test_failed_execution_does_not_receive_concise_bonus():
    from coding_env.models import CodeObservation
    from coding_env.server.transforms import CodeQualityTransform

    transform = CodeQualityTransform(concise_bonus=0.1)

    ok_obs = transform(
        CodeObservation(stdout="4\n", stderr="", exit_code=0, metadata={"last_code": "print(2 + 2)"})
    )
    assert ok_obs.reward == pytest.approx(0.1)

    err_obs = transform(
        CodeObservation(
            stdout="",
            stderr="NameError: name 'x' is not defined",
            exit_code=1,
            metadata={"last_code": "print(x)"},
        )
    )
    assert err_obs.reward == pytest.approx(0.0)
