# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import importlib.util
import pathlib
import sys
import types
from importlib.metadata import version

import openenv
import pytest
from packaging.version import Version

e2b = pytest.importorskip("e2b")

ENVS_DIR = pathlib.Path(__file__).resolve().parents[2] / "envs"


@pytest.mark.skipif(
    Version(version("e2b")) < Version("2.32.0"),
    reason="e2b < 2.32.0 has no ConnectionConfig.set_integration",
)
@pytest.mark.parametrize("env", ["coding_tools_env", "jupyter_env", "terminus_env"])
def test_e2b_requests_carry_openenv_tag(env, monkeypatch):
    monkeypatch.setattr(e2b.ConnectionConfig, "_integration", None)
    # e2b_code_interpreter re-exports e2b's ConnectionConfig.
    monkeypatch.setitem(
        sys.modules,
        "e2b_code_interpreter",
        types.SimpleNamespace(ConnectionConfig=e2b.ConnectionConfig, Sandbox=object),
    )

    path = ENVS_DIR / env / "server" / "e2b_sandbox.py"
    spec = importlib.util.spec_from_file_location(f"_{env}_e2b_sandbox", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)

    user_agent = e2b.ConnectionConfig().headers["User-Agent"]
    assert f"openenv/{openenv.__version__}" in user_agent.split()
