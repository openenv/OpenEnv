"""Each env's uv.lock must install an openenv that accepts the keywords its server passes.

Images whose Dockerfile runs `uv sync --frozen`, and local `uv sync` or `uv run`, install the
locked core. A keyword newer than that core crashes the server at import (#1339, #1622).
"""

import ast
import tomllib
from pathlib import Path

import pytest
from packaging.version import Version

ENVS_DIR = Path(__file__).resolve().parents[2] / "envs"

# First openenv release whose `create_app` or `HTTPEnvServer` accepts each keyword added
# after 0.3.1 (checked against the PyPI wheels).
KEYWORD_SINCE = {
    "state_cls": Version("0.5.0"),
    "mode": Version("0.7.0"),
    "reset_observation_cls": Version("0.8.0"),
    "reset_cls": Version("0.11.0"),
}
APP_FACTORIES = {"create_app", "HTTPEnvServer"}


def _app_factory_keywords(env_dir):
    keywords = set()
    for path in (env_dir / "server").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            if name in APP_FACTORIES:
                keywords.update(k.arg for k in node.keywords if k.arg)
    return keywords


def _locked_openenv(env_dir):
    lock = tomllib.loads((env_dir / "uv.lock").read_text(encoding="utf-8"))
    return next((p for p in lock["package"] if p["name"] == "openenv"), None)


ENVS = sorted(
    d.name
    for d in ENVS_DIR.iterdir()
    if (d / "uv.lock").is_file() and (d / "server").is_dir()
)


@pytest.mark.parametrize("env_name", ENVS)
def test_locked_core_accepts_app_factory_keywords(env_name):
    env_dir = ENVS_DIR / env_name
    package = _locked_openenv(env_dir)
    if package is None:
        pytest.skip("openenv is not in the lock")
    if "registry" not in package.get("source", {}):
        pytest.skip("openenv is locked to a git or path source")
    required = {
        k: v for k, v in KEYWORD_SINCE.items() if k in _app_factory_keywords(env_dir)
    }
    too_new = {
        k: str(v) for k, v in required.items() if Version(package["version"]) < v
    }
    assert not too_new, f"uv.lock has openenv {package['version']}; needs {too_new}"
