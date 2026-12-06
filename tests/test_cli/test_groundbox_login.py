# SPDX-License-Identifier: BSD-3-Clause

"""Tests for `openenv groundbox login` (OAuth with PKCE and a loopback redirect)."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import stat
import threading
import urllib.error
import urllib.request
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlencode, urlsplit

import pytest
from openenv.cli.__main__ import app
from typer.testing import CliRunner

runner = CliRunner()


def _response(payload):
    response = MagicMock()
    response.json.return_value = payload
    return response


class _Browser:
    """Plays the person: opens the authorize URL and follows the redirect back."""

    def __init__(self, approve=True, state=None):
        self.approve = approve
        self.state = state
        self.query = {}

    def open(self, url):
        self.query = {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
        params = {"state": self.state or self.query["state"]}
        params.update(
            {"code": "the-code"} if self.approve else {"error": "access_denied"}
        )
        target = f"{self.query['redirect_uri']}?{urlencode(params)}"

        def follow():
            # A stray request first, as browsers ask for a favicon.
            origin = self.query["redirect_uri"].rsplit("/", 1)[0]
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(f"{origin}/favicon.ico", timeout=5)
            urllib.request.urlopen(target, timeout=5).read()

        threading.Thread(target=follow, daemon=True).start()
        return True


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("GROUNDBOX_CONFIG_DIR", str(tmp_path / "groundbox"))
    monkeypatch.delenv("GROUNDBOX_API_URL", raising=False)
    monkeypatch.delenv("GROUNDBOX_OAUTH_CLIENT_ID", raising=False)
    return tmp_path / "groundbox"


def _login(browser, post):
    with (
        patch("webbrowser.open", side_effect=browser.open),
        patch("requests.post", side_effect=post),
    ):
        return runner.invoke(app, ["groundbox", "login", "--timeout", "10"])


def test_login_saves_the_key(config_dir):
    browser = _Browser()
    post = MagicMock(
        side_effect=[_response({"access_token": "gbx_new", "token_type": "Bearer"})]
    )

    result = _login(browser, post)

    assert result.exit_code == 0, result.output
    saved = config_dir / "credentials.json"
    assert json.loads(saved.read_text()) == {"api_key": "gbx_new"}
    assert stat.S_IMODE(os.stat(saved).st_mode) == 0o600

    query = browser.query
    assert urlsplit(query["redirect_uri"]).hostname == "127.0.0.1"
    assert query["client_id"] == "gbc_N9uJ9s2zobxBqPp8mDOsfsMW"
    assert query["scope"] == "sandboxes:read sandboxes:write"
    assert query["code_challenge_method"] == "S256"
    assert query["prompt"] == "create"

    (token,) = post.call_args_list
    assert token.args[0] == "https://api.groundbox.dev/oauth/token"
    form = token.kwargs["data"]
    assert form["code"] == "the-code"
    assert form["client_id"] == query["client_id"]
    assert form["redirect_uri"] == query["redirect_uri"]
    challenge = (
        base64.urlsafe_b64encode(
            hashlib.sha256(form["code_verifier"].encode()).digest()
        )
        .rstrip(b"=")
        .decode()
    )
    assert challenge == query["code_challenge"]


def test_client_id_override(config_dir, monkeypatch):
    monkeypatch.setenv("GROUNDBOX_OAUTH_CLIENT_ID", "gbc_other")
    browser = _Browser()
    post = MagicMock(side_effect=[_response({"access_token": "gbx_new"})])

    result = _login(browser, post)

    assert result.exit_code == 0, result.output
    assert browser.query["client_id"] == "gbc_other"
    assert post.call_args.kwargs["data"]["client_id"] == "gbc_other"


def test_empty_client_id_registers_a_client(config_dir, monkeypatch):
    monkeypatch.setenv("GROUNDBOX_OAUTH_CLIENT_ID", "")
    browser = _Browser()
    post = MagicMock(
        side_effect=[
            _response({"client_id": "client-1"}),
            _response({"access_token": "gbx_new"}),
        ]
    )

    result = _login(browser, post)

    assert result.exit_code == 0, result.output
    register, token = post.call_args_list
    assert register.args[0] == "https://api.groundbox.dev/oauth/register"
    assert register.kwargs["json"]["redirect_uris"] == ["http://127.0.0.1/callback"]
    assert browser.query["client_id"] == "client-1"
    assert token.kwargs["data"]["client_id"] == "client-1"


def test_denied_sign_in_saves_nothing(config_dir):
    post = MagicMock()

    result = _login(_Browser(approve=False), post)

    assert result.exit_code == 1
    assert "access_denied" in result.output
    post.assert_not_called()
    assert not (config_dir / "credentials.json").exists()


def test_wrong_state_is_refused(config_dir):
    post = MagicMock()

    result = _login(_Browser(state="forged"), post)

    assert result.exit_code == 1
    assert "wrong state" in result.output
    assert not (config_dir / "credentials.json").exists()
