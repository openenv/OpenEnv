# SPDX-License-Identifier: BSD-3-Clause

"""Sign in to Groundbox, for `GroundboxProvider`."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Annotated
from urllib.parse import parse_qs, urlencode, urlsplit

import requests
import typer
from openenv.core.containers.runtime.groundbox_provider import (
    groundbox_credentials_path,
)

from .._cli_utils import console

app = typer.Typer(no_args_is_help=True)

_SCOPES = "sandboxes:read sandboxes:write"
# OpenEnv's public OAuth client on Groundbox (PKCE, no secret). Override with
# GROUNDBOX_OAUTH_CLIENT_ID; set it empty to register a client for each login.
_CLIENT_ID = "gbc_N9uJ9s2zobxBqPp8mDOsfsMW"
_PAGE = "<!doctype html><title>OpenEnv</title><p style='font-family:sans-serif'>{}</p>"


def _oauth_origin() -> str:
    api = urlsplit(os.environ.get("GROUNDBOX_API_URL", "https://api.groundbox.dev/v1"))
    return f"{api.scheme}://{api.netloc}"


def _wait_for_redirect(server: HTTPServer, timeout_s: float) -> dict[str, str]:
    """Serve the loopback redirect until it brings `code` or `error`."""
    answer: dict[str, str] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            url = urlsplit(self.path)
            params = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path != "/callback" or not ("code" in params or "error" in params):
                self.send_response(404)
                self.end_headers()
                return
            answer.update(params)
            text = (
                "Signed in to Groundbox. You can close this tab."
                if "code" in params
                else "Sign-in did not finish. Run the command again."
            )
            body = _PAGE.format(text).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    server.RequestHandlerClass = Handler
    deadline = time.monotonic() + timeout_s
    while not answer:
        server.timeout = deadline - time.monotonic()
        if server.timeout <= 0:
            raise TimeoutError("Nobody finished signing in to Groundbox in time.")
        server.handle_request()
    return answer


@app.command()
def login(
    no_browser: Annotated[
        bool,
        typer.Option(
            "--no-browser", help="Print the sign-in link instead of opening it"
        ),
    ] = False,
    timeout: Annotated[
        float,
        typer.Option("--timeout", help="Seconds to wait for the sign-in to finish"),
    ] = 600.0,
) -> None:
    """Sign in to Groundbox in the browser and save an API key for GroundboxProvider.

    A new account is made on the way, with free credit. The key is saved where the
    Groundbox CLI keeps it (`~/.config/groundbox/credentials.json`).
    """
    origin = _oauth_origin()
    server = HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    redirect_uri = f"http://127.0.0.1:{server.server_port}/callback"
    try:
        client_id = os.environ.get("GROUNDBOX_OAUTH_CLIENT_ID", _CLIENT_ID)
        if not client_id:
            registered = requests.post(
                f"{origin}/oauth/register",
                json={
                    "client_name": "OpenEnv",
                    "redirect_uris": ["http://127.0.0.1/callback"],
                },
                timeout=30,
            )
            registered.raise_for_status()
            client_id = registered.json()["client_id"]

        verifier = secrets.token_urlsafe(48)
        challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
            .rstrip(b"=")
            .decode()
        )
        state = secrets.token_urlsafe(24)
        authorize_url = f"{origin}/oauth/authorize?" + urlencode(
            {
                "response_type": "code",
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "scope": _SCOPES,
                "state": state,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
                "prompt": "create",
            }
        )
        console.print("Sign in to Groundbox (a new account gets free credit):")
        console.print(authorize_url, soft_wrap=True)
        if not no_browser:
            webbrowser.open(authorize_url)

        answer = _wait_for_redirect(server, timeout)
    finally:
        server.server_close()

    if answer.get("state") != state:
        console.print("[red]Groundbox sign-in came back with the wrong state.[/red]")
        raise typer.Exit(1)
    if "error" in answer:
        console.print(f"[red]Groundbox sign-in failed: {answer['error']}[/red]")
        raise typer.Exit(1)

    token = requests.post(
        f"{origin}/oauth/token",
        data={
            "grant_type": "authorization_code",
            "code": answer["code"],
            "redirect_uri": redirect_uri,
            "client_id": client_id,
            "code_verifier": verifier,
        },
        timeout=30,
    )
    token.raise_for_status()

    path = groundbox_credentials_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"api_key": token.json()["access_token"]}, f, indent=2)
    console.print(f"Signed in to Groundbox. The API key is saved in {path}.")
