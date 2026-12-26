"""Offline tests for the websearch_env search providers (no API keys or network)."""

import logging
import os
import sys
from unittest.mock import Mock

import pytest
import requests

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

try:
    from envs.websearch_env.models import WebSearchAction
    from envs.websearch_env.server import web_search_tool, WebSearchEnvironment
    from envs.websearch_env.server.web_search_tool import WebSearchTool

    WEBSEARCH_AVAILABLE = True
except ImportError:
    WEBSEARCH_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not WEBSEARCH_AVAILABLE,
    reason="websearch_env dependencies not installed (chardet, etc.)",
)

LONG_SNIPPET = "Paris is the capital and largest city of France, on the Seine."


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


@pytest.fixture
def captured_post(monkeypatch):
    calls = []

    def fake_post(url, json=None, headers=None, timeout=None, proxies=None):
        calls.append({"url": url, "json": json, "headers": headers})
        if "keenable" in url:
            return _FakeResponse(
                {
                    "results": [
                        {
                            "title": "Paris",
                            "url": "https://en.wikipedia.org/wiki/Paris",
                            "snippet": LONG_SNIPPET,
                        }
                    ]
                }
            )
        return _FakeResponse(
            {
                "organic": [
                    {
                        "title": "Paris",
                        "link": "https://en.wikipedia.org/wiki/Paris",
                        "snippet": LONG_SNIPPET,
                    }
                ]
            }
        )

    monkeypatch.setattr(web_search_tool.requests, "post", fake_post)
    return calls


def test_default_provider_is_serper(monkeypatch, captured_post):
    monkeypatch.delenv("WEBSEARCH_PROVIDER", raising=False)
    monkeypatch.setenv("SERPER_API_KEY", "serper-key")
    monkeypatch.setenv("KEENABLE_API_KEY", "keenable-key")
    monkeypatch.setenv("CONTEXT_DEV_API_KEY", "context-only")
    monkeypatch.setenv("CONTEXT_DEV_DOMAINS", "example.org")
    env = WebSearchEnvironment()
    env._web_search_tool.snippet_only = True

    obs = env.step(WebSearchAction(query="capital of France"))

    assert captured_post[0]["url"] == "https://google.serper.dev/search"
    assert captured_post[0]["headers"]["X-API-KEY"] == "serper-key"
    assert obs.web_contents[0].url == "https://en.wikipedia.org/wiki/Paris"


def test_keenable_provider_opt_in(monkeypatch, captured_post):
    monkeypatch.setenv("WEBSEARCH_PROVIDER", "Keenable")
    monkeypatch.setenv("SERPER_API_KEY", "serper-key")
    monkeypatch.setenv("KEENABLE_API_KEY", "keenable-key")
    env = WebSearchEnvironment()
    env._web_search_tool.snippet_only = True

    obs = env.step(WebSearchAction(query="capital of France"))

    call = captured_post[0]
    assert call["url"] == "https://api.keenable.ai/v1/search"
    assert call["headers"]["X-API-Key"] == "keenable-key"
    assert call["json"] == {"query": "capital of France", "max_results": 5}
    assert obs.web_contents[0].title == "Paris"
    assert obs.web_contents[0].url == "https://en.wikipedia.org/wiki/Paris"
    assert obs.web_contents[0].content == LONG_SNIPPET
    assert obs.metadata == {"query": "capital of France"}


def test_keenable_full_page_mode_expands_snippet(monkeypatch, captured_post):
    page = f"Header\n{LONG_SNIPPET} More text in the same paragraph.\nFooter"
    monkeypatch.setattr(
        WebSearchTool, "fetch_web_contents", staticmethod(lambda urls: [page])
    )
    tool = WebSearchTool(api_key="keenable-key", provider="keenable")

    obs = tool.execute(WebSearchAction(query="capital of France"))

    assert obs.web_contents[0].content == (
        f"{LONG_SNIPPET} More text in the same paragraph."
    )


def test_temp_api_key_goes_to_selected_provider(captured_post):
    tool = WebSearchTool(api_key=None, provider="keenable", snippet_only=True)

    tool.execute(WebSearchAction(query="q", temp_api_key="temp-key"))

    assert captured_post[0]["headers"]["X-API-Key"] == "temp-key"


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError, match="Unknown web search provider"):
        WebSearchTool(provider="bing")


@pytest.fixture
def context_post(monkeypatch):
    monkeypatch.setenv("WEBSEARCH_PROVIDER", "ContextDev")
    monkeypatch.setenv("SERPER_API_KEY", "serper-key")
    monkeypatch.setenv("KEENABLE_API_KEY", "keenable-key")
    monkeypatch.setenv("CONTEXT_DEV_API_KEY", "context-only-Z9X")
    monkeypatch.delenv("CONTEXT_DEV_DOMAINS", raising=False)
    post = Mock()
    post.return_value.status_code = 200
    monkeypatch.setattr(web_search_tool.requests, "post", post)
    monkeypatch.setattr(web_search_tool.requests, "get", lambda *a, **k: pytest.fail())
    return post


def test_contextdev_scopes_sources_without_fetching_pages(
    monkeypatch, caplog, context_post
):
    monkeypatch.setenv("CONTEXT_DEV_DOMAINS", "Example.org, example.com")
    context_post.return_value.json.return_value = {
        "results": [
            {"url": "https://example.org.invalid", "title": "Lookalike"},
            {"url": "https://notexample.org", "title": "Wrong domain"},
            {"url": "file://example.org", "title": "Not HTTP"},
            {"url": "https://[bad", "title": "Malformed"},
            {"url": "https://user@example.org", "title": "Has credentials"},
            {"url": "https://example.org", "description": "context-only-Z9X"},
            {
                "url": "https://docs.example.org/a",
                "title": None,
                "description": "Short.",
            },
            {"url": "https://example.com/b", "title": "Guide", "description": None},
        ],
    }
    with caplog.at_level(logging.INFO):
        env = WebSearchEnvironment()
        env.reset()
        context_post.assert_not_called()
        obs = env.step(WebSearchAction(query="  release notes  "))

    context_post.assert_called_once_with(
        "https://api.context.dev/v1/search",
        headers={"Authorization": "Bearer context-only-Z9X"},
        json={
            "query": "release notes",
            "limit": 5,
            "index": {"id": "web", "includeDomains": ["example.org", "example.com"]},
        },
        timeout=60,
        proxies=None,
        allow_redirects=False,
    )
    assert obs.metadata == {"query": "release notes"}
    assert env.state.step_count == 1
    assert [item.model_dump() for item in obs.web_contents] == [
        {
            "url": "https://docs.example.org/a",
            "title": "No title.",
            "content": "Short.",
        },
        {
            "url": "https://example.com/b",
            "title": "Guide",
            "content": "No snippet available.",
        },
    ]
    assert "Z9X" not in caplog.text + obs.model_dump_json()


def test_contextdev_temporary_key_and_result_limit(context_post):
    context_post.return_value.json.return_value = {
        "results": [
            {"url": "https://example.org", "title": "First"},
            {"url": "https://example.com", "title": "Second"},
        ]
    }
    tool = WebSearchTool(
        provider="contextdev", api_key="saved", top_k=1, timeout=7, snippet_only=True
    )
    obs = tool.execute(WebSearchAction(query="q", temp_api_key="temporary"))
    assert context_post.call_args.kwargs["headers"] == {
        "Authorization": "Bearer temporary"
    }
    assert context_post.call_args.kwargs["timeout"] == 7
    assert context_post.call_args.kwargs["json"] == {
        "query": "q",
        "index": {"id": "web"},
        "limit": 1,
    }
    assert [item.title for item in obs.web_contents] == ["First"]


@pytest.mark.parametrize("top_k", [0, 101])
def test_contextdev_invalid_limit(context_post, top_k):
    tool = WebSearchTool(provider="contextdev", api_key="fixture", top_k=top_k)
    assert "top_k" in tool.execute(WebSearchAction(query="q")).metadata["error"]
    context_post.assert_not_called()


@pytest.mark.parametrize("domains", ["https://example.org", "a.org," * 100 + "b.org"])
def test_contextdev_invalid_scope_never_runs_unrestricted(
    monkeypatch, context_post, domains
):
    monkeypatch.setenv("CONTEXT_DEV_DOMAINS", domains)
    with pytest.raises(ValueError, match="CONTEXT_DEV_DOMAINS"):
        WebSearchEnvironment()
    context_post.assert_not_called()


@pytest.mark.parametrize(
    "query,key", [("q", ""), (" ", "fixture"), ("q" * 501, "fixture")]
)
def test_contextdev_rejects_bad_input_without_fallback(
    monkeypatch, context_post, query, key
):
    monkeypatch.setenv("CONTEXT_DEV_API_KEY", key)
    obs = WebSearchEnvironment().step(WebSearchAction(query=query))
    assert ("query" if key else "CONTEXT_DEV_API_KEY") in obs.metadata["error"]
    assert obs.web_contents == []
    context_post.assert_not_called()


@pytest.mark.parametrize("status", [200, 302, 401, 429, 503, None])
def test_contextdev_does_not_retry_or_expose_errors(context_post, status):
    if status is None:
        context_post.side_effect = requests.Timeout("context-only-Z9X")
    else:
        context_post.return_value.status_code = status
        context_post.return_value.json.return_value = {"error": "context-only-Z9X"}

    obs = WebSearchEnvironment().step(WebSearchAction(query="q"))
    context_post.assert_called_once()
    assert obs.metadata["error"]
    assert obs.web_contents == []
    assert "traceback" not in obs.metadata
    assert "Z9X" not in obs.model_dump_json()
