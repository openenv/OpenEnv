"""Offline tests for the websearch_env search providers (no API keys or network)."""

import os
import sys

import pytest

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


@pytest.fixture
def captured_get(monkeypatch):
    calls = []

    def fake_get(url, params=None, headers=None, timeout=None, proxies=None):
        calls.append({"url": url, "params": params, "headers": headers})
        return _FakeResponse(
            {
                "query": params["query"],
                "results": [
                    {
                        "position": i + 1,
                        "site_name": "Wikipedia",
                        "title": f"Paris {i}",
                        "snippet": LONG_SNIPPET,
                        "url": f"https://en.wikipedia.org/wiki/Paris_{i}",
                    }
                    for i in range(10)
                ],
                "total_results": 10,
                "page": 0,
            }
        )

    monkeypatch.setattr(web_search_tool.requests, "get", fake_get)
    return calls


def test_default_provider_is_serper(monkeypatch, captured_post):
    monkeypatch.delenv("WEBSEARCH_PROVIDER", raising=False)
    monkeypatch.setenv("SERPER_API_KEY", "serper-key")
    monkeypatch.setenv("KEENABLE_API_KEY", "keenable-key")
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


def test_tinysearch_provider_opt_in(monkeypatch, captured_get):
    monkeypatch.setenv("WEBSEARCH_PROVIDER", "TinySearch")
    monkeypatch.setenv("SERPER_API_KEY", "serper-key")
    monkeypatch.setenv("TINYFISH_API_KEY", "tinyfish-key")
    env = WebSearchEnvironment()
    env._web_search_tool.snippet_only = True

    obs = env.step(WebSearchAction(query="capital of France"))

    call = captured_get[0]
    assert call["url"] == "https://api.search.tinyfish.ai"
    assert call["params"] == {"query": "capital of France"}
    assert call["headers"]["X-API-Key"] == "tinyfish-key"
    assert len(obs.web_contents) == 5
    assert obs.web_contents[0].title == "Paris 0"
    assert obs.web_contents[0].url == "https://en.wikipedia.org/wiki/Paris_0"
    assert obs.web_contents[0].content == LONG_SNIPPET
    assert obs.metadata == {"query": "capital of France"}


def test_tinysearch_temp_api_key(captured_get):
    tool = WebSearchTool(api_key=None, provider="tinysearch", snippet_only=True)

    tool.execute(WebSearchAction(query="q", temp_api_key="temp-key"))

    assert captured_get[0]["headers"]["X-API-Key"] == "temp-key"


def test_tinysearch_long_query_is_an_error_without_a_request(captured_get):
    tool = WebSearchTool(
        api_key="tinyfish-key", provider="tinysearch", snippet_only=True
    )

    ok = tool.execute(WebSearchAction(query="a" * 2000))
    too_long = tool.execute(WebSearchAction(query="a" * 2001))

    assert len(captured_get) == 1
    assert ok.metadata.get("error") is None
    assert too_long.web_contents == []
    assert "2000 characters" in too_long.metadata["error"]


def test_tinysearch_full_page_mode_expands_snippet(monkeypatch, captured_get):
    page = f"Header\n{LONG_SNIPPET} More text in the same paragraph.\nFooter"
    monkeypatch.setattr(
        WebSearchTool,
        "fetch_web_contents",
        staticmethod(lambda urls: [page] * len(urls)),
    )
    tool = WebSearchTool(api_key="tinyfish-key", provider="tinysearch")

    obs = tool.execute(WebSearchAction(query="capital of France"))

    assert obs.web_contents[0].content == (
        f"{LONG_SNIPPET} More text in the same paragraph."
    )


def test_tinysearch_null_results_and_fields(monkeypatch):
    payloads = [
        {"results": None},
        {"results": [{"title": "A", "url": "https://a.test", "snippet": None}]},
    ]
    monkeypatch.setattr(
        web_search_tool.requests,
        "get",
        lambda url, **kwargs: _FakeResponse(payloads.pop(0)),
    )
    tool = WebSearchTool(api_key="k", provider="tinysearch", snippet_only=True)

    empty = tool.execute(WebSearchAction(query="q"))
    nulls = tool.execute(WebSearchAction(query="q"))

    assert empty.metadata["error"] == "No search results found"
    assert nulls.metadata.get("error") is None
    assert nulls.web_contents[0].url == "https://a.test"
    assert nulls.web_contents[0].content == "No snippet available."
