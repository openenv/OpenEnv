"""Offline tests for the websearch_env search providers (no API keys or network)."""

import os
import sys
from types import SimpleNamespace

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


GOTO_LINK = "https://www.google.com/goto?url=abc"
SEARCHAPI_ROW = {
    "title": "Paris",
    "link": GOTO_LINK,
    "domain": "en.wikipedia.org",
    "snippet": LONG_SNIPPET,
}


@pytest.fixture
def searchapi(monkeypatch):
    """Fake SearchApi: set `payload`, read the search requests from `calls`."""

    fake = SimpleNamespace(payload={"organic_results": [SEARCHAPI_ROW]}, calls=[])

    def fake_get(url, params=None, headers=None, timeout=None, proxies=None):
        fake.calls.append({"url": url, "params": params, "headers": headers})
        return _FakeResponse(fake.payload)

    monkeypatch.setattr(web_search_tool.requests, "get", fake_get)
    return fake


def test_searchapi_provider_opt_in(monkeypatch, searchapi):
    monkeypatch.setenv("WEBSEARCH_PROVIDER", "SearchApi")
    monkeypatch.setenv("SERPER_API_KEY", "serper-key")
    monkeypatch.setenv("SEARCHAPI_API_KEY", "searchapi-key")
    no_domain = {**SEARCHAPI_ROW, "domain": None}
    searchapi.payload = {"organic_results": [SEARCHAPI_ROW] + [no_domain] * 9}
    env = WebSearchEnvironment()
    env._web_search_tool.snippet_only = True

    obs = env.step(WebSearchAction(query="capital of France"))

    assert searchapi.calls == [
        {
            "url": "https://www.searchapi.io/api/v1/search",
            "params": {
                "engine": "google",
                "q": "capital of France",
                "gl": "us",
                "hl": "en",
            },
            "headers": {"Authorization": "Bearer searchapi-key"},
        }
    ]
    assert len(obs.web_contents) == 5
    assert obs.web_contents[0].title == "Paris (en.wikipedia.org)"
    assert obs.web_contents[0].url == GOTO_LINK
    assert obs.web_contents[0].content == LONG_SNIPPET
    assert obs.web_contents[1].title == "Paris"
    assert obs.metadata == {"query": "capital of France"}


@pytest.mark.parametrize(
    "page, content",
    [
        (f"Header\n{LONG_SNIPPET} More text.\nFooter", f"{LONG_SNIPPET} More text."),
        ("A Google page without the snippet", LONG_SNIPPET),
        ("", LONG_SNIPPET),
    ],
)
def test_searchapi_full_page_mode_keeps_snippet(monkeypatch, searchapi, page, content):
    monkeypatch.setattr(
        WebSearchTool, "fetch_web_contents", staticmethod(lambda urls: [page])
    )
    tool = WebSearchTool(api_key="searchapi-key", provider="searchapi")

    obs = tool.execute(WebSearchAction(query="capital of France"))

    assert obs.web_contents[0].content == content


@pytest.mark.parametrize(
    "payload",
    [
        {
            "search_metadata": {"status": "Success"},
            "error": "Google didn't return any results.",
        },
        {"search_metadata": {"status": "Success"}},
    ],
)
def test_searchapi_empty_search_is_not_a_failure(searchapi, payload):
    searchapi.payload = payload
    tool = WebSearchTool(api_key="searchapi-key", provider="searchapi")

    obs = tool.execute(WebSearchAction(query="q"))

    assert obs.metadata == {"query": "q", "error": "No search results found"}


@pytest.mark.parametrize(
    "payload, error",
    [
        (
            {"search_metadata": {"status": "Error"}, "error": "provider detail"},
            "SearchApi returned an error instead of results",
        ),
        ({"note": "provider detail"}, "SearchApi returned an unexpected response"),
        (
            {"search_metadata": {}, "organic_results": [{"title": "provider detail"}]},
            "SearchApi returned no usable results",
        ),
    ],
)
def test_searchapi_failure_is_reported_without_payload(searchapi, payload, error):
    searchapi.payload = payload
    tool = WebSearchTool(api_key="searchapi-key", provider="searchapi")

    obs = tool.execute(WebSearchAction(query="q"))

    assert obs.metadata["error"] == error
    assert "provider detail" not in obs.content


@pytest.mark.parametrize(
    "key, error",
    [
        (None, "No SearchApi API key"),
        ("secret\nkey", "not valid in a header"),
        ("secret\u2026key", "not valid in a header"),
    ],
)
def test_searchapi_bad_key_is_rejected_before_the_request(searchapi, key, error):
    tool = WebSearchTool(provider="searchapi")

    obs = tool.execute(WebSearchAction(query="q", temp_api_key=key))

    assert error in obs.metadata["error"]
    assert "secret" not in obs.content
    assert searchapi.calls == []


def test_searchapi_uses_temp_api_key(searchapi):
    tool = WebSearchTool(api_key="env-key", provider="searchapi", snippet_only=True)

    tool.execute(WebSearchAction(query="q", temp_api_key="temp-key\n"))

    assert searchapi.calls[0]["headers"] == {"Authorization": "Bearer temp-key"}


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError, match="Unknown web search provider"):
        WebSearchTool(provider="bing")
