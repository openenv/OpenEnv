"""Tests for the opt-in You.com provider in websearch_env.

The offline tests patch ``requests`` so they run without network access or keys.
The live test only runs when ``YDC_API_KEY`` is set.
"""

import os
import sys

import pytest

# websearch_env's server modules import ``models`` as a top-level module (the
# layout used inside its Docker image), so put the env directory on the path.
sys.path.insert(
    0,
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../envs/websearch_env")
    ),
)

try:
    from models import WebSearchAction
    from server.web_search_environment import WebSearchEnvironment
    from server.web_search_tool import WebSearchTool

    WEBSEARCH_AVAILABLE = True
except ImportError:
    WEBSEARCH_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not WEBSEARCH_AVAILABLE,
    reason="websearch_env dependencies not installed (chardet, etc.)",
)

YOU_PAYLOAD = {
    "results": {
        "web": [
            {
                "url": "https://example.com/paris",
                "title": "Paris",
                "description": "Short description.",
                "snippets": [
                    "Paris is the capital of France.",
                    "It sits on the Seine.",
                ],
            },
            {
                "url": "https://example.com/nodesc",
                "title": "No snippets",
                "description": "Falls back to the description.",
                "snippets": [],
            },
        ]
    },
    "metadata": {"query": "capital of france"},
}


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


@pytest.fixture
def calls(monkeypatch):
    recorded = []

    def fake_get(url, **kwargs):
        recorded.append(("get", url, kwargs))
        return _FakeResponse(YOU_PAYLOAD)

    def fake_post(url, **kwargs):
        recorded.append(("post", url, kwargs))
        return _FakeResponse({"organic": []})

    monkeypatch.setattr("server.web_search_tool.requests.get", fake_get)
    monkeypatch.setattr("server.web_search_tool.requests.post", fake_post)
    return recorded


def test_default_provider_is_serper(monkeypatch, calls):
    monkeypatch.delenv("WEBSEARCH_PROVIDER", raising=False)
    monkeypatch.setenv("SERPER_API_KEY", "serper-key")
    monkeypatch.setenv("YDC_API_KEY", "you-key")

    env = WebSearchEnvironment()
    env.step(WebSearchAction(query="hello"))

    assert [c[0] for c in calls] == ["post"]
    assert calls[0][1] == "https://google.serper.dev/search"
    assert calls[0][2]["headers"]["X-API-KEY"] == "serper-key"


def test_you_provider_request_and_mapping(monkeypatch, calls):
    monkeypatch.setenv("WEBSEARCH_PROVIDER", "you")
    monkeypatch.setenv("YDC_API_KEY", "you-key")
    monkeypatch.delenv("SERPER_API_KEY", raising=False)

    env = WebSearchEnvironment()
    obs = env.step(WebSearchAction(query="capital of france"))

    assert len(calls) == 1
    method, url, kwargs = calls[0]
    assert method == "get"
    assert url == "https://ydc-index.io/v1/search"
    assert kwargs["params"] == {"query": "capital of france", "count": 5}
    assert kwargs["headers"]["X-API-Key"] == "you-key"
    assert kwargs["headers"]["User-Agent"] == "youdotcom-integration/openenv-openenv"

    assert obs.metadata == {"query": "capital of france"}
    assert [w.url for w in obs.web_contents] == [
        "https://example.com/paris",
        "https://example.com/nodesc",
    ]
    assert obs.web_contents[0].content == (
        "Paris is the capital of France.\nIt sits on the Seine."
    )
    assert obs.web_contents[1].content == "Falls back to the description."
    assert "Search results for: capital of france" in obs.content


def test_temp_api_key_goes_to_you(monkeypatch, calls):
    monkeypatch.setenv("WEBSEARCH_PROVIDER", "you")
    monkeypatch.delenv("YDC_API_KEY", raising=False)

    env = WebSearchEnvironment()
    env.step(WebSearchAction(query="x", temp_api_key="temp-key"))

    assert calls[0][2]["headers"]["X-API-Key"] == "temp-key"


def test_empty_you_results_report_no_results(monkeypatch):
    monkeypatch.setattr(
        "server.web_search_tool.requests.get",
        lambda url, **kw: _FakeResponse({"results": {}}),
    )
    tool = WebSearchTool(api_key="k", provider="you")
    obs = tool.execute(WebSearchAction(query="nothing"))

    assert obs.web_contents == []
    assert obs.metadata["error"] == "No search results found"


def test_unknown_provider_is_rejected(monkeypatch):
    with pytest.raises(ValueError):
        WebSearchTool(api_key="k", provider="nope")

    monkeypatch.setenv("WEBSEARCH_PROVIDER", "nope")
    with pytest.raises(ValueError):
        WebSearchEnvironment()


@pytest.mark.skipif(not os.environ.get("YDC_API_KEY"), reason="YDC_API_KEY not set")
def test_you_live_search():
    tool = WebSearchTool(api_key=os.environ["YDC_API_KEY"], top_k=3, provider="you")
    obs = tool.execute(WebSearchAction(query="What is the capital of France?"))

    assert not obs.metadata.get("error")
    assert 0 < len(obs.web_contents) <= 3
    assert all(w.url.startswith("http") for w in obs.web_contents)
