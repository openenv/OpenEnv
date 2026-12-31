"""Offline tests for the websearch_env search providers (no API keys or network)."""

import json
import os
import sys
from unittest.mock import Mock
from urllib.parse import parse_qs, quote, quote_plus, urlsplit

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

try:
    from envs.websearch_env.client import WebSearchEnv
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
    monkeypatch.setenv("SERPAPI_API_KEY", "not-selected")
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


@pytest.mark.parametrize(
    "payload", [{"query": "q"}, {"query": "q", "temp_api_key": "temp-key"}]
)
def test_client_sends_temp_api_key_only_when_set(payload):
    client = WebSearchEnv(base_url="http://localhost:8000")
    assert client._step_payload(WebSearchAction(**payload)) == payload


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError, match="Unknown web search provider"):
        WebSearchTool(provider="bing")


SERPAPI_KEY = "dummy /+&xyz"


def assert_no_serpapi_key(text):
    for form in (SERPAPI_KEY, quote(SERPAPI_KEY, safe=""), quote_plus(SERPAPI_KEY)):
        assert form not in text


@pytest.fixture
def serpapi(monkeypatch):
    monkeypatch.setenv("WEBSEARCH_PROVIDER", "SerpApi")
    monkeypatch.delenv("WEBSEARCH_SERPAPI_ENGINE", raising=False)
    monkeypatch.setenv("SERPAPI_API_KEY", SERPAPI_KEY)
    factory = Mock()
    monkeypatch.setattr(web_search_tool, "HTTPSConnection", factory)
    factory.return_value.getresponse.return_value.status = 200
    return factory


@pytest.mark.parametrize(
    "configured,engine",
    [
        (None, "google"),
        ("", "google"),
        ("google", "google"),
        ("google_light", "google_light"),
        (" Search_Index ", "search_index"),
    ],
)
def test_serpapi_step(serpapi, monkeypatch, caplog, configured, engine):
    if configured is not None:
        monkeypatch.setenv("WEBSEARCH_SERPAPI_ENGINE", configured)
    caplog.set_level("DEBUG")
    env = WebSearchEnvironment()
    env._web_search_tool.snippet_only = True
    env._web_search_tool.top_k = 1
    conn = serpapi.return_value
    row = {"title": "Paris", "link": "https://example.org", "snippet": LONG_SNIPPET}
    payload = {"organic_results": [{}, row, row]}
    conn.getresponse.return_value.read.return_value = json.dumps(payload).encode()
    obs = env.step(WebSearchAction(query="  Paris & France  "))

    serpapi.assert_called_once_with("serpapi.com", timeout=60)
    method, path = conn.request.call_args.args
    assert method == "GET" and urlsplit(path).path == "/search.json"
    assert parse_qs(urlsplit(path).query) == {
        "q": ["Paris & France"],
        "engine": [engine],
        "api_key": [SERPAPI_KEY],
    }
    assert len(obs.web_contents) == 1
    assert obs.web_contents[0].url == row["link"]
    assert obs.web_contents[0].title == "Paris"
    assert obs.web_contents[0].content == LONG_SNIPPET
    assert obs.metadata == {"query": "Paris & France"}
    assert "xyz" not in caplog.text
    conn.close.assert_called_once()


def test_serpapi_temp_key_and_expansion(serpapi, monkeypatch):
    conn = serpapi.return_value
    row = {"link": "https://example.org", "snippet": LONG_SNIPPET, "title": 42}
    payload = {"organic_results": [row]}
    conn.getresponse.return_value.read.return_value = json.dumps(payload).encode()
    page = f"Header\n{LONG_SNIPPET} Extra detail.\nFooter"
    monkeypatch.setattr(
        WebSearchTool, "fetch_web_contents", staticmethod(lambda urls: [page])
    )
    obs = WebSearchEnvironment().step(WebSearchAction(query="q", temp_api_key="temp"))
    assert "api_key=temp" in conn.request.call_args.args[1]
    assert obs.web_contents[0].content == f"{LONG_SNIPPET} Extra detail."
    assert obs.web_contents[0].title == "No title."


def test_serpapi_unknown_engine_is_rejected(serpapi, monkeypatch):
    monkeypatch.setenv("WEBSEARCH_SERPAPI_ENGINE", "bing")
    with pytest.raises(ValueError, match="Unknown SerpApi engine 'bing'"):
        WebSearchEnvironment()
    serpapi.assert_not_called()


@pytest.mark.parametrize("provider", ["serper", "keenable"])
def test_serpapi_engine_is_ignored_by_other_providers(
    monkeypatch, captured_post, provider
):
    monkeypatch.setenv("WEBSEARCH_PROVIDER", provider)
    monkeypatch.setenv("WEBSEARCH_SERPAPI_ENGINE", "invalid")
    env = WebSearchEnvironment()
    env._web_search_tool.snippet_only = True
    obs = env.step(WebSearchAction(query="q", temp_api_key="k"))
    assert obs.web_contents[0].title == "Paris"


def test_serpapi_missing_key(serpapi, monkeypatch):
    monkeypatch.delenv("SERPAPI_API_KEY")
    monkeypatch.setenv("SERPER_API_KEY", "wrong-provider")
    obs = WebSearchEnvironment().step(WebSearchAction(query="q"))
    assert "SERPAPI_API_KEY" in obs.metadata["error"]
    serpapi.assert_not_called()


@pytest.mark.parametrize(
    "status,body,error",
    [
        (302, b"", "SerpApi HTTP 302"),
        (401, SERPAPI_KEY.encode(), "HTTP 401: invalid or missing API key"),
        (429, SERPAPI_KEY.encode(), "HTTP 429: rate limit or quota exceeded"),
        (
            200,
            b'{"search_metadata":{"status":"Success"},'
            b'"search_information":{"organic_results_state":"Fully empty"},'
            b'"error":"Google hasn\'t returned any results for this query."}',
            "No search results",
        ),
        (200, json.dumps({"error": SERPAPI_KEY}).encode(), "API error"),
        (200, b'{"search_metadata":{"status":"Processing"}}', "API error"),
        (200, b'{"search_metadata":{"status":"Error"}}', "API error"),
        (200, b'{"search_metadata":null}', "API error"),
        (200, b"invalid", "request failed"),
        (200, b'{"organic_results":{}}', "invalid results"),
        (200, b'{"organic_results":[]}', "No search results"),
    ],
)
def test_serpapi_errors(serpapi, status, body, error):
    response = serpapi.return_value.getresponse.return_value
    response.status = status
    response.read.return_value = body
    obs = WebSearchEnvironment().step(WebSearchAction(query="q"))
    assert not obs.web_contents and error in obs.metadata["error"]
    assert_no_serpapi_key(obs.model_dump_json())


def test_serpapi_rejects_custom_proxy(serpapi):
    tool = WebSearchTool(api_key="dummy", provider="serpapi", proxy="http://proxy")
    obs = tool.execute(WebSearchAction(query="q"))
    assert "custom proxy" in obs.metadata["error"]
    serpapi.assert_not_called()


def test_serpapi_transport_error(serpapi):
    conn = serpapi.return_value
    conn.request.side_effect = TimeoutError(
        f"{SERPAPI_KEY} {quote(SERPAPI_KEY, safe='')} {quote_plus(SERPAPI_KEY)}"
    )
    obs = WebSearchEnvironment().step(WebSearchAction(query="q"))
    assert "request failed" in obs.metadata["error"]
    assert_no_serpapi_key(obs.model_dump_json())
    conn.close.assert_called_once()


@pytest.mark.parametrize("failure", ["transport", "json"])
def test_serpapi_error_keeps_no_original_exception(serpapi, failure):
    conn = serpapi.return_value
    if failure == "transport":
        conn.request.side_effect = OSError(f"api_key={quote_plus(SERPAPI_KEY)}")
    else:
        conn.getresponse.return_value.read.return_value = SERPAPI_KEY.encode()
    tool = WebSearchTool(provider="serpapi")
    with pytest.raises(RuntimeError, match="SerpApi request failed") as exc_info:
        tool.serpapi_search(api_key=SERPAPI_KEY, query="q")
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None
