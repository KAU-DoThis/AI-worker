"""SHS Search 백엔드: 노션 API 명세서의 예시 응답으로 만든 가짜 검색 서버(httpx.MockTransport). 네트워크 없음.

실제 검색 서버(search.shs)는 승현 쪽 내부 주소라 실제 시험은 승현 노드에서 한다.
"""
import asyncio
import json
from urllib.parse import parse_qsl, urlsplit

import pytest

httpx = pytest.importorskip("httpx")

from ai_worker.contracts.inference import SearchEngine  # noqa: E402
from ai_worker.exceptions import BackendError, BackendUnavailable, InferenceTimeout  # noqa: E402
from ai_worker.inference.search.shs_search_backend import ShsSearchBackend  # noqa: E402
from tests.unit.llm_helpers import SECRET, assert_clean  # noqa: E402
from tests.unit.test_contracts_with_fakes import conforms  # noqa: E402
from tests.unit.test_llm_backends import Chunks  # noqa: E402

BASE = "http://search.test"
KEY = "fetch-key-123"

SEARCH_REPLY = {"query": "Python", "results": [
    {"title": "Welcome to Python.org", "url": "https://www.python.org/", "content": "The official home.",
     "engines": ["google", "bing"], "score": 2.0, "publishedDate": None}], "unresponsive_engines": []}
PAGE = {"success": True, "requested_url": "https://fastapi.tiangolo.com/", "url": "https://fastapi.tiangolo.com/",
        "fetched_at": "2026-12-01T10:00:00+00:00", "elapsed_seconds": 1.42, "title": "FastAPI", "author": None,
        "published_date": None, "description": None, "site_name": "FastAPI", "language": "en",
        "content": "# FastAPI\n\nFastAPI is a modern web framework.", "format": "markdown", "total_chars": 42,
        "returned_chars": 42, "truncated": False}
BATCH = {"results": [PAGE, {"success": False, "url": "https://docs.python.org/3/", "error": "Fetch failed"}]}


class Server:
    def __init__(self, body, status=200):
        self.body, self.status = body, status
        self.requests: list[httpx.Request] = []

    async def __call__(self, request):
        self.requests.append(request)
        return httpx.Response(self.status, stream=Chunks(json.dumps(self.body).encode()))


def backend(server, key=KEY):
    return ShsSearchBackend(base_url=BASE + "/", api_key=key, transport=httpx.MockTransport(server))


def run(coro):
    return asyncio.run(coro)


def test_conforms_to_search_engine():
    assert conforms(backend(Server({})), SearchEngine)


def test_query_sends_fields_as_query_string_without_key():
    server = Server(SEARCH_REPLY)
    params = {"q": "생활비 절약 방법", "language": "ko-KR", "pageno": 2, "safesearch": 1, "engines": "google,bing"}
    out = run(backend(server).search("web", "query", params, budget_s=5))
    assert out.data == SEARCH_REPLY  # 서버 응답 그대로
    request = server.requests[0]
    url = urlsplit(str(request.url))
    assert request.method == "GET" and f"{url.scheme}://{url.netloc}{url.path}" == f"{BASE}/search"
    assert dict(parse_qsl(url.query)) == {"q": "생활비 절약 방법", "language": "ko-KR", "pageno": "2",
                                         "safesearch": "1", "engines": "google,bing", "format": "json"}
    assert "x-api-key" not in request.headers  # 명세: /search는 키 없음


def test_query_text_cannot_inject_extra_parameters():
    server = Server(SEARCH_REPLY)
    run(backend(server).search("web", "query", {"q": "a&format=html&engines=x"}, budget_s=5))
    pairs = parse_qsl(urlsplit(str(server.requests[0].url)).query)
    assert pairs == [("q", "a&format=html&engines=x"), ("format", "json")]


def test_fetch_one_page_with_key():
    server = Server(PAGE)
    out = run(backend(server).search("web", "fetch", {"url": "https://fastapi.tiangolo.com/", "max_chars": 10000},
                                     budget_s=5))
    assert out.data == PAGE
    request = server.requests[0]
    assert request.method == "POST" and str(request.url) == f"{BASE}/fetch"
    assert request.headers["x-api-key"] == KEY
    assert json.loads(request.content) == {"url": "https://fastapi.tiangolo.com/", "max_chars": 10000}


def test_fetch_batch_keeps_per_item_failures():
    server = Server(BATCH)
    urls = ["https://fastapi.tiangolo.com/", "https://docs.python.org/3/"]
    out = run(backend(server).search("web", "fetch", {"urls": urls, "format": "markdown"}, budget_s=5))
    assert out.data == BATCH  # 실패 항목도 그대로 (받는 쪽이 success 확인)
    assert str(server.requests[0].url) == f"{BASE}/fetch/batch"
    assert json.loads(server.requests[0].content) == {"urls": urls, "format": "markdown"}


def test_fetch_without_key_sends_nothing():
    server = Server(PAGE)
    with pytest.raises(BackendError) as info:
        run(backend(server, key=None).search("web", "fetch", {"url": "https://a.b/"}, budget_s=5))
    assert str(info.value) == "no_api_key" and server.requests == []


@pytest.mark.parametrize("action,params,body", [
    ("query", {"q": "x"}, {"results": "none"}),
    ("query", {"q": "x"}, {"results": [1]}),
    ("query", {"q": "x"}, {"query": "x"}),
    ("fetch", {"url": "https://a.b/"}, {"content": "no success flag"}),
    ("fetch", {"urls": ["https://a.b/", "https://c.d/"]}, {"results": [PAGE]}),        # 개수가 다름
    ("fetch", {"urls": ["https://a.b/"]}, {"results": [{"url": "https://a.b/"}]}),    # success 없음
])
def test_unexpected_reply_is_bad_response(action, params, body):
    with pytest.raises(BackendError) as info:
        run(backend(Server(body)).search("web", action, params, budget_s=5))
    assert str(info.value) == "bad_response"


@pytest.mark.parametrize("status,error,reason", [
    (401, BackendError, "http_401"),        # 키 없음·틀림
    (403, BackendError, "http_403"),        # 막힌 주소
    (503, BackendUnavailable, "http_503"),
    (429, BackendUnavailable, "http_429"),
])
def test_http_errors(status, error, reason):
    with pytest.raises(error) as info:
        run(backend(Server({}, status)).search("web", "fetch", {"url": "https://a.b/"}, budget_s=5))
    assert str(info.value) == reason


def test_slow_server_times_out_without_claiming_stop():
    async def slow(request):
        await asyncio.sleep(5)

    with pytest.raises(InferenceTimeout) as info:
        run(ShsSearchBackend(base_url=BASE, transport=httpx.MockTransport(slow)).search(
            "web", "query", {"q": "x"}, budget_s=0.1))
    assert info.value.stopped is False


def test_no_budget_sends_nothing():
    server = Server(SEARCH_REPLY)
    with pytest.raises(InferenceTimeout) as info:
        run(backend(server).search("web", "query", {"q": "x"}, budget_s=0))
    assert info.value.stopped is True and server.requests == []


def test_connection_failure_is_unavailable_and_clean():
    async def down(request):
        raise httpx.ConnectError(SECRET)

    with pytest.raises(BackendUnavailable) as info:
        run(ShsSearchBackend(base_url=BASE, api_key=KEY, transport=httpx.MockTransport(down)).search(
            "web", "fetch", {"url": "https://a.b/"}, budget_s=5))
    assert_clean(info.value)
    assert KEY not in repr(info.value) and KEY not in str(info.value)


def test_unknown_action_is_rejected():
    with pytest.raises(BackendError):
        run(backend(Server({})).search("web", "crawl", {}, budget_s=5))


def test_bad_settings():
    with pytest.raises(ValueError):
        ShsSearchBackend(base_url="")


def test_node_config_and_child_build():
    from ai_worker.config.schema import ConfigError, parse
    from ai_worker.host.child_main import build_engine

    data = {"node": {"id": "n"}, "result_queue": {"url": "https://sqs/result"},
            "queues": [{"name": "search", "task": "search", "url": "https://sqs/search", "models": ["web"]}],
            "models": [{"name": "web", "backend": "search.shs", "python": "py", "base_url": BASE,
                        "api_key_env": "SHS_FETCH_API_KEY"}]}
    web = parse(data).model("web")
    assert web.task == "search" and web.remote and web.settings == {"base_url": BASE}
    data["queues"][0]["task"] = "llm"
    with pytest.raises(ConfigError):
        parse(data)  # 검색 엔진을 LLM 큐에 물리지 않는다
    method, engine = build_engine("search.shs", {"base_url": BASE, "api_key": KEY}, "web")
    assert method == "search" and isinstance(engine, ShsSearchBackend)
