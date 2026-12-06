"""SHS Search 백엔드: 노션 명세의 서버 응답 → 승현 형식 결과 (D61). 가짜 서버(httpx.MockTransport), 네트워크 없음.

실제 검색 서버(search.shs)는 승현 쪽 내부 주소라 실제 시험은 승현 노드에서 한다.
"""
import asyncio
import json
from urllib.parse import parse_qsl, urlsplit

import pytest

httpx = pytest.importorskip("httpx")

from ai_worker.contracts.inference import SearchEngine  # noqa: E402
from ai_worker.exceptions import BackendError, BackendUnavailable, InferenceTimeout, PageUnavailable  # noqa: E402
from ai_worker.inference.search.shs_search_backend import ShsSearchBackend  # noqa: E402
from tests.unit.llm_helpers import SECRET, assert_clean  # noqa: E402
from tests.unit.test_contracts_with_fakes import conforms  # noqa: E402
from tests.unit.test_llm_backends import Chunks  # noqa: E402

BASE = "http://search.test"
KEY = "fetch-key-123"

# 노션 명세 /search 응답 모양
SEARCH_REPLY = {"query": "청년 적금", "results": [
    {"title": "청년 적금 가입 안내", "url": "https://example.com/savings", "content": "청년 대상 적금 상품의 가입 조건 안내",
     "engines": ["google", "bing"], "score": 2.0, "publishedDate": None},
    {"title": "두 번째", "url": "https://www.bank.co.kr/a?b=1", "content": None, "engines": ["google"], "score": 1.0}],
    "unresponsive_engines": []}
# 노션 명세 /fetch 응답 모양
PAGE = {"success": True, "requested_url": "https://example.com/article", "url": "https://example.com/article",
        "fetched_at": "2026-12-01T10:00:00+00:00", "elapsed_seconds": 1.42, "title": "청년 적금 안내", "author": None,
        "published_date": None, "description": None, "site_name": "Example", "language": "ko",
        "content": "웹페이지에서 추출한 본문 내용", "format": "markdown", "total_chars": 15, "returned_chars": 15,
        "truncated": False}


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


def test_search_result_in_seunghyun_shape():
    server = Server(SEARCH_REPLY)
    out = run(backend(server).search("web", "query", {"query": "청년 적금"}, budget_s=5))
    assert out.data == {"results": [
        {"url": "https://example.com/savings", "title": "청년 적금 가입 안내",
         "snippet": "청년 대상 적금 상품의 가입 조건 안내", "source": "example.com"},
        {"url": "https://www.bank.co.kr/a?b=1", "title": "두 번째", "snippet": None, "source": "www.bank.co.kr"}]}
    request = server.requests[0]
    url = urlsplit(str(request.url))
    assert request.method == "GET" and f"{url.scheme}://{url.netloc}{url.path}" == f"{BASE}/search"
    assert parse_qsl(url.query) == [("q", "청년 적금"), ("format", "json")]
    assert "x-api-key" not in request.headers  # 명세: /search는 키 없음


def test_query_text_cannot_inject_extra_parameters():
    server = Server(SEARCH_REPLY)
    run(backend(server).search("web", "query", {"query": "a&format=html&engines=x"}, budget_s=5))
    assert parse_qsl(urlsplit(str(server.requests[0].url)).query) == [("q", "a&format=html&engines=x"),
                                                                       ("format", "json")]


def test_empty_search_is_ok():
    out = run(backend(Server({"query": "x", "results": []})).search("web", "query", {"query": "x"}, budget_s=5))
    assert out.data == {"results": []}


def test_fetch_result_in_seunghyun_shape():
    server = Server(PAGE)
    out = run(backend(server).search("web", "fetch", {"url": "https://example.com/article"}, budget_s=5))
    assert out.data == {"requested_url": "https://example.com/article", "url": "https://example.com/article",
                        "title": "청년 적금 안내", "content": "웹페이지에서 추출한 본문 내용"}
    request = server.requests[0]
    assert request.method == "POST" and str(request.url) == f"{BASE}/fetch"
    assert request.headers["x-api-key"] == KEY
    assert json.loads(request.content) == {"url": "https://example.com/article"}


def test_fetch_title_may_be_null():
    out = run(backend(Server({**PAGE, "title": None})).search("web", "fetch", {"url": "https://a.b/"}, budget_s=5))
    assert out.data["title"] is None


def test_server_says_page_failed():
    with pytest.raises(PageUnavailable):
        run(backend(Server({"success": False, "url": "https://a.b/", "error": "Fetch failed"})).search(
            "web", "fetch", {"url": "https://a.b/"}, budget_s=5))


def test_fetch_without_key_sends_nothing():
    server = Server(PAGE)
    with pytest.raises(BackendError) as info:
        run(backend(server, key=None).search("web", "fetch", {"url": "https://a.b/"}, budget_s=5))
    assert str(info.value) == "no_api_key" and server.requests == []


@pytest.mark.parametrize("action,params,body", [
    ("query", {"query": "x"}, {"results": "none"}),
    ("query", {"query": "x"}, {"query": "x"}),
    ("query", {"query": "x"}, {"results": [1]}),
    ("query", {"query": "x"}, {"results": [{"title": "t", "content": "c"}]}),              # url 없음
    ("query", {"query": "x"}, {"results": [{"url": "https://a/", "content": "c"}]}),       # title 없음
    ("query", {"query": "x"}, {"results": [{"url": "https://a/", "title": "t", "content": 3}]}),
    ("fetch", {"url": "https://a.b/"}, {"content": "success 칸 없음"}),
    ("fetch", {"url": "https://a.b/"}, {**PAGE, "content": None}),
    ("fetch", {"url": "https://a.b/"}, {**PAGE, "requested_url": None}),
    ("fetch", {"url": "https://a.b/"}, {**PAGE, "title": 3}),
    ("fetch", {"url": "https://a.b/"}, {k: v for k, v in PAGE.items() if k != "title"}),     # 칸 없음 ≠ null (Codex 24)
    ("fetch", {"url": "https://a.b/"}, {k: v for k, v in PAGE.items() if k != "requested_url"}),
    ("query", {"query": "x"}, {"results": [{"url": "https://a/", "title": "t"}]}),           # content 칸 없음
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
            "web", "query", {"query": "x"}, budget_s=0.1))
    assert info.value.stopped is False


def test_no_budget_sends_nothing():
    server = Server(SEARCH_REPLY)
    with pytest.raises(InferenceTimeout) as info:
        run(backend(server).search("web", "query", {"query": "x"}, budget_s=0))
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
    data["queues"][0]["models"] = ["web", "web2"]
    with pytest.raises(ConfigError):
        parse(data)  # 검색 요청엔 model이 없어 검색 큐엔 검색 엔진 하나만
    data["queues"][0].update(models=["web"], task="llm")
    with pytest.raises(ConfigError):
        parse(data)  # 검색 엔진을 LLM 큐에 물리지 않는다
    method, engine = build_engine("search.shs", {"base_url": BASE, "api_key": KEY}, "web")
    assert method == "search" and isinstance(engine, ShsSearchBackend)
