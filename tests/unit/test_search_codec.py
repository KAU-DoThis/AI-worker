"""검색 큐 메시지 (승현 형식 12/06, D61): web.search / web.fetch → SearchRequest, SearchResult → 결과 봉투."""
import json

import pytest

from ai_worker.schemas.errors import ErrorCode
from ai_worker.schemas.internal import Failure, FormatError, SearchRequest, SearchResult, Success
from ai_worker.schemas.v1 import V1Codec
from tests.unit.test_v1_codec import REPLY_TO, R1, R2

search = V1Codec("search", reply_to=REPLY_TO, search_model="web")


def msg(task, payload, request_id=R1, **over):
    return {"version": 1, "request_id": request_id, "task": task, "payload": payload, "reply_to": REPLY_TO,
            "expires_at": 1893456000, **over}


def decode(message):
    return search.decode(json.dumps(message))


def test_seunghyun_search_example():
    req = decode(msg("web.search", {"query": "청년 적금 가입 조건"}))
    assert isinstance(req, SearchRequest) and req.kind == "search"
    assert req.action == "query" and req.params == {"query": "청년 적금 가입 조건"}
    assert req.model == "web"  # 요청엔 model이 없다: 검색 큐에 적힌 검색 엔진
    assert req.meta.request_id == R1 and req.meta.expires_at == 1893456000


def test_seunghyun_fetch_example():
    req = decode(msg("web.fetch", {"url": "https://example.com/article"}, R2))
    assert req.action == "fetch" and req.params == {"url": "https://example.com/article"} and req.model == "web"


@pytest.mark.parametrize("task, payload", [
    ("web.search", {}),
    ("web.search", {"query": ""}),
    ("web.search", {"query": "  "}),
    ("web.search", {"query": 3}),
    ("web.search", {"query": ["x"]}),
    ("web.search", {"query": "x", "language": "ko-KR"}),    # 승현 형식에 없는 칸
    ("web.search", {"query": "x", "model": "web"}),         # model도 없는 칸
    ("web.search", {"url": "https://a.b/"}),               # 다른 작업의 칸
    ("web.fetch", {}),
    ("web.fetch", {"url": None}),
    ("web.fetch", {"url": {}}),
    ("web.fetch", {"url": "https://a.b/", "max_chars": 10}),
    ("web.fetch", {"urls": ["https://a.b/"]}),
])
def test_bad_payload_is_invalid(task, payload):
    out = decode(msg(task, payload))
    assert isinstance(out, FormatError) and out.request_id == R1 and out.code is ErrorCode.BAD_REQUEST


def test_values_are_left_to_the_search_server():
    """칸 종류만 본다. 길이·주소 모양은 검색 서버가 판단 (D60)."""
    assert decode(msg("web.search", {"query": "가" * 5000})).params == {"query": "가" * 5000}
    assert decode(msg("web.fetch", {"url": "ftp://a.b/ x"})).params == {"url": "ftp://a.b/ x"}


def test_search_queue_takes_only_web_tasks():
    for task in ("llm.chat", "search.query", "web.crawl"):
        out = decode(msg(task, {"query": "x"}))
        assert isinstance(out, FormatError) and out.code is ErrorCode.UNSUPPORTED_TASK
    out = V1Codec("llm", reply_to=REPLY_TO).decode(json.dumps(msg("web.search", {"query": "x"})))
    assert isinstance(out, FormatError) and out.code is ErrorCode.UNSUPPORTED_TASK


def test_search_model_comes_only_from_config():
    with pytest.raises(ValueError):
        V1Codec("search", reply_to=REPLY_TO)
    with pytest.raises(ValueError):
        V1Codec("llm", reply_to=REPLY_TO, search_model="web")


def test_results_match_seunghyun_examples():
    found = {"results": [{"url": "https://example.com/savings", "title": "청년 적금 가입 안내",
                          "snippet": "청년 대상 적금 상품의 가입 조건 안내", "source": "example.com"}]}
    assert json.loads(search.encode(Success(R1, "n", "web", SearchResult(found)))) == {
        "version": 1, "request_id": R1, "ok": True, "result": found, "error": None}
    page = {"requested_url": "https://example.com/article", "url": "https://example.com/article",
            "title": "청년 적금 안내", "content": "웹페이지에서 추출한 본문 내용"}
    assert json.loads(search.encode(Success(R2, "n", "web", SearchResult(page))))["result"] == page


def test_page_unavailable_failure_matches_seunghyun_example():
    assert json.loads(search.encode(Failure(R1, "n", ErrorCode.PAGE_UNAVAILABLE))) == {
        "version": 1, "request_id": R1, "ok": False, "result": None,
        "error": {"code": "PAGE_UNAVAILABLE", "message": "Failed to retrieve the page.", "retryable": True}}


def test_too_large_result_becomes_failure():
    small = V1Codec("search", reply_to=REPLY_TO, search_model="web", max_result_bytes=1024)
    sent = json.loads(small.encode(Success(R1, "n", "web", SearchResult({"content": "가" * 2000}))))
    assert sent["ok"] is False and sent["error"]["code"] == "INFERENCE_FAILED"


def test_odd_values_never_crash_the_codec():
    for task, key in (("web.search", "query"), ("web.fetch", "url")):
        for value in ([], {}, None, True, 1.5, "", [1], {"a": 1}):
            assert isinstance(decode(msg(task, {key: value})), FormatError)
