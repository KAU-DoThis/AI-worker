"""검색 큐 메시지 (D60, 잠정): search.query / search.fetch → SearchRequest, SearchResult → 결과 봉투."""
import json

import pytest

from ai_worker.schemas.errors import ErrorCode
from ai_worker.schemas.internal import FormatError, SearchRequest, SearchResult, Success
from tests.unit.test_v1_codec import R1, _msg, codec

search = codec("search")


def query_msg(**over):
    return _msg("search.query", R1, "web", {"q": "생활비 절약 방법", "language": "ko-KR", "pageno": 1}, over)


def fetch_msg(**over):
    return _msg("search.fetch", R1, "web", {"url": "https://fastapi.tiangolo.com/", "max_chars": 10000}, over)


def decode(message):
    return search.decode(json.dumps(message))


def test_query_is_passed_as_written():
    req = decode(query_msg())
    assert isinstance(req, SearchRequest) and req.kind == "search"
    assert req.model == "web" and req.action == "query" and req.meta.request_id == R1
    assert req.params == {"q": "생활비 절약 방법", "language": "ko-KR", "pageno": 1}  # model만 빠짐


def test_all_query_fields_from_spec_are_accepted():
    payload = {"q": "Python", "language": "en-US", "categories": "general", "pageno": 2, "time_range": "month",
               "safesearch": 1, "engines": "google,bing"}
    assert decode(query_msg(payload=payload)).params == payload


def test_fetch_single_and_batch():
    one = decode(fetch_msg())
    assert one.action == "fetch" and one.params == {"url": "https://fastapi.tiangolo.com/", "max_chars": 10000}
    urls = ["https://fastapi.tiangolo.com/", "https://docs.python.org/3/"]
    many = decode(fetch_msg(payload={"urls": urls, "format": "txt"}))
    assert many.params == {"urls": urls, "format": "txt"}


@pytest.mark.parametrize("payload", [
    {},                                      # 검색어 없음
    {"q": "   "},
    {"q": 3},
    {"q": "x", "pageno": "1"},
    {"q": "x", "safesearch": True},
    {"q": "x", "language": ""},
    {"q": "x", "engines": ["google"]},
    {"q": "x", "format": "html"},           # 응답 형식은 워커가 정한다 (json)
    {"q": "x", "url": "https://a.b/"},      # 다른 작업의 칸
])
def test_bad_query(payload):
    out = decode(query_msg(payload=payload))
    assert isinstance(out, FormatError) and out.request_id == R1 and out.code is ErrorCode.BAD_REQUEST


@pytest.mark.parametrize("payload", [
    {},                                                        # url도 urls도 없음
    {"url": "https://a.b/", "urls": ["https://a.b/"]},          # 둘 다
    {"urls": []},
    {"urls": ["https://a.b/"] * 6},                             # batch 상한 5
    {"urls": ["https://a.b/", 3]},
    {"url": ""},
    {"url": 3},
    {"url": "https://a.b/", "format": "html"},
    {"url": "https://a.b/", "format": []},           # 해시 안 되는 값도 형식 오류로 (Codex 23)
    {"url": "https://a.b/", "format": {}},
    {"url": "https://a.b/", "format": None},
    {"url": "https://a.b/", "max_chars": 1.5},
    {"url": "https://a.b/", "q": "x"},
])
def test_bad_fetch(payload):
    out = decode(fetch_msg(payload=payload))
    assert isinstance(out, FormatError) and out.request_id == R1 and out.code is ErrorCode.BAD_REQUEST


def test_search_queue_takes_only_search_tasks():
    out = decode(_msg("llm.chat", R1, "web", {"messages": [{"role": "user", "content": "x"}]}, {}))
    assert isinstance(out, FormatError) and out.code is ErrorCode.UNSUPPORTED_TASK
    out = codec("llm").decode(json.dumps(query_msg()))
    assert isinstance(out, FormatError) and out.code is ErrorCode.UNSUPPORTED_TASK


def test_model_name_is_required():
    out = decode(query_msg(payload={"q": "x"}, model=None))
    assert isinstance(out, FormatError) and out.code is ErrorCode.BAD_REQUEST


def test_result_is_server_response_as_is():
    data = {"query": "Python", "results": [{"title": "t", "url": "https://p/", "content": "c", "engines": ["google"],
                                            "score": 2.0, "publishedDate": None}], "unresponsive_engines": []}
    sent = json.loads(search.encode(Success(R1, "node-s", "web", SearchResult(data))))
    assert sent == {"version": 1, "request_id": R1, "ok": True, "result": data, "error": None}


def test_too_large_result_becomes_failure():
    small = codec("search", max_result_bytes=1024)
    sent = json.loads(small.encode(Success(R1, "n", "web", SearchResult({"content": "가" * 2000}))))
    assert sent["ok"] is False and sent["error"]["code"] == "INFERENCE_FAILED"


def test_values_are_left_to_the_search_server():
    """길이·범위·주소 모양은 워커가 판단하지 않는다 (노션에 없는 제한 제거, Codex 23)."""
    q = decode(query_msg(payload={"q": "가" * 5000, "pageno": 0, "safesearch": -1}))
    assert isinstance(q, SearchRequest) and q.params["pageno"] == 0
    f = decode(fetch_msg(payload={"url": "ftp://a.b/ x", "max_chars": 0}))
    assert isinstance(f, SearchRequest) and f.params == {"url": "ftp://a.b/ x", "max_chars": 0}
