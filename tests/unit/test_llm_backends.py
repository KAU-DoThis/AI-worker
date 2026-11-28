"""LLM 백엔드 (OpenAI 호환·Ollama): 가짜 HTTP 서버(httpx.MockTransport)로 시험. 네트워크 없음.

두 백엔드는 http_json을 같이 쓰므로 안전장치 테스트는 둘 다에 똑같이 돌린다.
"""
import asyncio
import gzip
import json

import pytest

httpx = pytest.importorskip("httpx")

from ai_worker.contracts.inference import LlmEngine  # noqa: E402
from ai_worker.exceptions import BackendError, BackendUnavailable, InferenceTimeout  # noqa: E402
from ai_worker.inference.llm.ollama_backend import OllamaBackend  # noqa: E402
from ai_worker.inference.llm.openai_backend import OpenAiBackend  # noqa: E402
from tests.unit.llm_helpers import MESSAGES, SECRET, assert_clean  # noqa: E402
from tests.unit.test_contracts_with_fakes import conforms  # noqa: E402

OPENAI_REPLY = {
    "id": "c1", "object": "chat.completion", "created": 1, "model": "qwen",
    "choices": [{"index": 0, "finish_reason": "tool_calls", "logprobs": None, "message": {
        "role": "assistant", "content": None,
        "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "move", "arguments": "{\"a\": 1}"}}]}}],
    "vendor_extra": {"kept": True},
}
OLLAMA_REPLY = {
    "model": "qwen3:0.6b", "done": True, "done_reason": "stop", "vendor_extra": 42,
    "message": {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "move", "arguments": {"a": 1}}}]},
}


class Server:
    """요청을 기록하고, 정해 둔 응답을 돌려주는 가짜 서버."""

    def __init__(self, respond):
        self.respond = respond
        self.requests: list[httpx.Request] = []

    async def __call__(self, request):
        self.requests.append(request)
        return await self.respond(request)


def openai_backend(server, **kw):
    return OpenAiBackend(base_url="http://llm.test/v1", api_key="k", transport=httpx.MockTransport(server), **kw)


def ollama_backend(server, **kw):
    return OllamaBackend(host="http://ollama.test:11434", transport=httpx.MockTransport(server), **kw)


BACKENDS = {
    "openai": (openai_backend, OPENAI_REPLY, "http://llm.test/v1/chat/completions"),
    "ollama": (ollama_backend, OLLAMA_REPLY, "http://ollama.test:11434/api/chat"),
}


@pytest.fixture(params=list(BACKENDS))
def kind(request):
    return request.param


def build(kind, respond, **kw):
    factory, reply, url = BACKENDS[kind]
    server = Server(respond)
    return factory(server, **kw), server, reply, url


class Chunks(httpx.AsyncByteStream):
    """실제 네트워크처럼 아직 안 읽은 본문 (Response(content=...)는 이미 읽힌 것으로 취급돼 aiter_raw를 못 씀)."""

    def __init__(self, data: bytes):
        self.data = data

    async def __aiter__(self):
        yield self.data


def reply_with(body, status=200, headers=None):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()

    async def respond(request):
        return httpx.Response(status, stream=Chunks(data), headers=headers or {})
    return respond


def run(coro):
    return asyncio.run(coro)


def call(backend, options=None, budget_s=5.0, messages=MESSAGES):
    return run(backend.generate("m", messages, options or {}, budget_s=budget_s))


# ---------- 정상 경로 ----------

def test_options_go_to_body_only_and_raw_response_kept(kind):
    factory, reply, url = BACKENDS[kind]
    server = Server(reply_with(reply))
    backend = factory(server)
    options = {"vendor_knob": 7, "extra_headers": {"Authorization": "x"}, "base_url": "http://evil.test",
               "tools": [{"type": "function"}]}
    out = call(backend, options)
    request = server.requests[0]
    body = json.loads(request.content)
    assert str(request.url) == url                               # 설정의 주소 그대로
    assert body["model"] == "m" and body["messages"] == MESSAGES
    assert body["vendor_knob"] == 7 and body["base_url"] == "http://evil.test"   # 본문 데이터일 뿐
    assert body["extra_headers"] == {"Authorization": "x"}
    assert "x" != request.headers.get("authorization")
    assert request.headers["accept-encoding"] == "identity"
    assert out.response == reply                                  # 정의 밖 칸·null·tool_calls 그대로


def test_openai_key_only_in_header():
    server = Server(reply_with(OPENAI_REPLY))
    call(openai_backend(server))
    assert server.requests[0].headers["authorization"] == "Bearer k"
    assert b"Bearer" not in server.requests[0].content


def test_openai_without_key_sends_no_auth_header():
    server = Server(reply_with(OPENAI_REPLY))
    call(OpenAiBackend(base_url="http://llm.test/v1", transport=httpx.MockTransport(server)))
    assert "authorization" not in server.requests[0].headers


def test_ollama_specifics():
    server = Server(reply_with(OLLAMA_REPLY))
    call(ollama_backend(server), {"options": {"temperature": 0.2}, "think": False})
    body = json.loads(server.requests[0].content)
    assert body["stream"] is False and body["options"] == {"temperature": 0.2} and body["think"] is False


def test_image_path_is_sent_as_text_not_file(kind, tmp_path):
    """요청이 파일 경로를 넣어도 워커는 파일을 읽지 않는다 (옛 ollama SDK의 치명 결함, 09 리뷰)."""
    secret_file = tmp_path / "secret.png"
    secret_file.write_bytes(b"FILE-CONTENT-MUST-NOT-LEAK")
    backend, server, reply, _ = build(kind, reply_with(BACKENDS[kind][1]))
    call(backend, messages=[{"role": "user", "content": "x", "images": [str(secret_file)]}])
    assert b"FILE-CONTENT-MUST-NOT-LEAK" not in server.requests[0].content


# ---------- 오류 분류·재시도·리다이렉트 ----------

@pytest.mark.parametrize("status, expected", [
    (400, BackendError), (401, BackendError), (404, BackendError), (422, BackendError),
    (301, BackendError), (302, BackendError), (307, BackendError), (308, BackendError),
    (408, BackendUnavailable), (429, BackendUnavailable), (500, BackendUnavailable), (503, BackendUnavailable),
])
def test_status_mapping_no_retry_no_redirect(kind, status, expected):
    backend, server, _, _ = build(kind, reply_with({"error": SECRET}, status, {"location": "http://evil.test/x"}))
    with pytest.raises(expected) as info:
        call(backend)
    assert len(server.requests) == 1                 # 재시도도, 리다이렉트 따라가기도 없음
    assert_clean(info.value)


def test_error_body_is_never_read(kind):
    """오류 응답 본문은 읽지 않는다 — 큰 오류 본문으로 메모리를 채우는 공격 방지 (09 재검토 2)."""
    pulled = []

    class Endless(httpx.AsyncByteStream):
        async def __aiter__(self):
            for _ in range(10_000):
                pulled.append(1)
                yield b"x" * 65536

    async def respond(request):
        return httpx.Response(500, stream=Endless())

    backend, _, _, _ = build(kind, respond)
    with pytest.raises(BackendUnavailable):
        call(backend)
    assert len(pulled) == 0


@pytest.mark.parametrize("exc", ["ConnectError", "ReadError", "RemoteProtocolError", "WriteError"])
def test_connection_errors(kind, exc):
    async def down(request):
        raise getattr(httpx, exc)("boom")

    backend, _, _, _ = build(kind, down)
    with pytest.raises(BackendUnavailable) as info:
        call(backend)
    assert_clean(info.value)


# ---------- 기한 ----------

def test_timeout_does_not_claim_remote_stopped(kind):
    async def slow(request):
        await asyncio.sleep(5)
        return httpx.Response(200, stream=Chunks(json.dumps(BACKENDS[kind][1]).encode()))

    backend, _, _, _ = build(kind, slow)
    with pytest.raises(InferenceTimeout) as info:
        call(backend, budget_s=0.05)
    assert info.value.stopped is False               # 서버가 멈췄는지 모른다 → 위에서 차단 (7.3)


def test_spent_budget_sends_nothing(kind):
    backend, server, _, _ = build(kind, reply_with({}))
    with pytest.raises(InferenceTimeout) as info:
        call(backend, budget_s=0)
    assert server.requests == [] and info.value.stopped is True


@pytest.mark.parametrize("key", ["model", "messages", "stream"])
def test_reserved_option_never_sent(kind, key):
    backend, server, _, _ = build(kind, reply_with({}))
    with pytest.raises(BackendError):
        call(backend, {key: "x"})
    assert server.requests == []


def test_openai_stream_options_reserved():
    server = Server(reply_with(OPENAI_REPLY))
    with pytest.raises(BackendError):
        call(openai_backend(server), {"stream_options": {}})
    assert server.requests == []


# ---------- 응답 크기·압축·값 ----------

def test_response_size_is_capped_while_reading(kind):
    pulled = []

    class Big(httpx.AsyncByteStream):
        async def __aiter__(self):
            for _ in range(1000):
                pulled.append(1)
                yield b"x" * 1024

    async def respond(request):
        return httpx.Response(200, stream=Big())     # content-length 없음

    backend, _, _, _ = build(kind, respond, max_response_bytes=4096)
    with pytest.raises(BackendError) as info:
        call(backend)
    assert str(info.value) == "response_too_large" and len(pulled) <= 5


def test_declared_length_over_cap_is_refused_before_reading(kind):
    backend, _, _, _ = build(kind, reply_with(b"{}", headers={"content-length": "999999"}), max_response_bytes=100)
    with pytest.raises(BackendError) as info:
        call(backend)
    assert str(info.value) == "response_too_large"


@pytest.mark.parametrize("encoding", ["gzip", "br", "deflate", "zstd"])
def test_compressed_response_is_refused(kind, encoding):
    bomb = gzip.compress(b'{"pad": "' + b"x" * 5_000_000 + b'"}')
    backend, _, _, _ = build(kind, reply_with(bomb, headers={"content-encoding": encoding}))
    with pytest.raises(BackendError) as info:
        call(backend)
    assert str(info.value) == "compressed_response"


@pytest.mark.parametrize("raw", [b'{"a": NaN}', b"[1]", b"not json", b"", b'{"x": 1e999}',
                                 b'{"x": "\\ud800"}', b'{"x": ' + b"9" * 30 + b"}", b'{"x": "\xff\xfe"}',
                                 b'{"answer": "first", "answer": "second"}',
                                 b'{"choices": [{"message": {"tool_calls": [{"id": "a", "id": "b"}]}}]}',
                                 b'{"x": ' + b"[" * 64 + b"]" * 64 + b"}"],
                         ids=["nan", "array", "text", "empty", "overflow", "lone-surrogate", "huge-int", "not-utf8",
                              "duplicate-key", "nested-duplicate-key", "too-deep"])
def test_unsendable_response_is_backend_error(kind, raw):
    backend, _, _, _ = build(kind, reply_with(raw))
    with pytest.raises(BackendError) as info:
        call(backend)
    assert str(info.value) == "bad_response"


def test_depth_64_is_accepted(kind):
    raw = b'{"x": ' + b"[" * 63 + b"]" * 63 + b"}"    # 바깥 객체 1 + 배열 63 = 64단
    backend, _, _, _ = build(kind, reply_with(raw))
    assert call(backend).response["x"] is not None


def test_backends_follow_llm_contract():
    assert conforms(OpenAiBackend(base_url="http://x/v1"), LlmEngine)
    assert conforms(OllamaBackend(host="http://x:1"), LlmEngine)
