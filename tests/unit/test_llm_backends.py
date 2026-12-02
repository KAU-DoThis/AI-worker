"""LLM 백엔드 (OpenAI 호환·Ollama): 가짜 HTTP 서버(httpx.MockTransport)로 시험. 네트워크 없음.

두 백엔드는 http_json을 같이 쓰므로 안전장치 테스트는 둘 다에 똑같이 돌린다.
"""
import asyncio
import gzip
import json

import pytest

httpx = pytest.importorskip("httpx")

from ai_worker.contracts.inference import LlmEngine  # noqa: E402
from ai_worker.exceptions import BackendError, BackendUnavailable, InferenceTimeout, UnsupportedFeature  # noqa: E402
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

OPTIONS = {"temperature": 0.2, "max_tokens": 64, "top_p": 1}
TOOL = {"name": "move", "description": "옮기기", "parameters": {"type": "object"}}
SCHEMA = {"type": "object", "properties": {"code": {"type": "string"}}}
HISTORY = [{"role": "user", "content": "옮겨"},
           {"role": "assistant", "content": None, "tool_calls": [{"id": "t0", "name": "move", "arguments": {"a": 1}}]},
           {"role": "tool", "tool_call_id": "t0", "content": "ok"}]


def chat(backend, messages=MESSAGES, **kw):
    return run(backend.generate("m", messages, OPTIONS, budget_s=5.0, **kw)).response


def test_request_goes_to_body_only(kind):
    backend, server, _, url = build(kind, reply_with(BACKENDS[kind][1]))
    call(backend, {"temperature": 0.2, "base_url": "http://evil.test"})
    request = server.requests[0]
    body = json.loads(request.content)
    assert str(request.url) == url and body["model"] == "m" and body["messages"] == MESSAGES
    assert "x" != request.headers.get("authorization") and request.headers["accept-encoding"] == "identity"


def test_tool_call_becomes_standard_result(kind):
    backend, _, _, _ = build(kind, reply_with(BACKENDS[kind][1]))
    out = chat(backend, tools=[TOOL])
    (made,) = out["tool_calls"]
    assert made["name"] == "move" and made["arguments"] == {"a": 1} and made["id"]
    assert out == {"content": None, "tool_calls": [made], "finish_reason": "tool_calls", "structured_output": None}


def test_openai_request_shape():
    server = Server(reply_with(OPENAI_REPLY))
    chat(openai_backend(server), HISTORY, tools=[TOOL])
    body = json.loads(server.requests[0].content)
    assert body["tools"] == [{"type": "function", "function": TOOL}] and "response_format" not in body
    assert body["messages"][1] == {"role": "assistant", "content": None, "tool_calls": [
        {"id": "t0", "type": "function", "function": {"name": "move", "arguments": '{"a": 1}'}}]}
    assert body["messages"][2] == HISTORY[2] and {k: body[k] for k in OPTIONS} == OPTIONS


def test_ollama_request_shape():
    server = Server(reply_with(OLLAMA_REPLY))
    chat(ollama_backend(server, extra_body={"think": False, "options": {"num_ctx": 8192}}), HISTORY, tools=[TOOL])
    body = json.loads(server.requests[0].content)
    assert body["options"] == {"num_ctx": 8192, "temperature": 0.2, "num_predict": 64, "top_p": 1}
    assert body["think"] is False and body["stream"] is False
    assert body["messages"][1] == {"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": "move", "arguments": {"a": 1}}}]}
    assert body["messages"][2] == {"role": "tool", "content": "ok", "tool_name": "move"}


def reply_text(kind, content, reason="stop", calls=None):
    message = {"role": "assistant", "content": content, **({"tool_calls": calls} if calls else {})}
    return ({"choices": [{"message": message, "finish_reason": reason}]} if kind == "openai"
            else {"message": message, "done": True, "done_reason": reason})


def test_plain_and_length(kind):
    backend, _, _, _ = build(kind, reply_with(reply_text(kind, "안녕")))
    assert chat(backend) == {"content": "안녕", "tool_calls": [], "finish_reason": "stop", "structured_output": None}
    backend, _, _, _ = build(kind, reply_with(reply_text(kind, '{"code": "CA', "length")))
    assert chat(backend, schema=SCHEMA) == {"content": '{"code": "CA', "tool_calls": [], "finish_reason": "length",
                                            "structured_output": None}


def test_structured_output(kind):
    backend, server, _, _ = build(kind, reply_with(reply_text(kind, '{"code": "CAFE"}')))
    assert chat(backend, schema=SCHEMA) == {"content": None, "tool_calls": [], "finish_reason": "stop",
                                            "structured_output": {"code": "CAFE"}}
    body = json.loads(server.requests[0].content)
    assert (body["response_format"] == {"type": "json_schema", "json_schema": {"name": "result", "schema": SCHEMA}}
            if kind == "openai" else body["format"] == SCHEMA)


@pytest.mark.parametrize("content", [None, "", "텍스트", "[1]", '{"a": NaN}', '{"a": 1, "a": 2}', '{"a": "\\ud800"}',
                                     '{"a": ' + "[" * 60 + "]" * 60 + "}"])
def test_bad_structured_output_is_refused(kind, content):
    backend, _, _, _ = build(kind, reply_with(reply_text(kind, content)))
    with pytest.raises(BackendError) as info:
        chat(backend, schema=SCHEMA)
    assert str(info.value) == "bad_output"


@pytest.mark.parametrize("content", [None, "", " \n"])
def test_empty_answer_is_refused(kind, content):
    backend, _, _, _ = build(kind, reply_with(reply_text(kind, content)))
    with pytest.raises(BackendError):
        chat(backend)


@pytest.mark.parametrize("arguments", ["{broken", "[1]", None, 3])
def test_unparsable_tool_arguments_are_refused(kind, arguments):
    calls = [{"id": "t1", "function": {"name": "move", "arguments": arguments}}]
    backend, _, _, _ = build(kind, reply_with(reply_text(kind, None, "tool_calls", calls)))
    with pytest.raises(BackendError) as info:
        chat(backend, tools=[TOOL])
    assert str(info.value) == "bad_output"


@pytest.mark.parametrize("engine_id", ["t0", "0", "", None, "a b", "x" * 200])
def test_unusable_tool_call_id_is_replaced(engine_id):
    """t0은 앞 대화에서 쓴 ID. 같은 답 안에서 겹치는 것도 새로 만든다."""
    one = {"id": engine_id, "function": {"name": "move", "arguments": "{}"}}
    backend, _, _, _ = build("openai", reply_with(reply_text("openai", None, "tool_calls", [one, one])))
    ids = [c["id"] for c in chat(backend, HISTORY, tools=[TOOL])["tool_calls"]]
    assert len(set(ids)) == 2 and not {"t0", engine_id} & set(ids)


def test_unknown_finish_reason_is_refused(kind):
    backend, _, _, _ = build(kind, reply_with(reply_text(kind, "x", "content_filter")))
    with pytest.raises(BackendError):
        chat(backend)


@pytest.mark.parametrize("features, kw", [([], {"tools": [TOOL]}), (["tools"], {"schema": SCHEMA}),
                                          (["json_schema"], {"tools": [TOOL]})])
def test_feature_off_by_setting_sends_nothing(kind, features, kw):
    backend, server, _, _ = build(kind, reply_with({}), features=features)
    with pytest.raises(UnsupportedFeature):
        chat(backend, **kw)
    assert server.requests == []


@pytest.mark.parametrize("extra", [{"model": "x"}, {"messages": []}, {"stream": True}, {"tools": []},
                                   {"temperature": 0}, {"response_format": {}}, "text"])
def test_extra_body_cannot_override_request(kind, extra):
    with pytest.raises(ValueError):
        build(kind, reply_with({}), extra_body=extra)


def test_extra_body_is_sent_every_time():
    server = Server(reply_with(reply_text("openai", "ok")))
    chat(openai_backend(server, extra_body={"chat_template_kwargs": {"enable_thinking": False}}))
    assert json.loads(server.requests[0].content)["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.parametrize("features", ["tools", ["web"], [1]])
def test_bad_features_setting(kind, features):
    with pytest.raises(ValueError):
        build(kind, reply_with({}), features=features)


def test_openai_key_only_in_header():
    server = Server(reply_with(OPENAI_REPLY))
    call(openai_backend(server))
    assert server.requests[0].headers["authorization"] == "Bearer k"
    assert b"Bearer" not in server.requests[0].content


def test_openai_without_key_sends_no_auth_header():
    server = Server(reply_with(OPENAI_REPLY))
    call(OpenAiBackend(base_url="http://llm.test/v1", transport=httpx.MockTransport(server)))
    assert "authorization" not in server.requests[0].headers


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


def test_backends_follow_llm_contract():
    assert conforms(OpenAiBackend(base_url="http://x/v1"), LlmEngine)
    assert conforms(OllamaBackend(host="http://x:1"), LlmEngine)
