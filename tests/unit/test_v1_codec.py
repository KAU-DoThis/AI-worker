import json

import pytest

from ai_worker.schemas.errors import ErrorCode
from ai_worker.schemas.internal import (
    Choice, Failure, FormatError, JeffRequest, JeffScore, LlmRequest, LlmResponse, Success,
)
from ai_worker.schemas.v1 import V1Codec

EXP = 1763380000.0


def jeff_msg(**over):
    msg = {"v": 1, "task": "jeff", "request_id": "r-1", "model": "jeff-fintris", "expires_at": EXP,
           "reply_to": "https://sqs.example/attacker-queue",
           "payload": {"input": {"merchant_or_payee": "명동칼국수", "amount": 9000},
                       "choices": [{"id": "slm", "text": "모델이 분류"}, {"id": "ask", "text": "사용자에게 묻기"}],
                       "instructions": "지시문"}}
    msg.update(over)
    return msg


def llm_msg(**over):
    msg = {"v": 1, "task": "llm", "request_id": "r-2", "model": "Qwen/Qwen3-8B", "expires_at": EXP,
           "payload": {"messages": [{"role": "user", "content": "안녕"}],
                       "options": {"temperature": 0.2, "tools": [{"type": "function"}]}}}
    msg.update(over)
    return msg


jeff = V1Codec("jeff")
llm = V1Codec("llm")


def test_decode_jeff():
    req = jeff.decode(json.dumps(jeff_msg()))
    assert isinstance(req, JeffRequest)
    assert req.meta.request_id == "r-1" and req.meta.expires_at == EXP and req.model == "jeff-fintris"
    assert req.choices == (Choice("slm", "모델이 분류"), Choice("ask", "사용자에게 묻기"))
    assert req.instructions == "지시문" and req.options == {}
    assert not hasattr(req, "reply_to")


def test_decode_llm_passes_options_untouched():
    req = llm.decode(json.dumps(llm_msg()))
    assert isinstance(req, LlmRequest)
    assert req.options == {"temperature": 0.2, "tools": [{"type": "function"}]}
    assert req.messages == ({"role": "user", "content": "안녕"},)


@pytest.mark.parametrize("body", ["not json", "[1, 2]", '"text"', '{"request_id": NaN}', "[" * 100000 + "]" * 100000],
                         ids=["text", "array", "string", "nan-id", "deep-nesting"])
def test_unreadable_has_no_id(body):
    out = jeff.decode(body)
    assert isinstance(out, FormatError) and out.request_id is None


def test_too_large_is_rejected_before_parsing():
    small = V1Codec("jeff", max_body_bytes=50)
    out = small.decode(json.dumps(jeff_msg()))
    assert out == FormatError("too_large")


@pytest.mark.parametrize("bad_id", [None, "", 123, "a" * 129, "has space", "줄바꿈\n", "금액9000원"])
def test_bad_request_id_is_not_trusted(bad_id):
    out = jeff.decode(json.dumps(jeff_msg(request_id=bad_id)))
    assert out == FormatError("bad_request_id")


def test_duplicate_request_id_is_not_trusted():
    body = '{"request_id": "victim", "request_id": "r-1", "v": 1}'
    assert jeff.decode(body) == FormatError("bad_request_id")


def test_duplicate_other_key_keeps_id():
    body = json.dumps(jeff_msg())[:-1] + ', "model": "other"}'
    assert jeff.decode(body) == FormatError("duplicate_key", "r-1")


@pytest.mark.parametrize("over, reason", [
    ({"v": 2}, "bad_version"),
    ({"v": True}, "bad_version"),
    ({"task": "llm"}, "wrong_task"),
    ({"expires_at": 0}, "bad_expires_at"),
    ({"expires_at": -1}, "bad_expires_at"),
    ({"expires_at": True}, "bad_expires_at"),
    ({"expires_at": "1763380000"}, "bad_expires_at"),
    ({"model": None}, "bad_model"),
    ({"model": "../../etc/passwd x"}, "bad_model"),
    ({"payload": []}, "bad_payload"),
])
def test_format_errors_keep_id(over, reason):
    out = jeff.decode(json.dumps(jeff_msg(**over)))
    assert out == FormatError(reason, "r-1")


@pytest.mark.parametrize("number", ["1e400", "-1e400", "9" * 4301, "1" + "0" * 309, str(2**63),
                                    "NaN", "Infinity", "-Infinity"],
                         ids=["inf", "-inf", "int-4301-digits", "int-overflows-float", "int-over-int64",
                              "nan", "infinity", "-infinity"])
@pytest.mark.parametrize("where", ["expires_at", "options", "input", "messages"])
def test_bad_numbers_anywhere_keep_id(number, where):
    if where in ("expires_at", "options"):
        msg = llm_msg(expires_at="X") if where == "expires_at" else llm_msg(
            payload={"messages": [{"role": "user", "content": "x"}], "options": {"temperature": "X"}})
        codec, rid = llm, "r-2"
    elif where == "input":
        msg = jeff_msg(payload={"input": {"amount": "X"}, "choices": [{"id": "a"}]})
        codec, rid = jeff, "r-1"
    else:
        msg = llm_msg(payload={"messages": [{"role": "user", "content": [{"n": "X"}]}]})
        codec, rid = llm, "r-2"
    body = json.dumps(msg).replace('"X"', number)  # json 숫자 토큰으로 바꿔 넣기
    assert codec.decode(body) == FormatError("bad_number", rid)


def test_nan_with_duplicate_id_still_untrusted():
    body = '{"request_id": "victim", "request_id": "r-1", "v": NaN}'
    assert jeff.decode(body) == FormatError("bad_request_id")


def test_int64_edge_is_accepted():
    body = json.dumps(llm_msg(payload={"messages": [{"role": "user", "content": "x"}],
                                       "options": {"seed": 2**63 - 1, "t": -(2**63 - 1)}}))
    assert isinstance(llm.decode(body), LlmRequest)


@pytest.mark.parametrize("payload, reason", [
    ({"input": {}, "choices": [{"id": "a"}]}, "bad_input"),
    ({"input": "문자열", "choices": [{"id": "a"}]}, "bad_input"),
    ({"input": {"x": 1}, "choices": []}, "bad_choices"),
    ({"input": {"x": 1}, "choices": [{"id": "a"}, {"id": "a"}]}, "bad_choices"),
    ({"input": {"x": 1}, "choices": [{"id": "a", "text": 3}]}, "bad_choices"),
    ({"input": {"x": 1}, "choices": [{"id": "a"}], "instructions": 1}, "bad_instructions"),
    ({"input": {"x": 1}, "choices": [{"id": "a"}], "options": []}, "bad_options"),
])
def test_jeff_payload_errors(payload, reason):
    assert jeff.decode(json.dumps(jeff_msg(payload=payload))) == FormatError(reason, "r-1")


@pytest.mark.parametrize("messages", [[], "hi", [{"content": "no role"}], ["text"]])
def test_llm_message_errors(messages):
    out = llm.decode(json.dumps(llm_msg(payload={"messages": messages})))
    assert out == FormatError("bad_messages", "r-2")


def test_encode_jeff_success_is_probabilities_only():
    out = json.loads(jeff.encode(Success("r-1", "node-a", "jeff-fintris", JeffScore({"slm": 0.83, "ask": 0.17}), EXP)))
    assert out == {"v": 1, "request_id": "r-1", "ok": True, "node_id": "node-a", "model": "jeff-fintris",
                   "result": {"probabilities": {"slm": 0.83, "ask": 0.17}}, "error": None,
                   "retryable": False, "expires_at": EXP}


def test_encode_llm_keeps_tool_calls():
    response = {"choices": [{"message": {"role": "assistant", "tool_calls": [{"id": "t1"}]}}], "usage": {"x": 1}}
    out = json.loads(llm.encode(Success("r-2", "node-b", "m", LlmResponse(response))))
    assert out["result"] == response and out["expires_at"] is None


@pytest.mark.parametrize("code, retryable", [(ErrorCode.TIMEOUT, True), (ErrorCode.BAD_REQUEST, False)])
def test_encode_failure(code, retryable):
    out = json.loads(jeff.encode(Failure("r-1", "node-a", code)))
    assert out["ok"] is False and out["result"] is None and out["model"] is None
    assert out["error"] == {"code": code.value} and out["retryable"] is retryable


def test_encode_rejects_nan():
    with pytest.raises(ValueError):
        jeff.encode(Success("r-1", "n", "m", JeffScore({"a": float("nan")})))


# 바깥 객체(1) → payload(2) → messages 배열(3) → 메시지 객체(4) → 그 안에 배열을 더 쌓는다
@pytest.mark.parametrize("depth, too_deep", [(64, False), (65, True), (1100, True)])
def test_depth_limit_is_fixed_not_recursion_limit(depth, too_deep):
    extra = depth - 4
    nested = "[" * extra + "]" * extra
    body = ('{"v": 1, "task": "llm", "request_id": "r-2", "model": "m", "expires_at": 1763380000.0, '
            '"payload": {"messages": [{"role": "user", "n": %s}]}}' % nested)
    out = llm.decode(body)
    if too_deep:
        assert out == FormatError("too_deep")
    else:
        assert isinstance(out, LlmRequest)


def test_brackets_inside_strings_do_not_count():
    body = json.dumps(llm_msg(payload={"messages": [{"role": "user", "content": "[" * 500 + '\\"{' * 100}]}))
    assert isinstance(llm.decode(body), LlmRequest)


@pytest.mark.parametrize("content", [r'"\ud800"', r'"\udfff"', r'"a\ud800b"', r'"ok", "\udfff": 1'],
                         ids=["high", "low", "middle", "in-key"])
def test_lone_surrogate_escape_keeps_id(content):
    body = json.dumps(llm_msg(payload={"messages": [{"role": "user", "content": "X"}]})).replace('"X"', content)
    assert llm.decode(body) == FormatError("bad_string", "r-2")


def test_surrogate_pair_escape_is_fine():
    body = json.dumps(llm_msg(payload={"messages": [{"role": "user", "content": "X"}]})).replace('"X"', '"\\ud83d\\ude00"')
    assert "\\ud83d\\ude00" in body  # 실제 이모지가 아니라 JSON 이스케이프 쌍
    req = llm.decode(body)
    assert isinstance(req, LlmRequest) and req.messages[0]["content"] == "\U0001F600"


def test_encode_is_compact():
    text = jeff.encode(Success("r-1", "n", "m", JeffScore({"a": 1.0, "b": 0.0})))
    assert ", " not in text and '": ' not in text


def test_oversized_success_becomes_sendable_failure():
    codec = V1Codec("llm", max_result_bytes=2048)
    big = Success("r-2", "node-b", "m", LlmResponse({"pad": "x" * 5000}), EXP)
    text = codec.encode(big)
    out = json.loads(text)
    assert len(text.encode("utf-8")) <= 2048
    assert out["ok"] is False and out["error"] == {"code": "BACKEND_ERROR"} and out["retryable"] is False
    assert out["request_id"] == "r-2" and out["model"] == "m" and out["expires_at"] == EXP


def test_size_is_counted_in_utf8_bytes():
    codec = V1Codec("llm", max_result_bytes=2048)
    korean = Success("r-2", "n", "m", LlmResponse({"t": "가" * 700}))   # 700자 = 2100바이트 > 2048 (글자 수로는 안 넘음)
    assert json.loads(codec.encode(korean))["ok"] is False
    fits = Success("r-2", "n", "m", LlmResponse({"t": "가" * 500}))
    assert json.loads(codec.encode(fits))["ok"] is True


def test_max_length_failure_envelope_fits_minimum_limit():
    codec = V1Codec("llm", max_result_bytes=1024)
    longest = Success("r" * 128, "n" * 128, "m" * 128, LlmResponse({"pad": "x" * 5000}), 9.99e15)
    text = codec.encode(longest)
    assert len(text.encode("utf-8")) <= 1024 and json.loads(text)["ok"] is False


@pytest.mark.parametrize("result", [
    Success("r-1", "n" * 2000, "m", JeffScore({"a": 1.0})),
    Failure("r-1", "n" * 129, ErrorCode.TIMEOUT),
    Failure("r 1", "node", ErrorCode.TIMEOUT),
    Failure("r-1", "node", ErrorCode.TIMEOUT, model="bad model"),
    Failure("r-1", "node", ErrorCode.TIMEOUT, expires_at=float("inf")),
], ids=["long-node-success", "long-node-failure", "bad-id", "bad-model", "inf-expiry"])
def test_out_of_contract_envelope_is_a_bug_not_a_message(result):
    with pytest.raises(ValueError):
        V1Codec("llm").encode(result)
