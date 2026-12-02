import hashlib
import json
import uuid

import pytest

from ai_worker.schemas.errors import ErrorCode
from ai_worker.schemas.internal import (
    Choice, Failure, FormatError, JeffRequest, JeffScore, LlmRequest, LlmResponse, Success,
)
from ai_worker.schemas.v1 import V1Codec

EXP = 1763380000
REPLY_TO = "https://sqs.example/fintris-results"


def rid(name):
    """이름마다 늘 같은 소문자 UUIDv4 (테스트에서 요청을 구분하는 용도)."""
    return str(uuid.UUID(bytes=hashlib.md5(name.encode()).digest(), version=4))


R1, R2 = rid("r-1"), rid("r-2")


def _msg(task, request_id, model, payload, over):
    over = dict(over)
    payload = over.pop("payload", payload)
    if isinstance(payload, dict):
        payload = {"model": over.pop("model", model), **payload}
    return {"version": 1, "task": task, "request_id": request_id, "expires_at": EXP, "reply_to": REPLY_TO,
            "payload": payload, **over}


def jeff_msg(**over):
    return _msg("jeff.decide", R1, "jeff-fintris",
                {"state": {"merchant_or_payee": "명동칼국수", "amount": 9000},
                 "choices": [{"id": "slm", "description": "모델이 분류"}, {"id": "ask", "description": "사용자에게 묻기"}],
                 "instructions": "지시문"}, over)


def llm_msg(**over):
    return _msg("llm.chat", R2, "Qwen/Qwen3-8B",
                {"messages": [{"role": "user", "content": "안녕"}],
                 "options": {"temperature": 0.2}}, over)


USER = [{"role": "user", "content": "안녕"}]


def tool(**over):
    return {"name": "get_blocks", "description": "블록 조회", "parameters": {"type": "object"}, **over}


PAIR = [{"id": "a", "description": "가"}, {"id": "b", "description": "나"}]


def codec(task, **limits):
    return V1Codec(task, reply_to=REPLY_TO, **limits)


jeff = codec("jeff")
llm = codec("llm")


def test_decode_jeff():
    req = jeff.decode(json.dumps(jeff_msg()))
    assert isinstance(req, JeffRequest)
    assert req.meta.request_id == R1 and req.meta.expires_at == EXP and req.model == "jeff-fintris"
    assert req.choices == (Choice("slm", "모델이 분류"), Choice("ask", "사용자에게 묻기"))
    assert req.instructions == "지시문" and req.options == {}
    assert not hasattr(req, "reply_to")


def test_decode_llm_fills_protocol_defaults():
    req = llm.decode(json.dumps(llm_msg()))
    assert isinstance(req, LlmRequest)
    assert req.options == {"temperature": 0.2, "max_tokens": 1024, "top_p": 1}
    assert req.messages == ({"role": "user", "content": "안녕"},) and req.tools == () and req.schema is None


@pytest.mark.parametrize("body", ["not json", "[1, 2]", '"text"', '{"request_id": NaN}', "[" * 100000 + "]" * 100000],
                         ids=["text", "array", "string", "nan-id", "deep-nesting"])
def test_unreadable_has_no_id(body):
    out = jeff.decode(body)
    assert isinstance(out, FormatError) and out.request_id is None


def test_too_large_is_rejected_before_parsing():
    small = codec("jeff", max_body_bytes=50)
    out = small.decode(json.dumps(jeff_msg()))
    assert out == FormatError("too_large")


@pytest.mark.parametrize("bad_id", [None, "", 123, "r-1", "a" * 129, R1.upper(), R1.replace("-", ""), R1[:14] + "1" + R1[15:], "has space", "줄바꿈\n", "금액9000원"])
def test_bad_request_id_is_not_trusted(bad_id):
    out = jeff.decode(json.dumps(jeff_msg(request_id=bad_id)))
    assert out == FormatError("bad_request_id")


def test_duplicate_request_id_is_not_trusted():
    body = '{"request_id": "victim", "request_id": "r-1", "version": 1}'
    assert jeff.decode(body) == FormatError("bad_request_id")


def test_duplicate_other_key_keeps_id():
    body = json.dumps(jeff_msg())[:-1] + ', "version": 1}'
    assert jeff.decode(body) == FormatError("duplicate_key", R1)


@pytest.mark.parametrize("over, reason", [
    ({"version": 2}, "bad_version"),
    ({"version": True}, "bad_version"),
    ({"task": None}, "bad_task"),
    ({"extra": 1}, "unknown_field"),
    ({"model": "outside"} | {"payload": []}, "unknown_field"),
    ({"expires_at": EXP + 0.5}, "bad_expires_at"),
    ({"expires_at": 0}, "bad_expires_at"),
    ({"expires_at": -1}, "bad_expires_at"),
    ({"expires_at": True}, "bad_expires_at"),
    ({"expires_at": "1763380000"}, "bad_expires_at"),
    ({"model": None}, "bad_model"),
    ({"model": " "}, "bad_model"),
    ({"payload": []}, "bad_payload"),
])
def test_format_errors_keep_id(over, reason):
    out = jeff.decode(json.dumps(jeff_msg(**over)))
    assert out == FormatError(reason, R1)


@pytest.mark.parametrize("number", ["1e400", "-1e400", "9" * 4301, "1" + "0" * 309, str(2**63),
                                    "NaN", "Infinity", "-Infinity"],
                         ids=["inf", "-inf", "int-4301-digits", "int-overflows-float", "int-over-int64",
                              "nan", "infinity", "-infinity"])
@pytest.mark.parametrize("where", ["expires_at", "options", "state", "messages"])
def test_bad_numbers_anywhere_keep_id(number, where):
    if where in ("expires_at", "options"):
        msg = llm_msg(expires_at="X") if where == "expires_at" else llm_msg(
            payload={"messages": [{"role": "user", "content": "x"}], "options": {"temperature": "X"}})
        c, request_id = llm, R2
    elif where == "state":
        msg = jeff_msg(payload={"state": {"amount": "X"}, "choices": PAIR})
        c, request_id = jeff, R1
    else:
        msg = llm_msg(payload={"messages": [{"role": "user", "content": [{"n": "X"}]}]})
        c, request_id = llm, R2
    body = json.dumps(msg).replace('"X"', number)  # json 숫자 토큰으로 바꿔 넣기
    assert c.decode(body) == FormatError("bad_number", request_id)


def test_nan_with_duplicate_id_still_untrusted():
    body = '{"request_id": "victim", "request_id": "r-1", "version": NaN}'
    assert jeff.decode(body) == FormatError("bad_request_id")


def test_int64_edge_is_accepted():
    body = json.dumps(llm_msg(payload={"messages": USER, "tools": [
        tool(parameters={"type": "object", "maxProperties": 2**63 - 1, "x": -(2**63 - 1)})]}))
    assert isinstance(llm.decode(body), LlmRequest)


@pytest.mark.parametrize("payload, reason", [
    ({"choices": PAIR}, "bad_state"),
    ({"state": "문자열", "choices": PAIR}, "bad_state"),
    ({"state": {"x": 1}, "choices": []}, "bad_choices"),
    ({"state": {"x": 1}, "choices": PAIR[:1]}, "bad_choices"),
    ({"state": {"x": 1}, "choices": [PAIR[0], PAIR[0]]}, "bad_choices"),
    ({"state": {"x": 1}, "choices": [PAIR[0], {"id": "b"}]}, "bad_choices"),
    ({"state": {"x": 1}, "choices": [PAIR[0], {"id": "b", "description": " "}]}, "bad_choices"),
    ({"state": {"x": 1}, "choices": [PAIR[0], {"id": "1b", "description": "x"}]}, "bad_choices"),
    ({"state": {"x": 1}, "choices": [PAIR[0], {"id": "b", "text": "옛 칸"}]}, "bad_choices"),
    ({"state": {"x": 1}, "choices": PAIR, "instructions": 1}, "bad_instructions"),
    ({"state": {"x": 1}, "choices": PAIR, "instructions": ""}, "bad_instructions"),
    ({"state": {"x": 1}, "choices": PAIR, "options": {}}, "unknown_field"),
    ({"input": {"x": 1}, "choices": PAIR}, "unknown_field"),
])
def test_jeff_payload_errors(payload, reason):
    assert jeff.decode(json.dumps(jeff_msg(payload=payload))) == FormatError(reason, R1)


CALL = {"id": "call_1", "name": "get_blocks", "arguments": {}}
ASK = {"role": "assistant", "content": None, "tool_calls": [CALL]}
ANSWER = {"role": "tool", "tool_call_id": "call_1", "content": "{}"}


def test_tool_round_trip_conversation_is_accepted():
    req = llm.decode(json.dumps(llm_msg(payload={"messages": [*USER, ASK, ANSWER], "tools": [tool()]})))
    assert isinstance(req, LlmRequest) and req.messages[1] == ASK and req.tools == (tool(),)


@pytest.mark.parametrize("messages", [
    [], "hi", ["text"], [{"content": "no role"}],
    [{"role": "user", "content": "  "}], [{"role": "user", "content": [{"type": "text", "text": "x"}]}],
    [{"role": "user", "content": "x", "images": ["C:/secret.png"]}], [{"role": "developer", "content": "x"}],
    [{"role": "assistant", "content": None}], [{"role": "assistant", "content": "", "tool_calls": []}],
    [*USER, ANSWER],                                # 부르지 않은 도구의 결과
    [*USER, ASK],                                   # 결과가 아직 없음
    [*USER, ASK, *USER, ANSWER],                    # 결과 전에 다음 말
    [*USER, ASK, ANSWER, ANSWER],                   # 같은 결과 두 번
    [*USER, ASK, ANSWER, ASK, ANSWER],              # 같은 호출 ID 재사용
    [*USER, {**ASK, "tool_calls": [{**CALL, "arguments": "{}"}]}, ANSWER],
    [*USER, {**ASK, "tool_calls": [{**CALL, "id": "1x"}]}, {**ANSWER, "tool_call_id": "1x"}],
])
def test_llm_message_errors(messages):
    assert llm.decode(json.dumps(llm_msg(payload={"messages": messages}))) == FormatError("bad_messages", R2)


@pytest.mark.parametrize("extra, reason", [
    ({"tools": {}}, "bad_tools"), ({"tools": [tool(), tool()]}, "bad_tools"),
    ({"tools": [tool(name="1bad")]}, "bad_tools"), ({"tools": [tool(description=" ")]}, "bad_tools"),
    ({"tools": [tool(parameters={"type": "array"})]}, "bad_tools"), ({"tools": [tool(extra=1)]}, "bad_tools"),
    ({"tools": None}, "bad_tools"),
    ({"options": {"seed": 1}}, "bad_options"), ({"options": {"temperature": True}}, "bad_options"),
    ({"options": {"temperature": 2.1}}, "bad_options"), ({"options": {"top_p": 0}}, "bad_options"),
    ({"options": {"max_tokens": 0}}, "bad_options"), ({"options": {"max_tokens": 1.0}}, "bad_options"),
    ({"options": {"max_tokens": 32769}}, "bad_options"), ({"options": None}, "bad_options"),
    ({"response_format": {"type": "json_object"}}, "bad_response_format"),
    ({"response_format": {"type": "json_schema", "schema": {"type": "array"}}}, "bad_response_format"),
    ({"chat_template_kwargs": {}}, "unknown_field"),
])
def test_llm_payload_errors(extra, reason):
    assert llm.decode(json.dumps(llm_msg(payload={"messages": USER, **extra}))) == FormatError(reason, R2)


def test_response_format_null_and_schema():
    assert llm.decode(json.dumps(llm_msg(payload={"messages": USER, "response_format": None}))).schema is None
    fmt = {"type": "json_schema", "schema": {"type": "object"}}
    assert llm.decode(json.dumps(llm_msg(payload={"messages": USER, "response_format": fmt}))).schema == {"type": "object"}
    both = llm_msg(payload={"messages": USER, "response_format": fmt, "tools": [tool()]})
    assert llm.decode(json.dumps(both)) == FormatError("tools_with_schema", R2, ErrorCode.UNSUPPORTED_FEATURE)


def test_encode_jeff_success():
    out = json.loads(jeff.encode(Success(R1, "node-a", "jeff-fintris", JeffScore({"slm": 0.83, "ask": 0.17}), EXP)))
    assert out == {"version": 1, "request_id": R1, "ok": True,
                   "result": {"choice": "slm", "probabilities": {"slm": 0.83, "ask": 0.17}}, "error": None}


def test_encode_llm_result_is_passed_as_is():
    response = {"content": None, "tool_calls": [CALL], "finish_reason": "tool_calls", "structured_output": None}
    assert json.loads(llm.encode(Success(R2, "node-b", "m", LlmResponse(response))))["result"] == response


@pytest.mark.parametrize("code, wire, retryable", [
    (ErrorCode.BACKEND_UNAVAILABLE, "MODEL_UNAVAILABLE", True),
    (ErrorCode.TIMEOUT, "MODEL_TIMEOUT", True),
    (ErrorCode.MODEL_NOT_SERVED, "UNSUPPORTED_MODEL", False),
    (ErrorCode.BAD_REQUEST, "INVALID_PAYLOAD", False),
    (ErrorCode.BACKEND_ERROR, "INFERENCE_FAILED", False),
    (ErrorCode.EXPIRED_REQUEST, "EXPIRED_REQUEST", False),
    (ErrorCode.UNSUPPORTED_TASK, "UNSUPPORTED_TASK", False),
    (ErrorCode.UNSUPPORTED_FEATURE, "UNSUPPORTED_FEATURE", False),
])
def test_encode_failure(code, wire, retryable):
    out = json.loads(jeff.encode(Failure(R1, "node-a", code, "secret-model", float(EXP))))
    message = out["error"].pop("message")
    assert out == {"version": 1, "request_id": R1, "ok": False, "result": None,
                   "error": {"code": wire, "retryable": retryable}}
    assert message.strip() and "secret-model" not in message


def test_every_error_code_can_be_sent():
    for code in ErrorCode:
        assert json.loads(jeff.encode(Failure(R1, "n", code)))["error"]["code"]


def test_encode_rejects_nan():
    with pytest.raises(ValueError):
        jeff.encode(Success(R1, "n", "m", JeffScore({"a": float("nan")})))


# 바깥 객체(1) → payload(2) → tools 배열(3) → 도구(4) → parameters(5) → 그 안에 배열을 더 쌓는다
@pytest.mark.parametrize("depth, too_deep", [(64, False), (65, True), (1100, True)])
def test_depth_limit_is_fixed_not_recursion_limit(depth, too_deep):
    extra = depth - 5
    nested = "[" * extra + "]" * extra
    body = json.dumps(llm_msg(payload={
        "messages": USER, "tools": [tool(parameters={"type": "object", "n": "X"})]})).replace('"X"', nested)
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
    assert llm.decode(body) == FormatError("bad_string", R2)


def test_surrogate_pair_escape_is_fine():
    body = json.dumps(llm_msg(payload={"messages": [{"role": "user", "content": "X"}]})).replace('"X"', '"\\ud83d\\ude00"')
    assert "\\ud83d\\ude00" in body  # 실제 이모지가 아니라 JSON 이스케이프 쌍
    req = llm.decode(body)
    assert isinstance(req, LlmRequest) and req.messages[0]["content"] == "\U0001F600"


def test_encode_is_compact():
    text = jeff.encode(Success(R1, "n", "m", JeffScore({"a": 1.0, "b": 0.0})))
    assert ", " not in text and '": ' not in text


def test_oversized_success_becomes_sendable_failure():
    c = codec("llm", max_result_bytes=2048)
    big = Success(R2, "node-b", "m", LlmResponse({"pad": "x" * 5000}), EXP)
    text = c.encode(big)
    out = json.loads(text)
    assert len(text.encode("utf-8")) <= 2048
    assert out["ok"] is False and out["error"]["code"] == "INFERENCE_FAILED" and out["request_id"] == R2


def test_size_is_counted_in_utf8_bytes():
    c = codec("llm", max_result_bytes=2048)
    korean = Success(R2, "n", "m", LlmResponse({"t": "가" * 700}))   # 700자 = 2100바이트 > 2048 (글자 수로는 안 넘음)
    assert json.loads(c.encode(korean))["ok"] is False
    fits = Success(R2, "n", "m", LlmResponse({"t": "가" * 500}))
    assert json.loads(c.encode(fits))["ok"] is True


def test_max_length_failure_envelope_fits_minimum_limit():
    c = codec("llm", max_result_bytes=1024)
    longest = Success(R2, "n" * 128, "m" * 128, LlmResponse({"pad": "x" * 5000}), 9.99e15)
    text = c.encode(longest)
    assert len(text.encode("utf-8")) <= 1024 and json.loads(text)["ok"] is False


@pytest.mark.parametrize("bad_id", ["r-1", "r 1", R1.upper()])
def test_out_of_contract_id_is_a_bug_not_a_message(bad_id):
    with pytest.raises(ValueError):
        llm.encode(Failure(bad_id, "node", ErrorCode.TIMEOUT))


@pytest.mark.parametrize("bad", [None, "", 1, REPLY_TO + "/", REPLY_TO.upper(), " " + REPLY_TO,
                                 "https://sqs.example/attacker-queue"])
def test_reply_to_must_match_exactly(bad):
    """다른 곳으로 답하라는 요청은 ID가 멀쩡해도, 다른 칸이 틀려도 답할 수 없는 요청이다."""
    assert jeff.decode(json.dumps(jeff_msg(reply_to=bad))) == FormatError("bad_reply_to")
    assert jeff.decode(json.dumps(jeff_msg(reply_to=bad, version=9))) == FormatError("bad_reply_to")


def test_missing_or_repeated_reply_to_is_not_trusted():
    msg = jeff_msg()
    del msg["reply_to"]
    assert jeff.decode(json.dumps(msg)) == FormatError("bad_reply_to")
    body = json.dumps(jeff_msg())[:-1] + f', "reply_to": "{REPLY_TO}"}}'
    assert jeff.decode(body) == FormatError("bad_reply_to")


@pytest.mark.parametrize("task", ["llm.chat", "jeff", "other"])
def test_other_task_is_unsupported_not_invalid(task):
    out = jeff.decode(json.dumps(jeff_msg(task=task)))
    assert out == FormatError("wrong_task", R1, ErrorCode.UNSUPPORTED_TASK)


def test_old_format_is_not_answered():
    old = {"v": 1, "task": "jeff", "request_id": "r-1", "model": "jeff-fintris", "expires_at": 1.0, "payload": {}}
    assert jeff.decode(json.dumps(old)) == FormatError("bad_request_id")


@pytest.mark.parametrize("model", ["my model", "모델", "m" * 129])
def test_unusable_alias_is_unsupported_model_not_invalid(model):
    out = llm.decode(json.dumps(llm_msg(model=model)))
    assert out == FormatError("unknown_model", R2, ErrorCode.MODEL_NOT_SERVED)


@pytest.mark.parametrize("probabilities, choice", [({"slm": 0.4, "ask": 0.6}, "ask"), ({"slm": 0.5, "ask": 0.5}, "slm")])
def test_jeff_choice_is_the_highest_probability(probabilities, choice):
    result = json.loads(jeff.encode(Success(R1, "n", "m", JeffScore(probabilities))))["result"]
    assert result == {"choice": choice, "probabilities": probabilities}  # 확률은 그대로
