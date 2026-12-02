"""AI 서버 표준 대화 모양 ↔ 엔진 모양 변환 (D55). 모양만 바꾸고 내용은 바꾸지 않는다.

표준 모양(schemas/v1.py가 검사한 것): 메시지의 tool_calls = [{id, name, arguments(객체)}], 도구 = {name, description, parameters}.
표준 결과: {content, tool_calls, finish_reason(stop·tool_calls·length), structured_output}.

- 도구 인자와 구조화 출력은 JSON 객체로 풀어서 준다. 못 풀면 BACKEND_ERROR("bad_output").
  도구 인자·구조화 출력이 스키마에 맞는지는 AI 서버가 검사한다.
- length로 끝난 출력은 불완전하다. 도구 인자·구조화 출력을 풀지 않고 length 그대로 알린다 (AI 서버가 실패 처리).
- 엔진이 준 도구 호출 ID가 없거나, 규칙에 안 맞거나, 대화 안에서 겹치면 새로 만든다 (ID는 대화에서 고유해야 함).
"""
from __future__ import annotations

import json
import re
import uuid
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from ai_worker.exceptions import BackendError, UnsupportedFeature
from ai_worker.schemas import jsonsafe
from ai_worker.schemas.internal import LlmResponse

TOOLS, JSON_SCHEMA = "tools", "json_schema"
FEATURES = frozenset({TOOLS, JSON_SCHEMA})
_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]{0,127}")
_MAX_DEPTH = 48  # 결과 봉투(몇 단) 안에 다시 들어가도 64단을 넘지 않게
# 설정(extra_body)으로 덮어쓸 수 없는 칸: 요청이 정하거나 워커가 정하는 것
_REQUEST_KEYS = frozenset({"model", "messages", "stream", "stream_options", "tools", "tool_choice", "response_format",
                           "format", "temperature", "top_p", "max_tokens", "max_completion_tokens", "n", "request_id",
                           "kv_transfer_params", "ec_transfer_params"})


def check_extra_body(extra: Mapping[str, Any] | None) -> dict[str, Any]:
    """노드 설정의 모델별 고정 칸 (예: 생각 끄기). 요청 칸을 덮어쓰려 하면 설정 오류."""
    if extra is None:
        return {}
    if not isinstance(extra, Mapping) or _REQUEST_KEYS & extra.keys():
        raise ValueError("bad_extra_body")
    return dict(extra)


def check_features(features: Collection[str] | None) -> frozenset[str]:
    """이 모델이 할 수 있는 기능. 안 적으면 전부."""
    if features is None:
        return FEATURES
    if isinstance(features, str) or not FEATURES.issuperset(features):
        raise ValueError("bad_features")
    return frozenset(features)


def require(features: Collection[str], tools: Sequence[Any], schema: Any) -> None:
    if (tools and TOOLS not in features) or (schema is not None and JSON_SCHEMA not in features):
        raise UnsupportedFeature("feature_not_supported")


def openai_tools(tools: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{"type": "function", "function": dict(t)} for t in tools]


def openai_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        m = dict(m)
        calls = m.pop("tool_calls", None)
        if calls:
            m["tool_calls"] = [{"id": c["id"], "type": "function", "function": {
                "name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}} for c in calls]
        out.append(m)
    return out


def openai_body(messages: Sequence[Mapping[str, Any]], options: Mapping[str, Any], extra: Mapping[str, Any],
                tools: Sequence[Mapping[str, Any]], schema: Mapping[str, Any] | None) -> dict[str, Any]:
    body = {**extra, **options, "messages": openai_messages(messages)}
    if tools:
        body["tools"] = openai_tools(tools)
    if schema is not None:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "result", "schema": dict(schema)}}
    return body


def from_openai(data: Mapping[str, Any], messages: Sequence[Mapping[str, Any]], structured: bool) -> LlmResponse:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise BackendError("bad_response")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise BackendError("bad_response")
    calls = message.get("tool_calls")
    return standard(message.get("content"), [] if calls is None else calls, choices[0].get("finish_reason"),
                    messages, structured)


def ollama_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    names: dict[str, str] = {}
    out = []
    for m in messages:
        m = dict(m)
        calls = m.pop("tool_calls", None)
        if calls:
            names.update((c["id"], c["name"]) for c in calls)
            m["tool_calls"] = [{"function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]
        if m["role"] == "tool":
            m["tool_name"] = names.get(m.pop("tool_call_id"), "")
        if m.get("content") is None:
            m["content"] = ""
        out.append(m)
    return out


def ollama_body(messages: Sequence[Mapping[str, Any]], options: Mapping[str, Any], extra: Mapping[str, Any],
                tools: Sequence[Mapping[str, Any]], schema: Mapping[str, Any] | None) -> dict[str, Any]:
    wire = {("num_predict" if k == "max_tokens" else k): v for k, v in options.items()}
    body = {**extra, "messages": ollama_messages(messages), "options": {**extra.get("options", {}), **wire}}
    if tools:
        body["tools"] = openai_tools(tools)
    if schema is not None:
        body["format"] = dict(schema)
    return body


def from_ollama(data: Mapping[str, Any], messages: Sequence[Mapping[str, Any]], structured: bool) -> LlmResponse:
    message = data.get("message")
    if data.get("done") is not True or not isinstance(message, dict):
        raise BackendError("bad_response")
    calls = message.get("tool_calls")
    return standard(message.get("content"), [] if calls is None else calls, data.get("done_reason"), messages, structured)


def standard(content: Any, calls: Any, reason: Any, messages: Sequence[Mapping[str, Any]],
             structured: bool) -> LlmResponse:
    if not (content is None or isinstance(content, str)) or not isinstance(calls, list):
        raise BackendError("bad_response")
    if reason == "length":
        return _result(content, [], "length", None)
    if reason not in ("stop", "tool_calls"):
        raise BackendError("bad_response")
    if structured:
        if calls:
            raise BackendError("bad_output")
        return _result(None, [], "stop", _object(content))
    if calls:
        return _result(content, _calls(calls, messages), "tool_calls", None)
    if reason == "tool_calls" or content is None or not content.strip():
        raise BackendError("bad_output")
    return _result(content, [], "stop", None)


def _result(content: str | None, calls: list[dict[str, Any]], reason: str, structured: Any) -> LlmResponse:
    return LlmResponse({"content": content, "tool_calls": calls, "finish_reason": reason,
                        "structured_output": structured})


def _calls(calls: list[Any], messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    seen = {c["id"] for m in messages for c in m.get("tool_calls") or ()}
    out = []
    for call in calls:
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict):
            raise BackendError("bad_output")
        name, call_id = function.get("name"), call.get("id")
        if not isinstance(name, str) or not _IDENTIFIER_RE.fullmatch(name):
            raise BackendError("bad_output")
        if not isinstance(call_id, str) or not _IDENTIFIER_RE.fullmatch(call_id) or call_id in seen:
            call_id = f"call_{uuid.uuid4().hex}"
        seen.add(call_id)
        out.append({"id": call_id, "name": name, "arguments": _object(function.get("arguments"))})
    return out


def _object(value: Any) -> dict[str, Any]:
    """JSON 객체로 푼다. 결과 큐로 못 보낼 값(NaN·중복 키·깊은 중첩 등)은 실패."""
    if isinstance(value, dict):  # Ollama는 이미 객체로 준다. 같은 검사를 거치게 글자로 되돌린다
        value = json.dumps(value)
    if not isinstance(value, str) or jsonsafe.too_deep(value, _MAX_DEPTH):
        raise BackendError("bad_output")
    try:
        parsed = jsonsafe.loads(value)
    except jsonsafe.NotJson:
        raise BackendError("bad_output") from None
    if (parsed.duplicated or parsed.bad_number or not isinstance(parsed.data, dict)
            or jsonsafe.has_bad_string(parsed.data)):
        raise BackendError("bad_output")
    return parsed.data
