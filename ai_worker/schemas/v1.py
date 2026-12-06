"""AI 서버 메시지 형식 v1 ↔ 내부 변환. MessageCodec 모양을 따르되 contracts는 import하지 않는다. (2단계)

기준 = AI 서버 레포 docs/WORKER_PROTOCOL.md (refactoring-ai-server c5347ad). 겉봉투·오류·reply_to는 그 문서대로.
payload와 result 모양도 그 문서대로다.

답은 request_id(소문자 UUIDv4)와 reply_to(설정의 결과 큐와 글자까지 같음)를 **둘 다** 믿을 수 있을 때만 한다.
하나라도 아니면 FormatError에 ID를 싣지 않는다.

메시지는 신뢰할 수 없는 입력이다. json만 쓰고(pickle·eval 없음), 크기·중복 키·NaN·깊은 중첩을 형식 오류로 막는다.
"""
from __future__ import annotations

import json
import re
from typing import Any

from . import jsonsafe
from .errors import RETRYABLE, ErrorCode
from .internal import (
    JEFF,
    LLM,
    SEARCH,
    Choice,
    Failure,
    FormatError,
    InferenceRequest,
    InferenceResult,
    JeffRequest,
    JeffScore,
    LlmRequest,
    LlmResponse,
    RequestMeta,
    SearchRequest,
    SearchResult,
    Success,
    TaskKind,
)

VERSION = 1
DEFAULT_MAX_BODY_BYTES = 256 * 1024  # SQS 메시지 상한. 실제 값은 설정·큐 약속으로 (승현과 합의)
DEFAULT_MAX_RESULT_BYTES = 256 * 1024  # 결과 큐 메시지 상한
MAX_DEPTH = 64  # 객체·배열 중첩 상한. 넘으면 request_id도 믿지 않는다 (파서 재귀 한계에 기대지 않음)

# 로그에 남는 칸이라 글자 종류·길이를 묶는다 (원칙 17). ID는 프로토콜 규칙, 나머지는 워커 규칙.
_ID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")
_MODEL_RE = re.compile(r"[A-Za-z0-9._:/-]{1,128}")
_REQUEST_KEYS = frozenset({"version", "request_id", "task", "payload", "reply_to", "expires_at"})
_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]{0,127}")
_JEFF_KEYS = frozenset({"model", "state", "choices", "instructions"})
_LLM_KEYS = frozenset({"model", "messages", "tools", "options", "response_format"})
_LLM_OPTION_DEFAULTS = {"temperature": 0.3, "max_tokens": 1024, "top_p": 1}
_TASKS = {JEFF: "jeff.decide", LLM: "llm.chat"}
# 검색 큐 하나에 두 작업 (D60, 잠정: AI 서버에 검색이 생기면 승현 형식에 맞춘다). 안쪽 칸 = shs-search API 칸 이름 그대로
_SEARCH_TASKS = {"search.query": "query", "search.fetch": "fetch"}
_QUERY_KEYS = frozenset({"model", "q", "language", "categories", "pageno", "time_range", "safesearch", "engines"})
_QUERY_TEXT = ("language", "categories", "time_range", "engines")  # 있으면 비지 않은 글자. 값은 검색 서버가 판단
_FETCH_KEYS = frozenset({"model", "url", "urls", "format", "max_chars"})
_FETCH_FORMATS = frozenset({"markdown", "txt"})
MAX_FETCH_URLS = 5      # /fetch/batch 상한 (명세)

# 안쪽 오류 코드 → 프로토콜 코드와 진단 문장. 문장은 고정이다 (요청 내용·엔진 문구를 싣지 않음, 원칙 17).
_ERRORS = {
    ErrorCode.BACKEND_UNAVAILABLE: ("MODEL_UNAVAILABLE", "Model is temporarily unavailable."),
    ErrorCode.TIMEOUT: ("MODEL_TIMEOUT", "Model timed out."),
    ErrorCode.MODEL_NOT_SERVED: ("UNSUPPORTED_MODEL", "This worker does not serve the requested model."),
    ErrorCode.BAD_REQUEST: ("INVALID_PAYLOAD", "Request does not match the protocol."),
    ErrorCode.BACKEND_ERROR: ("INFERENCE_FAILED", "Inference failed."),
    ErrorCode.EXPIRED_REQUEST: ("EXPIRED_REQUEST", "Request expired."),
    ErrorCode.UNSUPPORTED_FEATURE: ("UNSUPPORTED_FEATURE", "The requested feature is not supported."),
    ErrorCode.UNSUPPORTED_TASK: ("UNSUPPORTED_TASK", "This queue does not handle the requested task."),
}


class _Invalid(Exception):
    def __init__(self, reason: str, code: ErrorCode = ErrorCode.BAD_REQUEST) -> None:
        super().__init__(reason)
        self.reason = reason
        self.code = code


class V1Codec:
    """큐 하나에 하나. task = 이 큐가 받는 요청 종류, reply_to = 답해도 되는 결과 큐 주소 (설정 값)."""

    def __init__(self, task: TaskKind, *, reply_to: str, max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
                 max_result_bytes: int = DEFAULT_MAX_RESULT_BYTES) -> None:
        if task not in (JEFF, LLM, SEARCH):
            raise ValueError("task must be 'jeff', 'llm' or 'search'")
        if max_body_bytes <= 0 or max_result_bytes < 1024:
            raise ValueError("size limits too small")
        if not reply_to:
            raise ValueError("reply_to is required")
        self._task = task
        self._reply_to = reply_to
        self._max = max_body_bytes
        self._max_result = max_result_bytes

    # ---- 받기 ----
    def decode(self, body: str) -> InferenceRequest | FormatError:
        if len(body.encode("utf-8", errors="surrogatepass")) > self._max:
            return FormatError("too_large")
        if jsonsafe.too_deep(body, MAX_DEPTH):
            return FormatError("too_deep")  # 해석 전에 거름. ID를 안전하게 읽을 수 없으므로 ID 없음
        try:
            parsed = jsonsafe.loads(body)
        except jsonsafe.NotJson:
            return FormatError("not_json")
        data = parsed.data
        if not isinstance(data, dict):
            return FormatError("not_object")

        repeated = parsed.duplicated_in(data)
        request_id = None if "request_id" in repeated else _match(data.get("request_id"), _ID_RE)
        if request_id is None:
            return FormatError("bad_request_id")
        if "reply_to" in repeated or data.get("reply_to") != self._reply_to:
            return FormatError("bad_reply_to")  # ID가 맞아도 답할 곳이 아니면 답하지 않는다
        if parsed.duplicated:
            return FormatError("duplicate_key", request_id)
        if parsed.bad_number:
            return FormatError("bad_number", request_id)
        if jsonsafe.has_bad_string(data):
            return FormatError("bad_string", request_id)

        try:
            return self._build(data, request_id)
        except _Invalid as error:
            return FormatError(error.reason, request_id, error.code)

    def _build(self, data: dict[str, Any], request_id: str) -> InferenceRequest:
        if type(data.get("version")) is not int or data["version"] != VERSION:
            raise _Invalid("bad_version")
        if not isinstance(data.get("task"), str):
            raise _Invalid("bad_task")
        if data["task"] not in (_SEARCH_TASKS if self._task == SEARCH else (_TASKS[self._task],)):
            raise _Invalid("wrong_task", ErrorCode.UNSUPPORTED_TASK)
        if not _REQUEST_KEYS.issuperset(data):
            raise _Invalid("unknown_field")
        expires_at = data.get("expires_at")
        if type(expires_at) is not int or expires_at <= 0:
            raise _Invalid("bad_expires_at")
        payload = data.get("payload")
        if not isinstance(payload, dict):
            raise _Invalid("bad_payload")
        model = _match(payload.get("model"), _MODEL_RE)
        if model is None:
            if _text(payload.get("model")):  # 글자이긴 한데 이 워커가 쓸 수 없는 이름 = 없는 모델
                raise _Invalid("unknown_model", ErrorCode.MODEL_NOT_SERVED)
            raise _Invalid("bad_model")
        meta = RequestMeta(request_id=request_id, expires_at=float(expires_at))
        if self._task == SEARCH:
            action = _SEARCH_TASKS[data["task"]]
            params = _query_params(payload) if action == "query" else _fetch_params(payload)
            return SearchRequest(meta=meta, model=model, action=action, params=params)
        if self._task == JEFF:
            if not _JEFF_KEYS.issuperset(payload):
                raise _Invalid("unknown_field")
            return JeffRequest(
                meta=meta,
                model=model,
                input=_jeff_state(payload.get("state")),
                choices=_choices(payload.get("choices")),
                instructions=_instructions(payload.get("instructions")),
            )
        if not _LLM_KEYS.issuperset(payload):
            raise _Invalid("unknown_field")
        tools, schema = _tools(payload.get("tools", [])), _schema(payload.get("response_format"))
        if tools and schema is not None:
            raise _Invalid("tools_with_schema", ErrorCode.UNSUPPORTED_FEATURE)  # v1 규칙
        return LlmRequest(meta=meta, model=model, messages=_messages(payload.get("messages")),
                          options=_llm_options(payload.get("options", {})), tools=tools, schema=schema)

    # ---- 보내기 ----
    def encode(self, result: InferenceResult) -> str:
        """결과 큐로 보낼 원문. 항상 max_result_bytes 이하를 돌려준다.

        성공 결과가 상한을 넘으면 같은 request_id의 BACKEND_ERROR 실패로 바꾼다 — 판단이 아니라
        '보낼 수 없음'이라는 사실을 알리는 것이다. 안 바꾸면 발행이 계속 실패해 요청이 반복 처리된다.

        실패 봉투는 항상 들어간다: request_id는 36자(여기서 다시 확인), 나머지는 고정 문구라 1KB 미만이며
        max_result_bytes의 최솟값은 1KB다.
        """
        if _match(result.request_id, _ID_RE) is None:  # 코드 버그. 조용히 자르지 않는다
            raise ValueError("request_id out of contract")
        text = self._dump(result)
        if isinstance(result, Success) and len(text.encode("utf-8")) > self._max_result:
            text = self._dump(Failure(result.request_id, result.node_id, ErrorCode.BACKEND_ERROR,
                                      result.model, result.expires_at))
        if len(text.encode("utf-8")) > self._max_result:  # 위 불변식이 깨졌다 = 코드 버그
            raise ValueError("failure envelope exceeds max_result_bytes")
        return text

    def _dump(self, result: InferenceResult) -> str:
        if isinstance(result, Success):
            if isinstance(result.output, JeffScore):
                probabilities = dict(result.output.probabilities)
                # choice = 확률이 가장 높은 것(같으면 앞 선택지)을 적기만 한다. 문턱·최종 결정은 AI 서버 (원문 41)
                out: Any = {"choice": max(probabilities, key=probabilities.__getitem__), "probabilities": probabilities}
            elif isinstance(result.output, LlmResponse):
                out = result.output.response
            elif isinstance(result.output, SearchResult):
                out = result.output.data  # 검색 서버 응답 그대로 (D60)
            else:
                raise TypeError("unknown output type")
            message = {"version": VERSION, "request_id": result.request_id, "ok": True, "result": out, "error": None}
        elif isinstance(result, Failure):
            code, text = _ERRORS[result.code]
            message = {"version": VERSION, "request_id": result.request_id, "ok": False, "result": None,
                       "error": {"code": code, "message": text, "retryable": RETRYABLE[result.code]}}
        else:
            raise TypeError("unknown result type")
        return json.dumps(message, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _match(value: Any, pattern: re.Pattern[str]) -> str | None:
    return value if isinstance(value, str) and pattern.fullmatch(value) else None


def _jeff_state(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _Invalid("bad_state")
    return value


def _choices(value: Any) -> tuple[Choice, ...]:
    if not isinstance(value, list) or len(value) < 2:
        raise _Invalid("bad_choices")
    seen: set[str] = set()
    out: list[Choice] = []
    for item in value:
        if not isinstance(item, dict) or item.keys() != {"id", "description"}:
            raise _Invalid("bad_choices")
        choice_id, text = _match(item["id"], _IDENTIFIER_RE), item["description"]
        if choice_id is None or choice_id in seen or not _text(text):
            raise _Invalid("bad_choices")
        seen.add(choice_id)
        out.append(Choice(choice_id, text))
    return tuple(out)


def _instructions(value: Any) -> str | None:
    if value is None or _text(value):
        return value
    raise _Invalid("bad_instructions")


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _messages(value: Any) -> tuple[dict[str, Any], ...]:
    """역할별 칸과 도구 호출 순서를 본다: 호출 ID는 대화에서 고유하고, 결과가 다 와야 다음 말이 올 수 있다."""
    if not isinstance(value, list) or not value:
        raise _Invalid("bad_messages")
    waiting: set[str] = set()
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, dict):
            raise _Invalid("bad_messages")
        role, keys = item.get("role"), item.keys()
        if role == "tool":
            call_id = item.get("tool_call_id")
            if keys != {"role", "tool_call_id", "content"} or not _text(item["content"]) \
                    or not isinstance(call_id, str) or call_id not in waiting:
                raise _Invalid("bad_messages")
            waiting.remove(call_id)
            continue
        if waiting:
            raise _Invalid("bad_messages")
        if role in ("system", "user"):
            if keys != {"role", "content"} or not _text(item["content"]):
                raise _Invalid("bad_messages")
        elif role == "assistant":
            if keys not in ({"role", "content"}, {"role", "content", "tool_calls"}):
                raise _Invalid("bad_messages")
            calls = item.get("tool_calls", [])
            if not isinstance(calls, list) or not (item["content"] is None or isinstance(item["content"], str)) \
                    or not (calls or _text(item["content"])):
                raise _Invalid("bad_messages")
            for call in calls:
                if not isinstance(call, dict) or call.keys() != {"id", "name", "arguments"} \
                        or _match(call["id"], _IDENTIFIER_RE) is None or call["id"] in seen \
                        or _match(call["name"], _IDENTIFIER_RE) is None or not isinstance(call["arguments"], dict):
                    raise _Invalid("bad_messages")
                seen.add(call["id"])
                waiting.add(call["id"])
        else:
            raise _Invalid("bad_messages")
    if waiting:
        raise _Invalid("bad_messages")
    return tuple(value)


def _object_schema(value: Any) -> bool:
    return isinstance(value, dict) and value.get("type") == "object"


def _tools(value: Any) -> tuple[dict[str, Any], ...]:
    if not isinstance(value, list):
        raise _Invalid("bad_tools")
    names: set[str] = set()
    for item in value:
        if not isinstance(item, dict) or item.keys() != {"name", "description", "parameters"} \
                or _match(item["name"], _IDENTIFIER_RE) is None or item["name"] in names \
                or not _text(item["description"]) or not _object_schema(item["parameters"]):
            raise _Invalid("bad_tools")
        names.add(item["name"])
    return tuple(value)


def _schema(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict) or value.keys() != {"type", "schema"} or value["type"] != "json_schema" \
            or not _object_schema(value["schema"]):
        raise _Invalid("bad_response_format")
    return value["schema"]


def _llm_options(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or not _LLM_OPTION_DEFAULTS.keys() >= value.keys():
        raise _Invalid("bad_options")
    out = {**_LLM_OPTION_DEFAULTS, **value}
    number = (int, float)
    if type(out["temperature"]) not in number or not 0 <= out["temperature"] <= 2 \
            or type(out["top_p"]) not in number or not 0 < out["top_p"] <= 1 \
            or type(out["max_tokens"]) is not int or not 1 <= out["max_tokens"] <= 32768:
        raise _Invalid("bad_options")
    return out


def _query_params(payload: dict[str, Any]) -> dict[str, Any]:
    """웹 검색(/search) 칸. 칸 종류만 본다: 값(길이·범위·언어·엔진)은 검색 서버가 판단한다 (재혁·Codex 23)."""
    if not _QUERY_KEYS.issuperset(payload) or not _text(payload.get("q")):
        raise _Invalid("bad_query")
    for key in _QUERY_TEXT:
        if key in payload and not _text(payload[key]):
            raise _Invalid("bad_query")
    for key in ("pageno", "safesearch"):
        if key in payload and type(payload[key]) is not int:
            raise _Invalid("bad_query")
    return {k: v for k, v in payload.items() if k != "model"}


def _fetch_params(payload: dict[str, Any]) -> dict[str, Any]:
    """본문 수집(/fetch, /fetch/batch) 칸. url 하나 또는 urls(1~5개, 명세 상한) 중 하나만.
    주소는 글자인지만 본다: 워커가 접속하지 않고 JSON 값으로 넘긴다. 막을 주소는 검색 서버가 거른다 (명세: 403)."""
    if not _FETCH_KEYS.issuperset(payload) or ("url" in payload) == ("urls" in payload):
        raise _Invalid("bad_fetch")
    if "url" in payload:
        if not _text(payload["url"]):
            raise _Invalid("bad_fetch")
    else:
        urls = payload["urls"]
        if not isinstance(urls, list) or not 1 <= len(urls) <= MAX_FETCH_URLS or not all(map(_text, urls)):
            raise _Invalid("bad_fetch")
    if "format" in payload and not (isinstance(payload["format"], str) and payload["format"] in _FETCH_FORMATS):
        raise _Invalid("bad_fetch")  # 명세 값 (markdown·txt)
    if "max_chars" in payload and type(payload["max_chars"]) is not int:
        raise _Invalid("bad_fetch")
    return {k: v for k, v in payload.items() if k != "model"}
