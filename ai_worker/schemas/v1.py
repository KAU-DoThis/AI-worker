"""AI 서버 메시지 형식 v1 ↔ 내부 변환. MessageCodec 모양을 따르되 contracts는 import하지 않는다. 형식은 승현 확정 전까지 잠정. (2단계)

옛 sqs_bridge 형식(task·payload·request_id·expires_at / ok·result·error·retryable)에서 출발한다.
바뀐 것: v·model 추가, 기한 필수, reply_to 무시(결과는 설정의 공용 결과 큐), 오류는 코드만,
Jeff 선택지·지시문은 요청에 담김, Jeff 결과는 확률만.

메시지는 신뢰할 수 없는 입력이다. json만 쓰고(pickle·eval 없음), 크기·중복 키·NaN·깊은 중첩을 형식 오류로 막는다.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

from .errors import RETRYABLE
from .internal import (
    JEFF,
    LLM,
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
    Success,
    TaskKind,
)

VERSION = 1
DEFAULT_MAX_BODY_BYTES = 256 * 1024  # SQS 메시지 상한. 실제 값은 설정·큐 약속으로 (승현과 합의)
MAX_DEPTH = 64  # 객체·배열 중첩 상한. 넘으면 request_id도 믿지 않는다 (파서 재귀 한계에 기대지 않음)

# 잠정: 승현과 합의할 값. 로그에 남는 칸이라 글자 종류·길이를 묶는다 (원칙 17).
_ID_RE = re.compile(r"[A-Za-z0-9._:-]{1,128}")
_MODEL_RE = re.compile(r"[A-Za-z0-9._:/-]{1,128}")
_CHOICE_ID_RE = re.compile(r"[A-Za-z0-9._:-]{1,64}")


class _Invalid(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class V1Codec:
    """큐 하나에 하나. task = 이 큐가 받는 요청 종류."""

    def __init__(self, task: TaskKind, *, max_body_bytes: int = DEFAULT_MAX_BODY_BYTES) -> None:
        if task not in (JEFF, LLM):
            raise ValueError("task must be 'jeff' or 'llm'")
        if max_body_bytes <= 0:
            raise ValueError("max_body_bytes must be positive")
        self._task = task
        self._max = max_body_bytes

    # ---- 받기 ----
    def decode(self, body: str) -> InferenceRequest | FormatError:
        if len(body.encode("utf-8", errors="surrogatepass")) > self._max:
            return FormatError("too_large")
        if _too_deep(body, MAX_DEPTH):
            return FormatError("too_deep")  # 해석 전에 거름. ID를 안전하게 읽을 수 없으므로 ID 없음
        try:
            data, duplicated, bad_number = _load(body)
        except _Invalid as error:
            return FormatError(error.reason)
        if not isinstance(data, dict):
            return FormatError("not_object")

        request_id = None
        if "request_id" not in duplicated.get(id(data), ()):
            request_id = _match(data.get("request_id"), _ID_RE)
        if request_id is None:
            return FormatError("bad_request_id")
        if duplicated:
            return FormatError("duplicate_key", request_id)
        if bad_number:
            return FormatError("bad_number", request_id)
        if _has_bad_string(data):
            return FormatError("bad_string", request_id)

        try:
            return self._build(data, request_id)
        except _Invalid as error:
            return FormatError(error.reason, request_id)

    def _build(self, data: dict[str, Any], request_id: str) -> InferenceRequest:
        if type(data.get("v")) is not int or data["v"] != VERSION:
            raise _Invalid("bad_version")
        if data.get("task") != self._task:
            raise _Invalid("wrong_task")
        expires_at = data.get("expires_at")
        if type(expires_at) not in (int, float) or not math.isfinite(expires_at) or expires_at <= 0:
            raise _Invalid("bad_expires_at")
        model = _match(data.get("model"), _MODEL_RE)
        if model is None:
            raise _Invalid("bad_model")
        payload = data.get("payload")
        if not isinstance(payload, dict):
            raise _Invalid("bad_payload")
        options = payload.get("options", {})
        if not isinstance(options, dict):
            raise _Invalid("bad_options")

        meta = RequestMeta(request_id=request_id, expires_at=float(expires_at))
        if self._task == JEFF:
            return JeffRequest(
                meta=meta,
                model=model,
                input=_jeff_input(payload.get("input")),
                choices=_choices(payload.get("choices")),
                instructions=_instructions(payload.get("instructions")),
                options=options,
            )
        return LlmRequest(meta=meta, model=model, messages=_messages(payload.get("messages")), options=options)

    # ---- 보내기 ----
    def encode(self, result: InferenceResult) -> str:
        if isinstance(result, Success):
            if isinstance(result.output, JeffScore):
                out: Any = {"probabilities": dict(result.output.probabilities)}
            elif isinstance(result.output, LlmResponse):
                out = result.output.response
            else:
                raise TypeError("unknown output type")
            message = {
                "v": VERSION, "request_id": result.request_id, "ok": True,
                "node_id": result.node_id, "model": result.model,
                "result": out, "error": None, "retryable": False,
            }
        elif isinstance(result, Failure):
            message = {
                "v": VERSION, "request_id": result.request_id, "ok": False,
                "node_id": result.node_id, "model": result.model,
                "result": None, "error": {"code": result.code.value},
                "retryable": RETRYABLE[result.code],
            }
        else:
            raise TypeError("unknown result type")
        message["expires_at"] = result.expires_at  # 모르면 null (model과 같음)
        return json.dumps(message, ensure_ascii=False, allow_nan=False)


_INT_LIMIT = 2**63 - 1  # 다른 언어(BE·AI 서버)와 주고받을 수 있는 정수 범위


def _load(body: str) -> tuple[Any, dict[int, set[str]], bool]:
    """json으로만 푼다. 객체마다 중복 키를 기록한다 (마지막 값이 이기는 기본 동작으로 ID를 바꿔치는 것 방지).

    숫자는 어디에 있든 유한한 float, 64비트 범위 정수만 받는다. 어긋나면 bad_number를 표시하고
    해석은 계속해서 request_id를 확보할 수 있게 한다 (형식 오류 → BAD_REQUEST).
    """
    duplicated: dict[int, set[str]] = {}
    keep: list[dict[str, Any]] = []  # id() 재사용 방지용으로 객체를 붙잡아 둔다
    bad_number = False

    def number_float(text: str) -> float:
        nonlocal bad_number
        value = float(text)
        if not math.isfinite(value):  # 1e400 → inf
            bad_number = True
            return 0.0
        return value

    def number_int(text: str) -> int:
        nonlocal bad_number
        if len(text.lstrip("-")) > 19:  # 큰 자릿수는 int() 변환 제한·float 변환 오버플로를 피해 먼저 거름
            bad_number = True
            return 0
        value = int(text)
        if abs(value) > _INT_LIMIT:
            bad_number = True
            return 0
        return value

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        dups: set[str] = set()
        for key, value in items:
            if key in obj:
                dups.add(key)
            obj[key] = value
        keep.append(obj)
        if dups:
            duplicated[id(obj)] = dups
        return obj

    def no_constant(_: str) -> Any:
        nonlocal bad_number
        bad_number = True  # NaN·Infinity. 해석은 계속해서 request_id를 확보한다
        return 0.0

    try:
        data = json.loads(body, object_pairs_hook=pairs, parse_constant=no_constant,
                          parse_float=number_float, parse_int=number_int)
    except (json.JSONDecodeError, RecursionError):
        raise _Invalid("not_json") from None
    return data, duplicated, bad_number


def _too_deep(body: str, limit: int) -> bool:
    """문자열 밖의 괄호만 세어 중첩 깊이를 잰다 (재귀 없음). 문법 검사는 json이 한다."""
    depth = 0
    in_string = escaped = False
    for ch in body:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "[{":
            depth += 1
            if depth > limit:
                return True
        elif ch in "]}":
            depth -= 1
    return False


def _has_bad_string(data: Any) -> bool:
    """UTF-8로 못 바꾸는 문자열(단독 서로게이트 \\ud800 등)이 값이나 키에 있는가. 깊이는 MAX_DEPTH로 묶여 있다."""
    stack = [data]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            strings = [item]
        elif isinstance(item, dict):
            strings = list(item.keys())
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
            continue
        else:
            continue
        for text in strings:
            try:
                text.encode("utf-8")
            except UnicodeEncodeError:
                return True
    return False


def _match(value: Any, pattern: re.Pattern[str]) -> str | None:
    return value if isinstance(value, str) and pattern.fullmatch(value) else None


def _jeff_input(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or not value:
        raise _Invalid("bad_input")
    return value


def _choices(value: Any) -> tuple[Choice, ...]:
    if not isinstance(value, list) or not value:
        raise _Invalid("bad_choices")
    seen: set[str] = set()
    out: list[Choice] = []
    for item in value:
        if not isinstance(item, dict):
            raise _Invalid("bad_choices")
        choice_id = _match(item.get("id"), _CHOICE_ID_RE)
        text = item.get("text")
        if choice_id is None or choice_id in seen or not (text is None or isinstance(text, str)):
            raise _Invalid("bad_choices")
        seen.add(choice_id)
        out.append(Choice(choice_id, text))
    return tuple(out)


def _instructions(value: Any) -> str | None:
    if value is None or isinstance(value, str):
        return value
    raise _Invalid("bad_instructions")


def _messages(value: Any) -> tuple[dict[str, Any], ...]:
    if not isinstance(value, list) or not value:
        raise _Invalid("bad_messages")
    for item in value:
        if not isinstance(item, dict) or not isinstance(item.get("role"), str):
            raise _Invalid("bad_messages")
    return tuple(value)
