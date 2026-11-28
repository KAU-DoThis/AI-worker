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

from . import jsonsafe
from .errors import RETRYABLE, ErrorCode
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
DEFAULT_MAX_RESULT_BYTES = 256 * 1024  # 결과 큐 메시지 상한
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

    def __init__(self, task: TaskKind, *, max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
                 max_result_bytes: int = DEFAULT_MAX_RESULT_BYTES) -> None:
        if task not in (JEFF, LLM):
            raise ValueError("task must be 'jeff' or 'llm'")
        if max_body_bytes <= 0 or max_result_bytes < 1024:
            raise ValueError("size limits too small")
        self._task = task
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

        request_id = None
        if "request_id" not in parsed.duplicated_in(data):
            request_id = _match(data.get("request_id"), _ID_RE)
        if request_id is None:
            return FormatError("bad_request_id")
        if parsed.duplicated:
            return FormatError("duplicate_key", request_id)
        if parsed.bad_number:
            return FormatError("bad_number", request_id)
        if jsonsafe.has_bad_string(data):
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
        """결과 큐로 보낼 원문. 항상 max_result_bytes 이하를 돌려준다.

        성공 결과가 상한을 넘으면 같은 request_id의 BACKEND_ERROR 실패로 바꾼다 — 판단이 아니라
        '보낼 수 없음'이라는 사실을 알리는 것이다. 안 바꾸면 발행이 계속 실패해 요청이 반복 처리된다.

        실패 봉투는 항상 들어간다: 봉투 칸(request_id·node_id·model)은 각각 128자 ASCII로 묶여 있고
        (여기서 다시 확인), 그 경우 실패 봉투는 1KB 미만이며 max_result_bytes의 최솟값은 1KB다.
        """
        _check_envelope(result)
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
        return json.dumps(message, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _check_envelope(result: InferenceResult) -> None:
    """결과 봉투 칸이 요청 때와 같은 규칙을 지키는가. 어기면 설정·코드 버그이므로 예외 (조용히 자르지 않음).
    node_id는 node.yaml 검증(config)에서도 같은 규칙으로 막는다."""
    if _match(result.request_id, _ID_RE) is None or _match(result.node_id, _ID_RE) is None:
        raise ValueError("request_id/node_id out of contract")
    if result.model is not None and _match(result.model, _MODEL_RE) is None:
        raise ValueError("model out of contract")
    if result.expires_at is not None and (type(result.expires_at) is not float or not math.isfinite(result.expires_at)):
        raise ValueError("expires_at out of contract")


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
