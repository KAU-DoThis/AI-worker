"""로그 규칙: 허용한 칸만 한 줄 JSON으로 남긴다 (원칙 17 — 금융 데이터를 남기지 않는다). 부모·자식 공용. (6단계)

- 남길 수 있는 칸은 FIELDS뿐이다. 그 밖의 칸은 조용히 버린다 (프롬프트·출력·금액이 섞여 들어올 길을 막음).
- 값은 짧은 문자열·숫자·참거짓만. 길거나 다른 타입이면 버린다.
- message_id는 형식 오류 경로(event="format_error_no_id")에서만 남긴다 (7.6의 유일한 예외).
- 출력 = 표준 logging의 "ai_worker" 로거. 처리기는 실행 입구(__main__)가 붙인다.
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

FIELDS = frozenset({
    "event", "request_id", "model", "queue", "node_id", "generation", "code", "ok",
    "ms", "count", "reason", "state", "retryable", "exit_code",
})
_MESSAGE_ID_EVENTS = frozenset({"format_error_no_id"})
_MAX_STR = 128
# 원인 코드 허용 목록 (D51, Codex 16): 모양이 아니라 '우리가 아는 값'인지로 거른다. 목록 밖은 고정 대체값.
# 워커 예외에 넣는 고정 코드. 새 코드를 만들면 여기에도 넣는다 (tests/unit/test_error_reason.py가 빠진 것을 잡는다)
WORKER_REASONS = frozenset({
    "bad_orders", "bad_output", "bad_response", "compressed_response", "jeff_failed", "reserved_option",
    "response_too_large", "unexpected_result", "unknown_option", "closed", "connection", "not_loaded", "not_ready",
    "stale_generation", "stop_failed", "exited", "bad_options", "jeff_rejected", "media_not_allowed", "too_many_choices",
    "model_not_served", "oom", "feature_not_supported", "engine_starting", "engine_ready", "engine_blocked", "engine_stopped",
    "multi_turn", "task_failed",  # SHS Cluster: 한 번짜리 대화만, 클러스터가 작업 실패를 알림
    "bad_action", "no_api_key", "page_unavailable",  # SHS Search: 모르는 작업, 본문 수집 키 없음, 본문 못 가져옴
})
_STATUS_RE = re.compile(r"(?:http|vllm)_[1-5][0-9][0-9]")  # HTTP 상태 번호 (원격 서버·vLLM)
# 큐(SQS)·자격 증명 오류 코드. 이 밖의 AWS 코드는 aws_other
AWS_REASONS = frozenset({
    "AccessDenied", "AccessDeniedException", "AWS.SimpleQueueService.NonExistentQueue", "QueueDoesNotExist",
    "AWS.SimpleQueueService.UnsupportedOperation", "InvalidClientTokenId", "UnrecognizedClientException",
    "SignatureDoesNotMatch", "ExpiredToken", "ExpiredTokenException", "RequestExpired", "ThrottlingException",
    "RequestThrottled", "OverLimit", "ServiceUnavailable", "InternalError", "InternalFailure", "ReceiptHandleIsInvalid",
    "MessageNotInflight", "InvalidParameterValue", "InvalidMessageContents", "KmsAccessDenied", "KMS.AccessDeniedException",
})

logger = logging.getLogger("ai_worker")


def _clean(value: Any) -> Any:
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str) and len(value) <= _MAX_STR:
        return value
    return None


def record(event: str, *, level: int = logging.INFO, **fields: Any) -> dict[str, Any]:
    """허용 칸만 골라 한 줄을 남기고, 남긴 내용을 돌려준다 (테스트 확인용)."""
    out: dict[str, Any] = {"ts": round(time.time(), 3), "event": event}
    for key, value in fields.items():
        if key == "message_id" and event in _MESSAGE_ID_EVENTS:
            pass
        elif key not in FIELDS:
            continue
        cleaned = _clean(value)
        if cleaned is not None or value is None:
            out[key] = cleaned
    logger.log(level, json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    return out


def setup(level: int = logging.INFO) -> None:
    """실행 입구에서 한 번: stderr로 메시지만 (형식은 이미 JSON 한 줄). 다른 라이브러리 로그는 경고 이상만."""
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.handlers[:] = [handler]
    logger.setLevel(level)
    logger.propagate = False
    for noisy in ("boto3", "botocore", "urllib3", "s3transfer"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def safe_reason(value: object) -> str | None:
    """워커 원인 코드가 허용 목록에 있으면 그대로, 아니면 None. 통로(ipc)와 로그가 같이 쓴다."""
    if isinstance(value, str) and (value in WORKER_REASONS or _STATUS_RE.fullmatch(value)):
        return value
    return None


def error_reason(error: BaseException) -> str:
    """로그 reason 칸에 남길 실패 원인. 원인을 찾을 수 있게 하되 금융 데이터·키는 싣지 않는다 (원칙 17).
    값의 모양이 아니라 허용 목록으로 거른다 (Codex 16-B1·B3):
    - AWS ClientError 모양(response.Error.Code): 목록에 있는 코드만, 아니면 aws_other. 메시지 문장은 보지 않는다.
    - 워커 예외(클래스에 결과 code가 붙은 예외): 인자가 목록의 고정 코드일 때만, 아니면 종류 이름.
    - 그 밖: 예외 종류 이름만 (인자에 요청 값이 있을 수 있음).
    로그를 쓰다가 실패하면 원래 복구 경로가 끊기므로 이 함수는 예외를 던지지 않는다 (Codex 16-B2)."""
    try:
        response = getattr(error, "response", None)
        if isinstance(response, dict):
            detail = response.get("Error")
            code = detail.get("Code") if isinstance(detail, dict) else None
            return code if isinstance(code, str) and code in AWS_REASONS else "aws_other"
        # observability는 exceptions를 import하지 않는다 (구조 규칙): 클래스의 code 속성으로 워커 예외를 알아본다
        code_attr = getattr(type(error), "code", None)
        if isinstance(code_attr, str) and code_attr and error.args:
            reason = safe_reason(error.args[0])
            if reason is not None:
                return reason
        return type(error).__name__
    except Exception:  # noqa: BLE001 - 이상한 예외 객체(속성 접근이 터지는 등)
        return "unknown"
