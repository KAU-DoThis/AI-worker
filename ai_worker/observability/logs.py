"""로그 규칙: 허용한 칸만 한 줄 JSON으로 남긴다 (원칙 17 — 금융 데이터를 남기지 않는다). 부모·자식 공용. (6단계)

- 남길 수 있는 칸은 FIELDS뿐이다. 그 밖의 칸은 조용히 버린다 (프롬프트·출력·금액이 섞여 들어올 길을 막음).
- 값은 짧은 문자열·숫자·참거짓만. 길거나 다른 타입이면 버린다.
- message_id는 형식 오류 경로(event="format_error_no_id")에서만 남긴다 (7.6의 유일한 예외).
- 출력 = 표준 logging의 "ai_worker" 로거. 처리기는 실행 입구(__main__)가 붙인다.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any

FIELDS = frozenset({
    "event", "request_id", "model", "queue", "node_id", "generation", "code", "ok",
    "ms", "count", "reason", "state", "retryable", "exit_code", "delay_s",
})
_MESSAGE_ID_EVENTS = frozenset({"format_error_no_id"})
_MAX_STR = 128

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
