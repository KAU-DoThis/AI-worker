"""오류 코드와 재시도 가능 여부. AI 서버로 가는 결과 형식의 일부. (2단계)

재시도 가능 여부는 코드별 고정 표다. 워커가 상황을 보고 바꾸지 않는다 (DESIGN 6절, 원칙 12).
"""
from __future__ import annotations

from enum import StrEnum
from types import MappingProxyType


class ErrorCode(StrEnum):
    BACKEND_UNAVAILABLE = "BACKEND_UNAVAILABLE"  # 엔진 꺼짐·자식 종료·연결 끊김·OOM
    TIMEOUT = "TIMEOUT"                          # 처리 중 기한 소진
    MODEL_NOT_SERVED = "MODEL_NOT_SERVED"        # 이 노드에 없는 모델
    BAD_REQUEST = "BAD_REQUEST"                  # 확인된 형식 오류
    BACKEND_ERROR = "BACKEND_ERROR"              # 엔진 거절·응답 계약 위반 등


RETRYABLE = MappingProxyType({
    ErrorCode.BACKEND_UNAVAILABLE: True,
    ErrorCode.TIMEOUT: True,
    ErrorCode.MODEL_NOT_SERVED: False,
    ErrorCode.BAD_REQUEST: False,
    ErrorCode.BACKEND_ERROR: False,
})
