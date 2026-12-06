"""워커 안쪽 오류 코드와 재시도 가능 여부. 큐에 실리는 이름·문장은 schemas/v1.py가 바꾼다. (2단계)

재시도 가능 여부는 코드별 고정 표다. 워커가 상황을 보고 바꾸지 않는다 (DESIGN 6절, 원칙 12).
"""
from __future__ import annotations

from enum import StrEnum
from types import MappingProxyType


class ErrorCode(StrEnum):
    BACKEND_UNAVAILABLE = "BACKEND_UNAVAILABLE"  # 엔진 꺼짐·자식 종료·연결 끊김·OOM
    TIMEOUT = "TIMEOUT"                          # 엔진의 시간 초과. 요청 기한 때문이면 결과는 EXPIRED_REQUEST
    MODEL_NOT_SERVED = "MODEL_NOT_SERVED"        # 이 노드에 없는 모델
    BAD_REQUEST = "BAD_REQUEST"                  # 확인된 형식 오류
    BACKEND_ERROR = "BACKEND_ERROR"              # 엔진 거절·응답 계약 위반 등
    EXPIRED_REQUEST = "EXPIRED_REQUEST"          # 요청 기한이 지남 (추론 전·추론 중 모두)
    UNSUPPORTED_TASK = "UNSUPPORTED_TASK"        # 이 큐가 받지 않는 작업 이름
    UNSUPPORTED_FEATURE = "UNSUPPORTED_FEATURE"  # 모델이 못 하거나 프로토콜이 막은 기능
    PAGE_UNAVAILABLE = "PAGE_UNAVAILABLE"        # 웹페이지 본문을 못 가져옴 (검색 서버가 success=false, 승현 형식)


RETRYABLE = MappingProxyType({
    ErrorCode.BACKEND_UNAVAILABLE: True,
    ErrorCode.TIMEOUT: True,
    ErrorCode.MODEL_NOT_SERVED: False,
    ErrorCode.BAD_REQUEST: False,
    ErrorCode.BACKEND_ERROR: False,
    ErrorCode.EXPIRED_REQUEST: False,  # 같은 요청을 다시 보내도 이미 지난 기한이다
    ErrorCode.UNSUPPORTED_TASK: False,
    ErrorCode.UNSUPPORTED_FEATURE: False,
    ErrorCode.PAGE_UNAVAILABLE: True,   # 승현 형식: 다시 시도할 수 있음
})
