"""파이썬 예외 클래스. schemas/errors.py의 오류 코드와 1:1. (2단계)

의존 규칙(DESIGN 4.2)상 schemas를 import하지 않으므로 코드는 문자열로 적고,
1:1 대응은 tests/unit/test_errors.py가 검사한다.
예외 메시지에 프롬프트·출력·금액 같은 요청 데이터를 넣지 않는다 (원칙 17).
"""
from __future__ import annotations


class WorkerError(Exception):
    """워커가 결과로 돌려주는 실패. code는 schemas.errors.ErrorCode 값."""

    code: str = ""


class BackendUnavailable(WorkerError):
    code = "BACKEND_UNAVAILABLE"


class EngineOutOfMemory(BackendUnavailable):
    """GPU 메모리 부족. 결과 코드는 BACKEND_UNAVAILABLE과 같고, 5단계 gpu가 구분해서 쓴다."""


class InferenceTimeout(WorkerError):
    """처리 중 기한 소진. stopped = 자식의 실제 작업 중단을 확인했는가 (DESIGN 7.3).
    answered = 자식이 이 호출에 답은 했는가 (원격 모델은 stopped를 알 수 없으므로 이걸로 자식이 살아 있는지 본다, D58)."""

    code = "TIMEOUT"

    def __init__(self, *, stopped: bool, answered: bool = False) -> None:
        super().__init__("stopped" if stopped else "not_stopped")
        self.stopped = stopped
        self.answered = answered


class ModelNotServed(WorkerError):
    code = "MODEL_NOT_SERVED"


class BadRequest(WorkerError):
    code = "BAD_REQUEST"


class BackendError(WorkerError):
    code = "BACKEND_ERROR"


class PageUnavailable(WorkerError):
    """검색 서버가 웹페이지 본문을 못 가져왔다고 알림 (success=false)."""

    code = "PAGE_UNAVAILABLE"


class UnsupportedFeature(WorkerError):
    """이 모델이 못 하는 기능 (설정의 features)."""

    code = "UNSUPPORTED_FEATURE"
