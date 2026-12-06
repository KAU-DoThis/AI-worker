from ai_worker import exceptions
from ai_worker.schemas.errors import RETRYABLE, ErrorCode


def _leaf_codes():
    seen = {}
    for name in dir(exceptions):
        obj = getattr(exceptions, name)
        if isinstance(obj, type) and issubclass(obj, exceptions.WorkerError) and obj is not exceptions.WorkerError:
            seen.setdefault(obj.code, []).append(obj)
    return seen


def test_every_code_has_an_exception_and_back():
    codes = _leaf_codes()
    # 엔진을 부르기 전에 정해지는 코드라 예외가 없다
    before_engine = {ErrorCode.EXPIRED_REQUEST, ErrorCode.UNSUPPORTED_TASK}
    assert set(codes) == {c.value for c in ErrorCode} - before_engine


def test_oom_keeps_backend_unavailable_code():
    assert exceptions.EngineOutOfMemory.code == ErrorCode.BACKEND_UNAVAILABLE
    assert issubclass(exceptions.EngineOutOfMemory, exceptions.BackendUnavailable)


def test_retryable_table_is_fixed():
    assert set(RETRYABLE) == set(ErrorCode)
    assert {c for c, r in RETRYABLE.items() if r} == {ErrorCode.BACKEND_UNAVAILABLE, ErrorCode.TIMEOUT,
                                                     ErrorCode.PAGE_UNAVAILABLE}  # 승현 검색 형식


def test_timeout_carries_stop_confirmation():
    assert exceptions.InferenceTimeout(stopped=False).stopped is False
    assert exceptions.InferenceTimeout(stopped=True).stopped is True
