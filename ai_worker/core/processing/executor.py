"""요청 하나 실행: 모델 찾기 → 모델 슬롯 → engine_state 호출 허가 → 엔진 호출 → 결과·오류 변환. 기한 적용. (6단계)

- 기한(deadline)은 부모 단조 시계의 절대 시각. 슬롯 대기·IPC·추론이 모두 그 안에 든다 (원칙 11).
- 모델 슬롯을 짧게 기다려도 못 잡으면 RELEASE를 돌려준다 → lane이 메시지를 되돌린다 (7.2-3). 판단이 아니라 '지금 자리가 없다'는 사실.
- 기한 초과에 중단을 확인 못 했으면(stopped=False) 슬롯 반납보다 먼저 그 세대를 차단한다 (7.3).
  원격 모델은 자식이 답했으면 차단하지 않는다 (D58).
- 실패도 결과다. 코드만 싣고 엔진 오류 문구는 버린다 (원칙 12·17). 워커는 재시도하지 않는다.
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import Collection
from enum import Enum

from ai_worker.core.models.registry import Registry
from ai_worker.exceptions import InferenceTimeout, WorkerError
from ai_worker.observability.logs import error_reason, record
from ai_worker.schemas.errors import ErrorCode
from ai_worker.schemas.internal import Failure, InferenceRequest, InferenceResult, Success


class Outcome(Enum):
    RELEASE = "release"  # 모델 슬롯을 못 잡음: 처리하지 않고 되돌림


class Executor:
    def __init__(self, registry: Registry, *, node_id: str, model_slot_wait_s: float) -> None:
        self._registry = registry
        self._node_id = node_id
        self._slot_wait = model_slot_wait_s

    def _fail(self, request: InferenceRequest, code: ErrorCode) -> Failure:
        return Failure(request.meta.request_id, self._node_id, code, request.model, request.meta.expires_at)

    async def run(self, request: InferenceRequest, deadline: float,
                  allowed: Collection[str] | None = None) -> InferenceResult | Outcome:
        """allowed = 요청이 온 큐가 약속한 모델 목록. 그 밖의 모델은 같은 노드에 있어도 실행하지 않는다 (7.8, Codex 14-3)."""
        if allowed is not None and request.model not in allowed:
            return self._fail(request, ErrorCode.MODEL_NOT_SERVED)
        try:
            entry = self._registry.get(request.model, request.kind)
        except WorkerError as error:
            return self._fail(request, _code(error))
        left = deadline - time.monotonic()
        if left <= 0:
            return self._fail(request, ErrorCode.EXPIRED_REQUEST)
        until_deadline = left <= self._slot_wait  # 슬롯 대기 상한보다 기한이 먼저 온다
        if not await entry.slots.acquire(min(self._slot_wait, left)):
            # 기한까지 기다렸는데 못 잡음: 되돌려도 이미 만료 → 바로 답 (Codex 14-1). 추론을 시작하지 않았으므로 EXPIRED_REQUEST.
            # 시계를 다시 읽지 않는다: 윈도우 시계 단위(15ms) 때문에 기한 직전으로 읽혀 되돌리기로 빠질 수 있다
            if until_deadline or deadline - time.monotonic() <= 0:
                return self._fail(request, ErrorCode.EXPIRED_REQUEST)
            return Outcome.RELEASE
        generation = 0
        t0 = time.monotonic()
        try:
            try:
                generation = entry.state.permit()  # 확인과 허가가 한 판정 (await 없음)
                output = await entry.handle.invoke(generation, request, deadline=deadline)
            except asyncio.CancelledError:  # 종료 중 바깥 취소: 엔진이 멈췄는지 모르므로 반납 전에 그 세대를 차단 (7.3, Codex 12-1)
                if generation and entry.state.block(generation):
                    record("engine_blocked", model=entry.name, generation=generation, reason="cancelled")
                raise
            except InferenceTimeout as error:
                # 원격 서버는 일을 멈췄는지 알 길이 없다: 자식이 답은 했으면 이 요청만 실패하고 계속 쓴다 (D58)
                usable = error.stopped or (entry.remote and error.answered)
                if not usable and entry.state.block(generation):
                    record("engine_blocked", model=entry.name, generation=generation, reason="timeout_not_stopped")
                return self._fail(request, ErrorCode.EXPIRED_REQUEST)  # 엔진 시간 초과는 늘 요청 기한이다 (D54)
            except WorkerError as error:
                code = _code(error)
                record("inference_failed", request_id=request.meta.request_id, model=entry.name,
                       code=code.value, reason=error_reason(error))  # 원인 코드는 로그에만 (결과엔 코드만)
                return self._fail(request, code)
            except Exception as error:  # 계약 밖의 예외 = 워커 버그. 결과는 돌려준다
                record("executor_unexpected", model=entry.name, reason=type(error).__name__)
                return self._fail(request, ErrorCode.BACKEND_ERROR)
            return Success(request.meta.request_id, self._node_id, request.model, output, request.meta.expires_at)
        finally:
            entry.slots.release()  # 차단(위)이 먼저, 반납이 나중 (7.3)
            record("inference", request_id=request.meta.request_id, model=request.model, generation=generation,
                   ms=round((time.monotonic() - t0) * 1000))


def _code(error: WorkerError) -> ErrorCode:
    try:
        return ErrorCode(error.code)
    except ValueError:  # 코드 없는 WorkerError = 워커 버그
        return ErrorCode.BACKEND_ERROR
