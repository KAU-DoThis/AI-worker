"""EngineHandle로 엔진 시작·감시·중지. (6단계: 시작·종료 감지·정상 중지. 자동 재시작은 5단계)

- 시작: 핸들 start → 준비 알림 대기 → engine_state 준비. 기한 안에 준비가 안 되면 실패.
- 종료 감지: 핸들의 종료 알림(세대별 한 번)을 engine_state에 그대로 전한다. 대기 호출 실패 처리는 launcher 몫 (D17).
- 차단(BLOCKED)·중단(STOPPED)된 엔진은 이 단계에선 사람이 노드를 다시 켜서 복구한다 (7.4 A안).
"""
from __future__ import annotations

import asyncio
import time

from ai_worker.contracts.engine import ExitNotice
from ai_worker.core.models.registry import ModelEntry, Registry
from ai_worker.exceptions import BackendUnavailable
from ai_worker.observability.logs import record


class StartFailed(RuntimeError):
    """준비가 안 된 엔진이 있다. 메시지 = 모델 이름 목록."""


class Supervisor:
    def __init__(self, registry: Registry) -> None:
        self._registry = registry
        for entry in registry:
            entry.handle.on_exit(self._on_exit(entry))

    @staticmethod
    def _on_exit(entry: ModelEntry):
        def callback(notice: ExitNotice) -> None:
            was = entry.state.state
            entry.state.exited(notice.generation)
            record("engine_exit", model=entry.name, generation=notice.generation,
                   exit_code=notice.exit_code, state=was.value)
        return callback

    async def start_all(self) -> None:
        """모든 엔진을 함께 시작하고 전부 준비될 때까지 기다린다 (원칙 14). 하나라도 실패하면 StartFailed."""
        results = await asyncio.gather(*(self._start(e) for e in self._registry), return_exceptions=True)
        failed = [e.name for e, r in zip(self._registry, results) if r is not None]
        if failed:
            raise StartFailed(",".join(failed))

    async def _start(self, entry: ModelEntry) -> None:
        t0 = time.monotonic()
        try:
            generation = await entry.handle.start()
            entry.state.starting(generation)
            await entry.handle.wait_ready(generation, deadline=t0 + entry.load_timeout_s)
        except Exception as error:  # 준비 실패·자식 실행 실패(파이썬 경로 틀림 등)
            entry.state.stopped()
            reason = str(error) if isinstance(error, BackendUnavailable) else type(error).__name__
            record("engine_start_failed", model=entry.name, reason=reason or "unavailable")
            return error  # gather가 모은다 (예외를 던지면 다른 엔진 시작이 취소되지 않게 값으로)
        entry.state.ready(generation)
        record("engine_ready", model=entry.name, generation=generation, ms=round((time.monotonic() - t0) * 1000))
        return None

    async def stop_all(self, timeout_s: float = 30.0) -> None:
        deadline = time.monotonic() + timeout_s

        async def stop(entry: ModelEntry) -> None:
            generation = entry.state.generation
            entry.state.stopped()
            if generation:
                try:
                    await entry.handle.stop(generation, deadline=deadline)
                except BackendUnavailable:
                    record("engine_stop_failed", model=entry.name, generation=generation)

        await asyncio.gather(*(stop(e) for e in self._registry))
