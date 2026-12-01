"""EngineHandle로 엔진 시작·종료 감지·중지.

- 시작: 핸들 start → 준비 알림 대기 → engine_state 준비. 기한 안에 준비가 안 되면 실패.
- 종료 감지: 핸들의 종료 알림(세대별 한 번)을 engine_state에 그대로 전한다. 대기 호출 실패 처리는 launcher 몫 (D17).
- 워커는 죽은 엔진을 스스로 다시 켜지 않는다 (D50, D49 철회): 다시 켤지는 워커가 판단할 일이 아니다.
  엔진이 중단·차단되면 그 큐만 받지 않고, 그 순간 처리 중이던 요청은 BACKEND_UNAVAILABLE(재시도 가능)로 돌아간다.
- 중지: 기한 하나 안에 모든 엔진을 끈다.
"""
from __future__ import annotations

import asyncio
import time

from ai_worker.contracts.engine import ExitNotice
from ai_worker.core.models.engine_state import State
from ai_worker.core.models.registry import ModelEntry, Registry
from ai_worker.exceptions import BackendUnavailable
from ai_worker.observability.logs import record


class StartFailed(RuntimeError):
    """준비가 안 된 엔진이 있다. 메시지 = 모델 이름 목록."""


class Supervisor:
    def __init__(self, registry: Registry, *, kill_confirm_s: float = 5.0) -> None:
        self._registry = registry
        self._kill_confirm = kill_confirm_s  # 끄기 기한 중 강제 종료 확인에 남겨 두는 시간 (핸들과 같은 값)
        self._stopping = asyncio.Event()
        self._starting: dict[str, asyncio.Future[int]] = {}  # 모델별 마지막 handle.start() (끊긴 시작 회수용)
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

    async def start_all(self) -> list[str]:
        """모든 엔진을 함께 시작하고 끝날 때까지 기다린다. 준비 실패한 모델 이름 목록을 돌려준다.
        한 엔진의 실패가 다른 엔진을 막지 않는다: 실패한 엔진의 큐만 받지 않는다 (7.1, Codex 12-3)."""
        results = await asyncio.gather(*(self._start(e) for e in self._registry), return_exceptions=True)
        return [e.name for e, r in zip(self._registry, results) if r is not None]

    async def _start(self, entry: ModelEntry) -> BaseException | None:
        t0 = time.monotonic()
        try:
            # handle.start()는 새 자식을 만든다. 바깥이 취소돼도 끝까지 가게 두고 기록해 둔다:
            # 중간에 끊으면 만들어진 자식의 세대를 아무도 모르게 된다 (stop_all이 회수, Codex 15-2)
            start = asyncio.ensure_future(entry.handle.start())
            self._starting[entry.name] = start
            generation = await asyncio.shield(start)
            entry.state.starting(generation)
            await self._until_ready(entry, generation, deadline=t0 + entry.load_timeout_s)
        except Exception as error:  # 준비 실패·자식 실행 실패(파이썬 경로 틀림 등)
            entry.state.stopped()
            reason = str(error) if isinstance(error, BackendUnavailable) else type(error).__name__
            record("engine_start_failed", model=entry.name, reason=reason or "unavailable")
            return error  # gather가 모은다 (예외를 던지면 다른 엔진 시작이 취소되지 않게 값으로)
        if self._stopping.is_set():
            return None  # 준비 대기 중 노드가 꺼지기 시작함: 준비로 바꾸지 않는다 (stop_all이 이 세대를 끈다)
        entry.state.ready(generation)
        record("engine_ready", model=entry.name, generation=generation, ms=round((time.monotonic() - t0) * 1000))
        return None

    async def _until_ready(self, entry: ModelEntry, generation: int, *, deadline: float) -> None:
        """준비 대기. 노드가 꺼지기 시작하면 기다림만 멈춘다 (세대는 이미 engine_state에 있어 stop_all이 끈다)."""
        ready = asyncio.ensure_future(entry.handle.wait_ready(generation, deadline=deadline))
        stop = asyncio.ensure_future(self._stopping.wait())
        try:
            await asyncio.wait([ready, stop], return_when=asyncio.FIRST_COMPLETED)
            if ready.done():
                ready.result()
        finally:
            for task in (ready, stop):
                if not task.done():
                    task.cancel()
            await asyncio.gather(ready, stop, return_exceptions=True)

    async def stop_all(self, timeout_s: float = 30.0) -> None:
        """끄기. 기한은 처음에 하나만 정하고 전체가 그 안에 끝난다 (Codex 15-2, 15재-2: 기본 30초).
        ① 끊긴 handle.start()는 '기한 - kill_confirm_s'까지 기다린다. 끝났으면 그 세대를 engine_state에 올려 ②에서 끄게 한다.
           못 끝났으면 취소한다 — 취소된 start()는 만든 자식을 남기지 않는다 (계약).
        ② 엔진마다 지금 세대를 끈다. 핸들은 마지막 kill_confirm_s를 강제 종료 확인에 쓴다.
           기한 안에 종료를 확인 못 하면 engine_stop_failed를 남기고 나간다 (GPU를 쥔 프로세스가 남았을 수 있다는 신호)."""
        self._stopping.set()
        deadline = time.monotonic() + timeout_s
        soft = deadline - self._kill_confirm

        def left() -> float:
            return max(0.0, soft - time.monotonic())

        for entry in self._registry:
            start = self._starting.get(entry.name)
            if start is None:
                continue
            if not start.done():
                await asyncio.wait([start], timeout=left())
            if not start.done():
                start.cancel()  # 더 못 기다린다. 취소된 start()는 만든 자식을 스스로 죽인다 (계약)
                await asyncio.gather(start, return_exceptions=True)
                record("engine_start_cancelled", model=entry.name, generation=entry.state.generation)
            elif not start.cancelled() and start.exception() is None and start.result() > entry.state.generation:
                entry.state.starting(start.result())  # 아무도 모르던 새 세대: 아래에서 끈다

        async def stop(entry: ModelEntry) -> None:
            generation = entry.state.generation
            entry.state.stopped()
            if generation:
                try:
                    await entry.handle.stop(generation, deadline=deadline)
                except BackendUnavailable:
                    record("engine_stop_failed", model=entry.name, generation=generation)

        await asyncio.gather(*(stop(e) for e in self._registry))
