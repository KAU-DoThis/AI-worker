"""가짜 엔진 핸들: 실제 launcher 약속(D17)대로 움직인다.

- 세대 번호는 늘어나기만 한다. 옛 세대로 부르면 BackendUnavailable.
- 자식이 죽으면(crash·stop) 그 세대의 대기 중 호출이 모두 BackendUnavailable로 끝나고, 종료 알림은 세대당 한 번.
- 기한(부모 단조 시계)이 지나면 wait_ready·stop은 BackendUnavailable, invoke는 InferenceTimeout(stopped=…).
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from ai_worker.contracts.engine import ExitNotice
from ai_worker.exceptions import BackendUnavailable, InferenceTimeout
from ai_worker.schemas.internal import InferenceOutput, InferenceRequest


def _left(deadline: float) -> float:
    return deadline - time.monotonic()


@dataclass
class FakeEngineHandle:
    output: InferenceOutput | BaseException | None = None
    call_delay_s: float = 0.0
    ready_delay_s: float = 0.0
    stops_on_timeout: bool = True   # 기한 초과 때 자식 작업 중단을 확인했다고 볼지
    ready_fails: bool = False
    start_fails: bool = False       # start()가 자식을 만들기 전에 예외 (실행 파일 없음 등)
    start_delay_s: float = 0.0      # start() 안에서 기다리는 시간 (옛 세대 종료 확인이 오래 걸리는 경우 흉내)
    start_delay_after_spawn: bool = False  # True면 새 세대를 만든 뒤에 기다린다 (만든 자식이 버려질 수 있는 구간)
    generation: int = 0
    invoked: list[tuple[int, InferenceRequest]] = field(default_factory=list)
    _callbacks: list[Callable[[ExitNotice], None]] = field(default_factory=list)
    _dead: dict[int, asyncio.Event] = field(default_factory=dict)
    _notified: set[int] = field(default_factory=set)

    def alive(self, generation: int) -> bool:
        event = self._dead.get(generation)
        return event is not None and not event.is_set()

    async def start(self) -> int:
        if self.start_fails:
            raise OSError("spawn_failed")
        if self.start_delay_s and not self.start_delay_after_spawn:
            await asyncio.sleep(self.start_delay_s)
        if self.generation in self._dead:
            self._exit(self.generation, 0)  # 기존 자식 종료 확인 후 다음 세대
        self.generation += 1
        self._dead[self.generation] = asyncio.Event()
        generation = self.generation
        if self.start_delay_s and self.start_delay_after_spawn:
            try:
                await asyncio.sleep(self.start_delay_s)
            except asyncio.CancelledError:  # 약속: 취소되면 만든 자식을 남기지 않는다 (launcher와 같게)
                self._exit(generation, -9)
                raise
        return generation

    async def wait_ready(self, generation: int, *, deadline: float) -> None:
        if not self.alive(generation) or self.ready_fails:
            raise BackendUnavailable("not_ready")
        if self.ready_delay_s > _left(deadline):
            raise BackendUnavailable("ready_timeout")
        if await self._wait_or_die(generation, self.ready_delay_s):
            raise BackendUnavailable("exited")

    async def invoke(self, generation: int, request: InferenceRequest, *, deadline: float) -> InferenceOutput:
        if not self.alive(generation):
            raise BackendUnavailable("stale_generation")
        self.invoked.append((generation, request))
        budget = _left(deadline)
        if self.call_delay_s > budget:
            if await self._wait_or_die(generation, max(0.0, budget)):
                raise BackendUnavailable("exited")
            raise InferenceTimeout(stopped=self.stops_on_timeout)
        if await self._wait_or_die(generation, self.call_delay_s):
            raise BackendUnavailable("exited")
        if isinstance(self.output, BaseException):
            raise self.output
        if self.output is None:
            raise BackendUnavailable("no_output")
        return self.output

    async def stop(self, generation: int, *, deadline: float) -> None:
        if _left(deadline) <= 0:
            raise BackendUnavailable("stop_timeout")
        self._exit(generation, 0)

    def on_exit(self, callback: Callable[[ExitNotice], None]) -> None:
        self._callbacks.append(callback)

    def crash(self, exit_code: int | None = 1) -> None:
        """테스트용: 지금 세대의 자식이 죽은 것처럼 만든다."""
        self._exit(self.generation, exit_code)

    async def _wait_or_die(self, generation: int, seconds: float) -> bool:
        """seconds 동안 기다린다. 그 사이 세대가 죽으면 True."""
        try:
            await asyncio.wait_for(self._dead[generation].wait(), timeout=seconds)
            return True
        except TimeoutError:
            return False

    def _exit(self, generation: int, exit_code: int | None) -> None:
        event = self._dead.get(generation)
        if event is None:
            return
        event.set()
        if generation in self._notified:
            return
        self._notified.add(generation)
        for callback in self._callbacks:
            callback(ExitNotice(generation, exit_code))
