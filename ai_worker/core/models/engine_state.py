"""엔진 상태의 유일한 소유자: 시작 중·준비·차단·중단. 호출 허가와 차단을 한 순서로 판정한다. (6단계, 복구 중은 5단계)

- 이벤트 루프 하나 안에서만 쓴다. 메서드는 전부 동기 함수라 await 사이에 끼어들 틈이 없다
  → '확인하고 허가'가 한 번의 판정이다 (7.2-4, D18).
- 허가는 엔진·세대 단위다. 차단·종료 뒤에는 새 허가를 주지 않는다. 이미 준 허가는 끝까지 간다.
- 옛 세대의 알림(늦은 종료·차단)은 지금 세대를 바꾸지 않는다 (D17).
- 상태를 바꾸는 곳은 여기 하나뿐이다. lane(수신)·executor(호출)는 읽기만 한다 (7.3).
"""
from __future__ import annotations

import asyncio
from enum import StrEnum

from ai_worker.exceptions import BackendUnavailable


class State(StrEnum):
    STARTING = "starting"
    READY = "ready"
    BLOCKED = "blocked"   # 작업 중단을 확인 못 함: 워커를 다시 켜기 전까지 호출 안 함 (3단계 A안)
    STOPPED = "stopped"   # 자식 종료·시작 실패·정상 종료


class EngineState:
    def __init__(self, name: str) -> None:
        self.name = name
        self.state = State.STARTING
        self.generation = 0
        self._ready = asyncio.Event()
        self._changed = asyncio.Event()

    # ---- 바꾸기 (supervisor·executor가 부름) ----
    def starting(self, generation: int) -> None:
        self.generation = generation
        self._set(State.STARTING)

    def ready(self, generation: int) -> None:
        if generation == self.generation and self.state is State.STARTING:
            self._set(State.READY)

    def block(self, generation: int) -> bool:
        """그 세대가 지금 세대이고 준비 상태일 때만 차단. 바꿨으면 True."""
        if generation == self.generation and self.state is State.READY:
            self._set(State.BLOCKED)
            return True
        return False

    def exited(self, generation: int) -> None:
        if generation == self.generation:
            self._set(State.STOPPED)

    def stopped(self) -> None:
        self._set(State.STOPPED)

    # ---- 읽기 ----
    def permit(self) -> int:
        """호출 허가: 준비 상태면 지금 세대를 준다. 아니면 BACKEND_UNAVAILABLE."""
        if self.state is not State.READY:
            raise BackendUnavailable(f"engine_{self.state.value}")
        return self.generation

    @property
    def is_ready(self) -> bool:
        return self.state is State.READY

    async def wait_ready(self) -> None:
        await self._ready.wait()

    def change_signal(self) -> asyncio.Event:
        """지금 상태 다음의 변화에 켜질 신호. **확인 전에 동기로 잡아 두고** 기다려야 변화를 놓치지 않는다 (Codex 12-2)."""
        return self._changed

    def _set(self, state: State) -> None:
        self.state = state
        if state is State.READY:
            self._ready.set()
        else:
            self._ready.clear()
        changed, self._changed = self._changed, asyncio.Event()
        changed.set()
