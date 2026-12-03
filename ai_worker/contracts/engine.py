"""엔진 핸들 약속: 시작·준비 대기·호출·중지, 세대 번호, 종료 알림 등록. (2단계)

- 모든 호출은 대상 세대를 받는다. 재시작 뒤 옛 세대의 허가·중지·늦은 알림이 새 세대에 닿지 않게 한다 (D17·D18).
- deadline: 부모 프로세스의 time.monotonic() 기준 절대 시각.
- invoke는 요청 타입으로 score/generate를 정한다. 요청이 호출할 함수를 고르는 길은 없다.
- 기한 초과는 InferenceTimeout(stopped=…)으로 알린다. stopped=False면 executor가 반납 전에 그 세대를 차단한다 (7.3, 원격은 D58).
- proxy와의 연결 방식은 구현에서 정한다 (D32).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from ai_worker.schemas.internal import InferenceOutput, InferenceRequest


@dataclass(frozen=True, slots=True)
class ExitNotice:
    generation: int
    exit_code: int | None  # 알 수 없으면 None


class EngineHandle(Protocol):
    async def start(self) -> int:
        """새 세대로 자식을 시작하고 세대 번호를 돌려준다. 세대 번호는 재사용하지 않는다.
        취소되면 그 호출이 만든 자식을 남기지 않는다 (세대 번호를 받은 쪽이 없어 아무도 끌 수 없으므로)."""
        ...

    async def wait_ready(self, generation: int, *, deadline: float) -> None:
        """준비 알림 대기. 종료·기한 초과는 BackendUnavailable."""
        ...

    async def invoke(
        self, generation: int, request: InferenceRequest, *, deadline: float
    ) -> InferenceOutput: ...

    async def stop(self, generation: int, *, deadline: float) -> None:
        """그 세대의 종료 확인까지 대기. 확인 실패는 BackendUnavailable."""
        ...

    def on_exit(self, callback: Callable[[ExitNotice], None]) -> None:
        """시작 전에 등록한다. 세대마다 한 번 불린다."""
        ...
