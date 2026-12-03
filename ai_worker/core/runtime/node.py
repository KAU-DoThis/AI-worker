"""WorkerNode = 노드 그 자체. 조립된 부품(supervisor·lane)을 엮어 켜기·돌리기·끄기를 지휘한다 (얇게). (6단계)

켜기: 엔진 시작과 lane을 함께 띄운다. lane은 자기 큐의 모델이 하나라도 준비될 때까지 받지 않는다 (원칙 14).
      한 엔진이 실패해도 다른 큐는 돈다. 엔진이나 큐가 하나도 없어도 종료 신호까지 켜져 있다 (D57).
끄기(종료 신호): 시작 중이면 시작을 멈추고, 받기 멈춤 → 처리 중인 것만 기다림(shutdown_grace_s) → 엔진 중지.
      못 끝낸 메시지는 지우지 않는다 (원칙 15).
"""
from __future__ import annotations

import asyncio
from collections.abc import Sequence

from ai_worker.core.models.registry import Registry
from ai_worker.core.models.supervisor import Supervisor
from ai_worker.core.processing.lane import Lane
from ai_worker.core.runtime.bootstrap import bring_up
from ai_worker.observability.logs import record


class WorkerNode:
    def __init__(self, *, node_id: str, supervisor: Supervisor, registry: Registry, lanes: Sequence[Lane],
                 shutdown_grace_s: float) -> None:
        self.node_id = node_id
        self._supervisor = supervisor
        self._registry = registry
        self._lanes = tuple(lanes)
        self._grace = shutdown_grace_s
        self.stopping = asyncio.Event()

    async def run(self) -> None:
        start = asyncio.create_task(bring_up(self._supervisor, self._registry, self.node_id))
        loops = [asyncio.create_task(lane.run(self.stopping)) for lane in self._lanes]
        stop_wait = asyncio.create_task(self.stopping.wait())
        try:
            # 시작 중에도 종료 신호와 lane 예외를 같이 본다 (Codex 12-6, 13-A1)
            done, _ = await asyncio.wait([start, stop_wait, *loops], return_when=asyncio.FIRST_COMPLETED)
            if start not in done:  # 종료 신호나 lane 종료: 준비 대기를 멈춘다
                start.cancel()
                await asyncio.gather(start, return_exceptions=True)
            elif start.exception() is not None:  # 시작 절차 자체의 버그 (엔진 시작 실패는 예외가 아니다)
                self.stopping.set()
                start.result()
            await self._serve(loops)
        finally:
            self.stopping.set()
            if not start.done():  # run 자체가 취소된 경우도: 시작을 먼저 멈추고 회수한 뒤 엔진 정리 (13-A2)
                start.cancel()
            await asyncio.gather(start, return_exceptions=True)
            stop_wait.cancel()
            for task in loops:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*loops, stop_wait, return_exceptions=True)
            await self._supervisor.stop_all()
            record("node_stopped", node_id=self.node_id)

    async def _serve(self, loops: list[asyncio.Task[None]]) -> None:
        if not loops:  # 볼 큐가 없음: 종료 신호까지 켜져 있다 (D57)
            await self.stopping.wait()
            return
        done, _ = await asyncio.wait(loops, return_when=asyncio.FIRST_EXCEPTION)
        for task in done:  # 루프가 예외로 끝났으면(버그) 노드를 멈춘다
            if not task.cancelled() and task.exception() is not None:
                record("lane_crashed", node_id=self.node_id, reason=type(task.exception()).__name__)
                self.stopping.set()
        await asyncio.gather(*loops, return_exceptions=True)
        record("node_draining", node_id=self.node_id)
        left = await asyncio.gather(*(lane.drain(self._grace) for lane in self._lanes))
        record("node_drained", node_id=self.node_id, count=sum(left))
