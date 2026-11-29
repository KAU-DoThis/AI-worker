"""WorkerNode = 노드 그 자체. 조립된 부품(supervisor·lane)을 엮어 켜기·돌리기·끄기를 지휘한다 (얇게). (6단계)

켜기: 엔진 전부 시작·준비 확인 → 큐마다 lane 시작.
끄기(종료 신호): 받기 멈춤 → 처리 중인 것만 기다림(shutdown_grace_s) → 엔진 중지. 못 끝낸 메시지는 지우지 않는다 (원칙 15).
"""
from __future__ import annotations

import asyncio
from collections.abc import Sequence

from ai_worker.core.models.supervisor import Supervisor
from ai_worker.core.processing.lane import Lane
from ai_worker.core.runtime.bootstrap import bring_up
from ai_worker.observability.logs import record


class WorkerNode:
    def __init__(self, *, node_id: str, supervisor: Supervisor, lanes: Sequence[Lane],
                 shutdown_grace_s: float) -> None:
        self.node_id = node_id
        self._supervisor = supervisor
        self._lanes = tuple(lanes)
        self._grace = shutdown_grace_s
        self.stopping = asyncio.Event()

    async def run(self) -> None:
        try:
            await bring_up(self._supervisor, self.node_id)
            loops = [asyncio.create_task(lane.run(self.stopping)) for lane in self._lanes]
            done, _ = await asyncio.wait(loops, return_when=asyncio.FIRST_EXCEPTION)
            for task in done:  # 루프가 예외로 끝났으면(버그) 노드를 멈춘다
                if task.exception() is not None:
                    record("lane_crashed", node_id=self.node_id, reason=type(task.exception()).__name__)
                    self.stopping.set()
            await asyncio.gather(*loops, return_exceptions=True)
            record("node_draining", node_id=self.node_id)
            left = await asyncio.gather(*(lane.drain(self._grace) for lane in self._lanes))
            record("node_drained", node_id=self.node_id, count=sum(left))
        finally:
            await self._supervisor.stop_all()
            record("node_stopped", node_id=self.node_id)
