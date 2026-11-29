"""시작 점검, 엔진 준비 대기. (6단계)

시작할 때 모든 엔진이 준비 알림을 보낼 때까지 기다린다. 하나라도 실패하면 노드를 켜지 않는다 (원칙 14).
설치 확인(엔진 라이브러리 없음)은 자식이 engine_not_installed로 알리고, 큐 권한은 첫 받기에서 드러난다
(받기 실패는 lane이 기록하고 다시 시도한다).
"""
from __future__ import annotations

from ai_worker.core.models.supervisor import Supervisor
from ai_worker.observability.logs import record


async def bring_up(supervisor: Supervisor, node_id: str) -> None:
    record("node_starting", node_id=node_id)
    await supervisor.start_all()
    record("node_ready", node_id=node_id)
