"""시작 점검, 엔진 준비 대기. (6단계)

엔진마다 준비 알림을 기다린다. lane은 자기 큐의 모델이 전부 준비될 때까지 받지 않으므로(원칙 14),
한 엔진이 실패해도 다른 엔진의 큐는 돈다 (7.1). 전부 실패하면 노드를 켜지 않는다(StartFailed).
설치 확인(엔진 라이브러리 없음)은 자식이 engine_not_installed로 알리고, 큐 권한은 첫 받기에서 드러난다.
"""
from __future__ import annotations

from ai_worker.core.models.registry import Registry
from ai_worker.core.models.supervisor import StartFailed, Supervisor
from ai_worker.observability.logs import record


async def bring_up(supervisor: Supervisor, registry: Registry, node_id: str) -> None:
    record("node_starting", node_id=node_id)
    failed = await supervisor.start_all()
    if failed and len(failed) == len(registry.names()):
        raise StartFailed(",".join(failed))
    record("node_ready", node_id=node_id, count=len(registry.names()) - len(failed))
