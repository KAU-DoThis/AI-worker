"""노드 능력 계산: 설정(선언) + engine_state로 계산한다. 따로 복사해 갱신하지 않는다. (6단계)

지금은 시작 로그에 싣는 용도다. 큐 약속 충족 여부는 설정 검증(config.schema)이 시작 전에 막는다 (7.8).
"""
from __future__ import annotations

from ai_worker.core.models.registry import Registry


def summary(registry: Registry) -> dict[str, str]:
    """모델 이름 → 지금 엔진 상태."""
    return {entry.name: entry.state.state.value for entry in registry}
