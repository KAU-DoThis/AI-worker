"""노드가 가진 모델 목록: 이름 → 엔진 핸들·상태·모델 슬롯. (6단계)

요청은 여기 등록된 이름만 부를 수 있다 (원칙 16). 없는 이름은 MODEL_NOT_SERVED,
있는데 엔진이 준비가 아니면 BACKEND_UNAVAILABLE로 구별한다 (6절).
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from ai_worker.contracts.engine import EngineHandle
from ai_worker.core.models.engine_state import EngineState
from ai_worker.core.processing.scheduler import Slots
from ai_worker.exceptions import ModelNotServed


@dataclass
class ModelEntry:
    name: str
    task: str            # jeff / llm
    handle: EngineHandle
    state: EngineState
    slots: Slots
    load_timeout_s: float
    remote: bool = False  # 워커 밖 서버를 부르는 모델 (D58)


class Registry:
    def __init__(self, entries: Iterable[ModelEntry]) -> None:
        self._by_name: dict[str, ModelEntry] = {}
        for entry in entries:
            if entry.name in self._by_name:
                raise ValueError("duplicate model")
            self._by_name[entry.name] = entry

    def get(self, name: str, task: str) -> ModelEntry:
        entry = self._by_name.get(name)
        if entry is None or entry.task != task:  # 다른 종류의 모델 이름도 '이 큐에선 없는 모델'
            raise ModelNotServed("model_not_served")
        return entry

    def __iter__(self) -> Iterator[ModelEntry]:
        return iter(self._by_name.values())

    def names(self) -> list[str]:
        return list(self._by_name)
