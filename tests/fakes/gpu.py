"""가짜 GPU: 고정 값, 빈 목록(GPU 없음), 조회 실패."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from ai_worker.contracts.resources import GpuMemory, GpuProbeError


@dataclass
class FakeGpuProbe:
    gpus: list[GpuMemory] = field(default_factory=list)
    fails: bool = False

    async def read(self) -> Sequence[GpuMemory]:
        if self.fails:
            raise GpuProbeError("fake probe failure")
        return list(self.gpus)
