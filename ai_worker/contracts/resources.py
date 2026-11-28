"""GPU 읽기 약속: GpuProbe. (2단계)

GPU가 없으면 빈 목록, 조회 실패는 GpuProbeError로 구별한다. 예산 계산은 core/models/gpu (5단계).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


class GpuProbeError(RuntimeError):
    """GPU 조회 실패 (nvidia-smi 실행 실패·출력 해석 실패)."""


@dataclass(frozen=True, slots=True)
class GpuMemory:
    index: int
    total_bytes: int
    free_bytes: int


class GpuProbe(Protocol):
    async def read(self) -> Sequence[GpuMemory]: ...
