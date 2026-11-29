"""슬롯: 큐·모델별 동시 처리 상한. 확보·반납만 한다. (6단계, 상한 조정은 5단계)

- 큐 슬롯: 받기 전에 확보한다. 비어 있는 만큼만 꺼내고 남은 것은 바로 반납 (7.2-1).
- 모델 슬롯: 메시지를 읽은 뒤 짧게만 기다린다 (7.2-2). 못 잡으면 lane이 메시지를 되돌린다 (7.2-3).
- 노드 전체가 공유하는 상한은 없다 (7.1).
"""
from __future__ import annotations

import asyncio


class Slots:
    def __init__(self, limit: int) -> None:
        if limit < 1:
            raise ValueError("limit must be >= 1")
        self.limit = limit
        self.used = 0
        self._freed = asyncio.Event()

    @property
    def free(self) -> int:
        return self.limit - self.used

    def take_up_to(self, n: int) -> int:
        """기다리지 않고 최대 n개 확보. 확보한 수를 돌려준다."""
        got = max(0, min(n, self.free))
        self.used += got
        return got

    async def acquire(self, timeout: float) -> bool:
        """하나를 timeout 초 안에 확보. 못 잡으면 False."""
        loop = asyncio.get_running_loop()
        end = loop.time() + max(0.0, timeout)
        while self.free <= 0:
            left = end - loop.time()
            if left <= 0:
                return False
            freed = self._freed
            try:
                await asyncio.wait_for(freed.wait(), timeout=left)
            except TimeoutError:
                return False
        self.used += 1
        return True

    async def wait_free(self) -> None:
        while self.free <= 0:
            await self._freed.wait()

    def release(self, n: int = 1) -> None:
        if n <= 0:
            return
        if n > self.used:
            raise RuntimeError("release more than used")
        self.used -= n
        freed, self._freed = self._freed, asyncio.Event()
        freed.set()
