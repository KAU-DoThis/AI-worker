"""가짜 엔진: 받은 인자를 기록하고, 정해 둔 답이나 예외를 돌려준다. 지연도 넣을 수 있다."""
from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ai_worker.schemas.internal import Choice, JeffScore, LlmResponse


@dataclass
class FakeJeffEngine:
    answer: JeffScore | BaseException = field(default_factory=lambda: JeffScore({"a": 1.0}))
    delay_s: float = 0.0
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def score(self, model: str, input: Mapping[str, Any], choices: Sequence[Choice],
                    instructions: str | None, options: Mapping[str, Any], *, budget_s: float) -> JeffScore:
        self.calls.append({"model": model, "input": input, "choices": tuple(choices),
                           "instructions": instructions, "options": options, "budget_s": budget_s})
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer


@dataclass
class FakeLlmEngine:
    answer: LlmResponse | BaseException = field(
        default_factory=lambda: LlmResponse({"choices": [{"message": {"role": "assistant", "content": "ok"}}]}))
    delay_s: float = 0.0
    calls: list[dict[str, Any]] = field(default_factory=list)

    async def generate(self, model: str, messages: Sequence[Mapping[str, Any]], options: Mapping[str, Any],
                       *, budget_s: float, tools: Sequence[Mapping[str, Any]] = (),
                       schema: Mapping[str, Any] | None = None) -> LlmResponse:
        self.calls.append({"model": model, "messages": tuple(messages), "options": options, "budget_s": budget_s})
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer
