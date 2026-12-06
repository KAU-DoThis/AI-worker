"""추론 약속: JeffEngine.score(입력, 선택지) → 확률 / LlmEngine.generate(모델, messages, 옵션) → 프로토콜 표준 결과
/ SearchEngine.search(모델, 작업, 칸) → 검색 서버 응답 (D60). (2단계)

LLM 백엔드 추상화(원문 19행): vLLM·Ollama·OpenAI 호환은 모두 generate 하나에 붙는다.
host의 proxy도 같은 모양이라 core는 엔진이 자식 프로세스인지 모른다.

- budget_s: 남은 초. 부모가 단조 시계 기한에서 호출 직전에 계산해 넘긴다 (D36).
- options는 추론 API의 데이터 인자로만 쓴다. 주소·인증·경로·어댑터 선택은 설정에서만 온다.
- 실패는 ai_worker.exceptions의 WorkerError 하위 예외로만 알린다.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from ai_worker.schemas.internal import Choice, JeffScore, LlmResponse, SearchAction, SearchResult


class JeffEngine(Protocol):
    async def score(
        self,
        model: str,
        input: Mapping[str, Any],
        choices: Sequence[Choice],
        instructions: str | None,
        options: Mapping[str, Any],
        *,
        budget_s: float,
    ) -> JeffScore: ...


class LlmEngine(Protocol):
    async def generate(
        self,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        options: Mapping[str, Any],
        *,
        budget_s: float,
        tools: Sequence[Mapping[str, Any]] = (),
        schema: Mapping[str, Any] | None = None,
    ) -> LlmResponse: ...


class SearchEngine(Protocol):
    """웹 검색 서버(shs-search) 통로 (D60). action이 부를 API를 정한다: query = 검색, fetch = 본문 수집."""

    async def search(
        self,
        model: str,
        action: SearchAction,
        params: Mapping[str, Any],
        *,
        budget_s: float,
    ) -> SearchResult: ...
