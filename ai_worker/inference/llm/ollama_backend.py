"""Ollama 백엔드: **개발·시험용만** (D41). 응답 가공 없음, 옵션은 거르지 않고 전달. (3단계)

Ollama는 따로 떠 있는 서버(포트)라 자체 추론·포트 없음 원칙과 맞지 않는다. 시연·운영 노드 설정에는 넣지 않는다.

`/api/chat`을 http_json으로 직접 부른다 (SDK를 쓰지 않는 이유와 HTTP 안전장치는 http_json.py).

- 주소는 설정에서만 받는다 (OLLAMA_HOST 환경 변수를 따르지 않음).
- 옵션은 Ollama chat 요청 본문 칸 그대로다 (예: {"options": {"temperature": 0.2}, "tools": [...], "think": false}).
  OpenAI 모양으로 바꿔 주지 않는다 (원칙 6). model·messages·stream 키는 BACKEND_ERROR.
- 기한은 budget_s 하나로 묶는다. 시간 초과 = InferenceTimeout(stopped=False): 연결을 끊어도
  서버가 생성을 멈췄는지는 모른다 (DESIGN 7.3).
"""
from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from ai_worker.exceptions import BackendError, BackendUnavailable, InferenceTimeout
from ai_worker.inference.llm.http_json import DEFAULT_MAX_RESPONSE_BYTES, make_client, post_json
from ai_worker.schemas.internal import LlmResponse

RESERVED_OPTIONS = frozenset({"model", "messages", "stream"})


class OllamaBackend:
    cancel_stops_work = False  # 연결을 끊어도 원격 서버가 생성을 멈췄는지 모른다 (DESIGN 7.3)

    def __init__(self, *, host: str, transport: Any = None,
                 max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES) -> None:
        if not host:
            raise ValueError("host is required")
        if max_response_bytes <= 0:
            raise ValueError("max_response_bytes must be positive")
        self._url = host.rstrip("/") + "/api/chat"
        self._max = max_response_bytes
        self._client = make_client(transport)

    async def generate(
        self,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        options: Mapping[str, Any],
        *,
        budget_s: float,
    ) -> LlmResponse:
        if budget_s <= 0:
            raise InferenceTimeout(stopped=True)  # 아무것도 보내지 않았다
        if RESERVED_OPTIONS & options.keys():
            raise BackendError("reserved_option")
        body = {**options, "model": model, "messages": [dict(m) for m in messages], "stream": False}
        try:
            data = await asyncio.wait_for(post_json(self._client, self._url, body, {}, self._max), timeout=budget_s)
        except (TimeoutError, httpx.TimeoutException):
            raise InferenceTimeout(stopped=False) from None
        except httpx.HTTPError:
            raise BackendUnavailable("connection") from None
        return LlmResponse(data)
