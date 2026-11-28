"""OpenAI 호환 백엔드: **워커 밖에 있는 원격 모델용** (학교 Qwen·큰 외부 모델, 원문 24~25행). 응답 가공 없음. (3단계)

워커의 본체가 아니다. 워커의 본체는 자식 프로세스 안에서 엔진 라이브러리로 직접 추론하는 백엔드다
(원문 17행 "자체적으로 추론이 되어야 워커", vllm_backend·jeff/local). 이 백엔드는 정말 바깥에 있는 모델을 부를 때만 쓴다.
`{base_url}/chat/completions`를 http_json으로 직접 부른다 (openai SDK를 쓰지 않는 이유와 HTTP 안전장치는 http_json.py).

- 주소·키는 설정에서만 받는다. 키는 Authorization 헤더로만 가고 예외·결과에 실리지 않는다.
- 옵션은 거르지 않고 요청 본문 칸으로만 넣는다 (헤더·주소·타임아웃에 닿을 길이 없음, D37).
  명시 인자와 겹치는 키(model·messages·stream·stream_options)만 BACKEND_ERROR (D4).
- 응답은 받은 JSON 그대로 (추가 칸·null·tool_calls 보존, D5).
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

RESERVED_OPTIONS = frozenset({"model", "messages", "stream", "stream_options"})


class OpenAiBackend:
    cancel_stops_work = False  # 연결을 끊어도 원격 서버가 생성을 멈췄는지 모른다 (DESIGN 7.3)

    def __init__(self, *, base_url: str, api_key: str | None = None, transport: Any = None,
                 max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES) -> None:
        if not base_url:
            raise ValueError("base_url is required")
        if max_response_bytes <= 0:
            raise ValueError("max_response_bytes must be positive")
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"authorization": f"Bearer {api_key}"} if api_key else {}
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
        body = {**options, "model": model, "messages": [dict(m) for m in messages]}
        try:
            data = await asyncio.wait_for(
                post_json(self._client, self._url, body, self._headers, self._max), timeout=budget_s)
        except (TimeoutError, httpx.TimeoutException):
            raise InferenceTimeout(stopped=False) from None
        except httpx.HTTPError:
            raise BackendUnavailable("connection") from None
        return LlmResponse(data)
