"""LLM 백엔드 공용 HTTP: 설정된 주소 하나에 JSON을 보내고, 응답을 상한 안에서만 받아 칸 하나 바꾸지 않고 읽는다. (3단계)

SDK(openai·ollama)를 쓰지 않는 이유 (09 리뷰 세 번):
- ollama SDK는 images 문자열이 파일 경로면 파일을 읽어 보낸다, 응답의 정의 밖 칸·null을 버린다.
- openai SDK는 오류 응답 본문을 상한 없이 읽고, 기본으로 리다이렉트를 따라가며, 재시도가 기본으로 켜져 있다.
OpenAI 호환·Ollama 둘 다 결국 JSON POST 한 번이라 httpx로 직접 부르는 편이 통제하기 쉽다.

이 파일이 지키는 것:
- 주소는 설정에서만. 환경 변수 프록시를 따르지 않고(trust_env=False), 리다이렉트를 따르지 않는다(3xx = 오류).
- 압축 응답을 받지 않는다 (accept-encoding: identity, 그 밖의 content-encoding = 오류). 압축 폭탄 방지.
- 원본 바이트(aiter_raw)를 받는 동안 세어 상한을 넘으면 끊는다. content-length가 상한보다 크면 읽기 전에 끊는다.
- 오류 상태(2xx 아님)는 본문을 읽지 않고 닫는다.
- 결과 큐로 못 보낼 값(NaN·Infinity·1e999·큰 정수·짝 없는 서로게이트·UTF-8 아님·객체 아님·64단 초과 중첩·중복 키)은 BACKEND_ERROR.
- 재시도 없음. 예외 메시지는 고정 코드만 (원칙 17).
"""
from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from typing import Any

import httpx

from ai_worker.exceptions import BackendError, BackendUnavailable
from ai_worker.schemas import jsonsafe

# 결과 큐(SQS 256KB)에 결과 봉투와 함께 들어가야 한다. 실제 값은 설정·큐 약속으로 (승현과 합의)
DEFAULT_MAX_RESPONSE_BYTES = 200 * 1024
MAX_RESPONSE_DEPTH = 64  # 요청과 같은 상한. 결과 봉투로 다시 감싸도 직렬화가 깨지지 않게
RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})


def make_client(transport: Any = None) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=transport, timeout=None, trust_env=False, follow_redirects=False)


async def post_json(client: httpx.AsyncClient, url: str, body: Mapping[str, Any],
                    headers: Mapping[str, str], max_bytes: int) -> dict[str, Any]:
    """기한은 부르는 쪽이 asyncio.wait_for로 묶는다. httpx 예외는 부르는 쪽이 분류한다."""
    send_headers = {**headers, "accept-encoding": "identity", "content-type": "application/json"}
    return await _send(client.stream("POST", url, json=dict(body), headers=send_headers), max_bytes)


async def get_json(client: httpx.AsyncClient, url: str, headers: Mapping[str, str], max_bytes: int) -> dict[str, Any]:
    """POST와 같은 안전장치로 GET (작업 결과 조회처럼 본문 없이 읽기만 할 때)."""
    return await _send(client.stream("GET", url, headers={**headers, "accept-encoding": "identity"}), max_bytes)


async def _send(stream: Any, max_bytes: int) -> dict[str, Any]:
    async with stream as response:
        status = response.status_code
        if not 200 <= status < 300:
            if status in RETRYABLE_STATUS:
                raise BackendUnavailable(f"http_{status}")
            raise BackendError(f"http_{status}")
        encoding = response.headers.get("content-encoding", "identity").strip().lower()
        if encoding not in ("", "identity"):
            raise BackendError("compressed_response")
        declared = response.headers.get("content-length")
        if declared is not None and (not declared.isdigit() or int(declared) > max_bytes):
            raise BackendError("response_too_large")
        raw = await read_capped(response.aiter_raw(), max_bytes)
    return load_response(raw)


async def read_capped(chunks: AsyncIterator[bytes], limit: int) -> bytes:
    total = 0
    parts: list[bytes] = []
    async for chunk in chunks:
        total += len(chunk)
        if total > limit:
            raise BackendError("response_too_large")
        parts.append(chunk)
    return b"".join(parts)


def load_response(raw: bytes) -> dict[str, Any]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise BackendError("bad_response") from None
    if jsonsafe.too_deep(text, MAX_RESPONSE_DEPTH):
        raise BackendError("bad_response")
    try:
        parsed = jsonsafe.loads(text)
    except jsonsafe.NotJson:
        raise BackendError("bad_response") from None
    if (parsed.bad_number or parsed.duplicated  # 중복 키를 마지막 값으로 바꿔 넘기면 응답을 가공하는 셈 (D5)
            or not isinstance(parsed.data, dict) or jsonsafe.has_bad_string(parsed.data)):
        raise BackendError("bad_response")
    return parsed.data
