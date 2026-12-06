"""SHS Search 백엔드: 승현 검색 서버(웹 검색·웹페이지 본문 수집)로 넘기는 원격 통로 (D60·D61).

기준 = 팀 노션 API 명세서의 SHS Search 절(서버 API) + 승현이 준 검색 큐 형식(12/06, 요청·결과 모양).
  - query: GET  {base}/search?q=<query>&format=json   키 없음
           → 결과 {"results": [{url, title, snippet, source}]}
  - fetch: POST {base}/fetch {url}   헤더 X-API-Key
           → 결과 {requested_url, url, title, content}. success=false면 PAGE_UNAVAILABLE

결과 모양은 승현 형식으로 맞춘다 (모양만 바꾸고 내용은 안 바꿈, D55와 같은 일):
- 검색 항목: url·title 그대로, snippet = 검색 서버의 content, source = 결과 주소의 호스트 이름
  = 출처 사이트 이름 (승현 예시 "https://example.com/savings" → "example.com", www.도 그대로. 재혁 확정, D61).
  항목을 고르거나 순서를 바꾸지 않는다. 검색 서버의 다른 칸(score·engines 등)은 승현 형식에 없어서 뺀다.
- 본문 수집: 네 칸만. 없는 값을 지어내지 않는다: 칸 종류가 틀리면 BACKEND_ERROR("bad_response").
- 키(X-API-Key)는 설정(.env)에서만, 본문 수집에만 보낸다. 키가 없으면 보내지 않고 BACKEND_ERROR("no_api_key").
- 취소 API 없음 → 시간 초과는 InferenceTimeout(stopped=False), 원격 규칙(D58). 재시도 없음.
- 401·403 등 4xx = BACKEND_ERROR(http_4xx), 408·429·5xx = BACKEND_UNAVAILABLE (http_json 규칙).
"""
from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlencode, urlsplit

import httpx

from ai_worker.exceptions import BackendError, BackendUnavailable, InferenceTimeout, PageUnavailable
from ai_worker.inference.llm.http_json import DEFAULT_MAX_RESPONSE_BYTES, get_json, make_client, post_json
from ai_worker.schemas.internal import SearchResult


class ShsSearchBackend:
    cancel_stops_work = False  # 원격 서버. 끊어도 서버가 멈췄는지 모른다 (DESIGN 7.3)

    def __init__(self, *, base_url: str, api_key: str | None = None, transport: Any = None,
                 max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES) -> None:
        if not base_url:
            raise ValueError("base_url is required")
        if max_response_bytes <= 0:
            raise ValueError("max_response_bytes must be positive")
        self._base = base_url.rstrip("/")
        self._key = api_key or None
        self._max = max_response_bytes
        self._client = make_client(transport)

    async def search(self, model: str, action: str, params: Mapping[str, Any], *, budget_s: float) -> SearchResult:
        if budget_s <= 0:
            raise InferenceTimeout(stopped=True)  # 아무것도 보내지 않았다
        if action == "query":
            call = self._query(params["query"])
        elif action == "fetch":
            if self._key is None:
                raise BackendError("no_api_key")  # 설정에 키가 없다 → 서버가 401을 줄 요청은 보내지 않는다
            call = self._fetch(params["url"])
        else:
            raise BackendError("bad_action")
        try:
            data = await asyncio.wait_for(call, timeout=budget_s)
        except (TimeoutError, httpx.TimeoutException):
            raise InferenceTimeout(stopped=False) from None
        except httpx.HTTPError:
            raise BackendUnavailable("connection") from None
        return SearchResult(data)

    async def _query(self, query: str) -> dict[str, Any]:
        url = f"{self._base}/search?{urlencode([('q', query), ('format', 'json')])}"
        data = await get_json(self._client, url, {}, self._max)
        results = data.get("results")
        if not isinstance(results, list):
            raise BackendError("bad_response")
        return {"results": [_search_item(item) for item in results]}

    async def _fetch(self, target: str) -> dict[str, Any]:
        data = await post_json(self._client, f"{self._base}/fetch", {"url": target}, {"X-API-Key": self._key}, self._max)
        success = data.get("success")
        if success is False:
            raise PageUnavailable("page_unavailable")  # 서버가 본문을 못 가져왔다고 알림 (승현 형식)
        if success is not True:
            raise BackendError("bad_response")
        fields = ("requested_url", "url", "title", "content")
        if not all(k in data for k in fields):
            raise BackendError("bad_response")  # 없는 칸을 null로 지어내지 않는다. 서버가 준 null만 null (Codex 24)
        page = {k: data[k] for k in fields}
        if not all(isinstance(page[k], str) for k in ("requested_url", "url", "content")) \
                or not isinstance(page["title"], (str, type(None))):
            raise BackendError("bad_response")
        return page


def _search_item(item: Any) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise BackendError("bad_response")
    if "content" not in item:
        raise BackendError("bad_response")  # 요약문 칸이 없으면 null로 지어내지 않는다. 서버가 준 null만 null
    url, title, snippet = item.get("url"), item.get("title"), item["content"]
    if not isinstance(url, str) or not isinstance(title, str) or not isinstance(snippet, (str, type(None))):
        raise BackendError("bad_response")
    try:
        host = urlsplit(url).hostname
    except ValueError:
        host = None
    return {"url": url, "title": title, "snippet": snippet, "source": host}
