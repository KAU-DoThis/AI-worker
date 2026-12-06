"""SHS Search 백엔드: 승현 검색 서버(웹 검색·웹페이지 본문 수집)로 넘기는 원격 통로 (D60).

기준 = 팀 노션 API 명세서의 SHS Search 절 (12/06 확인).
  - query:            GET  {base}/search?q=…&format=json&(language·categories·pageno·time_range·safesearch·engines)
                      키 없음. → {query, results[], unresponsive_engines, …}
  - fetch (url 하나): POST {base}/fetch        {url, format?, max_chars?}   헤더 X-API-Key → {success, content, …}
  - fetch (urls):     POST {base}/fetch/batch  {urls[1..5], format?, max_chars?} 헤더 X-API-Key → {results[]}

워커는 요청 칸을 그대로 넘기고 서버 응답 객체를 그대로 돌려준다 (모양만, 내용은 안 바꿈. D55와 같은 원칙).
- 무엇을 검색할지·어떤 페이지를 읽을지·결과를 어떻게 쓸지는 AI 서버가 정한다. 워커는 고르거나 거르지 않는다.
- 본문 수집 항목의 success=false(batch), 응답 안 한 엔진(unresponsive_engines)도 그대로 돌려준다 (명세: 받는 쪽이 각각 확인).
- 응답이 객체가 아니거나 알려진 칸의 종류가 틀리면 BACKEND_ERROR("bad_response").
- 키(X-API-Key)는 설정(.env)에서만, 본문 수집에만 보낸다. 명세상 /search는 키가 필요 없다.
- 취소 API 없음 → 시간 초과는 InferenceTimeout(stopped=False), 원격 규칙(D58) 그대로. 재시도 없음.
- 401(키 없음·틀림)·403(막힌 주소) 등 4xx = BACKEND_ERROR(http_4xx), 408·429·5xx = BACKEND_UNAVAILABLE (http_json 규칙).
"""
from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlencode

import httpx

from ai_worker.exceptions import BackendError, BackendUnavailable, InferenceTimeout
from ai_worker.inference.llm.http_json import DEFAULT_MAX_RESPONSE_BYTES, make_client, post_json, get_json
from ai_worker.schemas.internal import SearchResult

QUERY_KEYS = ("q", "language", "categories", "pageno", "time_range", "safesearch", "engines")
FETCH_KEYS = ("format", "max_chars")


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
            call = self._query(params)
        elif action == "fetch":
            call = self._fetch(params)
        else:
            raise BackendError("bad_action")
        try:
            data = await asyncio.wait_for(call, timeout=budget_s)
        except (TimeoutError, httpx.TimeoutException):
            raise InferenceTimeout(stopped=False) from None
        except httpx.HTTPError:
            raise BackendUnavailable("connection") from None
        return SearchResult(data)

    async def _query(self, params: Mapping[str, Any]) -> dict[str, Any]:
        query = [(k, _query_value(params[k])) for k in QUERY_KEYS if k in params]
        query.append(("format", "json"))  # 응답 형식: 워커가 읽을 수 있는 모양 (요청 내용 아님)
        data = await get_json(self._client, f"{self._base}/search?{urlencode(query)}", {}, self._max)
        if not isinstance(data.get("results"), list) or not all(isinstance(r, dict) for r in data["results"]):
            raise BackendError("bad_response")
        return data

    async def _fetch(self, params: Mapping[str, Any]) -> dict[str, Any]:
        if self._key is None:
            raise BackendError("no_api_key")  # 설정에 키가 없다 → 서버가 401을 줄 요청은 보내지 않는다
        headers = {"X-API-Key": self._key}
        body = {k: params[k] for k in FETCH_KEYS if k in params}
        if "url" in params:
            data = await post_json(self._client, f"{self._base}/fetch", {"url": params["url"], **body}, headers, self._max)
            if not isinstance(data.get("success"), bool):
                raise BackendError("bad_response")
            return data
        urls = list(params["urls"])
        data = await post_json(self._client, f"{self._base}/fetch/batch", {"urls": urls, **body}, headers, self._max)
        results = data.get("results")
        # 명세: 요청한 주소 순서대로 하나씩. 개수가 다르면 어느 결과가 어느 주소인지 알 수 없다
        if not isinstance(results, list) or len(results) != len(urls) \
                or not all(isinstance(r, dict) and isinstance(r.get("success"), bool) for r in results):
            raise BackendError("bad_response")
        return data


def _query_value(value: Any) -> str:
    return str(value)  # 코덱이 글자·정수만 통과시킨다
