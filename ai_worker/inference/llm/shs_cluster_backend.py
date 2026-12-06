"""SHS Cluster 백엔드: 승현 클러스터(큰 LLM)로 넘기는 **원격 모델용** 통로 (원문 24~25행).

기준 = 팀 노션 API 명세서의 SHS Cluster 절 (12/06 확인). OpenAI 호환이 아니라 '작업 등록 → 조회' 방식이다.
  1. POST {base}/api/tasks  {task_type: "llm_generate", payload: {model, system, prompt, temperature, top_p, max_tokens, format}}
     → {id, status}
  2. GET {base}/api/tasks/{id} 를 기한 안에서 되풀이 → status "completed"면 result_json.response (문자열)

클러스터가 받는 것은 system 한 줄 + prompt 한 줄뿐이다. 그래서 (모양만 바꾸고 내용은 안 바꿈, D55):
- 대화는 [system(선택), user] 한 번짜리만 넘긴다. 여러 번 오간 대화·도구 결과는 이어 붙이지 않고 UNSUPPORTED_FEATURE.
- 도구 호출은 못 한다 → UNSUPPORTED_FEATURE.
- 구조화 출력(json_schema)은 클러스터에 스키마를 넘길 칸이 없다. 기본은 UNSUPPORTED_FEATURE.
  설정 features에 json_schema를 적은 노드만 format "json"으로 보내고 응답을 JSON 객체로 풀어 준다
  (스키마를 지키는지는 엔진이 아니라 AI 서버가 검사한다).
- 클러스터는 생성이 길이 한도로 끊겼는지 알려 주지 않는다. 완료된 응답은 finish_reason "stop"으로 돌려준다.

명세에 '설명용 예시'·'확인 필요'로 적힌 칸(등록 응답 전체·실패 상태 이름)은 승현 서버로 시험할 때 맞춘다.
- 기다리는 상태: pending·queued·assigned·running. 끝난 실패: failed·error·cancelled·canceled → BACKEND_ERROR.
  그 밖의 상태는 모르는 응답이라 BACKEND_ERROR (추측해서 기다리지 않는다).
- 취소 API가 명세에 없다. 시간 초과 = InferenceTimeout(stopped=False): 클러스터가 작업을 멈췄는지 모른다 (DESIGN 7.3).
- 재시도 없음. 주소는 설정에서만, HTTP 안전장치는 http_json.
"""
from __future__ import annotations

import asyncio
import math
import re
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import httpx

from ai_worker.exceptions import BackendError, BackendUnavailable, InferenceTimeout, UnsupportedFeature
from ai_worker.inference.llm import chat_format
from ai_worker.inference.llm.http_json import DEFAULT_MAX_RESPONSE_BYTES, get_json, make_client, post_json
from ai_worker.schemas.internal import LlmResponse

TASK_TYPE = "llm_generate"
WAITING = frozenset({"pending", "queued", "assigned", "running"})
FAILED = frozenset({"failed", "error", "cancelled", "canceled"})
OPTIONS = ("temperature", "top_p", "max_tokens")  # 프로토콜 옵션. 클러스터 칸 이름과 같다
_TASK_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,128}")  # 주소에 그대로 붙이므로 글자를 묶는다
_SETTING_KEYS = frozenset({"keep_alive"})  # 모델별 고정 칸 (설정에서만)


class ShsClusterBackend:
    cancel_stops_work = False  # 취소 API가 없다. 끊어도 클러스터가 멈췄는지 모른다 (DESIGN 7.3)

    def __init__(self, *, base_url: str, transport: Any = None, poll_interval_s: float = 0.5,
                 max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES, extra: Mapping[str, Any] | None = None,
                 features: Collection[str] | None = None) -> None:
        if not base_url:
            raise ValueError("base_url is required")
        if isinstance(poll_interval_s, bool) or not isinstance(poll_interval_s, (int, float)) \
                or not math.isfinite(poll_interval_s) or not 0 < poll_interval_s <= 10:
            raise ValueError("bad_poll_interval")
        if max_response_bytes <= 0:
            raise ValueError("max_response_bytes must be positive")
        extra = dict(extra or {})
        if not _SETTING_KEYS.issuperset(extra):
            raise ValueError("bad_extra")
        # 도구는 못 한다. json_schema는 노드가 적었을 때만 (위 설명). 안 적으면 아무 기능도 없음
        wanted = frozenset() if features is None else chat_format.check_features(features)
        if chat_format.TOOLS in wanted:
            raise ValueError("bad_features")
        self._features = wanted
        self._base = base_url.rstrip("/")
        self._poll = float(poll_interval_s)
        self._max = max_response_bytes
        self._extra = extra
        self._client = make_client(transport)

    async def generate(
        self,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        options: Mapping[str, Any],
        *,
        budget_s: float,
        tools: Sequence[Mapping[str, Any]] = (),
        schema: Mapping[str, Any] | None = None,
    ) -> LlmResponse:
        if budget_s <= 0:
            raise InferenceTimeout(stopped=True)  # 아무것도 보내지 않았다
        if set(options) - set(OPTIONS):
            raise BackendError("reserved_option")
        chat_format.require(self._features, tools, schema)
        system, prompt = _single_turn(messages)
        payload: dict[str, Any] = {**self._extra, "model": model, "prompt": prompt,
                                   "format": "json" if schema is not None else "text"}
        if system is not None:
            payload["system"] = system
        payload.update((k, options[k]) for k in OPTIONS if k in options)
        try:
            response = await asyncio.wait_for(self._run(payload), timeout=budget_s)
        except (TimeoutError, httpx.TimeoutException):
            raise InferenceTimeout(stopped=False) from None
        except httpx.HTTPError:
            raise BackendUnavailable("connection") from None
        return chat_format.standard(response, [], "stop", messages, schema is not None)

    async def _run(self, payload: Mapping[str, Any]) -> str:
        created = await post_json(self._client, f"{self._base}/api/tasks",
                                  {"task_type": TASK_TYPE, "payload": dict(payload)}, {}, self._max)
        task_id = created.get("id")
        if isinstance(task_id, bool) or not isinstance(task_id, (int, str)) \
                or not _TASK_ID_RE.fullmatch(str(task_id)):
            raise BackendError("bad_response")
        url = f"{self._base}/api/tasks/{task_id}"
        state = created
        while True:
            status = state.get("status")
            if status == "completed":
                return _response_text(state)
            if status in FAILED:
                raise BackendError("task_failed")
            if status not in WAITING:
                raise BackendError("bad_response")
            await asyncio.sleep(self._poll)
            state = await get_json(self._client, url, {}, self._max)
            polled = state.get("id")
            if type(polled) is not type(task_id) or polled != task_id:
                # 번호가 없거나 다르면 이 작업의 결과라고 확인할 수 없다. 다른 요청의 결과를 섞지 않는다 (Codex 22)
                raise BackendError("bad_response")


def _single_turn(messages: Sequence[Mapping[str, Any]]) -> tuple[str | None, str]:
    """[user] 또는 [system, user]만. 그 밖은 이어 붙여야 하므로 넘기지 않는다."""
    roles = [m.get("role") for m in messages]
    if roles == ["user"]:
        return None, messages[0]["content"]
    if roles == ["system", "user"]:
        return messages[0]["content"], messages[1]["content"]
    raise UnsupportedFeature("multi_turn")


def _response_text(state: Mapping[str, Any]) -> str:
    result = state.get("result_json")
    text = result.get("response") if isinstance(result, dict) else None
    if not isinstance(text, str):
        raise BackendError("bad_response")
    return text
