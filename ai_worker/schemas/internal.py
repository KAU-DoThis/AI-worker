"""워커 내부 요청·결과 모양. (2단계)

요청 칸은 전부 요청에서 오고, 워커가 채우는 것은 node_id·추론 결과·오류 코드뿐이다 (DESIGN 0절).
와이어 이름(큐 메시지 키)은 모른다. 변환은 schemas/v1.py.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from .errors import ErrorCode

TaskKind = Literal["jeff", "llm", "search"]
JEFF: TaskKind = "jeff"
LLM: TaskKind = "llm"
SEARCH: TaskKind = "search"  # 웹 검색·본문 수집 (D60)
SearchAction = Literal["query", "fetch"]


@dataclass(frozen=True, slots=True)
class RequestMeta:
    request_id: str
    expires_at: float  # UTC epoch 초, 유한한 양수. 기한 없음(0)은 형식 오류


@dataclass(frozen=True, slots=True)
class Choice:
    id: str
    text: str | None = None


@dataclass(frozen=True, slots=True)
class JeffRequest:
    meta: RequestMeta
    model: str                         # 노드가 준비한 모델의 등록 이름 (원칙 16)
    input: Mapping[str, Any]           # 판단할 상태. 그대로 넘김
    choices: tuple[Choice, ...]        # 순서 보존, id 중복 없음
    instructions: str | None = None
    options: Mapping[str, Any] = field(default_factory=dict)  # 거르지 않고 넘김 (D4)

    kind: TaskKind = field(default=JEFF, init=False)


@dataclass(frozen=True, slots=True)
class LlmRequest:
    meta: RequestMeta
    model: str
    messages: tuple[Mapping[str, Any], ...]                   # 프로토콜 표준 모양 (엔진 모양으로는 백엔드가 바꿈)
    options: Mapping[str, Any] = field(default_factory=dict)  # temperature·max_tokens·top_p
    tools: tuple[Mapping[str, Any], ...] = ()                 # {name, description, parameters}
    schema: Mapping[str, Any] | None = None                   # 구조화 출력의 JSON Schema

    kind: TaskKind = field(default=LLM, init=False)


@dataclass(frozen=True, slots=True)
class SearchRequest:
    """웹 검색(query) 또는 웹페이지 본문 수집(fetch). params는 검색 서버 API 칸 그대로 (워커가 고르거나 바꾸지 않음)."""

    meta: RequestMeta
    model: str                    # 노드가 준비한 검색 엔진의 등록 이름 (원칙 16)
    action: SearchAction
    params: Mapping[str, Any]     # query: q·language·… / fetch: url 또는 urls·format·max_chars

    kind: TaskKind = field(default=SEARCH, init=False)


InferenceRequest = JeffRequest | LlmRequest | SearchRequest


@dataclass(frozen=True, slots=True)
class JeffScore:
    probabilities: Mapping[str, float]  # 선택지 id → 확률. 고르기·문턱은 AI 서버 (원문 41)


@dataclass(frozen=True, slots=True)
class LlmResponse:
    response: Mapping[str, Any]  # 표준 결과 {content, tool_calls, finish_reason, structured_output} (D55)


@dataclass(frozen=True, slots=True)
class SearchResult:
    data: Mapping[str, Any]  # 검색 서버 응답 JSON 객체 그대로 (D60)


InferenceOutput = JeffScore | LlmResponse | SearchResult


@dataclass(frozen=True, slots=True)
class Success:
    request_id: str
    node_id: str
    model: str
    output: InferenceOutput
    expires_at: float | None = None


@dataclass(frozen=True, slots=True)
class Failure:
    """형식 오류처럼 request_id만 확보한 경우도 표현한다. model·expires_at은 확보했을 때만."""

    request_id: str
    node_id: str
    code: ErrorCode
    model: str | None = None
    expires_at: float | None = None


InferenceResult = Success | Failure


@dataclass(frozen=True, slots=True)
class FormatError:
    """확인된 형식 오류 (DESIGN 7.6). reason은 고정 문구, 요청 내용을 담지 않는다.
    request_id = 답해도 되는 요청일 때만 (ID와 reply_to를 둘 다 믿을 수 있음). None이면 답하지 않는다."""

    reason: str
    request_id: str | None = None
    code: ErrorCode = ErrorCode.BAD_REQUEST
