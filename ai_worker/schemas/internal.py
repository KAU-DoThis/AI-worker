"""워커 내부 요청·결과 모양. (2단계)

요청 칸은 전부 요청에서 오고, 워커가 채우는 것은 node_id·추론 결과·오류 코드뿐이다 (DESIGN 0절).
와이어 이름(큐 메시지 키)은 모른다. 변환은 schemas/v1.py.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from .errors import ErrorCode

TaskKind = Literal["jeff", "llm"]
JEFF: TaskKind = "jeff"
LLM: TaskKind = "llm"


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
    messages: tuple[Mapping[str, Any], ...]                   # 메시지 내부 칸은 보존
    options: Mapping[str, Any] = field(default_factory=dict)  # temperature·tools 등 전부 (D4)

    kind: TaskKind = field(default=LLM, init=False)


InferenceRequest = JeffRequest | LlmRequest


@dataclass(frozen=True, slots=True)
class JeffScore:
    probabilities: Mapping[str, float]  # 선택지 id → 확률. 고르기·문턱은 AI 서버 (원문 41)


@dataclass(frozen=True, slots=True)
class LlmResponse:
    response: Mapping[str, Any]  # 엔진 응답 그대로, tool_calls 포함 (D5)


InferenceOutput = JeffScore | LlmResponse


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
    """확인된 형식 오류 (DESIGN 7.6). reason은 고정 문구, 요청 내용을 담지 않는다."""

    reason: str
    request_id: str | None = None
