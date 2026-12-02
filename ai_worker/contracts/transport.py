"""큐 약속: RequestSource(수신 항목=메시지 ID·핸들·원문, 삭제, 숨김 시간 변경, 되돌리기) / ResultSink(보내기) / MessageCodec. (2단계)

- 수신 항목에 꺼낸 횟수(receive count)는 없다. 포기 판단은 워커 몫이 아니다 (D22 철회).
- 결과를 보낼 곳은 설정의 공용 결과 큐 하나다. 요청의 reply_to는 같은지 확인만 한다 (원칙 8).
- decode는 형식 오류를 예외가 아니라 FormatError 값으로 돌려준다. 그 밖의 예외는 lane이 되돌림 처리 (7.6).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from ai_worker.schemas.internal import FormatError, InferenceRequest, InferenceResult


@dataclass(frozen=True, slots=True)
class ReceivedMessage:
    message_id: str
    receipt: str  # 불투명한 수신 핸들
    body: str


class RequestSource(Protocol):
    async def receive(self, max_count: int) -> Sequence[ReceivedMessage]: ...

    async def delete(self, receipt: str) -> None: ...

    async def change_visibility(self, receipt: str, seconds: int) -> None: ...

    async def release(self, receipt: str) -> None:
        """되돌리기 = 숨김 시간 0."""
        ...


class ResultSink(Protocol):
    async def send(self, body: str) -> None:
        """성공 확인 후 반환. 실패는 예외로 전달 (원 요청은 삭제하지 않음)."""
        ...


class MessageCodec(Protocol):
    def decode(self, body: str) -> InferenceRequest | FormatError: ...

    def encode(self, result: InferenceResult) -> str: ...
