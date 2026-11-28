"""가짜 큐: 실제 SQS처럼 받은 메시지는 숨겨 두고, 삭제해야 사라지며, 되돌리면(숨김 0) 다시 보인다.

삭제·숨김 변경·되돌리기를 기록하고, 결과 발행 실패를 넣을 수 있다.
숨김 시간 만료는 expire_in_flight()로 테스트에서 직접 일으킨다.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from ai_worker.contracts.transport import ReceivedMessage


class UnknownReceipt(KeyError):
    """이미 삭제·되돌린 핸들이나 지난 수신의 핸들 (SQS의 ReceiptHandleIsInvalid)."""


@dataclass
class FakeRequestSource:
    visible: list[tuple[str, str]] = field(default_factory=list)  # (message_id, body)
    in_flight: dict[str, tuple[str, str]] = field(default_factory=dict)  # receipt → (message_id, body)
    deleted: list[str] = field(default_factory=list)   # 삭제된 message_id
    released: list[str] = field(default_factory=list)  # 되돌린 message_id
    visibility: list[tuple[str, int]] = field(default_factory=list)  # (message_id, 초)
    received_count: dict[str, int] = field(default_factory=dict)  # 테스트 확인용. 워커에는 주지 않는다 (D22)
    _ids: int = 0
    _receipts: int = 0

    def put(self, *bodies: str) -> list[str]:
        ids = []
        for body in bodies:
            self._ids += 1
            message_id = f"m{self._ids}"
            self.visible.append((message_id, body))
            ids.append(message_id)
        return ids

    async def receive(self, max_count: int) -> Sequence[ReceivedMessage]:
        taken, self.visible = self.visible[:max_count], self.visible[max_count:]
        out = []
        for message_id, body in taken:
            self._receipts += 1
            receipt = f"r{self._receipts}"
            self.in_flight[receipt] = (message_id, body)
            self.received_count[message_id] = self.received_count.get(message_id, 0) + 1
            out.append(ReceivedMessage(message_id, receipt, body))
        return out

    def _take(self, receipt: str) -> tuple[str, str]:
        if receipt not in self.in_flight:
            raise UnknownReceipt(receipt)
        return self.in_flight.pop(receipt)

    async def delete(self, receipt: str) -> None:
        message_id, _ = self._take(receipt)
        self.deleted.append(message_id)

    async def change_visibility(self, receipt: str, seconds: int) -> None:
        if receipt not in self.in_flight:
            raise UnknownReceipt(receipt)
        message_id, body = self.in_flight[receipt]
        self.visibility.append((message_id, seconds))
        if seconds == 0:
            del self.in_flight[receipt]
            self.visible.insert(0, (message_id, body))

    async def release(self, receipt: str) -> None:
        message_id, body = self._take(receipt)
        self.released.append(message_id)
        self.visible.insert(0, (message_id, body))

    def expire_in_flight(self) -> None:
        """숨김 시간이 다 된 것처럼 받은 메시지를 전부 다시 보이게 한다. 옛 핸들은 무효."""
        for message_id, body in self.in_flight.values():
            self.visible.append((message_id, body))
        self.in_flight.clear()


class SendFailed(ConnectionError):
    pass


@dataclass
class FakeResultSink:
    sent: list[str] = field(default_factory=list)
    fail_next: int = 0  # 앞으로 이만큼 발행 실패

    async def send(self, body: str) -> None:
        if self.fail_next > 0:
            self.fail_next -= 1
            raise SendFailed("fake send failure")
        self.sent.append(body)
