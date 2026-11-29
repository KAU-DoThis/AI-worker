"""RequestSource 구현 (boto3): 받기(롱 폴링)·삭제·숨김 시간 변경·되돌리기. (6단계)

- boto3는 동기라 asyncio.to_thread로 감싼다 (D36). 클라이언트 하나를 스레드끼리 같이 쓴다 (boto3 클라이언트는 스레드 안전).
- 받기는 롱 폴링 20초 (7.7). 그 사이 종료 신호로 기다림을 그만둬도 스레드 안의 호출은 끝까지 간다
  → 그때 받힌 메시지는 숨김 시간이 지나면 다시 보인다 (지우지 않으므로 잃지 않음).
- 꺼낸 횟수 같은 속성은 요청하지 않는다 (D22 철회 — 포기 판단은 워커 몫이 아님).
- 오류 문구에 큐 주소·메시지 내용을 싣지 않는다. 예외 타입 이름만 위로 간다 (lane이 기록).
"""
from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from ai_worker.contracts.transport import ReceivedMessage

LONG_POLL_S = 20
MAX_RECEIVE = 10


def make_client(region: str | None) -> Any:
    """SQS 클라이언트. 자격 증명은 boto3 기본 경로(환경 변수·AWS_PROFILE·인스턴스 역할)."""
    import boto3
    from botocore.config import Config

    config = Config(
        retries={"max_attempts": 3, "mode": "standard"},
        connect_timeout=5,
        read_timeout=LONG_POLL_S + 10,  # 롱 폴링보다 길게
        max_pool_connections=32,
    )
    return boto3.session.Session().client("sqs", region_name=region, config=config)


class SqsRequestSource:
    def __init__(self, client: Any, queue_url: str, *, visibility_s: int) -> None:
        self._client = client
        self._url = queue_url
        self._visibility_s = visibility_s  # 받을 때 직접 지정: 큐 기본값과 달라도 연장 주기와 맞는다 (Codex 12-4)

    async def receive(self, max_count: int) -> Sequence[ReceivedMessage]:
        count = max(1, min(max_count, MAX_RECEIVE))
        response = await asyncio.to_thread(
            self._client.receive_message, QueueUrl=self._url, MaxNumberOfMessages=count,
            WaitTimeSeconds=LONG_POLL_S, VisibilityTimeout=self._visibility_s)
        return [ReceivedMessage(m["MessageId"], m["ReceiptHandle"], m["Body"]) for m in response.get("Messages", [])]

    async def delete(self, receipt: str) -> None:
        await asyncio.to_thread(self._client.delete_message, QueueUrl=self._url, ReceiptHandle=receipt)

    async def change_visibility(self, receipt: str, seconds: int) -> None:
        await asyncio.to_thread(self._client.change_message_visibility, QueueUrl=self._url,
                                ReceiptHandle=receipt, VisibilityTimeout=seconds)

    async def release(self, receipt: str) -> None:
        await self.change_visibility(receipt, 0)
