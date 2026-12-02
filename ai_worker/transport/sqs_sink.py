"""ResultSink 구현 (boto3): 공용 결과 큐로 보내기. 성공 응답을 받은 뒤에만 돌아온다. (6단계)

보낼 곳은 설정의 공용 결과 큐 하나다. 요청이 목적지를 정하지 않는다 (원칙 8):
요청의 reply_to는 이 주소와 같은지 확인만 하고(schemas/v1.py), 보낼 때는 설정 값을 쓴다.
"""
from __future__ import annotations

import asyncio
from typing import Any


class SqsResultSink:
    def __init__(self, client: Any, queue_url: str) -> None:
        self._client = client
        self._url = queue_url

    async def send(self, body: str) -> None:
        response = await asyncio.to_thread(self._client.send_message, QueueUrl=self._url, MessageBody=body)
        if not response.get("MessageId"):
            raise ConnectionError("no_message_id")
