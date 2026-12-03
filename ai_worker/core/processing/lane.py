"""큐 하나의 루프: 슬롯 확보 → 받기 → 해석(codec) → 실행 맡기기 → 결과 직렬화·보내기 → 삭제 → 반납. (6단계)

- 이 큐의 모델이 **하나라도 준비**일 때만 받는다. 하나도 없으면 꺼내지 않고 기다린다 (원칙 14, D57).
- 큐 슬롯을 먼저 잡고 그 수만큼만 꺼낸다. 남은 슬롯은 바로 반납 (7.2-1). 메시지 하나 = 슬롯 하나, finally에서 반납.
- 받은 직후부터 삭제·되돌리기가 끝날 때까지 숨김 시간을 연장한다. 모든 종료 경로에서 연장을 멈춘다 (7.5).
- 삭제는 결과를 보낸 뒤에만 (원칙 10, 예외 없음). 기한이 지난 요청도 EXPIRED_REQUEST로 답한 뒤 지운다.
- 답할 곳을 믿을 수 없는 메시지(ID·reply_to)는 답하지도 지우지도 되돌리지도 않는다: 숨김 시간이 끝나면 큐가 다시
  보여 주고, 정리는 요청 큐의 redrive 정책 몫이다. 바로 되돌리면 같은 메시지를 쉬지 않고 다시 꺼내게 된다.
- 결과 발행이 실패하면 지우지도 되돌리지도 않는다: 연장만 멈추고 숨김 시간이 끝나면 큐가 다시 보여 준다 (D32 원 요청 보존).
- codec이 형식 오류로 확인하지 못한 예외는 삭제하지 않고 되돌린다 (7.6).
- 정상 종료: 받기를 멈추고, 처리 중인 것만 끝내고, 못 끝낸 건 지우지 않는다 (원칙 15).
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence

from ai_worker.config.schema import QueueConfig
from ai_worker.contracts.transport import MessageCodec, ReceivedMessage, RequestSource, ResultSink
from ai_worker.core.models.engine_state import EngineState
from ai_worker.core.processing.executor import Executor, Outcome
from ai_worker.core.processing.scheduler import Slots
from ai_worker.observability.logs import error_reason, record
from ai_worker.schemas.errors import ErrorCode
from ai_worker.schemas.internal import Failure, FormatError, InferenceResult

MAX_RECEIVE = 10  # SQS 한 번에 받는 최대 수
RECEIVE_ERROR_PAUSE_S = 5.0
EMPTY_PAUSE_S = 0.05  # 빈손으로 바로 돌아오는 큐(롱 폴링 꺼짐 등)에서 헛돌지 않게. 롱 폴링 뒤에 붙으면 무시할 만큼 짧다


class Lane:
    def __init__(self, queue: QueueConfig, *, source: RequestSource, sink: ResultSink, codec: MessageCodec,
                 executor: Executor, engines: Sequence[EngineState], node_id: str, visibility_s: int,
                 clock=time.time) -> None:
        self.queue = queue
        self._source = source
        self._sink = sink
        self._codec = codec
        self._executor = executor
        self._engines = tuple(engines)
        self._node_id = node_id
        self._visibility_s = visibility_s
        self._slots = Slots(queue.max_inflight)
        self._tasks: set[asyncio.Task[None]] = set()
        self._clock = clock  # 요청 기한(UTC epoch)을 읽는 시계. 테스트에서 바꾼다

    # ---- 루프 ----
    async def run(self, stopping: asyncio.Event) -> None:
        stop_wait = asyncio.ensure_future(stopping.wait())
        try:
            while not stopping.is_set():
                if not await self._until(self._slots.wait_free(), stop_wait):
                    break
                # 준비 확인은 꺼내기 바로 앞에서: 슬롯을 기다리는 동안 엔진이 죽을 수 있다 (Codex 20-1)
                if not await self._until(self._any_ready(), stop_wait):
                    break
                if not any(e.is_ready for e in self._engines):  # 확인이 끝나고 깨어나는 사이 죽은 경우 (Codex 20재-1)
                    continue
                n = self._slots.take_up_to(MAX_RECEIVE)
                messages: Sequence[ReceivedMessage] = ()
                try:
                    receive = asyncio.ensure_future(self._source.receive(n))
                    if not await self._until(receive, stop_wait):
                        self._slots.release(n)
                        break
                    messages = receive.result()
                except Exception as error:  # 큐 연결 오류: 잠깐 쉬고 다시 (메시지는 큐에 그대로)
                    self._slots.release(n)
                    record("receive_failed", queue=self.queue.name, reason=error_reason(error))
                    if not await self._until(asyncio.sleep(RECEIVE_ERROR_PAUSE_S), stop_wait):
                        break
                    continue
                self._slots.release(n - len(messages))
                if not messages:
                    if not await self._until(asyncio.sleep(EMPTY_PAUSE_S), stop_wait):
                        break
                    continue
                for message in messages:
                    task = asyncio.create_task(self._handle(message))
                    self._tasks.add(task)
                    task.add_done_callback(self._tasks.discard)
        finally:
            stop_wait.cancel()

    async def drain(self, timeout_s: float) -> int:
        """처리 중인 메시지가 끝날 때까지 기다린다. 못 끝낸 수를 돌려준다 (지우지 않는다 — 큐가 다시 보여 준다)."""
        if not self._tasks:
            return 0
        _, pending = await asyncio.wait(set(self._tasks), timeout=timeout_s)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        return len(pending)

    async def _any_ready(self) -> None:
        logged = False
        while True:
            signals = [e.change_signal() for e in self._engines]  # 확인보다 먼저 잡는다: 그 사이 변화도 신호에 남는다
            if any(e.is_ready for e in self._engines):
                return
            if not logged:  # 쉬기 시작할 때 한 번만
                record("queue_waiting", queue=self.queue.name, reason="no_ready_engine")
                logged = True
            if not signals:  # 이 노드에 이 큐의 모델이 하나도 없음: 종료 신호까지 쉰다
                await asyncio.Event().wait()
            waiting = [asyncio.ensure_future(s.wait()) for s in signals]
            try:
                await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for w in waiting:
                    w.cancel()

    @staticmethod
    async def _until(work, stop_wait: asyncio.Future) -> bool:
        """work가 끝나면 True, 그 전에 종료 신호가 오면 work를 취소하고 False."""
        work = asyncio.ensure_future(work)
        await asyncio.wait({work, stop_wait}, return_when=asyncio.FIRST_COMPLETED)
        if work.done():
            return True
        work.cancel()
        await asyncio.gather(work, return_exceptions=True)
        return False

    # ---- 메시지 하나 ----
    async def _handle(self, message: ReceivedMessage) -> None:
        keeper = asyncio.create_task(self._keep_hidden(message))
        try:
            await self._process(message)
        finally:
            keeper.cancel()
            await asyncio.gather(keeper, return_exceptions=True)
            self._slots.release()

    async def _process(self, message: ReceivedMessage) -> None:
        try:
            decoded = self._codec.decode(message.body)
        except Exception as error:  # 형식 오류로 확인 안 됨: 정상 메시지일 수 있으니 지우지 않는다 (7.6)
            record("decode_crashed", queue=self.queue.name, reason=error_reason(error))
            await self._release(message)
            return

        if isinstance(decoded, FormatError):
            if decoded.request_id is None:
                record("format_error_no_id", queue=self.queue.name, reason=decoded.reason,
                       message_id=message.message_id)
                return
            record("format_error", queue=self.queue.name, request_id=decoded.request_id, reason=decoded.reason)
            await self._reply(message, Failure(decoded.request_id, self._node_id, decoded.code))
            return

        left = decoded.meta.expires_at - self._clock()
        if left <= 0:  # 추론하지 않고 만료로 답한다
            record("expired_on_receive", queue=self.queue.name, request_id=decoded.meta.request_id)
            await self._reply(message, Failure(decoded.meta.request_id, self._node_id, ErrorCode.EXPIRED_REQUEST,
                                               decoded.model, decoded.meta.expires_at))
            return
        deadline = time.monotonic() + left
        outcome = await self._executor.run(decoded, deadline, allowed=self.queue.models)
        if outcome is Outcome.RELEASE:
            record("model_busy_released", queue=self.queue.name, request_id=decoded.meta.request_id)
            await self._release(message)
            return
        await self._reply(message, outcome)

    async def _reply(self, message: ReceivedMessage, result: InferenceResult) -> None:
        try:
            body = self._codec.encode(result)
            await self._sink.send(body)
        except Exception as error:  # 원 요청은 남긴다: 숨김 시간이 끝나면 다시 보인다
            record("result_send_failed", queue=self.queue.name, request_id=result.request_id,
                   reason=error_reason(error))
            return
        record("result_sent", queue=self.queue.name, request_id=result.request_id,
               ok=not isinstance(result, Failure),
               code=result.code.value if isinstance(result, Failure) else None)
        await self._delete(message)

    async def _delete(self, message: ReceivedMessage) -> None:
        try:
            await self._source.delete(message.receipt)
        except Exception as error:  # 핸들 만료 등: 큐가 다시 보여 주면 중복 처리 (원칙 10: 두 번 처리돼도 안전)
            record("delete_failed", queue=self.queue.name, reason=error_reason(error))

    async def _release(self, message: ReceivedMessage) -> None:
        try:
            await self._source.release(message.receipt)
        except Exception as error:
            record("release_failed", queue=self.queue.name, reason=error_reason(error))

    async def _keep_hidden(self, message: ReceivedMessage) -> None:
        """숨김 시간의 1/3마다 숨김을 다시 visibility_s로 늘린다 (7.5). 한 번 실패해도 다음 주기에 다시 한다:
        남은 숨김이 2/3 있으므로 일시 오류 한두 번은 메시지가 다시 보이기 전에 회복된다 (Codex 12-4)."""
        period = self._visibility_s / 3
        while True:
            await asyncio.sleep(period)
            try:
                await self._source.change_visibility(message.receipt, self._visibility_s)
            except Exception as error:
                record("extend_failed", queue=self.queue.name, reason=error_reason(error))
