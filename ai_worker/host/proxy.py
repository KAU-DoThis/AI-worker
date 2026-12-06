"""부모 쪽: JeffEngine/LlmEngine/SearchEngine 모양으로 자식에 전달, 대기 호출 관리, 늦은 응답 버림. (3단계)

Connection 하나 = 자식 프로세스 하나 = 세대 하나.
- 호출마다 ID를 붙여 보내고, 답이 오면 ID로 짝을 맞춘다.
- 기한이 지나면 cancel을 보내고 잠깐(cancel_grace_s) 기다린다. stopped 판정은 Connection._cancel (DESIGN 7.3).
  기한이 지난 뒤 온 결과는 버린다. 보내기(잠금·drain 포함)도 기한 안에서만, 막히면 자식을 끝낸다.
- 자식이 죽거나 통로 규칙을 어기면 그 세대의 대기 호출은 전부 한 번씩 BACKEND_UNAVAILABLE로 끝난다 (D17).
"""
from __future__ import annotations

import asyncio
import time
from typing import Any

from ai_worker.exceptions import (
    BackendError,
    BackendUnavailable,
    BadRequest,
    InferenceTimeout,
    ModelNotServed,
    PageUnavailable,
    UnsupportedFeature,
    WorkerError,
)
from ai_worker.host import ipc
from ai_worker.schemas.errors import ErrorCode
from ai_worker.schemas.internal import (
    InferenceOutput,
    InferenceRequest,
    JeffRequest,
    JeffScore,
    LlmResponse,
    SearchRequest,
    SearchResult,
)

_ERRORS: dict[ErrorCode, type[WorkerError]] = {
    ErrorCode.BACKEND_UNAVAILABLE: BackendUnavailable,
    ErrorCode.MODEL_NOT_SERVED: ModelNotServed,
    ErrorCode.BAD_REQUEST: BadRequest,
    ErrorCode.BACKEND_ERROR: BackendError,
    ErrorCode.UNSUPPORTED_FEATURE: UnsupportedFeature,
    ErrorCode.PAGE_UNAVAILABLE: PageUnavailable,
}


def request_to_call(request: InferenceRequest) -> tuple[str, dict[str, Any]]:
    """요청 타입이 method를 정한다. 요청이 함수 이름을 고르는 길은 없다."""
    if isinstance(request, JeffRequest):
        return "score", {
            "model": request.model, "input": dict(request.input),
            "choices": [{"id": c.id, "text": c.text} for c in request.choices],
            "instructions": request.instructions, "options": dict(request.options),
        }
    if isinstance(request, SearchRequest):
        return "search", {"model": request.model, "action": request.action, "params": dict(request.params)}
    return "generate", {"model": request.model, "messages": [dict(m) for m in request.messages],
                        "options": dict(request.options), "tools": [dict(t) for t in request.tools],
                        "schema": None if request.schema is None else dict(request.schema)}


def output_from(method: str, output: dict[str, Any]) -> InferenceOutput:
    if method == "generate":
        response = output.get("response")
        if not isinstance(response, dict):
            raise BackendError("bad_output")
        return LlmResponse(response)
    if method == "search":
        data = output.get("data")
        if not isinstance(data, dict):
            raise BackendError("bad_output")
        return SearchResult(data)
    probabilities = output.get("probabilities")
    if not isinstance(probabilities, dict) or not all(
            type(v) in (int, float) for v in probabilities.values()):
        raise BackendError("bad_output")
    return JeffScore({k: float(v) for k, v in probabilities.items()})


class _SendStuck(BackendUnavailable):
    """쓰기를 시작했는데 기한 안에 다 못 씀 (자식이 stdin을 안 읽음). 일부만 갔을 수 있다."""


class _NotSent(BackendUnavailable):
    """기한 안에 쓰기를 시작조차 못 함 (직렬화 중 기한 지남, 또는 앞선 쓰기가 잠금을 쥔 채 막힘). 아무것도 안 갔다."""


class Connection:
    def __init__(self, process: asyncio.subprocess.Process, generation: int, *, cancel_grace_s: float) -> None:
        self.generation = generation
        self.process = process
        self._grace = cancel_grace_s
        self._pending: dict[int, asyncio.Future[ipc.Result | ipc.Error]] = {}
        self._cancel_acks: dict[int, asyncio.Future[bool]] = {}
        self._next_id = 0
        self._send_lock = asyncio.Lock()
        self._reaper: asyncio.Task[None] | None = None
        self.ready = asyncio.Event()
        self.closed = asyncio.Event()
        self.exited = asyncio.Event()  # 프로세스 종료를 실제로 확인함
        self.fatal: str | None = None
        # 엔진이 '작업 취소·프로세스 종료 = 일이 멈춤'을 보장하는가. ready 때 자식이 알려 준다.
        # 모르면 보장 안 함으로 본다 (HTTP 백엔드는 원격 서버가 계속 생성할 수 있음).
        self.cancel_stops_work = False

    # ---- 보내기 ----
    async def send(self, message: dict[str, Any], deadline: float) -> None:
        """잠금 대기·쓰기·drain 전부를 기한 안에 (DESIGN 7.3).
        쓰기 전에 기한이 지나면 _NotSent(아무것도 안 감). 쓰기 시작 뒤 막히면 자식을 끝내고 _SendStuck."""
        if self.closed.is_set() or self.process.stdin is None:
            raise BackendUnavailable("closed")
        line = ipc.dump(message)
        remaining = deadline - time.monotonic()  # 직렬화 시간을 뺀 뒤에 잰다
        if remaining <= 0:
            raise _NotSent("send_timeout")
        started = [False]
        try:
            await asyncio.wait_for(self._write(line, started), timeout=remaining)
        except TimeoutError:
            if not started[0]:
                raise _NotSent("send_timeout") from None  # 앞선 쓰기가 막힘 — 그 호출이 자식을 정리한다
            self.close(kill=True)
            raise _SendStuck("send_timeout") from None

    async def _write(self, line: bytes, started: list[bool]) -> None:
        assert self.process.stdin is not None
        async with self._send_lock:
            try:
                started[0] = True
                self.process.stdin.write(line)
                await self.process.stdin.drain()
            except (BrokenPipeError, ConnectionResetError, RuntimeError, OSError):
                raise BackendUnavailable("closed") from None

    # ---- 받기 ----
    async def read_loop(self) -> None:
        """자식 stdout을 끝까지 읽는다. 규칙 위반·EOF·상한 초과면 연결을 닫는다."""
        assert self.process.stdout is not None
        broken = True  # EOF(정상 종료)만 False
        try:
            while True:
                try:
                    line = await self.process.stdout.readline()
                except (ValueError, asyncio.LimitOverrunError):  # 줄 상한 초과
                    break
                if not line:
                    broken = False
                    break
                try:
                    message = ipc.parse_child(line)
                except ipc.IpcError:
                    break  # 통로 규칙을 어긴 자식은 더 믿지 않는다
                if not self._dispatch(message):
                    break
        finally:
            self.close(kill=broken)

    def _dispatch(self, message: ipc.ChildMessage) -> bool:
        if isinstance(message, ipc.Ready):
            self.cancel_stops_work = message.cancel_stops_work
            self.ready.set()
        elif isinstance(message, ipc.Fatal):
            self.fatal = message.code
            return False
        elif isinstance(message, ipc.Cancelled):
            self._ack(message.id, message.stopped, answered=True)
        else:  # Result | Error
            future = self._pending.pop(message.id, None)
            if future is not None and not future.done():
                future.set_result(message)
            else:
                self._ack(message.id, self._late_stopped(message), answered=True)
        return True

    def _late_stopped(self, message: ipc.Result | ipc.Error) -> bool:
        """기한 뒤에 온 답으로 본 중단 여부. 내용은 버린다."""
        if isinstance(message, ipc.Result):
            return True  # 엔진이 일을 끝냈다
        if message.code is ErrorCode.TIMEOUT:
            return message.stopped  # 엔진이 말한 중단 여부를 그대로
        return self.cancel_stops_work  # 그 밖의 오류: 원격이면 서버가 계속할 수 있다

    def _ack(self, call_id: int, stopped: bool, *, answered: bool = False) -> None:
        ack = self._cancel_acks.get(call_id)
        if ack is not None and not ack.done():
            ack.set_result((stopped, answered))

    # ---- 닫기 ----
    def close(self, *, kill: bool = False) -> None:
        """한 번만 실행된다. 대기 호출은 각각 한 번씩 BACKEND_UNAVAILABLE.
        EOF는 종료의 증거가 아니다: 잠깐 기다렸다가 안 끝나면 죽이고, 종료를 확인한 뒤에만 '멈춤'으로 본다."""
        if self.closed.is_set():
            return
        self.closed.set()
        for future in self._pending.values():
            if not future.done():
                future.set_exception(BackendUnavailable("exited"))
        self._pending.clear()
        self._reaper = asyncio.get_running_loop().create_task(self._reap(kill))

    async def _reap(self, kill_now: bool) -> None:
        if not kill_now:
            try:
                await asyncio.wait_for(self.process.wait(), timeout=self._grace)
            except TimeoutError:
                kill_now = True
        if kill_now and self.process.returncode is None:
            try:
                self.process.kill()
            except (ProcessLookupError, OSError):
                pass
            try:
                await asyncio.wait_for(self.process.wait(), timeout=10)
            except TimeoutError:
                pass
        exited = self.process.returncode is not None
        if exited:
            self.exited.set()
        for call_id in list(self._cancel_acks):
            self._ack(call_id, exited and self.cancel_stops_work)  # 자식이 죽어도 원격 서버는 멈춘 게 아닐 수 있다

    async def _stopped_by_exit(self) -> bool:
        """자식 종료로 작업 중단을 확정할 수 있는가: 종료를 확인했고, 엔진이 '프로세스가 멈추면 일도 멈춤'일 때만."""
        try:
            await asyncio.wait_for(self.exited.wait(), timeout=self._grace + 10)
        except TimeoutError:
            return False
        return self.cancel_stops_work

    # ---- 호출 ----
    async def call(self, request: InferenceRequest, deadline: float) -> InferenceOutput:
        if self.closed.is_set() or not self.ready.is_set():
            raise BackendUnavailable("not_ready")
        if deadline - time.monotonic() <= 0:
            raise InferenceTimeout(stopped=True)  # 보내지 않았다
        method, args = request_to_call(request)
        self._next_id += 1
        call_id = self._next_id
        future: asyncio.Future[ipc.Result | ipc.Error] = asyncio.get_running_loop().create_future()
        self._pending[call_id] = future
        try:
            try:
                await self.send({"t": "call", "id": call_id, "method": method, "args": args,
                                 "budget_s": deadline - time.monotonic()}, deadline)
            except _NotSent:
                self._pending.pop(call_id, None)
                raise InferenceTimeout(stopped=True) from None  # 아무것도 안 갔다
            except _SendStuck:
                self._pending.pop(call_id, None)
                raise InferenceTimeout(stopped=await self._stopped_by_exit()) from None  # 일부 갔을 수 있다
            try:
                reply = await asyncio.wait_for(asyncio.shield(future), timeout=max(0.0, deadline - time.monotonic()))
            except TimeoutError:
                self._pending.pop(call_id, None)
                if future.done() and not future.cancelled() and future.exception() is None:
                    # 기한이 끝나 깨어나는 사이 답이 왔다: 자식은 일을 끝내 cancel에 또 답하지 않는다 (Codex 21)
                    stopped, answered = self._late_stopped(future.result()), True
                else:
                    stopped, answered = await self._cancel(call_id)
                raise InferenceTimeout(stopped=stopped, answered=answered) from None
        finally:
            self._pending.pop(call_id, None)
        if isinstance(reply, ipc.Error):
            if reply.code is ErrorCode.TIMEOUT:
                raise InferenceTimeout(stopped=reply.stopped, answered=True)
            raise _ERRORS.get(reply.code, BackendError)(reply.reason or reply.code.value)
        return output_from(method, reply.output)

    async def _cancel(self, call_id: int) -> tuple[bool, bool]:
        """(stopped, answered). answered = 자식이 답했는가. stopped 판정 (DESIGN 7.3): True는 다음 경우만 —
        자식이 cancelled(stopped=true)로 답함 / 기한 뒤 성공 결과가 옴 / 프로세스 종료를 확인했고 엔진이 그걸 보장함.
        그 밖(답 없음, 원격 엔진, 늦은 TIMEOUT stopped=false, 늦은 오류인데 원격)은 False."""
        ack: asyncio.Future[tuple[bool, bool]] = asyncio.get_running_loop().create_future()
        self._cancel_acks[call_id] = ack
        try:
            if self.closed.is_set():
                return await self._stopped_by_exit(), False
            try:
                await self.send({"t": "cancel", "id": call_id}, time.monotonic() + self._grace)
            except BackendUnavailable:
                return await self._stopped_by_exit(), False
            try:
                return await asyncio.wait_for(ack, timeout=self._grace)
            except TimeoutError:
                return False, False
        finally:
            self._cancel_acks.pop(call_id, None)
