"""자식 입구: 로그 설정 → 어댑터 조립·로드 → 준비 알림 → 요청 처리. 자식 쪽 유일한 조립 지점. (3단계)

실행: `<엔진 가상 환경 python> -m ai_worker.host.child_main` (launcher가 셸 없이 띄운다).

- 자식 하나 = 엔진 하나 = 모델 하나. 엔진 라이브러리는 여기서만 불러온다 (선택 설치: 깔린 것만, D12).
- 원래 stdout은 IPC 전용으로 떼어 두고, fd 1은 stderr로 돌린다 → 라이브러리가 print해도 통로가 안 깨진다.
- 요청이 고를 수 있는 것은 등록된 모델 이름뿐이다. 이름이 다르면 MODEL_NOT_SERVED. 서버 쪽 이름(served_name)은 설정에서만.
- 호출마다 작업 하나. cancel이 오면 그 작업을 멈추고, 실제로 끝났을 때만 cancelled를 보낸다 (중단 확인).
- 오류는 코드만 보낸다. 예외 원문은 버린다 (원칙 17).
"""
from __future__ import annotations

import asyncio
import functools
import os
import sys
import threading
from collections.abc import Mapping
from typing import Any, BinaryIO

from ai_worker.exceptions import InferenceTimeout, WorkerError
from ai_worker.host import ipc
from ai_worker.schemas.errors import ErrorCode
from ai_worker.schemas.internal import Choice, JeffScore, LlmResponse, SearchResult


def build_engine(backend: str, settings: Mapping[str, Any], served: str) -> tuple[str, Any]:
    """조립 표: 백엔드 이름 → (method, 엔진). 표에 없는 이름은 거절. import는 고른 것만 한다."""
    chat = {"extra_body": settings.get("extra_body"), "features": settings.get("features")}  # 대화 모델 공통 설정
    if backend == "llm.vllm":  # 본체: 자식 안에서 직접 추론 (원문 17행)
        from ai_worker.inference.llm.vllm_backend import VllmBackend
        return "generate", VllmBackend(model=settings["model"], served_name=served,
                                       engine_args=list(settings.get("engine_args", [])),
                                       allow_media=settings.get("allow_media", False) is True, **chat)
    if backend == "jeff.local":  # 본체: 자식 안에서 Jeff 직접 추론 (원문 17·33행)
        from ai_worker.inference.jeff.local import JeffLocal
        return "score", JeffLocal(base=settings["base"], adapter=settings.get("adapter"))
    if backend == "llm.openai":
        from ai_worker.inference.llm.openai_backend import OpenAiBackend
        return "generate", OpenAiBackend(base_url=settings["base_url"], api_key=settings.get("api_key"), **chat)
    if backend == "llm.ollama":
        from ai_worker.inference.llm.ollama_backend import OllamaBackend
        return "generate", OllamaBackend(host=settings["host"], **chat)
    if backend == "llm.shs_cluster":  # 승현 클러스터 (큰 모델, 작업 등록 → 조회)
        from ai_worker.inference.llm.shs_cluster_backend import ShsClusterBackend
        return "generate", ShsClusterBackend(base_url=settings["base_url"],
                                             poll_interval_s=settings.get("poll_interval_s", 0.5),
                                             extra={k: settings[k] for k in ("keep_alive",) if k in settings},
                                             features=settings.get("features"))
    if backend == "search.shs":  # 승현 검색 서버 (웹 검색·본문 수집, D60)
        from ai_worker.inference.search.shs_search_backend import ShsSearchBackend
        return "search", ShsSearchBackend(base_url=settings["base_url"], api_key=settings.get("api_key"))
    if backend == "debug.echo":
        from ai_worker.inference.echo import EchoEngine
        return "generate", EchoEngine(settings)
    if backend == "debug.echo_jeff":
        from ai_worker.inference.echo import EchoEngine
        return "score", EchoEngine(settings)
    raise LookupError("unknown_backend")


class Child:
    def __init__(self, out: BinaryIO) -> None:
        self._out = out
        self._write_lock = threading.Lock()
        self._tasks: dict[int, asyncio.Task[None]] = {}
        self._sends: set[asyncio.Task[None]] = set()
        self._started: set[int] = set()  # 추론을 시작한 호출 (시작 전 취소와 구분)
        self._engine: Any = None
        self._method = ""
        self._name = ""
        self._served = ""

    async def send(self, message: dict[str, Any]) -> None:
        line = ipc.dump(message)

        def write() -> None:
            with self._write_lock:
                self._out.write(line)
                self._out.flush()

        await asyncio.to_thread(write)

    async def start(self, hello: ipc.Hello) -> bool:
        spec = hello.engine
        name, backend, settings = spec.get("name"), spec.get("backend"), spec.get("settings", {})
        if not isinstance(name, str) or not isinstance(backend, str) or not isinstance(settings, dict):
            await self.send({"t": "fatal", "code": "bad_spec"})
            return False
        served = str(settings.get("served_name") or name)
        try:
            self._method, self._engine = build_engine(backend, settings, served)
            load = getattr(self._engine, "load", None)
            if load is not None:
                await load()
        except LookupError:
            await self.send({"t": "fatal", "code": "unknown_backend"})
            return False
        except ImportError:
            await self.send({"t": "fatal", "code": "engine_not_installed"})  # 이 가상 환경에 엔진 라이브러리가 없다
            return False
        except Exception:
            await self.send({"t": "fatal", "code": "load_failed"})
            return False
        self._name = name
        self._served = served
        await self.send({"t": "ready", "ipc": ipc.IPC_VERSION, "cancel_stops_work": self._cancel_stops_work})
        return True

    def call(self, message: ipc.Call) -> None:
        if message.id in self._tasks:
            return  # 같은 ID 두 번: 무시 (부모 버그)
        task = asyncio.create_task(self._run(message))
        self._tasks[message.id] = task
        task.add_done_callback(functools.partial(self._done, message.id))

    def _done(self, call_id: int, task: asyncio.Task[None]) -> None:
        self._tasks.pop(call_id, None)
        started = call_id in self._started
        self._started.discard(call_id)
        # 시작도 하기 전에 취소됨 → 답을 못 보냈고, 아무 일도 안 했으니 멈춤 확정.
        # 시작한 호출이 취소로 끝났다면 답은 _run이 이미 정해 shield로 보내는 중이다 — 덮어쓰지 않는다.
        if task.cancelled() and not started:
            self._track(self._safe_send({"t": "cancelled", "id": call_id, "stopped": True}))

    def _track(self, coro: Any) -> asyncio.Future[None]:
        """답 보내기 작업은 전부 추적한다 — 종료 때 끝까지 기다리기 위해."""
        send = asyncio.ensure_future(coro)
        self._sends.add(send)
        send.add_done_callback(self._sends.discard)
        return send

    @property
    def _cancel_stops_work(self) -> bool:
        # 엔진이 명시적으로 '취소·프로세스 종료 = 일이 멈춤'이라고 선언했을 때만 True.
        # 선언이 없으면 보장 없음 (HTTP 백엔드는 원격 서버가 계속할 수 있음, DESIGN 7.3)
        return getattr(self._engine, "cancel_stops_work", False) is True

    async def _safe_send(self, message: dict[str, Any]) -> None:
        try:
            await self.send(message)
        except (OSError, ValueError):
            pass  # 부모가 이미 떠남

    def cancel(self, message: ipc.Cancel) -> None:
        task = self._tasks.get(message.id)
        if task is not None:
            task.cancel()

    async def _run(self, message: ipc.Call) -> None:
        self._started.add(message.id)
        reply: dict[str, Any]
        try:
            output = await self._invoke(message)
            reply = {"t": "result", "id": message.id, "output": output}
        except asyncio.CancelledError:
            reply = {"t": "cancelled", "id": message.id, "stopped": self._cancel_stops_work}
        except WorkerError as error:
            reply = {"t": "error", "id": message.id, "code": error.code}
            if isinstance(error, InferenceTimeout):
                reply["stopped"] = error.stopped
            elif (reason := ipc.reason_of(error)) is not None:
                reply["reason"] = reason
        except Exception:
            reply = {"t": "error", "id": message.id, "code": ErrorCode.BACKEND_ERROR.value}
        # 정해진 답은 취소가 와도 끝까지 보낸다 (보내는 중 cancel이 답을 'stopped=true'로 바꾸지 못하게)
        await asyncio.shield(self._track(self._deliver(message.id, reply)))

    async def _deliver(self, call_id: int, reply: dict[str, Any]) -> None:
        try:
            await self.send(reply)
        except ipc.IpcError:  # 결과가 줄 상한을 넘음
            await self._safe_send({"t": "error", "id": call_id, "code": ErrorCode.BACKEND_ERROR.value})
        except (OSError, ValueError):
            pass  # 부모가 이미 떠남

    async def _invoke(self, message: ipc.Call) -> dict[str, Any]:
        args = message.args
        if message.method != self._method:
            raise _Code(ErrorCode.BACKEND_ERROR)
        if args.get("model") != self._name:
            raise _Code(ErrorCode.MODEL_NOT_SERVED)
        options = args.get("options", {})
        if not isinstance(options, dict):
            raise _Code(ErrorCode.BAD_REQUEST)
        if message.method == "generate":
            messages = args.get("messages")
            if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
                raise _Code(ErrorCode.BAD_REQUEST)
            tools, schema = args.get("tools", []), args.get("schema")
            if (not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools)
                    or not (schema is None or isinstance(schema, dict))):
                raise _Code(ErrorCode.BAD_REQUEST)
            out = await self._engine.generate(self._served, messages, options, budget_s=message.budget_s,
                                              tools=tools, schema=schema)
            if not isinstance(out, LlmResponse):
                raise _Code(ErrorCode.BACKEND_ERROR)
            return {"response": dict(out.response)}
        if message.method == "search":
            action, params = args.get("action"), args.get("params")
            if action not in ("query", "fetch") or not isinstance(params, dict):
                raise _Code(ErrorCode.BAD_REQUEST)
            out = await self._engine.search(self._served, action, params, budget_s=message.budget_s)
            if not isinstance(out, SearchResult):
                raise _Code(ErrorCode.BACKEND_ERROR)
            return {"data": dict(out.data)}
        raw_choices, inp = args.get("choices"), args.get("input")
        if not isinstance(raw_choices, list) or not isinstance(inp, dict):
            raise _Code(ErrorCode.BAD_REQUEST)
        try:
            choices = [Choice(c["id"], c.get("text")) for c in raw_choices]
        except (TypeError, KeyError):
            raise _Code(ErrorCode.BAD_REQUEST) from None
        out = await self._engine.score(self._served, inp, choices, args.get("instructions"), options,
                                       budget_s=message.budget_s)
        if not isinstance(out, JeffScore):
            raise _Code(ErrorCode.BACKEND_ERROR)
        return {"probabilities": dict(out.probabilities)}

    async def stop(self) -> None:
        """호출 작업을 취소·정리한 뒤, 이미 정해진 답(결과·중단 확인)이 다 나갈 때까지 기다린다.
        부모 stop 기한이 지나면 부모가 강제 종료한다."""
        for task in list(self._tasks.values()):
            task.cancel()
        await asyncio.gather(*self._tasks.values(), return_exceptions=True)
        while self._sends:  # 취소 처리 중 새 답 보내기가 생길 수 있어 빌 때까지
            await asyncio.gather(*list(self._sends), return_exceptions=True)
        close = getattr(self._engine, "close", None)  # 엔진 정리 (vLLM: 엔진 코어 손자를 정상 종료)
        if close is not None:
            try:
                await close()
            except Exception:
                pass  # 남은 손자는 부모의 프로세스 그룹 종료가 끝낸다 (D43)


class _Code(WorkerError):
    def __init__(self, code: ErrorCode) -> None:
        super().__init__(code.value)
        self.code = code.value


def _reader(stream: BinaryIO, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue[bytes | None]) -> None:
    """stdin을 한 줄씩 읽는 스레드 (윈도우·리눅스 공통). EOF·상한 초과면 None."""
    while True:
        line = stream.readline(ipc.MAX_LINE_BYTES + 1)
        if not line or (len(line) > ipc.MAX_LINE_BYTES):
            loop.call_soon_threadsafe(queue.put_nowait, None)
            return
        loop.call_soon_threadsafe(queue.put_nowait, line)


async def run(stdin: BinaryIO, out: BinaryIO) -> int:
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[bytes | None] = asyncio.Queue()
    threading.Thread(target=_reader, args=(stdin, loop, queue), daemon=True).start()
    child = Child(out)
    started = False
    while True:
        line = await queue.get()
        if line is None:  # 부모가 파이프를 닫음 = 종료
            break
        try:
            message = ipc.parse_parent(line)
        except ipc.IpcError:
            await child.send({"t": "fatal", "code": "bad_message"})
            break
        if isinstance(message, ipc.Hello):
            if started or not await child.start(message):
                break
            started = True
        elif not started:
            await child.send({"t": "fatal", "code": "no_hello"})
            break
        elif isinstance(message, ipc.Call):
            child.call(message)
        elif isinstance(message, ipc.Cancel):
            child.cancel(message)
        elif isinstance(message, ipc.Shutdown):
            break
    await child.stop()
    return 0


def main() -> None:
    out = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)  # IPC 전용
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())                # 나머지 print는 stderr로
    sys.stdout = sys.stderr
    code = asyncio.run(run(sys.stdin.buffer, out))
    out.close()
    os._exit(code)  # 엔진 라이브러리의 남은 스레드가 종료를 막지 않게


if __name__ == "__main__":
    main()
