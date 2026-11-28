"""엔진별 Python으로 자식 실행(셸 없이), EngineHandle 구현. 세대 관리, 자식 종료 시 그 세대 대기 호출을 한 번만 실패 처리. (3단계)

- 실행: `[python, "-m", "ai_worker.host.child_main"]`. python 경로는 node.yaml에서만 온다. 셸 없음.
- 노드와 엔진은 같은 OS에서 돈다 (D40, vLLM 노드는 리눅스·WSL 안에서 통째로).
- 엔진 설정(키 포함)은 argv·환경 변수가 아니라 hello 메시지로 넘긴다. 자식 환경에서 AWS_* 는 뺀다(자식은 큐를 안 만짐).
- 자식 stderr는 기본으로 읽어서 버린다 — 엔진 라이브러리가 프롬프트를 찍을 수 있어서 (원칙 17).
  개발 때만 forward_stderr=True.
- 세대: start()마다 1씩 늘고 재사용하지 않는다. 옛 세대로 부르면 BackendUnavailable.
- 종료 알림: 세대마다 한 번. 대기 호출 실패 처리는 Connection.close가 한 번.
"""
from __future__ import annotations

import asyncio
import os
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ai_worker.contracts.engine import ExitNotice
from ai_worker.exceptions import BackendUnavailable
from ai_worker.host import ipc
from ai_worker.host.proxy import Connection
from ai_worker.schemas.internal import InferenceOutput, InferenceRequest

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]  # ai_worker가 들어 있는 폴더 (설치 안 한 개발 환경도 되게)


_ENV_ALLOW = frozenset({
    "PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE",
    "LOCALAPPDATA", "APPDATA", "LANG", "LANGUAGE", "LC_ALL", "LC_CTYPE", "TZ", "PYTHONIOENCODING", "PYTHONUTF8",
    "LD_LIBRARY_PATH",
})
_ENV_PREFIX_ALLOW = ("CUDA_", "NVIDIA_", "HF_", "HUGGINGFACE_", "TRANSFORMERS_", "VLLM_", "TORCH", "PYTORCH_",
                     "OMP_", "MKL_", "NCCL_", "TRITON_")
_SECRETISH = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "AUTH")


def child_env(base: Mapping[str, str], extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """자식에게 줄 환경 변수: 엔진 실행에 필요한 것만 허용 목록으로 (비밀처럼 보이는 이름은 허용 목록이어도 뺀다).
    엔진에 꼭 필요한 키는 node.yaml에서 extra로 명시해야만 넘어간다.
    AWS 공유 자격 증명·설정 파일·인스턴스 메타데이터는 막아 둔다 (자식은 큐를 만지지 않음).
    사용자 프로필 자체의 격리(별도 OS 계정 등)는 배포 쪽 몫이다."""
    env: dict[str, str] = {}
    for key, value in base.items():
        upper = key.upper()
        if any(word in upper for word in _SECRETISH):
            continue
        if upper in _ENV_ALLOW or upper.startswith(_ENV_PREFIX_ALLOW):
            env[key] = value
    env.update(extra or {})
    env["AWS_SHARED_CREDENTIALS_FILE"] = os.devnull
    env["AWS_CONFIG_FILE"] = os.devnull
    env["AWS_EC2_METADATA_DISABLED"] = "true"
    return env


class ChildEngineHandle:
    def __init__(self, *, python: str, spec: Mapping[str, Any], cancel_grace_s: float = 2.0,
                 forward_stderr: bool = False, extra_env: Mapping[str, str] | None = None) -> None:
        if not python:
            raise ValueError("python is required")
        self._python = python
        self._spec = dict(spec)
        self._grace = cancel_grace_s
        self._forward = forward_stderr
        self._extra_env = dict(extra_env or {})
        self.generation = 0
        self._conn: Connection | None = None
        self._callbacks: list[Callable[[ExitNotice], None]] = []
        self._notified: set[int] = set()
        self._tasks: set[asyncio.Task[Any]] = set()

    # ---- EngineHandle ----
    async def start(self) -> int:
        old = self._conn
        if old is not None and old.process.returncode is None:
            await self.stop(old.generation, deadline=time.monotonic() + 30)  # 기존 자식 종료 확인 후 다음 세대
        process = await asyncio.create_subprocess_exec(
            self._python, "-m", "ai_worker.host.child_main",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            cwd=str(_PACKAGE_ROOT), env=child_env(os.environ, self._extra_env), limit=ipc.MAX_LINE_BYTES + 1,
        )
        self.generation += 1
        conn = Connection(process, self.generation, cancel_grace_s=self._grace)
        self._conn = conn
        self._spawn(conn.read_loop())
        self._spawn(self._drain_stderr(process))
        self._spawn(self._watch(conn))
        try:
            await conn.send({"t": "hello", "ipc": ipc.IPC_VERSION, "engine": self._spec}, time.monotonic() + 10)
        except BackendUnavailable:
            pass  # 바로 죽은 자식: wait_ready가 알린다
        return conn.generation

    async def wait_ready(self, generation: int, *, deadline: float) -> None:
        conn = self._current(generation)
        ready = asyncio.ensure_future(conn.ready.wait())
        closed = asyncio.ensure_future(conn.closed.wait())
        try:
            await asyncio.wait({ready, closed}, timeout=max(0.0, deadline - time.monotonic()),
                               return_when=asyncio.FIRST_COMPLETED)
        finally:
            ready.cancel()
            closed.cancel()
        if not conn.ready.is_set() or conn.closed.is_set():
            raise BackendUnavailable("not_ready")

    async def invoke(self, generation: int, request: InferenceRequest, *, deadline: float) -> InferenceOutput:
        return await self._current(generation).call(request, deadline)

    async def stop(self, generation: int, *, deadline: float) -> None:
        conn = self._conn
        if conn is None or conn.generation != generation:
            return  # 그 세대는 이미 교체됨 (start가 종료를 확인했다)
        process = conn.process
        if process.returncode is None:
            try:
                await conn.send({"t": "shutdown"}, deadline)  # 막히면 기다리지 않고 아래에서 강제 종료
            except BackendUnavailable:
                pass
            if process.stdin is not None:
                try:
                    process.stdin.close()
                except (OSError, RuntimeError):
                    pass
            try:
                await asyncio.wait_for(process.wait(), timeout=max(0.0, deadline - time.monotonic()))
            except TimeoutError:
                process.kill()
                try:
                    await asyncio.wait_for(process.wait(), timeout=10)
                except TimeoutError:
                    raise BackendUnavailable("stop_failed") from None
        try:
            await asyncio.wait_for(conn.closed.wait(), timeout=10)
        except TimeoutError:
            conn.close(kill=True)
        self._notify(conn.generation, process.returncode)

    def on_exit(self, callback: Callable[[ExitNotice], None]) -> None:
        self._callbacks.append(callback)

    # ---- 내부 ----
    def _current(self, generation: int) -> Connection:
        conn = self._conn
        if conn is None or conn.generation != generation or conn.closed.is_set():
            raise BackendUnavailable("stale_generation")
        return conn

    def _spawn(self, coro: Any) -> None:
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _watch(self, conn: Connection) -> None:
        code = await conn.process.wait()
        await conn.closed.wait()  # read_loop가 EOF를 보고 대기 호출을 정리한 뒤
        self._notify(conn.generation, code)

    async def _drain_stderr(self, process: asyncio.subprocess.Process) -> None:
        if process.stderr is None:
            return
        while True:
            chunk = await process.stderr.read(65536)
            if not chunk:
                return
            if self._forward:
                sys.stderr.buffer.write(chunk)
                sys.stderr.flush()

    def _notify(self, generation: int, code: int | None) -> None:
        if generation in self._notified:
            return
        self._notified.add(generation)
        for callback in self._callbacks:
            callback(ExitNotice(generation, code))
