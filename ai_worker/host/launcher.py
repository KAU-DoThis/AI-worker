"""엔진별 Python으로 자식 실행(셸 없이), EngineHandle 구현. 세대 관리, 자식 종료 시 그 세대 대기 호출을 한 번만 실패 처리. (3단계)

- 실행: `[python, "-m", "ai_worker.host.child_main"]`. python 경로는 node.yaml에서만 온다. 셸 없음.
- 노드와 엔진은 같은 OS에서 돈다 (D40, vLLM 노드는 리눅스·WSL 안에서 통째로).
- 리눅스에선 자식을 새 프로세스 그룹으로 띄워 손자까지 한 묶음으로 죽이고, 그룹이 빈 뒤에만 '종료'로 본다 (D43, _ProcessTree).
- 엔진 설정(키 포함)은 argv·환경 변수가 아니라 hello 메시지로 넘긴다. 자식 환경에서 AWS_* 는 뺀다(자식은 큐를 안 만짐).
- 자식 stderr는 기본으로 읽어서 버린다 — 엔진 라이브러리가 프롬프트를 찍을 수 있어서 (원칙 17).
  개발 때만 forward_stderr=True.
- 세대: start()마다 1씩 늘고 재사용하지 않는다. 옛 세대로 부르면 BackendUnavailable.
- 종료 알림: 세대마다 한 번. 대기 호출 실패 처리는 Connection.close가 한 번.
"""
from __future__ import annotations

import asyncio
import os
import signal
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


class _ProcessTree:
    """자식 + 자식이 만든 손자까지 한 묶음 (D43). Connection·launcher가 보는 process는 이것.

    vLLM은 엔진 코어를 손자 프로세스로 띄운다. 자식만 죽이면 손자가 GPU를 쥔 채 계속 생성한다 (실측 30초+).
    리눅스: 자식을 새 프로세스 그룹으로 띄우고, kill = 그룹 전체 SIGKILL,
    returncode = 자식이 끝나고 **그룹에 실행 중인 프로세스가 없을 때만** 값이 생긴다 (그 전엔 None = 종료 미확인, 좀비는 끝난 것).
    자식이 먼저 끝났는데 손자가 남았으면 그 세대는 끝난 것이므로 남은 그룹을 죽인다.
    윈도우: 자식 하나만 (Job Object 없음). 윈도우 엔진은 손자를 만들지 않는 것만 쓴다 (vLLM은 리눅스 전용, D40).
    손자가 스스로 새 세션을 만들어 그룹을 빠져나가면 못 잡는다 — 그런 엔진은 cancel_stops_work를 선언하지 않는다."""

    def __init__(self, process: asyncio.subprocess.Process) -> None:
        self._process = process
        self.stdin = process.stdin
        self.stdout = process.stdout
        self.stderr = process.stderr
        self.pid = process.pid
        self._group = os.name == "posix"
        self.returncode: int | None = None

    def kill(self) -> None:
        if self._group:
            try:
                os.killpg(self.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            return
        if self._process.returncode is None:
            self._process.kill()

    async def wait(self) -> int:
        # process.wait()는 쓰지 않는다: 손자가 자식의 stderr 파이프를 물려받으면 파이프가 안 닫혀 끝나지 않을 수 있다.
        # returncode는 자식이 끝나는 순간 asyncio가 채운다 (파이프와 무관).
        while self._process.returncode is None:
            await asyncio.sleep(0.05)
        code = self._process.returncode
        if self._group:
            while _group_running(self.pid):
                self.kill()  # 자식은 끝났는데 손자가 남음: 이 세대는 끝났다
                await asyncio.sleep(0.05)
        self.returncode = code
        return code


def _group_running(pgid: int, proc: Path = Path("/proc")) -> bool:
    """그룹에 아직 **실행 중인** 프로세스가 있는가. 좀비(Z)는 끝난 것으로 본다 — GPU·CPU를 쥐지 않고,
    init 없는 컨테이너에선 아무도 거두지 않아 영원히 남을 수 있다. /proc이 없으면 killpg(0)로 본다."""
    if not proc.is_dir():
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True
    try:
        entries = list(proc.iterdir())
    except OSError:
        return True  # 못 읽음 = 종료 미확인 (11 재검토 3번)
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except (FileNotFoundError, ProcessLookupError):
            continue  # 그 사이 끝남
        except OSError:
            return True  # 권한·일시 오류: 살아 있을 수 있으니 종료 미확인
        fields = stat[stat.rfind(")") + 2:].split()  # 이름에 공백·괄호가 있어도: 마지막 ')' 뒤가 state ppid pgrp ...
        if len(fields) >= 3 and fields[2] == str(pgid) and fields[0] not in ("Z", "X"):
            return True
    return False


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
                 forward_stderr: bool = False, extra_env: Mapping[str, str] | None = None,
                 kill_confirm_s: float = 5.0) -> None:
        if not python:
            raise ValueError("python is required")
        self._kill_confirm = kill_confirm_s  # stop 기한 중 강제 종료 확인에 남겨 두는 시간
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
        # 이 await 중 취소되면 asyncio가 만든 자식을 죽이고 끝날 때까지 기다린 뒤 다시 던진다
        # (base_events/unix_events._make_subprocess_transport: transp.close() → kill, 3.11 확인). hello 전이라 손자 없음.
        raw = await asyncio.create_subprocess_exec(
            self._python, "-m", "ai_worker.host.child_main",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            cwd=str(_PACKAGE_ROOT), env=child_env(os.environ, self._extra_env), limit=ipc.MAX_LINE_BYTES + 1,
            start_new_session=os.name == "posix",  # 리눅스: 자식 = 새 프로세스 그룹의 대표 (손자까지 한 번에 끝내려고)
        )
        process: Any = _ProcessTree(raw)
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
        except asyncio.CancelledError:
            # 시작이 취소됨(노드 종료 기한 등): 세대를 받은 쪽이 없으니 만든 자식을 남기지 않는다 (Codex 15-2)
            process.kill()
            conn.close(kill=True)
            raise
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
        # 기한 하나 안에서 끝낸다: 정상 종료는 '기한 - kill_confirm_s'까지, 남은 시간은 강제 종료 확인용.
        # 기한 안에 종료를 확인 못 하면 stop_failed (확인 없이 '멈춤'으로 보지 않는다, D43).
        def left(until: float) -> float:
            return max(0.0, until - time.monotonic())

        soft = deadline - self._kill_confirm
        process = conn.process
        if process.returncode is None:
            try:
                await conn.send({"t": "shutdown"}, soft)  # 막히면 기다리지 않고 아래에서 강제 종료
            except BackendUnavailable:
                pass
            if process.stdin is not None:
                try:
                    process.stdin.close()
                except (OSError, RuntimeError):
                    pass
            try:
                await asyncio.wait_for(process.wait(), timeout=left(soft))
            except TimeoutError:
                process.kill()
                try:
                    await asyncio.wait_for(process.wait(), timeout=left(deadline))
                except TimeoutError:
                    raise BackendUnavailable("stop_failed") from None
        try:
            await asyncio.wait_for(conn.closed.wait(), timeout=min(1.0, left(deadline)) or 0.05)
        except TimeoutError:
            conn.close(kill=True)  # 프로세스는 끝남(위에서 확인). 통로만 정리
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

    async def _drain_stderr(self, process: _ProcessTree) -> None:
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
