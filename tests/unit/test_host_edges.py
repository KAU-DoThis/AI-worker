"""host 가장자리 경우: 진짜 프로세스로는 재현이 어려운 것을 가짜 프로세스로 (10 리뷰 2·3·5번)."""
import asyncio
import io
import json
import time

import pytest

from ai_worker.exceptions import BackendUnavailable, InferenceTimeout
from ai_worker.host import ipc
from ai_worker.host.child_main import Child
from ai_worker.host.proxy import Connection
from ai_worker.schemas.internal import LlmRequest
from tests.unit.test_v1_codec import llm_msg, codec as make_codec


class StuckStdin:
    """쓰기는 받지만 drain이 끝나지 않는 파이프 (자식이 stdin을 안 읽음)."""

    def __init__(self):
        self.lines = []

    def write(self, data):
        self.lines.append(data)

    async def drain(self):
        await asyncio.sleep(3600)

    def close(self):
        pass


class OkStdin(StuckStdin):
    async def drain(self):
        return None


class FakeProcess:
    def __init__(self, stdin, *, killable=True):
        self.stdin = stdin
        self.stdout = asyncio.StreamReader()
        self.returncode = None
        self.killed = 0
        self._killable = killable
        self._done = asyncio.Event()

    def kill(self):
        self.killed += 1
        if not self._killable:
            raise OSError("cannot kill")
        self.returncode = -9
        self._done.set()
        self.stdout.feed_eof()

    async def wait(self):
        await self._done.wait()
        return self.returncode


def llm_request():
    req = make_codec("llm").decode(json.dumps(llm_msg(model="echo")))
    assert isinstance(req, LlmRequest)
    return req


async def ready_connection(process, grace=0.3, stops=True):
    conn = Connection(process, 1, cancel_grace_s=grace)
    reader = asyncio.ensure_future(conn.read_loop())
    process.stdout.feed_data(ipc.dump({"t": "ready", "ipc": ipc.IPC_VERSION, "cancel_stops_work": stops}))
    await asyncio.wait_for(conn.ready.wait(), 1)
    return conn, reader


@pytest.mark.parametrize("stops", [True, False], ids=["in-process-engine", "remote-engine"])
def test_stuck_pipe_respects_deadline_and_kills_child(stops):
    async def scenario():
        process = FakeProcess(StuckStdin())
        conn, _ = await ready_connection(process, stops=stops)
        t0 = time.monotonic()
        with pytest.raises(InferenceTimeout) as info:
            await conn.call(llm_request(), time.monotonic() + 0.2)
        return info.value, time.monotonic() - t0, process

    error, took, process = asyncio.run(scenario())
    assert took < 2.0                         # 기한을 넘겨 무기한 기다리지 않음
    assert process.killed == 1                # 막힌 자식은 끝낸다
    assert error.stopped is stops             # 종료 확인 = 멈춤은 프로세스 안 엔진일 때만 (원격은 서버가 계속할 수 있음)


def test_eof_is_not_proof_of_exit():
    """stdout만 닫고 살아 있는(그리고 안 죽는) 자식: 취소 대기 중인 호출은 stopped=False (10 리뷰 3번)."""
    async def scenario():
        process = FakeProcess(OkStdin(), killable=False)
        conn, _ = await ready_connection(process, grace=0.2)
        call = asyncio.ensure_future(conn.call(llm_request(), time.monotonic() + 0.1))
        await asyncio.sleep(0.15)             # 기한 지남 → cancel 보내고 ack 기다리는 중
        process.stdout.feed_eof()             # 자식이 stdout만 닫음
        with pytest.raises(InferenceTimeout) as info:
            await asyncio.wait_for(call, 15)
        await asyncio.sleep(0.5)              # EOF 뒤 유예가 지나면 죽이려고 시도한다
        return info.value, process

    error, process = asyncio.run(scenario())
    assert error.stopped is False and process.killed >= 1


def test_child_answers_cancel_even_before_task_starts():
    """call과 cancel이 한 번에 처리돼 작업이 시작도 전에 취소돼도 cancelled를 보낸다 (10 리뷰 5번)."""
    async def scenario():
        out = io.BytesIO()
        child = Child(out)
        child._method, child._name, child._served = "generate", "echo", "echo"

        class Engine:
            async def generate(self, *a, **k):
                await asyncio.sleep(10)

        child._engine = Engine()
        child.call(ipc.Call(1, "generate", {"model": "echo", "messages": [], "options": {}}, 5.0))
        child.cancel(ipc.Cancel(1))            # 같은 루프 회차: 작업은 아직 시작 안 함
        for _ in range(50):
            await asyncio.sleep(0.02)
            if out.getvalue():
                break
        return [json.loads(line) for line in out.getvalue().splitlines()], child

    lines, child = asyncio.run(scenario())
    assert lines == [{"t": "cancelled", "id": 1, "stopped": True}]
    assert child._tasks == {}                  # 항목이 남지 않음


def test_late_messages_after_close_do_not_crash():
    async def scenario():
        process = FakeProcess(OkStdin())
        conn, reader = await ready_connection(process)
        process.kill()
        await asyncio.wait_for(reader, 2)
        with pytest.raises(BackendUnavailable):
            await conn.call(llm_request(), time.monotonic() + 1)
        return conn

    conn = asyncio.run(scenario())
    assert conn.closed.is_set()


def test_not_sent_is_an_immediate_confirmed_stop():
    """앞선 쓰기가 잠금을 쥔 채 막혀 내 호출은 쓰기를 시작도 못 함 → 아무것도 안 갔다 → 바로 stopped=True (10 재검토 3번)."""
    async def scenario():
        process = FakeProcess(StuckStdin())
        conn, _ = await ready_connection(process)
        first = asyncio.ensure_future(conn.call(llm_request(), time.monotonic() + 1.0))
        await asyncio.sleep(0.05)
        t0 = time.monotonic()
        with pytest.raises(InferenceTimeout) as info:
            await conn.call(llm_request(), time.monotonic() + 0.2)
        took = time.monotonic() - t0
        with pytest.raises(InferenceTimeout):
            await first
        return info.value, took, process

    error, took, process = asyncio.run(scenario())
    assert error.stopped is True and took < 0.6
    assert [json.loads(x)["t"] for x in process.stdin.lines] == ["call"]   # 두 번째 호출은 한 글자도 안 감


def test_cancel_during_reply_send_does_not_rewrite_the_answer():
    """엔진이 TIMEOUT(stopped=false)로 끝난 뒤 답을 보내는 중에 cancel이 와도 답이 바뀌지 않는다 (10 재검토 2번)."""
    import threading

    class SlowOut(io.BytesIO):
        def write(self, data):
            threading.Event().wait(0.3)       # 파이프가 느림
            return super().write(data)

    async def scenario():
        out = SlowOut()
        child = Child(out)
        child._method, child._name, child._served = "generate", "echo", "echo"

        class Engine:
            cancel_stops_work = False

            async def generate(self, *a, **k):
                raise InferenceTimeout(stopped=False)

        child._engine = Engine()
        child.call(ipc.Call(1, "generate", {"model": "echo", "messages": [], "options": {}}, 5.0))
        await asyncio.sleep(0.1)              # 엔진은 끝났고 답을 쓰는 중
        child.cancel(ipc.Cancel(1))
        await asyncio.sleep(0.8)
        return [json.loads(line) for line in out.getvalue().splitlines()]

    lines = asyncio.run(scenario())
    assert lines == [{"t": "error", "id": 1, "code": "TIMEOUT", "stopped": False}]


def test_remote_engine_exit_is_not_a_stop():
    """원격 엔진: 취소 대기 중 자식이 죽어도(종료 확인) stopped=False (10 재검토 1번)."""
    async def scenario():
        process = FakeProcess(OkStdin())
        conn, _ = await ready_connection(process, grace=0.5, stops=False)
        call = asyncio.ensure_future(conn.call(llm_request(), time.monotonic() + 0.1))
        await asyncio.sleep(0.2)              # 기한 지남 → cancel 보내고 기다리는 중
        process.kill()
        with pytest.raises(InferenceTimeout) as info:
            await asyncio.wait_for(call, 15)
        return info.value

    error = asyncio.run(scenario())
    assert error.stopped is False and error.answered is False


@pytest.mark.parametrize("reply, stopped", [
    ({"t": "result", "id": 1, "output": {"response": {}}}, True),
    ({"t": "error", "id": 1, "code": "TIMEOUT", "stopped": False}, False),
    ({"t": "error", "id": 1, "code": "BACKEND_ERROR"}, False),
])
def test_reply_arriving_exactly_at_deadline_is_not_lost(monkeypatch, reply, stopped):
    """기한 타이머가 끝나고 call이 깨어나기 전에 답이 온 경우 (Codex 21)."""
    original = asyncio.wait_for

    async def scenario():
        conn, _ = await ready_connection(FakeProcess(OkStdin()), grace=0.3, stops=False)

        async def wait_for(work, timeout):
            waiting_reply = 1 in conn._pending and 1 not in conn._cancel_acks and isinstance(work, asyncio.Future)
            try:
                return await original(work, timeout)
            except TimeoutError:
                if waiting_reply:
                    conn._dispatch(ipc.parse_child(ipc.dump(reply)))
                raise

        monkeypatch.setattr(asyncio, "wait_for", wait_for)
        with pytest.raises(InferenceTimeout) as info:
            await conn.call(llm_request(), time.monotonic() + 0.1)
        return info.value

    error = asyncio.run(scenario())
    assert error.answered is True and error.stopped is stopped


def _child_with(engine, out=None):
    out = out if out is not None else io.BytesIO()
    child = Child(out)
    child._method, child._name, child._served = "generate", "echo", "echo"
    child._engine = engine
    return child, out


def _call(call_id=1):
    return ipc.Call(call_id, "generate", {"model": "echo", "messages": [], "options": {}}, 5.0)


@pytest.mark.parametrize("declared, expected", [(None, False), (True, True), (False, False), ("yes", False)],
                         ids=["undeclared", "true", "false", "truthy-not-true"])
def test_only_explicitly_declared_engines_count_as_stopped(declared, expected):
    """엔진이 cancel_stops_work=True를 명시했을 때만 '취소 = 멈춤' (10 재검토 2-1번)."""
    async def scenario():
        class Engine:
            async def generate(self, *a, **k):
                await asyncio.sleep(10)

        engine = Engine()
        if declared is not None:
            engine.cancel_stops_work = declared
        child, out = _child_with(engine)
        child.call(_call())
        await asyncio.sleep(0.05)             # 추론 시작됨
        child.cancel(ipc.Cancel(1))
        await asyncio.sleep(0.2)
        return [json.loads(line) for line in out.getvalue().splitlines()]

    assert asyncio.run(scenario()) == [{"t": "cancelled", "id": 1, "stopped": expected}]


def test_shutdown_waits_for_decided_answers():
    """답을 쓰는 중에 cancel·shutdown이 와도 정해진 답은 나간다 (10 재검토 2-2번)."""
    import threading

    class SlowOut(io.BytesIO):
        def write(self, data):
            threading.Event().wait(0.3)
            return super().write(data)

    async def scenario():
        class Engine:
            async def generate(self, *a, **k):
                from ai_worker.schemas.internal import LlmResponse
                return LlmResponse({"ok": 1})

        child, out = _child_with(Engine(), SlowOut())
        child.call(_call(1))
        await asyncio.sleep(0.05)             # 결과가 정해졌고 쓰는 중
        child.cancel(ipc.Cancel(1))
        child.call(_call(2))
        child.cancel(ipc.Cancel(2))           # 시작 전 취소 → 중단 확인 답도 나가야 함
        await child.stop()                    # shutdown
        return [json.loads(line) for line in out.getvalue().splitlines()]

    lines = asyncio.run(scenario())
    assert {"t": "result", "id": 1, "output": {"response": {"ok": 1}}} in lines
    assert {"t": "cancelled", "id": 2, "stopped": True} in lines
