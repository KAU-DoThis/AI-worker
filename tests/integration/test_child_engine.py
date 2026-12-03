"""진짜 자식 프로세스로 통로·장애 처리 시험 (엔진 = debug.echo, 모델 없음). 윈도우·리눅스 공통.

DESIGN 7.4 A안 3단계 범위: 시작·준비 알림, 호출·응답, 자식 종료 → 그 세대 호출만 실패,
기한 초과 → TIMEOUT·늦은 응답 버림, 중단 확인 못 하면 stopped=False, 재시작 후 새 세대.
"""
import asyncio
import json
import sys
import time

import pytest

from ai_worker.observability.logs import error_reason

from ai_worker.contracts.engine import EngineHandle, ExitNotice
from ai_worker.exceptions import BackendError, BackendUnavailable, InferenceTimeout, ModelNotServed
from ai_worker.host.launcher import ChildEngineHandle, child_env
from ai_worker.schemas.internal import Choice, JeffRequest, JeffScore, LlmRequest, LlmResponse, RequestMeta
from tests.unit.test_contracts_with_fakes import conforms
from tests.unit.test_v1_codec import llm_msg, codec as make_codec

pytestmark = pytest.mark.integration


def handle(settings=None, *, backend="debug.echo", name="echo", grace=2.0):
    return ChildEngineHandle(python=sys.executable, cancel_grace_s=grace,
                             spec={"name": name, "backend": backend, "settings": settings or {}})


def llm_request(model="echo"):
    req = make_codec("llm").decode(json.dumps(llm_msg(model=model)))
    assert isinstance(req, LlmRequest)
    return req


def soon(seconds=10.0):
    return time.monotonic() + seconds


async def started(h):
    notices: list[ExitNotice] = []
    h.on_exit(notices.append)
    g = await h.start()
    await h.wait_ready(g, deadline=soon())
    return g, notices


def run(coro):
    return asyncio.run(coro)


def test_follows_engine_handle_contract():
    assert conforms(handle(), EngineHandle)


def test_round_trip_and_clean_stop():
    async def scenario():
        h = handle({"print_noise": True})       # 엔진이 stdout에 찍어도 통로는 안 깨진다
        g, notices = await started(h)
        out = await h.invoke(g, llm_request(), deadline=soon())
        await h.stop(g, deadline=soon())
        return g, out, notices

    g, out, notices = run(scenario())
    assert g == 1 and isinstance(out, LlmResponse)
    assert out.response["model"] == "echo" and out.response["messages"] == 1
    assert notices == [ExitNotice(1, 0)]       # 정상 종료도 알림은 한 번


def test_calls_run_concurrently():
    async def scenario():
        h = handle({"delay_s": 0.5})
        g, _ = await started(h)
        t0 = time.monotonic()
        outs = await asyncio.gather(*[h.invoke(g, llm_request(), deadline=soon()) for _ in range(6)])
        took = time.monotonic() - t0
        await h.stop(g, deadline=soon())
        return outs, took

    outs, took = run(scenario())
    assert len(outs) == 6 and took < 2.0       # 0.5초짜리 6개가 차례로면 3초


def test_only_registered_name_is_served():
    async def scenario():
        h = handle(name="qwen-chat")
        g, _ = await started(h)
        try:
            with pytest.raises(ModelNotServed):
                await h.invoke(g, llm_request(model="other-model"), deadline=soon())
        finally:
            await h.stop(g, deadline=soon())

    run(scenario())


def test_timeout_with_confirmed_stop():
    async def scenario():
        h = handle({"delay_s": 30})
        g, _ = await started(h)
        t0 = time.monotonic()
        with pytest.raises(InferenceTimeout) as info:
            await h.invoke(g, llm_request(), deadline=time.monotonic() + 0.3)
        took = time.monotonic() - t0
        again = await asyncio.gather(h.invoke(g, llm_request(), deadline=time.monotonic() + 0.3),
                                     return_exceptions=True)   # 엔진은 계속 쓸 수 있다
        await h.stop(g, deadline=soon())
        return info.value, took, again

    error, took, again = run(scenario())
    assert error.stopped is True and took < 2.5
    assert isinstance(again[0], InferenceTimeout)


def test_timeout_without_confirmed_stop():
    """취소를 무시하는 엔진: 부모는 멈췄다고 가정하지 않는다 → 위에서 차단 (DESIGN 7.3)."""
    async def scenario():
        h = handle({"delay_s": 30, "ignore_cancel": True}, grace=0.5)
        g, _ = await started(h)
        with pytest.raises(InferenceTimeout) as info:
            await h.invoke(g, llm_request(), deadline=time.monotonic() + 0.3)
        await h.stop(g, deadline=time.monotonic() + 1)   # 안 멈추는 자식 → 기한 뒤 강제 종료
        return info.value

    error = run(scenario())
    assert error.stopped is False and error.answered is False


def test_crash_fails_only_that_generation_and_restart_works():
    async def scenario():
        h = handle({"crash_on_call": True})
        g1, notices = await started(h)
        with pytest.raises(BackendUnavailable) as crashed:
            await h.invoke(g1, llm_request(), deadline=soon())
        assert error_reason(crashed.value) == "exited"   # 처리 중 자식 종료 → 로그 원인 = exited (D51, Codex 16재-2)
        await asyncio.sleep(0.3)
        h._spec["settings"] = {}                          # 운영자가 고쳐서 수동 재시작한 상황
        t0 = time.monotonic()
        g2 = await h.start()
        await h.wait_ready(g2, deadline=soon())
        restart = time.monotonic() - t0                   # 수동 재시작 후 준비까지 (A안 측정 항목)
        with pytest.raises(BackendUnavailable):
            await h.invoke(g1, llm_request(), deadline=soon())   # 옛 세대로는 못 부름
        out = await h.invoke(g2, llm_request(), deadline=soon())
        await h.stop(g2, deadline=soon())
        return g1, g2, notices, out, restart

    g1, g2, notices, out, restart = run(scenario())
    assert g2 == g1 + 1 and isinstance(out, LlmResponse)
    assert notices == [ExitNotice(g1, 3), ExitNotice(g2, 0)]
    assert restart < 10
    print(f"restart-to-ready: {restart:.2f}s")


def test_crash_fails_all_waiting_calls_once():
    async def scenario():
        h = handle({"delay_s": 30})
        g, notices = await started(h)
        calls = [asyncio.ensure_future(h.invoke(g, llm_request(), deadline=soon(20))) for _ in range(3)]
        await asyncio.sleep(0.3)
        h._conn.process.kill()                            # 자식이 갑자기 죽음
        results = await asyncio.gather(*calls, return_exceptions=True)
        await asyncio.sleep(0.2)
        return results, notices

    results, notices = run(scenario())
    assert all(isinstance(r, BackendUnavailable) for r in results)
    assert len(notices) == 1


@pytest.mark.parametrize("settings, backend, expected", [
    ({}, "no.such.backend", "fatal"),
    ({"load_delay_s": 5}, "debug.echo", "slow"),
])
def test_not_ready_cases(settings, backend, expected):
    async def scenario():
        h = handle(settings, backend=backend)
        notices: list[ExitNotice] = []
        h.on_exit(notices.append)
        g = await h.start()
        with pytest.raises(BackendUnavailable):
            await h.wait_ready(g, deadline=time.monotonic() + 1)
        with pytest.raises(BackendUnavailable):
            await h.invoke(g, llm_request(), deadline=soon())
        await h.stop(g, deadline=time.monotonic() + 1)
        return notices

    assert len(run(scenario())) == 1


@pytest.mark.parametrize("code, expected", [("BACKEND_UNAVAILABLE", BackendUnavailable),
                                            ("BACKEND_ERROR", BackendError),
                                            ("TIMEOUT", InferenceTimeout)])
def test_engine_errors_cross_the_pipe_as_codes(code, expected):
    async def scenario():
        h = handle({"fail_code": code, "fail_reason": "http_503"})
        g, _ = await started(h)
        try:
            with pytest.raises(expected) as info:
                await h.invoke(g, llm_request(), deadline=soon())
            return info.value
        finally:
            await h.stop(g, deadline=soon())

    error = run(scenario())
    if isinstance(error, InferenceTimeout):
        assert error.stopped is True              # 엔진 쪽 중단 확인 여부가 그대로 건너온다
        assert str(error) == "stopped"
    else:
        assert str(error) == "http_503"           # 허용 목록의 원인 코드는 건너온다 (로그용)


@pytest.mark.parametrize("reason", ["has space", "Prompt-Text", "한글", "secret_123", "merchant_9000", "echo"])
def test_engine_error_reason_not_in_allowlist_is_dropped(reason):
    """원인이 허용 목록에 없으면 통로에 싣지 않는다. 모양이 코드 같아도(secret_123) 버린다 (원칙 17, Codex 16-B1)."""
    async def scenario():
        h = handle({"fail_code": "BACKEND_UNAVAILABLE", "fail_reason": reason})
        g, _ = await started(h)
        try:
            with pytest.raises(BackendUnavailable) as info:
                await h.invoke(g, llm_request(), deadline=soon())
            return info.value
        finally:
            await h.stop(g, deadline=soon())

    assert str(run(scenario())) == "BACKEND_UNAVAILABLE"


def test_jeff_shape_over_pipe():
    async def scenario():
        h = handle(backend="debug.echo_jeff", name="jeff-classifier")
        g, _ = await started(h)
        req = JeffRequest(RequestMeta("r-1", time.time() + 10), "jeff-classifier", {"x": 1},
                          (Choice("slm", "a"), Choice("ask", "b")))
        out = await h.invoke(g, req, deadline=soon())
        wrong = await asyncio.gather(h.invoke(g, llm_request(model="jeff-classifier"), deadline=soon()),
                                     return_exceptions=True)  # Jeff 엔진에 LLM 요청
        await h.stop(g, deadline=soon())
        return out, wrong[0]

    out, wrong = run(scenario())
    assert out == JeffScore({"slm": 0.5, "ask": 0.5})
    assert isinstance(wrong, BackendError)


def test_child_env_is_allowlist_only():
    import os
    base = {"PATH": "x", "CUDA_VISIBLE_DEVICES": "0", "HF_HOME": "/hf", "LD_LIBRARY_PATH": "/cuda",
            "AWS_ACCESS_KEY_ID": "a", "aws_secret_access_key": "b", "OPENAI_API_KEY": "k",
            "HF_TOKEN": "t", "DATABASE_URL": "db", "MY_APP_SETTING": "s"}
    env = child_env(base, {"LLM_API_KEY": "explicit"})
    assert env["PATH"] == "x" and env["CUDA_VISIBLE_DEVICES"] == "0" and env["HF_HOME"] == "/hf"
    assert env["LD_LIBRARY_PATH"] == "/cuda"
    for gone in ("AWS_ACCESS_KEY_ID", "aws_secret_access_key", "OPENAI_API_KEY", "HF_TOKEN", "DATABASE_URL",
                 "MY_APP_SETTING"):
        assert gone not in env                    # 허용 목록 밖, 또는 비밀처럼 보이는 이름
    assert env["LLM_API_KEY"] == "explicit"        # 설정에서 명시한 것만
    assert env["AWS_SHARED_CREDENTIALS_FILE"] == os.devnull and env["AWS_CONFIG_FILE"] == os.devnull
    assert env["AWS_EC2_METADATA_DISABLED"] == "true"


def test_child_does_not_see_parent_secrets(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "parent-secret")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "parent-aws")

    async def scenario():
        h = handle({"report_env": ["OPENAI_API_KEY", "AWS_SECRET_ACCESS_KEY", "AWS_SHARED_CREDENTIALS_FILE"]})
        g, _ = await started(h)
        out = await h.invoke(g, llm_request(), deadline=soon())
        await h.stop(g, deadline=soon())
        return out.response["env"]

    import os
    seen = run(scenario())
    assert seen["OPENAI_API_KEY"] is None and seen["AWS_SECRET_ACCESS_KEY"] is None
    assert seen["AWS_SHARED_CREDENTIALS_FILE"] == os.devnull


def test_late_timeout_keeps_engine_stop_answer():
    """취소 유예 중 엔진이 TIMEOUT(stopped=false)로 끝나면, 늦게 왔어도 false 그대로 (10 리뷰 4번)."""
    async def scenario():
        h = handle({"delay_s": 0.6, "ignore_cancel": True, "fail_code": "TIMEOUT", "timeout_stopped": False})
        g, _ = await started(h)
        with pytest.raises(InferenceTimeout) as info:
            await h.invoke(g, llm_request(), deadline=time.monotonic() + 0.2)
        await h.stop(g, deadline=soon())
        return info.value

    error = run(scenario())
    assert error.stopped is False and error.answered is True


def test_cancel_of_remote_like_engine_is_not_a_stop():
    """HTTP 백엔드처럼 '취소해도 서버가 멈췄는지 모름'인 엔진은 cancelled가 와도 stopped=False."""
    async def scenario():
        h = handle({"delay_s": 30, "cancel_stops_work": False})
        g, _ = await started(h)
        with pytest.raises(InferenceTimeout) as info:
            await h.invoke(g, llm_request(), deadline=time.monotonic() + 0.2)
        await h.stop(g, deadline=soon())
        return info.value

    error = run(scenario())
    assert error.stopped is False and error.answered is True


def test_http_backends_declare_cancel_does_not_stop_remote():
    from ai_worker.inference.llm.ollama_backend import OllamaBackend
    from ai_worker.inference.llm.openai_backend import OpenAiBackend
    assert OpenAiBackend.cancel_stops_work is False and OllamaBackend.cancel_stops_work is False


def _gone(pid):
    import os
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


@pytest.mark.skipif(sys.platform == "win32", reason="프로세스 그룹은 리눅스 (D43)")
@pytest.mark.parametrize("how", ["crash", "clean-stop"])
def test_grandchild_dies_with_its_generation(how):
    """vLLM처럼 손자(엔진 코어)를 띄우는 엔진: 자식이 죽든 정상 종료하든 손자까지 끝난 뒤에야 '종료' (D43).
    실측: 자식만 SIGKILL하면 vLLM 엔진 코어가 GPU를 쥔 채 30초 넘게 살아 있었다."""
    import os
    import signal

    async def scenario():
        h = handle({"spawn_grandchild": True})
        g, notices = await started(h)
        out = await h.invoke(g, llm_request(), deadline=soon())
        gpid = out.response["grandchild_pid"]
        assert not _gone(gpid)
        if how == "crash":
            os.kill(h._conn.process.pid, signal.SIGKILL)      # 자식만 갑자기 죽음
            for _ in range(200):
                if notices:
                    break
                await asyncio.sleep(0.05)
        else:
            await h.stop(g, deadline=soon())                  # 자식은 정상 종료, 손자는 남으려 함
        return gpid, notices, h._conn.process.returncode

    gpid, notices, code = run(scenario())
    assert len(notices) == 1 and code is not None
    assert _gone(gpid)                                        # 알림이 났을 땐 손자도 없다


def test_cancelled_start_leaves_no_child(monkeypatch):
    """start()가 자식을 만든 뒤 취소되면 그 자식을 죽인다 (세대를 받은 쪽이 없어 아무도 못 끄므로, Codex 15-2)."""
    from ai_worker.host import proxy

    original = proxy.Connection.send

    async def slow_hello(self, message, deadline):
        if message.get("t") == "hello":
            await asyncio.sleep(30)
        return await original(self, message, deadline)

    monkeypatch.setattr(proxy.Connection, "send", slow_hello)

    async def scenario():
        h = handle()
        notices: list[ExitNotice] = []
        h.on_exit(notices.append)
        task = asyncio.create_task(h.start())
        await asyncio.sleep(0.5)  # 자식은 만들어졌고 hello에서 막힘
        assert h.generation == 1 and h._conn is not None
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        code = await asyncio.wait_for(h._conn.process.wait(), timeout=10)
        await asyncio.sleep(0.2)
        return code, notices

    code, notices = run(scenario())
    assert code is not None and [n.generation for n in notices] == [1]


def test_stop_of_stuck_child_ends_within_one_deadline(monkeypatch):
    """종료 요청에 안 답하는 자식: 정상 종료는 '기한 - kill_confirm_s'까지, 강제 종료 확인까지 기한 하나 안에 (Codex 15재-2)."""
    from ai_worker.host import proxy

    original = proxy.Connection.send

    async def drop_shutdown(self, message, deadline):
        if message.get("t") == "shutdown":
            return None  # 종료 요청이 안 닿은 것처럼
        return await original(self, message, deadline)

    monkeypatch.setattr(proxy.Connection, "send", drop_shutdown)

    async def scenario():
        h = ChildEngineHandle(python=sys.executable, kill_confirm_s=1.0,
                              spec={"name": "echo", "backend": "debug.echo", "settings": {}})
        g, notices = await started(h)
        h._conn.process.stdin = None  # stdin도 닫히지 않음 (멈춘 자식 흉내)
        t0 = time.monotonic()
        await h.stop(g, deadline=t0 + 2.0)
        return time.monotonic() - t0, h._conn.process.returncode, notices

    took, code, notices = run(scenario())
    assert 0.9 <= took < 2.0  # 정상 종료 1초 기다린 뒤 강제 종료, 2초 기한 안
    assert code is not None and code != 0 and [n.generation for n in notices] == [1]
