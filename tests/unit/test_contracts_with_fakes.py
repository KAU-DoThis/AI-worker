"""가짜 부품이 약속 모양을 따르는지, 그리고 요청 → 엔진 → 결과·오류 변환이 약속대로 이어지는지.

여기의 run_one은 테스트용 연결일 뿐 executor가 아니다 (executor는 3·6단계).
"""
import asyncio
import inspect
import json
import time

import pytest

from ai_worker.contracts.engine import EngineHandle, ExitNotice
from ai_worker.contracts.inference import JeffEngine, LlmEngine
from ai_worker.contracts.resources import GpuMemory, GpuProbe, GpuProbeError
from ai_worker.contracts.transport import MessageCodec, RequestSource, ResultSink
from ai_worker.exceptions import BackendUnavailable, InferenceTimeout, WorkerError
from ai_worker.schemas.errors import ErrorCode
from ai_worker.schemas.internal import Failure, FormatError, JeffRequest, JeffScore, LlmResponse, Success
from tests.fakes.engines import FakeJeffEngine, FakeLlmEngine
from tests.fakes.gpu import FakeGpuProbe
from tests.fakes.handle import FakeEngineHandle
from tests.fakes.transport import FakeRequestSource, FakeResultSink, SendFailed, UnknownReceipt
from tests.unit.test_v1_codec import jeff_msg, llm_msg, codec as make_codec, rid


def conforms(obj, protocol) -> bool:
    for name, member in vars(protocol).items():
        if name.startswith("_") or not callable(member):
            continue
        impl = getattr(obj, name, None)
        if impl is None or inspect.iscoroutinefunction(member) != inspect.iscoroutinefunction(impl):
            return False
        if list(inspect.signature(member).parameters)[1:] != list(inspect.signature(impl).parameters):
            return False
    return True


def test_fakes_follow_contracts():
    assert conforms(FakeJeffEngine(), JeffEngine)
    assert conforms(FakeLlmEngine(), LlmEngine)
    assert conforms(FakeEngineHandle(), EngineHandle)
    assert conforms(FakeRequestSource(), RequestSource)
    assert conforms(FakeResultSink(), ResultSink)
    assert conforms(FakeGpuProbe(), GpuProbe)
    assert conforms(make_codec("jeff"), MessageCodec)


async def run_one(codec, engine, body: str, node_id="node-a"):
    req = codec.decode(body)
    if isinstance(req, FormatError):
        return None if req.request_id is None else Failure(req.request_id, node_id, ErrorCode.BAD_REQUEST)
    budget = req.meta.expires_at - time.time()
    try:
        if isinstance(req, JeffRequest):
            out = await engine.score(req.model, req.input, req.choices, req.instructions, req.options, budget_s=budget)
        else:
            out = await engine.generate(req.model, req.messages, req.options, budget_s=budget)
    except WorkerError as error:
        return Failure(req.meta.request_id, node_id, ErrorCode(error.code), req.model, req.meta.expires_at)
    return Success(req.meta.request_id, node_id, req.model, out, req.meta.expires_at)


def test_jeff_request_to_result():
    engine = FakeJeffEngine(answer=JeffScore({"slm": 0.83, "ask": 0.17}))
    codec = make_codec("jeff")
    result = asyncio.run(run_one(codec, engine, json.dumps(jeff_msg(expires_at=int(time.time()) + 10))))
    assert isinstance(result, Success) and result.output.probabilities == {"slm": 0.83, "ask": 0.17}
    call = engine.calls[0]
    assert [c.id for c in call["choices"]] == ["slm", "ask"] and call["instructions"] == "지시문"
    assert 0 < call["budget_s"] <= 10
    assert json.loads(codec.encode(result))["ok"] is True


def test_llm_engine_error_becomes_retryable_failure():
    engine = FakeLlmEngine(answer=BackendUnavailable("down"))
    codec = make_codec("llm")
    result = asyncio.run(run_one(codec, engine, json.dumps(llm_msg(expires_at=int(time.time()) + 10))))
    assert result == Failure(rid("r-2"), "node-a", ErrorCode.BACKEND_UNAVAILABLE, "Qwen/Qwen3-8B", result.expires_at)
    out = json.loads(codec.encode(result))
    assert out["error"]["retryable"] is True and "down" not in json.dumps(out)  # 예외 원문은 결과에 안 실림


def test_format_error_with_id_becomes_bad_request():
    codec = make_codec("jeff")
    result = asyncio.run(run_one(codec, FakeJeffEngine(), json.dumps(jeff_msg(task=None))))
    assert result == Failure(rid("r-1"), "node-a", ErrorCode.BAD_REQUEST)
    assert json.loads(codec.encode(result))["error"]["retryable"] is False


def test_handle_generations_and_timeout():
    async def scenario():
        handle = FakeEngineHandle(output=LlmResponse({"x": 1}), call_delay_s=0.2, stops_on_timeout=False)
        notices: list[ExitNotice] = []
        handle.on_exit(notices.append)
        g1 = await handle.start()
        await handle.wait_ready(g1, deadline=time.monotonic() + 1)
        req = make_codec("llm").decode(json.dumps(llm_msg()))
        try:
            await handle.invoke(g1, req, deadline=time.monotonic() + 0.01)
        except InferenceTimeout as error:
            timed_out = error
        handle.crash(exit_code=9)
        g2 = await handle.start()
        try:
            await handle.invoke(g1, req, deadline=time.monotonic() + 1)  # 옛 세대로 부르기
        except BackendUnavailable:
            stale = True
        handle.call_delay_s = 0
        out = await handle.invoke(g2, req, deadline=time.monotonic() + 1)
        return timed_out, notices, g1, g2, stale, out

    timed_out, notices, g1, g2, stale, out = asyncio.run(scenario())
    assert timed_out.stopped is False and timed_out.code == ErrorCode.TIMEOUT
    assert notices == [ExitNotice(g1, 9)] and g2 == g1 + 1 and stale
    assert out == LlmResponse({"x": 1})


def test_queue_fake_behaves_like_sqs():
    async def scenario():
        source = FakeRequestSource()
        ma, mb, mc = source.put("a", "b", "c")
        got = await source.receive(2)
        await source.delete(got[0].receipt)
        await source.release(got[1].receipt)           # 되돌린 b는 다시 보인다
        again = await source.receive(5)
        with pytest.raises(UnknownReceipt):
            await source.delete(got[0].receipt)        # 이미 삭제한 핸들
        source.expire_in_flight()                      # 숨김 시간 만료
        with pytest.raises(UnknownReceipt):
            await source.delete(again[0].receipt)      # 만료 전 핸들은 무효
        last = await source.receive(5)
        return source, (ma, mb, mc), again, last

    source, (ma, mb, mc), again, last = asyncio.run(scenario())
    assert source.deleted == [ma] and source.released == [mb]
    assert [m.message_id for m in again] == [mb, mc]
    assert sorted(m.message_id for m in last) == [mb, mc] and source.received_count[mb] == 3


def test_publish_failure_keeps_request():
    """발행 실패 → 삭제하지 않고 되돌림 → 같은 요청을 다시 받는다 (D32 첫 목표의 검증 조건)."""
    async def scenario():
        source, sink = FakeRequestSource(), FakeResultSink(fail_next=1)
        (mid,) = source.put(json.dumps(llm_msg()))
        (msg,) = await source.receive(1)
        with pytest.raises(SendFailed):
            await sink.send("result")
        await source.release(msg.receipt)
        (again,) = await source.receive(1)
        await sink.send("result")
        await source.delete(again.receipt)
        return source, sink, mid, again

    source, sink, mid, again = asyncio.run(scenario())
    assert again.message_id == mid and source.deleted == [mid] and sink.sent == ["result"]


def test_crash_fails_waiting_call_and_notifies_once():
    async def scenario():
        handle = FakeEngineHandle(output=LlmResponse({"x": 1}), call_delay_s=5)
        notices: list[ExitNotice] = []
        handle.on_exit(notices.append)
        g1 = await handle.start()
        req = make_codec("llm").decode(json.dumps(llm_msg()))
        call = asyncio.create_task(handle.invoke(g1, req, deadline=time.monotonic() + 10))
        await asyncio.sleep(0.01)
        handle.crash(exit_code=9)
        handle.crash(exit_code=9)                      # 두 번 죽어도 알림은 한 번
        with pytest.raises(BackendUnavailable):
            await asyncio.wait_for(call, timeout=1)    # 5초 기다리지 않고 바로 실패
        await handle.stop(g1, deadline=time.monotonic() + 1)
        g2 = await handle.start()
        await handle.stop(g2, deadline=time.monotonic() + 1)
        return notices, g1, g2

    notices, g1, g2 = asyncio.run(scenario())
    assert notices == [ExitNotice(g1, 9), ExitNotice(g2, 0)]


def test_handle_deadlines():
    async def scenario():
        handle = FakeEngineHandle(ready_delay_s=1)
        g = await handle.start()
        with pytest.raises(BackendUnavailable):
            await handle.wait_ready(g, deadline=time.monotonic() + 0.01)
        with pytest.raises(BackendUnavailable):
            await handle.stop(g, deadline=time.monotonic() - 1)

    asyncio.run(scenario())


def test_gpu_fake():
    probe = FakeGpuProbe(gpus=[GpuMemory(0, 8 << 30, 6 << 30)])
    assert asyncio.run(probe.read())[0].free_bytes == 6 << 30
    assert asyncio.run(FakeGpuProbe().read()) == []
    try:
        asyncio.run(FakeGpuProbe(fails=True).read())
    except GpuProbeError:
        pass
    else:
        raise AssertionError("expected GpuProbeError")
