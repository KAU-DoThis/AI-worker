"""노드 본체(6단계): lane·executor·engine_state·슬롯·supervisor를 가짜 큐·가짜 엔진 핸들로 끝까지 돌린다.

확인하는 것 = DESIGN 7.2~7.7의 규칙: 결과 보낸 뒤에만 삭제, 형식 오류 두 갈래, 기한 지난 요청 삭제,
발행 실패 시 원 요청 보존, 모델 슬롯 없으면 되돌림, 중단 확인 못 한 시간 초과는 차단, 준비 전엔 안 받음, 정상 종료.
"""
import asyncio
import json
import logging

import pytest

from ai_worker.config.schema import QueueConfig
from ai_worker.core.models.engine_state import EngineState, State
from ai_worker.core.models.registry import ModelEntry, Registry
from ai_worker.core.models.supervisor import Supervisor
from ai_worker.core.processing.executor import Executor
from ai_worker.core.processing.lane import Lane
from ai_worker.core.processing.scheduler import Slots
from ai_worker.core.runtime.node import WorkerNode
from ai_worker.exceptions import BackendError, BackendUnavailable, InferenceTimeout
from ai_worker.schemas.internal import JeffScore, LlmResponse
from tests.fakes.handle import FakeEngineHandle
from tests.fakes.transport import FakeRequestSource, FakeResultSink
from tests.unit.test_v1_codec import EXP, jeff_msg, llm_msg, codec as make_codec, rid

NOW = EXP - 29.75  # 요청 기한 약 30초 전. 기한은 정수 초라서 NOW+0.75가 1초 안쪽의 정수 기한이 된다


class Rig:
    """노드 하나: LLM 큐(모델 Qwen/Qwen3-8B)와 Jeff 큐(모델 jeff-fintris)."""

    def __init__(self, *, llm_out=None, jeff_out=None, llm_delay=0.0, stops_on_timeout=True, llm_slots=2,
                 inflight=4, visibility_s=60, ready=True):
        self.llm = FakeEngineHandle(output=llm_out or LlmResponse({"object": "chat.completion"}),
                                    call_delay_s=llm_delay, stops_on_timeout=stops_on_timeout)
        self.jeff = FakeEngineHandle(output=jeff_out or JeffScore({"slm": 0.9, "ask": 0.1}))
        self.registry = Registry([
            ModelEntry("Qwen/Qwen3-8B", "llm", self.llm, EngineState("Qwen/Qwen3-8B"), Slots(llm_slots), 5.0),
            ModelEntry("jeff-fintris", "jeff", self.jeff, EngineState("jeff-fintris"), Slots(1), 5.0),
        ])
        self.supervisor = Supervisor(self.registry)
        self.sources = {"llm": FakeRequestSource(), "jeff": FakeRequestSource()}
        self.sink = FakeResultSink()
        executor = Executor(self.registry, node_id="n1", model_slot_wait_s=0.05)
        self.lanes = []
        for task, model in (("llm", "Qwen/Qwen3-8B"), ("jeff", "jeff-fintris")):
            queue = QueueConfig(task, task, f"url-{task}", (model,), inflight)
            self.lanes.append(Lane(queue, source=self.sources[task], sink=self.sink, codec=make_codec(task),
                                   executor=executor, engines=[self.registry.get(model, task).state],
                                   node_id="n1", visibility_s=visibility_s, clock=lambda: NOW))
        self.node = WorkerNode(node_id="n1", supervisor=self.supervisor, registry=self.registry, lanes=self.lanes, shutdown_grace_s=2.0)
        self.ready = ready

    def state(self, model, task):
        return self.registry.get(model, task).state

    def results(self):
        return [json.loads(body) for body in self.sink.sent]

    async def run_until(self, check, timeout=3.0):
        task = asyncio.create_task(self.node.run())
        loop = asyncio.get_running_loop()
        end = loop.time() + timeout
        while not check() and loop.time() < end and not task.done():
            await asyncio.sleep(0.02)
        self.node.stopping.set()
        await asyncio.wait_for(task, 5)
        return check()


def put(source, msg):
    return source.put(json.dumps(msg, ensure_ascii=False))[0]


def run(coro):
    return asyncio.run(coro)


async def until(check, timeout=3.0):
    """시간 기준 대기 (윈도우 시계 단위 15ms보다 짧은 sleep 반복에 기대지 않는다)."""
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not check() and loop.time() < end:
        await asyncio.sleep(0.02)
    return check()


def test_llm_and_jeff_round_trip_then_delete():
    async def go():
        rig = Rig()
        llm_id = put(rig.sources["llm"], llm_msg())
        jeff_id = put(rig.sources["jeff"], jeff_msg())
        assert await rig.run_until(lambda: len(rig.sink.sent) == 2)
        return rig, llm_id, jeff_id

    rig, llm_id, jeff_id = run(go())
    by_id = {r["request_id"]: r for r in rig.results()}
    assert by_id[rid("r-2")]["ok"] is True
    assert by_id[rid("r-2")]["result"] == {"object": "chat.completion"}
    assert by_id[rid("r-1")]["result"] == {"choice": "slm", "probabilities": {"slm": 0.9, "ask": 0.1}}
    assert rig.sources["llm"].deleted == [llm_id] and rig.sources["jeff"].deleted == [jeff_id]
    assert rig.llm.invoked[0][0] == 1  # 세대 1로 호출


def test_format_error_with_id_replies_bad_request_then_deletes():
    async def go():
        rig = Rig()
        put(rig.sources["llm"], llm_msg(version=99))
        await rig.run_until(lambda: rig.sources["llm"].deleted)
        return rig

    rig = run(go())
    (result,) = rig.results()
    assert result["ok"] is False and result["error"]["code"] == "INVALID_PAYLOAD" and result["request_id"] == rid("r-2")
    assert not rig.llm.invoked


@pytest.mark.parametrize("body", [
    "not json",
    json.dumps(llm_msg(request_id="not-a-uuid")),
    json.dumps(llm_msg(reply_to="https://sqs.example/attacker-queue")),
], ids=["not-json", "bad-id", "bad-reply-to"])
def test_unanswerable_message_is_left_for_redrive(body):
    """답하지도, 지우지도, 바로 되돌리지도 않는다. 숨김 시간이 끝나면 큐가 다시 보여 준다 (redrive 몫)."""
    async def go():
        rig = Rig(inflight=1)
        src = rig.sources["llm"]
        src.put(body)
        good = put(src, llm_msg())  # 슬롯을 돌려받았는지: 다음 요청이 처리돼야 한다
        await rig.run_until(lambda: src.deleted)
        return rig, good

    rig, good = run(go())
    src = rig.sources["llm"]
    assert src.deleted == [good] and src.released == []
    assert [m for m, _ in src.in_flight.values()] == ["m1"]
    assert [r["request_id"] for r in rig.results()] == [rid("r-2")]


def test_other_task_replies_unsupported_task():
    async def go():
        rig = Rig()
        put(rig.sources["llm"], jeff_msg())  # LLM 큐에 Jeff 작업
        await rig.run_until(lambda: rig.sources["llm"].deleted)
        return rig

    (result,) = run(go()).results()
    assert result["error"]["code"] == "UNSUPPORTED_TASK" and result["request_id"] == rid("r-1")


def test_wrong_task_model_is_model_not_served():
    async def go():
        rig = Rig()
        put(rig.sources["llm"], llm_msg(model="jeff-fintris"))  # LLM 큐에 Jeff 모델 이름
        await rig.run_until(lambda: rig.sink.sent)
        return rig

    (result,) = run(go()).results()
    assert result["error"]["code"] == "UNSUPPORTED_MODEL" and result["error"]["retryable"] is False


def test_expired_on_receive_is_answered_without_inference():
    async def go():
        rig = Rig()
        put(rig.sources["llm"], llm_msg(expires_at=EXP - 31))
        await rig.run_until(lambda: rig.sources["llm"].deleted)
        return rig

    rig = run(go())
    (result,) = rig.results()
    assert result["error"]["code"] == "EXPIRED_REQUEST" and not rig.llm.invoked


def test_expired_reply_failure_keeps_original_request():
    async def go():
        rig = Rig()
        rig.sink.fail_next = 1
        put(rig.sources["llm"], llm_msg(expires_at=EXP - 31))
        await rig.run_until(lambda: rig.sink.fail_next == 0 and not rig.lanes[0]._tasks, timeout=1.0)
        return rig

    rig = run(go())
    assert rig.sink.sent == [] and rig.sources["llm"].deleted == [] and len(rig.sources["llm"].in_flight) == 1


def test_send_failure_keeps_original_request():
    """결과 발행이 실패하면 지우지도 되돌리지도 않는다 → 숨김 시간이 끝나면 다시 보인다 (D32)."""
    async def go():
        rig = Rig()
        rig.sink.fail_next = 1
        put(rig.sources["llm"], llm_msg())
        await rig.run_until(lambda: rig.llm.invoked and not rig.lanes[0]._tasks, timeout=1.0)
        return rig

    rig = run(go())
    src = rig.sources["llm"]
    assert rig.sink.sent == [] and src.deleted == [] and src.released == []
    assert len(src.in_flight) == 1  # 숨겨진 채 남음
    src.expire_in_flight()
    assert len(src.visible) == 1


def test_timeout_not_stopped_blocks_engine_and_stops_receiving():
    async def go():
        rig = Rig(llm_delay=60, stops_on_timeout=False)
        put(rig.sources["llm"], llm_msg(expires_at=EXP - 29))
        await rig.run_until(lambda: rig.sink.sent)
        put(rig.sources["llm"], llm_msg(request_id=rid("r-3")))
        await asyncio.sleep(0.1)
        return rig

    rig = run(go())
    (result,) = rig.results()
    assert result["error"]["code"] == "EXPIRED_REQUEST" and result["error"]["retryable"] is False
    assert rig.state("Qwen/Qwen3-8B", "llm").state is State.STOPPED  # 차단 → 노드 종료 때 중단으로


def test_blocked_engine_lane_does_not_receive():
    async def go():
        rig = Rig(llm_delay=60, stops_on_timeout=False)
        put(rig.sources["llm"], llm_msg(expires_at=EXP - 29))
        put(rig.sources["llm"], llm_msg(request_id=rid("r-3")))
        task = asyncio.create_task(rig.node.run())
        await until(lambda: rig.state("Qwen/Qwen3-8B", "llm").state is State.BLOCKED)
        blocked = rig.state("Qwen/Qwen3-8B", "llm").state is State.BLOCKED
        await asyncio.sleep(0.1)
        rig.node.stopping.set()
        await asyncio.wait_for(task, 5)
        return rig, blocked

    rig, blocked = run(go())
    assert blocked
    # 두 번째 메시지는 같은 받기에서 같이 꺼내졌다면 BACKEND_UNAVAILABLE(차단 뒤 허가 없음), 아니면 큐에 남아 있다
    codes = [r["error"]["code"] for r in rig.results()]
    assert codes[0] == "EXPIRED_REQUEST"
    # 차단 뒤엔 받지 않는다: 같은 받기에서 같이 꺼낸 r-3만 (차단 전에 허가를 받아) 돌았을 수 있다
    assert len(rig.llm.invoked) <= 2 and sum(rig.sources["llm"].received_count.values()) == 2


def test_model_slot_busy_releases_message():
    async def go():
        rig = Rig(llm_delay=0.5, llm_slots=1)
        put(rig.sources["llm"], llm_msg(request_id=rid("a")))
        put(rig.sources["llm"], llm_msg(request_id=rid("b")))
        await rig.run_until(lambda: rig.sources["llm"].released)
        return rig

    rig = run(go())
    assert rig.sources["llm"].released  # 자리 없는 메시지는 되돌림 (지우지 않음)


def test_engine_error_is_result_with_code_only():
    async def go():
        rig = Rig(llm_out=BackendError("secret prompt text"))
        put(rig.sources["llm"], llm_msg())
        await rig.run_until(lambda: rig.sink.sent)
        return rig

    rig = run(go())
    (body,) = rig.sink.sent
    assert "secret" not in body and json.loads(body)["error"]["code"] == "INFERENCE_FAILED"


def failed_lines(caplog):
    return [json.loads(r.getMessage()) for r in caplog.records if '"inference_failed"' in r.getMessage()]


def test_engine_error_reason_goes_to_log_only(caplog):
    """원인 코드(http_429 등)는 로그에만 남고 결과 큐에는 코드만 간다."""
    caplog.set_level(logging.INFO, logger="ai_worker")

    async def go():
        rig = Rig(llm_out=BackendUnavailable("http_429"))
        put(rig.sources["llm"], llm_msg())
        await rig.run_until(lambda: rig.sink.sent)
        return rig

    rig = run(go())
    (body,) = rig.sink.sent
    assert "429" not in body and json.loads(body)["error"]["code"] == "MODEL_UNAVAILABLE"
    (line,) = failed_lines(caplog)
    assert line["code"] == "BACKEND_UNAVAILABLE" and line["reason"] == "http_429"


def test_receive_error_with_odd_response_keeps_lane_running(caplog):
    """로그를 쓰다가 터지면 그 큐가 멈춘다 (Codex 16-B2): 이상한 response를 가진 받기 오류 뒤에도 계속 받는다."""
    caplog.set_level(logging.INFO, logger="ai_worker")

    class OddError(Exception):
        response = {"Error": "failure"}

    async def go():
        rig = Rig()
        source = rig.sources["llm"]
        real = source.receive
        calls = {"n": 0}

        async def flaky(max_count):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OddError("merchant_9000")
            return await real(max_count)

        source.receive = flaky
        put(source, llm_msg())
        await rig.run_until(lambda: rig.sink.sent, timeout=10)
        return rig

    rig = run(go())
    assert rig.sink.sent  # 첫 받기가 실패해도 큐는 계속 돈다
    lines = [json.loads(r.getMessage()) for r in caplog.records if '"receive_failed"' in r.getMessage()]
    assert lines and lines[0]["reason"] == "aws_other"
    assert all("merchant_9000" not in r.getMessage() for r in caplog.records)


def test_engine_start_failure_reason_uses_allowlist(caplog):
    """시작 실패 로그도 허용 목록을 거친다: 예외 인자가 무엇이든 그대로 남지 않는다 (Codex 16재-1)."""
    caplog.set_level(logging.INFO, logger="ai_worker")

    async def go():
        rig = Rig()

        async def bad_ready(generation, *, deadline):
            raise BackendUnavailable("merchant_9000")

        rig.llm.wait_ready = bad_ready
        await rig.supervisor.start_all()
        await rig.supervisor.stop_all(timeout_s=1)

    run(go())
    lines = [json.loads(r.getMessage()) for r in caplog.records if '"engine_start_failed"' in r.getMessage()]
    assert lines and lines[0]["reason"] == "BackendUnavailable"
    assert all("merchant_9000" not in r.getMessage() for r in caplog.records)


def test_engine_error_sentence_is_not_logged(caplog):
    caplog.set_level(logging.INFO, logger="ai_worker")

    async def go():
        rig = Rig(llm_out=BackendError("secret prompt text"))
        put(rig.sources["llm"], llm_msg())
        await rig.run_until(lambda: rig.sink.sent)

    run(go())
    (line,) = failed_lines(caplog)
    assert line["reason"] == "BackendError"  # 문장은 버리고 예외 종류 이름만
    assert all("secret" not in r.getMessage() for r in caplog.records)


def test_lane_waits_until_engine_ready():
    async def go():
        rig = Rig()
        rig.llm.ready_delay_s = 0.3
        put(rig.sources["llm"], llm_msg())
        task = asyncio.create_task(rig.node.run())
        await asyncio.sleep(0.1)
        early = list(rig.sources["llm"].received_count)
        await until(lambda: rig.sink.sent)
        rig.node.stopping.set()
        await asyncio.wait_for(task, 5)
        return rig, early

    rig, early = run(go())
    assert early == [] and len(rig.sink.sent) == 1


def test_engine_crash_marks_stopped_and_lane_pauses():
    async def go():
        rig = Rig()
        task = asyncio.create_task(rig.node.run())
        await until(lambda: rig.state("Qwen/Qwen3-8B", "llm").is_ready)
        rig.llm.crash()
        put(rig.sources["llm"], llm_msg())
        await asyncio.sleep(0.2)
        state = rig.state("Qwen/Qwen3-8B", "llm").state
        jeff_ok = rig.state("jeff-fintris", "jeff").is_ready  # Jeff는 독립 (7.1)
        rig.node.stopping.set()
        await asyncio.wait_for(task, 5)
        return rig, state, jeff_ok

    rig, state, jeff_ok = run(go())
    assert state is State.STOPPED and jeff_ok
    assert rig.sources["llm"].received_count == {}  # 죽은 엔진의 큐는 받지 않는다


def test_one_engine_start_failure_does_not_block_other_queue():
    """Jeff 시작이 실패해도 LLM 큐는 돈다. Jeff 큐는 받지 않는다 (7.1, Codex 12-3)."""
    async def go():
        rig = Rig()
        rig.jeff.ready_fails = True
        put(rig.sources["llm"], llm_msg())
        put(rig.sources["jeff"], jeff_msg())
        await rig.run_until(lambda: rig.sink.sent)
        return rig

    rig = run(go())
    assert [r["request_id"] for r in rig.results()] == [rid("r-2")]
    assert rig.sources["jeff"].received_count == {}


def test_all_engines_failing_keeps_node_running_without_receiving(caplog):
    """자식이 하나도 준비 안 돼도 부모는 켜져 있고, 종료 신호에만 꺼진다 (D57)."""
    caplog.set_level(logging.INFO, logger="ai_worker")

    async def go():
        rig = Rig()
        rig.jeff.ready_fails = True
        rig.llm.ready_fails = True
        put(rig.sources["llm"], llm_msg())
        task = asyncio.create_task(rig.node.run())
        await asyncio.sleep(0.3)
        alive = not task.done()
        rig.node.stopping.set()
        await asyncio.wait_for(task, 5)
        return rig, alive

    rig, alive = run(go())
    assert alive and rig.sources["llm"].received_count == {}
    assert any('"node_waiting"' in r.getMessage() for r in caplog.records)
    waiting = [r for r in caplog.records if '"queue_waiting"' in r.getMessage() and '"queue":"llm"' in r.getMessage()]
    assert len(waiting) == 1  # 쉬는 동안 같은 로그를 되풀이하지 않는다


def test_node_without_queues_or_engines_runs_until_stop():
    async def go():
        registry = Registry([])
        node = WorkerNode(node_id="n1", supervisor=Supervisor(registry), registry=registry, lanes=[],
                          shutdown_grace_s=1.0)
        task = asyncio.create_task(node.run())
        await asyncio.sleep(0.2)
        alive = not task.done()
        node.stopping.set()
        await asyncio.wait_for(task, 5)
        return alive

    assert run(go())


def test_queue_whose_models_are_all_absent_waits_and_other_queue_works():
    async def go():
        rig = Rig()
        rig.lanes[1]._engines = ()  # Jeff 큐에 이 노드가 가진 모델이 없음
        put(rig.sources["llm"], llm_msg())
        put(rig.sources["jeff"], jeff_msg())
        await rig.run_until(lambda: rig.sink.sent)
        return rig

    rig = run(go())
    assert [r["request_id"] for r in rig.results()] == [rid("r-2")]
    assert rig.sources["jeff"].received_count == {}


def test_queue_is_received_when_one_of_its_engines_is_ready():
    async def go():
        rig = Rig()
        down = EngineState("other-model")
        down.stopped()
        rig.lanes[0]._engines = (down, *rig.lanes[0]._engines)
        put(rig.sources["llm"], llm_msg())
        await rig.run_until(lambda: rig.sink.sent)
        return rig

    assert [r["request_id"] for r in run(go()).results()] == [rid("r-2")]


def test_engine_lost_while_waiting_for_slot_is_not_received():
    """슬롯을 기다리는 동안 엔진이 죽으면, 슬롯이 나도 새로 꺼내지 않는다 (Codex 20-1)."""
    async def go():
        rig = Rig(llm_delay=0.4, inflight=1)
        put(rig.sources["llm"], llm_msg())
        task = asyncio.create_task(rig.node.run())
        await until(lambda: rig.llm.invoked)
        second = put(rig.sources["llm"], llm_msg(request_id=rid("r-9")))
        rig.state("Qwen/Qwen3-8B", "llm").stopped()
        await until(lambda: rig.sink.sent)
        await asyncio.sleep(0.2)
        rig.node.stopping.set()
        await asyncio.wait_for(task, 5)
        return rig, second

    rig, second = run(go())
    assert len(rig.sink.sent) == 1 and second not in rig.sources["llm"].received_count


def test_engine_lost_between_ready_check_and_receive_is_not_received():
    """준비 확인이 끝나고 lane이 깨어나기 전에 엔진이 죽으면 꺼내지 않는다 (Codex 20재-1)."""
    async def go():
        rig = Rig()
        lane, check = rig.lanes[0], rig.lanes[0]._any_ready
        times = 0

        async def check_then_die():
            nonlocal times
            await check()
            times += 1
            rig.state("Qwen/Qwen3-8B", "llm").stopped()

        lane._any_ready = check_then_die
        put(rig.sources["llm"], llm_msg())
        await rig.run_until(lambda: False, timeout=0.5)
        return rig, times

    rig, times = run(go())
    assert times == 1 and rig.sources["llm"].received_count == {}


@pytest.mark.parametrize("remote, answered, state", [
    (True, True, State.READY),      # 원격 + 자식이 답함: 그 요청만 실패
    (True, False, State.BLOCKED),   # 원격이어도 자식이 답하지 않으면 차단
    (False, True, State.BLOCKED),   # 내 GPU 엔진은 그대로 차단
])
def test_timeout_blocks_remote_only_when_child_is_silent(remote, answered, state):
    async def go():
        rig = Rig(llm_out=InferenceTimeout(stopped=False, answered=answered))
        rig.registry.get("Qwen/Qwen3-8B", "llm").remote = remote
        put(rig.sources["llm"], llm_msg())
        task = asyncio.create_task(rig.node.run())
        await until(lambda: rig.sink.sent)
        got = rig.state("Qwen/Qwen3-8B", "llm").state
        rig.node.stopping.set()
        await asyncio.wait_for(task, 5)
        return rig.results(), got

    results, got = run(go())
    assert got is state and results[0]["error"]["code"] == "EXPIRED_REQUEST"


def test_remote_timeout_then_next_request_succeeds():
    async def go():
        rig = Rig(llm_out=InferenceTimeout(stopped=False, answered=True))
        rig.registry.get("Qwen/Qwen3-8B", "llm").remote = True
        put(rig.sources["llm"], llm_msg())
        task = asyncio.create_task(rig.node.run())
        await until(lambda: len(rig.sink.sent) == 1)
        rig.llm.output = LlmResponse({"object": "chat.completion"})
        put(rig.sources["llm"], llm_msg(request_id=rid("r-9")))
        await until(lambda: len(rig.sink.sent) == 2)
        rig.node.stopping.set()
        await asyncio.wait_for(task, 5)
        return rig.results()

    first, second = run(go())
    assert not first["ok"] and second["ok"] and second["request_id"] == rid("r-9")


def test_stop_signal_during_engine_start_does_not_wait_for_ready():
    """시작 중 종료 신호: 로드 기한(여기선 60초)까지 기다리지 않는다 (Codex 12-6)."""
    async def go():
        rig = Rig()
        rig.llm.ready_delay_s = 4.0  # 기한 5초 안 → 준비 대기가 4초 걸리는 엔진
        task = asyncio.create_task(rig.node.run())
        await asyncio.sleep(0.1)
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        rig.node.stopping.set()
        await asyncio.wait_for(task, 5)
        return loop.time() - t0

    assert run(go()) < 1.0


def test_change_between_check_and_wait_is_not_missed():
    """확인한 뒤 대기를 걸기 전에 준비가 되어도 lane이 멈추지 않는다 (Codex 12-2)."""
    async def go():
        s = EngineState("m")
        s.starting(1)
        signal = s.change_signal()  # lane이 확인 전에 잡는 신호
        s.ready(1)                  # 그 사이 변화
        await asyncio.wait_for(signal.wait(), 0.5)
        return True
    assert run(go())


def test_outside_cancel_blocks_engine_before_slot_release():
    """종료 중 바깥 취소: 엔진이 멈췄는지 모르므로 반납 전에 차단 (Codex 12-1)."""
    async def go():
        rig = Rig(llm_delay=60)
        executor = Executor(rig.registry, node_id="n1", model_slot_wait_s=0.05)
        await rig.supervisor.start_all()
        req = make_codec("llm").decode(json.dumps(llm_msg()))
        task = asyncio.create_task(executor.run(req, deadline=asyncio.get_running_loop().time() + 1e6))
        await until(lambda: rig.llm.invoked)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        entry = rig.registry.get("Qwen/Qwen3-8B", "llm")
        return entry.state.state, entry.slots.used
    state, used = run(go())
    assert state is State.BLOCKED and used == 0


def test_shutdown_finishes_in_flight_and_leaves_unfinished():
    async def go():
        rig = Rig(llm_delay=0.3)
        put(rig.sources["llm"], llm_msg())
        task = asyncio.create_task(rig.node.run())
        await until(lambda: rig.llm.invoked)
        rig.node.stopping.set()  # 처리 중에 종료 신호
        await asyncio.wait_for(task, 5)
        return rig

    rig = run(go())
    assert len(rig.sink.sent) == 1 and rig.sources["llm"].deleted  # 처리 중이던 건 끝냈다


def test_visibility_is_extended_while_processing():
    async def go():
        rig = Rig(llm_delay=0.5, visibility_s=6)  # 연장 주기 = 2초 → 기다리기 길어 주기를 줄여 확인
        rig.lanes[0]._visibility_s = 0.3
        put(rig.sources["llm"], llm_msg())
        await rig.run_until(lambda: rig.sink.sent)
        return rig

    rig = run(go())
    assert rig.sources["llm"].visibility and all(s == 0.3 for _, s in rig.sources["llm"].visibility)


def test_engine_state_permit_and_stale_generation():
    async def go():
        s = EngineState("m")
        s.starting(1)
        with pytest.raises(Exception):
            s.permit()
        s.ready(1)
        assert s.permit() == 1
        s.exited(0)  # 옛 세대 알림은 무시
        assert s.is_ready
        assert s.block(1) and not s.block(1)
        with pytest.raises(Exception):
            s.permit()
    run(go())


def test_slots_take_and_release():
    async def go():
        slots = Slots(2)
        assert slots.take_up_to(5) == 2 and slots.take_up_to(1) == 0
        assert not await slots.acquire(0.02)
        slots.release()
        assert await slots.acquire(0.02)
        with pytest.raises(RuntimeError):
            slots.release(3)
    run(go())


def test_lane_crash_during_engine_start_stops_node_quickly():
    """시작 중 lane이 죽으면 다른 엔진의 로드를 기다리지 않고 노드를 멈춘다 (13-A1)."""
    async def go():
        rig = Rig()
        rig.jeff.ready_delay_s = 4.0

        def boom(n):  # 받기 오류(잡아서 다시 시도함)가 아니라 lane 자체의 버그
            raise RuntimeError("bug")
        rig.lanes[0]._slots.take_up_to = boom
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        await asyncio.wait_for(rig.node.run(), 5)
        return loop.time() - t0

    assert run(go()) < 2.0


def test_run_cancelled_during_start_cleans_up():
    """run 자체가 취소돼도 시작 작업을 회수하고 엔진을 정리한다 (13-A2)."""
    async def go():
        rig = Rig()
        rig.llm.ready_delay_s = 4.0
        task = asyncio.create_task(rig.node.run())
        await asyncio.sleep(0.1)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.sleep(0.1)
        return rig

    rig = run(go())
    assert all(e.state.state is State.STOPPED for e in rig.registry)


def test_slot_wait_past_deadline_answers_expired_not_release():
    """슬롯을 기다리다 기한이 지나면 되돌리지 않고 EXPIRED_REQUEST로 답한다 (Codex 14-1)."""
    async def go():
        rig = Rig(llm_delay=1.0, llm_slots=1)
        rig.lanes[0]._executor._slot_wait = 5.0
        put(rig.sources["llm"], llm_msg(request_id=rid("a")))
        task = asyncio.create_task(rig.node.run())
        await until(lambda: rig.llm.invoked)  # a가 슬롯을 먼저 잡은 뒤에 b를 넣는다 (순서 고정)
        put(rig.sources["llm"], llm_msg(request_id=rid("b"), expires_at=EXP - 29))
        await until(lambda: len(rig.sink.sent) == 2)
        rig.node.stopping.set()
        await asyncio.wait_for(task, 5)
        return rig

    rig = run(go())
    by_id = {r["request_id"]: r for r in rig.results()}
    assert by_id[rid("b")]["error"]["code"] == "EXPIRED_REQUEST" and rig.sources["llm"].released == []


def test_queue_only_runs_its_promised_models():
    """같은 노드에 있어도 큐가 약속하지 않은 모델은 실행하지 않는다 (Codex 14-3)."""
    async def go():
        rig = Rig()
        rig.lanes[0].queue = QueueConfig("llm", "llm", "url-llm", ("other-model",), 4)
        put(rig.sources["llm"], llm_msg())
        await rig.run_until(lambda: rig.sink.sent)
        return rig

    rig = run(go())
    (result,) = rig.results()
    assert result["error"]["code"] == "UNSUPPORTED_MODEL" and not rig.llm.invoked
