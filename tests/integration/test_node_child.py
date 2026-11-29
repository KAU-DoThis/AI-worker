"""노드 전체 + 진짜 자식 프로세스(에코 엔진) + 가짜 큐: 실행 입구의 조립 함수(build_registry)를 그대로 쓴다. (6단계)

LLM 큐와 Jeff 큐를 한 노드에서 같이 돌리고, 결과가 공용 결과 큐 하나로 모이는지 본다.
엔진이 죽으면 그 큐만 멈추고 다른 큐는 계속 도는지(7.1)도 본다.
"""
import asyncio
import json
import sys

import pytest

from ai_worker.__main__ import build_registry
from ai_worker.config.loader import Secrets
from ai_worker.config.schema import parse
from ai_worker.core.models.supervisor import Supervisor
from ai_worker.core.processing.executor import Executor
from ai_worker.core.processing.lane import Lane
from ai_worker.core.runtime.node import WorkerNode
from ai_worker.schemas.v1 import V1Codec
from tests.fakes.transport import FakeRequestSource, FakeResultSink
from tests.unit.test_v1_codec import EXP, jeff_msg, llm_msg

pytestmark = pytest.mark.integration
NOW = EXP - 30


def config(llm_settings=None):
    return parse({
        "node": {"id": "test-node"},
        "queues": [
            {"name": "llm", "task": "llm", "url": "u-llm", "models": ["echo-llm"]},
            {"name": "jeff", "task": "jeff", "url": "u-jeff", "models": ["echo-jeff"]},
        ],
        "result_queue": {"url": "u-result"},
        "models": [
            {"name": "echo-llm", "backend": "debug.echo", "python": sys.executable, "load_timeout_s": 30,
             **(llm_settings or {})},
            {"name": "echo-jeff", "backend": "debug.echo_jeff", "python": sys.executable, "load_timeout_s": 30},
        ],
    })


def build(cfg):
    registry = build_registry(cfg, Secrets({}))
    executor = Executor(registry, node_id=cfg.node_id, model_slot_wait_s=0.5)
    sources = {q.name: FakeRequestSource() for q in cfg.queues}
    sink = FakeResultSink()
    lanes = [Lane(q, source=sources[q.name], sink=sink, codec=V1Codec(q.task), executor=executor,
                  engines=[registry.get(m, q.task).state for m in q.models], node_id=cfg.node_id,
                  visibility_s=cfg.visibility_s, clock=lambda: NOW) for q in cfg.queues]
    node = WorkerNode(node_id=cfg.node_id, supervisor=Supervisor(registry), registry=registry, lanes=lanes, shutdown_grace_s=5)
    return node, registry, sources, sink


async def until(check, timeout):
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not check() and loop.time() < end:
        await asyncio.sleep(0.05)
    return check()


def test_node_round_trips_llm_and_jeff_through_child_processes():
    async def go():
        node, registry, sources, sink = build(config())
        sources["llm"].put(json.dumps(llm_msg(model="echo-llm")))
        sources["jeff"].put(json.dumps(jeff_msg(model="echo-jeff")))
        task = asyncio.create_task(node.run())
        ok = await until(lambda: len(sink.sent) == 2, 30)
        node.stopping.set()
        await asyncio.wait_for(task, 30)
        return ok, sources, sink, registry

    ok, sources, sink, registry = asyncio.run(go())
    assert ok
    by_id = {json.loads(b)["request_id"]: json.loads(b) for b in sink.sent}
    assert by_id["r-2"]["ok"] and by_id["r-2"]["model"] == "echo-llm"
    assert by_id["r-1"]["ok"] and set(by_id["r-1"]["result"]["probabilities"]) == {"slm", "ask"}
    assert sources["llm"].deleted and sources["jeff"].deleted
    assert all(e.state.state.value == "stopped" for e in registry)  # 정상 종료 뒤 엔진도 내려감


def test_llm_engine_crash_fails_call_and_jeff_keeps_working():
    async def go():
        node, registry, sources, sink = build(config({"crash_on_call": True}))
        sources["llm"].put(json.dumps(llm_msg(model="echo-llm")))
        task = asyncio.create_task(node.run())
        await until(lambda: sink.sent, 30)
        sources["jeff"].put(json.dumps(jeff_msg(model="echo-jeff")))
        await until(lambda: len(sink.sent) == 2, 30)
        sources["llm"].put(json.dumps(llm_msg(model="echo-llm", request_id="r-9")))
        await asyncio.sleep(0.5)
        node.stopping.set()
        await asyncio.wait_for(task, 30)
        return sources, sink, registry

    sources, sink, registry = asyncio.run(go())
    results = [json.loads(b) for b in sink.sent]
    assert results[0]["error"] == {"code": "BACKEND_UNAVAILABLE"} and results[0]["retryable"] is True
    assert results[1]["ok"] and results[1]["request_id"] == "r-1"
    assert [m for m, _ in sources["llm"].visible] == ["m2"]  # 죽은 엔진의 큐는 더 받지 않음 (메시지는 큐에 남음)
