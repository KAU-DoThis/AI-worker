"""엔진이 죽었을 때와 끄기 기한 (D50: 워커는 죽은 엔진을 스스로 다시 켜지 않는다, D49 철회).

- 죽은 엔진은 그대로 둔다: 그 큐만 받지 않고, 다른 엔진의 큐는 계속 돈다.
- 끄기는 기한 하나 안에 끝난다: 시작 중(자식 만들기 전·후)에 꺼도 자식이 남지 않는다.
"""
import asyncio

from ai_worker.core.models.engine_state import State
from tests.unit.test_node_core import Rig, put, run, until
from tests.unit.test_v1_codec import jeff_msg, llm_msg, rid

QWEN = ("Qwen/Qwen3-8B", "llm")
JEFF = ("jeff-fintris", "jeff")


def test_crashed_engine_is_not_restarted_and_its_queue_stops():
    async def go():
        rig = Rig()
        task = asyncio.create_task(rig.node.run())
        await until(lambda: rig.state(*QWEN).is_ready and rig.state(*JEFF).is_ready)
        rig.llm.crash()
        await until(lambda: rig.state(*QWEN).state is State.STOPPED)
        put(rig.sources["llm"], llm_msg(request_id=rid("llm-after")))
        put(rig.sources["jeff"], jeff_msg(request_id=rid("jeff-after")))
        await until(lambda: rig.sink.sent)
        await asyncio.sleep(0.2)  # 다시 켜졌다면 충분한 시간
        snapshot = (rig.llm.generation, rig.state(*QWEN).state, len(rig.sources["llm"].visible))
        rig.node.stopping.set()
        await asyncio.wait_for(task, 5)
        return rig, snapshot

    rig, (gen, state, left) = run(go())
    assert gen == 1 and state is State.STOPPED  # 새 세대를 만들지 않는다
    assert [r["request_id"] for r in rig.results()] == [rid("jeff-after")]  # Jeff 큐는 계속 돈다
    assert left == 1 and not rig.llm.invoked  # 죽은 엔진의 큐는 꺼내지 않는다 (요청은 큐에 그대로)


def _stop_during_slow_start(after_spawn):
    async def go():
        rig = Rig()
        rig.llm.start_delay_s = 5.0
        rig.llm.start_delay_after_spawn = after_spawn
        boot = asyncio.create_task(rig.supervisor.start_all())
        await until(lambda: rig.llm.generation == 1) if after_spawn else await asyncio.sleep(0.1)
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        await rig.supervisor.stop_all(timeout_s=0.3)
        took = loop.time() - t0
        await asyncio.wait_for(boot, 5)
        return rig, took

    return run(go())


def test_stop_deadline_covers_start_stuck_before_spawn():
    rig, took = _stop_during_slow_start(after_spawn=False)
    assert took < 1.0
    assert rig.llm.generation == 0


def test_stop_deadline_still_stops_child_made_by_cut_start():
    """자식을 만든 뒤 끊긴 시작도 그 세대를 끈다 (버려진 자식 없음)."""
    rig, took = _stop_during_slow_start(after_spawn=True)
    assert took < 1.0
    assert rig.llm.generation == 1 and not rig.llm.alive(1)
