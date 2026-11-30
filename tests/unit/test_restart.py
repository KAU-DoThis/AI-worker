"""자동 재시작(5단계, D49): 가짜 엔진 핸들로 죽음·차단 → 다시 켜기, 간격 늘리기, 처음 실패는 안 켬, 끄는 중엔 안 켬.

간격은 테스트용으로 짧게 (기본 1초→60초 대신 수십 ms).
"""
import asyncio
import json
import logging

from ai_worker.core.models.engine_state import State
from tests.unit.test_node_core import NOW, Rig, put, run, until
from tests.unit.test_v1_codec import llm_msg

FAST = {"restart_base_s": 0.02, "restart_max_s": 0.08, "stable_s": 60.0}
QWEN = ("Qwen/Qwen3-8B", "llm")


def scheduled(caplog):
    """engine_restart_scheduled 로그만 골라 (모델, 기다린 초) 목록으로."""
    out = []
    for rec in caplog.records:
        line = json.loads(rec.getMessage())
        if line["event"] == "engine_restart_scheduled":
            out.append((line["model"], line["delay_s"]))
    return out


def test_crashed_engine_restarts_and_queue_resumes():
    async def go():
        rig = Rig(restart=FAST)
        task = asyncio.create_task(rig.node.run())
        await until(lambda: rig.state(*QWEN).is_ready)
        rig.llm.crash()
        restarted = await until(lambda: rig.state(*QWEN).is_ready and rig.state(*QWEN).generation == 2)
        put(rig.sources["llm"], llm_msg(request_id="after"))
        await until(lambda: rig.sink.sent)
        jeff_gen = rig.state("jeff-fintris", "jeff").generation
        rig.node.stopping.set()
        await asyncio.wait_for(task, 5)
        return rig, restarted, jeff_gen

    rig, restarted, jeff_gen = run(go())
    assert restarted
    assert [r["request_id"] for r in rig.results()] == ["after"] and rig.results()[0]["ok"] is True
    assert [g for g, _ in rig.llm.invoked] == [2]  # 새 세대로 처리
    assert jeff_gen == 1  # Jeff는 건드리지 않는다 (7.1)
    assert not rig.llm.alive(2)  # 노드 종료 때 새 세대도 꺼진다


def test_blocked_engine_is_replaced_by_new_generation():
    async def go():
        rig = Rig(llm_delay=60, stops_on_timeout=False, restart=FAST)
        put(rig.sources["llm"], llm_msg(expires_at=NOW + 0.2))
        task = asyncio.create_task(rig.node.run())
        await until(lambda: rig.state(*QWEN).state is State.BLOCKED)
        rig.llm.call_delay_s = 0.0  # 새 세대는 정상
        await until(lambda: rig.state(*QWEN).is_ready and rig.state(*QWEN).generation == 2)
        old_alive = rig.llm.alive(1)
        put(rig.sources["llm"], llm_msg(request_id="after"))
        await until(lambda: len(rig.sink.sent) == 2)
        rig.node.stopping.set()
        await asyncio.wait_for(task, 5)
        return rig, old_alive

    rig, old_alive = run(go())
    assert not old_alive  # 옛 세대를 끈 뒤에 새 세대
    codes = [(r["request_id"], r["error"]) for r in rig.results()]
    assert codes == [("r-2", {"code": "TIMEOUT"}), ("after", None)]
    assert sum(1 for _, r in rig.llm.invoked if r.meta.request_id == "r-2") == 1  # 처리 중이던 요청을 다시 보내지 않음 (원칙 12)


def test_repeated_failures_double_the_wait_up_to_max(caplog):
    caplog.set_level(logging.INFO, logger="ai_worker")

    async def go():
        rig = Rig(restart=FAST)
        task = asyncio.create_task(rig.node.run())
        await until(lambda: rig.state(*QWEN).is_ready)
        rig.llm.ready_fails = True  # 다시 켜도 계속 준비 실패
        rig.llm.crash()
        await until(lambda: len(scheduled(caplog)) >= 5)
        rig.node.stopping.set()
        await asyncio.wait_for(task, 5)
        return rig

    run(go())
    delays = [d for m, d in scheduled(caplog) if m == QWEN[0]][:5]
    assert delays == [0.02, 0.04, 0.08, 0.08, 0.08]  # 두 배씩, 최대에서 멈춤. 포기하지 않는다


def test_wait_resets_after_stable_run(caplog):
    caplog.set_level(logging.INFO, logger="ai_worker")

    async def go():
        rig = Rig(restart={**FAST, "stable_s": 0.1})
        task = asyncio.create_task(rig.node.run())
        await until(lambda: rig.state(*QWEN).is_ready)
        rig.llm.crash()
        await until(lambda: rig.state(*QWEN).generation == 2 and rig.state(*QWEN).is_ready)
        rig.llm.crash()  # 바로 또 죽음: 간격 두 배
        await until(lambda: rig.state(*QWEN).generation == 3 and rig.state(*QWEN).is_ready)
        await asyncio.sleep(0.2)  # stable_s 넘게 잘 돎
        rig.llm.crash()
        await until(lambda: rig.state(*QWEN).generation == 4 and rig.state(*QWEN).is_ready)
        rig.node.stopping.set()
        await asyncio.wait_for(task, 5)

    run(go())
    assert [d for m, d in scheduled(caplog) if m == QWEN[0]] == [0.02, 0.04, 0.02]


def test_engine_failing_at_first_start_is_not_restarted():
    async def go():
        rig = Rig(restart=FAST)
        rig.llm.ready_fails = True
        task = asyncio.create_task(rig.node.run())
        await until(lambda: rig.state("jeff-fintris", "jeff").is_ready)
        await asyncio.sleep(0.2)  # 재시작 간격의 10배
        gen = rig.llm.generation
        rig.node.stopping.set()
        await asyncio.wait_for(task, 5)
        return gen

    assert run(go()) == 1  # 설정 문제일 수 있어 다시 켜지 않는다 (그 큐만 안 받음)


def test_stop_during_restart_wait_does_not_start_new_generation():
    async def go():
        rig = Rig(restart={**FAST, "restart_base_s": 5.0})
        task = asyncio.create_task(rig.node.run())
        await until(lambda: rig.state(*QWEN).is_ready)
        rig.llm.crash()
        await asyncio.sleep(0.05)
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        rig.node.stopping.set()
        await asyncio.wait_for(task, 5)
        return rig, loop.time() - t0

    rig, took = run(go())
    assert took < 1.0  # 5초 간격을 기다리지 않는다
    assert rig.llm.generation == 1


def test_stop_during_restart_ready_wait_stops_new_generation():
    async def go():
        rig = Rig(restart=FAST)
        task = asyncio.create_task(rig.node.run())
        await until(lambda: rig.state(*QWEN).is_ready)
        rig.llm.ready_delay_s = 4.0  # 다시 켤 때 준비가 오래 걸림
        rig.llm.crash()
        await until(lambda: rig.llm.generation == 2)
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        rig.node.stopping.set()
        await asyncio.wait_for(task, 5)
        return rig, loop.time() - t0

    rig, took = run(go())
    assert took < 1.0  # 준비 대기를 끝까지 기다리지 않는다
    assert not rig.llm.alive(2)  # 켜다 만 새 세대도 끈다 (자식이 남지 않게)


# ---- Codex 15 지적 반영 ----

def test_keeper_starts_without_waiting_for_other_engines_boot():
    """15-1: Jeff는 준비됐고 LLM은 아직 켜지는 중일 때 Jeff가 죽어도 바로 다시 켠다."""
    async def go():
        rig = Rig(restart=FAST)
        rig.llm.ready_delay_s = 3.0
        task = asyncio.create_task(rig.node.run())
        await until(lambda: rig.state("jeff-fintris", "jeff").is_ready)
        rig.jeff.crash()
        back = await until(lambda: rig.state("jeff-fintris", "jeff").generation == 2
                           and rig.state("jeff-fintris", "jeff").is_ready, timeout=1.0)
        llm_still_starting = rig.state(*QWEN).state is State.STARTING
        rig.node.stopping.set()
        await asyncio.wait_for(task, 5)
        return back, llm_still_starting

    back, llm_still_starting = run(go())
    assert back and llm_still_starting


def _stop_during_slow_restart(after_spawn):
    async def go():
        rig = Rig(restart=FAST)
        await rig.supervisor.start_all()
        rig.llm.start_delay_s = 5.0
        rig.llm.start_delay_after_spawn = after_spawn
        rig.llm.crash()
        await until(lambda: rig.llm.generation == 2) if after_spawn else await asyncio.sleep(0.1)
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        await rig.supervisor.stop_all(timeout_s=0.3)
        return rig, loop.time() - t0

    return run(go())


def test_stop_deadline_covers_restart_stuck_before_spawn():
    """15-2: 다시 켜는 중(옛 세대 종료 확인이 오래 걸림)에 끄면 기한 하나 안에 끝난다."""
    rig, took = _stop_during_slow_restart(after_spawn=False)
    assert took < 1.0
    assert rig.llm.generation == 1 and not rig.llm.alive(1)


def test_stop_deadline_still_stops_child_made_by_cut_restart():
    """15-2: 새 자식을 만든 뒤 끊긴 시작도 그 세대를 찾아 끈다 (버려진 자식 없음)."""
    rig, took = _stop_during_slow_restart(after_spawn=True)
    assert took < 1.0
    assert rig.llm.generation == 2 and not rig.llm.alive(2)


def test_ready_span_uses_real_transition_times():
    """15-3: 준비 시간 = 실제 준비→이탈. 다시 켜다 실패한 세대는 0 (옛 세대의 안정 기록으로 간격을 되돌리지 않음)."""
    from ai_worker.core.models.engine_state import EngineState

    async def go():
        s = EngineState("m")
        s.starting(1)
        s.ready(1)
        await asyncio.sleep(0.05)
        s.exited(1)
        first = s.ready_span()
        s.starting(2)  # 다시 켜기 시작, 준비 실패
        s.stopped()
        return first, s.ready_span()

    first, failed = run(go())
    assert first >= 0.04 and failed == 0.0


def test_failed_restarts_after_stable_run_keep_doubling(caplog):
    """15-3: 오래 잘 돈 세대가 죽으면 처음 간격, 그 뒤 다시 켜기가 계속 실패하면 두 배씩 (매번 처음으로 돌아가지 않음)."""
    caplog.set_level(logging.INFO, logger="ai_worker")

    async def go():
        rig = Rig(restart={**FAST, "stable_s": 0.05})
        task = asyncio.create_task(rig.node.run())
        await until(lambda: rig.state(*QWEN).is_ready)
        await asyncio.sleep(0.1)
        rig.llm.ready_fails = True
        rig.llm.crash()
        await until(lambda: len([1 for m, _ in scheduled(caplog) if m == QWEN[0]]) >= 4)
        rig.node.stopping.set()
        await asyncio.wait_for(task, 5)

    run(go())
    assert [d for m, d in scheduled(caplog) if m == QWEN[0]][:4] == [0.02, 0.04, 0.08, 0.08]


def test_spawn_failures_after_stable_run_keep_doubling(caplog):
    """15재-1: 오래 잘 돈 세대가 죽은 뒤 start() 자체가 계속 실패해도(세대 번호가 안 바뀜) 간격은 두 배씩."""
    caplog.set_level(logging.INFO, logger="ai_worker")

    async def go():
        rig = Rig(restart={**FAST, "stable_s": 0.05})
        task = asyncio.create_task(rig.node.run())
        await until(lambda: rig.state(*QWEN).is_ready)
        await asyncio.sleep(0.1)
        rig.llm.start_fails = True
        rig.llm.crash()
        await until(lambda: len([1 for m, _ in scheduled(caplog) if m == QWEN[0]]) >= 4)
        rig.node.stopping.set()
        await asyncio.wait_for(task, 5)

    run(go())
    assert [d for m, d in scheduled(caplog) if m == QWEN[0]][:4] == [0.02, 0.04, 0.08, 0.08]
