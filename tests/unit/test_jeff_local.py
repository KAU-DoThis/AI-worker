"""jeff/local: torch 없이 계산을 가짜로 바꿔 '멈춤' 판정과 입력 검사를 본다 (13 리뷰 B1·B2). 진짜 GPU 시험은 integration."""
import asyncio
import json
import threading
import time

import pytest

from ai_worker.exceptions import BackendError, BadRequest, InferenceTimeout
from ai_worker.inference.jeff.local import JeffLocal, _max_options
from ai_worker.schemas.internal import Choice

CHOICES = (Choice("slm", "a"), Choice("ask", "b"))


def engine(work_s=0.0, confirm_s=0.3, max_options=2):
    j = JeffLocal(base="/b", confirm_s=confirm_s)
    j._model, j._max_options = object(), max_options
    j.finished = threading.Event()

    def fake(row, orders):
        time.sleep(work_s)
        j.finished.set()
        return [0.7, 0.3]
    j._score_sync = fake
    return j


def score(j, budget=5.0, choices=CHOICES, options=None):
    return j.score("m", {"merchant_or_payee": "x"}, choices, None, options or {}, budget_s=budget)


def test_returns_probabilities_by_choice_id():
    out = asyncio.run(score(engine()))
    assert out.probabilities == {"slm": 0.7, "ask": 0.3}


def test_timeout_stopped_only_when_thread_finishes_within_confirm():
    with pytest.raises(InferenceTimeout) as quick:
        asyncio.run(score(engine(work_s=0.15), budget=0.05))  # 계산 0.15초 < 기한 0.05 + 확인 0.3
    assert quick.value.stopped is True
    with pytest.raises(InferenceTimeout) as slow:
        asyncio.run(score(engine(work_s=1.0), budget=0.05))   # 확인 시간 안에 안 끝남
    assert slow.value.stopped is False


def _cancel_twice(work_s, confirm_s):
    async def go():
        j = engine(work_s=work_s, confirm_s=confirm_s)
        task = asyncio.create_task(score(j, budget=30))
        await asyncio.sleep(0.05)
        task.cancel()          # 1차: 확인 시작
        await asyncio.sleep(0.05)
        task.cancel()          # 2차: 확인 중 취소 (자식 기한 초과 + 부모 취소가 겹치는 정상 흐름)
        try:
            await task
        except InferenceTimeout as error:
            return error.stopped, j.finished.is_set()
        return None, None
    return asyncio.run(go())


def test_second_cancel_still_confirms_and_reports_truth():
    """두 번째 취소가 와도 확인을 끝까지 하고 사실대로 답한다 (13-B1, GPU 시험에서 잡힌 괜한 차단)."""
    assert _cancel_twice(work_s=0.3, confirm_s=2.0) == (True, True)    # 확인 시간 안에 끝남
    assert _cancel_twice(work_s=2.0, confirm_s=0.3) == (False, False)  # 안 끝남 → 멈췄다고 하지 않음


def test_choice_count_and_options_are_checked():
    with pytest.raises(BadRequest):
        asyncio.run(score(engine(max_options=2), choices=CHOICES + (Choice("c"),)))
    with pytest.raises(BackendError):
        asyncio.run(score(engine(), options={"temperature": 0.1}))
    with pytest.raises(BackendError):
        asyncio.run(score(engine(), options={"orders": 3}))


def test_max_options_is_required(tmp_path):
    (tmp_path / "decision_config.json").write_text(json.dumps({"max_options": 2}))
    assert _max_options(tmp_path) == 2
    (tmp_path / "decision_config.json").write_text(json.dumps({}))
    with pytest.raises(ValueError):
        _max_options(tmp_path)
    with pytest.raises(OSError):
        _max_options(tmp_path / "nope")
