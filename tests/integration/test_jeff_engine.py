"""Jeff 자체 추론: 진짜 GPU·Jeff 원본+어댑터로 부모 → 자식(Jeff) 전체를 확인한다. (4단계)

환경 변수가 있을 때만 돈다:
  AIW_JEFF_PYTHON  = Jeff를 깐 가상 환경의 python (예: ~/jeff-train/jeff/.venv/bin/python)
  AIW_JEFF_BASE    = 원본 체크포인트 폴더 (예: ~/jeff-train/models/jeff-base-v1.3)
  AIW_JEFF_ADAPTER = 어댑터 폴더 (예: ~/jeff-train/adapters/data-1102-mixed-3e5)
선택지·지시문은 학습 때 문장 그대로 (jeff-webui/profiles/fintris/prompt.en.yaml).
"""
import asyncio
import dataclasses
import json
import math
import os
import signal
import sys
import time

import pytest

from ai_worker.exceptions import BackendError, InferenceTimeout
from ai_worker.host.launcher import ChildEngineHandle, _group_running
from ai_worker.schemas.internal import JeffRequest, JeffScore
from tests.unit.test_v1_codec import jeff_msg, codec as make_codec

PYTHON = os.environ.get("AIW_JEFF_PYTHON")
BASE = os.environ.get("AIW_JEFF_BASE")
ADAPTER = os.environ.get("AIW_JEFF_ADAPTER")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.gpu,
    pytest.mark.skipif(not (PYTHON and BASE and ADAPTER), reason="Jeff 환경 변수 없음"),
]

SLM = ("The merchant or payee name gives enough hints about what was bought (a local restaurant, a company name, an "
       "app store bill), so the in-house small model can pick the spending category.")
ASK = ("What was bought cannot be known from the data (a payment gateway such as PAYCO, an open market, or a personal "
       "transfer to a person), so ask the user what it was.")
INSTRUCTIONS = ("This card or bank transaction was not matched by the merchant dictionary, fuzzy matching or embeddings. "
                "Decide whether the in-house small model can classify it into a spending category, or whether the user "
                "must be asked.")


def request(merchant, **options):
    msg = jeff_msg(model="jeff-fintris")
    msg["payload"] = {"model": "jeff-fintris", "state": {"merchant_or_payee": merchant, "amount": 9000, "direction": "OUT",
                                "account_type": "CARD", "occurred_at": "2026-11-18T12:30"},
                      "choices": [{"id": "slm", "description": SLM}, {"id": "ask", "description": ASK}],
                      "instructions": INSTRUCTIONS}
    req = make_codec("jeff").decode(json.dumps(msg, ensure_ascii=False))
    assert isinstance(req, JeffRequest)
    return dataclasses.replace(req, options=options)  # options는 큐 형식에 없다. 엔진 기능만 시험


def test_jeff_self_inference_end_to_end():
    async def scenario():
        h = ChildEngineHandle(python=PYTHON, cancel_grace_s=5.0, spec={
            "name": "jeff-fintris", "backend": "jeff.local", "settings": {"base": BASE, "adapter": ADAPTER}})
        found = {}
        try:
            t0 = time.monotonic()
            g = await h.start()
            await h.wait_ready(g, deadline=time.monotonic() + 300)
            found["load_s"] = time.monotonic() - t0
            found["cancel_stops_work"] = h._conn.cancel_stops_work
            for name in ("명동칼국수", "PAYCO", "김철수"):
                t1 = time.monotonic()
                found[name] = await h.invoke(g, request(name), deadline=time.monotonic() + 30)
                found[name + "_s"] = time.monotonic() - t1
            found["orders2"] = await h.invoke(g, request("명동칼국수", orders=2), deadline=time.monotonic() + 30)
            try:
                await h.invoke(g, request("x", temperature=0.1), deadline=time.monotonic() + 30)
            except Exception as error:  # noqa: BLE001
                found["bad_option"] = error
            try:
                await h.invoke(g, request("명동칼국수"), deadline=time.monotonic() + 0.001)
            except InferenceTimeout as error:
                found["timeout"] = error
            found["after_timeout"] = await h.invoke(g, request("명동칼국수"), deadline=time.monotonic() + 30)
            pgid = h._conn.process.pid
            await h.stop(g, deadline=time.monotonic() + 30)
            found["group_gone"] = not _group_running(pgid) if sys.platform != "win32" else True
        finally:
            conn = h._conn
            if conn is not None and conn.process.returncode is None:
                conn.process.kill()
                await conn.process.wait()
        return found

    f = asyncio.run(scenario())
    print({k: (round(v, 3) if isinstance(v, float) else (v.probabilities if isinstance(v, JeffScore) else v))
           for k, v in f.items()})
    assert f["cancel_stops_work"] is True
    for name in ("명동칼국수", "PAYCO", "김철수", "orders2", "after_timeout"):
        p = f[name].probabilities
        assert set(p) == {"slm", "ask"} and math.isclose(sum(p.values()), 1.0, abs_tol=1e-6)
    assert f["PAYCO"].probabilities["ask"] > f["명동칼국수"].probabilities["ask"]  # 결제대행은 물어봐야 한다
    assert isinstance(f["bad_option"], BackendError)
    assert isinstance(f["timeout"], InferenceTimeout) and f["timeout"].stopped is True
    assert f["group_gone"]
