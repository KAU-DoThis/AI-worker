"""vLLM 자체 추론: 진짜 GPU·모델로 부모 → 자식(vLLM) → 손자(엔진 코어) 전체를 확인한다. (3단계)

환경 변수가 있을 때만 돈다 (리눅스·WSL):
  AIW_VLLM_PYTHON = vLLM을 깐 가상 환경의 python (예: ~/aiw-vllm-venv/bin/python)
  AIW_VLLM_MODEL  = 모델 경로 (예: ~/models/Qwen3-0.6B)
모델을 한 번만 올리려고 한 시나리오 안에서 여러 경우를 차례로 본다.
"""
import asyncio
import os
import signal
import sys
import time

import pytest

from ai_worker.exceptions import BackendError, BadRequest, InferenceTimeout
from ai_worker.host.launcher import ChildEngineHandle, _group_running
from ai_worker.schemas.internal import LlmRequest, LlmResponse, RequestMeta
from tests.unit.test_v1_codec import EXP, rid

PYTHON = os.environ.get("AIW_VLLM_PYTHON")
MODEL = os.environ.get("AIW_VLLM_MODEL")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.gpu,
    pytest.mark.skipif(sys.platform == "win32" or not (PYTHON and MODEL), reason="vLLM 환경 변수 없음 (리눅스 전용)"),
]

# GPU 비율: 윈도우 쪽 사용량에 따라 남는 양이 달라 바꿀 수 있게 (8GB 카드 기본 0.6)
ENGINE_ARGS = ["--gpu-memory-utilization", os.environ.get("AIW_VLLM_GPU_UTIL", "0.6"), "--max-model-len", "2048", "--enforce-eager",
               "--disable-log-stats", "--enable-auto-tool-choice", "--tool-call-parser", "hermes"]


def handle():
    return ChildEngineHandle(python=PYTHON, cancel_grace_s=5.0, spec={
        "name": "qwen3-0.6b", "backend": "llm.vllm",
        "settings": {"model": MODEL, "engine_args": ENGINE_ARGS,
                     "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}})


def request(content, *, tools=(), schema=None, **options):
    """엔진에 바로 넘길 요청. 큐 형식 검사(v1 codec)를 거치지 않아 시험용 옵션(min_tokens 등)도 넣을 수 있다."""
    return LlmRequest(meta=RequestMeta(rid("vllm"), float(EXP)), model="qwen3-0.6b",
                      messages=({"role": "user", "content": content},), options=options, tools=tuple(tools), schema=schema)


def listening_addresses(pgid):
    """엔진 그룹(자식·손자)이 연 TCP 대기 주소. ss 출력의 users:(("이름",pid=N,...)) 로 그룹 프로세스만 고른다."""
    import re
    import subprocess
    pids = set(subprocess.run(["pgrep", "-g", str(pgid)], capture_output=True, text=True).stdout.split())
    out = subprocess.run(["ss", "-ltnpH"], capture_output=True, text=True, check=True).stdout
    return [line.split()[3] for line in out.splitlines() if set(re.findall(r"pid=(\d+)", line)) & pids]


def group_gone(pgid):
    """D43 기준: 그룹에 실행 중인 프로세스가 없음 (좀비는 끝난 것 — 회수 직전이라 잠깐 남을 수 있다)."""
    return not _group_running(pgid)


WEATHER_TOOL = {"name": "get_weather", "description": "도시의 현재 날씨",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}
SCHEMA = {"type": "object", "properties": {"code": {"type": "string", "enum": ["CAFE", "UNKNOWN"]}},
          "required": ["code"], "additionalProperties": False}


def test_vllm_self_inference_end_to_end():
    async def scenario():
        h = handle()
        try:
            return await steps(h)
        finally:
            conn = h._conn
            if conn is not None and conn.process.returncode is None:   # 실패해도 GPU를 쥔 자식을 남기지 않는다
                conn.process.kill()
                await conn.process.wait()

    async def steps(h):
        found = {}
        notices = []
        h.on_exit(notices.append)
        t0 = time.monotonic()
        g = await h.start()
        await h.wait_ready(g, deadline=time.monotonic() + 300)
        found["load_s"] = time.monotonic() - t0
        found["cancel_stops_work"] = h._conn.cancel_stops_work
        found["listen"] = listening_addresses(h._conn.process.pid)

        # 1. 평범한 생성: 표준 결과
        out = await h.invoke(g, request("1+1은? 숫자만", max_tokens=16, temperature=0), deadline=time.monotonic() + 60)
        found["plain"] = out

        # 2. 도구 호출: 인자는 객체
        out = await h.invoke(g, request("서울 날씨 알려줘", tools=[WEATHER_TOOL],
                                        max_tokens=128, temperature=0), deadline=time.monotonic() + 60)
        found["tools"] = out
        found["structured"] = await h.invoke(g, request("가맹점: 예시 카페", schema=SCHEMA, max_tokens=64, temperature=0),
                                             deadline=time.monotonic() + 60)

        # 3. 잘못된 옵션 → BAD_REQUEST, 예약 키 → BACKEND_ERROR
        image = request([{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}])
        for name, req in (("bad", request("x", temperature="hot")),
                          ("reserved", request("x", request_id=rid("steal"))),
                          ("media", image)):
            try:
                await h.invoke(g, req, deadline=time.monotonic() + 30)
            except Exception as error:  # noqa: BLE001
                found[name] = error

        # 4. 기한 초과 → 취소 → stopped=True, 엔진은 계속 쓸 수 있음
        t1 = time.monotonic()
        try:
            await h.invoke(g, request("아주 긴 소설을 써", max_tokens=1900, min_tokens=1900),
                           deadline=time.monotonic() + 1.0)
        except InferenceTimeout as error:
            found["timeout"] = error
        found["timeout_took"] = time.monotonic() - t1
        found["after_timeout"] = await h.invoke(g, request("안녕", max_tokens=8), deadline=time.monotonic() + 60)

        # 5. 생성 중 자식만 SIGKILL → 손자(엔진 코어)까지 끝나야 '종료'
        pgid = h._conn.process.pid
        long = asyncio.ensure_future(h.invoke(g, request("긴 글", max_tokens=1900, min_tokens=1900),
                                              deadline=time.monotonic() + 60))
        await asyncio.sleep(1.0)
        os.kill(pgid, signal.SIGKILL)
        found["killed_call"] = (await asyncio.gather(long, return_exceptions=True))[0]
        for _ in range(400):
            if notices:
                break
            await asyncio.sleep(0.05)
        found["notices_after_kill"] = list(notices)
        found["group_gone_after_kill"] = group_gone(pgid)

        # 6. 재시작 → 정상 종료: 손자도 남지 않음
        g2 = await h.start()
        await h.wait_ready(g2, deadline=time.monotonic() + 300)
        pgid2 = h._conn.process.pid
        found["after_restart"] = await h.invoke(g2, request("안녕", max_tokens=8), deadline=time.monotonic() + 60)
        await h.stop(g2, deadline=time.monotonic() + 60)
        found["group_gone_after_stop"] = group_gone(pgid2)
        found["notices"] = list(notices)
        return found

    f = asyncio.run(scenario())
    print({k: f[k] for k in ("load_s", "timeout_took")})

    assert f["cancel_stops_work"] is True
    assert f["listen"] and all(a.startswith("127.0.0.1:") for a in f["listen"]), f["listen"]  # gloo = 루프백만 (D46)
    plain = f["plain"]
    assert isinstance(plain, LlmResponse) and plain.response["finish_reason"] == "stop"
    assert "2" in plain.response["content"] and "<think>" not in plain.response["content"]

    (tool_call,) = f["tools"].response["tool_calls"]
    assert tool_call["name"] == "get_weather" and isinstance(tool_call["arguments"], dict)
    assert f["tools"].response["finish_reason"] == "tool_calls"
    assert f["structured"].response["structured_output"]["code"] in ("CAFE", "UNKNOWN")

    assert isinstance(f["bad"], BadRequest)
    assert isinstance(f["reserved"], BackendError)
    assert isinstance(f["media"], BadRequest)                                  # 기본은 글자만

    assert isinstance(f["timeout"], InferenceTimeout) and f["timeout"].stopped is True
    assert f["timeout_took"] < 5
    assert isinstance(f["after_timeout"], LlmResponse)

    assert isinstance(f["killed_call"], Exception)
    assert len(f["notices_after_kill"]) == 1 and f["group_gone_after_kill"]   # 알림 = 손자까지 없음
    assert isinstance(f["after_restart"], LlmResponse)
    assert f["group_gone_after_stop"] and len(f["notices"]) == 2
