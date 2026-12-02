"""시험용 엔진 debug.echo: 모델 없이 부모↔자식 통로·장애 처리를 확인한다. (3단계)

모든 동작은 node.yaml 설정(settings)으로만 정한다. 요청으로는 지연·충돌을 일으킬 수 없다.
- delay_s: 답하기 전 기다리는 시간
- ignore_cancel: true면 취소를 무시하고 계속 '작업' → 부모는 중단을 확인하지 못한다 (차단 시험)
- crash_on_call: true면 호출을 받자마자 프로세스가 죽는다 (자식 종료 시험)
- fail_code: 오류 코드 이름이면 그 오류로 실패한다
- fail_reason: 실패 예외에 넣을 원인 문자열 (기본 "echo", 통로가 고정 코드 모양만 넘기는지 시험)
- load_delay_s: 모델을 올리는 척 기다리는 시간 (준비 대기 시험)
- print_noise: true면 stdout에 아무 글이나 찍는다 (라이브러리 print가 통로를 깨지 않는지 시험)
- cancel_stops_work: false면 원격 서버처럼 '취소해도 멈춤 보장 못 함'으로 행동
- timeout_stopped: fail_code가 TIMEOUT일 때 엔진이 말하는 중단 여부 (기본 true)
- report_env: 이름 목록. 응답에 그 환경 변수 값이 있는지 싣는다 (자식 환경 격리 시험용)
- spawn_grandchild: true면 load 때 오래 사는 손자 프로세스를 띄운다 (vLLM 엔진 코어 흉내, D43 시험용).
  응답에 손자 pid를 싣는다
응답에 요청 내용을 싣지 않는다 (메시지 수·옵션 키만).
"""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from typing import Any

from ai_worker.exceptions import BackendError, BackendUnavailable, BadRequest, InferenceTimeout, ModelNotServed
from ai_worker.schemas.internal import Choice, JeffScore, LlmResponse

_FAILURES = {
    "BACKEND_UNAVAILABLE": BackendUnavailable,
    "TIMEOUT": lambda _: InferenceTimeout(stopped=True),
    "MODEL_NOT_SERVED": ModelNotServed,
    "BAD_REQUEST": BadRequest,
    "BACKEND_ERROR": BackendError,
}


class EchoEngine:
    def __init__(self, settings: Mapping[str, Any]) -> None:
        self._delay = float(settings.get("delay_s", 0))
        self._ignore_cancel = bool(settings.get("ignore_cancel", False))
        self._crash = bool(settings.get("crash_on_call", False))
        self._fail = settings.get("fail_code")
        self._fail_reason = str(settings.get("fail_reason", "echo"))
        self._load_delay = float(settings.get("load_delay_s", 0))
        self._noise = bool(settings.get("print_noise", False))
        self._report_env = [str(k) for k in settings.get("report_env", [])]
        self.cancel_stops_work = bool(settings.get("cancel_stops_work", True))
        timeout_stopped = bool(settings.get("timeout_stopped", True))
        self._failures = {**_FAILURES, "TIMEOUT": lambda _: InferenceTimeout(stopped=timeout_stopped)}
        self._spawn_grandchild = bool(settings.get("spawn_grandchild", False))
        self._grandchild: Any = None

    async def load(self) -> None:
        await asyncio.sleep(self._load_delay)
        if self._spawn_grandchild:
            # stdout·stderr는 물려받는다 (vLLM 엔진 코어처럼 자식의 stderr 파이프를 쥔 손자, 11 리뷰 2번)
            self._grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3600)"],
                                                stdin=subprocess.DEVNULL)

    async def _work(self) -> None:
        if self._noise:
            print("noise from engine library {not json")
        if self._crash:
            os._exit(3)
        if not self._ignore_cancel:
            await asyncio.sleep(self._delay)
            return
        loop = asyncio.get_running_loop()
        end = loop.time() + self._delay
        while loop.time() < end:  # 취소를 삼키고 계속 버팀 = 멈추지 않는 엔진
            try:
                await asyncio.sleep(end - loop.time())
            except asyncio.CancelledError:
                continue

    async def generate(self, model: str, messages: Sequence[Mapping[str, Any]], options: Mapping[str, Any],
                       *, budget_s: float, tools: Sequence[Mapping[str, Any]] = (),
                       schema: Mapping[str, Any] | None = None) -> LlmResponse:
        await self._work()
        if self._fail:
            raise self._failures[self._fail](self._fail_reason)
        body: dict[str, Any] = {"model": model, "messages": len(messages), "option_keys": sorted(options)}
        if self._report_env:
            body["env"] = {k: os.environ.get(k) for k in self._report_env}
        if self._grandchild is not None:
            body["grandchild_pid"] = self._grandchild.pid
        return LlmResponse(body)

    async def score(self, model: str, input: Mapping[str, Any], choices: Sequence[Choice],
                    instructions: str | None, options: Mapping[str, Any], *, budget_s: float) -> JeffScore:
        await self._work()
        if self._fail:
            raise self._failures[self._fail](self._fail_reason)
        return JeffScore({c.id: 1.0 / len(choices) for c in choices})
