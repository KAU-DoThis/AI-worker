"""vLLM 백엔드: **워커의 본체 — 자식 프로세스 안에서 vLLM으로 직접 추론** (원문 17행 "자체적으로 추론이 되어야 워커"). (3단계)

서버를 띄우지 않는다 (포트 없음). vLLM의 OpenAI 호환 층(`OpenAIServingChat`)을 프로세스 안에서 바로 부른다.
조립은 vLLM 서버가 쓰는 함수(`init_app_state`)를 그대로 써서, 응답 모양(tool_calls·usage 포함)이 vLLM 서버와 같다.
그 층은 vLLM 내부 API라 버전마다 바뀐다 → **버전 고정** (PINNED_VERSION, pyproject의 vllm extra도 같은 값). 리눅스 전용 (D40).

- 설정(node.yaml)만 엔진을 정한다: `model`(경로), `engine_args`(vLLM 실행 인자 목록, 예: GPU 비율·최대 길이·tool 파서).
  서버 쪽 이름은 child_main이 정한 served 이름으로 고정된다.
- 요청은 생성 옵션만 바꿀 수 있다. 명시 인자와 겹치는 키·vLLM 내부 연결용 키는 BACKEND_ERROR (D4·D37).
- 기본값으로 막는 것: 바깥 URL에서 미디어 가져오기(존재할 수 없는 도메인만 허용), 로컬 파일 미디어(vLLM 기본 꺼짐),
  요청 로그·출력 로그 켜는 인자 (원칙 17).
- **기본은 글자만**: 메시지 content는 문자열·None·text 조각만, 미디어 옵션 칸도 거절 (BAD_REQUEST).
  미디어 디코딩은 스레드에서 돌아 취소해도 멈추지 않기 때문. 설정 `allow_media: true`면 받되 중단 보장은 선언하지 않는다 (D42).
- 중단 확인 (11 리뷰 1번, D45): 취소하면 vLLM이 엔진 코어에 ABORT를 보낸다. 보내기만 해서는 처리됐는지 모르므로
  같은 통로로 가벼운 유틸리티 호출(is_sleeping)을 하나 더 보내 답을 받는다. 엔진 코어는 입력을 순서대로 처리하므로
  답이 왔다 = ABORT가 처리됐고 그때 돌던 단계도 끝났다. 단 이 말이 맞으려면 두 가지가 더 필요하다 (11 재검토 1·2번):
  ① 비동기 스케줄링은 다음 GPU 단계를 미리 던져 두므로 **항상 끈다** (`--no-async-scheduling`을 인자 맨 끝에 붙여
     줄임말·밑줄 표기로 켜도 마지막 인자가 이기게 하고, 켠 뒤 설정값으로 한 번 더 확인).
  ② 글자 처리(토큰화·대화 형식·결과 풀기)는 렌더러 스레드에서 돌아 취소해도 멈추지 않는다 →
     스레드 수만큼 빈 작업을 넣어 **전부 동시에 돌기 시작하면** 그 앞 작업은 다 끝난 것으로 본다(대기열은 들어온 순서).
     vLLM이 멈춘 스레드를 버리고 스레드 묶음을 갈아 끼웠으면 버려진 스레드를 확인할 수 없으므로 False.
  셋 다 기한(confirm_s) 안에 확인돼야 stopped=True.
- 포트 (원칙 8 "들어오는 포트가 없다", D46): 엔진 코어 안의 torch 분산 통신(gloo)이 GPU 한 장이어도 대기 포트를 연다.
  vLLM을 고치지 않고 `GLOO_SOCKET_IFNAME=lo`를 넣어 그 포트를 루프백(127.0.0.1)에만 묶는다 — 바깥에서 들어올 수 없다.
- 엔진 코어는 손자 프로세스다. 자식이 죽어도 손자까지 끝내는 건 launcher의 프로세스 그룹이 맡는다 (D43).
- 응답은 표준 결과로 바꿔 돌려준다 (D55). 오류는 코드만, vLLM 오류 문구는 버린다 (원칙 17).
"""
from __future__ import annotations

import asyncio
import contextlib
import os
import threading
import types
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from ai_worker.exceptions import BackendError, BackendUnavailable, BadRequest, InferenceTimeout, ModelNotServed
from ai_worker.inference.llm import chat_format
from ai_worker.schemas.internal import LlmResponse

PINNED_VERSION = "0.34.0"

# 명시 인자와 겹치는 키 + vLLM 내부 연결·요청 식별용 키 (요청이 다른 요청·분산 연결에 닿지 않게)
RESERVED_OPTIONS = frozenset({"model", "messages", "stream", "stream_options",
                              "request_id", "kv_transfer_params", "ec_transfer_params"})
# 프롬프트·출력을 로그로 남기는 인자는 설정으로도 못 켠다 (원칙 17)
FORBIDDEN_ENGINE_ARGS = frozenset({"--enable-log-requests", "--enable-log-outputs", "--enable-log-deltas"})
# 미디어를 안 받을 때 거절하는 옵션 칸
MEDIA_OPTIONS = frozenset({"mm_payload", "media_io_kwargs", "mm_processor_kwargs", "return_mm_kwargs"})
_NO_MEDIA_DOMAIN = "media.invalid"  # .invalid는 절대 존재하지 않는 도메인 (RFC 2606)
# 항상 맨 끝에 붙는 인자 (argparse는 마지막 값이 이긴다): 중단 확인이 맞으려면 GPU 단계를 미리 던져 두지 않아야 한다 (D45)
_FORCED_TAIL_ARGS = ("--no-async-scheduling",)
# 엔진 코어가 물려받는 환경: gloo 대기 포트를 루프백에만 (D46)
_FORCED_ENV = {"GLOO_SOCKET_IFNAME": "lo"}


class VllmBackend:
    def __init__(self, *, model: str, served_name: str, engine_args: Sequence[str] = (),
                 allow_media: bool = False, confirm_s: float = 5.0, extra_body: Mapping[str, Any] | None = None,
                 features: Collection[str] | None = None) -> None:
        if not model or not served_name:
            raise ValueError("model and served_name are required")
        if not all(isinstance(a, str) for a in engine_args):
            raise ValueError("engine_args must be strings")
        if FORBIDDEN_ENGINE_ARGS & {a.split("=", 1)[0] for a in engine_args}:
            raise ValueError("logging_args_forbidden")
        self._argv = ["--model", model, "--served-model-name", served_name, *engine_args]
        if not any(a.split("=", 1)[0] == "--allowed-media-domains" for a in engine_args):
            self._argv += ["--allowed-media-domains", _NO_MEDIA_DOMAIN]
        self._argv += _FORCED_TAIL_ARGS
        self._allow_media = allow_media is True
        self._extra = chat_format.check_extra_body(extra_body)
        if MEDIA_OPTIONS & self._extra.keys():
            raise ValueError("bad_extra_body")
        self._features = chat_format.check_features(features)
        # 취소 = abort 처리 확인, 프로세스 종료 = 그룹째 종료 (D42·D43). 미디어를 받으면 디코딩 스레드가 남을 수 있어 보장 없음
        self.cancel_stops_work = not self._allow_media
        self._confirm_s = confirm_s
        self._stack: contextlib.AsyncExitStack | None = None
        self._engine: Any = None
        self._render_pool: Any = None  # 렌더러의 스레드 묶음 겉 객체 (vLLM _SwappableExecutor)
        self._render_inner: Any = None  # load 때의 실제 스레드 묶음. 바뀌었으면 vLLM이 멈춘 스레드를 버린 것
        self._render_workers = 0
        self._chat: Any = None
        self._request_type: Any = None
        self._response_type: Any = None
        self._error_type: Any = None

    async def load(self) -> None:
        import vllm
        if vllm.__version__ != PINNED_VERSION:
            raise RuntimeError("vllm_version_mismatch")
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.entrypoints.common.cli_args import make_arg_parser, validate_parsed_serve_args
        from vllm.entrypoints.launchers.api_server.app_state import init_app_state
        from vllm.entrypoints.launchers.api_server.entry import build_async_engine_client_from_engine_args
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest, ChatCompletionResponse
        from vllm.entrypoints.serve.engine.protocol import ErrorResponse
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        try:
            args = make_arg_parser(FlexibleArgumentParser()).parse_args(self._argv)
            validate_parsed_serve_args(args)
        except (SystemExit, TypeError):  # argparse는 잘못된 인자에 exit를, vLLM 인자 검사는 TypeError를 낸다
            raise ValueError("bad_engine_args") from None
        # 로그 금지는 '읽은 뒤의 값'으로 검사한다: argparse는 줄임말(--enable-log-req)·밑줄 표기도 받는다 (Codex 11 재검토2)
        if args.enable_log_requests or args.enable_log_outputs:
            raise ValueError("logging_args_forbidden")
        args.enable_log_deltas = False  # 기본값이 켜짐. 출력 조각을 로그로 남기는 길이라 항상 끈다
        os.environ.update(_FORCED_ENV)  # 엔진 코어(손자)를 띄우기 전에: 손자가 이 환경을 물려받는다
        stack = contextlib.AsyncExitStack()
        try:
            engine = await stack.enter_async_context(
                build_async_engine_client_from_engine_args(AsyncEngineArgs.from_cli_args(args)))
            if engine.vllm_config.scheduler_config.async_scheduling is not False:
                raise RuntimeError("async_scheduling_on")
            if engine.vllm_config.max_concurrent_batches != 1:
                # 파이프라인 병렬(GPU 여러 장)은 GPU 단계를 여러 개 동시에 걸어 둔다 → is_sleeping 답이 '멈춤' 근거가 안 된다
                self.cancel_stops_work = False  # (Codex 11 재검토2) ready 전에 정해져 부모가 안다
            pool, workers = _render_pool_of(engine)
            state = types.SimpleNamespace()  # 서버 app.state 자리. 서버(FastAPI)는 만들지 않는다
            await init_app_state(engine, state, args, await engine.get_supported_tasks())
            if getattr(state, "openai_serving_chat", None) is None:
                raise RuntimeError("model_cannot_generate")
        except BaseException:
            await stack.aclose()
            raise
        self._stack = stack
        self._engine = engine
        self._render_pool, self._render_inner, self._render_workers = pool, pool._inner, workers
        self._chat = state.openai_serving_chat
        self._request_type, self._response_type, self._error_type = (
            ChatCompletionRequest, ChatCompletionResponse, ErrorResponse)

    async def close(self) -> None:
        stack, self._stack = self._stack, None
        if stack is not None:
            await stack.aclose()

    async def generate(
        self,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        options: Mapping[str, Any],
        *,
        budget_s: float,
        tools: Sequence[Mapping[str, Any]] = (),
        schema: Mapping[str, Any] | None = None,
    ) -> LlmResponse:
        if budget_s <= 0:
            raise InferenceTimeout(stopped=True)  # 시작하지 않았다
        if self._chat is None:
            raise BackendUnavailable("not_loaded")
        if RESERVED_OPTIONS & options.keys():
            raise BackendError("reserved_option")
        chat_format.require(self._features, tools, schema)
        if not self._allow_media and (MEDIA_OPTIONS & options.keys() or not all(map(_text_only, messages))):
            raise BadRequest("media_not_allowed")
        try:
            request = self._request_type(**chat_format.openai_body(messages, options, self._extra, tools, schema), model=model)
        except (ValueError, TypeError):  # pydantic ValidationError는 ValueError 하위
            raise BadRequest("bad_options") from None
        try:
            result = await asyncio.wait_for(self._chat.create_chat_completion(request, None), timeout=budget_s)
        except TimeoutError:
            raise InferenceTimeout(stopped=await self._confirm_stopped()) from None
        except asyncio.CancelledError:  # 부모의 cancel: 안쪽 작업은 이미 취소됨(abort 보냄) → 처리됐는지 확인해서 알린다
            raise InferenceTimeout(stopped=await self._confirm_stopped()) from None
        if isinstance(result, self._error_type):
            code = result.error.code
            if code == 404:
                raise ModelNotServed("vllm_404")
            if code == 400:
                raise BadRequest("vllm_400")
            raise BackendError(f"vllm_{code}")
        if not isinstance(result, self._response_type):  # 스트림 등 (stream은 예약 키라 오면 안 됨)
            raise BackendError("unexpected_result")
        return chat_format.from_openai(result.model_dump(mode="json"), messages, schema is not None)

    async def _confirm_stopped(self) -> bool:
        """엔진 코어(ABORT 처리)와 렌더러 스레드(글자 처리)가 둘 다 멈췄는지, 합쳐서 confirm_s 안에 확인한다 (D45)."""
        if not self.cancel_stops_work:
            return False
        deadline = asyncio.get_running_loop().time() + self._confirm_s
        try:
            # ABORT 뒤에 같은 통로로 보낸 유틸리티 호출의 답이 오면 ABORT가 처리된 것 (엔진 코어는 입력을 순서대로 처리)
            await asyncio.wait_for(self._engine.is_sleeping(), timeout=self._confirm_s)
        except Exception:  # 엔진이 죽었거나 기한 안에 답이 없음: 확인 못 함
            return False
        return await self._render_idle(max(0.0, deadline - asyncio.get_running_loop().time()))

    async def _render_idle(self, timeout: float) -> bool:
        """렌더러 스레드가 모두 비었는가: 스레드 수만큼 빈 작업을 넣고 전부 동시에 돌기 시작하는지 본다.
        대기열은 들어온 순서라, 모든 스레드가 빈 작업을 잡았다 = 그 앞에 넣은 작업(취소된 요청의 글자 처리)은 다 끝났다."""
        pool, workers = self._render_pool, self._render_workers
        if pool is None or workers < 1 or timeout <= 0:
            return False
        if pool._inner is not self._render_inner:  # vLLM이 멈춘 스레드를 버리고 묶음을 바꿨다: 버려진 스레드는 확인할 수 없다
            return False
        barrier = threading.Barrier(workers)

        def meet() -> None:
            barrier.wait(timeout)  # 기한 안에 다 못 모이면 BrokenBarrierError → 확인 못 함

        try:
            futures = [asyncio.wrap_future(pool.submit(meet)) for _ in range(workers)]
        except RuntimeError:  # 묶음이 이미 닫힘
            return False
        done, pending = await asyncio.wait(futures, timeout=timeout)
        if pending:
            barrier.abort()  # 남은 빈 작업이 스레드를 잡고 있지 않게
            for f in pending:
                f.cancel()
            return False
        return all(f.exception() is None for f in done) and pool._inner is self._render_inner


def _render_pool_of(engine: Any) -> tuple[Any, int]:
    """대화 처리 경로(OnlineRenderer·OnlineDerenderer)가 쓰는 렌더러 스레드 묶음과 스레드 수.
    vLLM 내부 이름이라 버전 고정(D44)에 묶인다 — 모양이 다르면 엔진을 못 쓴다 (중단 확인을 거짓으로 할 수 없으니)."""
    renderer = getattr(engine, "renderer", None)
    pool = getattr(renderer, "_executor", None)
    workers = getattr(getattr(engine.vllm_config, "model_config", None), "renderer_num_workers", None)
    if pool is None or not hasattr(pool, "_inner") or not hasattr(pool, "submit") or not isinstance(workers, int):
        raise RuntimeError("render_pool_unknown")
    return pool, workers


def _text_only(message: Mapping[str, Any]) -> bool:
    content = message.get("content")
    if content is None or isinstance(content, str):
        return True
    return isinstance(content, list) and all(isinstance(p, dict) and p.get("type") == "text" for p in content)
