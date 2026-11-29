"""Jeff 백엔드: 원본 Jeff + 학습 어댑터를 자식 프로세스 안에서 올려 선택지별 확률 반환. (4단계)

**자체 추론** (원문 17·33행 "제프도 개념은 같다"): jeff-serve 같은 서버·포트 없이 Jeff 라이브러리를 프로세스 안에서 직접 부른다.
- 설정(node.yaml): `base`(원본 체크포인트 폴더), `adapter`(학습한 어댑터 폴더, 생략하면 원본만).
- 어댑터는 원본 위에 **얹는다**(jeff-serve의 shared 방식, D48). 평가 때와 같은 확률이 나오고, 나중에 어댑터를
  여럿(분류·라우터) 올려도 원본은 한 번만 올린다. 어댑터 고르기(use)와 계산은 같은 계산 스레드에서 한 묶음으로
  하므로 다른 요청이 끼어들어 다른 어댑터로 계산될 틈이 없다. 실측(RTX 3070): 한 건 약 46ms, 합치기는 37ms.
- 요청: 입력(state)·선택지·지시문을 Jeff 질문 하나로 만들어 확률만 돌려준다 (D38). 고르기·문턱은 AI 서버 (원문 41).
  선택지 문장·지시문은 요청에서 온다. 워커는 프롬프트를 들고 있지 않다 (D1).
- 옵션: `orders`(1 또는 2)만. 2면 선택지 순서를 뒤집어 한 번 더 계산해 평균 (Jeff 기능, 비용 2배). 그 밖의 키는 BACKEND_ERROR.
- 중단: 계산은 전용 스레드 하나에서 한다(한 번에 하나). 기한이 지나면 그 스레드가 끝날 때까지 확인 시간(confirm_s)만큼
  기다리고, 끝났으면 stopped=True — 그 뒤로 GPU에서 도는 일이 없다. 확인 시간 안에 안 끝나면 False (D42·D45와 같은 원칙).
- 금융 데이터: 입력·선택지를 예외·로그에 싣지 않는다 (원칙 17). Jeff 라이브러리 오류 문구도 버린다.
- Jeff 라이브러리는 git 커밋 고정(DESIGN 5절). 엔진 환경에만 깐다 (torch·transformers와 함께).
"""
from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ai_worker.exceptions import BackendError, BackendUnavailable, BadRequest, EngineOutOfMemory, InferenceTimeout
from ai_worker.schemas.internal import Choice, JeffScore

MAX_TOKENS = 8192  # Jeff가 학습한 최대 입력 길이 (jeff.server.TRAINED_MAX_TOKENS). 넘으면 자르지 않고 BAD_REQUEST
ALLOWED_OPTIONS = frozenset({"orders"})


class JeffLocal:
    cancel_stops_work = True  # 계산 스레드가 끝난 것을 확인한 뒤에만 stopped=True (위 '중단')

    def __init__(self, *, base: str, adapter: str | None = None, confirm_s: float = 5.0) -> None:
        if not base:
            raise ValueError("base is required")
        self._base = base
        self._adapter = adapter or None
        self._confirm_s = confirm_s
        self._model: Any = None
        self._adapters: Any = None  # jeff.lora.AdapterSet (어댑터가 있을 때)
        self._active: str | None = None
        self._max_options = 0
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="jeff")  # 한 번에 하나 (GPU 하나, 모델 하나)
        self._busy: Future[Any] | None = None
        self._lock = threading.Lock()

    async def load(self) -> None:
        await asyncio.get_running_loop().run_in_executor(self._pool, self._load_sync)

    def _load_sync(self) -> None:
        from jeff.models import device_from_environment, load_decision_model

        model = load_decision_model(checkpoint=self._base, device=device_from_environment())
        model.eval()
        config_dir = Path(self._base)
        if self._adapter:
            from jeff.lora import AdapterSet

            folder = Path(self._adapter)
            adapters = AdapterSet(model, self._base, precision="model")  # jeff-serve 기본과 같은 정밀도
            name = "fintris-adapter"  # 엔진 안에서만 쓰는 이름. 요청은 노드에 등록된 모델 이름으로 부른다
            adapters.add_adapter(name, folder)
            adapters.use(name)
            self._adapters, self._active = adapters, name
            config_dir = folder
        self._max_options = _max_options(config_dir)
        self._model = model

    async def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    async def score(
        self,
        model: str,
        input: Mapping[str, Any],
        choices: Sequence[Choice],
        instructions: str | None,
        options: Mapping[str, Any],
        *,
        budget_s: float,
    ) -> JeffScore:
        if budget_s <= 0:
            raise InferenceTimeout(stopped=True)  # 시작하지 않았다
        if self._model is None:
            raise BackendUnavailable("not_loaded")
        if not ALLOWED_OPTIONS.issuperset(options):
            raise BackendError("unknown_option")
        orders = options.get("orders", 1)
        if type(orders) is not int or orders not in (1, 2):
            raise BackendError("bad_orders")
        if not choices or len(choices) > self._max_options:
            raise BadRequest("too_many_choices")
        question: dict[str, Any] = {"type": "choice", "criteria": {c.id: c.text for c in choices}}
        if instructions:
            question["instructions"] = instructions
        row = {"state": dict(input), "question": question, "images": []}

        loop = asyncio.get_running_loop()
        work = loop.run_in_executor(self._pool, self._score_sync, row, orders)
        try:
            values = await asyncio.wait_for(asyncio.shield(work), timeout=budget_s)
        except TimeoutError:
            raise InferenceTimeout(stopped=await self._finished(work)) from None
        except asyncio.CancelledError:  # 부모의 cancel: 계산이 끝났는지 확인해서 알린다
            raise InferenceTimeout(stopped=await self._finished(work)) from None
        return JeffScore({c.id: float(v) for c, v in zip(choices, values, strict=True)})

    async def _finished(self, work: asyncio.Future[Any]) -> bool:
        """시간 초과 뒤: 계산 스레드가 confirm_s 안에 끝나면 True (그 뒤로 GPU에서 도는 일 없음).
        확인하는 동안 취소가 또 와도 확인은 끝까지 한다(최대 confirm_s) — 자식 안의 기한 초과와 부모의 취소가
        거의 동시에 오는 것은 정상 흐름이다. 그리고 실제로 끝났는지만 답한다 (13-B1: 멈추지 않았는데 True는 안 됨)."""
        if not work.done():
            waiter = asyncio.ensure_future(asyncio.wait({work}, timeout=self._confirm_s))
            while not waiter.done():
                try:
                    await asyncio.shield(waiter)
                except asyncio.CancelledError:
                    continue  # confirm_s로 묶여 있어 무한히 버티지 않는다
        if not work.done():
            work.add_done_callback(_consume)
            return False
        _consume(work)
        return True

    def _score_sync(self, row: dict[str, Any], orders: int) -> list[float]:
        import torch

        try:
            if self._adapters is not None:
                self._adapters.use(self._active)  # 고르기와 계산을 같은 스레드에서 한 묶음으로 (섞임 방지)
            values = self._distribution([row])[0]
            if orders == 2:
                from jeff.orders import average_orders, reverse_row

                reversed_values = self._distribution([reverse_row(row)])
                values = average_orders([row["question"]], [values], reversed_values)[0]
            return values
        except torch.cuda.OutOfMemoryError:
            raise EngineOutOfMemory("oom") from None
        except ValueError:  # 입력이 학습 길이를 넘음 등 (Jeff는 자르지 않고 거절한다)
            raise BadRequest("jeff_rejected") from None
        except Exception:
            raise BackendError("jeff_failed") from None

    def _distribution(self, rows: list[dict[str, Any]]) -> list[list[float]]:
        """jeff.server.distributions와 같은 계산: 체크포인트 온도를 적용한 선택지별 확률."""
        import torch

        model = self._model
        with torch.inference_mode():
            batch = model.prepare(rows, max_length=MAX_TOKENS)
            probabilities = (model(batch) / model.temperature).softmax(-1).cpu().tolist()
        return [values[:count] for values, count in zip(probabilities, batch.counts, strict=True)]


def _consume(work: asyncio.Future[Any]) -> None:
    """버리는 결과의 예외를 꺼내 '꺼내지 않은 예외' 경고를 막는다."""
    if not work.cancelled():
        work.exception()


def _max_options(folder: Path) -> int:
    """학습한 선택지 수 상한 (decision_config.json). jeff.server처럼 필수다: 못 읽으면 load 실패 (13-B2).
    상한 밖 선택지는 학습한 적 없는 답 코드라 확률을 믿을 수 없다."""
    config = json.loads((folder / "decision_config.json").read_text(encoding="utf-8"))
    value = config.get("max_options")
    if not isinstance(value, int) or isinstance(value, bool) or value < 2:
        raise ValueError("max_options_missing")
    return value
