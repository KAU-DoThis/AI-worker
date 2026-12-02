"""vllm_backend: vLLM 없이 가짜 부품으로 요청 범위·중단 확인을 본다 (11 리뷰 1·4번). 진짜 GPU 시험은 integration."""
import asyncio
import threading
import types
from concurrent.futures import ThreadPoolExecutor

import pytest

from ai_worker.exceptions import BackendError, BadRequest, InferenceTimeout, UnsupportedFeature
from ai_worker.host.launcher import _group_running
from ai_worker.inference.llm.vllm_backend import VllmBackend, _render_pool_of


class Request(dict):
    def __init__(self, **kw):
        super().__init__(kw)


class Response:
    def __init__(self, body):
        self.body = body

    def model_dump(self, mode):
        return self.body


class Error:
    pass


class Chat:
    def __init__(self, delay=0.0):
        self.delay = delay
        self.seen = []

    async def create_chat_completion(self, request, raw):
        self.seen.append(request)
        await asyncio.sleep(self.delay)
        return Response({"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]})


class Engine:
    def __init__(self, answers=True):
        self.answers = answers
        self.barriers = 0

    async def is_sleeping(self):
        self.barriers += 1
        if not self.answers:
            await asyncio.sleep(3600)
        return False


class RenderPool:
    """vLLM _SwappableExecutor 모양: 겉 객체는 그대로, 안쪽 묶음(_inner)만 바뀔 수 있다."""
    def __init__(self, workers):
        self.workers = workers
        self._inner = ThreadPoolExecutor(max_workers=workers)

    def submit(self, fn, *a, **kw):
        return self._inner.submit(fn, *a, **kw)

    def replace_inner(self):
        self._inner.shutdown(wait=False)
        self._inner = ThreadPoolExecutor(max_workers=self.workers)


def backend(chat=None, engine=None, pool=None, **kw):
    b = VllmBackend(model="/m", served_name="q", confirm_s=0.2, **kw)
    b._chat, b._engine = chat or Chat(), engine or Engine()
    pool = pool or RenderPool(2)
    b._render_pool, b._render_inner, b._render_workers = pool, pool._inner, pool.workers
    b._request_type, b._response_type, b._error_type = Request, Response, Error
    return b


def gen(b, messages, options=None, budget=5.0):
    return asyncio.run(b.generate("q", messages, options or {}, budget_s=budget))


TEXT = [{"role": "user", "content": "hi"}]


def test_text_and_text_parts_pass_through():
    b = backend()
    out = gen(b, [{"role": "user", "content": [{"type": "text", "text": "hi"}]},
                  {"role": "assistant", "content": None, "tool_calls": []}])
    assert out.response["content"] == "ok" and out.response["finish_reason"] == "stop"


@pytest.mark.parametrize("messages, options", [
    ([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}], {}),
    ([{"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}], {}),
    ([{"role": "user", "content": {"type": "text"}}], {}),
    (TEXT, {"mm_processor_kwargs": {}}),
    (TEXT, {"media_io_kwargs": {}}),
], ids=["data-url-image", "audio", "content-not-list", "mm-kwargs", "media-io"])
def test_media_is_rejected_by_default(messages, options):
    b = backend()
    with pytest.raises(BadRequest):
        gen(b, messages, options)
    assert b._chat.seen == []                 # vLLM까지 가지 않음


def test_media_allowed_only_by_setting_and_then_no_stop_guarantee():
    b = backend(allow_media=True)
    assert b.cancel_stops_work is False       # 디코딩 스레드는 취소로 안 멈춘다
    gen(b, [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,x"}}]}])
    assert backend().cancel_stops_work is True


def test_extra_body_and_schema_reach_vllm():
    b = backend(extra_body={"chat_template_kwargs": {"enable_thinking": False}}, features=["json_schema"])
    seen = []

    async def create(request, raw):
        seen.append(request)
        return Response({"choices": [{"message": {"content": '{"a": 1}'}, "finish_reason": "stop"}]})
    b._chat.create_chat_completion = create
    out = asyncio.run(b.generate("q", TEXT, {"max_tokens": 8}, budget_s=5, schema={"type": "object"}))
    assert out.response["structured_output"] == {"a": 1}
    assert seen[0]["chat_template_kwargs"] == {"enable_thinking": False} and seen[0]["max_tokens"] == 8
    assert seen[0]["response_format"]["json_schema"]["schema"] == {"type": "object"} and seen[0]["model"] == "q"
    with pytest.raises(UnsupportedFeature):
        asyncio.run(b.generate("q", TEXT, {}, budget_s=5, tools=[{"name": "x"}]))


@pytest.mark.parametrize("extra", [{"mm_processor_kwargs": {}}, {"stream": True}, {"request_id": "x"}])
def test_extra_body_cannot_open_media_or_reserved(extra):
    with pytest.raises(ValueError):
        VllmBackend(model="/m", served_name="q", extra_body=extra)


@pytest.mark.parametrize("key", ["model", "messages", "stream", "request_id", "kv_transfer_params"])
def test_reserved_options(key):
    with pytest.raises(BackendError):
        gen(backend(), TEXT, {key: 1})


@pytest.mark.parametrize("answers, expected", [(True, True), (False, False)], ids=["barrier-answers", "no-answer"])
def test_timeout_stopped_only_after_abort_is_confirmed(answers, expected):
    engine = Engine(answers)
    with pytest.raises(InferenceTimeout) as info:
        gen(backend(Chat(delay=10), engine), TEXT, budget=0.1)
    assert info.value.stopped is expected and engine.barriers == 1


def test_parent_cancel_is_answered_with_confirmed_stop():
    """부모 cancel로 작업이 취소돼도 ABORT 처리를 확인한 뒤 TIMEOUT(stopped)로 답한다."""
    async def scenario():
        engine = Engine()
        b = backend(Chat(delay=10), engine)
        task = asyncio.ensure_future(b.generate("q", TEXT, {}, budget_s=30))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(InferenceTimeout) as info:
            await task
        return info.value, engine

    error, engine = asyncio.run(scenario())
    assert error.stopped is True and engine.barriers == 1


def test_media_mode_never_claims_stopped():
    engine = Engine()
    with pytest.raises(InferenceTimeout) as info:
        gen(backend(Chat(delay=10), engine, allow_media=True), TEXT, budget=0.1)
    assert info.value.stopped is False


def test_logging_args_are_forbidden_and_media_domain_is_locked_by_default():
    with pytest.raises(ValueError):
        VllmBackend(model="/m", served_name="q", engine_args=["--enable-log-requests"])
    with pytest.raises(ValueError):
        VllmBackend(model="/m", served_name="q", engine_args=["--enable-log-outputs=true"])
    argv = VllmBackend(model="/m", served_name="q")._argv
    assert argv[argv.index("--allowed-media-domains") + 1] == "media.invalid"


@pytest.mark.parametrize("extra", [[], ["--async-scheduling"], ["--async_scheduling"], ["--async-sched"]],
                         ids=["none", "on", "underscore", "abbrev"])
def test_async_scheduling_off_is_always_the_last_arg(extra):
    """argparse는 마지막 값이 이긴다: 설정에서 어떤 표기로 켜도 맨 끝의 --no-async-scheduling이 끈다 (D45)."""
    argv = VllmBackend(model="/m", served_name="q", engine_args=extra)._argv
    assert argv[-1] == "--no-async-scheduling"


def _hold(pool, n):
    """렌더러 스레드 n개를 잡아 둔다 = 취소된 요청의 글자 처리가 아직 도는 상태."""
    release, started = threading.Event(), threading.Barrier(n + 1)

    def busy():
        started.wait(5)
        release.wait(5)
    for _ in range(n):
        pool.submit(busy)
    started.wait(5)
    return release


@pytest.mark.parametrize("held", [1, 2], ids=["one-thread-busy", "all-busy"])
def test_timeout_not_stopped_while_render_thread_still_runs(held):
    pool = RenderPool(2)
    release = _hold(pool, held)
    try:
        with pytest.raises(InferenceTimeout) as info:
            gen(backend(Chat(delay=10), pool=pool), TEXT, budget=0.1)
        assert info.value.stopped is False
    finally:
        release.set()


def test_timeout_stopped_once_render_threads_finish():
    """글자 처리가 확인 기한 안에 끝나면 멈춤으로 본다."""
    pool = RenderPool(2)
    release = _hold(pool, 2)
    threading.Timer(0.05, release.set).start()
    with pytest.raises(InferenceTimeout) as info:
        gen(backend(Chat(delay=10), pool=pool), TEXT, budget=0.1)
    assert info.value.stopped is True


def test_timeout_not_stopped_after_vllm_swapped_render_pool():
    """vLLM이 멈춘 스레드를 버리고 묶음을 바꿨으면 버려진 스레드를 확인할 수 없다."""
    pool = RenderPool(1)
    b = backend(Chat(delay=10), pool=pool)
    pool.replace_inner()
    with pytest.raises(InferenceTimeout) as info:
        gen(b, TEXT, budget=0.1)
    assert info.value.stopped is False


def test_render_check_leaves_threads_free_after_failure():
    """확인에 실패해도 빈 작업이 스레드를 계속 잡고 있지 않는다 (다음 요청이 막히지 않게)."""
    pool = RenderPool(2)
    release = _hold(pool, 1)
    with pytest.raises(InferenceTimeout):
        gen(backend(Chat(delay=10), pool=pool), TEXT, budget=0.1)
    release.set()
    assert pool.submit(lambda: 7).result(timeout=1) == 7


def test_render_pool_of_requires_known_shape():
    good = types.SimpleNamespace(renderer=types.SimpleNamespace(_executor=RenderPool(1)),
                                 vllm_config=types.SimpleNamespace(model_config=types.SimpleNamespace(renderer_num_workers=1)))
    assert _render_pool_of(good)[1] == 1
    bad = types.SimpleNamespace(renderer=None, vllm_config=good.vllm_config)
    with pytest.raises(RuntimeError):
        _render_pool_of(bad)


def _proc(tmp_path, entries):
    for pid, (state, pgrp) in entries.items():
        d = tmp_path / str(pid)
        d.mkdir()
        (d / "stat").write_text(f"{pid} (VLLM::Engine Core) x) {state} 1 {pgrp} {pgrp} 0 0")
    (tmp_path / "self").mkdir()
    return tmp_path


def test_group_running_ignores_zombies_and_other_groups(tmp_path):
    """좀비는 끝난 것으로 본다 (init 없는 컨테이너에서 영원히 남을 수 있음, 11 리뷰 3번). 이름에 괄호·공백이 있어도."""
    proc = _proc(tmp_path, {100: ("Z", 100), 101: ("S", 200)})
    assert _group_running(100, proc) is False
    (proc / "102").mkdir()
    (proc / "102" / "stat").write_text("102 (python) R 1 100 100 0 0")
    assert _group_running(100, proc) is True


def test_group_running_unreadable_entry_is_not_exited(tmp_path, monkeypatch):
    """사라진 것만 끝난 것. 권한 오류 등으로 못 읽으면 종료 미확인 (11 재검토 3번)."""
    from pathlib import Path
    proc = _proc(tmp_path, {100: ("Z", 100)})
    real = Path.read_text

    def read_text(self, *a, **kw):
        if self.parent.name == "100":
            raise PermissionError
        return real(self, *a, **kw)

    monkeypatch.setattr(Path, "read_text", read_text)
    assert _group_running(100, proc) is True
    monkeypatch.setattr(Path, "iterdir", lambda self: (_ for _ in ()).throw(PermissionError()))
    assert _group_running(100, proc) is True
