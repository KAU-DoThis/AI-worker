"""SHS Cluster 백엔드: 노션 API 명세서의 예시 응답으로 만든 가짜 클러스터(httpx.MockTransport). 네트워크 없음.

실제 클러스터(cluster.shs)는 승현 쪽 내부 주소라 실제 시험은 승현 노드에서 한다.
"""
import asyncio
import json

import pytest

httpx = pytest.importorskip("httpx")

from ai_worker.contracts.inference import LlmEngine  # noqa: E402
from ai_worker.exceptions import BackendError, BackendUnavailable, InferenceTimeout, UnsupportedFeature  # noqa: E402
from ai_worker.inference.llm.shs_cluster_backend import ShsClusterBackend  # noqa: E402
from tests.unit.llm_helpers import MESSAGES, SECRET, assert_clean  # noqa: E402
from tests.unit.test_llm_backends import Chunks  # noqa: E402
from tests.unit.test_contracts_with_fakes import conforms  # noqa: E402

BASE = "http://cluster.test"
OPTIONS = {"temperature": 0.3, "max_tokens": 512, "top_p": 0.9}


def completed(text, task_id=109, fmt="text"):
    return {"id": task_id, "status": "completed", "result_json": {
        "task_type": "llm_generate", "backend": "ollama", "model": "gemma4:e4b", "format": fmt,
        "elapsed_seconds": 2.41, "response": text}}


class Cluster:
    """POST /api/tasks 는 created를, GET /api/tasks/{id} 는 states를 차례로 돌려준다."""

    def __init__(self, states, created=None, post_status=200):
        self.states = list(states)
        self.created = created if created is not None else {"id": 109, "status": "pending"}
        self.post_status = post_status
        self.posts: list[dict] = []
        self.gets: list[str] = []

    async def __call__(self, request):
        if request.method == "POST":
            assert str(request.url) == f"{BASE}/api/tasks"
            self.posts.append(json.loads(request.content))
            return _reply(self.post_status, self.created)
        self.gets.append(str(request.url))
        state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        return _reply(200, state)


def _reply(status, body):
    return httpx.Response(status, stream=Chunks(json.dumps(body).encode()))


def backend(cluster, **kw):
    kw.setdefault("poll_interval_s", 0.01)
    return ShsClusterBackend(base_url=BASE + "/", transport=httpx.MockTransport(cluster), **kw)


def run(coro):
    return asyncio.run(coro)


def test_conforms_to_llm_engine():
    assert conforms(backend(Cluster([completed("x")])), LlmEngine)


def test_text_generation_registers_then_polls_until_completed():
    cluster = Cluster([{"id": 109, "status": "running", "result_json": None}, completed("배달 음식부터 줄여 봐요.")])
    messages = [{"role": "system", "content": "너는 금융 도우미야."}, {"role": "user", "content": SECRET}]
    out = run(backend(cluster, extra={"keep_alive": "5m"}).generate("gemma4:e4b", messages, OPTIONS, budget_s=5))
    assert out.response == {"content": "배달 음식부터 줄여 봐요.", "tool_calls": [], "finish_reason": "stop",
                            "structured_output": None}
    assert cluster.posts == [{"task_type": "llm_generate", "payload": {
        "keep_alive": "5m", "model": "gemma4:e4b", "system": "너는 금융 도우미야.", "prompt": SECRET,
        "format": "text", "temperature": 0.3, "top_p": 0.9, "max_tokens": 512}}]
    assert cluster.gets == [f"{BASE}/api/tasks/109"] * 2


def test_user_only_message_has_no_system_field():
    cluster = Cluster([completed("ok")])
    run(backend(cluster).generate("m", MESSAGES, OPTIONS, budget_s=5))
    assert "system" not in cluster.posts[0]["payload"]


def test_completed_in_registration_reply_needs_no_poll():
    cluster = Cluster([completed("unused")], created=completed("바로 끝남"))
    out = run(backend(cluster).generate("m", MESSAGES, OPTIONS, budget_s=5))
    assert out.response["content"] == "바로 끝남" and cluster.gets == []


@pytest.mark.parametrize("messages", [
    [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}],
    [{"role": "system", "content": "a"}, {"role": "system", "content": "b"}, {"role": "user", "content": "c"}],
    [{"role": "system", "content": "a"}],
    [{"role": "user", "content": "a"}, {"role": "assistant", "content": None,
                                        "tool_calls": [{"id": "t1", "name": "x", "arguments": {}}]},
     {"role": "tool", "tool_call_id": "t1", "content": "r"}],
])
def test_conversation_is_not_flattened(messages):
    cluster = Cluster([completed("x")])
    with pytest.raises(UnsupportedFeature):
        run(backend(cluster).generate("m", messages, OPTIONS, budget_s=5))
    assert cluster.posts == []


def test_tools_are_unsupported_and_cannot_be_enabled():
    tools = [{"name": "get_blocks", "description": "d", "parameters": {"type": "object"}}]
    with pytest.raises(UnsupportedFeature):
        run(backend(Cluster([completed("x")])).generate("m", MESSAGES, OPTIONS, budget_s=5, tools=tools))
    with pytest.raises(ValueError):
        backend(Cluster([completed("x")]), features=["tools"])


SCHEMA = {"type": "object", "properties": {"category": {"type": "string"}}}


def test_schema_is_unsupported_unless_node_enables_it():
    cluster = Cluster([completed('{"category": "CAFE"}')])
    with pytest.raises(UnsupportedFeature):
        run(backend(cluster).generate("m", MESSAGES, OPTIONS, budget_s=5, schema=SCHEMA))
    assert cluster.posts == []


def test_enabled_schema_sends_json_format_and_parses_the_string():
    cluster = Cluster([completed('{"category":"DELIVERY_DINING","reason":"배달"}', fmt="json")])
    out = run(backend(cluster, features=["json_schema"]).generate("m", MESSAGES, OPTIONS, budget_s=5, schema=SCHEMA))
    assert cluster.posts[0]["payload"]["format"] == "json"
    assert out.response == {"content": None, "tool_calls": [], "finish_reason": "stop",
                            "structured_output": {"category": "DELIVERY_DINING", "reason": "배달"}}


def test_enabled_schema_with_non_json_text_fails():
    cluster = Cluster([completed("카테고리는 카페입니다")])
    with pytest.raises(BackendError) as info:
        run(backend(cluster, features=["json_schema"]).generate("m", MESSAGES, OPTIONS, budget_s=5, schema=SCHEMA))
    assert str(info.value) == "bad_output"


@pytest.mark.parametrize("status", ["failed", "error", "cancelled", "canceled"])
def test_failed_task_is_backend_error(status):
    with pytest.raises(BackendError) as info:
        run(backend(Cluster([{"id": 109, "status": status}])).generate("m", MESSAGES, OPTIONS, budget_s=5))
    assert str(info.value) == "task_failed"
    assert_clean(info.value)


@pytest.mark.parametrize("state", [
    {"id": 109, "status": "mystery"},
    {"id": 109, "status": "completed", "result_json": None},
    {"id": 109, "status": "completed", "result_json": {"response": 3}},
    {"id": 999, "status": "running"},
    {"status": "completed", "result_json": {"response": "다른 요청의 결과"}},  # 번호 없음 (Codex 22)
    {"id": "109", "status": "completed", "result_json": {"response": "x"}},    # 번호 종류가 다름
    {"id": None, "status": "completed", "result_json": {"response": "x"}},
])
def test_unexpected_poll_reply_is_bad_response(state):
    with pytest.raises(BackendError) as info:
        run(backend(Cluster([state])).generate("m", MESSAGES, OPTIONS, budget_s=5))
    assert str(info.value) == "bad_response"


@pytest.mark.parametrize("created", [{"status": "pending"}, {"id": True, "status": "pending"},
                                     {"id": "../admin", "status": "pending"}, {"id": 109}])
def test_bad_registration_reply_is_rejected_before_polling(created):
    cluster = Cluster([completed("x")], created=created)
    with pytest.raises(BackendError):
        run(backend(cluster).generate("m", MESSAGES, OPTIONS, budget_s=5))
    assert cluster.gets == []


def test_string_task_id_is_used_in_poll_url():
    cluster = Cluster([completed("ok", task_id="a1b2")], created={"id": "a1b2", "status": "pending"})
    run(backend(cluster).generate("m", MESSAGES, OPTIONS, budget_s=5))
    assert cluster.gets == [f"{BASE}/api/tasks/a1b2"]


def test_never_finishing_task_times_out_without_claiming_stop():
    cluster = Cluster([{"id": 109, "status": "running"}])
    with pytest.raises(InferenceTimeout) as info:
        run(backend(cluster).generate("m", MESSAGES, OPTIONS, budget_s=0.1))
    assert info.value.stopped is False
    assert_clean(info.value)


def test_no_budget_sends_nothing():
    cluster = Cluster([completed("x")])
    with pytest.raises(InferenceTimeout) as info:
        run(backend(cluster).generate("m", MESSAGES, OPTIONS, budget_s=0))
    assert info.value.stopped is True and cluster.posts == []


@pytest.mark.parametrize("status,error", [(503, BackendUnavailable), (429, BackendUnavailable), (400, BackendError)])
def test_http_errors_on_registration(status, error):
    with pytest.raises(error):
        run(backend(Cluster([completed("x")], post_status=status)).generate("m", MESSAGES, OPTIONS, budget_s=5))


def test_connection_failure_is_unavailable_and_clean():
    async def down(request):
        raise httpx.ConnectError(SECRET)

    with pytest.raises(BackendUnavailable) as info:
        run(ShsClusterBackend(base_url=BASE, transport=httpx.MockTransport(down)).generate(
            "m", MESSAGES, OPTIONS, budget_s=5))
    assert_clean(info.value)


def test_unknown_option_is_rejected():
    with pytest.raises(BackendError):
        run(backend(Cluster([completed("x")])).generate("m", MESSAGES, {"stream": True}, budget_s=5))


@pytest.mark.parametrize("kw", [{"base_url": ""}, {"base_url": BASE, "poll_interval_s": 0},
                                {"base_url": BASE, "poll_interval_s": float("nan")},
                                {"base_url": BASE, "extra": {"model": "x"}},
                                {"base_url": BASE, "features": ["vision"]}])
def test_bad_settings(kw):
    with pytest.raises(ValueError):
        ShsClusterBackend(**kw)


def test_node_config_treats_cluster_as_remote_llm():
    from ai_worker.config.schema import parse

    c = parse({"node": {"id": "n"}, "queues": [{"name": "llm", "task": "llm", "url": "https://sqs/llm", "models": ["big"]}],
               "result_queue": {"url": "https://sqs/result"},
               "models": [{"name": "big", "backend": "llm.shs_cluster", "python": "py", "base_url": BASE,
                           "served_name": "gemma4:e4b", "keep_alive": "5m"}]})
    big = c.model("big")
    assert big.task == "llm" and big.remote
    assert big.settings == {"base_url": BASE, "served_name": "gemma4:e4b", "keep_alive": "5m"}


def test_child_builds_cluster_engine_from_settings():
    from ai_worker.host.child_main import build_engine

    method, engine = build_engine("llm.shs_cluster", {"base_url": BASE, "keep_alive": "5m", "poll_interval_s": 1,
                                                       "features": ["json_schema"]}, "gemma4:e4b")
    assert method == "generate" and isinstance(engine, ShsClusterBackend)
