"""node.yaml 검증과 .env 읽기 (6단계)."""
import copy

import pytest

from ai_worker.config.loader import load, read_env_file
from ai_worker.config.schema import ConfigError, parse

BASE = {
    "node": {"id": "jaehyuk-pc"},
    "queues": [
        {"name": "jeff", "task": "jeff", "url": "https://sqs/jeff", "models": ["jeff-fintris"]},
        {"name": "llm", "task": "llm", "url": "https://sqs/llm", "models": ["qwen-chat"], "max_inflight": 2},
    ],
    "result_queue": {"url": "https://sqs/result"},
    "models": [
        {"name": "jeff-fintris", "backend": "debug.echo_jeff", "python": "py"},
        {"name": "qwen-chat", "backend": "llm.openai", "python": "py", "base_url": "https://remote.example/v1",
         "served_name": "Qwen", "api_key_env": "REMOTE_KEY", "max_concurrency": 3},
    ],
}


def cfg(**changes):
    data = copy.deepcopy(BASE)
    for path, value in changes.items():
        target = data
        *parts, last = path.split("__")
        for part in parts:
            target = target[int(part)] if part.isdigit() else target[part]
        target[last] = value
    return data


def test_parse_ok_and_settings_pass_through():
    c = parse(cfg())
    qwen = c.model("qwen-chat")
    assert qwen.task == "llm" and qwen.max_concurrency == 3
    assert qwen.remote and not c.model("jeff-fintris").remote
    assert qwen.settings == {"base_url": "https://remote.example/v1", "served_name": "Qwen"}  # 키 이름·공통 칸은 빠짐
    assert c.queues[1].max_inflight == 2 and c.visibility_s == 60


@pytest.mark.parametrize("changes, where", [
    ({"modles": []}, "unknown_key"),
    ({"models": "qwen-chat"}, "models"),
    ({"queues": {"name": "llm"}}, "queues"),
    ({"aws": "ap-northeast-2"}, "aws"),
    ({"timing": False}, "timing"),
    ({"timing": []}, "timing"),
    ({"queues__0__models": ["qwen-chat"]}, "wrong_task"),
    ({"queues__0__task": "chat"}, "task"),
    ({"models__0__backend": "jeff.remote"}, "backend"),
    ({"models__1__api_key": "sk-123"}, "api_key"),
    ({"models__1__api_key_env": "bad-name"}, "api_key_env"),
    ({"result_queue__url": "https://sqs/llm"}, "same_as_request_queue"),
    ({"models__0__max_concurrency": 0}, "max_concurrency"),
    ({"node__id": "bad id!"}, "node.id"),
    ({"node__id": "node/1"}, "node.id"),
    ({"models__0__load_timeout_s": float("inf")}, "load_timeout_s"),
    ({"models__0__load_timeout_s": float("nan")}, "load_timeout_s"),
])
def test_parse_rejects(changes, where):
    with pytest.raises(ConfigError) as info:
        parse(cfg(**changes))
    assert where in str(info.value) and "sk-123" not in str(info.value)


def test_queue_may_list_model_this_node_does_not_have():
    assert parse(cfg(queues__0__models=["nope"])).queues[0].models == ("nope",)


@pytest.mark.parametrize("empty", [None, []])
def test_models_and_queues_may_be_empty(empty):
    c = parse({"node": {"id": "n1"}, "models": empty, "queues": empty})
    assert c.models == () and c.queues == ()
    assert parse({"node": {"id": "n1"}}).queues == ()


def test_result_queue_still_required_when_queues_exist():
    data = cfg()
    del data["result_queue"]
    with pytest.raises(ConfigError):
        parse(data)


def test_load_reads_key_from_env_file_env_wins(tmp_path):
    import yaml
    (tmp_path / "node.yaml").write_text(yaml.safe_dump(BASE, allow_unicode=True), encoding="utf-8")
    (tmp_path / ".env").write_text("# c\nREMOTE_KEY='from-file'\nAWS_PROFILE=dev\n", encoding="utf-8")
    config, secrets, file_env = load(tmp_path / "node.yaml", environ={})
    assert secrets.for_model("qwen-chat") == "from-file" and "from-file" not in repr(secrets)
    assert file_env["AWS_PROFILE"] == "dev"
    _, secrets2, _ = load(tmp_path / "node.yaml", environ={"REMOTE_KEY": "from-env"})
    assert secrets2.for_model("qwen-chat") == "from-env"


def test_load_missing_key_fails(tmp_path):
    import yaml
    (tmp_path / "node.yaml").write_text(yaml.safe_dump(BASE), encoding="utf-8")
    with pytest.raises(ConfigError):
        load(tmp_path / "node.yaml", environ={})


def test_env_file_ignores_junk(tmp_path):
    p = tmp_path / ".env"
    p.write_text("\nnoequals\nA = 1\nB=\"x=y\"\n", encoding="utf-8")
    assert read_env_file(p) == {"A": "1", "B": "x=y"}


@pytest.mark.parametrize("key, value", [("shutdown_grace_s", float("inf")), ("model_slot_wait_s", float("nan")),
                                        ("visibility_s", 10**9)])
def test_timing_must_be_finite_and_bounded(key, value):
    with pytest.raises(ConfigError):
        parse({**cfg(), "timing": {key: value}})
