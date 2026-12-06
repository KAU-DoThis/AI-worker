"""node.yaml 모양·검증 규칙: dataclasses로 직접 검사한다 (pydantic 없음, D33). (6단계)

- 경로·주소·키 이름은 이 설정에만 있다. 요청은 모델 '이름'만 부른다 (원칙 16).
- 큐마다 task(jeff/llm/search)와 받을 모델 목록을 적는다. 이 노드에 없는 모델이 적혀 있어도 된다 (D57).
- models·queues는 비어 있어도 된다. 모르는 칸 이름(오타)·깨진 값은 ConfigError.
- 모델의 백엔드 종류는 그 모델을 받는 큐의 task와 맞아야 한다 (jeff 큐에 LLM 엔진을 물리지 않음).
- 키 값은 여기 없다. api_key_env = .env·환경 변수의 이름만.
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

BACKEND_TASK = {
    "jeff.local": "jeff",
    "debug.echo_jeff": "jeff",
    "llm.vllm": "llm",
    "llm.openai": "llm",
    "llm.ollama": "llm",
    "llm.shs_cluster": "llm",
    "debug.echo": "llm",
    "search.shs": "search",
}
REMOTE_BACKENDS = frozenset({"llm.openai", "llm.ollama", "llm.shs_cluster", "search.shs"})  # 워커 밖 서버를 부르는 백엔드 (D58)
_NAME_RE = re.compile(r"[A-Za-z0-9._:/-]{1,128}")  # v1 코덱의 모델 이름 규칙과 같다
_NODE_ID_RE = re.compile(r"[A-Za-z0-9._:-]{1,128}")  # v1 결과 봉투의 node_id 규칙과 같다 ('/' 없음, Codex 14-2)
_ENV_RE = re.compile(r"[A-Z_][A-Z0-9_]{0,63}")
_MODEL_KEYS = {"name", "backend", "python", "max_concurrency", "api_key_env", "load_timeout_s", "gpu", "vram_gb"}


_ROOT_KEYS = {"node", "gpus", "queues", "result_queue", "aws", "timing", "models"}


class ConfigError(ValueError):
    """설정 오류. 메시지는 어느 칸이 틀렸는지만 (값은 싣지 않는다)."""


@dataclass(frozen=True, slots=True)
class ModelConfig:
    name: str
    backend: str
    python: str
    max_concurrency: int = 1
    api_key_env: str | None = None
    load_timeout_s: float = 300.0
    settings: Mapping[str, Any] = field(default_factory=dict)  # 엔진에 그대로 넘길 나머지 칸 (경로·주소·엔진 인자)

    @property
    def task(self) -> str:
        return BACKEND_TASK[self.backend]

    @property
    def remote(self) -> bool:
        return self.backend in REMOTE_BACKENDS


@dataclass(frozen=True, slots=True)
class QueueConfig:
    name: str
    task: str           # jeff / llm / search
    url: str
    models: tuple[str, ...]
    max_inflight: int = 4   # 이 큐에서 동시에 처리할 메시지 수 (큐 슬롯)


@dataclass(frozen=True, slots=True)
class NodeConfig:
    node_id: str
    queues: tuple[QueueConfig, ...]
    result_queue_url: str
    models: tuple[ModelConfig, ...]
    region: str | None = None
    visibility_s: int = 60          # 큐 설정의 숨김 시간 (7.7). 워커는 이 값으로 연장만 한다
    model_slot_wait_s: float = 1.0  # 모델 슬롯 대기 상한 (7.2-2: 남은 기한 안에서 짧게만)
    shutdown_grace_s: float = 30.0  # 정상 종료 때 처리 중인 것을 기다리는 시간

    def model(self, name: str) -> ModelConfig:
        for m in self.models:
            if m.name == name:
                return m
        raise KeyError(name)


def _need(data: Mapping[str, Any], key: str, kind: type, where: str) -> Any:
    value = data.get(key)
    if not isinstance(value, kind) or isinstance(value, bool) and kind is not bool:
        raise ConfigError(f"{where}.{key}")
    return value


def _list(data: Mapping[str, Any], key: str) -> list[Any]:
    value = data.get(key)
    if value is None:
        return []
    if not isinstance(value, list):
        raise ConfigError(key)
    return value


def _dict(data: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = data.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(key)
    return value


def _positive(value: Any, where: str, *, integer: bool = False, most: float = 86400) -> Any:
    """양수이고 유한하며 상한 이하 (YAML .nan·.inf 차단, Codex 12-5). 시간 기본 상한 = 하루."""
    ok_types = (int,) if integer else (int, float)
    if isinstance(value, bool) or not isinstance(value, ok_types) or not math.isfinite(value) or not 0 < value <= most:
        raise ConfigError(where)
    return value


def parse(data: Any) -> NodeConfig:
    if not isinstance(data, dict):
        raise ConfigError("root")
    if set(data) - _ROOT_KEYS:  # models·queues가 비어도 켜지므로, 칸 이름 오타는 여기서 잡는다 (D57)
        raise ConfigError("root.unknown_key")
    node = _need(data, "node", dict, "root")
    node_id = _need(node, "id", str, "node")
    if not _NODE_ID_RE.fullmatch(node_id):
        raise ConfigError("node.id")

    models: list[ModelConfig] = []
    for i, raw in enumerate(_list(data, "models")):
        where = f"models[{i}]"
        if not isinstance(raw, dict):
            raise ConfigError(where)
        name = _need(raw, "name", str, where)
        backend = _need(raw, "backend", str, where)
        if not _NAME_RE.fullmatch(name):
            raise ConfigError(f"{where}.name")
        if backend not in BACKEND_TASK:
            raise ConfigError(f"{where}.backend")
        python = _need(raw, "python", str, where)
        env = raw.get("api_key_env")
        if env is not None and (not isinstance(env, str) or not _ENV_RE.fullmatch(env)):
            raise ConfigError(f"{where}.api_key_env")
        settings = {k: v for k, v in raw.items() if k not in _MODEL_KEYS}
        if "api_key" in settings:
            raise ConfigError(f"{where}.api_key")  # 키 값은 설정 파일에 적지 않는다 (.env의 이름만)
        models.append(ModelConfig(
            name=name, backend=backend, python=python,
            max_concurrency=_positive(raw.get("max_concurrency", 1), f"{where}.max_concurrency", integer=True, most=1024),
            api_key_env=env,
            load_timeout_s=_positive(raw.get("load_timeout_s", 300.0), f"{where}.load_timeout_s", most=3600),
            settings=settings,
        ))
    names = [m.name for m in models]
    if len(set(names)) != len(names):
        raise ConfigError("models.name_duplicate")
    by_name = {m.name: m for m in models}

    queues: list[QueueConfig] = []
    for i, raw in enumerate(_list(data, "queues")):
        where = f"queues[{i}]"
        if not isinstance(raw, dict):
            raise ConfigError(where)
        name = _need(raw, "name", str, where)
        task = _need(raw, "task", str, where)
        if task not in ("jeff", "llm", "search"):
            raise ConfigError(f"{where}.task")
        url = _need(raw, "url", str, where)
        listed = raw.get("models")
        if not isinstance(listed, list) or not listed or not all(isinstance(m, str) for m in listed):
            raise ConfigError(f"{where}.models")
        if task == "search" and len(listed) != 1:
            raise ConfigError(f"{where}.models.search_needs_one")  # 검색 요청엔 model이 없어 고를 수 없다 (D61)
        for model_name in listed:
            model = by_name.get(model_name)
            if model is not None and model.task != task:
                raise ConfigError(f"{where}.models.wrong_task")
        queues.append(QueueConfig(
            name=name, task=task, url=url, models=tuple(listed),
            max_inflight=_positive(raw.get("max_inflight", 4), f"{where}.max_inflight", integer=True, most=1024),
        ))
    if len({q.name for q in queues}) != len(queues) or len({q.url for q in queues}) != len(queues):
        raise ConfigError("queues.duplicate")

    result_url = ""
    if queues or data.get("result_queue") is not None:  # 볼 큐가 없으면 결과 큐도 없어도 된다
        result = _need(data, "result_queue", dict, "root")
        result_url = _need(result, "url", str, "result_queue")
    if result_url in {q.url for q in queues}:
        raise ConfigError("result_queue.same_as_request_queue")

    region = _dict(data, "aws").get("region")
    if region is not None and not isinstance(region, str):
        raise ConfigError("aws.region")
    timing = _dict(data, "timing")
    visibility = _positive(timing.get("visibility_s", 60), "timing.visibility_s", integer=True, most=43200)
    if visibility < 6:
        raise ConfigError("timing.visibility_s")  # 연장 주기(1/3)가 너무 짧아진다
    return NodeConfig(
        node_id=node_id, queues=tuple(queues), result_queue_url=result_url, models=tuple(models),
        region=region, visibility_s=visibility,
        model_slot_wait_s=_positive(timing.get("model_slot_wait_s", 1.0), "timing.model_slot_wait_s", most=60),
        shutdown_grace_s=_positive(timing.get("shutdown_grace_s", 30.0), "timing.shutdown_grace_s", most=600),
    )
