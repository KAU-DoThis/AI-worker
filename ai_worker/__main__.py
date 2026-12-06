"""조립 지점(부모): 설정 읽기 → 구현 생성 → core에 주입 → 실행. `python -m ai_worker --config node.yaml` (6단계)

- 엔진은 모델마다 자식 프로세스(ChildEngineHandle). 자식에는 엔진 설정과 그 모델의 키만 넘긴다.
  AWS 자격 증명은 자식에 가지 않는다 (launcher.child_env).
- .env 값 중 AWS_로 시작하는 것만 부모 환경에 넣는다 (boto3가 읽음). 모델 키는 Secrets로만 다룬다.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys

from ai_worker.config.loader import load
from ai_worker.config.schema import ConfigError, NodeConfig
from ai_worker.core.models.engine_state import EngineState
from ai_worker.core.models.registry import ModelEntry, Registry
from ai_worker.core.models.supervisor import Supervisor
from ai_worker.core.processing.executor import Executor
from ai_worker.core.processing.lane import Lane
from ai_worker.core.processing.scheduler import Slots
from ai_worker.core.runtime import lifecycle
from ai_worker.core.runtime.node import WorkerNode
from ai_worker.host.launcher import ChildEngineHandle
from ai_worker.observability import logs
from ai_worker.schemas.v1 import V1Codec
from ai_worker.transport.sqs_sink import SqsResultSink
from ai_worker.transport.sqs_source import SqsRequestSource, make_client


def build_registry(config: NodeConfig, secrets) -> Registry:
    entries = []
    for model in config.models:
        settings = dict(model.settings)
        key = secrets.for_model(model.name)
        if key:
            settings["api_key"] = key
        handle = ChildEngineHandle(python=model.python,
                                   spec={"name": model.name, "backend": model.backend, "settings": settings})
        entries.append(ModelEntry(name=model.name, task=model.task, handle=handle, state=EngineState(model.name),
                                  slots=Slots(model.max_concurrency), load_timeout_s=model.load_timeout_s,
                                  remote=model.remote))
    return Registry(entries)


def build_node(config: NodeConfig, registry: Registry, client) -> WorkerNode:
    executor = Executor(registry, node_id=config.node_id, model_slot_wait_s=config.model_slot_wait_s)
    lanes = []
    sink = SqsResultSink(client, config.result_queue_url) if config.queues else None
    for queue in config.queues:
        here = {entry.name: entry.state for entry in registry}  # 큐에 적혔어도 이 노드에 없는 모델은 뺀다 (D57)
        engines = [here[name] for name in queue.models if name in here]
        for name in queue.models:
            if name not in here:
                logs.record("model_not_here", queue=queue.name, model=name)
        lanes.append(Lane(queue, source=SqsRequestSource(client, queue.url, visibility_s=config.visibility_s), sink=sink, codec=V1Codec(queue.task, reply_to=config.result_queue_url,
                                         search_model=queue.models[0] if queue.task == "search" else None),
                          executor=executor, engines=engines, node_id=config.node_id,
                          visibility_s=config.visibility_s))
    return WorkerNode(node_id=config.node_id, supervisor=Supervisor(registry), registry=registry, lanes=lanes,
                      shutdown_grace_s=config.shutdown_grace_s)


async def amain(config_path: str, env_path: str | None) -> int:
    try:
        config, secrets, file_env = load(config_path, env_path)
    except ConfigError as error:
        logs.record("config_error", reason=str(error))
        return 2
    for key, value in file_env.items():
        if key.startswith("AWS_"):
            os.environ.setdefault(key, value)
    region = config.region or os.environ.get("AWS_REGION")
    client = None  # 볼 큐가 없으면 AWS 설정 없이도 켜진다 (D57)
    if config.queues:
        try:
            client = make_client(region)
        except ImportError:
            logs.record("transport_not_installed", reason="pip install -e .[sqs]")
            return 2
    else:
        logs.record("node_waiting", node_id=config.node_id, reason="no_queue")
    node = build_node(config, build_registry(config, secrets), client)
    undo = lifecycle.install(node.stopping, on_second=lambda: os._exit(130))
    try:
        await node.run()
    finally:
        undo()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ai_worker")
    parser.add_argument("--config", default="node.yaml")
    parser.add_argument("--env", default=None, help=".env 경로 (기본: node.yaml 옆)")
    args = parser.parse_args(argv)
    logs.setup()
    return asyncio.run(amain(args.config, args.env))


if __name__ == "__main__":
    sys.exit(main())
