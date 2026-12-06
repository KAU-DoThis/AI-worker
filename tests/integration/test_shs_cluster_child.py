"""진짜 자식 프로세스 + 로컬 가짜 클러스터 HTTP 서버로 SHS Cluster 백엔드 왕복. 네트워크는 127.0.0.1만.

자식이 설정(served_name·base_url)대로 클러스터에 작업을 등록하고, 조회해서 결과를 표준 모양으로 돌려주는지 본다.
"""
import asyncio
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("httpx")

from ai_worker.host.launcher import ChildEngineHandle  # noqa: E402
from ai_worker.schemas.internal import LlmResponse  # noqa: E402
from tests.integration.test_child_engine import llm_request, started  # noqa: E402

pytestmark = pytest.mark.integration


class FakeCluster(BaseHTTPRequestHandler):
    posts: list[dict] = []
    polls = 0

    def log_message(self, *args):
        pass

    def _send(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        FakeCluster.posts.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
        self._send({"id": 7, "status": "pending"})

    def do_GET(self):
        FakeCluster.polls += 1
        if FakeCluster.polls < 2:
            self._send({"id": 7, "status": "running", "result_json": None})
        else:
            self._send({"id": 7, "status": "completed", "result_json": {"response": "클러스터 답"}})


@pytest.fixture
def cluster():
    FakeCluster.posts, FakeCluster.polls = [], 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeCluster)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_child_round_trip_through_cluster(cluster):
    async def scenario():
        h = ChildEngineHandle(python=sys.executable, cancel_grace_s=2.0, spec={
            "name": "big", "backend": "llm.shs_cluster",
            "settings": {"base_url": cluster, "served_name": "gemma4:e4b", "poll_interval_s": 0.05}})
        g, _ = await started(h)
        try:
            return await h.invoke(g, llm_request(model="big"), deadline=time.monotonic() + 10)
        finally:
            await h.stop(g, deadline=time.monotonic() + 10)

    out = asyncio.run(scenario())
    assert isinstance(out, LlmResponse) and out.response["content"] == "클러스터 답"
    payload = FakeCluster.posts[0]["payload"]
    assert FakeCluster.posts[0]["task_type"] == "llm_generate"
    assert payload["model"] == "gemma4:e4b" and payload["format"] == "text"  # 요청 이름 big → 설정의 served_name
