"""진짜 자식 프로세스 + 로컬 가짜 검색 서버(HTTP)로 SHS Search 백엔드 왕복. 네트워크는 127.0.0.1만."""
import asyncio
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qsl, urlsplit

import pytest

pytest.importorskip("httpx")

from ai_worker.host.launcher import ChildEngineHandle  # noqa: E402
from ai_worker.schemas.internal import RequestMeta, SearchRequest, SearchResult  # noqa: E402
from tests.integration.test_child_engine import started  # noqa: E402

pytestmark = pytest.mark.integration


class FakeSearch(BaseHTTPRequestHandler):
    seen: list[tuple[str, str, dict]] = []

    def log_message(self, *args):
        pass

    def _send(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlsplit(self.path)
        FakeSearch.seen.append(("GET", url.path, dict(parse_qsl(url.query))))
        self._send({"query": "x", "results": [{"title": "t", "url": "https://p.kr/a", "content": "c"}],
                    "unresponsive_engines": []})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        FakeSearch.seen.append(("POST", self.path, {**body, "key": self.headers.get("x-api-key")}))
        self._send({"success": True, "requested_url": body["url"], "url": body["url"], "title": "제목", "content": "본문"})


@pytest.fixture
def server():
    FakeSearch.seen = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeSearch)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def request(action, params):
    return SearchRequest(meta=RequestMeta("x", time.time() + 30), model="web", action=action, params=params)


def test_child_round_trip_through_search_server(server):
    async def scenario():
        h = ChildEngineHandle(python=sys.executable, cancel_grace_s=2.0, spec={
            "name": "web", "backend": "search.shs", "settings": {"base_url": server, "api_key": "k-1"}})
        g, _ = await started(h)
        try:
            found = await h.invoke(g, request("query", {"query": "생활비"}), deadline=time.monotonic() + 10)
            page = await h.invoke(g, request("fetch", {"url": "https://p/"}), deadline=time.monotonic() + 10)
            return found, page
        finally:
            await h.stop(g, deadline=time.monotonic() + 10)

    found, page = asyncio.run(scenario())
    assert isinstance(found, SearchResult)
    assert found.data == {"results": [{"url": "https://p.kr/a", "title": "t", "snippet": "c", "source": "p.kr"}]}
    assert isinstance(page, SearchResult)
    assert page.data == {"requested_url": "https://p/", "url": "https://p/", "title": "제목", "content": "본문"}
    assert FakeSearch.seen == [("GET", "/search", {"q": "생활비", "format": "json"}),
                               ("POST", "/fetch", {"url": "https://p/", "key": "k-1"})]
