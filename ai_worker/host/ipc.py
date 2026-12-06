"""부모↔자식 메시지 틀: 호출 ID, 연결 세대, 버전 확인. JSON으로 주고받는다(pickle 금지). (3단계)

통로: 자식의 stdin(부모→자식)·stdout(자식→부모) 파이프. 한 줄 = JSON 객체 하나. 포트를 열지 않는다 (원칙 8).
세대는 파이프 자체가 구분한다 (자식 하나 = 세대 하나). 메시지에 세대를 싣지 않는다.

부모 → 자식
  {"t": "hello", "ipc": 1, "engine": {...}}            시작 직후 한 번. 엔진 설정(키 포함)은 argv·환경 변수가 아니라 여기로
  {"t": "call", "id": 7, "method": "generate"|"score"|"search", "args": {...}, "budget_s": 9.5}
  {"t": "cancel", "id": 7}                              기한 초과. 자식은 그 호출을 멈추고 cancelled로 답한다
  {"t": "shutdown"}                                     정상 종료
자식 → 부모
  {"t": "ready", "ipc": 1, "cancel_stops_work": true}   모델을 다 올렸다. 작업 취소·프로세스 종료가 엔진 일까지
                                                        멈추는지 (프로세스 안 엔진 true, HTTP 백엔드 false)
  {"t": "result", "id": 7, "output": {...}}
  {"t": "error", "id": 7, "code": "BACKEND_ERROR", "reason": "http_429"}
                                                        코드 + 엔진이 붙인 고정 원인 코드(있을 때만, 로그용).
                                                        예외 원문·요청 내용 없음 (원칙 17)
                                                        TIMEOUT이면 "stopped": true|false (엔진 쪽 중단 확인 여부)
  {"t": "cancelled", "id": 7, "stopped": true}          자식 쪽 작업이 끝났다. stopped = 엔진 일까지 멈췄다고 보장하는가
                                                        (HTTP 백엔드는 원격 서버 중단을 모르므로 false)
  {"t": "fatal", "code": "..."}                         시작 실패 등. 고정 코드만

자식이 보낸 줄은 믿지 않는다: 크기 상한, jsonsafe 검사, 알려진 모양만 받는다.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from ai_worker.observability.logs import safe_reason
from ai_worker.schemas import jsonsafe
from ai_worker.schemas.errors import ErrorCode

IPC_VERSION = 1
MAX_LINE_BYTES = 1024 * 1024  # 한 줄 상한. 요청(256KB)·응답(200KB)보다 넉넉히
MAX_DEPTH = 80                # 요청·응답 64단 + 봉투 몇 단
_CODE_RE = re.compile(r"[a-z_]{1,40}")  # fatal 코드


def reason_of(error: BaseException) -> str | None:
    """엔진 예외에 붙은 고정 원인 코드. 허용 목록(observability.logs.safe_reason)에 있는 값만 싣는다."""
    return safe_reason(error.args[0]) if error.args else None
METHODS = frozenset({"generate", "score", "search"})


class IpcError(ValueError):
    """통로 위반: 모양이 틀린 줄, 상한 초과, 모르는 메시지. 상대 프로세스를 믿을 수 없게 됐다는 뜻."""


def dump(message: dict[str, Any]) -> bytes:
    line = json.dumps(message, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(line) + 1 > MAX_LINE_BYTES:
        raise IpcError("line_too_large")
    return line + b"\n"


def load(line: bytes) -> dict[str, Any]:
    if len(line) > MAX_LINE_BYTES:
        raise IpcError("line_too_large")
    try:
        text = line.decode("utf-8")
    except UnicodeDecodeError:
        raise IpcError("not_utf8") from None
    if jsonsafe.too_deep(text, MAX_DEPTH):
        raise IpcError("too_deep")
    try:
        parsed = jsonsafe.loads(text)
    except jsonsafe.NotJson:
        raise IpcError("not_json") from None
    if (parsed.duplicated or parsed.bad_number or not isinstance(parsed.data, dict)
            or jsonsafe.has_bad_string(parsed.data)):
        raise IpcError("bad_value")
    return parsed.data


# ---- 부모가 받는 메시지 (자식 → 부모) ----

@dataclass(frozen=True, slots=True)
class Ready:
    cancel_stops_work: bool = False


@dataclass(frozen=True, slots=True)
class Result:
    id: int
    output: dict[str, Any]


@dataclass(frozen=True, slots=True)
class Error:
    id: int
    code: ErrorCode
    stopped: bool = False  # TIMEOUT일 때만 의미. 모르면 False (멈췄다고 가정하지 않음)
    reason: str | None = None  # 고정 원인 코드 (로그용). 결과 큐로는 안 나간다


@dataclass(frozen=True, slots=True)
class Cancelled:
    id: int
    stopped: bool = False


@dataclass(frozen=True, slots=True)
class Fatal:
    code: str


ChildMessage = Ready | Result | Error | Cancelled | Fatal


def parse_child(line: bytes) -> ChildMessage:
    msg = load(line)
    kind = msg.get("t")
    if kind == "ready":
        if msg.get("ipc") != IPC_VERSION:
            raise IpcError("version_mismatch")
        return Ready(msg.get("cancel_stops_work") is True)
    if kind == "fatal":
        code = msg.get("code")
        return Fatal(code if isinstance(code, str) and _CODE_RE.fullmatch(code) else "unknown")
    call_id = msg.get("id")
    if type(call_id) is not int or call_id <= 0:
        raise IpcError("bad_id")
    if kind == "result":
        output = msg.get("output")
        if not isinstance(output, dict):
            raise IpcError("bad_output")
        return Result(call_id, output)
    if kind == "error":
        try:
            code = ErrorCode(msg.get("code"))
        except ValueError:
            raise IpcError("bad_code") from None
        # 자식이 보낸 원인도 믿지 않는다: 부모에서 허용 목록으로 다시 거른다 (Codex 16-B1)
        return Error(call_id, code, msg.get("stopped") is True, safe_reason(msg.get("reason")))
    if kind == "cancelled":
        return Cancelled(call_id, msg.get("stopped") is True)
    raise IpcError("unknown_message")


# ---- 자식이 받는 메시지 (부모 → 자식) ----

@dataclass(frozen=True, slots=True)
class Hello:
    engine: dict[str, Any]


@dataclass(frozen=True, slots=True)
class Call:
    id: int
    method: str
    args: dict[str, Any]
    budget_s: float


@dataclass(frozen=True, slots=True)
class Cancel:
    id: int


@dataclass(frozen=True, slots=True)
class Shutdown:
    pass


ParentMessage = Hello | Call | Cancel | Shutdown


def parse_parent(line: bytes) -> ParentMessage:
    msg = load(line)
    kind = msg.get("t")
    if kind == "hello":
        if msg.get("ipc") != IPC_VERSION:
            raise IpcError("version_mismatch")
        engine = msg.get("engine")
        if not isinstance(engine, dict):
            raise IpcError("bad_engine")
        return Hello(engine)
    if kind == "shutdown":
        return Shutdown()
    call_id = msg.get("id")
    if type(call_id) is not int or call_id <= 0:
        raise IpcError("bad_id")
    if kind == "cancel":
        return Cancel(call_id)
    if kind == "call":
        method, args, budget = msg.get("method"), msg.get("args"), msg.get("budget_s")
        if method not in METHODS or not isinstance(args, dict) or type(budget) not in (int, float):
            raise IpcError("bad_call")
        return Call(call_id, method, args, float(budget))
    raise IpcError("unknown_message")
