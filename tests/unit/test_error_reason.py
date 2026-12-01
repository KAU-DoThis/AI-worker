"""로그 reason 칸 (observability.logs): 원인을 보이게 하되 요청 값·키는 싣지 않는다 (원칙 17, D51).
모양이 아니라 허용 목록으로 거른다 (Codex 16-B1·B3). 로그 함수는 어떤 예외 객체에도 터지지 않는다 (16-B2)."""
import ast
from pathlib import Path

import pytest

from ai_worker.exceptions import BackendError, BackendUnavailable
from ai_worker.observability.logs import WORKER_REASONS, error_reason, safe_reason


class FakeClientError(Exception):
    """botocore ClientError 모양 (response["Error"]["Code"]·문장 메시지)."""

    def __init__(self, code, message="User arn:aws:iam::123:user/x is not authorized"):
        super().__init__(message)
        self.response = {"Error": {"Code": code, "Message": message}}


class WeirdResponse(Exception):
    def __init__(self, response):
        super().__init__("x")
        self.response = response


class Exploding(Exception):
    def __getattribute__(self, name):
        if name == "response":
            raise RuntimeError("boom")
        return super().__getattribute__(name)


def test_known_aws_codes_are_kept_and_message_dropped():
    assert error_reason(FakeClientError("AccessDenied")) == "AccessDenied"
    assert error_reason(FakeClientError("AWS.SimpleQueueService.NonExistentQueue")) == "AWS.SimpleQueueService.NonExistentQueue"


@pytest.mark.parametrize("code", ["merchant_123", "AKIAABCDEFGH", "Access Denied: arn", "", None, 403])
def test_unknown_aws_codes_become_aws_other(code):
    assert error_reason(FakeClientError(code)) == "aws_other"


@pytest.mark.parametrize("response", [{"Error": "failure"}, {"Error": None}, {"Error": {"Code": ["x"]}}, {}])
def test_odd_response_shapes_do_not_raise(response):
    assert error_reason(WeirdResponse(response)) == "aws_other"


def test_exploding_error_object_does_not_raise():
    assert error_reason(Exploding()) == "unknown"


def test_worker_reasons_in_allowlist_are_kept():
    assert error_reason(BackendUnavailable("http_429")) == "http_429"
    assert error_reason(BackendError("vllm_500")) == "vllm_500"
    assert error_reason(BackendError("bad_response")) == "bad_response"


@pytest.mark.parametrize("value", ["secret_123", "merchant_9000", "http_4290", "http_999x", "secret prompt text", "x" * 65])
def test_worker_reasons_outside_allowlist_fall_back_to_type_name(value):
    assert error_reason(BackendUnavailable(value)) == "BackendUnavailable"
    assert safe_reason(value) is None


def test_other_exception_args_are_never_used():
    """KeyError(값)처럼 요청 값이 인자로 들어갈 수 있는 예외는 종류 이름만."""
    assert error_reason(KeyError("bad_response")) == "KeyError"
    assert error_reason(ValueError("http_429")) == "ValueError"


_EXC = frozenset({"BackendUnavailable", "BackendError", "BadRequest", "ModelNotServed", "EngineOutOfMemory"})


def _reason_args(source: str):
    """파이썬 문법(AST)으로 워커 예외 생성 호출의 첫 인자를 모은다 — 따옴표·공백·줄바꿈 표기와 무관 (Codex 16 3차).
    (고정 문자열 목록, f-string 원문 목록, 분석할 수 없는 인자 목록)을 돌려준다."""
    fixed, dynamic, unknown = set(), set(), []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
        if name not in _EXC:
            continue
        if not node.args and not node.keywords:
            continue  # 인자 없음 = 종류 이름만 남는다
        arg = node.args[0] if node.args else None
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            fixed.add(arg.value)
        elif isinstance(arg, ast.JoinedStr):
            dynamic.add(ast.unparse(arg))  # 모양이 아니라 삽입 식까지 그대로 비교한다 (Codex 16 4차: f"http_{amount}" 차단)
        else:
            unknown.append(ast.unparse(node))
    return fixed, dynamic, unknown


def _scan():
    root = Path(__file__).resolve().parents[2] / "ai_worker"
    fixed, dynamic, unknown = set(), set(), []
    for f in root.rglob("*.py"):
        a, b, c = _reason_args(f.read_text(encoding="utf-8"))
        fixed |= a
        dynamic |= b
        unknown += c
    return fixed, dynamic, unknown


def test_scanner_sees_every_spelling():
    """검사기 자체 시험: 작은따옴표·공백·줄바꿈·f-string·변수 인자를 다 알아본다."""
    src = ('''BackendUnavailable('a_one')
BackendError( "b_two" )
BadRequest(
    "c_three",
)
'''
           '''x.ModelNotServed(f'new_{value}')
BackendError(f"k_{a}_{b}")
BackendError(some_variable)
''')
    fixed, dynamic, unknown = _reason_args(src)
    assert fixed == {"a_one", "b_two", "c_three"}
    assert dynamic == {"f'new_{value}'", "f'k_{a}_{b}'"}
    assert unknown == ["BackendError(some_variable)"]


def test_every_fixed_reason_in_code_is_in_allowlist():
    """코드에서 워커 예외를 만드는 곳(raise·set_exception 등 어디든, 표기 무관)의 고정 문자열이 허용 목록에 다 있는지.
    새 원인을 만들고 목록에 안 넣으면 여기서 잡힌다."""
    fixed, _, unknown = _scan()
    assert {"exited", "not_ready", "oom"} <= fixed  # 검사가 실제로 찾고 있는지
    assert {r for r in fixed if safe_reason(r) is None} == set()
    assert unknown == []  # 변수 인자는 분석할 수 없다: 쓰려면 이 시험과 허용 목록을 같이 고친다


def test_dynamic_reasons_are_only_known_families():
    """f-string 원인은 정해진 세 식뿐: 엔진 상태(State 값), HTTP 응답 상태 번호, vLLM 오류 응답의 code.
    식까지 고정하므로 같은 모양이라도 다른 값(예: f"http_{amount}", 요청 금액)을 넣으면 여기서 멈춘다 (Codex 16 4차)."""
    from ai_worker.core.models.engine_state import State

    _, dynamic, _ = _scan()
    assert dynamic == {"f'engine_{self.state.value}'", "f'http_{status}'", "f'vllm_{code}'"}
    assert all(safe_reason(f"engine_{s.value}") for s in State)  # 상태가 늘면 목록도 늘려야 통과
    assert all(safe_reason(f"http_{n}") and safe_reason(f"vllm_{n}") for n in (400, 404, 408, 429, 500, 503, 599))
    assert safe_reason("http_999x") is None and safe_reason("vllm_abc") is None


def test_no_aliases_for_worker_exceptions():
    """별칭으로 만든 예외(import ... as E, E = BackendError)는 위 검사가 못 본다 → 별칭 자체를 금지한다 (Codex 16 4차).
    proxy의 _ERRORS[code](...) 매핑은 예외: 인자가 통로에서 이미 허용 목록을 거친 reason이거나 결과 코드 값이다."""
    root = Path(__file__).resolve().parents[2] / "ai_worker"
    found = []
    for f in root.rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                found += [f"{f.name}: import {a.name} as {a.asname}" for a in node.names if a.name in _EXC and a.asname]
            elif isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Name) and node.value.id in _EXC:
                found.append(f"{f.name}:{node.lineno} = {node.value.id}")
    assert found == []


def test_alias_ban_sees_aliases():
    """검사기 자체 시험: 별칭 import·대입을 알아보는지."""
    tree = ast.parse("from ai_worker.exceptions import BackendError as E\nX = BackendUnavailable\n")
    imports = [a for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names if a.name in _EXC and a.asname]
    assigns = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Name) and n.value.id in _EXC]
    assert len(imports) == 1 and len(assigns) == 1
