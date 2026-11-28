"""의존 규칙 검사 (DESIGN 4.2). ast로 import만 읽는다 — 별도 도구 없음 (D33).

- `from X import y`는 X와 X.y 둘 다 검사한다 (`from ai_worker.host import child_main` 같은 우회 방지).
- 동적 import(importlib·__import__)는 ai_worker 어디서도 쓰지 않는다. 조립은 정적 import로만 한다.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "ai_worker"
STD = set(sys.stdlib_module_names) | {"__future__"}
DYNAMIC = {"importlib", "imp", "runpy", "pkgutil", "zipimport", "builtins", "ctypes", "code", "codeop"}

# 규칙 키 → (import 해도 되는 ai_worker 패키지, 허용 외부 라이브러리)
BASE = {"contracts", "schemas", "exceptions", "observability"}
RULES: dict[str, tuple[set[str], set[str]]] = {
    "schemas": ({"schemas"}, set()),
    "exceptions": (set(), set()),
    "contracts": ({"contracts", "schemas", "exceptions"}, set()),
    "config": ({"config", "schemas", "exceptions"}, {"yaml"}),
    "observability": ({"observability"}, set()),
    "core": (BASE | {"config", "core"}, set()),
    "host": (BASE | {"host"}, set()),
    "host.child_main": (BASE | {"host", "inference"}, set()),
    "inference": (BASE | {"inference"}, {"torch", "transformers", "jeff", "openai", "ollama", "vllm", "httpx"}),
    "transport": (BASE | {"transport"}, {"boto3", "botocore"}),
    "__main__": (BASE | {"config", "core", "host", "transport"}, set()),
}
PARENT_SIDE = {"core", "host", "__main__"}  # 자식 전용 모듈을 부르면 안 되는 쪽
CHILD_ONLY = ("ai_worker.host.child_main", "ai_worker.inference")


def rule_key(module: str) -> str:
    return module if module == "host.child_main" else module.split(".")[0]


def imported_names(source: str, module: str, is_init: bool) -> list[str]:
    """모듈이 가져오는 이름들 (절대 경로). `from X import y`는 X와 X.y를 둘 다 넣는다."""
    tree = ast.parse(source)
    package = module.split(".") if is_init else module.split(".")[:-1]
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[: len(package) - (node.level - 1)]
                parts = base + ([node.module] if node.module else [])
                target = ".".join(["ai_worker", *parts])
            else:
                target = node.module or ""
            out.append(target)
            out += [f"{target}.{alias.name}" for alias in node.names if alias.name != "*"]
    return out


_DYNAMIC_NAMES = {"__import__", "__builtins__", "eval", "exec", "compile", "import_module", "__loader__", "__spec__",
                  "globals", "locals", "vars"}  # globals()[계산된 이름] 같은 우회
_DYNAMIC_ATTRS = {"__import__", "__builtins__", "import_module", "__loader__", "__spec__"}  # re.compile 등은 허용


def dynamic_imports(source: str) -> list[str]:
    """동적 실행·import 경로. 실수 방지용 정적 검사이고, 간접 우회는 getattr 이름 제한과
    test_parent_modules_load_no_child_code(실제 import 결과 확인)로 한 번 더 막는다."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Name) and node.id in _DYNAMIC_NAMES:
            found.append(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in _DYNAMIC_ATTRS:
            found.append(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and (
                "__import__" in node.value or "import_module" in node.value):
            found.append(repr(node.value))
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id in {"getattr", "setattr", "delattr"} and len(node.args) >= 2
              and not isinstance(node.args[1], ast.Constant)):
            found.append(f"{node.func.id}(계산된 이름)")  # getattr(builtins, "__" + "import__") 같은 우회
    return found


def violations(source: str, module: str, is_init: bool = False) -> list[str]:
    allowed_pkgs, allowed_ext = RULES[rule_key(module)]
    problems = [f"{module}: 동적 import {name}" for name in dynamic_imports(source)]
    for name in imported_names(source, module, is_init):
        top = name.split(".")[0]
        if top == "ai_worker":
            parts = name.split(".")
            if len(parts) == 1:
                problems.append(f"{module} → ai_worker 패키지 전체")
                continue
            if parts[1] not in allowed_pkgs and parts[1] != module.split(".")[0]:
                problems.append(f"{module} → {name} 금지")
            if rule_key(module) in PARENT_SIDE and name.startswith(CHILD_ONLY):
                problems.append(f"{module} → {name}: 부모 쪽은 자식 전용 모듈을 부르지 않는다")
        elif top in DYNAMIC:
            problems.append(f"{module} → {name}: 동적 import 모듈")
        elif top not in STD and top not in allowed_ext:
            problems.append(f"{module} → {name}: 허용 안 된 외부 라이브러리")
    return problems


def _module_name(path: Path) -> str:
    rel = path.relative_to(ROOT).with_suffix("")
    return ".".join(p for p in rel.parts if p != "__init__")


FILES = sorted(p for p in ROOT.rglob("*.py") if "__pycache__" not in p.parts)


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_import_rules(path: Path):
    module = _module_name(path)
    if not module:  # ai_worker/__init__.py
        return
    assert violations(path.read_text(encoding="utf-8"), module, path.name == "__init__.py") == []


@pytest.mark.parametrize("source, module", [
    ("import boto3", "core.processing.executor"),
    ("from ai_worker.inference.jeff import local", "core.processing.executor"),
    ("from ai_worker.host import child_main", "core.runtime.node"),
    ("from ai_worker.host import child_main", "__main__"),
    ("from .child_main import x", "host.launcher"),
    ("from ai_worker import inference", "host.proxy"),
    ("import importlib\nimportlib.import_module('ai_worker.inference.jeff.local')", "core.runtime.node"),
    ("__import__('boto3')", "core.processing.lane"),
    ("m = __import__", "schemas.v1"),
    ("from ai_worker.core import lane", "transport.sqs_source"),
    ("import torch", "host.ipc"),
    ("from ai_worker.config import schema", "contracts.engine"),
    ('import builtins\ngetattr(builtins, "__" + "import__")("ai_worker.inference.jeff.local")', "core.runtime.node"),
    ('name = "x"\ngetattr(object, name)', "core.models.registry"),
    ('eval("1")', "core.processing.executor"),
    ('exec("import boto3")', "host.launcher"),
    ('__builtins__["__imp" + "ort__"]("boto3")', "core.processing.lane"),
    ('m = "importlib.import_module"', "schemas.internal"),
    ('def f():\n    k = "__built" + "ins__"\n    return globals()[k]', "core.runtime.bootstrap"),
    ('vars(object)', "host.proxy"),
], ids=lambda v: v if isinstance(v, str) and "\n" not in v and len(v) < 40 else None)
def test_checker_catches_violations(source, module):
    assert violations(source, module), f"놓침: {module}: {source!r}"


@pytest.mark.parametrize("source, module", [
    ("from ai_worker.schemas.internal import JeffRequest", "contracts.inference"),
    ("from .errors import RETRYABLE", "schemas.v1"),
    ("from ai_worker.inference.jeff import local", "host.child_main"),
    ("import boto3", "transport.sqs_source"),
    ("import yaml", "config.loader"),
])
def test_checker_allows_legal(source, module):
    assert violations(source, module) == []


PARENT_MODULES = sorted(
    _module_name(p) for p in FILES
    if _module_name(p) and rule_key(_module_name(p)) in {"core", "host", "schemas", "contracts", "config", "observability"}
    and _module_name(p) != "host.child_main"
)


CHILD_SIDE_LOADED = ("ai_worker.inference", "ai_worker.host.child_main",
                     "torch", "transformers", "vllm", "openai", "ollama")


def _loaded_after_import(modules: list[str], forbidden: tuple[str, ...]) -> str:
    import subprocess
    code = (
        "import sys, importlib\n"
        f"for m in {modules!r}: importlib.import_module('ai_worker.' + m)\n"
        f"print(','.join(sorted(n for n in sys.modules if n.startswith({forbidden!r}))))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=ROOT.parent, timeout=60, check=True)
    return out.stdout.strip()


def test_parent_modules_load_no_child_code():
    """정적 검사는 실수 방지용이고 보안 경계가 아니다. 그래서 부모 쪽 모듈을 새 인터프리터에서 실제로 불러
    자식 전용 코드·엔진 라이브러리(그리고 core 등은 큐 구현까지)가 올라오지 않는지 한 번 더 본다.
    import 시점에 실행되는 경로만 잡는다. 함수 안의 지연 호출은 조립 경로를 실제로 돌리는 테스트(3·6단계)가 맡는다."""
    assert _loaded_after_import(PARENT_MODULES, CHILD_SIDE_LOADED + ("ai_worker.transport", "boto3", "botocore")) == ""


def test_main_assembly_loads_no_child_code():
    """__main__(부모 조립점)은 transport·boto3는 써도 되지만 자식 전용 코드·엔진 라이브러리는 안 된다."""
    assert _loaded_after_import(["__main__"], CHILD_SIDE_LOADED) == ""


def test_package_inits_reexport_nothing():
    for init in ROOT.rglob("__init__.py"):
        tree = ast.parse(init.read_text(encoding="utf-8"))
        body = [n for n in tree.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
        assert not body, f"{init.relative_to(ROOT)}: __init__은 설명 한 줄만"
