"""믿을 수 없는 JSON을 안전하게 읽는 도구. 큐 메시지(v1 codec)와 엔진 응답(LLM 백엔드)이 같이 쓴다.

json 표준 라이브러리만 쓴다 (pickle·eval 없음). 결과 큐로 그대로 다시 보낼 수 있는 값만 통과시키는 것이 목적이다:
- 숫자: 유한한 실수, 64비트 범위 정수만 (NaN·Infinity·1e400·아주 큰 정수 표시)
- 문자열: UTF-8로 바꿀 수 있는 것만 (짝 없는 서로게이트 이스케이프 표시)
- 중첩: 문자열 밖 괄호를 세어 재귀 없이 깊이를 잰다
- 중복 키: 객체마다 기록한다 (마지막 값이 이기는 기본 동작으로 값을 바꿔치는 것 방지)
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

INT_LIMIT = 2**63 - 1  # 다른 언어(BE·AI 서버)와 주고받을 수 있는 정수 범위


class NotJson(ValueError):
    """JSON 문법 오류, 또는 파서 재귀 한계."""


@dataclass
class Parsed:
    data: Any
    duplicated: dict[int, set[str]]  # id(객체) → 중복된 키
    bad_number: bool
    _keep: list[Any] = field(default_factory=list, repr=False)  # id() 재사용 방지

    def duplicated_in(self, obj: Any) -> set[str]:
        return self.duplicated.get(id(obj), set())


def loads(text: str) -> Parsed:
    """숫자 문제는 예외 대신 bad_number로 표시하고 끝까지 읽는다 (호출하는 쪽이 ID를 먼저 확보할 수 있게)."""
    duplicated: dict[int, set[str]] = {}
    keep: list[Any] = []
    bad = False

    def number_float(token: str) -> float:
        nonlocal bad
        value = float(token)
        if not math.isfinite(value):  # 1e400 → inf
            bad = True
            return 0.0
        return value

    def number_int(token: str) -> int:
        nonlocal bad
        if len(token.lstrip("-")) > 19:  # int() 변환 제한·float 변환 오버플로를 피해 자릿수로 먼저 거름
            bad = True
            return 0
        value = int(token)
        if abs(value) > INT_LIMIT:
            bad = True
            return 0
        return value

    def no_constant(_: str) -> Any:
        nonlocal bad
        bad = True  # NaN·Infinity
        return 0.0

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        dups: set[str] = set()
        for key, value in items:
            if key in obj:
                dups.add(key)
            obj[key] = value
        keep.append(obj)
        if dups:
            duplicated[id(obj)] = dups
        return obj

    try:
        data = json.loads(text, object_pairs_hook=pairs, parse_constant=no_constant,
                          parse_float=number_float, parse_int=number_int)
    except (json.JSONDecodeError, RecursionError):
        raise NotJson("not_json") from None
    return Parsed(data, duplicated, bad, keep)


def too_deep(text: str, limit: int) -> bool:
    """문자열 밖의 괄호만 세어 중첩 깊이를 잰다 (재귀 없음). 문법 검사는 json이 한다."""
    depth = 0
    in_string = escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "[{":
            depth += 1
            if depth > limit:
                return True
        elif ch in "]}":
            depth -= 1
    return False


def has_bad_string(data: Any) -> bool:
    """UTF-8로 못 바꾸는 문자열(짝 없는 서로게이트 등)이 값이나 키에 있는가. 재귀 없이 훑는다."""
    stack = [data]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            strings = [item]
        elif isinstance(item, dict):
            strings = list(item.keys())
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
            continue
        else:
            continue
        for text in strings:
            try:
                text.encode("utf-8")
            except UnicodeEncodeError:
                return True
    return False
