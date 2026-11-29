"""node.yaml·.env 읽기. (6단계)

- .env는 KEY=VALUE 줄만 읽는다 (python-dotenv 없음, D33). 이미 있는 환경 변수가 우선이다.
- 키 값은 Secrets로만 돌려주고, 설정 객체·예외·로그에 싣지 않는다.
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

from .schema import ConfigError, NodeConfig, parse


@dataclass(frozen=True, slots=True)
class Secrets:
    """모델 이름 → API 키. repr에 값이 나오지 않게 한다."""

    _keys: Mapping[str, str]

    def for_model(self, name: str) -> str | None:
        return self._keys.get(name)

    def __repr__(self) -> str:
        return f"Secrets({sorted(self._keys)})"


def read_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        out[key] = value
    return out


def load(config_path: str | Path, env_path: str | Path | None = None,
         environ: Mapping[str, str] | None = None) -> tuple[NodeConfig, Secrets, dict[str, str]]:
    """설정·키·.env 값(환경 변수 우선으로 합친 것)을 돌려준다. .env 값은 부모 환경(AWS 프로필 등)에 쓴다."""
    path = Path(config_path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError:
        raise ConfigError("config_file") from None
    except yaml.YAMLError:
        raise ConfigError("config_yaml") from None
    config = parse(data)
    file_env = read_env_file(Path(env_path) if env_path else path.with_name(".env"))
    merged = {**file_env, **(os.environ if environ is None else environ)}
    keys: dict[str, str] = {}
    for model in config.models:
        if model.api_key_env:
            value = merged.get(model.api_key_env)
            if not value:
                raise ConfigError(f"models.{model.name}.api_key_env.missing")
            keys[model.name] = value
    return config, Secrets(keys), file_env
