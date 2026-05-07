from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from .settings import package_root


LLM_ENV_KEYS = {
    "api_key": "OPENAI_API_KEY",
    "base_url": "OPENAI_BASE_URL",
    "model": "OPENAI_MODEL",
    "vision_model": "OPENAI_VISION_MODEL",
}


def default_llm_config_path() -> Path:
    return package_root() / "config" / "llm.local.json"


def configured_llm_config_path(path: Optional[str] = None) -> Path:
    value = path or os.environ.get("SGLC_LLM_CONFIG")
    if value:
        return Path(value).expanduser().resolve()
    return default_llm_config_path()


def load_llm_config(path: Optional[str] = None) -> Dict[str, Any]:
    config_path = configured_llm_config_path(path)
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError("LLM config must be a JSON object: %s" % config_path)
    provider = value.get("openai") if isinstance(value.get("openai"), dict) else value
    return dict(provider)


def apply_llm_config(path: Optional[str] = None, *, override_env: bool = False) -> Dict[str, Any]:
    config = load_llm_config(path)
    applied: Dict[str, Any] = {"path": str(configured_llm_config_path(path)), "loaded": bool(config), "keys": []}
    if config.get("enabled") is False:
        applied["disabled"] = True
        return applied

    for config_key, env_key in LLM_ENV_KEYS.items():
        value = config.get(config_key)
        if value in (None, ""):
            continue
        if override_env or not os.environ.get(env_key):
            os.environ[env_key] = str(value)
            applied["keys"].append(env_key)
    return applied
