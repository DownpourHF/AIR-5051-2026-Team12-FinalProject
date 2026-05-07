from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union


RUNTIME_STATE_FILENAME = "runtime_state.json"


def default_runtime_state() -> Dict[str, Any]:
    return {
        "phase": "idle",
        "goal_text": None,
        "current_target_id": None,
        "selected_block": None,
        "completed_count": 0,
        "target_count": 0,
        "last_error": None,
        "detected_blocks": 0,
        "usable_candidates": 0,
        "candidate_overlays": [],
        "selected_pick": None,
        "current_place_target": None,
        "execution_step": None,
        "safe_plan": None,
        "director_caption": None,
        "director_caption_zh": None,
        "plan_rationale": None,
        "blueprint": None,
        "refill_request": None,
        "recovery_status": None,
        "tts_event_id": None,
        "updated_at": None,
    }


def _resolve_state_path(path_or_cache_dir: Union[str, Path], filename: str = RUNTIME_STATE_FILENAME) -> Path:
    path = Path(path_or_cache_dir).expanduser()
    if path.suffix.lower() == ".json":
        return path
    return path / filename


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_path.replace(path)


def load_runtime_state(path_or_cache_dir: Union[str, Path], filename: str = RUNTIME_STATE_FILENAME) -> Dict[str, Any]:
    path = _resolve_state_path(path_or_cache_dir, filename)
    if not path.exists():
        return default_runtime_state()
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    state = default_runtime_state()
    state.update(data)
    return state


class RuntimeStateStore:
    def __init__(self, cache_dir: Union[str, Path], filename: str = RUNTIME_STATE_FILENAME):
        self.path = _resolve_state_path(cache_dir, filename)
        self._state = load_runtime_state(self.path)

    def update(self, **fields: Any) -> Dict[str, Any]:
        self._state.update(fields)
        self._state["updated_at"] = int(time.time() * 1000)
        _write_json_atomic(self.path, self._state)
        return dict(self._state)

    def snapshot(self) -> Dict[str, Any]:
        return dict(self._state)

    def clear(self) -> Dict[str, Any]:
        self._state = default_runtime_state()
        self._state["updated_at"] = int(time.time() * 1000)
        _write_json_atomic(self.path, self._state)
        return dict(self._state)
