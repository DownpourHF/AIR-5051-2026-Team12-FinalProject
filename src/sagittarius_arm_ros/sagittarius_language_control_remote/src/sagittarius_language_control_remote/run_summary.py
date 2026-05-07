from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_path.replace(path)


class RunSummaryStore:
    def __init__(self, cache_dir: Path):
        self.path = cache_dir / "run_summary.json"
        self.summary = {
            "goal_text": None,
            "structure_name": None,
            "started_at": None,
            "finished_at": None,
            "status": "idle",
            "targets": {},
            "last_error": None,
        }

    def _write(self) -> None:
        _write_json_atomic(self.path, self.summary)

    def start(self, goal_text: str) -> None:
        self.summary.update(
            {
                "goal_text": goal_text,
                "structure_name": None,
                "started_at": int(time.time() * 1000),
                "finished_at": None,
                "status": "running",
                "targets": {},
                "last_error": None,
            }
        )
        self._write()

    def set_structure(self, structure_name: str) -> None:
        self.summary["structure_name"] = structure_name
        self._write()

    def ensure_target(self, target_id: str) -> Dict[str, Any]:
        targets = self.summary.setdefault("targets", {})
        if target_id not in targets:
            targets[target_id] = {
                "selected_blocks": [],
                "detection_cycles": 0,
                "stable_frames": 0,
                "pick_attempts": 0,
                "place_attempts": 0,
                "status": "pending",
                "last_error": None,
            }
        return targets[target_id]

    def record_detection(
        self,
        target_id: str,
        block_ref: Optional[Dict[str, Any]],
        detected_blocks: int,
        usable_candidates: int,
        stable_frames: int,
    ) -> None:
        target = self.ensure_target(target_id)
        target["detection_cycles"] += 1
        target["detected_blocks"] = detected_blocks
        target["usable_candidates"] = usable_candidates
        target["stable_frames"] = stable_frames
        if block_ref:
            selected = target["selected_blocks"]
            block_id = block_ref.get("block_id")
            if block_id and block_id not in selected:
                selected.append(block_id)
        self._write()

    def record_pick(self, target_id: str, block_ref: Dict[str, Any], ok: bool, error: Optional[Dict[str, Any]] = None) -> None:
        target = self.ensure_target(target_id)
        target["pick_attempts"] += 1
        if ok:
            target["status"] = "picked"
            target["last_error"] = None
        else:
            target["status"] = "pick_failed"
            target["last_error"] = error
        block_id = block_ref.get("block_id")
        if block_id and block_id not in target["selected_blocks"]:
            target["selected_blocks"].append(block_id)
        self._write()

    def record_place(self, target_id: str, ok: bool, error: Optional[Dict[str, Any]] = None) -> None:
        target = self.ensure_target(target_id)
        target["place_attempts"] += 1
        if ok:
            target["status"] = "placed"
            target["last_error"] = None
        else:
            target["status"] = "place_failed"
            target["last_error"] = error
        self._write()

    def record_inspection(self, target_id: str, inspection: Dict[str, Any]) -> None:
        target = self.ensure_target(target_id)
        target["inspection"] = dict(inspection)
        self._write()

    def mark_target(self, target_id: str, status: str, error: Optional[Dict[str, Any]] = None) -> None:
        target = self.ensure_target(target_id)
        target["status"] = status
        target["last_error"] = error
        self._write()

    def finish(self, status: str, error: Optional[Dict[str, Any]] = None) -> None:
        self.summary["status"] = status
        self.summary["finished_at"] = int(time.time() * 1000)
        self.summary["last_error"] = error
        self._write()

