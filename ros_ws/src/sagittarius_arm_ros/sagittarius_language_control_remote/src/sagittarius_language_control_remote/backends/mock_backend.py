from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..inspection import compare_structure_state, summarize_detected_blocks
from ..mapping import target_to_world
from ..schemas import BlockObservation, StructureSpec, ToolEnvelope
from ..state import clear_error, record_observation, set_error
from .base import BaseRobotBackend


class MockRobotBackend(BaseRobotBackend):
    def __init__(self, config: Dict[str, Any], state):
        super().__init__(config, state)
        self.cache_dir = Path(config["cache_dir"])
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.inventory: List[Dict[str, Any]] = [dict(item) for item in config["mock_inventory"]]
        self.placed_targets: Dict[str, Dict[str, Any]] = {}
        self.current_pose = "home"

    def _envelope(self, ok: bool, observation: Dict[str, Any], error_code: Optional[str] = None, retryable: bool = False) -> ToolEnvelope:
        if ok:
            clear_error(self.state)
        else:
            set_error(self.state, error_code or "unknown_error", observation.get("message", "operation_failed"))
        record_observation(self.state, observation)
        return ToolEnvelope(
            ok=ok,
            state=self.state.to_dict(),
            observation=observation,
            error_code=error_code,
            retryable=retryable,
        )

    def get_status(self) -> ToolEnvelope:
        return self._envelope(
            True,
            {
                "mode": "mock",
                "busy": self.state.busy,
                "held_block": self.state.held_block,
                "current_pose": self.current_pose,
                "inventory_count": len(self.inventory),
                "placed_targets": list(self.placed_targets.keys()),
            },
        )

    def move_named_pose(self, name: str) -> ToolEnvelope:
        if name not in self.config["named_poses"]:
            return self._envelope(False, {"message": "unknown named pose"}, "unknown_pose", False)
        self.current_pose = name
        self.state.phase = "pose:%s" % name
        return self._envelope(True, {"moved_to": name})

    def capture_frame(self) -> ToolEnvelope:
        frame_path = self.cache_dir / "mock_frame.ppm"
        frame_path.write_text("P3\n1 1\n255\n255 255 255\n", encoding="ascii")
        return self._envelope(
            True,
            {"frame_path": str(frame_path), "timestamp": "mock", "resolution": [1, 1]},
        )

    def detect_blocks(self) -> ToolEnvelope:
        observations = [
            BlockObservation(
                block_id=item["block_id"],
                color=item["color"],
                image_xy=None,
                world_xy=list(item["world_xy"]),
                confidence=0.99,
            ).to_dict()
            for item in self.inventory
        ]
        return self._envelope(True, {"blocks": observations, "summary": summarize_detected_blocks([BlockObservation(**item) for item in observations])})

    def inspect_structure(self, target_spec: StructureSpec) -> ToolEnvelope:
        result = compare_structure_state(target_spec, self.state.completed_targets, self.placed_targets)
        return self._envelope(True, result.to_dict())

    def _resolve_block(self, block_ref: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        world_xy = block_ref.get("world_xy") or []
        if block_ref.get("source") == "fixed_slot" and len(world_xy) >= 2:
            return {
                "block_id": str(block_ref.get("block_id") or "fixed-slot"),
                "color": str(block_ref.get("color") or "unknown"),
                "world_xy": [float(world_xy[0]), float(world_xy[1])],
                "source": "fixed_slot",
                "slot_name": block_ref.get("slot_name"),
            }
        if block_ref.get("block_id"):
            return next((item for item in self.inventory if item["block_id"] == block_ref["block_id"]), None)
        if block_ref.get("color"):
            return next((item for item in self.inventory if item["color"] == block_ref["color"]), None)
        return self.inventory[0] if self.inventory else None

    def pick_block(self, block_ref: Dict[str, Any]) -> ToolEnvelope:
        if self.state.held_block:
            return self._envelope(False, {"message": "gripper already holding a block"}, "already_holding", False)
        block = self._resolve_block(block_ref)
        if not block:
            return self._envelope(False, {"message": "block not found"}, "block_not_found", True)
        self.inventory = [item for item in self.inventory if item["block_id"] != block["block_id"]]
        self.state.held_block = block["block_id"]
        self.state.phase = "holding"
        return self._envelope(True, {"picked_block": block})

    def place_block(self, target_cell: Dict[str, Any]) -> ToolEnvelope:
        if not self.state.held_block:
            return self._envelope(False, {"message": "no block held"}, "no_block_held", False)
        self.placed_targets[target_cell["target_id"]] = {
            "layer": int(target_cell["layer"]),
            "row": int(target_cell["row"]),
            "col": int(target_cell["col"]),
            "block_id": self.state.held_block,
        }
        self.state.completed_targets.append(target_cell["target_id"])
        self.state.pending_targets = [item for item in self.state.pending_targets if item != target_cell["target_id"]]
        placed = self.state.held_block
        self.state.held_block = None
        self.state.phase = "placed"
        return self._envelope(True, {"placed_block": placed, "target_cell": target_cell})

    def abort(self) -> ToolEnvelope:
        self.state.phase = "aborted"
        self.current_pose = "home"
        return self._envelope(True, {"aborted": True})

