from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Optional

from ..logging_utils import get_logger, log_event
from ..placement import target_cell_to_world
from ..schemas import StructureSpec


def _tool_schema(name: str, description: str, properties: Dict[str, Any], required: Optional[List[str]] = None) -> Dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": required or [],
            "additionalProperties": False,
        },
    }


class ToolRegistry:
    def __init__(self, backend, config: dict):
        self.backend = backend
        self.config = config
        self.logger = get_logger("mcp_server")
        self.tools = {
            "robot.get_status": self.robot_get_status,
            "robot.move_named_pose": self.robot_move_named_pose,
            "camera.capture_frame": self.camera_capture_frame,
            "scene.detect_blocks": self.scene_detect_blocks,
            "scene.inspect_structure": self.scene_inspect_structure,
            "task.pick_block": self.task_pick_block,
            "task.place_block": self.task_place_block,
            "task.execute_step": self.task_execute_step,
            "task.abort": self.task_abort,
        }

    def list_tools(self) -> List[Dict[str, Any]]:
        return [
            _tool_schema("robot.get_status", "Return high-level robot status.", {}),
            _tool_schema(
                "robot.move_named_pose",
                "Move the arm to a safe, whitelisted named pose.",
                {"name": {"type": "string", "enum": sorted(self.config["named_poses"].keys())}},
                ["name"],
            ),
            _tool_schema("camera.capture_frame", "Capture the latest camera frame.", {}),
            _tool_schema("scene.detect_blocks", "Detect source blocks using HSV thresholds.", {}),
            _tool_schema(
                "scene.inspect_structure",
                "Inspect the current structure against a StructureSpec.",
                {"target_spec": {"type": "object"}},
                ["target_spec"],
            ),
            _tool_schema(
                "task.pick_block",
                "Pick a single source block, preferably by block_id.",
                {
                    "block_ref": {
                        "type": "object",
                        "properties": {
                            "block_id": {"type": "string"},
                            "color": {"type": "string"},
                        },
                    }
                },
                ["block_ref"],
            ),
            _tool_schema(
                "task.place_block",
                "Place the currently held block into a target grid cell.",
                {
                    "target_cell": {
                        "type": "object",
                        "properties": {
                            "target_id": {"type": "string"},
                            "layer": {"type": "integer"},
                            "row": {"type": "integer"},
                            "col": {"type": "integer"}
                        },
                    }
                },
                ["target_cell"],
            ),
            _tool_schema(
                "task.execute_step",
                "Execute one atomic high-level step: pick, place, observe, or verify.",
                {
                    "step": {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "enum": ["pick", "place", "observe", "verify"]},
                            "block_ref": {"type": "object"},
                            "target_cell": {"type": "object"},
                            "target_spec": {"type": "object"},
                            "pose": {"type": "string"}
                        }
                    }
                },
                ["step"],
            ),
            _tool_schema("task.abort", "Abort the current task and move to safety.", {}),
        ]

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        handler = self.tools.get(name)
        if not handler:
            raise KeyError("Unknown tool: %s" % name)
        started = time.perf_counter()
        log_event(self.logger, logging.INFO, "tool.execute.started", tool=name, arguments=arguments)
        try:
            result = handler(arguments or {})
        except Exception as exc:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            log_event(self.logger, logging.ERROR, "tool.execute.failed", tool=name, duration_ms=duration_ms, error=str(exc))
            raise
        payload = result.to_dict()
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        log_event(
            self.logger,
            logging.INFO,
            "tool.execute.finished",
            tool=name,
            duration_ms=duration_ms,
            ok=payload["ok"],
            error_code=payload.get("error_code"),
        )
        return {
            "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=True)}],
            "structuredContent": payload,
            "isError": not payload["ok"],
        }

    def robot_get_status(self, _: Dict[str, Any]):
        return self.backend.get_status()

    def robot_move_named_pose(self, args: Dict[str, Any]):
        return self.backend.move_named_pose(args["name"])

    def camera_capture_frame(self, _: Dict[str, Any]):
        return self.backend.capture_frame()

    def scene_detect_blocks(self, _: Dict[str, Any]):
        return self.backend.detect_blocks()

    def scene_inspect_structure(self, args: Dict[str, Any]):
        target_spec = StructureSpec.from_dict(args["target_spec"])
        self.backend.state.pending_targets = [
            block.target_id for block in target_spec.blocks if block.target_id not in self.backend.state.completed_targets
        ]
        return self.backend.inspect_structure(target_spec)

    def task_pick_block(self, args: Dict[str, Any]):
        return self.backend.pick_block(args["block_ref"])

    def task_place_block(self, args: Dict[str, Any]):
        target_cell = dict(args["target_cell"])
        target_cell["world"] = target_cell_to_world(self.config, target_cell)
        return self.backend.place_block(target_cell)

    def task_execute_step(self, args: Dict[str, Any]):
        step = args["step"]
        step_type = step["type"]
        if step_type == "pick":
            return self.backend.pick_block(step["block_ref"])
        if step_type == "place":
            return self.task_place_block({"target_cell": step["target_cell"]})
        if step_type == "observe":
            pose = step.get("pose", "search")
            move = self.backend.move_named_pose(pose)
            if not move.ok:
                return move
            return self.backend.capture_frame()
        if step_type == "verify":
            return self.backend.inspect_structure(StructureSpec.from_dict(step["target_spec"]))
        raise KeyError("Unsupported step type: %s" % step_type)

    def task_abort(self, _: Dict[str, Any]):
        return self.backend.abort()

