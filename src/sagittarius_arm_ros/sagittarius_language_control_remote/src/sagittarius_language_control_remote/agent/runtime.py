from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..area_slots import configured_area_slot_names, fixed_slot_block_ref, missing_area_slot_names
from ..cli_utils import strip_ros_special_args
from ..errors import PlanningError, UnsupportedStructureError, ValidationError
from ..logging_utils import configure_logging, get_logger, log_event, timed_operation
from ..llm_config import apply_llm_config
from ..mcp.client import InProcessMcpClient, SubprocessMcpClient
from ..planner import compile_structure_text, compile_structure_with_fallback
from ..run_summary import RunSummaryStore
from ..runtime_state import RuntimeStateStore
from ..settings import load_config
from ..validator import validate_structure
from .openai_compat import OpenAICompatiblePlanner


class BlockStackingAgentRuntime:
    def __init__(self, config: Optional[dict] = None, client=None):
        self.config = config or load_config()
        self.client = client or SubprocessMcpClient(self.config["backend_mode"])
        self.planner = OpenAICompatiblePlanner()
        self.logger = get_logger("agent")
        self.execution_config = self.config.get("execution", {})
        self.selection_config = self.config.get("selection", {})
        self.motion_config = self.config.get("motion", {})
        self.stability_config = self.config.get("vision", {}).get("stability", {})
        self.runtime_state_store = RuntimeStateStore(Path(self.config["cache_dir"]))
        self.summary_store = RunSummaryStore(Path(self.config["cache_dir"]))
        self._used_fixed_source_slots = set()
        log_event(
            self.logger,
            logging.INFO,
            "runtime.initialized",
            backend_mode=self.config["backend_mode"],
            deployment_mode=self.config.get("deployment", {}).get("mode"),
            robot_name=self.config.get("robot_name"),
        )
        self._update_runtime_state(
            phase="initialized",
            goal_text=None,
            current_target_id=None,
            selected_block=None,
            completed_count=0,
            target_count=0,
            last_error=None,
            detected_blocks=0,
            usable_candidates=0,
        )

    def close(self) -> None:
        self.client.close()

    def _update_runtime_state(self, **fields: Any) -> Dict[str, Any]:
        return self.runtime_state_store.update(**fields)

    def _preferred_pick_pose(self) -> str:
        return self.execution_config.get("pre_pick_pose", "search")

    def _preferred_detect_pose(self) -> str:
        return self.motion_config.get("detect_approach_pose", self._preferred_pick_pose())

    def _preferred_observe_pose(self) -> str:
        return self.execution_config.get("post_place_observe_pose", "observe_left")

    def _preferred_verify_pose(self) -> str:
        return self.motion_config.get("verify_pose", self._preferred_observe_pose())

    def _place_retry_limit(self) -> int:
        return int(self.motion_config.get("place_retry_limit", 1))

    def _fixed_source_fallback_enabled(self) -> bool:
        area_slots = self.config.get("area_slots", {}) or {}
        return bool(area_slots.get("enabled", False) and area_slots.get("allow_fixed_source_fallback", False))

    def _configured_source_slot_names(self) -> List[str]:
        return configured_area_slot_names(self.config, "source_slots")

    def _fixed_source_capacity(self) -> int:
        missing = set(missing_area_slot_names(self.config, "source_slots"))
        return len([name for name in self._configured_source_slot_names() if name not in missing])

    def _max_image_delta(self) -> float:
        return float(self.stability_config.get("max_image_delta_px", 8))

    def _max_world_delta(self) -> float:
        return float(self.stability_config.get("max_world_delta_m", 0.01))

    def _move_to_pose(self, pose_name: str, phase: str) -> Dict[str, Any]:
        response = self.client.call_tool("robot.move_named_pose", {"name": pose_name})
        content = response["structuredContent"]
        if not content["ok"]:
            observation = content.get("observation", {})
            action_result = observation.get("action_result", {})
            log_event(
                self.logger,
                logging.ERROR,
                "robot.move_named_pose.failed",
                phase=phase,
                pose=pose_name,
                error_code=content.get("error_code"),
                result_code=action_result.get("code"),
                result_label=action_result.get("label"),
                failure_message=observation.get("message"),
            )
            raise PlanningError("Failed to move to pose %s during %s." % (pose_name, phase))
        log_event(self.logger, logging.INFO, "robot.move_named_pose.finished", pose=pose_name, phase=phase)
        return response

    def _observe_blocks(self, phase: str, target_id: Optional[str] = None, cycle: Optional[int] = None) -> Dict[str, Any]:
        detections = self.client.call_tool("scene.detect_blocks", {})
        blocks = detections["structuredContent"]["observation"].get("blocks", [])
        log_event(
            self.logger,
            logging.INFO,
            "scene.detect_blocks.finished",
            phase=phase,
            target_id=target_id,
            cycle=cycle,
            detected_blocks=len(blocks),
        )
        return detections

    def _detect_blocks_from_pose(self, pose_name: str, phase: str, target_id: Optional[str] = None) -> Dict[str, Any]:
        self._move_to_pose(pose_name, phase)
        return self._observe_blocks(phase, target_id)

    def _target_zone_bounds(self, spec_dict: Dict[str, Any]) -> Tuple[float, float, float, float]:
        grid = spec_dict["grid"]
        margin = float(self.selection_config.get("target_zone_margin", 0.03))
        origin_x = float(grid["origin_world"][0])
        origin_y = float(grid["origin_world"][1])
        cell_size = float(grid["cell_size"])
        width = float(self.selection_config.get("target_zone_cols", self.config["workspace"]["max_cols"])) * cell_size
        height = float(self.selection_config.get("target_zone_rows", self.config["workspace"]["max_rows"])) * cell_size
        x_end = origin_x + width
        y_end = origin_y + height
        return (
            min(origin_x, x_end) - margin,
            max(origin_x, x_end) + margin,
            min(origin_y, y_end) - margin,
            max(origin_y, y_end) + margin,
        )

    def _target_zone_center(self, spec_dict: Dict[str, Any]) -> Tuple[float, float]:
        x_min, x_max, y_min, y_max = self._target_zone_bounds(spec_dict)
        return (x_min + x_max) / 2.0, (y_min + y_max) / 2.0

    def _block_in_target_zone(self, block: Dict[str, Any], spec_dict: Dict[str, Any]) -> bool:
        world_xy = block.get("world_xy") or []
        if len(world_xy) < 2:
            return False
        x_min, x_max, y_min, y_max = self._target_zone_bounds(spec_dict)
        return x_min <= float(world_xy[0]) <= x_max and y_min <= float(world_xy[1]) <= y_max

    def _block_in_source_zone(self, block: Dict[str, Any]) -> bool:
        source_zone = self.config.get("zones", {}).get("source_zone", {})
        if not source_zone.get("enabled", False):
            return True
        world_xy = block.get("world_xy") or []
        if len(world_xy) < 2:
            return False
        x = float(world_xy[0])
        y = float(world_xy[1])
        return (
            float(source_zone["x_min"]) <= x <= float(source_zone["x_max"])
            and float(source_zone["y_min"]) <= y <= float(source_zone["y_max"])
        )

    def _block_near_source_zone_edge(self, block: Dict[str, Any]) -> bool:
        source_zone = self.config.get("zones", {}).get("source_zone", {})
        if not source_zone.get("enabled", False):
            return False
        world_xy = block.get("world_xy") or []
        if len(world_xy) < 2:
            return False
        margin = float(self.selection_config.get("source_zone_edge_margin", 0.01))
        x = float(world_xy[0])
        y = float(world_xy[1])
        return (
            abs(x - float(source_zone["x_min"])) < margin
            or abs(x - float(source_zone["x_max"])) < margin
            or abs(y - float(source_zone["y_min"])) < margin
            or abs(y - float(source_zone["y_max"])) < margin
        )

    def _candidate_rejection_reason(
        self,
        block: Dict[str, Any],
        spec_dict: Dict[str, Any],
        failed_blocks: Sequence[Dict[str, Any]],
    ) -> Optional[str]:
        if not self._block_in_source_zone(block):
            return "outside_source_zone"
        if self.selection_config.get("exclude_target_zone", True) and self._block_in_target_zone(block, spec_dict):
            return "inside_build_zone"
        if self._block_near_source_zone_edge(block):
            return "near_source_edge"
        if self.selection_config.get("blacklist_failed_blocks", True) and self._is_failed_nearby(block, failed_blocks):
            return "near_failed_pick"
        return None

    def _annotate_candidates(
        self,
        blocks: Sequence[Dict[str, Any]],
        spec_dict: Dict[str, Any],
        failed_blocks: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        annotations: List[Dict[str, Any]] = []
        for block in blocks:
            annotations.append(
                {
                    "block_id": block.get("block_id"),
                    "color": block.get("color"),
                    "status": "usable" if self._candidate_rejection_reason(block, spec_dict, failed_blocks) is None else "rejected",
                    "reason": self._candidate_rejection_reason(block, spec_dict, failed_blocks),
                    "image_xy": list(block.get("image_xy") or []),
                    "world_xy": list(block.get("world_xy") or []),
                }
            )
        return annotations

    def _filter_candidate_blocks(
        self,
        blocks: Sequence[Dict[str, Any]],
        spec_dict: Dict[str, Any],
        failed_blocks: Sequence[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        filtered: List[Dict[str, Any]] = []
        for block in blocks:
            if self._candidate_rejection_reason(block, spec_dict, failed_blocks) is not None:
                continue
            filtered.append(block)
        return filtered

    def _candidate_score(self, block: Dict[str, Any], target: Dict[str, Any], spec_dict: Dict[str, Any]) -> Tuple[int, float, float]:
        required_color = target.get("required_color")
        color_match = 1 if required_color and block.get("color") == required_color else 0
        source_zone = self.config.get("zones", {}).get("source_zone", {})
        world_xy = block.get("world_xy") or [0.0, 0.0]
        if source_zone.get("enabled", False):
            center_x = (float(source_zone["x_min"]) + float(source_zone["x_max"])) / 2.0
            center_y = (float(source_zone["y_min"]) + float(source_zone["y_max"])) / 2.0
        else:
            center_x, center_y = self._target_zone_center(spec_dict)
        distance = -math.hypot(float(world_xy[0]) - center_x, float(world_xy[1]) - center_y) if len(world_xy) >= 2 else float("-inf")
        confidence = float(block.get("confidence", 0.0))
        return color_match, distance, confidence

    def _block_ref_from_observation(self, block: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "block_id": block["block_id"],
            "color": block["color"],
            "image_xy": list(block.get("image_xy") or []),
            "world_xy": list(block.get("world_xy") or []),
            "confidence": float(block.get("confidence", 0.0)),
        }

    def _candidate_id_list(self, block_refs: Sequence[Dict[str, Any]]) -> List[str]:
        return sorted({str(block.get("block_id")) for block in block_refs if block.get("block_id")})

    def _block_matches_reference(self, block: Dict[str, Any], reference: Dict[str, Any]) -> bool:
        if reference.get("color") and block.get("color") != reference.get("color"):
            return False
        reference_image = reference.get("image_xy") or []
        candidate_image = block.get("image_xy") or []
        if reference_image and candidate_image:
            if abs(float(reference_image[0]) - float(candidate_image[0])) > self._max_image_delta():
                return False
            if abs(float(reference_image[1]) - float(candidate_image[1])) > self._max_image_delta():
                return False
        reference_world = reference.get("world_xy") or []
        candidate_world = block.get("world_xy") or []
        if reference_world and candidate_world:
            if abs(float(reference_world[0]) - float(candidate_world[0])) > self._max_world_delta():
                return False
            if abs(float(reference_world[1]) - float(candidate_world[1])) > self._max_world_delta():
                return False
        return True

    def _block_distance_from_reference(self, block: Dict[str, Any], reference: Dict[str, Any]) -> float:
        image_distance = 0.0
        reference_image = reference.get("image_xy") or []
        candidate_image = block.get("image_xy") or []
        if reference_image and candidate_image:
            image_distance = math.hypot(
                float(reference_image[0]) - float(candidate_image[0]),
                float(reference_image[1]) - float(candidate_image[1]),
            )
        world_distance = 0.0
        reference_world = reference.get("world_xy") or []
        candidate_world = block.get("world_xy") or []
        if reference_world and candidate_world:
            world_distance = math.hypot(
                float(reference_world[0]) - float(candidate_world[0]),
                float(reference_world[1]) - float(candidate_world[1]),
            )
        return image_distance + world_distance * 1000.0

    def _is_failed_nearby(self, block: Dict[str, Any], failed_blocks: Sequence[Dict[str, Any]]) -> bool:
        return any(self._block_matches_reference(block, failed_block) for failed_block in failed_blocks)

    def _select_candidate_from_blocks(
        self,
        target: Dict[str, Any],
        candidates: Sequence[Dict[str, Any]],
        spec_dict: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        if not candidates:
            return None
        return max(candidates, key=lambda block: self._candidate_score(block, target, spec_dict))

    def _select_block(
        self,
        target: Dict[str, Any],
        detections: Dict[str, Any],
        spec_dict: Dict[str, Any],
        failed_blocks: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Any]]:
        blocks = detections["structuredContent"]["observation"].get("blocks", [])
        candidates = self._filter_candidate_blocks(blocks, spec_dict, failed_blocks or [])
        selected = self._select_candidate_from_blocks(target, candidates, spec_dict)
        if selected:
            return self._block_ref_from_observation(selected)
        return None

    def _fixed_slot_matches_target(self, slot_name: str, target: Dict[str, Any]) -> bool:
        slot_ref = fixed_slot_block_ref(self.config, slot_name)
        if not slot_ref:
            return False
        required_color = target.get("required_color")
        if required_color and slot_ref.get("color") not in {required_color, "unknown"}:
            return False
        return True

    def _fixed_slot_is_failed_nearby(self, slot_ref: Dict[str, Any], failed_blocks: Sequence[Dict[str, Any]]) -> bool:
        return any(
            failed_block.get("slot_name") == slot_ref.get("slot_name")
            or self._block_matches_reference(slot_ref, failed_block)
            for failed_block in failed_blocks
        )

    def _select_fixed_source_slot(
        self,
        target: Dict[str, Any],
        failed_blocks: Sequence[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        if not self._fixed_source_fallback_enabled():
            return None
        missing_slots = missing_area_slot_names(self.config, "source_slots")
        if missing_slots:
            log_event(
                self.logger,
                logging.WARNING,
                "area_slots.missing_source_slots",
                missing_slots=missing_slots,
            )
        for slot_name in self._configured_source_slot_names():
            if slot_name in missing_slots:
                continue
            if slot_name in self._used_fixed_source_slots:
                continue
            if not self._fixed_slot_matches_target(slot_name, target):
                continue
            slot_ref = fixed_slot_block_ref(self.config, slot_name, target.get("required_color"))
            if not slot_ref:
                continue
            if self._fixed_slot_is_failed_nearby(slot_ref, failed_blocks):
                continue
            return slot_ref
        return None

    def _find_anchor_candidate(self, anchor_block: Dict[str, Any], candidates: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        matching_candidates = [block for block in candidates if self._block_matches_reference(block, anchor_block)]
        if not matching_candidates:
            return None
        return min(matching_candidates, key=lambda block: self._block_distance_from_reference(block, anchor_block))

    def _history_is_stable(self, history: Sequence[Dict[str, Any]]) -> bool:
        required_frames = int(self.stability_config.get("required_frames", 3))
        if len(history) < required_frames:
            return False
        colors = {item.get("color") for item in history}
        if len(colors) > 1:
            return False

        image_points = [item.get("image_xy") for item in history if item.get("image_xy")]
        if image_points:
            xs = [float(point[0]) for point in image_points]
            ys = [float(point[1]) for point in image_points]
            if max(xs) - min(xs) > self._max_image_delta() or max(ys) - min(ys) > self._max_image_delta():
                return False

        world_points = [item.get("world_xy") for item in history if item.get("world_xy")]
        if world_points:
            xs = [float(point[0]) for point in world_points]
            ys = [float(point[1]) for point in world_points]
            if max(xs) - min(xs) > self._max_world_delta() or max(ys) - min(ys) > self._max_world_delta():
                return False
        return True

    def _record_detection_state(
        self,
        target_id: str,
        block_ref: Optional[Dict[str, Any]],
        detected_blocks: int,
        usable_candidates: int,
        stable_frames: int,
        candidate_annotations: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self._update_runtime_state(
            phase="scene.detect_blocks",
            current_target_id=target_id,
            detected_blocks=detected_blocks,
            usable_candidates=usable_candidates,
            selected_block=block_ref,
            stable_frames=stable_frames,
            candidate_annotations=candidate_annotations or [],
        )
        self.summary_store.record_detection(target_id, block_ref, detected_blocks, usable_candidates, stable_frames)

    def acquire_stable_block(
        self,
        target: Dict[str, Any],
        spec_dict: Dict[str, Any],
        failed_blocks: Sequence[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        pose_name = self._preferred_detect_pose()
        self._move_to_pose(pose_name, "pre_pick_detection")
        required_frames = int(self.stability_config.get("required_frames", 3))
        max_wait_cycles = int(self.stability_config.get("max_wait_cycles", 5))
        history: List[Dict[str, Any]] = []
        anchor_block: Optional[Dict[str, Any]] = None

        for cycle in range(1, max_wait_cycles + 1):
            detections = self._observe_blocks("pre_pick_detection", target["target_id"], cycle)
            detected_blocks = detections["structuredContent"]["observation"].get("blocks", [])
            filtered_candidates = self._filter_candidate_blocks(detected_blocks, spec_dict, failed_blocks)
            candidate_annotations = self._annotate_candidates(detected_blocks, spec_dict, failed_blocks)
            selected_observation: Optional[Dict[str, Any]] = None
            tracking_state = "no_candidate"
            tracking_reset_reason: Optional[str] = None
            previous_anchor_block = anchor_block

            if anchor_block:
                selected_observation = self._find_anchor_candidate(anchor_block, filtered_candidates)
                if selected_observation:
                    tracking_state = "anchor_continued"
                else:
                    tracking_state = "anchor_reset"
                    tracking_reset_reason = "anchor_lost_or_jump"
                    history = []

            if selected_observation is None:
                selected_observation = self._select_candidate_from_blocks(target, filtered_candidates, spec_dict)
                if selected_observation and tracking_state == "no_candidate":
                    tracking_state = "anchor_selected"

            block_ref = self._block_ref_from_observation(selected_observation) if selected_observation else None
            stable_frames = 0
            is_stable = False

            if selected_observation:
                if anchor_block is None:
                    history = []
                history.append(selected_observation)
                history = history[-required_frames:]
                anchor_block = selected_observation
                is_stable = self._history_is_stable(history)
                stable_frames = len(history)
            else:
                history = []
                anchor_block = None

            self._record_detection_state(
                target["target_id"],
                block_ref,
                len(detected_blocks),
                len(filtered_candidates),
                stable_frames,
                candidate_annotations,
            )
            log_event(
                self.logger,
                logging.INFO,
                "target.detected_blocks",
                target_id=target["target_id"],
                detected_blocks=len(detected_blocks),
                usable_candidates=len(filtered_candidates),
                selected_block=block_ref,
                failed_block_ids=self._candidate_id_list(failed_blocks),
                stable_frames=stable_frames,
                cycle=cycle,
                tracking_state=tracking_state,
                tracking_reset_reason=tracking_reset_reason,
            )
            if tracking_reset_reason:
                log_event(
                    self.logger,
                    logging.INFO,
                    "target.stability_reset",
                    target_id=target["target_id"],
                    cycle=cycle,
                    reason=tracking_reset_reason,
                    previous_block=previous_anchor_block["block_id"] if previous_anchor_block else None,
                    next_block=block_ref["block_id"] if block_ref else None,
                )
            if block_ref and is_stable and stable_frames >= required_frames:
                return {
                    "block_ref": block_ref,
                    "observation": selected_observation,
                    "stable_frames": stable_frames,
                    "cycle": cycle,
                }
        fixed_slot_ref = self._select_fixed_source_slot(target, failed_blocks)
        if fixed_slot_ref:
            self._record_detection_state(
                target["target_id"],
                fixed_slot_ref,
                0,
                1,
                0,
                [
                    {
                        "block_id": fixed_slot_ref["block_id"],
                        "color": fixed_slot_ref.get("color"),
                        "status": "usable",
                        "reason": None,
                        "image_xy": [],
                        "world_xy": list(fixed_slot_ref.get("world_xy") or []),
                        "source": "fixed_slot",
                        "slot_name": fixed_slot_ref.get("slot_name"),
                    }
                ],
            )
            log_event(
                self.logger,
                logging.INFO,
                "target.fixed_source_slot_selected",
                target_id=target["target_id"],
                slot_name=fixed_slot_ref.get("slot_name"),
                block_ref=fixed_slot_ref,
            )
            return {
                "block_ref": fixed_slot_ref,
                "observation": dict(fixed_slot_ref),
                "stable_frames": 0,
                "cycle": max_wait_cycles,
                "source": "fixed_slot",
            }
        return None

    def attempt_pick(self, target: Dict[str, Any], block_ref: Dict[str, Any], attempt: int) -> Dict[str, Any]:
        self._update_runtime_state(
            phase="task.pick_block.attempt",
            current_target_id=target["target_id"],
            selected_block=block_ref,
            last_error=None,
        )
        log_event(
            self.logger,
            logging.INFO,
            "task.pick_block.attempt",
            target_id=target["target_id"],
            attempt=attempt,
            max_attempts=self.config["retry_policy"]["pick_retries"] + 1,
            block_ref=block_ref,
        )
        response = self.client.call_tool("task.pick_block", {"block_ref": block_ref})
        content = response["structuredContent"]
        if content["ok"]:
            picked_block = content["observation"].get("picked_block")
            if block_ref.get("source") == "fixed_slot" and block_ref.get("slot_name"):
                self._used_fixed_source_slots.add(str(block_ref["slot_name"]))
            self.summary_store.record_pick(target["target_id"], block_ref, True)
            self._update_runtime_state(
                phase="task.pick_block.finished",
                current_target_id=target["target_id"],
                selected_block=picked_block,
                last_error=None,
            )
            log_event(
                self.logger,
                logging.INFO,
                "task.pick_block.finished",
                target_id=target["target_id"],
                picked_block=picked_block,
            )
        else:
            action_result = content["observation"].get("action_result", {})
            error_info = {
                "code": content.get("error_code"),
                "message": content["observation"].get("message"),
                "result_label": action_result.get("label"),
            }
            self.summary_store.record_pick(target["target_id"], block_ref, False, error_info)
            self._update_runtime_state(
                phase="task.pick_block.retryable_failure",
                current_target_id=target["target_id"],
                selected_block=block_ref,
                last_error=error_info,
            )
            log_event(
                self.logger,
                logging.WARNING,
                "task.pick_block.retryable_failure",
                target_id=target["target_id"],
                attempt=attempt,
                error_code=content.get("error_code"),
                result_code=action_result.get("code"),
                result_label=action_result.get("label"),
                failure_message=content["observation"].get("message"),
            )
        return response

    def recover_from_pick_failure(
        self,
        target: Dict[str, Any],
        block_ref: Dict[str, Any],
        block_observation: Optional[Dict[str, Any]],
        pick_response: Dict[str, Any],
        failed_blocks: List[Dict[str, Any]],
        failures: int,
        pick_attempts: int,
    ) -> List[Dict[str, Any]]:
        content = pick_response["structuredContent"]
        if (
            self.selection_config.get("blacklist_failed_blocks", True)
            and block_ref.get("block_id")
            and content.get("error_code") in {"action_result_3", "action_result_4"}
        ):
            failed_reference = dict(block_observation or block_ref)
            if not any(self._block_matches_reference(failed_reference, existing) for existing in failed_blocks):
                failed_blocks.append(failed_reference)
        if pick_attempts > self.config["retry_policy"]["pick_retries"] or failures >= self.config["retry_policy"]["global_failures"]:
            self.client.call_tool("task.abort", {})
            self._update_runtime_state(
                phase="goal.aborted",
                current_target_id=target["target_id"],
                last_error={"code": "pick_retries_exhausted", "message": "Pick retries exhausted."},
            )
            self.summary_store.mark_target(
                target["target_id"],
                "aborted",
                {"code": "pick_retries_exhausted", "message": "Pick retries exhausted."},
            )
            raise PlanningError("Pick retries exhausted.")
        if self.execution_config.get("reobserve_before_retry", True):
            log_event(
                self.logger,
                logging.INFO,
                "task.pick_block.reobserve_requested",
                target_id=target["target_id"],
                next_pose=self._preferred_detect_pose(),
            )
        return failed_blocks

    def recover_from_place_failure(
        self,
        target: Dict[str, Any],
        spec_dict: Dict[str, Any],
        place_response: Dict[str, Any],
        attempt: int,
    ) -> str:
        self._move_to_pose(self._preferred_verify_pose(), "place_failure_observe")
        inspect_response = self.client.call_tool("scene.inspect_structure", {"target_spec": spec_dict})
        observation = inspect_response["structuredContent"]["observation"]
        self.summary_store.record_inspection(target["target_id"], observation)
        self._update_runtime_state(
            phase="task.place_block.recovery_inspect",
            current_target_id=target["target_id"],
            last_error={
                "code": place_response["structuredContent"].get("error_code"),
                "message": place_response["structuredContent"]["observation"].get("message"),
            },
        )
        target_missing = target["target_id"] in observation.get("missing_blocks", [])
        still_holding = bool(place_response["structuredContent"].get("state", {}).get("held_block"))
        if target_missing and still_holding and attempt <= self._place_retry_limit():
            log_event(
                self.logger,
                logging.INFO,
                "task.place_block.retry_requested",
                target_id=target["target_id"],
                attempt=attempt,
            )
            return "retry"
        return "abort"

    def attempt_place(self, target: Dict[str, Any], spec_dict: Dict[str, Any]) -> Dict[str, Any]:
        max_attempts = self._place_retry_limit() + 1
        last_response: Optional[Dict[str, Any]] = None
        for attempt in range(1, max_attempts + 1):
            self._update_runtime_state(
                phase="task.place_block.started",
                current_target_id=target["target_id"],
            )
            log_event(
                self.logger,
                logging.INFO,
                "task.place_block.started",
                target_id=target["target_id"],
                attempt=attempt,
                max_attempts=max_attempts,
            )
            response = self.client.call_tool(
                "task.place_block",
                {
                    "target_cell": {
                        "target_id": target["target_id"],
                        "layer": target["layer"],
                        "row": target["row"],
                        "col": target["col"],
                    }
                },
            )
            last_response = response
            content = response["structuredContent"]
            if content["ok"]:
                self.summary_store.record_place(target["target_id"], True)
                self._update_runtime_state(
                    phase="task.place_block.finished",
                    current_target_id=target["target_id"],
                    last_error=None,
                )
                log_event(
                    self.logger,
                    logging.INFO,
                    "task.place_block.finished",
                    target_id=target["target_id"],
                    target_cell=content["observation"].get("target_cell"),
                    attempt=attempt,
                )
                return response

            action_result = content["observation"].get("action_result", {})
            error_info = {
                "code": content.get("error_code"),
                "message": content["observation"].get("message"),
                "result_label": action_result.get("label"),
            }
            self.summary_store.record_place(target["target_id"], False, error_info)
            self._update_runtime_state(
                phase="task.place_block.failed",
                current_target_id=target["target_id"],
                last_error=error_info,
            )
            log_event(
                self.logger,
                logging.WARNING,
                "task.place_block.failed",
                target_id=target["target_id"],
                error_code=content.get("error_code"),
                result_code=action_result.get("code"),
                result_label=action_result.get("label"),
                failure_message=content["observation"].get("message"),
                attempt=attempt,
            )
            recovery_action = self.recover_from_place_failure(target, spec_dict, response, attempt)
            if recovery_action == "retry":
                continue
            self.client.call_tool("task.abort", {})
            self._update_runtime_state(
                phase="goal.aborted",
                current_target_id=target["target_id"],
                last_error={"code": "place_failed_after_retries", "message": "Place failed after recovery attempts."},
            )
            self.summary_store.mark_target(
                target["target_id"],
                "aborted",
                {"code": "place_failed_after_retries", "message": "Place failed after recovery attempts."},
            )
            raise PlanningError("Place failed after recovery attempts.")
        if last_response is None:
            raise PlanningError("Place was never attempted.")
        return last_response

    def verify_target_result(self, target: Dict[str, Any], spec_dict: Dict[str, Any]) -> Dict[str, Any]:
        self._move_to_pose(self._preferred_verify_pose(), "post_place_observe")
        inspect_response = self.client.call_tool("scene.inspect_structure", {"target_spec": spec_dict})
        observation = inspect_response["structuredContent"]["observation"]
        self.summary_store.record_inspection(target["target_id"], observation)
        self._update_runtime_state(
            phase="scene.inspect_structure.finished",
            current_target_id=target["target_id"],
            last_error=None,
        )
        log_event(
            self.logger,
            logging.INFO,
            "scene.inspect_structure.finished",
            target_id=target["target_id"],
            is_complete=observation.get("is_complete"),
            missing_blocks=observation.get("missing_blocks"),
            misplaced_blocks=observation.get("misplaced_blocks"),
            recommended_fix=observation.get("recommended_fix"),
        )
        return inspect_response

    def build_structure_spec(self, goal_text: str) -> Dict[str, Any]:
        self._update_runtime_state(phase="build_structure_spec", goal_text=goal_text, last_error=None)
        with timed_operation(self.logger, "build_structure_spec", goal_text=goal_text):
            try:
                spec = compile_structure_text(goal_text, self.config)
                log_event(
                    self.logger,
                    logging.INFO,
                    "planner.rule_based_spec",
                    structure_name=spec.name,
                    target_count=len(spec.blocks),
                )
            except UnsupportedStructureError:
                if not self.planner.is_enabled():
                    log_event(self.logger, logging.ERROR, "planner.unsupported_without_fallback", goal_text=goal_text)
                    raise
                log_event(self.logger, logging.INFO, "planner.fallback_requested", goal_text=goal_text)
                llm_spec = self.planner.plan_structure(goal_text, self.config)
                spec = compile_structure_with_fallback(goal_text, self.config, llm_spec)
                log_event(
                    self.logger,
                    logging.INFO,
                    "planner.fallback_spec",
                    structure_name=spec.name,
                    target_count=len(spec.blocks),
                )

            detected = self._detect_blocks_from_pose(self._preferred_detect_pose(), "build_structure_spec")
        blocks = detected["structuredContent"]["observation"].get("blocks", [])
        fixed_source_capacity = self._fixed_source_capacity() if self._fixed_source_fallback_enabled() else 0
        available_blocks = max(len(blocks), fixed_source_capacity)
        log_event(
            self.logger,
            logging.INFO,
            "scene.detect_blocks.summary",
            detected_blocks=len(blocks),
            fixed_source_slots=fixed_source_capacity,
            available_blocks=available_blocks,
        )
        validate_structure(spec, self.config["workspace"], available_blocks)
        self._update_runtime_state(
            phase="build_structure_spec.finished",
            detected_blocks=len(blocks),
            usable_candidates=available_blocks,
            target_count=len(spec.blocks),
        )
        self.summary_store.set_structure(spec.name)
        log_event(
            self.logger,
            logging.INFO,
            "structure.validated",
            structure_name=spec.name,
            required_blocks=len(spec.blocks),
            available_blocks=available_blocks,
        )
        return spec.to_dict()

    def execute_structure(self, spec_dict: Dict[str, Any]) -> Dict[str, Any]:
        max_pick_retries = self.config["retry_policy"]["pick_retries"]
        max_repairs = self.config["retry_policy"]["repair_retries_per_target"]
        max_global_failures = self.config["retry_policy"]["global_failures"]
        spec = dict(spec_dict)
        self._used_fixed_source_slots = set()
        targets = sorted(spec["blocks"], key=lambda item: item["placement_order"])
        failures = 0
        results = []

        log_event(
            self.logger,
            logging.INFO,
            "execute_structure.started",
            structure_name=spec.get("name"),
            target_count=len(targets),
            pick_retries=max_pick_retries,
            repair_retries=max_repairs,
            global_failures=max_global_failures,
            place_retry_limit=self._place_retry_limit(),
        )
        self._update_runtime_state(
            phase="execute_structure.started",
            target_count=len(targets),
            completed_count=0,
            current_target_id=None,
            selected_block=None,
            last_error=None,
        )

        for target in targets:
            repaired = 0
            step_complete = False
            failed_blocks: List[Dict[str, Any]] = []
            pick_attempts = 0
            self.summary_store.ensure_target(target["target_id"])
            self._update_runtime_state(
                phase="target.started",
                current_target_id=target["target_id"],
                completed_count=len(results),
                selected_block=None,
                last_error=None,
            )
            log_event(
                self.logger,
                logging.INFO,
                "target.started",
                target_id=target["target_id"],
                layer=target["layer"],
                row=target["row"],
                col=target["col"],
                placement_order=target["placement_order"],
            )

            while not step_complete:
                stable_candidate = self.acquire_stable_block(target, spec, failed_blocks)
                if not stable_candidate:
                    failures += 1
                    self.summary_store.mark_target(
                        target["target_id"],
                        "no_stable_source_block",
                        {"code": "no_stable_source_block", "message": "No stable source block was detected."},
                    )
                    log_event(
                        self.logger,
                        logging.WARNING,
                        "target.no_suitable_block",
                        target_id=target["target_id"],
                        failures=failures,
                    )
                    if failures >= max_global_failures:
                        self.client.call_tool("task.abort", {})
                        self._update_runtime_state(
                            phase="goal.aborted",
                            current_target_id=target["target_id"],
                            last_error={"code": "no_suitable_source_blocks", "message": "No stable source blocks were detected."},
                        )
                        self.summary_store.mark_target(
                            target["target_id"],
                            "aborted",
                            {"code": "no_suitable_source_blocks", "message": "No stable source blocks were detected."},
                        )
                        raise PlanningError("No stable source blocks were detected.")
                    continue

                block_ref = stable_candidate["block_ref"]
                pick_attempts += 1
                pick_response = self.attempt_pick(target, block_ref, pick_attempts)
                if not pick_response["structuredContent"]["ok"]:
                    failures += 1
                    failed_blocks = self.recover_from_pick_failure(
                        target,
                        block_ref,
                        stable_candidate.get("observation"),
                        pick_response,
                        failed_blocks,
                        failures,
                        pick_attempts,
                    )
                    continue

                place_response = self.attempt_place(target, spec)
                inspect_response = self.verify_target_result(target, spec)
                observation = inspect_response["structuredContent"]["observation"]
                results.append(
                    {
                        "target_id": target["target_id"],
                        "pick": pick_response["structuredContent"],
                        "place": place_response["structuredContent"],
                        "inspect": inspect_response["structuredContent"],
                    }
                )
                if observation["is_complete"] or target["target_id"] not in observation["missing_blocks"]:
                    step_complete = True
                    failures = 0
                    self.summary_store.mark_target(target["target_id"], "completed", None)
                    self._update_runtime_state(
                        phase="target.completed",
                        current_target_id=target["target_id"],
                        completed_count=len(results),
                        selected_block=None,
                        last_error=None,
                    )
                    log_event(self.logger, logging.INFO, "target.completed", target_id=target["target_id"])
                    break

                repaired += 1
                failures += 1
                self.summary_store.mark_target(
                    target["target_id"],
                    "repair_requested",
                    {"code": "repair_requested", "message": "Inspection requested repair."},
                )
                self._update_runtime_state(
                    phase="target.repair_requested",
                    current_target_id=target["target_id"],
                    last_error={"code": "repair_requested", "message": "Inspection requested repair."},
                )
                log_event(
                    self.logger,
                    logging.WARNING,
                    "target.repair_requested",
                    target_id=target["target_id"],
                    repairs=repaired,
                    failures=failures,
                )
                if repaired > max_repairs or failures >= max_global_failures:
                    self.client.call_tool("task.abort", {})
                    self._update_runtime_state(
                        phase="goal.aborted",
                        current_target_id=target["target_id"],
                        last_error={"code": "structure_repair_budget_exhausted", "message": "Structure repair budget exhausted."},
                    )
                    self.summary_store.mark_target(
                        target["target_id"],
                        "aborted",
                        {"code": "structure_repair_budget_exhausted", "message": "Structure repair budget exhausted."},
                    )
                    raise PlanningError("Structure repair budget exhausted.")

        self._move_to_pose(self._preferred_verify_pose(), "final_inspection")
        final_inspection = self.client.call_tool("scene.inspect_structure", {"target_spec": spec})
        self._update_runtime_state(
            phase="goal.completed",
            current_target_id=None,
            completed_count=len(results),
            selected_block=None,
            last_error=None,
        )
        log_event(
            self.logger,
            logging.INFO,
            "goal.completed",
            structure_name=spec.get("name"),
            is_complete=final_inspection["structuredContent"]["observation"].get("is_complete"),
            completed_targets=len(results),
        )
        return {
            "structure": spec,
            "steps": results,
            "final_inspection": final_inspection["structuredContent"]["observation"],
        }

    def run_goal(self, goal_text: str) -> Dict[str, Any]:
        log_event(self.logger, logging.INFO, "goal.started", goal_text=goal_text)
        self.summary_store.start(goal_text)
        self._update_runtime_state(
            phase="goal.started",
            goal_text=goal_text,
            current_target_id=None,
            selected_block=None,
            completed_count=0,
            last_error=None,
        )
        try:
            spec = self.build_structure_spec(goal_text)
            result = self.execute_structure(spec)
            self.summary_store.finish("completed", None)
            return result
        except (UnsupportedStructureError, ValidationError, PlanningError) as exc:
            error_info = {"code": exc.__class__.__name__, "message": str(exc)}
            self._update_runtime_state(phase="goal.failed", last_error=error_info)
            self.summary_store.finish("failed", error_info)
            raise


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Sagittarius block-stacking agent runtime")
    parser.add_argument("goal", nargs="+", help="Natural-language structure request")
    parser.add_argument("--backend", choices=["mock", "ros"], default=None)
    parser.add_argument("--in-process", action="store_true", help="Use an in-process MCP server instead of spawning a subprocess")
    parser.add_argument("--verbose", action="store_true", help="Enable DEBUG-level runtime logging")
    parser.add_argument("--log-file", default=None, help="Override the runtime log file path")
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = build_arg_parser()
    return parser.parse_args(strip_ros_special_args(argv))


def normalize_goal_text(goal_tokens: Sequence[str]) -> str:
    return " ".join(token.strip() for token in goal_tokens if token.strip())


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    goal_text = normalize_goal_text(args.goal)

    config = load_config()
    llm_status = apply_llm_config()
    if args.backend:
        config["backend_mode"] = args.backend
    log_level = "DEBUG" if args.verbose else None
    configure_logging("agent", config["cache_dir"], "agent_runtime.log", level_name=log_level, log_file=args.log_file)
    logger = get_logger("agent")
    log_event(
        logger,
        logging.INFO,
        "main.configuration",
        backend_mode=config["backend_mode"],
        in_process=args.in_process,
        goal=goal_text,
        llm_config_loaded=llm_status.get("loaded"),
        llm_config_path=llm_status.get("path"),
    )

    client = InProcessMcpClient(config) if args.in_process else SubprocessMcpClient(config["backend_mode"])
    runtime = BlockStackingAgentRuntime(config, client=client)
    try:
        result = runtime.run_goal(goal_text)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (UnsupportedStructureError, ValidationError, PlanningError) as exc:
        log_event(logger, logging.ERROR, "goal.failed", error=str(exc))
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        raise SystemExit(1)
    finally:
        log_event(logger, logging.INFO, "runtime.closing")
        runtime.close()
