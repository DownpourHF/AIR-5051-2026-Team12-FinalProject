from __future__ import annotations

import logging
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..inspection import compare_structure_state, summarize_detected_blocks
from ..logging_utils import get_logger, log_event, timed_operation
from ..multimodal import OpenAICompatibleVisionInspector
from ..placement import resolved_pick_contact_z
from ..schemas import BlockObservation, StructureSpec, ToolEnvelope
from ..state import clear_error, record_observation, set_error
from ..vision_pipeline import detect_blocks_with_overlays, load_runtime_vision_config
from .base import BaseRobotBackend


ACTION_RESULT_LABELS = {
    0: "success",
    1: "error",
    2: "preempt",
    3: "plan_not_found",
    4: "grasp_failed",
}

BLOCK_ID_IMAGE_PATTERN = re.compile(r"^(?P<color>[A-Za-z_]+)-(?P<x>-?\d+)-(?P<y>-?\d+)$")


def describe_action_result(result_code: Optional[int]) -> str:
    if result_code is None:
        return "missing_result"
    return ACTION_RESULT_LABELS.get(result_code, "unknown_result")


class RosRobotBackend(BaseRobotBackend):
    def __init__(self, config: Dict[str, Any], state):
        super().__init__(config, state)
        self.logger = get_logger("ros_backend")
        self.cache_dir = Path(config["cache_dir"])
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.placed_targets: Dict[str, Dict[str, Any]] = {}
        self.current_pose = "home"
        self._init_ros()
        self.vision_inspector = OpenAICompatibleVisionInspector()
        self.vision_config = self._load_vision_config()

    def _init_ros(self) -> None:
        try:
            import rospy
            import actionlib
            from cv_bridge import CvBridge
            from sensor_msgs.msg import Image
            from sagittarius_object_color_detector.msg import SGRCtrlAction, SGRCtrlGoal
        except Exception as exc:
            raise RuntimeError("ROS backend dependencies are unavailable: %s" % exc)

        self.rospy = rospy
        self.actionlib = actionlib
        self.CvBridge = CvBridge
        self.Image = Image
        self.SGRCtrlAction = SGRCtrlAction
        self.SGRCtrlGoal = SGRCtrlGoal

        if not rospy.core.is_initialized():
            rospy.init_node("sagittarius_language_control_remote_backend", anonymous=True, disable_signals=True)

        action_name = "%s/%s" % (self.config["robot_name"], "sgr_ctrl")
        log_event(
            self.logger,
            logging.INFO,
            "ros_backend.action_client.connecting",
            action_name=action_name,
            image_topic=self.config["image_topic"],
        )
        self.client = actionlib.SimpleActionClient(action_name, SGRCtrlAction)
        connected = self.client.wait_for_server(rospy.Duration.from_sec(15))
        log_event(self.logger, logging.INFO, "ros_backend.action_client.connected", action_name=action_name, connected=connected)

    def _load_vision_config(self) -> Dict[str, Any]:
        return load_runtime_vision_config(self.config)

    def _envelope(self, ok: bool, observation: Dict[str, Any], error_code: Optional[str] = None, retryable: bool = False) -> ToolEnvelope:
        if ok:
            clear_error(self.state)
        else:
            set_error(self.state, error_code or "unknown_error", observation.get("message", "operation_failed"))
        record_observation(self.state, observation)
        return ToolEnvelope(ok=ok, state=self.state.to_dict(), observation=observation, error_code=error_code, retryable=retryable)

    def _make_goal(self, pose: Dict[str, Any]):
        goal = self.SGRCtrlGoal()
        if pose["mode"] == "named":
            if pose["name"] == "sleep":
                goal.action_type = goal.ACTION_TYPE_DEFINE_SAVE
            else:
                goal.action_type = goal.ACTION_TYPE_DEFINE_STAY
            return goal

        goal.action_type = goal.ACTION_TYPE_XYZ_RPY
        goal.grasp_type = goal.GRASP_NONE
        goal.pos_x = pose["pos_x"]
        goal.pos_y = pose.get("pos_y", 0.0)
        goal.pos_z = pose["pos_z"]
        goal.pos_roll = pose.get("pos_roll", 0.0)
        goal.pos_pitch = pose.get("pos_pitch", self.config["motion"]["default_pitch"])
        goal.pos_yaw = pose.get("pos_yaw", self.config["motion"]["default_yaw"])
        return goal

    def _send_goal(self, goal, timeout: float = 30.0):
        with timed_operation(
            self.logger,
            "ros_backend.goal",
            timeout=timeout,
            action_type=getattr(goal, "action_type", None),
            grasp_type=getattr(goal, "grasp_type", None),
        ):
            self.client.send_goal_and_wait(goal, self.rospy.Duration.from_sec(timeout))
        result = self.client.get_result()
        if result is None:
            result_label = describe_action_result(None)
            log_event(self.logger, logging.ERROR, "ros_backend.goal.missing_result", result_label=result_label)
            return None, "missing_result", result_label
        if result.result != 0:
            result_label = describe_action_result(result.result)
            log_event(self.logger, logging.WARNING, "ros_backend.goal.failed", result_code=result.result, result_label=result_label)
            return result, "action_result_%s" % result.result, result_label
        result_label = describe_action_result(result.result)
        log_event(self.logger, logging.INFO, "ros_backend.goal.succeeded", result_code=result.result, result_label=result_label)
        return result, None, result_label

    def _capture_cv_image(self):
        log_event(self.logger, logging.INFO, "ros_backend.capture.waiting_for_image", topic=self.config["image_topic"], timeout=5.0)
        try:
            image = self.rospy.wait_for_message(self.config["image_topic"], self.Image, timeout=5.0)
        except Exception as exc:
            log_event(
                self.logger,
                logging.ERROR,
                "ros_backend.capture.timeout",
                topic=self.config["image_topic"],
                timeout=5.0,
                error=str(exc),
            )
            raise
        log_event(self.logger, logging.INFO, "ros_backend.capture.received_image", topic=self.config["image_topic"])
        return self.CvBridge().imgmsg_to_cv2(image, "bgr8")

    def get_status(self) -> ToolEnvelope:
        return self._envelope(
            True,
            {
                "mode": "ros",
                "busy": self.state.busy,
                "held_block": self.state.held_block,
                "current_pose": self.current_pose,
                "placed_targets": list(self.placed_targets.keys()),
            },
        )

    def move_named_pose(self, name: str) -> ToolEnvelope:
        log_event(self.logger, logging.INFO, "robot.move_named_pose.started", pose=name)
        pose = self.config["named_poses"].get(name)
        if not pose:
            return self._envelope(False, {"message": "unknown named pose"}, "unknown_pose", False)
        result, error_code, result_label = self._send_goal(self._make_goal(pose))
        if error_code:
            return self._envelope(
                False,
                {"message": "move failed", "pose": name, "action_result": {"code": getattr(result, "result", None), "label": result_label}},
                error_code,
                True,
            )
        self.current_pose = name
        self.state.phase = "pose:%s" % name
        log_event(self.logger, logging.INFO, "robot.move_named_pose.finished", pose=name)
        return self._envelope(True, {"moved_to": name})

    def capture_frame(self) -> ToolEnvelope:
        import cv2

        log_event(self.logger, logging.INFO, "camera.capture_frame.started")
        image = self._capture_cv_image()
        frame_path = self.cache_dir / ("frame_%d.png" % int(time.time() * 1000))
        cv2.imwrite(str(frame_path), image)
        log_event(self.logger, logging.INFO, "camera.capture_frame.finished", frame_path=str(frame_path))
        return self._envelope(True, {"frame_path": str(frame_path), "timestamp": int(time.time()), "resolution": [int(image.shape[1]), int(image.shape[0])]})

    def detect_blocks(self) -> ToolEnvelope:
        with timed_operation(self.logger, "scene.detect_blocks", topic=self.config["image_topic"]):
            image = self._capture_cv_image()
            detections = detect_blocks_with_overlays(
                image,
                self.vision_config,
                float(self.config["vision"]["minimum_contour_area"]),
                float(self.config["vision"]["confidence_floor"]),
            )
            observations: List[BlockObservation] = [item["block"] for item in detections]

        log_event(self.logger, logging.INFO, "scene.detect_blocks.summary", detected_blocks=len(observations))
        return self._envelope(True, {"blocks": [item.to_dict() for item in observations], "summary": summarize_detected_blocks(observations)})

    def _image_anchor_from_block_ref(self, block_ref: Dict[str, Any]) -> Optional[List[float]]:
        image_xy = block_ref.get("image_xy") or []
        if len(image_xy) >= 2:
            return [float(image_xy[0]), float(image_xy[1])]
        block_id = block_ref.get("block_id") or ""
        match = BLOCK_ID_IMAGE_PATTERN.match(block_id)
        if not match:
            return None
        return [float(match.group("x")), float(match.group("y"))]

    def _is_candidate_near_block_ref(self, block: BlockObservation, block_ref: Dict[str, Any]) -> bool:
        if block_ref.get("color") and block.color != block_ref.get("color"):
            return False
        max_image_delta = float(self.config["vision"]["stability"]["max_image_delta_px"])
        max_world_delta = float(self.config["vision"]["stability"]["max_world_delta_m"])
        image_anchor = self._image_anchor_from_block_ref(block_ref)
        if image_anchor and block.image_xy:
            if abs(float(block.image_xy[0]) - image_anchor[0]) > max_image_delta:
                return False
            if abs(float(block.image_xy[1]) - image_anchor[1]) > max_image_delta:
                return False
        ref_world = block_ref.get("world_xy") or []
        if ref_world and block.world_xy:
            if abs(float(block.world_xy[0]) - float(ref_world[0])) > max_world_delta:
                return False
            if abs(float(block.world_xy[1]) - float(ref_world[1])) > max_world_delta:
                return False
        return True

    def _block_ref_distance(self, block: BlockObservation, block_ref: Dict[str, Any]) -> float:
        distance = 0.0
        image_anchor = self._image_anchor_from_block_ref(block_ref)
        if image_anchor and block.image_xy:
            distance += math.hypot(float(block.image_xy[0]) - image_anchor[0], float(block.image_xy[1]) - image_anchor[1])
        ref_world = block_ref.get("world_xy") or []
        if ref_world and block.world_xy:
            distance += 1000.0 * math.hypot(float(block.world_xy[0]) - float(ref_world[0]), float(block.world_xy[1]) - float(ref_world[1]))
        return distance

    def _resolve_by_nearest_neighbor(self, blocks: List[BlockObservation], block_ref: Dict[str, Any]) -> Optional[BlockObservation]:
        nearby_candidates = [block for block in blocks if self._is_candidate_near_block_ref(block, block_ref)]
        if not nearby_candidates:
            return None
        resolved = min(nearby_candidates, key=lambda block: self._block_ref_distance(block, block_ref))
        log_event(
            self.logger,
            logging.INFO,
            "task.pick_block.nearest_neighbor_match",
            requested_block_id=block_ref.get("block_id"),
            resolved_block_id=resolved.block_id,
            requested_color=block_ref.get("color"),
        )
        return resolved

    def inspect_structure(self, target_spec: StructureSpec) -> ToolEnvelope:
        log_event(self.logger, logging.INFO, "scene.inspect_structure.started", structure_name=target_spec.name)
        capture = self.capture_frame()
        if not capture.ok:
            return capture
        rule_result = compare_structure_state(target_spec, self.state.completed_targets, self.placed_targets)
        merged = self.vision_inspector.inspect(capture.observation["frame_path"], target_spec, rule_result)
        log_event(
            self.logger,
            logging.INFO,
            "scene.inspect_structure.finished",
            structure_name=target_spec.name,
            is_complete=merged.is_complete,
            missing_blocks=merged.missing_blocks,
            misplaced_blocks=merged.misplaced_blocks,
        )
        return self._envelope(True, merged.to_dict())

    def _resolve_block(self, block_ref: Dict[str, Any]) -> Optional[BlockObservation]:
        detected = self.detect_blocks()
        if not detected.ok:
            return None
        blocks = [BlockObservation(**item) for item in detected.observation["blocks"]]
        if block_ref.get("block_id"):
            for block in blocks:
                if block.block_id == block_ref["block_id"]:
                    return block
            nearest_match = self._resolve_by_nearest_neighbor(blocks, block_ref)
            if nearest_match is not None:
                return nearest_match
        if block_ref.get("color"):
            for block in blocks:
                if block.color == block_ref["color"]:
                    log_event(
                        self.logger,
                        logging.INFO,
                        "task.pick_block.color_fallback",
                        requested_block_id=block_ref.get("block_id"),
                        resolved_block_id=block.block_id,
                        requested_color=block_ref.get("color"),
                    )
                    return block
        return blocks[0] if blocks else None

    def pick_block(self, block_ref: Dict[str, Any]) -> ToolEnvelope:
        log_event(self.logger, logging.INFO, "task.pick_block.started", block_ref=block_ref)
        if self.state.held_block:
            return self._envelope(False, {"message": "already holding a block"}, "already_holding", False)
        block = None
        world_xy = block_ref.get("world_xy") or []
        if block_ref.get("source") == "fixed_slot" and len(world_xy) >= 2:
            block = BlockObservation(
                block_id=str(block_ref.get("block_id") or "fixed-slot"),
                color=str(block_ref.get("color") or "unknown"),
                image_xy=None,
                world_xy=[float(world_xy[0]), float(world_xy[1])],
                confidence=float(block_ref.get("confidence", 1.0)),
            )
            log_event(
                self.logger,
                logging.INFO,
                "task.pick_block.fixed_slot_direct",
                slot_name=block_ref.get("slot_name"),
                world_xy=block.world_xy,
            )
        else:
            block = self._resolve_block(block_ref)
        if not block:
            log_event(self.logger, logging.WARNING, "task.pick_block.no_block_found", block_ref=block_ref)
            return self._envelope(False, {"message": "block not found"}, "block_not_found", True)
        goal = self.SGRCtrlGoal()
        goal.grasp_type = goal.GRASP_OPEN
        goal.action_type = goal.ACTION_TYPE_PICK_XYZ_RPY
        goal.pos_x = block.world_xy[0]
        goal.pos_y = block.world_xy[1]
        goal.pos_z = float(block_ref.get("pick_z", resolved_pick_contact_z(self.config)))
        goal.pos_pitch = self.config["motion"]["default_pitch"]
        result, error_code, result_label = self._send_goal(goal)
        if error_code:
            return self._envelope(
                False,
                {
                    "message": "pick failed",
                    "block": block.to_dict(),
                    "action_result": {"code": getattr(result, "result", None), "label": result_label},
                },
                error_code,
                True,
            )
        self.state.held_block = block.block_id
        self.state.phase = "holding"
        log_event(self.logger, logging.INFO, "task.pick_block.finished", picked_block=block.to_dict())
        return self._envelope(True, {"picked_block": block.to_dict()})

    def place_block(self, target_cell: Dict[str, Any]) -> ToolEnvelope:
        log_event(self.logger, logging.INFO, "task.place_block.started", target_cell=target_cell)
        if not self.state.held_block:
            return self._envelope(False, {"message": "no block held"}, "no_block_held", False)
        goal = self.SGRCtrlGoal()
        goal.action_type = goal.ACTION_TYPE_PUT_XYZ_RPY
        goal.pos_x = target_cell["world"]["x"]
        goal.pos_y = target_cell["world"]["y"]
        goal.pos_z = target_cell["world"]["z"]
        goal.pos_pitch = self.config["motion"]["default_pitch"]
        goal.pos_yaw = self.config["motion"]["default_yaw"]
        result, error_code, result_label = self._send_goal(goal)
        if error_code:
            return self._envelope(
                False,
                {
                    "message": "place failed",
                    "target_cell": target_cell,
                    "action_result": {"code": getattr(result, "result", None), "label": result_label},
                },
                error_code,
                True,
            )
        self.placed_targets[target_cell["target_id"]] = {
            "layer": target_cell["layer"],
            "row": target_cell["row"],
            "col": target_cell["col"],
            "block_id": self.state.held_block,
        }
        self.state.completed_targets.append(target_cell["target_id"])
        self.state.pending_targets = [item for item in self.state.pending_targets if item != target_cell["target_id"]]
        placed_block = self.state.held_block
        self.state.held_block = None
        self.state.phase = "placed"
        log_event(self.logger, logging.INFO, "task.place_block.finished", placed_block=placed_block, target_cell=target_cell)
        return self._envelope(True, {"placed_block": placed_block, "target_cell": target_cell})

    def abort(self) -> ToolEnvelope:
        log_event(self.logger, logging.WARNING, "task.abort.started")
        try:
            self.move_named_pose("home")
            self.move_named_pose("sleep")
        except Exception:
            pass
        self.state.phase = "aborted"
        log_event(self.logger, logging.WARNING, "task.abort.finished")
        return self._envelope(True, {"aborted": True})

