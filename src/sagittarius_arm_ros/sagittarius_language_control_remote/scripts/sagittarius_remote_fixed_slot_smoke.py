#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("SGLC_PACKAGE_ROOT", str(SCRIPT_DIR.parent))
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sagittarius_language_control_remote.area_slots import configured_area_slot_map
from sagittarius_language_control_remote.area_visual_servo import (
    VisualServoError,
    corrected_xy,
    image_xy,
    visual_pick_correction,
)
from sagittarius_language_control_remote.cli_utils import strip_ros_special_args
from sagittarius_language_control_remote.sgr_grasp_model import sgr_grasp_point_to_ee_pose
from sagittarius_language_control_remote.settings import load_config
from sagittarius_language_control_remote.slot_visual_calibration import apply_affine, load_affine_from_slot
from sagittarius_language_control_remote.vision_pipeline import detect_blocks_with_overlays, load_runtime_vision_config


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plan or execute a small fixed-slot MoveIt pick/place smoke test. Defaults to plan-only."
    )
    parser.add_argument("--sources", nargs="+", default=["L", "R"], help="Source area slots to pick from in order")
    parser.add_argument("--execute", action="store_true", help="Execute motions after successful plans")
    parser.add_argument(
        "--require-vision",
        action="store_true",
        help="Move to each source approach pose and require a detected block before picking",
    )
    parser.add_argument(
        "--vision-mode",
        choices=["center", "world", "any"],
        default="center",
        help="Visual confirmation mode. center is best for wrist-mounted cameras.",
    )
    parser.add_argument("--vision-radius", type=float, default=0.08, help="Maximum world XY distance from slot center in world mode")
    parser.add_argument("--vision-center-radius-px", type=float, default=180.0, help="Maximum image-center distance in center mode")
    parser.add_argument("--vision-frames", type=int, default=3, help="Number of frames to try before visual confirmation fails")
    parser.add_argument(
        "--use-visual-pick",
        action="store_true",
        help="Use observation-height XY probes to correct the fixed slot pick XY from local image motion",
    )
    parser.add_argument("--probe-step", type=float, default=0.01, help="Observation-height world XY probe step")
    parser.add_argument("--max-pick-correction", type=float, default=0.03, help="Maximum XY correction magnitude")
    parser.add_argument("--visual-target-image-x", type=float, default=None, help="Target image x pixel for visual pick; default is image center")
    parser.add_argument("--visual-target-image-y", type=float, default=None, help="Target image y pixel for visual pick; default is image center")
    parser.add_argument(
        "--use-slot-visual-calibration",
        action="store_true",
        help="Use slot.visual_calibration affine image-to-world mapping to compute pick XY directly",
    )
    parser.add_argument(
        "--allow-fixed-pick-fallback",
        action="store_true",
        help="Continue with fixed slot coordinates if visual pick calibration fails",
    )
    parser.add_argument(
        "--stop-after-source-approach",
        action="store_true",
        help="Stop after moving above the corrected source pick XY; useful for visually calibrating the pick target pixel",
    )
    parser.add_argument(
        "--legacy-sgr-grasp-model",
        action="store_true",
        help="Plan pick/place end-effector poses with the old sgr_ctrl -0.07m local-x grasp offset and dynamic RPY",
    )
    parser.add_argument("--legacy-tool-offset-x", type=float, default=-0.07, help="Old sgr_ctrl local x offset for grasp targets")
    parser.add_argument("--legacy-pick-z", type=float, default=0.02, help="Old sgr_ctrl PICK_XYZ target z before tool offset")
    parser.add_argument("--legacy-place-z", type=float, default=0.02, help="Old sgr_ctrl PUT_XYZ target z before tool offset")
    parser.add_argument("--image-topic", default=None, help="ROS image topic override; defaults to config image_topic")
    parser.add_argument("--group", default="sagittarius_arm", help="MoveIt arm group")
    parser.add_argument("--gripper-group", default="sagittarius_gripper", help="MoveIt gripper group")
    parser.add_argument("--robot-description", default="/sgr532/robot_description", help="MoveIt robot_description parameter")
    parser.add_argument("--moveit-ns", default="/sgr532", help="MoveIt namespace")
    parser.add_argument("--reference-frame", default="sgr532/base_link", help="Pose reference frame")
    parser.add_argument("--build-x", type=float, default=None, help="Build slot 0 x coordinate; defaults to grid origin x")
    parser.add_argument("--build-y", type=float, default=None, help="Build slot 0 y coordinate; defaults to grid origin y")
    parser.add_argument("--cell-size", type=float, default=None, help="Build slot spacing; defaults to grid cell_size")
    parser.add_argument("--approach-z", type=float, default=None, help="Approach height; defaults to each slot pos_z")
    parser.add_argument("--pick-z", type=float, default=None, help="Pick height override; defaults to each slot pick_z")
    parser.add_argument("--place-z", type=float, default=None, help="Place height override; defaults to first build slot place_z or 0.10")
    parser.add_argument("--velocity-scale", type=float, default=0.35, help="MoveIt velocity scaling")
    parser.add_argument("--acceleration-scale", type=float, default=0.35, help="MoveIt acceleration scaling")
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return build_arg_parser().parse_args(strip_ros_special_args(argv))


def _build_targets(config: Dict, count: int, args: argparse.Namespace) -> List[Tuple[float, float]]:
    grid = config["grid"]
    origin_x = float(args.build_x if args.build_x is not None else grid["origin_world"][0])
    origin_y = float(args.build_y if args.build_y is not None else grid["origin_world"][1])
    cell_size = float(args.cell_size if args.cell_size is not None else grid["cell_size"])
    return [(origin_x + index * cell_size, origin_y) for index in range(count)]


def _default_place_z(config: Dict, args: argparse.Namespace) -> float:
    if args.place_z is not None:
        return float(args.place_z)
    slots = configured_area_slot_map(config)
    for slot_name in (config.get("area_slots") or {}).get("build_slots", []):
        if slot_name in slots:
            return float(slots[slot_name].get("place_z", 0.10))
    return 0.10


def _pose(x: float, y: float, z: float) -> List[float]:
    return [float(x), float(y), float(z), 0.0, math.pi / 2.0, 0.0]


def _legacy_grasp_pose(x: float, y: float, z: float, args: argparse.Namespace) -> List[float]:
    return list(sgr_grasp_point_to_ee_pose(x, y, z, tool_offset_x=float(args.legacy_tool_offset_x)))


def _offset_pose_z(pose: Sequence[float], dz: float) -> List[float]:
    result = [float(value) for value in pose]
    result[2] += float(dz)
    return result


def _pose_from_slot_observe(slot: Dict) -> Optional[List[float]]:
    observe_pose = slot.get("observe_pose")
    if not isinstance(observe_pose, dict):
        return None
    return [
        float(observe_pose["pos_x"]),
        float(observe_pose["pos_y"]),
        float(observe_pose["pos_z"]),
        float(observe_pose.get("pos_roll", 0.0)),
        float(observe_pose.get("pos_pitch", math.pi / 2.0)),
        float(observe_pose.get("pos_yaw", 0.0)),
    ]


def _nearest_slot_detection(detections: List[Dict], x: float, y: float, radius: float) -> Optional[Dict]:
    candidates = []
    for detection in detections:
        world_xy = detection.get("world_xy") or []
        if len(world_xy) < 2:
            continue
        distance = math.hypot(float(world_xy[0]) - x, float(world_xy[1]) - y)
        if distance <= radius:
            candidates.append((distance, detection))
    if not candidates:
        return None
    return min(candidates, key=lambda item: item[0])[1]


def _nearest_center_detection(detections: List[Dict], width: int, height: int, radius_px: float) -> Optional[Dict]:
    center_x = width / 2.0
    center_y = height / 2.0
    candidates = []
    for detection in detections:
        image_xy = detection.get("image_xy") or []
        if len(image_xy) < 2:
            continue
        distance = math.hypot(float(image_xy[0]) - center_x, float(image_xy[1]) - center_y)
        if distance <= radius_px:
            candidates.append((distance, detection))
    if not candidates:
        return None
    return min(candidates, key=lambda item: item[0])[1]


def _target_image_xy(width: int, height: int, args: argparse.Namespace, slot: Optional[Dict] = None) -> List[float]:
    target_x = float(args.visual_target_image_x) if args.visual_target_image_x is not None else width / 2.0
    target_y = float(args.visual_target_image_y) if args.visual_target_image_y is not None else height / 2.0
    if args.visual_target_image_x is None and args.visual_target_image_y is None and slot:
        slot_target = slot.get("visual_target_image_xy")
        if isinstance(slot_target, (list, tuple)) and len(slot_target) >= 2:
            target_x = float(slot_target[0])
            target_y = float(slot_target[1])
    return [target_x, target_y]


def _same_visual_target_detection(
    detections: List[Dict],
    reference: Dict,
    width: int,
    height: int,
    radius_px: float,
) -> Optional[Dict]:
    ref_block = reference.get("block")
    ref_color = getattr(ref_block, "color", None)
    ref_xy = reference.get("image_xy") or [width / 2.0, height / 2.0]
    candidates = []
    for detection in detections:
        block = detection.get("block")
        if ref_color and getattr(block, "color", None) != ref_color:
            continue
        xy = detection.get("image_xy") or []
        if len(xy) < 2:
            continue
        distance = math.hypot(float(xy[0]) - float(ref_xy[0]), float(xy[1]) - float(ref_xy[1]))
        if distance <= radius_px:
            candidates.append((distance, detection))
    if candidates:
        return min(candidates, key=lambda item: item[0])[1]
    return _nearest_center_detection(detections, width, height, radius_px)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    config = load_config()
    slots = configured_area_slot_map(config)
    missing = [name for name in args.sources if name not in slots]
    if missing:
        print("ERROR: missing source slots: %s" % ", ".join(missing), file=sys.stderr)
        return 2

    import moveit_commander
    import rospy

    moveit_commander.roscpp_initialize(sys.argv)
    rospy.init_node("sagittarius_remote_fixed_slot_smoke", anonymous=True, disable_signals=True)
    arm = moveit_commander.MoveGroupCommander(args.group, robot_description=args.robot_description, ns=args.moveit_ns)
    gripper = moveit_commander.MoveGroupCommander(args.gripper_group, robot_description=args.robot_description, ns=args.moveit_ns)
    arm.set_pose_reference_frame(args.reference_frame)
    gripper.set_pose_reference_frame(args.reference_frame)
    arm.set_goal_position_tolerance(0.001)
    arm.set_goal_orientation_tolerance(0.001)
    gripper.set_goal_joint_tolerance(0.001)
    arm.set_max_acceleration_scaling_factor(float(args.acceleration_scale))
    arm.set_max_velocity_scaling_factor(float(args.velocity_scale))
    vision_config = load_runtime_vision_config(config)
    image_topic = args.image_topic or config["image_topic"]

    build_targets = _build_targets(config, len(args.sources), args)
    place_z = _default_place_z(config, args)

    def plan_pose(label: str, pose: List[float], *, force_execute: bool = False) -> bool:
        print("[MOVE] %s pose=(%.3f, %.3f, %.3f, %.3f, %.3f, %.3f)" % ((label,) + tuple(pose)))
        arm.set_pose_target(pose)
        plan = arm.plan()
        if isinstance(plan, tuple):
            plan = plan[1]
        arm.clear_pose_targets()
        points = len(plan.joint_trajectory.points)
        print("[PLAN] %s points=%d" % (label, points))
        if points == 0:
            return False
        if args.execute or force_execute:
            ok = arm.execute(plan, wait=True)
            arm.stop()
            rospy.sleep(0.8)
            print("[EXEC] %s ok=%s" % (label, ok))
            return bool(ok)
        return True

    def gripper_to(label: str, joints: List[float]) -> bool:
        print("[GRIPPER] %s %s" % (label, joints))
        if not args.execute:
            return True
        gripper.set_joint_value_target(joints)
        ok = gripper.go(wait=True)
        gripper.stop()
        rospy.sleep(1.0)
        print("[GRIPPER_RESULT] %s ok=%s" % (label, ok))
        return bool(ok)

    def detect_slot_by_vision(source_name: str, sx: float, sy: float) -> Optional[Dict]:
        if not args.require_vision:
            return None
        from cv_bridge import CvBridge
        from sensor_msgs.msg import Image

        print("[VISION] %s waiting image topic=%s frames=%d" % (source_name, image_topic, int(args.vision_frames)))
        last_summary = []
        last_count = 0
        for frame_index in range(1, max(1, int(args.vision_frames)) + 1):
            try:
                image_msg = rospy.wait_for_message(image_topic, Image, timeout=5.0)
            except Exception as exc:
                print("[VISION_FRAME] %s frame=%d ok=False reason=image_timeout error=%s" % (source_name, frame_index, exc))
                continue
            image = CvBridge().imgmsg_to_cv2(image_msg, "bgr8")
            height, width = image.shape[:2]
            detections = detect_blocks_with_overlays(
                image,
                vision_config,
                float(config["vision"]["minimum_contour_area"]),
                float(config["vision"]["confidence_floor"]),
            )
            if args.vision_mode == "any":
                nearest = detections[0] if detections else None
            elif args.vision_mode == "world":
                nearest = _nearest_slot_detection(detections, sx, sy, float(args.vision_radius))
            else:
                nearest = _nearest_center_detection(detections, width, height, float(args.vision_center_radius_px))
            summary = [
                "%s img=(%.0f,%.0f) world=(%.3f,%.3f)" % (
                    item["block"].color,
                    item["image_xy"][0],
                    item["image_xy"][1],
                    item["world_xy"][0],
                    item["world_xy"][1],
                )
                for item in detections
            ]
            last_summary = summary
            last_count = len(detections)
            if nearest is None:
                print(
                    "[VISION_FRAME] %s frame=%d ok=False mode=%s detected=%d detections=%s"
                    % (source_name, frame_index, args.vision_mode, len(detections), summary)
                )
                continue
            print(
                "[VISION_RESULT] %s ok=True frame=%d mode=%s block=%s color=%s image=(%.0f, %.0f) world=(%.3f, %.3f) detected=%d"
                % (
                    source_name,
                    frame_index,
                    args.vision_mode,
                    nearest["block"].block_id,
                    nearest["block"].color,
                    nearest["image_xy"][0],
                    nearest["image_xy"][1],
                    nearest["world_xy"][0],
                    nearest["world_xy"][1],
                    len(detections),
                )
            )
            nearest["image_size"] = [width, height]
            return nearest
        print(
            "[VISION_RESULT] %s ok=False mode=%s detected=%d detections=%s"
            % (source_name, args.vision_mode, last_count, last_summary)
        )
        return None

    def capture_matching_detection(source_name: str, reference: Dict) -> Optional[Dict]:
        from cv_bridge import CvBridge
        from sensor_msgs.msg import Image

        print("[VISION_PROBE] %s reacquiring same visual target" % source_name)
        for frame_index in range(1, max(1, int(args.vision_frames)) + 1):
            try:
                image_msg = rospy.wait_for_message(image_topic, Image, timeout=5.0)
            except Exception as exc:
                print("[VISION_PROBE_FRAME] %s frame=%d ok=False reason=image_timeout error=%s" % (source_name, frame_index, exc))
                continue
            image = CvBridge().imgmsg_to_cv2(image_msg, "bgr8")
            height, width = image.shape[:2]
            detections = detect_blocks_with_overlays(
                image,
                vision_config,
                float(config["vision"]["minimum_contour_area"]),
                float(config["vision"]["confidence_floor"]),
            )
            nearest = _same_visual_target_detection(
                detections,
                reference,
                width,
                height,
                max(float(args.vision_center_radius_px), 220.0),
            )
            if nearest is None:
                print("[VISION_PROBE_FRAME] %s frame=%d ok=False detected=%d" % (source_name, frame_index, len(detections)))
                continue
            nearest["image_size"] = [width, height]
            print(
                "[VISION_PROBE_RESULT] %s ok=True frame=%d color=%s image=(%.0f, %.0f) detected=%d"
                % (
                    source_name,
                    frame_index,
                    nearest["block"].color,
                    nearest["image_xy"][0],
                    nearest["image_xy"][1],
                    len(detections),
                )
            )
            return nearest
        return None

    def corrected_pick_xy_from_vision(
        source_name: str,
        base_pose: List[float],
        fixed_xy: Tuple[float, float],
        base_detection: Dict,
        slot: Dict,
    ) -> Tuple[float, float]:
        probe_step = float(args.probe_step)
        if abs(probe_step) < 1e-6:
            raise RuntimeError("%s visual pick probe_step too small" % source_name)

        x_probe_pose = list(base_pose)
        x_probe_pose[0] += probe_step
        y_probe_pose = list(base_pose)
        y_probe_pose[1] += probe_step

        require("%s_visual_probe_x" % source_name, plan_pose("%s_visual_probe_x" % source_name, x_probe_pose, force_execute=True))
        x_detection = capture_matching_detection(source_name, base_detection)
        if x_detection is None:
            raise RuntimeError("%s visual x probe failed to reacquire block" % source_name)

        require("%s_visual_probe_y" % source_name, plan_pose("%s_visual_probe_y" % source_name, y_probe_pose, force_execute=True))
        y_detection = capture_matching_detection(source_name, base_detection)
        if y_detection is None:
            raise RuntimeError("%s visual y probe failed to reacquire block" % source_name)

        require("%s_visual_probe_return" % source_name, plan_pose("%s_visual_probe_return" % source_name, base_pose, force_execute=True))

        image_size = base_detection.get("image_size") or [640, 480]
        target_xy = _target_image_xy(int(image_size[0]), int(image_size[1]), args, slot)
        try:
            correction = visual_pick_correction(
                base_image_xy=image_xy(base_detection),
                x_probe_image_xy=image_xy(x_detection),
                y_probe_image_xy=image_xy(y_detection),
                target_image_xy=target_xy,
                probe_step=probe_step,
                max_correction=float(args.max_pick_correction),
            )
        except VisualServoError as exc:
            raise RuntimeError("%s visual correction failed: %s" % (source_name, exc))

        dx, dy = correction["delta_xy"]
        pick_xy = corrected_xy(fixed_xy, (dx, dy))
        print(
            "[VISUAL_PICK] %s target_image=(%.0f, %.0f) base_image=(%.0f, %.0f) fixed_xy=(%.3f, %.3f) delta=(%.4f, %.4f) raw_delta=(%.4f, %.4f) clamped=%s corrected_xy=(%.3f, %.3f)"
            % (
                source_name,
                target_xy[0],
                target_xy[1],
                base_detection["image_xy"][0],
                base_detection["image_xy"][1],
                fixed_xy[0],
                fixed_xy[1],
                dx,
                dy,
                correction["raw_delta_xy"][0],
                correction["raw_delta_xy"][1],
                correction["clamped"],
                pick_xy[0],
                pick_xy[1],
            )
        )
        return pick_xy

    def require(label: str, ok: bool) -> None:
        if not ok:
            raise RuntimeError("%s failed" % label)

    try:
        require("open_initial", gripper_to("open_initial", [0.0, 0.0]))
        for index, source_name in enumerate(args.sources):
            slot = slots[source_name]
            sx = float(slot["pos_x"])
            sy = float(slot["pos_y"])
            tx, ty = build_targets[index]
            approach_z = float(args.approach_z if args.approach_z is not None else slot["pos_z"])
            pick_z = float(args.pick_z if args.pick_z is not None else slot["pick_z"])
            source_approach_pose = _pose(sx, sy, approach_z)
            observe_pose = _pose_from_slot_observe(slot) if args.require_vision else None
            pre_vision_pose = observe_pose or source_approach_pose
            pre_vision_label = "%s_observe_pose" % source_name if observe_pose else "%s_source_approach" % source_name

            require(
                pre_vision_label,
                plan_pose(
                    pre_vision_label,
                    pre_vision_pose,
                    force_execute=bool(args.require_vision),
                ),
            )
            visual_detection = detect_slot_by_vision(source_name, sx, sy)
            require("%s_vision_confirm" % source_name, (visual_detection is not None) if args.require_vision else True)
            pick_x, pick_y = sx, sy
            if args.use_slot_visual_calibration:
                require("%s_slot_visual_calibration_requires_vision" % source_name, args.require_vision and visual_detection is not None)
                affine = load_affine_from_slot(slot)
                require("%s_slot_visual_calibration_configured" % source_name, affine is not None)
                pick_x, pick_y = apply_affine(affine, visual_detection["image_xy"])
                print(
                    "[SLOT_VISUAL_CALIBRATION] %s image=(%.0f, %.0f) calibrated_xy=(%.3f, %.3f)"
                    % (source_name, visual_detection["image_xy"][0], visual_detection["image_xy"][1], pick_x, pick_y)
                )
            elif args.use_visual_pick:
                require("%s_visual_pick_requires_vision" % source_name, args.require_vision and visual_detection is not None)
                try:
                    pick_x, pick_y = corrected_pick_xy_from_vision(source_name, pre_vision_pose, (sx, sy), visual_detection, slot)
                except Exception:
                    if not args.allow_fixed_pick_fallback:
                        raise
                    print("[VISUAL_PICK] %s fallback_to_fixed_xy=True" % source_name)
            if args.legacy_sgr_grasp_model:
                legacy_pick_z = float(args.legacy_pick_z)
                legacy_place_z = float(args.legacy_place_z)
                source_pick_target = _legacy_grasp_pose(pick_x, pick_y, legacy_pick_z, args)
                source_approach_target = _offset_pose_z(source_pick_target, 0.04)
                source_lift_target = _offset_pose_z(source_pick_target, 0.08)
                place_down_target = _legacy_grasp_pose(tx, ty, legacy_place_z, args)
                build_approach_target = _offset_pose_z(place_down_target, 0.04)
                build_lift_target = _offset_pose_z(place_down_target, 0.08)
                print(
                    "[LEGACY_SGR_MODEL] %s grasp_xyz=(%.3f, %.3f, %.3f) approach_ee=(%.3f, %.3f, %.3f, %.3f, %.3f, %.3f) pick_ee=(%.3f, %.3f, %.3f, %.3f, %.3f, %.3f)"
                    % ((source_name, pick_x, pick_y, legacy_pick_z) + tuple(source_approach_target) + tuple(source_pick_target))
                )
            else:
                source_approach_target = _pose(pick_x, pick_y, approach_z)
                source_pick_target = _pose(pick_x, pick_y, pick_z)
                source_lift_target = _pose(pick_x, pick_y, approach_z)
                build_approach_target = _pose(tx, ty, approach_z)
                place_down_target = _pose(tx, ty, place_z)
                build_lift_target = _pose(tx, ty, approach_z)
            if observe_pose:
                require(
                    "%s_source_approach" % source_name,
                    plan_pose(
                        "%s_source_approach" % source_name,
                        source_approach_target,
                        force_execute=bool(args.stop_after_source_approach),
                    ),
                )
            if args.stop_after_source_approach:
                print(
                    "[STOP] %s stopped above corrected source pick XY=(%.3f, %.3f) before pick_down"
                    % (source_name, pick_x, pick_y)
                )
                break
            require("%s_pick_down" % source_name, plan_pose("%s_pick_down" % source_name, source_pick_target))
            require("%s_close" % source_name, gripper_to("%s_close" % source_name, [-0.022, -0.022]))
            require("%s_lift_source" % source_name, plan_pose("%s_lift_source" % source_name, source_lift_target))
            require("%s_build_approach" % source_name, plan_pose("%s_build_approach" % source_name, build_approach_target))
            require("%s_place_down" % source_name, plan_pose("%s_place_down" % source_name, place_down_target))
            require("%s_open_place" % source_name, gripper_to("%s_open_place" % source_name, [0.0, 0.0]))
            require("%s_lift_build" % source_name, plan_pose("%s_lift_build" % source_name, build_lift_target))
    except Exception as exc:
        print("ERROR: %s" % exc, file=sys.stderr)
        return 1

    mode = "executed" if args.execute else "planned"
    print("DONE: fixed-slot smoke sequence %s for sources: %s" % (mode, ", ".join(args.sources)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
