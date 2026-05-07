#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("SGLC_PACKAGE_ROOT", str(SCRIPT_DIR.parent))
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sagittarius_language_control_remote.area_slots import configured_area_slot_map
from sagittarius_language_control_remote.cli_utils import strip_ros_special_args
from sagittarius_language_control_remote.sgr_grasp_model import sgr_grasp_point_to_ee_pose
from sagittarius_language_control_remote.area_observe_pose import load_json_config, write_json_config
from sagittarius_language_control_remote.settings import load_config, package_root
from sagittarius_language_control_remote.slot_visual_calibration import affine_from_samples, calibration_config_fragment
from sagittarius_language_control_remote.vision_pipeline import detect_blocks_with_overlays, load_runtime_vision_config


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect slot-local image-to-world calibration samples from the current wrist-camera observe pose."
    )
    parser.add_argument("--slot", default="R", help="Area slot whose observe_pose should be used")
    parser.add_argument(
        "--samples",
        default=None,
        help="Known world samples as 'x,y;x,y;x,y'. Place the block at each point before running/capturing.",
    )
    parser.add_argument(
        "--single-sample",
        default=None,
        help="Capture one known world sample as 'x,y' and append it to --state-path.",
    )
    parser.add_argument("--state-path", default=None, help="JSON state file for incremental single-sample calibration")
    parser.add_argument("--reset-state", action="store_true", help="Clear --state-path before appending the single sample")
    parser.add_argument("--finalize", action="store_true", help="Build calibration JSON from samples already stored in --state-path")
    parser.add_argument("--write-config", action="store_true", help="Write the calibration fragment into area_slots.slots.<slot>.visual_calibration")
    parser.add_argument(
        "--config-path",
        default=None,
        help="Config file to update with --write-config; defaults to config/remote_defaults.json",
    )
    parser.add_argument("--image-topic", default=None, help="ROS image topic override")
    parser.add_argument("--vision-frames", type=int, default=3, help="Frames to try per sample")
    parser.add_argument(
        "--vision-mode",
        choices=["any", "largest", "expected"],
        default="expected",
        help="Detection choice mode. expected uses existing samples to pick the detection nearest the expected image point.",
    )
    parser.add_argument("--group", default="sagittarius_arm", help="MoveIt arm group")
    parser.add_argument("--robot-description", default="/sgr532/robot_description", help="MoveIt robot_description parameter")
    parser.add_argument("--moveit-ns", default="/sgr532", help="MoveIt namespace")
    parser.add_argument("--reference-frame", default="sgr532/base_link", help="Pose reference frame")
    parser.add_argument("--no-move-observe", action="store_true", help="Do not move to slot observe pose before capturing")
    parser.add_argument("--no-prompt", action="store_true", help="Capture samples without waiting for Enter between points")
    parser.add_argument(
        "--guide-with-gripper",
        action="store_true",
        help="Before each capture, move the gripper vertically above the known world point so the user can place the block underneath.",
    )
    parser.add_argument("--guide-z", type=float, default=0.12, help="Safe guide height used with --guide-with-gripper")
    parser.add_argument(
        "--guide-wait-sec",
        type=float,
        default=0.0,
        help="With --guide-with-gripper, wait this many seconds after each guide move before returning to observe pose.",
    )
    parser.add_argument("--guide-pitch", type=float, default=1.57079632679, help="Guide pose pitch without legacy model")
    parser.add_argument("--guide-yaw", type=float, default=0.0, help="Guide pose yaw without legacy model")
    parser.add_argument(
        "--guide-legacy-sgr-model",
        action="store_true",
        help="Use old tilted sgr_ctrl grasp offset model for guide pose. Default calibration guide is vertical down.",
    )
    parser.add_argument("--legacy-tool-offset-x", type=float, default=-0.07, help="Old sgr_ctrl local x offset for guide poses")
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return build_arg_parser().parse_args(strip_ros_special_args(argv))


def parse_samples(value: str, expected_count: Optional[int] = None) -> List[List[float]]:
    samples = []
    for item in value.split(";"):
        parts = [part.strip() for part in item.split(",")]
        if len(parts) != 2:
            raise ValueError("sample '%s' must be x,y" % item)
        samples.append([float(parts[0]), float(parts[1])])
    if expected_count is not None and len(samples) != expected_count:
        raise ValueError("exactly %d samples are required" % expected_count)
    return samples


def default_state_path(slot: str) -> Path:
    return Path("~/.cache/sagittarius_language_control_remote/slot_visual_calibration_%s.json" % slot).expanduser()


def load_state(path: Path) -> List[Dict[str, List[float]]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, list):
        raise ValueError("state file must contain a sample list")
    return value


def write_state(path: Path, samples: List[Dict[str, List[float]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(samples, handle, indent=2, sort_keys=True)
        handle.write("\n")


def default_config_path() -> Path:
    return package_root() / "config" / "remote_defaults.json"


def maybe_write_config(args: argparse.Namespace, fragment: Dict[str, object]) -> None:
    if not args.write_config:
        return
    config_path = Path(args.config_path).expanduser() if args.config_path else default_config_path()
    config = load_json_config(config_path)
    area_slots = config.setdefault("area_slots", {})
    slots = area_slots.setdefault("slots", {})
    slot_config = slots.setdefault(args.slot, {})
    slot_config["visual_calibration"] = fragment
    write_json_config(config_path, config)
    print("[WRITE_CONFIG] slot=%s config_path=%s" % (args.slot, config_path))


def pose_from_slot_observe(slot: Dict) -> Optional[List[float]]:
    observe_pose = slot.get("observe_pose")
    if not isinstance(observe_pose, dict):
        return None
    return [
        float(observe_pose["pos_x"]),
        float(observe_pose["pos_y"]),
        float(observe_pose["pos_z"]),
        float(observe_pose.get("pos_roll", 0.0)),
        float(observe_pose.get("pos_pitch", 1.57079632679)),
        float(observe_pose.get("pos_yaw", 0.0)),
    ]


def guide_pose_for_world_xy(world_xy: Sequence[float], args: argparse.Namespace) -> List[float]:
    x, y = float(world_xy[0]), float(world_xy[1])
    z = float(args.guide_z)
    if args.guide_legacy_sgr_model:
        return list(sgr_grasp_point_to_ee_pose(x, y, z, tool_offset_x=float(args.legacy_tool_offset_x)))
    return [x, y, z, 0.0, float(args.guide_pitch), float(args.guide_yaw)]


def guide_mode(args: argparse.Namespace) -> str:
    return "legacy_tilted_sgr_model" if args.guide_legacy_sgr_model else "vertical_down"


def expected_image_xy_from_affine(affine, world_xy: Sequence[float]) -> Optional[List[float]]:
    row_x, row_y = affine
    a, b, c = row_x
    d, e, f = row_y
    det = a * e - b * d
    if abs(det) < 1e-12:
        return None
    x = float(world_xy[0]) - c
    y = float(world_xy[1]) - f
    u = (e * x - b * y) / det
    v = (-d * x + a * y) / det
    return [u, v]


def choose_detection(detections, world_xy: Sequence[float], existing_samples, args: argparse.Namespace):
    if not detections:
        return None
    if args.vision_mode in ("any", "largest"):
        return max(detections, key=lambda item: item.get("confidence", 0.0))
    if len(existing_samples) < 3:
        print("[EXPECTED_IMAGE] unavailable existing_samples=%d fallback=largest" % len(existing_samples))
        return max(detections, key=lambda item: item.get("confidence", 0.0))
    try:
        affine = affine_from_samples(existing_samples)
        expected = expected_image_xy_from_affine(affine, world_xy)
    except Exception as exc:
        print("[EXPECTED_IMAGE] unavailable error=%s fallback=largest" % exc)
        return max(detections, key=lambda item: item.get("confidence", 0.0))
    if expected is None:
        print("[EXPECTED_IMAGE] unavailable singular fallback=largest")
        return max(detections, key=lambda item: item.get("confidence", 0.0))
    ranked = []
    for detection in detections:
        image_xy = detection.get("image_xy") or []
        if len(image_xy) < 2:
            continue
        dx = float(image_xy[0]) - expected[0]
        dy = float(image_xy[1]) - expected[1]
        ranked.append((dx * dx + dy * dy, detection))
    if not ranked:
        return max(detections, key=lambda item: item.get("confidence", 0.0))
    selected = min(ranked, key=lambda item: item[0])[1]
    print(
        "[EXPECTED_IMAGE] world_xy=(%.3f, %.3f) expected=(%.0f, %.0f) selected=(%.0f, %.0f) detections=%d"
        % (
            float(world_xy[0]),
            float(world_xy[1]),
            expected[0],
            expected[1],
            selected["image_xy"][0],
            selected["image_xy"][1],
            len(detections),
        )
    )
    return selected


def execute_pose(arm, pose: Sequence[float], label: str) -> bool:
    print("[MOVE] %s %s" % (label, [round(float(value), 4) for value in pose]))
    arm.set_pose_target(list(pose))
    plan = arm.plan()
    if isinstance(plan, tuple):
        plan = plan[1]
    arm.clear_pose_targets()
    points = len(plan.joint_trajectory.points)
    print("[PLAN] %s points=%d" % (label, points))
    if points == 0:
        return False
    ok = arm.execute(plan, wait=True)
    arm.stop()
    return bool(ok)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    state_path = Path(args.state_path).expanduser() if args.state_path else default_state_path(args.slot)
    if args.samples:
        known_world_points = parse_samples(args.samples)
        if len(known_world_points) < 3:
            print("ERROR: at least 3 samples are required", file=sys.stderr)
            return 2
    elif args.single_sample:
        known_world_points = parse_samples(args.single_sample, expected_count=1)
    elif args.finalize:
        stored_samples = load_state(state_path)
        if len(stored_samples) < 3:
            print("ERROR: need at least 3 stored samples, found %d in %s" % (len(stored_samples), state_path), file=sys.stderr)
            return 2
        fragment = calibration_config_fragment(stored_samples)
        print("slot_visual_calibration_json:")
        print(json.dumps(fragment, indent=2, sort_keys=True))
        maybe_write_config(args, fragment)
        print("Paste this under area_slots.slots.%s.visual_calibration" % args.slot)
        return 0
    else:
        print("ERROR: provide --samples, --single-sample, or --finalize", file=sys.stderr)
        return 2
    config = load_config()
    slots = configured_area_slot_map(config)
    if args.slot not in slots:
        print("ERROR: unknown slot %s" % args.slot, file=sys.stderr)
        return 2

    import moveit_commander
    import rospy
    from cv_bridge import CvBridge
    from sensor_msgs.msg import Image

    moveit_commander.roscpp_initialize(sys.argv)
    rospy.init_node("sagittarius_remote_slot_visual_calibration", anonymous=True, disable_signals=True)

    arm = moveit_commander.MoveGroupCommander(args.group, robot_description=args.robot_description, ns=args.moveit_ns)
    arm.set_pose_reference_frame(args.reference_frame)
    arm.set_goal_position_tolerance(0.001)
    arm.set_goal_orientation_tolerance(0.001)
    arm.set_max_acceleration_scaling_factor(0.25)
    arm.set_max_velocity_scaling_factor(0.25)

    slot = slots[args.slot]
    observe_pose = pose_from_slot_observe(slot)
    if not args.no_move_observe:
        if observe_pose is None:
            print("ERROR: slot %s has no observe_pose" % args.slot, file=sys.stderr)
            return 2
        if not execute_pose(arm, observe_pose, "%s_observe_pose_initial" % args.slot):
            return 1
        rospy.sleep(0.8)

    vision_config = load_runtime_vision_config(config)
    image_topic = args.image_topic or config["image_topic"]
    collected = []
    existing_samples = load_state(state_path) if state_path.exists() else []
    if args.single_sample and args.reset_state and state_path.exists():
        state_path.unlink()
        existing_samples = []
    for index, world_xy in enumerate(known_world_points, start=1):
        if args.guide_with_gripper:
            guide_pose = guide_pose_for_world_xy(world_xy, args)
            print("[GUIDE_MODE] %s" % guide_mode(args))
            if not execute_pose(arm, guide_pose, "%s_guide_sample_%d" % (args.slot, index)):
                print("ERROR: guide pose plan/execute failed for sample %d" % index, file=sys.stderr)
                return 1
            if not args.no_prompt:
                input(
                    "Place the block center under the vertically-down gripper at sample %d world_xy=(%.3f, %.3f), then press Enter..."
                    % (index, world_xy[0], world_xy[1])
                )
            elif float(args.guide_wait_sec) > 0.0:
                print(
                    "[GUIDE_WAIT] sample=%d seconds=%.1f place block center under gripper now"
                    % (index, float(args.guide_wait_sec))
                )
                rospy.sleep(float(args.guide_wait_sec))
            if observe_pose is None:
                print("ERROR: slot %s has no observe_pose" % args.slot, file=sys.stderr)
                return 2
            if not execute_pose(arm, observe_pose, "%s_observe_pose_sample_%d" % (args.slot, index)):
                print("ERROR: observe pose plan/execute failed after guide sample %d" % index, file=sys.stderr)
                return 1
            rospy.sleep(0.8)
        if not args.no_prompt:
            if not args.guide_with_gripper:
                input(
                    "Place the block center at sample %d world_xy=(%.3f, %.3f), then press Enter to capture..."
                    % (index, world_xy[0], world_xy[1])
                )
        print("[CAPTURE] sample=%d world_xy=(%.3f, %.3f) topic=%s" % (index, world_xy[0], world_xy[1], image_topic))
        selected = None
        for frame_index in range(1, max(1, int(args.vision_frames)) + 1):
            try:
                image_msg = rospy.wait_for_message(image_topic, Image, timeout=8.0)
            except Exception as exc:
                print("[CAPTURE_FRAME] sample=%d frame=%d ok=False error=%s" % (index, frame_index, exc))
                continue
            image = CvBridge().imgmsg_to_cv2(image_msg, "bgr8")
            detections = detect_blocks_with_overlays(
                image,
                vision_config,
                float(config["vision"]["minimum_contour_area"]),
                float(config["vision"]["confidence_floor"]),
            )
            if detections:
                selected = choose_detection(detections, world_xy, existing_samples + collected, args)
                print(
                    "[CAPTURE_RESULT] sample=%d frame=%d color=%s image=(%.0f, %.0f) detections=%d"
                    % (
                        index,
                        frame_index,
                        selected["block"].color,
                        selected["image_xy"][0],
                        selected["image_xy"][1],
                        len(detections),
                    )
                )
                break
            print("[CAPTURE_FRAME] sample=%d frame=%d ok=False detections=0" % (index, frame_index))
        if selected is None:
            print("ERROR: sample %d failed to detect block" % index, file=sys.stderr)
            return 1
        collected.append({"world_xy": world_xy, "image_xy": selected["image_xy"]})

    if args.single_sample:
        stored_samples = load_state(state_path)
        stored_samples.extend(collected)
        write_state(state_path, stored_samples)
        print("[STATE] saved_samples=%d state_path=%s" % (len(stored_samples), state_path))
        if len(stored_samples) >= 3:
            fragment = calibration_config_fragment(stored_samples)
            print("slot_visual_calibration_json:")
            print(json.dumps(fragment, indent=2, sort_keys=True))
            maybe_write_config(args, fragment)
            print("Paste this under area_slots.slots.%s.visual_calibration" % args.slot)
        return 0

    fragment = calibration_config_fragment(collected)
    print("slot_visual_calibration_json:")
    print(json.dumps(fragment, indent=2, sort_keys=True))
    maybe_write_config(args, fragment)
    print("Paste this under area_slots.slots.%s.visual_calibration" % args.slot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
