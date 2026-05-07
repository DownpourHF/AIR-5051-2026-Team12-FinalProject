#!/usr/bin/env python3
"""Deterministic safe executor for R-slot robotic block construction.

The LLM entry point writes a validated target list, but this script owns the
hardware-facing workflow: observe the R slot, filter visual candidates, plan
MoveIt motions, grasp one block, place it, and repeat.  It is deliberately
conservative so that a bad visual frame or an invalid LLM plan cannot become a
blind real-arm command.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("SGLC_PACKAGE_ROOT", str(SCRIPT_DIR.parent))
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sagittarius_language_control_remote.area_slots import configured_area_slot_map
from sagittarius_language_control_remote.cli_utils import strip_ros_special_args
from sagittarius_language_control_remote.demo_director import (
    blueprint_from_safe_plan,
    caption_for_phase,
    default_plan_rationale,
    parse_bool_flag,
    speak_text,
)
from sagittarius_language_control_remote.r_slot_pyramid import (
    calibrated_candidates,
    calibration_sample_bounds,
    effective_vertical_grasp_z_bias,
    place_release_z,
    plane_2x2_targets,
    pyramid_3_4_2_1_targets,
    pyramid_targets,
    select_next_candidate,
    vertical_pick_z,
)
from sagittarius_language_control_remote.sgr_grasp_model import sgr_grasp_point_to_ee_pose
from sagittarius_language_control_remote.settings import load_config
from sagittarius_language_control_remote.slot_visual_calibration import load_affine_from_slot
from sagittarius_language_control_remote.runtime_state import RuntimeStateStore
from sagittarius_language_control_remote.vision_pipeline import detect_blocks_with_overlays, load_runtime_vision_config, world_to_image


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a controlled structure from blocks visible in R slot. Defaults to plan-only."
    )
    parser.add_argument(
        "--motion-profile",
        choices=["manual", "two_stage_release", "upper_edge_grasp"],
        default="manual",
        help="Apply a saved field-tested motion profile before executing. Explicit CLI arguments override profile values.",
    )
    parser.add_argument("--source-slot", default="R", help="Source area slot with observe pose and visual calibration")
    parser.add_argument("--execute", action="store_true", help="Execute pick/place motions after successful plans")
    parser.add_argument("--layout", choices=["pyramid", "plane2x2", "pyramid3_4_2_1", "llm_custom"], default="pyramid", help="Target structure layout")
    parser.add_argument("--plan-json", default=None, help="Safe plan JSON path used when --layout llm_custom")
    parser.add_argument("--max-blocks", type=int, default=None, choices=list(range(1, 11)), help="How many targets to process; defaults to the full selected layout")
    parser.add_argument("--image-topic", default=None, help="ROS image topic override; defaults to config image_topic")
    parser.add_argument("--vision-frames", type=int, default=3, help="Frames to try each observation")
    parser.add_argument("--min-initial-detections", type=int, default=3, help="Initial usable candidate count required before starting")
    parser.add_argument("--candidate-min-distance", type=float, default=0.025, help="Minimum calibrated XY distance between selected candidates")
    parser.add_argument("--calibration-margin", type=float, default=0.04, help="Allowed margin around slot calibration sample bounds")
    parser.add_argument("--group", default="sagittarius_arm", help="MoveIt arm group")
    parser.add_argument("--gripper-group", default="sagittarius_gripper", help="MoveIt gripper group")
    parser.add_argument("--robot-description", default="/sgr532/robot_description", help="MoveIt robot_description parameter")
    parser.add_argument("--moveit-ns", default="/sgr532", help="MoveIt namespace")
    parser.add_argument("--reference-frame", default="sgr532/base_link", help="Pose reference frame")
    parser.add_argument("--build-x", type=float, default=None, help="Bottom-left build x; defaults to grid origin x")
    parser.add_argument("--build-y", type=float, default=None, help="Build y; defaults to grid origin y")
    parser.add_argument("--cell-size", type=float, default=None, help="Bottom block spacing; defaults to grid cell_size")
    parser.add_argument("--bottom-place-z", type=float, default=None, help="Vertical place z for bottom blocks")
    parser.add_argument("--layer-height", type=float, default=None, help="Top block z increment; defaults to grid layer_height")
    parser.add_argument("--place-approach-clearance", type=float, default=0.07, help="Vertical place approach clearance")
    parser.add_argument("--top-place-approach-clearance", type=float, default=None, help="Optional approach clearance used only for targets on the highest layer")
    parser.add_argument(
        "--place-style",
        choices=["vertical", "legacy"],
        default="vertical",
        help="Placement posture. vertical is safer for stacking; legacy mimics old sgr_ctrl placement.",
    )
    parser.add_argument("--allow-legacy-place-fallback", action="store_true", help="Try legacy place if vertical place planning fails")
    parser.add_argument(
        "--pick-style",
        choices=["legacy", "vertical", "auto"],
        default="legacy",
        help="Pick posture. legacy keeps the old tilted sgr_ctrl model; vertical is better near low-y R edge; auto tries legacy then vertical.",
    )
    parser.add_argument("--legacy-tool-offset-x", type=float, default=-0.07, help="Old sgr_ctrl local x offset")
    parser.add_argument("--legacy-pick-z", type=float, default=0.02, help="Old sgr_ctrl PICK_XYZ target z before tool offset")
    parser.add_argument("--legacy-place-z", type=float, default=0.02, help="Old sgr_ctrl PUT_XYZ target z before tool offset")
    parser.add_argument("--vertical-pick-z", type=float, default=None, help="Vertical pick z; defaults to source slot pick_z")
    parser.add_argument("--pick-x-bias", type=float, default=-0.005, help="Bias added to calibrated source pick x, in meters")
    parser.add_argument("--pick-y-bias", type=float, default=0.0, help="Bias added to calibrated source pick y, in meters")
    parser.add_argument("--grasp-profile", choices=["center", "high_side"], default="center", help="center keeps current pick height; high_side raises the vertical grasp point slightly")
    parser.add_argument("--vertical-grasp-z-bias", type=float, default=0.0, help="Extra vertical pick height for vertical grasp, in meters")
    parser.add_argument("--high-side-default-z-bias", type=float, default=0.010, help="Default high_side grasp z bias when --vertical-grasp-z-bias is not set")
    parser.add_argument("--max-vertical-grasp-z-bias", type=float, default=0.018, help="Safety cap for vertical grasp z bias")
    parser.add_argument("--place-release-z-bias", type=float, default=0.0, help="Extra release height for non-bottom-layer vertical placements")
    parser.add_argument(
        "--place-release-bias-scope",
        choices=["upper", "all"],
        default="upper",
        help="Apply release z bias only above layer 0, or to all placements for dense planar insertion tests",
    )
    parser.add_argument("--gripper-close-position", type=float, default=-0.022, help="Joint target used when closing each gripper finger")
    parser.add_argument("--gripper-command-topic", default="/sgr532/gripper/command", help="Direct std_msgs/Float64 gripper command topic; empty uses MoveIt gripper group")
    parser.add_argument("--gripper-close-repeats", type=int, default=2, help="How many close commands to send before lifting")
    parser.add_argument("--gripper-close-hold-sec", type=float, default=1.5, help="Settling time after the final close command before lifting")
    parser.add_argument("--two-stage-release", action="store_true", help="Partially open at place_down, lift slightly, then fully open")
    parser.add_argument("--release-partial-position", type=float, default=-0.016, help="Gripper command used for the first partial release stage")
    parser.add_argument(
        "--release-lift-target",
        choices=["approach", "dz"],
        default="approach",
        help="After partial release, move to the pre-descent approach pose or lift by --release-lift-dz before fully opening",
    )
    parser.add_argument("--release-lift-dz", type=float, default=0.010, help="Vertical lift after partial release before fully opening, in meters")
    parser.add_argument("--release-partial-hold-sec", type=float, default=0.4, help="Settling time after the partial release command")
    parser.add_argument("--source-prelift-dz", type=float, default=0.0, help="Optional small guarded lift after close before the full source lift")
    parser.add_argument(
        "--drop-in-place-after-pick",
        action="store_true",
        help="After lifting a picked block, open the gripper at the source lift pose and finish this target without moving to the build area.",
    )
    parser.add_argument("--velocity-scale", type=float, default=0.30, help="MoveIt velocity scaling")
    parser.add_argument("--acceleration-scale", type=float, default=0.30, help="MoveIt acceleration scaling")
    parser.add_argument("--director-state", default="true")
    parser.add_argument("--director-tts", default="false")
    parser.add_argument("--plan-rationale", default=None)
    parser.add_argument("--wait-for-refill", default="true")
    parser.add_argument("--required-color-timeout-sec", type=float, default=0.0)
    parser.add_argument("--pre-pick-reobserve", default="true")
    parser.add_argument("--recovery-retries", type=int, default=2)
    return parser


MOTION_PROFILES = {
    "two_stage_release": {
        "pick_style": "vertical",
        "grasp_profile": "center",
        "vertical_pick_z": 0.090,
        "vertical_grasp_z_bias": 0.0,
        "bottom_place_z": 0.090,
        "place_release_z_bias": 0.0,
        "place_approach_clearance": 0.070,
        "top_place_approach_clearance": 0.025,
        "two_stage_release": True,
        "release_partial_position": -0.016,
        "release_lift_target": "approach",
        "release_lift_dz": 0.010,
        "release_partial_hold_sec": 0.4,
        "pick_x_bias": -0.005,
        "pick_y_bias": 0.0,
    },
    "upper_edge_grasp": {
        "pick_style": "vertical",
        "grasp_profile": "high_side",
        "vertical_grasp_z_bias": 0.016,
        "bottom_place_z": 0.114,
        "place_release_z_bias": 0.0,
        "place_approach_clearance": 0.025,
        "two_stage_release": False,
        "pick_x_bias": -0.005,
        "pick_y_bias": 0.0,
    },
}


def _cli_option_present(argv: Sequence[str], dest: str) -> bool:
    option = "--" + dest.replace("_", "-")
    for item in argv:
        if item == option or item.startswith(option + "="):
            return True
    return False


def _apply_motion_profile(args: argparse.Namespace, argv: Sequence[str]) -> argparse.Namespace:
    profile_name = getattr(args, "motion_profile", "manual")
    if profile_name == "manual":
        return args
    profile = MOTION_PROFILES[profile_name]
    for dest, value in profile.items():
        if not _cli_option_present(argv, dest):
            setattr(args, dest, value)
    return args


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    clean_argv = strip_ros_special_args(argv)
    return _apply_motion_profile(build_arg_parser().parse_args(clean_argv), clean_argv)


def _pose(x: float, y: float, z: float) -> List[float]:
    return [float(x), float(y), float(z), 0.0, math.pi / 2.0, 0.0]


def _offset_pose_z(pose: Sequence[float], dz: float) -> List[float]:
    result = [float(value) for value in pose]
    result[2] += float(dz)
    return result


def _legacy_pose(x: float, y: float, z: float, args: argparse.Namespace) -> List[float]:
    return list(sgr_grasp_point_to_ee_pose(x, y, z, tool_offset_x=float(args.legacy_tool_offset_x)))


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


def _default_bottom_place_z(config: Dict, args: argparse.Namespace) -> float:
    if args.bottom_place_z is not None:
        return float(args.bottom_place_z)
    slots = configured_area_slot_map(config)
    for slot_name in (config.get("area_slots") or {}).get("build_slots", []):
        if slot_name in slots:
            return float(slots[slot_name].get("place_z", 0.10))
    return 0.10


def _custom_targets_from_plan(args: argparse.Namespace) -> List[Dict[str, object]]:
    if not args.plan_json:
        raise ValueError("--plan-json is required when --layout llm_custom")
    with Path(args.plan_json).expanduser().open("r", encoding="utf-8") as handle:
        plan = json.load(handle)
    targets = plan.get("targets")
    if not isinstance(targets, list) or not targets:
        raise ValueError("safe plan JSON must contain non-empty targets")
    result: List[Dict[str, object]] = []
    for index, target in enumerate(targets, start=1):
        xy = target.get("xy")
        if not isinstance(xy, Sequence) or len(xy) < 2:
            raise ValueError("target %d missing xy" % index)
        layer = int(target.get("layer", 0))
        if args.bottom_place_z is not None:
            z = float(args.bottom_place_z) + layer * float(args.layer_height if args.layer_height is not None else 0.04)
        else:
            z = float(target["z"])
        result.append(
            {
                "label": str(target.get("label") or "target_%02d" % index),
                "xy": (float(xy[0]), float(xy[1])),
                "z": z,
                "layer": layer,
                "required_color": target.get("required_color"),
                "any_color": bool(target.get("any_color", True)),
                "placement_order": int(target.get("placement_order", index)),
            }
        )
    return sorted(result, key=lambda item: int(item.get("placement_order", 0)))


def _target_plan(config: Dict, args: argparse.Namespace) -> List[Dict[str, object]]:
    grid = config["grid"]
    origin_x = float(args.build_x if args.build_x is not None else grid["origin_world"][0])
    origin_y = float(args.build_y if args.build_y is not None else grid["origin_world"][1])
    cell_size = float(args.cell_size if args.cell_size is not None else grid["cell_size"])
    layer_height = float(args.layer_height if args.layer_height is not None else grid["layer_height"])
    if args.layout == "llm_custom":
        targets = _custom_targets_from_plan(args)
    elif args.layout == "plane2x2":
        targets = plane_2x2_targets(
            origin_x=origin_x,
            origin_y=origin_y,
            cell_size=cell_size,
            place_z=_default_bottom_place_z(config, args),
        )
    elif args.layout == "pyramid3_4_2_1":
        targets = pyramid_3_4_2_1_targets(
            origin_x=origin_x,
            origin_y=origin_y,
            cell_size=cell_size,
            bottom_z=_default_bottom_place_z(config, args),
            layer_height=layer_height,
        )
    else:
        targets = pyramid_targets(
            origin_x=origin_x,
            origin_y=origin_y,
            cell_size=cell_size,
            bottom_z=_default_bottom_place_z(config, args),
            layer_height=layer_height,
        )
    limit = len(targets) if args.max_blocks is None else int(args.max_blocks)
    selected_targets = targets[:limit]
    _annotate_top_layer(selected_targets)
    return selected_targets


def _allows_source_reuse(args: argparse.Namespace) -> bool:
    return args.layout in ("pyramid3_4_2_1", "llm_custom")


def _initial_detection_requirement(args: argparse.Namespace, target_count: int) -> int:
    requested = int(args.min_initial_detections)
    if _allows_source_reuse(args):
        requested = min(requested, 1)
    return min(requested, int(target_count))


def _highest_layer(targets: Sequence[Dict[str, object]]) -> int:
    if not targets:
        return 0
    return max(int(target.get("layer", 0)) for target in targets)


def _annotate_top_layer(targets: Sequence[Dict[str, object]]) -> None:
    top_layer = _highest_layer(targets)
    for target in targets:
        target["is_top_layer"] = int(target.get("layer", 0)) == top_layer


def _place_poses(target: Dict[str, object], args: argparse.Namespace) -> Tuple[List[float], List[float], List[float]]:
    tx, ty = target["xy"]
    place_z = place_release_z(
        target,
        place_release_z_bias=float(args.place_release_z_bias),
        scope=args.place_release_bias_scope,
    )
    if args.place_style == "legacy":
        place_down = _legacy_pose(tx, ty, float(args.legacy_place_z) + float(target.get("layer", 0)) * float(args.layer_height or 0.04), args)
        return _offset_pose_z(place_down, 0.04), place_down, _offset_pose_z(place_down, 0.08)
    place_down = _pose(tx, ty, place_z)
    clearance = float(args.place_approach_clearance)
    if target.get("is_top_layer") and args.top_place_approach_clearance is not None:
        clearance = float(args.top_place_approach_clearance)
    return _pose(tx, ty, place_z + clearance), place_down, _pose(tx, ty, place_z + clearance)


def _candidate_overlay_items(candidates: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    overlays: List[Dict[str, object]] = []
    for index, candidate in enumerate(candidates, start=1):
        candidate["index"] = index
        overlays.append(
            {
                "index": index,
                "block_id": candidate.get("block_id"),
                "color": candidate.get("color"),
                "image_xy": [float(candidate["image_xy"][0]), float(candidate["image_xy"][1])],
                "calibrated_xy": [float(candidate["calibrated_xy"][0]), float(candidate["calibrated_xy"][1])],
                "confidence": float(candidate.get("confidence", 0.0)),
                "status": "usable",
            }
        )
    return overlays


def _selected_pick_overlay(candidate: Dict[str, object]) -> Dict[str, object]:
    overlay = {
        "index": int(candidate.get("index", 0)),
        "block_id": candidate.get("block_id"),
        "color": candidate.get("color"),
        "image_xy": [float(candidate["image_xy"][0]), float(candidate["image_xy"][1])],
        "calibrated_xy": [float(candidate["calibrated_xy"][0]), float(candidate["calibrated_xy"][1])],
        "confidence": float(candidate.get("confidence", 0.0)),
    }
    if "raw_calibrated_xy" in candidate:
        overlay["raw_calibrated_xy"] = [
            float(candidate["raw_calibrated_xy"][0]),
            float(candidate["raw_calibrated_xy"][1]),
        ]
    if "pick_xy_bias" in candidate:
        overlay["pick_xy_bias"] = [float(candidate["pick_xy_bias"][0]), float(candidate["pick_xy_bias"][1])]
    return overlay


def _place_target_overlay(target: Dict[str, object], vision_config: Dict[str, object]) -> Dict[str, object]:
    tx, ty = target["xy"]
    image_xy = world_to_image(vision_config, float(tx), float(ty))
    return {
        "label": str(target.get("label") or "target"),
        "xy": [float(tx), float(ty)],
        "z": float(target["z"]),
        "layer": int(target.get("layer", 0)),
        "image_xy": [float(image_xy[0]), float(image_xy[1])] if image_xy is not None else None,
    }


def _filter_candidates_for_target(candidates: Sequence[Dict[str, object]], target: Dict[str, object]) -> List[Dict[str, object]]:
    required_color = target.get("required_color")
    if target.get("any_color", True) or required_color in (None, ""):
        return [dict(candidate) for candidate in candidates]
    return [dict(candidate) for candidate in candidates if str(candidate.get("color")) == str(required_color)]


def _candidate_with_pick_bias(candidate: Dict[str, object], args: argparse.Namespace) -> Dict[str, object]:
    result = dict(candidate)
    raw_x, raw_y = result["calibrated_xy"]
    biased_x = float(raw_x) + float(args.pick_x_bias)
    biased_y = float(raw_y) + float(args.pick_y_bias)
    result["raw_calibrated_xy"] = [float(raw_x), float(raw_y)]
    result["calibrated_xy"] = [biased_x, biased_y]
    result["pick_xy_bias"] = [float(args.pick_x_bias), float(args.pick_y_bias)]
    return result


def _director_update(
    state_store: RuntimeStateStore,
    phase: str,
    *,
    step: Optional[str] = None,
    director_enabled: bool = True,
    tts_enabled: bool = False,
    **fields,
) -> None:
    payload = {"phase": phase, "execution_step": step}
    if director_enabled:
        payload.update(caption_for_phase(phase, fallback_step=step))
    payload.update(fields)
    caption = payload.get("director_caption")
    if tts_enabled and caption:
        payload["tts_event_id"] = speak_text(str(caption), enabled=True)
    state_store.update(**payload)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    config = load_config()
    state_store = RuntimeStateStore(config["cache_dir"])
    director_enabled = parse_bool_flag(args.director_state)
    tts_enabled = parse_bool_flag(args.director_tts)
    wait_for_refill = parse_bool_flag(args.wait_for_refill)
    pre_pick_reobserve = parse_bool_flag(args.pre_pick_reobserve)
    recovery_retries = max(0, int(args.recovery_retries))
    slots = configured_area_slot_map(config)
    if args.source_slot not in slots:
        print("ERROR: missing source slot %s" % args.source_slot, file=sys.stderr)
        return 2
    slot = slots[args.source_slot]
    observe_pose = _pose_from_slot_observe(slot)
    if observe_pose is None:
        print("ERROR: source slot %s has no observe_pose" % args.source_slot, file=sys.stderr)
        return 2
    affine = load_affine_from_slot(slot)
    if affine is None:
        print("ERROR: source slot %s has no visual_calibration affine" % args.source_slot, file=sys.stderr)
        return 2

    import moveit_commander
    import rospy
    from cv_bridge import CvBridge
    from sensor_msgs.msg import Image
    from std_msgs.msg import Float64

    moveit_commander.roscpp_initialize(sys.argv)
    rospy.init_node("sagittarius_remote_r_slot_pyramid", anonymous=True, disable_signals=True)
    arm = moveit_commander.MoveGroupCommander(args.group, robot_description=args.robot_description, ns=args.moveit_ns)
    gripper = moveit_commander.MoveGroupCommander(args.gripper_group, robot_description=args.robot_description, ns=args.moveit_ns)
    gripper_pub = rospy.Publisher(args.gripper_command_topic, Float64, queue_size=1) if args.gripper_command_topic else None
    arm.set_pose_reference_frame(args.reference_frame)
    gripper.set_pose_reference_frame(args.reference_frame)
    arm.set_goal_position_tolerance(0.001)
    arm.set_goal_orientation_tolerance(0.001)
    gripper.set_goal_joint_tolerance(0.001)
    arm.set_max_acceleration_scaling_factor(float(args.acceleration_scale))
    arm.set_max_velocity_scaling_factor(float(args.velocity_scale))

    vision_config = load_runtime_vision_config(config)
    image_topic = args.image_topic or config["image_topic"]
    targets = _target_plan(config, args)
    safe_plan = {"name": args.layout, "layout": args.layout, "source_slot": args.source_slot, "targets": targets}
    blueprint = blueprint_from_safe_plan(safe_plan)
    plan_rationale = args.plan_rationale or default_plan_rationale(safe_plan)
    state_store.clear()
    _director_update(
        state_store,
        "r_slot.initialized",
        step="initialized",
        director_enabled=director_enabled,
        tts_enabled=tts_enabled,
        goal_text="R-slot %s" % args.layout,
        current_target_id=None,
        completed_count=0,
        target_count=len(targets),
        last_error=None,
        detected_blocks=0,
        usable_candidates=0,
        candidate_overlays=[],
        selected_pick=None,
        current_place_target=None,
        safe_plan=safe_plan,
        blueprint=blueprint,
        plan_rationale=plan_rationale,
        refill_request=None,
        recovery_status=None,
    )
    bounds = calibration_sample_bounds(slot, margin=float(args.calibration_margin))
    used_source_xy: List[Tuple[float, float]] = []
    try:
        vertical_bias = effective_vertical_grasp_z_bias(
            grasp_profile=args.grasp_profile,
            vertical_grasp_z_bias=float(args.vertical_grasp_z_bias),
            high_side_default_z_bias=float(args.high_side_default_z_bias),
            max_vertical_grasp_z_bias=float(args.max_vertical_grasp_z_bias),
        )
    except ValueError as exc:
        print("ERROR: %s" % exc, file=sys.stderr)
        return 2

    print("[LAYOUT] %s blocks=%d" % (args.layout, len(targets)))
    print("[MOTION_PROFILE] %s" % args.motion_profile)
    print("[TARGETS] %s" % [
        {
            "label": item["label"],
            "xy": [round(item["xy"][0], 4), round(item["xy"][1], 4)],
            "z": round(float(item["z"]), 4),
            "top": bool(item.get("is_top_layer")),
        }
        for item in targets
    ])
    print("[SOURCE_BOUNDS] %s" % (bounds,))
    print(
        "[GRASP_PROFILE] profile=%s vertical_z_bias=%.3f place_release_z_bias=%.3f place_release_scope=%s%s"
        % (
            args.grasp_profile,
            vertical_bias,
            float(args.place_release_z_bias),
            args.place_release_bias_scope,
            " high_side_grasp=True" if args.grasp_profile == "high_side" else "",
        )
    )
    print("[PICK_BIAS] x=%.3f y=%.3f" % (float(args.pick_x_bias), float(args.pick_y_bias)))
    if args.two_stage_release:
        print(
            "[TWO_STAGE_RELEASE] partial=%.3f lift_target=%s lift_dz=%.3f hold=%.2f"
            % (
                float(args.release_partial_position),
                args.release_lift_target,
                float(args.release_lift_dz),
                float(args.release_partial_hold_sec),
            )
        )
    if args.top_place_approach_clearance is not None:
        print(
            "[TOP_CLEARANCE] top_layer_only=%.3f default_clearance=%.3f"
            % (float(args.top_place_approach_clearance), float(args.place_approach_clearance))
        )

    def require(label: str, ok: bool) -> None:
        if not ok:
            raise RuntimeError("%s failed" % label)

    def plan_pose(label: str, pose: List[float], *, force_execute: bool = False) -> bool:
        _director_update(state_store, "r_slot.planning", step=label, director_enabled=director_enabled)
        print("[MOVE] %s pose=(%.3f, %.3f, %.3f, %.3f, %.3f, %.3f)" % ((label,) + tuple(pose)))
        arm.set_pose_target(pose)
        plan = arm.plan()
        if isinstance(plan, tuple):
            plan = plan[1]
        arm.clear_pose_targets()
        points = len(plan.joint_trajectory.points)
        print("[PLAN] %s points=%d" % (label, points))
        if points == 0:
            _director_update(
                state_store,
                "r_slot.plan_failed",
                step=label,
                director_enabled=director_enabled,
                last_error={"message": "%s plan has 0 points" % label},
            )
            return False
        if args.execute or force_execute:
            _director_update(state_store, "r_slot.executing", step=label, director_enabled=director_enabled)
            ok = arm.execute(plan, wait=True)
            arm.stop()
            rospy.sleep(0.8)
            print("[EXEC] %s ok=%s" % (label, ok))
            _director_update(
                state_store,
                "r_slot.executed" if ok else "r_slot.execute_failed",
                step=label,
                director_enabled=director_enabled,
            )
            return bool(ok)
        return True

    def gripper_to(label: str, joints: List[float]) -> bool:
        print("[GRIPPER] %s %s" % (label, joints))
        if not args.execute:
            return True
        if gripper_pub is not None:
            value = float(joints[0])
            for _ in range(5):
                gripper_pub.publish(Float64(data=value))
                rospy.sleep(0.18)
            rospy.sleep(0.7)
            print("[GRIPPER_RESULT] %s topic=%s value=%.3f ok=True" % (label, args.gripper_command_topic, value))
            return True
        gripper.set_joint_value_target(joints)
        ok = gripper.go(wait=True)
        gripper.stop()
        rospy.sleep(1.0)
        print("[GRIPPER_RESULT] %s ok=%s" % (label, ok))
        return bool(ok)

    def close_gripper_for_pick(label: str) -> bool:
        close_position = float(args.gripper_close_position)
        repeats = max(1, int(args.gripper_close_repeats))
        for repeat_index in range(1, repeats + 1):
            if not gripper_to("%s_close_%d" % (label, repeat_index), [close_position, close_position]):
                return False
        if args.execute:
            hold_sec = max(0.0, float(args.gripper_close_hold_sec))
            print("[GRIPPER_HOLD] %s seconds=%.2f" % (label, hold_sec))
            rospy.sleep(hold_sec)
        return True

    def observe_candidates(cycle_index: int) -> List[Dict[str, object]]:
        _director_update(
            state_store,
            "r_slot.observing",
            step="%d_observe_R" % cycle_index,
            director_enabled=director_enabled,
            tts_enabled=tts_enabled,
            refill_request=None,
        )
        require("%d_observe_R" % cycle_index, plan_pose("%d_observe_R" % cycle_index, observe_pose, force_execute=True))
        print("[VISION] cycle=%d waiting topic=%s frames=%d" % (cycle_index, image_topic, int(args.vision_frames)))
        last_candidates: List[Dict[str, object]] = []
        for frame_index in range(1, max(1, int(args.vision_frames)) + 1):
            try:
                image_msg = rospy.wait_for_message(image_topic, Image, timeout=6.0)
            except Exception as exc:
                print("[VISION_FRAME] cycle=%d frame=%d ok=False error=%s" % (cycle_index, frame_index, exc))
                continue
            image = CvBridge().imgmsg_to_cv2(image_msg, "bgr8")
            detections = detect_blocks_with_overlays(
                image,
                vision_config,
                float(config["vision"]["minimum_contour_area"]),
                float(config["vision"]["confidence_floor"]),
            )
            candidates = calibrated_candidates(detections, affine, bounds=bounds)
            overlays = _candidate_overlay_items(candidates)
            last_candidates = candidates
            _director_update(
                state_store,
                "r_slot.detecting",
                step="%d_vision_frame_%d" % (cycle_index, frame_index),
                director_enabled=director_enabled,
                detected_blocks=len(detections),
                usable_candidates=len(candidates),
                candidate_overlays=overlays,
                director_caption="%d usable blocks detected" % len(candidates),
                director_caption_zh="识别到 %d 个可用方块" % len(candidates),
            )
            print(
                "[VISION_FRAME] cycle=%d frame=%d detected=%d usable=%d candidates=%s"
                % (
                    cycle_index,
                    frame_index,
                    len(detections),
                    len(candidates),
                    [
                        "%s img=(%.0f,%.0f) xy=(%.3f,%.3f) conf=%.2f"
                        % (
                            item["color"],
                            item["image_xy"][0],
                            item["image_xy"][1],
                            item["calibrated_xy"][0],
                            item["calibrated_xy"][1],
                            item["confidence"],
                        )
                        for item in candidates
                    ],
                )
            )
            if candidates:
                return candidates
        return last_candidates

    def pick_poses(candidate: Dict[str, object], style: str) -> Tuple[List[float], List[float], List[float]]:
        pick_x, pick_y = candidate["calibrated_xy"]
        if style == "vertical":
            base_pick_z = float(args.vertical_pick_z if args.vertical_pick_z is not None else slot.get("pick_z", 0.09))
            pick_z = vertical_pick_z(
                base_pick_z,
                grasp_profile=args.grasp_profile,
                vertical_grasp_z_bias=float(args.vertical_grasp_z_bias),
                high_side_default_z_bias=float(args.high_side_default_z_bias),
                max_vertical_grasp_z_bias=float(args.max_vertical_grasp_z_bias),
            )
            pick_down = _pose(pick_x, pick_y, pick_z)
            return _offset_pose_z(pick_down, 0.08), pick_down, _offset_pose_z(pick_down, 0.08)
        pick_down = _legacy_pose(pick_x, pick_y, float(args.legacy_pick_z), args)
        return _offset_pose_z(pick_down, 0.04), pick_down, _offset_pose_z(pick_down, 0.08)

    def pick_style_order() -> List[str]:
        if args.pick_style == "auto":
            return ["legacy", "vertical"]
        return [args.pick_style]

    def wait_until_candidates(cycle_index: int, required_count: int, *, reason: str) -> List[Dict[str, object]]:
        candidates = observe_candidates(cycle_index)
        required = max(1, int(required_count))
        while len(candidates) < required:
            if not wait_for_refill:
                return candidates
            needed = required - len(candidates)
            _director_update(
                state_store,
                "r_slot.waiting_for_refill",
                step=reason,
                director_enabled=director_enabled,
                tts_enabled=tts_enabled,
                usable_candidates=len(candidates),
                refill_request={"needed": needed, "available": len(candidates), "required": required, "source_slot": args.source_slot},
                recovery_status=None,
                director_caption="Please add %d block%s to the R slot" % (needed, "" if needed == 1 else "s"),
                director_caption_zh="请向 R 区补充 %d 个方块" % needed,
            )
            print("[REFILL_WAIT] reason=%s usable=%d required=%d" % (reason, len(candidates), required))
            rospy.sleep(2.0)
            candidates = observe_candidates(cycle_index)
        return candidates

    def wait_for_target_candidates(
        cycle_index: int,
        target: Dict[str, object],
        *,
        base_candidates: Optional[List[Dict[str, object]]] = None,
    ) -> List[Dict[str, object]]:
        candidates = base_candidates if base_candidates is not None else wait_until_candidates(
            cycle_index,
            1,
            reason="%s_refill" % target["label"],
        )
        required_color = target.get("required_color")
        filtered = _filter_candidates_for_target(candidates, target)
        if filtered or target.get("any_color", True) or required_color in (None, ""):
            return filtered

        started_at = time.time()
        while not filtered:
            timeout = float(args.required_color_timeout_sec)
            if timeout > 0.0 and time.time() - started_at > timeout:
                return []
            if not wait_for_refill:
                return []
            _director_update(
                state_store,
                "r_slot.color_wait",
                step="%s_wait_%s" % (target["label"], required_color),
                director_enabled=director_enabled,
                tts_enabled=tts_enabled,
                usable_candidates=len(candidates),
                refill_request={
                    "needed": 1,
                    "available": len(candidates),
                    "required": 1,
                    "required_color": required_color,
                    "source_slot": args.source_slot,
                },
                director_caption="Please add a %s block to the R slot" % required_color,
                director_caption_zh="请向 R 区补充 %s 方块" % required_color,
            )
            print("[COLOR_WAIT] target=%s required_color=%s usable=%d" % (target["label"], required_color, len(candidates)))
            rospy.sleep(2.0)
            candidates = observe_candidates(cycle_index)
            filtered = _filter_candidates_for_target(candidates, target)
        return filtered

    try:
        require("open_initial", gripper_to("open_initial", [0.0, 0.0]))
        initial_required = _initial_detection_requirement(args, len(targets))
        initial_candidates = wait_until_candidates(0, initial_required, reason="initial_refill")
        if len(initial_candidates) < initial_required:
            raise RuntimeError("not enough initial R candidates: usable=%d required=%d" % (len(initial_candidates), initial_required))

        for index, target in enumerate(targets, start=1):
            _director_update(
                state_store,
                "r_slot.target_started",
                step="target_%d_started" % index,
                director_enabled=director_enabled,
                tts_enabled=tts_enabled,
                current_target_id=target["label"],
                current_place_target=_place_target_overlay(target, vision_config),
                refill_request=None,
                recovery_status=None,
                director_caption="Starting target %d: %s" % (index, target["label"]),
                director_caption_zh="开始第 %d 块：%s" % (index, target["label"]),
            )

            selected_pick_style = None
            selected_pick_poses = None
            candidate = None
            retry_rejected_xy: List[Tuple[float, float]] = []
            last_candidates = initial_candidates if index == 1 else None
            for attempt in range(0, recovery_retries + 1):
                if attempt > 0:
                    _director_update(
                        state_store,
                        "r_slot.recovering",
                        step="%s_retry_%d" % (target["label"], attempt),
                        director_enabled=director_enabled,
                        tts_enabled=tts_enabled,
                        recovery_status="retry %d/%d: re-observing and selecting another candidate" % (attempt, recovery_retries),
                        selected_pick=None,
                        director_caption="Recovering: re-observing and selecting another block",
                        director_caption_zh="恢复中：重新观察并选择另一个方块",
                    )
                    last_candidates = None
                candidates = wait_for_target_candidates(index, target, base_candidates=last_candidates)
                last_candidates = None
                candidate = select_next_candidate(
                    candidates,
                    retry_rejected_xy if _allows_source_reuse(args) else list(used_source_xy) + retry_rejected_xy,
                    min_distance=float(args.candidate_min_distance),
                )
                if candidate is None:
                    if attempt >= recovery_retries:
                        break
                    continue
                if pre_pick_reobserve:
                    refreshed = wait_for_target_candidates(index, target)
                    refined = select_next_candidate(
                        refreshed,
                        retry_rejected_xy if _allows_source_reuse(args) else list(used_source_xy) + retry_rejected_xy,
                        min_distance=float(args.candidate_min_distance),
                    )
                    if refined is not None:
                        candidate = refined
                candidate = _candidate_with_pick_bias(candidate, args)
                pick_x, pick_y = candidate["calibrated_xy"]
                print(
                    "[SELECT] target=%s color=%s image=(%.0f,%.0f) raw_xy=(%.3f,%.3f) pick_xy=(%.3f,%.3f) bias=(%.3f,%.3f) confidence=%.2f attempt=%d"
                    % (
                        target["label"],
                        candidate["color"],
                        candidate["image_xy"][0],
                        candidate["image_xy"][1],
                        candidate["raw_calibrated_xy"][0],
                        candidate["raw_calibrated_xy"][1],
                        pick_x,
                        pick_y,
                        candidate["pick_xy_bias"][0],
                        candidate["pick_xy_bias"][1],
                        candidate["confidence"],
                        attempt,
                    )
                )
                _director_update(
                    state_store,
                    "r_slot.pick_selected",
                    step="select_%s" % target["label"],
                    director_enabled=director_enabled,
                    tts_enabled=tts_enabled,
                    selected_block={"block_id": candidate.get("block_id"), "color": candidate.get("color")},
                    selected_pick=_selected_pick_overlay(candidate),
                    current_place_target=_place_target_overlay(target, vision_config),
                    recovery_status=None,
                    director_caption="Selecting %s block as pick #%s" % (candidate.get("color"), candidate.get("index", "?")),
                    director_caption_zh="选择 %s 方块作为候选 #%s" % (candidate.get("color"), candidate.get("index", "?")),
                )
                for pick_style in pick_style_order():
                    source_approach, pick_down, source_lift = pick_poses(candidate, pick_style)
                    if plan_pose("%s_source_approach_%s" % (target["label"], pick_style), source_approach):
                        selected_pick_style = pick_style
                        selected_pick_poses = (source_approach, pick_down, source_lift)
                        break
                    print("[PICK_STYLE_REJECTED] target=%s style=%s reason=source_approach_plan_failed" % (target["label"], pick_style))
                if selected_pick_poses is not None:
                    break
                retry_rejected_xy.append((float(pick_x), float(pick_y)))
            if selected_pick_poses is None:
                raise RuntimeError("%s_source_approach failed" % target["label"])
            pick_x, pick_y = candidate["calibrated_xy"]
            if not _allows_source_reuse(args):
                used_source_xy.append((float(pick_x), float(pick_y)))
            source_approach, pick_down, source_lift = selected_pick_poses
            print(
                "[PICK_STYLE] target=%s style=%s grasp_profile=%s pick_down_z=%.3f"
                % (target["label"], selected_pick_style, args.grasp_profile, pick_down[2])
            )
            _director_update(
                state_store,
                "r_slot.pick_planning",
                step="%s_pick_style_%s" % (target["label"], selected_pick_style),
                director_enabled=director_enabled,
            )
            require("%s_pick_down" % target["label"], plan_pose("%s_pick_down" % target["label"], pick_down))
            _director_update(
                state_store,
                "r_slot.grasping",
                step="%s_close" % target["label"],
                director_enabled=director_enabled,
                tts_enabled=tts_enabled,
                director_caption="Grasping block for %s" % target["label"],
                director_caption_zh="正在抓取 %s 所需方块" % target["label"],
            )
            require("%s_close" % target["label"], close_gripper_for_pick("%s" % target["label"]))
            if float(args.source_prelift_dz) > 0.0:
                source_prelift = _offset_pose_z(pick_down, float(args.source_prelift_dz))
                require("%s_prelift_source" % target["label"], plan_pose("%s_prelift_source" % target["label"], source_prelift))
            require("%s_lift_source" % target["label"], plan_pose("%s_lift_source" % target["label"], source_lift))
            if args.drop_in_place_after_pick:
                _director_update(
                    state_store,
                    "r_slot.drop_in_place",
                    step="%s_drop_in_place" % target["label"],
                    director_enabled=director_enabled,
                    tts_enabled=tts_enabled,
                    director_caption="Opening gripper above the source slot",
                    director_caption_zh="在源区上方松开夹爪",
                )
                if args.two_stage_release:
                    source_release_lift = source_approach if args.release_lift_target == "approach" else _offset_pose_z(source_lift, float(args.release_lift_dz))
                    print(
                        "[TWO_STAGE_RELEASE] target=%s mode=source partial=%.3f lift_target=%s lift_z=%.3f final_open=0.000"
                        % (target["label"], float(args.release_partial_position), args.release_lift_target, source_release_lift[2])
                    )
                    require(
                        "%s_partial_release_source" % target["label"],
                        gripper_to(
                            "%s_partial_release_source" % target["label"],
                            [float(args.release_partial_position), float(args.release_partial_position)],
                        ),
                    )
                    if args.execute:
                        rospy.sleep(max(0.0, float(args.release_partial_hold_sec)))
                    require("%s_release_lift_source" % target["label"], plan_pose("%s_release_lift_source" % target["label"], source_release_lift))
                    require("%s_open_source_lift" % target["label"], gripper_to("%s_open_source_lift" % target["label"], [0.0, 0.0]))
                else:
                    require("%s_open_source_lift" % target["label"], gripper_to("%s_open_source_lift" % target["label"], [0.0, 0.0]))
                _director_update(
                    state_store,
                    "r_slot.target_completed",
                    step="%s_drop_completed" % target["label"],
                    director_enabled=director_enabled,
                    completed_count=index,
                    selected_pick=None,
                    director_caption="Drop-in-place grasp test completed",
                    director_caption_zh="原地抓取测试完成",
                )
                continue

            build_approach, place_down, build_lift = _place_poses(target, args)
            print(
                "[PLACE_STYLE] target=%s style=%s layer=%s place_down_z=%.3f release_bias=%.3f"
                % (target["label"], args.place_style, target.get("layer", 0), place_down[2], float(args.place_release_z_bias))
            )
            _director_update(
                state_store,
                "r_slot.placing",
                step="%s_place" % target["label"],
                director_enabled=director_enabled,
                tts_enabled=tts_enabled,
                current_place_target=_place_target_overlay(target, vision_config),
                director_caption="Placing %s" % target["label"],
                director_caption_zh="正在放置 %s" % target["label"],
            )
            if not plan_pose("%s_build_approach" % target["label"], build_approach):
                raise RuntimeError("%s_build_approach failed" % target["label"])
            if not plan_pose("%s_place_down" % target["label"], place_down):
                if not args.allow_legacy_place_fallback or args.place_style == "legacy":
                    raise RuntimeError("%s_place_down failed" % target["label"])
                print("[PLACE_FALLBACK] target=%s using legacy place model" % target["label"])
                legacy_down = _legacy_pose(target["xy"][0], target["xy"][1], float(args.legacy_place_z) + float(target.get("layer", 0)) * float(args.layer_height or config["grid"]["layer_height"]), args)
                require("%s_legacy_build_approach" % target["label"], plan_pose("%s_legacy_build_approach" % target["label"], _offset_pose_z(legacy_down, 0.04)))
                require("%s_legacy_place_down" % target["label"], plan_pose("%s_legacy_place_down" % target["label"], legacy_down))
                build_lift = _offset_pose_z(legacy_down, 0.08)
            if args.two_stage_release:
                partial_lift = build_approach if args.release_lift_target == "approach" else _offset_pose_z(place_down, float(args.release_lift_dz))
                print(
                    "[TWO_STAGE_RELEASE] target=%s partial=%.3f lift_target=%s lift_z=%.3f final_open=0.000"
                    % (target["label"], float(args.release_partial_position), args.release_lift_target, partial_lift[2])
                )
                require(
                    "%s_partial_release" % target["label"],
                    gripper_to(
                        "%s_partial_release" % target["label"],
                        [float(args.release_partial_position), float(args.release_partial_position)],
                    ),
                )
                if args.execute:
                    rospy.sleep(max(0.0, float(args.release_partial_hold_sec)))
                require("%s_release_lift" % target["label"], plan_pose("%s_release_lift" % target["label"], partial_lift))
                require("%s_open_place" % target["label"], gripper_to("%s_open_place" % target["label"], [0.0, 0.0]))
            else:
                require("%s_open_place" % target["label"], gripper_to("%s_open_place" % target["label"], [0.0, 0.0]))
            require("%s_lift_build" % target["label"], plan_pose("%s_lift_build" % target["label"], build_lift))
            _director_update(
                state_store,
                "r_slot.target_completed",
                step="%s_completed" % target["label"],
                director_enabled=director_enabled,
                tts_enabled=tts_enabled,
                completed_count=index,
                selected_pick=None,
                current_place_target=None,
                refill_request=None,
                recovery_status=None,
                director_caption="Completed %s" % target["label"],
                director_caption_zh="已完成 %s" % target["label"],
            )
    except Exception as exc:
        _director_update(
            state_store,
            "r_slot.failed",
            step="failed",
            director_enabled=director_enabled,
            tts_enabled=tts_enabled,
            last_error={"message": str(exc)},
            recovery_status="stopped safely: %s" % exc,
        )
        print("ERROR: %s" % exc, file=sys.stderr)
        return 1

    mode = "executed" if args.execute else "planned"
    _director_update(
        state_store,
        "r_slot.completed",
        step=mode,
        director_enabled=director_enabled,
        tts_enabled=tts_enabled,
        completed_count=len(targets),
        selected_pick=None,
        current_place_target=None,
        refill_request=None,
        recovery_status=None,
    )
    print("DONE: R-slot pyramid %s blocks=%d" % (mode, len(targets)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
