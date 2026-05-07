#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("SGLC_PACKAGE_ROOT", str(SCRIPT_DIR.parent))
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sagittarius_language_control_remote.area_observe_pose import (
    load_json_config,
    save_area_observe_poses,
    write_json_config,
)
from sagittarius_language_control_remote.cli_utils import strip_ros_special_args
from sagittarius_language_control_remote.logging_utils import configure_logging, get_logger, log_event
from sagittarius_language_control_remote.pose_dump import quaternion_to_euler_xyz, resolve_move_group_names
from sagittarius_language_control_remote.settings import load_config, package_root


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Save the current MoveIt pose as an area observation pose and mirror it")
    parser.add_argument("--source-slot", default="R", help="Area slot being observed by the current pose")
    parser.add_argument("--mirror-slot", default="L", help="Area slot to receive the mirrored observation pose")
    parser.add_argument("--source-pose", default="observe_R", help="named_poses key for the current pose")
    parser.add_argument("--mirror-pose", default="observe_L", help="named_poses key for the mirrored pose")
    parser.add_argument("--config-path", default=None, help="Config JSON to update; defaults to config/remote_defaults.json")
    parser.add_argument("--group", default=None, help="Override MoveIt group name")
    parser.add_argument("--tip-link", default=None, help="Override end-effector tip link")
    parser.add_argument("--robot-description", default="/sgr532/robot_description", help="MoveIt robot_description parameter")
    parser.add_argument("--moveit-ns", default="/sgr532", help="MoveIt namespace")
    parser.add_argument("--reference-frame", default=None, help="Pose reference frame; defaults to <robot_name>/base_link")
    parser.add_argument("--dry-run", action="store_true", help="Print the patch without writing the config file")
    parser.add_argument("--log-file", default=None, help="Override log file path")
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return build_arg_parser().parse_args(strip_ros_special_args(argv))


def _config_path(value: Optional[str]) -> Path:
    if value:
        return Path(value).expanduser()
    return package_root() / "config" / "remote_defaults.json"


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    runtime_config = load_config()
    configure_logging("area_observe_pose", runtime_config["cache_dir"], "area_observe_pose.log", log_file=args.log_file)
    logger = get_logger("area_observe_pose")

    group_names = resolve_move_group_names(runtime_config)
    group_name = args.group or group_names["group_name"]
    tip_link = args.tip_link or group_names["tip_link"]
    reference_frame = args.reference_frame or "%s/base_link" % runtime_config["robot_name"]

    import moveit_commander
    import rospy

    moveit_commander.roscpp_initialize(sys.argv)
    if not rospy.core.is_initialized():
        rospy.init_node("sagittarius_remote_save_area_observe_pose", anonymous=True, disable_signals=True)

    arm_group = moveit_commander.MoveGroupCommander(group_name, robot_description=args.robot_description, ns=args.moveit_ns)
    arm_group.set_pose_reference_frame(reference_frame)
    arm_group.set_end_effector_link(tip_link)
    current_pose = arm_group.get_current_pose(tip_link).pose

    orientation = quaternion_to_euler_xyz(
        float(current_pose.orientation.x),
        float(current_pose.orientation.y),
        float(current_pose.orientation.z),
        float(current_pose.orientation.w),
    )
    source_pose = {
        "mode": "xyz_rpy",
        "pos_x": float(current_pose.position.x),
        "pos_y": float(current_pose.position.y),
        "pos_z": float(current_pose.position.z),
        "pos_roll": orientation["roll"],
        "pos_pitch": orientation["pitch"],
        "pos_yaw": orientation["yaw"],
    }

    config_path = _config_path(args.config_path)
    config = load_json_config(config_path)
    saved = save_area_observe_poses(
        config,
        source_slot=args.source_slot,
        mirror_slot=args.mirror_slot,
        source_pose_name=args.source_pose,
        mirror_pose_name=args.mirror_pose,
        source_pose=source_pose,
    )
    if not args.dry_run:
        write_json_config(config_path, config)

    log_event(
        logger,
        20,
        "area_observe_pose.saved",
        config_path=str(config_path),
        dry_run=args.dry_run,
        source_slot=args.source_slot,
        mirror_slot=args.mirror_slot,
        source_pose=args.source_pose,
        mirror_pose=args.mirror_pose,
        group_name=group_name,
        tip_link=tip_link,
    )
    print("config_path: %s" % config_path)
    print("dry_run: %s" % args.dry_run)
    print("saved_named_poses:")
    for pose_name in (args.source_pose, args.mirror_pose):
        pose = saved[pose_name]
        print(
            "  %s: x=%.6f y=%.6f z=%.6f roll=%.6f pitch=%.6f yaw=%.6f"
            % (
                pose_name,
                pose["pos_x"],
                pose["pos_y"],
                pose["pos_z"],
                pose["pos_roll"],
                pose["pos_pitch"],
                pose["pos_yaw"],
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
