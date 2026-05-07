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

from sagittarius_language_control_remote.cli_utils import strip_ros_special_args
from sagittarius_language_control_remote.logging_utils import configure_logging, get_logger, log_event
from sagittarius_language_control_remote.pose_dump import (
    current_named_pose_payload,
    payload_to_json_snippet,
    quaternion_to_euler_xyz,
    resolve_move_group_names,
)
from sagittarius_language_control_remote.settings import load_config


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Dump the current MoveIt end-effector pose as a reusable named pose")
    parser.add_argument("--pose-name", default="observe_workspace_wide", help="Named pose key to print")
    parser.add_argument("--group", default=None, help="Override the MoveIt group name")
    parser.add_argument("--tip-link", default=None, help="Override the end-effector tip link")
    parser.add_argument("--log-file", default=None, help="Override the dump pose log file path")
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = build_arg_parser()
    return parser.parse_args(strip_ros_special_args(argv))


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    config = load_config()
    configure_logging("pose_dump", config["cache_dir"], "pose_dump.log", log_file=args.log_file)
    logger = get_logger("pose_dump")

    group_names = resolve_move_group_names(config)
    group_name = args.group or group_names["group_name"]
    tip_link = args.tip_link or group_names["tip_link"]

    import moveit_commander
    import rospy

    moveit_commander.roscpp_initialize(sys.argv)
    if not rospy.core.is_initialized():
        rospy.init_node("sagittarius_remote_dump_pose", anonymous=True, disable_signals=True)

    arm_group = moveit_commander.MoveGroupCommander(group_name)
    arm_group.set_pose_reference_frame(f"{config['robot_name']}/base_link")
    arm_group.set_end_effector_link(tip_link)
    current_pose = arm_group.get_current_pose(tip_link).pose

    position = {
        "x": float(current_pose.position.x),
        "y": float(current_pose.position.y),
        "z": float(current_pose.position.z),
    }
    orientation = quaternion_to_euler_xyz(
        float(current_pose.orientation.x),
        float(current_pose.orientation.y),
        float(current_pose.orientation.z),
        float(current_pose.orientation.w),
    )
    payload = current_named_pose_payload(position, orientation, pose_name=args.pose_name)

    log_event(
        logger,
        20,
        "pose_dump.completed",
        pose_name=args.pose_name,
        group_name=group_name,
        tip_link=tip_link,
        position=position,
        orientation=orientation,
    )
    print("current_position:")
    print("  x: %.6f" % position["x"])
    print("  y: %.6f" % position["y"])
    print("  z: %.6f" % position["z"])
    print("current_orientation_rpy:")
    print("  roll: %.6f" % orientation["roll"])
    print("  pitch: %.6f" % orientation["pitch"])
    print("  yaw: %.6f" % orientation["yaw"])
    print("")
    print("named_pose_json:")
    print(payload_to_json_snippet(payload))


if __name__ == "__main__":
    main()
