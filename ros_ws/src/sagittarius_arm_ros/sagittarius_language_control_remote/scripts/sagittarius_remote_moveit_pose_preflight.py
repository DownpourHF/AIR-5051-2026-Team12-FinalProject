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
from sagittarius_language_control_remote.moveit_pose_preflight import (
    collect_preflight_checks,
    format_checks,
    has_failures,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check whether the lab host is ready for MoveIt hand-eye camera pose finding. This is read-only."
    )
    parser.add_argument(
        "--require-ros-graph",
        action="store_true",
        help="Treat an unreachable ROS graph as a failure instead of a warning.",
    )
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return build_arg_parser().parse_args(strip_ros_special_args(argv))


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    checks = collect_preflight_checks(require_ros_graph=args.require_ros_graph)
    print(format_checks(checks))
    return 1 if has_failures(checks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
