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

from sagittarius_language_control_remote.area_slot_report import collect_area_slot_report, format_area_slot_report
from sagittarius_language_control_remote.cli_utils import strip_ros_special_args
from sagittarius_language_control_remote.settings import load_config


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Print configured fixed area slots and recommended source/build bounds")
    parser.add_argument("--margin", type=float, default=0.01, help="Margin in meters for recommended bounds")
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return build_arg_parser().parse_args(strip_ros_special_args(argv))


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    config = load_config()
    report = collect_area_slot_report(config, margin=args.margin)
    print(format_area_slot_report(report))
    return 1 if report["missing_source_slots"] or report["missing_build_slots"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
