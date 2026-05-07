#!/usr/bin/env python3

from __future__ import annotations

import argparse
from typing import Optional, Sequence

from sagittarius_language_control_remote.cli_utils import strip_ros_special_args
from sagittarius_language_control_remote.logging_utils import configure_logging, get_logger, log_event
from sagittarius_language_control_remote.monitor import RemoteCameraMonitor, parse_bool_flag, set_static_overlay_config
from sagittarius_language_control_remote.settings import load_config


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Sagittarius remote camera monitor")
    parser.add_argument("--verbose-overlay", default="true", help="Whether to draw detailed overlay text")
    parser.add_argument("--static-overlays", default="false", help="Whether to draw static target/source/area calibration overlays")
    parser.add_argument("--save-frames", default="false", help="Whether to save rendered monitor frames")
    parser.add_argument("--log-file", default=None, help="Override the monitor log file path")
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = build_arg_parser()
    return parser.parse_args(strip_ros_special_args(argv))


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)

    config = load_config()
    config.setdefault("monitor", {})
    set_static_overlay_config(config, parse_bool_flag(args.static_overlays))
    config["monitor"]["save_frames"] = parse_bool_flag(args.save_frames)
    configure_logging("monitor", config["cache_dir"], "camera_monitor.log", log_file=args.log_file)
    logger = get_logger("monitor")
    log_event(
        logger,
        20,
        "main.configuration",
        verbose_overlay=parse_bool_flag(args.verbose_overlay),
        static_overlays=parse_bool_flag(args.static_overlays),
        save_frames=parse_bool_flag(args.save_frames),
    )
    monitor = RemoteCameraMonitor(
        config,
        verbose_overlay=parse_bool_flag(args.verbose_overlay),
        save_frames=parse_bool_flag(args.save_frames),
    )
    monitor.run()


if __name__ == "__main__":
    main()
