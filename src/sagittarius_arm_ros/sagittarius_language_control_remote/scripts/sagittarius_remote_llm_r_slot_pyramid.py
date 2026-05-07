#!/usr/bin/env python3
"""LLM front-end for the physical R-slot block-building demo.

This script converts a natural-language build request into a constrained JSON
plan, validates that the plan is safe for the real arm, and then delegates all
motion to ``sagittarius_remote_r_slot_pyramid.py``.  The separation is
intentional: the LLM may decide the structure, but only the deterministic safe
executor is allowed to command MoveIt.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("SGLC_PACKAGE_ROOT", str(SCRIPT_DIR.parent))
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sagittarius_language_control_remote.agent.openai_compat import OpenAICompatiblePlanner
from sagittarius_language_control_remote.cli_utils import strip_ros_special_args
from sagittarius_language_control_remote.demo_director import (
    apply_color_semantics,
    blueprint_from_safe_plan,
    default_plan_rationale,
    load_director_session,
    merge_goal_with_session,
    parse_bool_flag,
    save_director_session,
    speak_text,
    template_spec_from_goal,
)
from sagittarius_language_control_remote.llm_config import apply_llm_config
from sagittarius_language_control_remote.llm_r_pyramid import SafeStructurePlan, validate_safe_structure_spec
from sagittarius_language_control_remote.runtime_state import RuntimeStateStore
from sagittarius_language_control_remote.settings import load_config


SAFE_GOAL_SUFFIX = (
    # The suffix keeps the LLM inside the executor's supported safety model:
    # bounded block count, grid targets, and no unsupported upper-layer blocks.
    " Plan a safe R-slot structure using at most 10 blocks. "
    "Use grid row/col/layer targets. Do not create floating blocks, bridges, or unsupported geometry. "
    "Every target above layer 0 must have a target at the same row and col on the layer below, placed earlier."
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plan with LLM, validate as a safe R-slot structure, then run the R-slot executor.")
    parser.add_argument("goal", nargs="+", help="Natural-language build request")
    parser.add_argument("--execute", action="store_true", help="Execute after successful LLM validation and R-slot plan-only checks")
    parser.add_argument("--raw-goal", action="store_true", help="Do not append the safe structure clarification to the LLM prompt")
    parser.add_argument("--max-blocks", type=int, default=None, choices=list(range(1, 11)), help="Optional target count cap for staged debugging")
    parser.add_argument("--calibration-margin", type=float, default=0.02)
    parser.add_argument("--pick-style", choices=["vertical", "auto"], default="vertical")
    parser.add_argument("--bottom-place-z", type=float, default=0.10)
    parser.add_argument("--layer-height", type=float, default=0.04)
    parser.add_argument("--grasp-profile", choices=["center", "high_side"], default="center")
    parser.add_argument("--vertical-grasp-z-bias", type=float, default=0.0)
    parser.add_argument("--place-release-z-bias", type=float, default=0.0)
    parser.add_argument("--place-approach-clearance", type=float, default=0.056)
    parser.add_argument("--director-mode", default="true", help="Whether to publish demo director blueprint/captions")
    parser.add_argument("--director-tts", default="false", help="Whether to speak short English demo captions")
    parser.add_argument("--session-id", default="default", help="Director session id for short multi-turn modifications")
    parser.add_argument("--wait-for-refill", default="true")
    parser.add_argument(
        "--min-initial-detections",
        type=int,
        default=None,
        help="Initial usable R-slot candidates required. Defaults to 1 when refill waiting is enabled, otherwise 3.",
    )
    parser.add_argument("--recovery-retries", type=int, default=2)
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    return build_arg_parser().parse_args(strip_ros_special_args(argv))


def normalized_goal(tokens: Sequence[str], raw_goal: bool) -> str:
    goal = " ".join(token.strip() for token in tokens if token.strip())
    return goal if raw_goal else goal + SAFE_GOAL_SUFFIX


def _write_safe_plan(path: Path, plan: SafeStructurePlan, *, max_blocks: Optional[int] = None) -> SafeStructurePlan:
    plan_dict = plan.to_dict()
    if max_blocks is not None:
        plan_dict["targets"] = list(plan_dict["targets"])[: int(max_blocks)]
    with path.open("w", encoding="utf-8") as handle:
        json.dump(plan_dict, handle, ensure_ascii=False, indent=2)
    return SafeStructurePlan(
        name=str(plan_dict["name"]),
        source_slot=str(plan_dict["source_slot"]),
        targets=list(plan_dict["targets"]),
    )


def run_executor(args: argparse.Namespace, *, execute: bool, plan_path: Path, plan_rationale: Optional[str] = None) -> int:
    wait_for_refill = str(args.wait_for_refill).strip().lower() in ("1", "true", "yes", "on")
    min_initial_detections = args.min_initial_detections
    if min_initial_detections is None:
        min_initial_detections = 1 if wait_for_refill else 3
    command = [
        sys.executable,
        str(SCRIPT_DIR / "sagittarius_remote_r_slot_pyramid.py"),
        "--layout",
        "llm_custom",
        "--plan-json",
        str(plan_path),
        "--min-initial-detections",
        str(min_initial_detections),
        "--calibration-margin",
        str(args.calibration_margin),
        "--bottom-place-z",
        str(args.bottom_place_z),
        "--layer-height",
        str(args.layer_height),
        "--pick-style",
        args.pick_style,
        "--grasp-profile",
        args.grasp_profile,
        "--vertical-grasp-z-bias",
        str(args.vertical_grasp_z_bias),
        "--place-release-z-bias",
        str(args.place_release_z_bias),
        "--place-approach-clearance",
        str(args.place_approach_clearance),
        "--wait-for-refill",
        str(args.wait_for_refill),
        "--recovery-retries",
        str(args.recovery_retries),
        "--director-state",
        str(args.director_mode),
        "--director-tts",
        str(args.director_tts),
    ]
    if plan_rationale:
        command.extend(["--plan-rationale", str(plan_rationale)])
    if execute:
        command.append("--execute")
    print("[EXECUTOR_COMMAND] %s" % " ".join(command), flush=True)
    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    return subprocess.call(command, env=env)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    llm_status = apply_llm_config()
    config = load_config()
    state_store = RuntimeStateStore(config["cache_dir"])
    director_enabled = parse_bool_flag(args.director_mode)
    tts_enabled = parse_bool_flag(args.director_tts)
    planner = OpenAICompatiblePlanner()
    if not planner.is_enabled():
        print("ERROR: LLM planner is not configured. Check config/llm.local.json or OPENAI_*.", file=sys.stderr)
        return 2

    raw_goal = " ".join(token.strip() for token in args.goal if token.strip())
    previous_session = load_director_session(config["cache_dir"], args.session_id)
    merged_goal = merge_goal_with_session(raw_goal, previous_session)
    goal = normalized_goal([merged_goal], args.raw_goal)
    print("[LLM_CONFIG] loaded=%s path=%s" % (llm_status.get("loaded"), llm_status.get("path")), flush=True)
    print("[LLM_GOAL] %s" % goal, flush=True)
    state_store.update(
        phase="director.planning",
        goal_text=merged_goal,
        director_caption="Thinking through a safe build plan",
        director_caption_zh="正在生成安全施工蓝图",
    )
    spec = template_spec_from_goal(merged_goal) or planner.plan_structure(goal, config)
    spec = apply_color_semantics(spec, merged_goal)
    print("[LLM_SPEC]", flush=True)
    print(json.dumps(spec, ensure_ascii=False, indent=2), flush=True)
    safe_plan = validate_safe_structure_spec(spec, grid=config["grid"])
    rationale = default_plan_rationale(safe_plan.to_dict())

    with tempfile.TemporaryDirectory(prefix="sagittarius_safe_plan_") as temp_dir:
        plan_path = Path(temp_dir) / "safe_plan.json"
        safe_plan = _write_safe_plan(plan_path, safe_plan, max_blocks=args.max_blocks)
        blueprint = blueprint_from_safe_plan(safe_plan.to_dict())
        if director_enabled:
            state_store.update(
                phase="director.preflight",
                goal_text=merged_goal,
                target_count=len(safe_plan.targets),
                safe_plan=safe_plan.to_dict(),
                blueprint=blueprint,
                plan_rationale=rationale,
                director_caption="Plan ready: %d picks from R slot" % len(safe_plan.targets),
                director_caption_zh="施工蓝图已生成：预计抓取 %d 次" % len(safe_plan.targets),
                tts_event_id=speak_text("Plan ready. Starting safety preflight.", enabled=tts_enabled),
            )
        save_director_session(
            config["cache_dir"],
            args.session_id,
            {"goal": merged_goal, "spec": spec, "safe_plan": safe_plan.to_dict(), "blueprint": blueprint, "plan_rationale": rationale},
        )
        print("[SAFE_PLAN]", flush=True)
        print(json.dumps(safe_plan.to_dict(), ensure_ascii=False, indent=2), flush=True)

        print("[PREFLIGHT] running R-slot executor plan-only", flush=True)
        preflight_code = run_executor(args, execute=False, plan_path=plan_path, plan_rationale=rationale)
        if preflight_code != 0:
            print("ERROR: R-slot executor preflight failed; not executing.", file=sys.stderr)
            return preflight_code
        if not args.execute:
            print("DONE: LLM plan validated and R-slot preflight passed. Re-run with --execute to build.", flush=True)
            return 0
        print("[EXECUTE] running R-slot executor", flush=True)
        return run_executor(args, execute=True, plan_path=plan_path, plan_rationale=rationale)


if __name__ == "__main__":
    raise SystemExit(main())
