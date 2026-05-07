"""Demo Director helpers for live explanation and presentation overlays.

The execution scripts write a small runtime-state JSON file.  The monitor reads
that state and uses this module to display bilingual captions, construction
blueprints, plan rationales, refill prompts, and optional TTS narration.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence


PHASE_CAPTIONS = {
    # English is used for TTS; Chinese is displayed on the monitor.
    "r_slot.initialized": ("Preparing the build plan", "正在准备搭建计划"),
    "r_slot.target_started": ("Starting the next placement target", "正在开始下一个放置目标"),
    "r_slot.observing": ("Observing the R slot", "正在观察 R 区"),
    "r_slot.detecting": ("Detecting usable blocks", "正在识别可用方块"),
    "r_slot.pick_selected": ("Selecting a block to pick", "正在选择抓取方块"),
    "r_slot.planning": ("Planning a safe motion", "正在规划安全运动"),
    "r_slot.plan_failed": ("Motion planning failed, staying safe", "运动规划失败，保持安全停止"),
    "r_slot.executing": ("Executing a planned motion", "正在执行已规划运动"),
    "r_slot.executed": ("Motion completed", "运动完成"),
    "r_slot.execute_failed": ("Motion execution failed, stopping safely", "运动执行失败，正在安全停止"),
    "r_slot.pick_planning": ("Planning the grasp", "正在规划抓取动作"),
    "r_slot.grasping": ("Closing the gripper", "正在闭合夹爪"),
    "r_slot.placing": ("Placing the selected block", "正在放置选中方块"),
    "r_slot.target_completed": ("Target completed", "当前目标已完成"),
    "r_slot.completed": ("Build completed", "搭建完成"),
    "r_slot.failed": ("Build stopped safely", "搭建已安全停止"),
    "r_slot.waiting_for_refill": ("Waiting for more blocks in R slot", "等待向 R 区补充方块"),
    "r_slot.color_wait": ("Waiting for the requested color", "等待指定颜色方块"),
    "r_slot.recovering": ("Recovering by re-observing the scene", "正在重新观察并恢复"),
}


COLOR_ALIASES = {
    "red": ("red", "红", "红色"),
    "green": ("green", "绿", "绿色"),
    "blue": ("blue", "蓝", "蓝色"),
}


DEFAULT_TTS_COMMAND = ["spd-say", "-l", "en", "-t", "female2", "-r", "-20", "-p", "8", "-i", "0"]


def parse_bool_flag(value: Any) -> bool:
    """Parse ROS/CLI-style boolean values such as true, yes, 1, and on."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def caption_for_phase(phase: str, *, fallback_step: Optional[str] = None) -> Dict[str, str]:
    """Return bilingual monitor captions for a runtime phase string."""
    english, chinese = PHASE_CAPTIONS.get(str(phase), ("Running the safe executor", "正在运行安全执行器"))
    if fallback_step:
        english = "%s: %s" % (english, fallback_step)
        chinese = "%s：%s" % (chinese, fallback_step)
    return {"director_caption": english, "director_caption_zh": chinese}


def blueprint_from_safe_plan(plan: Mapping[str, Any]) -> Dict[str, Any]:
    """Summarize an executable safe plan for monitor display."""
    targets = list(plan.get("targets") or [])
    layer_counts: Dict[int, int] = {}
    for target in targets:
        layer = int(target.get("layer", 0))
        layer_counts[layer] = layer_counts.get(layer, 0) + 1
    return {
        "name": str(plan.get("name") or "safe_structure"),
        "source_slot": str(plan.get("source_slot") or "R"),
        "target_count": len(targets),
        "expected_picks": len(targets),
        "layer_counts": [{"layer": layer, "blocks": layer_counts[layer]} for layer in sorted(layer_counts)],
        "targets": [
            {
                "label": str(target.get("label") or "target"),
                "layer": int(target.get("layer", 0)),
                "xy": list(target.get("xy") or []),
                "z": float(target.get("z", 0.0)),
                "required_color": target.get("required_color"),
            }
            for target in targets
        ],
    }


def default_plan_rationale(plan: Mapping[str, Any]) -> str:
    """Generate a short explanation when the LLM does not provide one."""
    blueprint = blueprint_from_safe_plan(plan)
    layers = ", ".join("L%s:%s" % (item["layer"], item["blocks"]) for item in blueprint["layer_counts"])
    return "I chose a safe supported structure with %d blocks (%s), so every upper block has support." % (
        blueprint["target_count"],
        layers or "flat",
    )


def session_path(cache_dir: str, session_id: str) -> Path:
    """Return the local JSON path used to remember short multi-turn demo context."""
    safe_id = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(session_id or "default"))
    return Path(cache_dir).expanduser() / "director_sessions" / ("%s.json" % safe_id)


def load_director_session(cache_dir: str, session_id: str) -> Dict[str, Any]:
    path = session_path(cache_dir, session_id)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_director_session(cache_dir: str, session_id: str, payload: Mapping[str, Any]) -> Path:
    path = session_path(cache_dir, session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def merge_goal_with_session(goal: str, previous: Mapping[str, Any]) -> str:
    """Apply short follow-up instructions to the previous natural-language goal."""
    clean_goal = str(goal or "").strip()
    if not previous:
        return clean_goal
    short_modifiers = ("改成", "沿", "放高", "更稳", "use", "make", "change", "higher", "safer")
    if not clean_goal.lower().startswith(short_modifiers):
        return clean_goal
    previous_goal = str(previous.get("goal") or "")
    if not previous_goal:
        return clean_goal
    return previous_goal + ". Modification: " + clean_goal


def template_spec_from_goal(goal: str) -> Optional[Dict[str, Any]]:
    """Map common demo phrases to safe structure templates before calling the LLM."""
    text = str(goal or "").lower()
    if "2x2" in text or "platform" in text or "平台" in text:
        return {
            "name": "template_plane2x2",
            "source_slot": "R",
            "targets": [
                {"label": "cell_00", "layer": 0, "row": 0, "col": 0, "any_color": True, "placement_order": 1},
                {"label": "cell_10", "layer": 0, "row": 1, "col": 0, "any_color": True, "placement_order": 2},
                {"label": "cell_01", "layer": 0, "row": 0, "col": 1, "any_color": True, "placement_order": 3},
                {"label": "cell_11", "layer": 0, "row": 1, "col": 1, "any_color": True, "placement_order": 4},
            ],
        }
    y_direction_requested = any(
        phrase in text
        for phrase in (
            "y pyramid",
            "y-direction",
            "y direction",
            "along y",
            "沿 y",
            "沿y",
            "y轴",
            "y 向",
            "y方向",
        )
    )
    if y_direction_requested and ("pyramid" in text or "金字塔" in text):
        return {
            "name": "template_y_pyramid",
            "source_slot": "R",
            "targets": [
                {"label": "bottom_near", "layer": 0, "row": 0, "col": 0, "any_color": True, "placement_order": 1},
                {"label": "bottom_far", "layer": 0, "row": 1, "col": 0, "any_color": True, "placement_order": 2},
                {"label": "top_center", "layer": 1, "row": 0, "col": 0, "any_color": True, "placement_order": 3},
            ],
        }
    if "stair" in text or "step" in text or "阶梯" in text:
        return {
            "name": "template_stair",
            "source_slot": "R",
            "targets": [
                {"label": "step_0", "layer": 0, "row": 0, "col": 0, "any_color": True, "placement_order": 1},
                {"label": "step_1_base", "layer": 0, "row": 0, "col": 1, "any_color": True, "placement_order": 2},
                {"label": "step_1_top", "layer": 1, "row": 0, "col": 1, "any_color": True, "placement_order": 3},
            ],
        }
    if "monument" in text or "tower" in text or "纪念碑" in text:
        return {
            "name": "template_monument",
            "source_slot": "R",
            "targets": [
                {"label": "base", "layer": 0, "row": 0, "col": 0, "any_color": True, "placement_order": 1},
                {"label": "middle", "layer": 1, "row": 0, "col": 0, "any_color": True, "placement_order": 2},
                {"label": "top", "layer": 2, "row": 0, "col": 0, "any_color": True, "placement_order": 3},
            ],
        }
    if "bridge" in text or "桥" in text:
        return {
            "name": "template_safe_bridge",
            "source_slot": "R",
            "targets": [
                {"label": "left_support", "layer": 0, "row": 0, "col": 0, "any_color": True, "placement_order": 1},
                {"label": "right_support", "layer": 0, "row": 0, "col": 1, "any_color": True, "placement_order": 2},
                {"label": "safe_top_left", "layer": 1, "row": 0, "col": 0, "any_color": True, "placement_order": 3},
                {"label": "safe_top_right", "layer": 1, "row": 0, "col": 1, "any_color": True, "placement_order": 4},
            ],
        }
    if "pyramid" in text or "金字塔" in text:
        return {
            "name": "template_pyramid",
            "source_slot": "R",
            "targets": [
                {"label": "bottom_left", "layer": 0, "row": 0, "col": 0, "any_color": True, "placement_order": 1},
                {"label": "bottom_right", "layer": 0, "row": 0, "col": 1, "any_color": True, "placement_order": 2},
                {"label": "top_center", "layer": 1, "row": 0, "col": 0, "any_color": True, "placement_order": 3},
            ],
        }
    return None


def _mentioned_color(text: str) -> Optional[str]:
    for color, aliases in COLOR_ALIASES.items():
        if any(alias in text for alias in aliases):
            return color
    return None


def _role_color(text: str, role_keywords: Sequence[str]) -> Optional[str]:
    for keyword in role_keywords:
        index = text.find(keyword)
        if index < 0:
            continue
        # Natural commands usually say "top blue" or "底层红色"; prefer colors
        # after the role word before falling back to the surrounding phrase.
        after = text[index + len(keyword) : index + len(keyword) + 14]
        before = text[max(0, index - 8) : index]
        color = _mentioned_color(after) or _mentioned_color(before)
        if color:
            return color
    return None


def apply_color_semantics(spec: Dict[str, Any], goal: str) -> Dict[str, Any]:
    """Attach required_color constraints inferred from natural-language roles."""
    text = str(goal or "").lower()
    targets = list(spec.get("targets") or spec.get("blocks") or [])
    if not targets:
        return spec
    bottom_color = _role_color(text, ("bottom", "base", "lower", "layer 0", "底层", "下层", "底部"))
    top_color = _role_color(text, ("top", "upper", "layer 1", "顶层", "上层", "顶部"))
    generic_color = _mentioned_color(text)
    if bottom_color is None and top_color is None and generic_color is None:
        return spec

    max_layer = max(int(target.get("layer", 0)) for target in targets)
    for index, target in enumerate(targets):
        layer = int(target.get("layer", 0))
        required_color = None
        if layer == 0 and bottom_color:
            required_color = bottom_color
        elif layer == max_layer and top_color:
            required_color = top_color
        elif bottom_color is None and top_color is None and layer == max_layer:
            required_color = generic_color
        if required_color:
            targets[index] = dict(target)
            targets[index]["required_color"] = required_color
            targets[index]["any_color"] = False
    spec = dict(spec)
    spec["targets"] = targets
    return spec


def speak_text(text: str, *, enabled: bool = False, command=None) -> Optional[int]:
    """Speak a short English caption with local TTS when enabled."""
    if not enabled or not text:
        return None
    command_parts = list(command) if isinstance(command, (list, tuple)) else [str(command or DEFAULT_TTS_COMMAND[0])]
    if command is None:
        command_parts = list(DEFAULT_TTS_COMMAND)
    try:
        subprocess.Popen(command_parts + [str(text)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return None
    return int(time.time() * 1000)

