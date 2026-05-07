from __future__ import annotations

import json
from typing import Any, Dict, Optional

from .area_slots import (
    build_zone_recommendation,
    configured_area_slot_map,
    configured_area_slot_names,
    missing_area_slot_names,
    source_zone_recommendation,
)


def collect_area_slot_report(config: Dict[str, Any], margin: float = 0.01) -> Dict[str, Any]:
    slots = configured_area_slot_map(config)
    source_slots = configured_area_slot_names(config, "source_slots")
    build_slots = configured_area_slot_names(config, "build_slots")
    slot_entries = []
    for name in sorted(slots):
        slot = slots[name]
        slot_entries.append(
            {
                "name": name,
                "label": slot.get("label", name),
                "kind": slot.get("kind"),
                "approach": {
                    "x": slot["pos_x"],
                    "y": slot["pos_y"],
                    "z": slot["pos_z"],
                    "roll": slot["pos_roll"],
                    "pitch": slot["pos_pitch"],
                    "yaw": slot["pos_yaw"],
                },
                "pick": {"x": slot["pos_x"], "y": slot["pos_y"], "z": slot["pick_z"]},
                "place": {"x": slot["pos_x"], "y": slot["pos_y"], "z": slot["place_z"]},
                "observe_pose_name": slot.get("observe_pose_name"),
                "observe_pose": slot.get("observe_pose"),
                "planning_check": "not_requested",
            }
        )
    return {
        "enabled": bool((config.get("area_slots") or {}).get("enabled", False)),
        "allow_fixed_source_fallback": bool((config.get("area_slots") or {}).get("allow_fixed_source_fallback", False)),
        "source_slots": source_slots,
        "build_slots": build_slots,
        "missing_source_slots": missing_area_slot_names(config, "source_slots"),
        "missing_build_slots": missing_area_slot_names(config, "build_slots"),
        "slots": slot_entries,
        "recommended_source_zone": source_zone_recommendation(config, margin=margin),
        "recommended_build_zone": build_zone_recommendation(config, margin=margin),
    }


def format_area_slot_report(report: Dict[str, Any]) -> str:
    lines = [
        "area_slots:",
        "  enabled: %s" % report["enabled"],
        "  allow_fixed_source_fallback: %s" % report["allow_fixed_source_fallback"],
        "  source_slots: %s" % (", ".join(report["source_slots"]) or "-"),
        "  build_slots: %s" % (", ".join(report["build_slots"]) or "-"),
    ]
    if report["missing_source_slots"]:
        lines.append("  missing_source_slots: %s" % ", ".join(report["missing_source_slots"]))
    if report["missing_build_slots"]:
        lines.append("  missing_build_slots: %s" % ", ".join(report["missing_build_slots"]))
    lines.append("")
    lines.append("slots:")
    for slot in report["slots"]:
        approach = slot["approach"]
        pick = slot["pick"]
        place = slot["place"]
        observe_pose = slot.get("observe_pose")
        lines.extend(
            [
                "  %s (%s, kind=%s)" % (slot["name"], slot["label"], slot["kind"] or "-"),
                "    approach xyz/rpy: %.3f %.3f %.3f / %.3f %.3f %.3f"
                % (
                    approach["x"],
                    approach["y"],
                    approach["z"],
                    approach["roll"],
                    approach["pitch"],
                    approach["yaw"],
                ),
                "    pick xyz: %.3f %.3f %.3f" % (pick["x"], pick["y"], pick["z"]),
                "    place xyz: %.3f %.3f %.3f" % (place["x"], place["y"], place["z"]),
                "    observe_pose_name: %s" % (slot.get("observe_pose_name") or "-"),
                "    planning_check: %s" % slot["planning_check"],
            ]
        )
        if observe_pose:
            lines.append(
                "    observe xyz/rpy: %.3f %.3f %.3f / %.3f %.3f %.3f"
                % (
                    observe_pose["pos_x"],
                    observe_pose["pos_y"],
                    observe_pose["pos_z"],
                    observe_pose["pos_roll"],
                    observe_pose["pos_pitch"],
                    observe_pose["pos_yaw"],
                )
            )
    lines.append("")
    lines.append("recommended_source_zone:")
    lines.append(_format_bounds(report.get("recommended_source_zone")))
    lines.append("recommended_build_zone:")
    lines.append(_format_bounds(report.get("recommended_build_zone")))
    lines.append("")
    lines.append("json:")
    lines.append(json.dumps(report, indent=2, ensure_ascii=True, sort_keys=True))
    return "\n".join(lines)


def _format_bounds(bounds: Optional[Dict[str, float]]) -> str:
    if not bounds:
        return "  -"
    return "  x_min=%.3f x_max=%.3f y_min=%.3f y_max=%.3f" % (
        bounds["x_min"],
        bounds["x_max"],
        bounds["y_min"],
        bounds["y_max"],
    )
