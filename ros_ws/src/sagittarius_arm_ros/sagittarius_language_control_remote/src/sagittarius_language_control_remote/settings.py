from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict


def _deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


def package_root() -> Path:
    env_root = os.environ.get("SGLC_PACKAGE_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    current = Path(__file__).resolve()
    for candidate in [current] + list(current.parents):
        if (candidate / "config" / "remote_defaults.json").exists():
            return candidate
    return current.parents[2]


def _normalize_runtime_config(config: Dict[str, Any]) -> Dict[str, Any]:
    grid = config.setdefault("grid", {})
    motion = config.setdefault("motion", {})
    execution = config.setdefault("execution", {})
    vision = config.setdefault("vision", {})
    selection = config.setdefault("selection", {})
    zones = config.setdefault("zones", {})
    source_zone = zones.setdefault("source_zone", {})
    stability = vision.setdefault("stability", {})

    pick_z = motion.get("pick_contact_z", motion.get("pick_z", 0.01))
    place_offset = motion.get("place_contact_offset_z")
    if place_offset is None:
        place_z = motion.get("place_z")
        origin_z = float((grid.get("origin_world") or [0.0, 0.0, 0.0])[2])
        place_offset = float(place_z) - origin_z if place_z is not None else 0.0

    motion["pick_contact_z"] = float(pick_z)
    motion["place_contact_offset_z"] = float(place_offset)
    motion.setdefault("detect_approach_pose", execution.get("pre_pick_pose", "search"))
    motion.setdefault("verify_pose", execution.get("post_place_observe_pose", "observe_left"))
    motion["place_retry_limit"] = int(motion.get("place_retry_limit", 1))

    stability["required_frames"] = int(stability.get("required_frames", 3))
    stability["max_image_delta_px"] = float(stability.get("max_image_delta_px", 8))
    stability["max_world_delta_m"] = float(stability.get("max_world_delta_m", 0.01))
    stability["max_wait_cycles"] = int(stability.get("max_wait_cycles", 5))

    source_zone["enabled"] = bool(source_zone.get("enabled", False))
    source_zone["x_min"] = float(source_zone.get("x_min", 0.0))
    source_zone["x_max"] = float(source_zone.get("x_max", 0.0))
    source_zone["y_min"] = float(source_zone.get("y_min", 0.0))
    source_zone["y_max"] = float(source_zone.get("y_max", 0.0))

    selection["exclude_target_zone"] = bool(selection.get("exclude_target_zone", True))
    selection["blacklist_failed_blocks"] = bool(selection.get("blacklist_failed_blocks", True))
    selection["target_zone_margin"] = float(selection.get("target_zone_margin", 0.03))
    selection["target_zone_cols"] = int(selection.get("target_zone_cols", config.get("workspace", {}).get("max_cols", 4)))
    selection["target_zone_rows"] = int(selection.get("target_zone_rows", config.get("workspace", {}).get("max_rows", 4)))
    selection["source_zone_edge_margin"] = float(selection.get("source_zone_edge_margin", 0.01))

    monitor = config.setdefault("monitor", {})
    monitor["draw_target_zone"] = bool(monitor.get("draw_target_zone", False))
    monitor["draw_source_zone"] = bool(monitor.get("draw_source_zone", False))
    monitor["draw_build_zone"] = bool(monitor.get("draw_build_zone", False))
    monitor["draw_area_slots"] = bool(monitor.get("draw_area_slots", False))
    monitor["draw_candidate_reasons"] = bool(monitor.get("draw_candidate_reasons", True))

    area_slots = config.setdefault("area_slots", {})
    area_slots["enabled"] = bool(area_slots.get("enabled", False))
    area_slots["allow_fixed_source_fallback"] = bool(area_slots.get("allow_fixed_source_fallback", False))
    area_slots["source_slots"] = [str(name) for name in area_slots.get("source_slots", []) if str(name)]
    area_slots["build_slots"] = [str(name) for name in area_slots.get("build_slots", []) if str(name)]
    normalized_slots: Dict[str, Any] = {}
    for slot_name, slot in (area_slots.get("slots", {}) or {}).items():
        if not isinstance(slot, dict):
            continue
        normalized = dict(slot)
        normalized["mode"] = str(normalized.get("mode", "xyz_rpy"))
        if normalized["mode"] != "xyz_rpy":
            normalized_slots[str(slot_name)] = normalized
            continue
        normalized["pos_x"] = float(normalized["pos_x"])
        normalized["pos_y"] = float(normalized["pos_y"])
        normalized["pos_z"] = float(normalized["pos_z"])
        normalized["pos_roll"] = float(normalized.get("pos_roll", 0.0))
        normalized["pos_pitch"] = float(normalized.get("pos_pitch", motion.get("default_pitch", 1.57)))
        normalized["pos_yaw"] = float(normalized.get("pos_yaw", motion.get("default_yaw", 0.0)))
        normalized["pick_z"] = float(normalized.get("pick_z", normalized["pos_z"]))
        normalized["place_z"] = float(normalized.get("place_z", normalized["pos_z"]))
        normalized_slots[str(slot_name)] = normalized
    area_slots["slots"] = normalized_slots
    return config


def load_config() -> Dict[str, Any]:
    config_path = package_root() / "config" / "remote_defaults.json"
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    override_path = os.environ.get("SGLC_REMOTE_CONFIG") or os.environ.get("SGLC_CONFIG")
    if override_path:
        with Path(override_path).expanduser().open("r", encoding="utf-8") as handle:
            config = _deep_update(config, json.load(handle))

    env_backend = os.environ.get("SGLC_BACKEND")
    if env_backend:
        config["backend_mode"] = env_backend

    config["cache_dir"] = str(Path(config["cache_dir"]).expanduser())
    vision_path = Path(config["vision"]["vision_config_path"])
    if not vision_path.is_absolute():
        config["vision"]["vision_config_path"] = str((package_root() / vision_path).resolve())
    return _normalize_runtime_config(config)

