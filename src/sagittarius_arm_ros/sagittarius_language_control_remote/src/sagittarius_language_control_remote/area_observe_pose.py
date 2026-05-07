from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, MutableMapping


POSE_KEYS = ("mode", "pos_x", "pos_y", "pos_z", "pos_roll", "pos_pitch", "pos_yaw")


def normalize_xyz_rpy_pose(pose: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "mode": "xyz_rpy",
        "pos_x": round(float(pose["pos_x"]), 6),
        "pos_y": round(float(pose["pos_y"]), 6),
        "pos_z": round(float(pose["pos_z"]), 6),
        "pos_roll": round(float(pose.get("pos_roll", 0.0)), 6),
        "pos_pitch": round(float(pose.get("pos_pitch", 0.0)), 6),
        "pos_yaw": round(float(pose.get("pos_yaw", 0.0)), 6),
    }


def mirror_pose_y_yaw(source_pose: Mapping[str, Any]) -> Dict[str, Any]:
    pose = normalize_xyz_rpy_pose(source_pose)
    pose["pos_y"] = round(-float(pose["pos_y"]), 6)
    pose["pos_roll"] = round(-float(pose["pos_roll"]), 6)
    pose["pos_yaw"] = round(-float(pose["pos_yaw"]), 6)
    return pose


def save_area_observe_poses(
    config: MutableMapping[str, Any],
    *,
    source_slot: str,
    mirror_slot: str,
    source_pose_name: str,
    mirror_pose_name: str,
    source_pose: Mapping[str, Any],
) -> Dict[str, Dict[str, Any]]:
    normalized_source = normalize_xyz_rpy_pose(source_pose)
    mirrored_pose = mirror_pose_y_yaw(normalized_source)

    named_poses = config.setdefault("named_poses", {})
    named_poses[source_pose_name] = dict(normalized_source)
    named_poses[mirror_pose_name] = dict(mirrored_pose)

    area_slots = config.setdefault("area_slots", {})
    slots = area_slots.setdefault("slots", {})
    source_slot_config = slots.setdefault(source_slot, {})
    mirror_slot_config = slots.setdefault(mirror_slot, {})

    source_slot_config["observe_pose_name"] = source_pose_name
    source_slot_config["observe_pose"] = dict(normalized_source)
    mirror_slot_config["observe_pose_name"] = mirror_pose_name
    mirror_slot_config["observe_pose"] = dict(mirrored_pose)

    return {source_pose_name: normalized_source, mirror_pose_name: mirrored_pose}


def load_json_config(path: Path) -> Dict[str, Any]:
    with path.expanduser().open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json_config(path: Path, config: Mapping[str, Any]) -> None:
    resolved = path.expanduser()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=True, indent=2)
        handle.write("\n")
