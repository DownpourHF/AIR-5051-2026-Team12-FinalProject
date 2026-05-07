from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple


AREA_SLOT_META_KEYS = {"source_slots", "build_slots", "notes"}


def configured_area_slot_map(config: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    area_slots = config.get("area_slots", {}) or {}
    slot_map = area_slots.get("slots", {})
    result: Dict[str, Dict[str, Any]] = {}
    for slot_name, slot in slot_map.items():
        if not isinstance(slot, dict):
            continue
        if slot.get("mode", "xyz_rpy") != "xyz_rpy":
            continue
        result[str(slot_name)] = {
            "mode": "xyz_rpy",
            "pos_x": float(slot["pos_x"]),
            "pos_y": float(slot["pos_y"]),
            "pos_z": float(slot["pos_z"]),
            "pos_roll": float(slot.get("pos_roll", 0.0)),
            "pos_pitch": float(slot.get("pos_pitch", 0.0)),
            "pos_yaw": float(slot.get("pos_yaw", 0.0)),
            "pick_z": float(slot.get("pick_z", slot.get("pos_z", 0.0))),
            "place_z": float(slot.get("place_z", slot.get("pos_z", 0.0))),
            "kind": slot.get("kind"),
            "label": slot.get("label", slot_name),
        }
        if slot.get("observe_pose_name"):
            result[str(slot_name)]["observe_pose_name"] = str(slot["observe_pose_name"])
        if isinstance(slot.get("observe_pose"), dict):
            observe_pose = slot["observe_pose"]
            if observe_pose.get("mode", "xyz_rpy") == "xyz_rpy":
                result[str(slot_name)]["observe_pose"] = {
                    "mode": "xyz_rpy",
                    "pos_x": float(observe_pose["pos_x"]),
                    "pos_y": float(observe_pose["pos_y"]),
                    "pos_z": float(observe_pose["pos_z"]),
                    "pos_roll": float(observe_pose.get("pos_roll", 0.0)),
                    "pos_pitch": float(observe_pose.get("pos_pitch", 0.0)),
                    "pos_yaw": float(observe_pose.get("pos_yaw", 0.0)),
                }
        if slot.get("color"):
            result[str(slot_name)]["color"] = str(slot["color"])
        if isinstance(slot.get("visual_target_image_xy"), (list, tuple)) and len(slot["visual_target_image_xy"]) >= 2:
            result[str(slot_name)]["visual_target_image_xy"] = [
                float(slot["visual_target_image_xy"][0]),
                float(slot["visual_target_image_xy"][1]),
            ]
        if isinstance(slot.get("visual_calibration"), dict):
            result[str(slot_name)]["visual_calibration"] = slot["visual_calibration"]
    return result


def configured_area_slot_names(config: Dict[str, Any], kind: str) -> List[str]:
    area_slots = config.get("area_slots", {}) or {}
    names = area_slots.get(kind, [])
    return [str(name) for name in names if str(name)]


def missing_area_slot_names(config: Dict[str, Any], kind: str) -> List[str]:
    slot_map = configured_area_slot_map(config)
    return [name for name in configured_area_slot_names(config, kind) if name not in slot_map]


def slot_pose(config: Dict[str, Any], slot_name: str) -> Optional[Dict[str, Any]]:
    return configured_area_slot_map(config).get(slot_name)


def slot_world_xy(config: Dict[str, Any], slot_name: str) -> Optional[Tuple[float, float]]:
    slot = slot_pose(config, slot_name)
    if not slot:
        return None
    return float(slot["pos_x"]), float(slot["pos_y"])


def slot_world_pose(config: Dict[str, Any], slot_name: str) -> Optional[Dict[str, float]]:
    slot = slot_pose(config, slot_name)
    if not slot:
        return None
    return {
        "x": float(slot["pos_x"]),
        "y": float(slot["pos_y"]),
        "z": float(slot["pos_z"]),
        "roll": float(slot.get("pos_roll", 0.0)),
        "pitch": float(slot.get("pos_pitch", 0.0)),
        "yaw": float(slot.get("pos_yaw", 0.0)),
        "pick_z": float(slot.get("pick_z", slot.get("pos_z", 0.0))),
        "place_z": float(slot.get("place_z", slot.get("pos_z", 0.0))),
    }


def fixed_slot_block_ref(config: Dict[str, Any], slot_name: str, color: Optional[str] = None) -> Optional[Dict[str, Any]]:
    slot = configured_area_slot_map(config).get(slot_name)
    if not slot:
        return None
    resolved_color = color or slot.get("color") or "unknown"
    return {
        "block_id": "fixed-slot-%s" % slot_name,
        "color": resolved_color,
        "image_xy": [],
        "world_xy": [float(slot["pos_x"]), float(slot["pos_y"])],
        "confidence": 1.0,
        "source": "fixed_slot",
        "slot_name": slot_name,
        "slot_label": slot.get("label", slot_name),
        "pick_z": float(slot.get("pick_z", slot.get("pos_z", 0.0))),
    }


def source_slot_points(config: Dict[str, Any]) -> List[Tuple[float, float]]:
    points: List[Tuple[float, float]] = []
    for slot_name in configured_area_slot_names(config, "source_slots"):
        xy = slot_world_xy(config, slot_name)
        if xy:
            points.append(xy)
    return points


def build_slot_points(config: Dict[str, Any]) -> List[Tuple[float, float]]:
    points: List[Tuple[float, float]] = []
    for slot_name in configured_area_slot_names(config, "build_slots"):
        xy = slot_world_xy(config, slot_name)
        if xy:
            points.append(xy)
    return points


def recommend_bounds(points: Sequence[Tuple[float, float]], margin: float = 0.0) -> Optional[Dict[str, float]]:
    if not points:
        return None
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    return {
        "x_min": min(xs) - margin,
        "x_max": max(xs) + margin,
        "y_min": min(ys) - margin,
        "y_max": max(ys) + margin,
    }


def source_zone_recommendation(config: Dict[str, Any], margin: float = 0.01) -> Optional[Dict[str, float]]:
    return recommend_bounds(source_slot_points(config), margin=margin)


def build_zone_recommendation(config: Dict[str, Any], margin: float = 0.01) -> Optional[Dict[str, float]]:
    return recommend_bounds(build_slot_points(config), margin=margin)
