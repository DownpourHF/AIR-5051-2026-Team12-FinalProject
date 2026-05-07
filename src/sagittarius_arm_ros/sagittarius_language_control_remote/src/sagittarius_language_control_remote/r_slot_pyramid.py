"""Geometry and candidate-selection helpers for the R-slot executor.

These functions are kept separate from the ROS script so they can be unit
tested without hardware.  They generate safe target layouts, apply visual
calibration, filter unreachable candidates, and compute grasp/release heights.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .slot_visual_calibration import apply_affine


Point2 = Tuple[float, float]
Bounds = Tuple[float, float, float, float]
HIGH_SIDE_DEFAULT_Z_BIAS = 0.010
MAX_VERTICAL_GRASP_Z_BIAS = 0.018


def pyramid_targets(
    *,
    origin_x: float,
    origin_y: float,
    cell_size: float,
    bottom_z: float,
    layer_height: float,
) -> List[Dict[str, object]]:
    """Return the default two-bottom-one-top pyramid target list."""
    return [
        {"label": "bottom_left", "xy": (float(origin_x), float(origin_y)), "z": float(bottom_z), "layer": 0},
        {
            "label": "bottom_right",
            "xy": (float(origin_x) + float(cell_size), float(origin_y)),
            "z": float(bottom_z),
            "layer": 0,
        },
        {
            "label": "top_center",
            "xy": (float(origin_x) + float(cell_size) / 2.0, float(origin_y)),
            "z": float(bottom_z) + float(layer_height),
            "layer": 1,
        },
    ]


def plane_2x2_targets(
    *,
    origin_x: float,
    origin_y: float,
    cell_size: float,
    place_z: float,
) -> List[Dict[str, object]]:
    x0 = float(origin_x)
    y0 = float(origin_y)
    step = float(cell_size)
    z = float(place_z)
    return [
        {"label": "row0_col0", "xy": (x0, y0), "z": z, "layer": 0},
        {"label": "row1_col0", "xy": (x0, y0 + step), "z": z, "layer": 0},
        {"label": "row0_col1", "xy": (x0 + step, y0), "z": z, "layer": 0},
        {"label": "row1_col1", "xy": (x0 + step, y0 + step), "z": z, "layer": 0},
    ]


def pyramid_3_4_2_1_targets(
    *,
    origin_x: float,
    origin_y: float,
    cell_size: float,
    bottom_z: float,
    layer_height: float,
) -> List[Dict[str, object]]:
    """Return the final-demo three-layer target layout: 4 bottom, 2 middle, 1 top."""
    x0 = float(origin_x)
    y0 = float(origin_y)
    step = float(cell_size)
    z0 = float(bottom_z)
    dz = float(layer_height)
    center_x = x0 + step / 2.0
    center_y = y0 + step / 2.0
    return [
        {"label": "bottom_row0_col0", "xy": (x0, y0), "z": z0, "layer": 0},
        {"label": "bottom_row1_col0", "xy": (x0, y0 + step), "z": z0, "layer": 0},
        {"label": "bottom_row0_col1", "xy": (x0 + step, y0), "z": z0, "layer": 0},
        {"label": "bottom_row1_col1", "xy": (x0 + step, y0 + step), "z": z0, "layer": 0},
        {"label": "middle_row0_center", "xy": (center_x, y0), "z": z0 + dz, "layer": 1},
        {"label": "middle_row1_center", "xy": (center_x, y0 + step), "z": z0 + dz, "layer": 1},
        {"label": "top_center", "xy": (center_x, center_y), "z": z0 + 2.0 * dz, "layer": 2},
    ]


def calibration_sample_bounds(slot: Mapping[str, object], margin: float = 0.0) -> Optional[Bounds]:
    calibration = slot.get("visual_calibration")
    if not isinstance(calibration, Mapping):
        return None
    samples = calibration.get("samples")
    if not isinstance(samples, Sequence) or not samples:
        return None
    xs: List[float] = []
    ys: List[float] = []
    for sample in samples:
        if not isinstance(sample, Mapping):
            continue
        world_xy = sample.get("world_xy")
        if not isinstance(world_xy, Sequence) or len(world_xy) < 2:
            continue
        xs.append(float(world_xy[0]))
        ys.append(float(world_xy[1]))
    if not xs or not ys:
        return None
    m = float(margin)
    return min(xs) - m, max(xs) + m, min(ys) - m, max(ys) + m


def point_in_bounds(point: Sequence[float], bounds: Optional[Bounds]) -> bool:
    if bounds is None:
        return True
    x, y = float(point[0]), float(point[1])
    x_min, x_max, y_min, y_max = bounds
    return x_min <= x <= x_max and y_min <= y <= y_max


def distance_xy(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def effective_vertical_grasp_z_bias(
    *,
    grasp_profile: str = "center",
    vertical_grasp_z_bias: float = 0.0,
    high_side_default_z_bias: float = HIGH_SIDE_DEFAULT_Z_BIAS,
    max_vertical_grasp_z_bias: float = MAX_VERTICAL_GRASP_Z_BIAS,
) -> float:
    profile = str(grasp_profile or "center")
    if profile not in ("center", "high_side"):
        raise ValueError("unsupported grasp_profile: %s" % profile)
    requested_bias = float(vertical_grasp_z_bias)
    if profile == "high_side" and abs(requested_bias) < 1e-9:
        requested_bias = float(high_side_default_z_bias)
    if requested_bias < 0.0:
        raise ValueError("vertical_grasp_z_bias must be >= 0.0")
    if requested_bias > float(max_vertical_grasp_z_bias):
        raise ValueError(
            "vertical_grasp_z_bias %.3f exceeds safe max %.3f"
            % (requested_bias, float(max_vertical_grasp_z_bias))
        )
    return requested_bias


def vertical_pick_z(
    slot_pick_z: float,
    *,
    grasp_profile: str = "center",
    vertical_grasp_z_bias: float = 0.0,
    high_side_default_z_bias: float = HIGH_SIDE_DEFAULT_Z_BIAS,
    max_vertical_grasp_z_bias: float = MAX_VERTICAL_GRASP_Z_BIAS,
) -> float:
    return float(slot_pick_z) + effective_vertical_grasp_z_bias(
        grasp_profile=grasp_profile,
        vertical_grasp_z_bias=vertical_grasp_z_bias,
        high_side_default_z_bias=high_side_default_z_bias,
        max_vertical_grasp_z_bias=max_vertical_grasp_z_bias,
    )


def place_release_z(target: Mapping[str, object], *, place_release_z_bias: float = 0.0, scope: str = "upper") -> float:
    base_z = float(target["z"])
    resolved_scope = str(scope or "upper")
    if resolved_scope not in ("upper", "all"):
        raise ValueError("unsupported place_release_z_bias scope: %s" % resolved_scope)
    if resolved_scope == "upper" and int(target.get("layer", 0)) <= 0:
        return base_z
    return base_z + max(0.0, float(place_release_z_bias))


def calibrated_candidates(
    detections: Sequence[Mapping[str, object]],
    affine,
    *,
    bounds: Optional[Bounds] = None,
) -> List[Dict[str, object]]:
    candidates: List[Dict[str, object]] = []
    for detection in detections:
        image_xy = detection.get("image_xy")
        if not isinstance(image_xy, Sequence) or len(image_xy) < 2:
            continue
        calibrated_xy = apply_affine(affine, image_xy)
        if not point_in_bounds(calibrated_xy, bounds):
            continue
        block = detection.get("block")
        candidates.append(
            {
                "detection": detection,
                "block": block,
                "block_id": getattr(block, "block_id", "unknown"),
                "color": getattr(block, "color", "unknown"),
                "image_xy": [float(image_xy[0]), float(image_xy[1])],
                "calibrated_xy": calibrated_xy,
                "confidence": float(detection.get("confidence", 0.0)),
            }
        )
    candidates.sort(key=lambda item: (-float(item["confidence"]), item["color"], item["block_id"]))
    return candidates


def reject_near_used(
    candidates: Sequence[Mapping[str, object]],
    used_xy: Iterable[Sequence[float]],
    *,
    min_distance: float,
) -> List[Dict[str, object]]:
    used = list(used_xy)
    result: List[Dict[str, object]] = []
    for candidate in candidates:
        xy = candidate.get("calibrated_xy")
        if not isinstance(xy, Sequence) or len(xy) < 2:
            continue
        if any(distance_xy(xy, used_point) < float(min_distance) for used_point in used):
            continue
        result.append(dict(candidate))
    return result


def select_next_candidate(
    candidates: Sequence[Mapping[str, object]],
    used_xy: Iterable[Sequence[float]],
    *,
    min_distance: float,
) -> Optional[Dict[str, object]]:
    remaining = reject_near_used(candidates, used_xy, min_distance=min_distance)
    if not remaining:
        return None
    return dict(remaining[0])
