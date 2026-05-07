from __future__ import annotations

import math
from typing import Dict, Mapping, Sequence, Tuple


Point2 = Tuple[float, float]
Jacobian2 = Tuple[Tuple[float, float], Tuple[float, float]]


class VisualServoError(ValueError):
    """Raised when local visual-pick calibration cannot produce a safe correction."""


def image_xy(detection: Mapping[str, object]) -> Point2:
    value = detection.get("image_xy")
    if not isinstance(value, Sequence) or len(value) < 2:
        raise VisualServoError("detection is missing image_xy")
    return float(value[0]), float(value[1])


def estimate_pixel_jacobian(
    base_image_xy: Sequence[float],
    x_probe_image_xy: Sequence[float],
    y_probe_image_xy: Sequence[float],
    probe_step: float,
) -> Jacobian2:
    step = float(probe_step)
    if abs(step) < 1e-9:
        raise VisualServoError("probe_step must be non-zero")

    base_u, base_v = float(base_image_xy[0]), float(base_image_xy[1])
    x_u, x_v = float(x_probe_image_xy[0]), float(x_probe_image_xy[1])
    y_u, y_v = float(y_probe_image_xy[0]), float(y_probe_image_xy[1])
    return (
        ((x_u - base_u) / step, (y_u - base_u) / step),
        ((x_v - base_v) / step, (y_v - base_v) / step),
    )


def solve_world_delta_from_pixel_delta(jacobian: Jacobian2, pixel_delta: Sequence[float]) -> Point2:
    a, b = float(jacobian[0][0]), float(jacobian[0][1])
    c, d = float(jacobian[1][0]), float(jacobian[1][1])
    det = a * d - b * c
    if abs(det) < 1e-6:
        raise VisualServoError("pixel jacobian is singular or poorly conditioned")

    du, dv = float(pixel_delta[0]), float(pixel_delta[1])
    dx = (d * du - b * dv) / det
    dy = (-c * du + a * dv) / det
    return dx, dy


def clamp_delta(delta_xy: Sequence[float], max_norm: float) -> Tuple[Point2, bool]:
    dx, dy = float(delta_xy[0]), float(delta_xy[1])
    limit = float(max_norm)
    if limit <= 0:
        return (0.0, 0.0), True
    norm = math.hypot(dx, dy)
    if norm <= limit:
        return (dx, dy), False
    scale = limit / norm
    return (dx * scale, dy * scale), True


def visual_pick_correction(
    *,
    base_image_xy: Sequence[float],
    x_probe_image_xy: Sequence[float],
    y_probe_image_xy: Sequence[float],
    target_image_xy: Sequence[float],
    probe_step: float,
    max_correction: float,
) -> Dict[str, object]:
    jacobian = estimate_pixel_jacobian(base_image_xy, x_probe_image_xy, y_probe_image_xy, probe_step)
    pixel_delta = (
        float(target_image_xy[0]) - float(base_image_xy[0]),
        float(target_image_xy[1]) - float(base_image_xy[1]),
    )
    raw_delta = solve_world_delta_from_pixel_delta(jacobian, pixel_delta)
    clamped_delta, was_clamped = clamp_delta(raw_delta, max_correction)
    return {
        "jacobian": jacobian,
        "pixel_delta": pixel_delta,
        "raw_delta_xy": raw_delta,
        "delta_xy": clamped_delta,
        "clamped": was_clamped,
    }


def corrected_xy(slot_xy: Sequence[float], delta_xy: Sequence[float]) -> Point2:
    return float(slot_xy[0]) + float(delta_xy[0]), float(slot_xy[1]) + float(delta_xy[1])
