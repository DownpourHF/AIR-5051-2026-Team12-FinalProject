from __future__ import annotations

import math
from typing import Sequence, Tuple


Pose6 = Tuple[float, float, float, float, float, float]


def sgr_dynamic_rpy_for_xyz(x: float, y: float, z: float) -> Tuple[float, float, float]:
    yaw = math.atan2(float(y), float(x))
    roll = 0.0
    pitch = 0.0

    a = 0.532 / 2.0
    b = 0.532 / 2.0
    c = math.sqrt(float(x) * float(x) + float(y) * float(y) + float(z) * float(z))
    if c > 1e-9 and a + b > c:
        pitch = math.acos((a * a - b * b - c * c) / (-2.0 * b * c)) - math.asin(float(z) / c)
        if pitch > 1.57:
            pitch = 1.57
        elif pitch < 0.0:
            pitch = 0.0
    return roll, pitch, yaw


def _rotation_sxyz(roll: float, pitch: float, yaw: float):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


def apply_local_xyz_offset(pose: Sequence[float], offset_xyz: Sequence[float]) -> Pose6:
    x, y, z, roll, pitch, yaw = [float(value) for value in pose]
    ox, oy, oz = [float(value) for value in offset_xyz]
    rotation = _rotation_sxyz(roll, pitch, yaw)
    wx = rotation[0][0] * ox + rotation[0][1] * oy + rotation[0][2] * oz
    wy = rotation[1][0] * ox + rotation[1][1] * oy + rotation[1][2] * oz
    wz = rotation[2][0] * ox + rotation[2][1] * oy + rotation[2][2] * oz
    return x + wx, y + wy, z + wz, roll, pitch, yaw


def sgr_grasp_point_to_ee_pose(
    x: float,
    y: float,
    z: float,
    *,
    tool_offset_x: float = -0.07,
    roll: float | None = None,
    pitch: float | None = None,
    yaw: float | None = None,
) -> Pose6:
    if roll is None or pitch is None or yaw is None:
        dyn_roll, dyn_pitch, dyn_yaw = sgr_dynamic_rpy_for_xyz(x, y, z)
        roll = dyn_roll if roll is None else roll
        pitch = dyn_pitch if pitch is None else pitch
        yaw = dyn_yaw if yaw is None else yaw
    return apply_local_xyz_offset((x, y, z, roll, pitch, yaw), (tool_offset_x, 0.0, 0.0))
