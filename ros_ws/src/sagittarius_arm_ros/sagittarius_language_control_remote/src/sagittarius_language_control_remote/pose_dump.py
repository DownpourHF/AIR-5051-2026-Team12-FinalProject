from __future__ import annotations

import json
import math
from typing import Any, Dict, Optional


def quaternion_to_euler_xyz(x: float, y: float, z: float, w: float) -> Dict[str, float]:
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return {"roll": roll, "pitch": pitch, "yaw": yaw}


def current_named_pose_payload(
    position: Dict[str, float],
    orientation: Dict[str, float],
    *,
    pose_name: str = "observe_workspace_wide",
) -> Dict[str, Any]:
    return {
        pose_name: {
            "mode": "xyz_rpy",
            "pos_x": round(float(position["x"]), 6),
            "pos_y": round(float(position["y"]), 6),
            "pos_z": round(float(position["z"]), 6),
            "pos_roll": round(float(orientation["roll"]), 6),
            "pos_pitch": round(float(orientation["pitch"]), 6),
            "pos_yaw": round(float(orientation["yaw"]), 6),
        }
    }


def payload_to_json_snippet(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def resolve_move_group_names(config: Dict[str, Any]) -> Dict[str, str]:
    robot_name = str(config.get("robot_name", "sgr532"))
    return {
        "group_name": "sagittarius_arm",
        "tip_link": f"{robot_name}/link_grasping_frame",
    }

