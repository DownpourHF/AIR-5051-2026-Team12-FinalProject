import json
import unittest

from sagittarius_language_control_remote.pose_dump import (
    current_named_pose_payload,
    payload_to_json_snippet,
    quaternion_to_euler_xyz,
    resolve_move_group_names,
)
from sagittarius_language_control_remote.settings import load_config


class PoseDumpTests(unittest.TestCase):
    def test_quaternion_to_euler_xyz_identity(self):
        orientation = quaternion_to_euler_xyz(0.0, 0.0, 0.0, 1.0)
        self.assertAlmostEqual(orientation["roll"], 0.0)
        self.assertAlmostEqual(orientation["pitch"], 0.0)
        self.assertAlmostEqual(orientation["yaw"], 0.0)

    def test_current_named_pose_payload_uses_expected_shape(self):
        payload = current_named_pose_payload(
            {"x": 0.18, "y": -0.02, "z": 0.22},
            {"roll": 0.0, "pitch": 1.22, "yaw": 0.0},
        )
        self.assertIn("observe_workspace_wide", payload)
        pose = payload["observe_workspace_wide"]
        self.assertEqual(pose["mode"], "xyz_rpy")
        self.assertEqual(pose["pos_x"], 0.18)
        self.assertEqual(pose["pos_pitch"], 1.22)

    def test_payload_to_json_snippet_is_parseable(self):
        payload = current_named_pose_payload(
            {"x": 0.18, "y": -0.02, "z": 0.22},
            {"roll": 0.0, "pitch": 1.22, "yaw": 0.0},
        )
        parsed = json.loads(payload_to_json_snippet(payload))
        self.assertEqual(parsed["observe_workspace_wide"]["pos_z"], 0.22)

    def test_resolve_move_group_names_matches_robot_name(self):
        config = load_config()
        names = resolve_move_group_names(config)
        self.assertEqual(names["group_name"], "sagittarius_arm")
        self.assertEqual(names["tip_link"], f"{config['robot_name']}/link_grasping_frame")


if __name__ == "__main__":
    unittest.main()
