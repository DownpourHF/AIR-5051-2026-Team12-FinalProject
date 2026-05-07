import math
import unittest

from sagittarius_language_control_remote.sgr_grasp_model import (
    apply_local_xyz_offset,
    sgr_dynamic_rpy_for_xyz,
    sgr_grasp_point_to_ee_pose,
)


class SgrGraspModelTests(unittest.TestCase):
    def test_local_minus_x_offset_matches_old_pitch_down_grasp_height(self):
        pose = apply_local_xyz_offset((0.05, 0.15, 0.02, 0.0, math.pi / 2.0, 0.0), (-0.07, 0.0, 0.0))
        self.assertAlmostEqual(pose[0], 0.05)
        self.assertAlmostEqual(pose[1], 0.15)
        self.assertAlmostEqual(pose[2], 0.09)
        self.assertAlmostEqual(pose[4], math.pi / 2.0)

    def test_dynamic_rpy_uses_target_yaw_like_sgr_ctrl(self):
        roll, pitch, yaw = sgr_dynamic_rpy_for_xyz(0.05, 0.15, 0.02)
        self.assertAlmostEqual(roll, 0.0)
        self.assertGreater(pitch, 0.0)
        self.assertLessEqual(pitch, 1.57)
        self.assertAlmostEqual(yaw, math.atan2(0.15, 0.05))

    def test_grasp_point_to_ee_pose_applies_legacy_offset(self):
        pose = sgr_grasp_point_to_ee_pose(0.05, 0.15, 0.02, roll=0.0, pitch=math.pi / 2.0, yaw=0.0)
        self.assertAlmostEqual(pose[0], 0.05)
        self.assertAlmostEqual(pose[1], 0.15)
        self.assertAlmostEqual(pose[2], 0.09)


if __name__ == "__main__":
    unittest.main()
