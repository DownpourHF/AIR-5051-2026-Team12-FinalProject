import importlib.util
import unittest
from pathlib import Path

from sagittarius_language_control_remote.area_observe_pose import mirror_pose_y_yaw, save_area_observe_poses
from sagittarius_language_control_remote.area_slot_report import collect_area_slot_report, format_area_slot_report
from sagittarius_language_control_remote.area_slots import configured_area_slot_map
from sagittarius_language_control_remote.settings import load_config, package_root


class AreaObservePoseTests(unittest.TestCase):
    def test_mirror_pose_negates_y_roll_and_yaw(self):
        source = {
            "mode": "xyz_rpy",
            "pos_x": 0.1234567,
            "pos_y": 0.2345678,
            "pos_z": 0.3456789,
            "pos_roll": 0.1,
            "pos_pitch": 1.2,
            "pos_yaw": -0.7,
        }
        mirrored = mirror_pose_y_yaw(source)
        self.assertEqual(mirrored["mode"], "xyz_rpy")
        self.assertAlmostEqual(mirrored["pos_x"], 0.123457)
        self.assertAlmostEqual(mirrored["pos_y"], -0.234568)
        self.assertAlmostEqual(mirrored["pos_z"], 0.345679)
        self.assertAlmostEqual(mirrored["pos_roll"], -0.1)
        self.assertAlmostEqual(mirrored["pos_pitch"], 1.2)
        self.assertAlmostEqual(mirrored["pos_yaw"], 0.7)

    def test_save_area_observe_poses_updates_named_poses_and_slots(self):
        config = load_config()
        source_pose = {
            "mode": "xyz_rpy",
            "pos_x": 0.12,
            "pos_y": 0.18,
            "pos_z": 0.24,
            "pos_roll": 0.01,
            "pos_pitch": 1.31,
            "pos_yaw": -0.44,
        }
        saved = save_area_observe_poses(
            config,
            source_slot="R",
            mirror_slot="L",
            source_pose_name="observe_R",
            mirror_pose_name="observe_L",
            source_pose=source_pose,
        )
        self.assertEqual(config["named_poses"]["observe_R"], saved["observe_R"])
        self.assertEqual(config["named_poses"]["observe_L"], saved["observe_L"])
        self.assertEqual(config["area_slots"]["slots"]["R"]["observe_pose_name"], "observe_R")
        self.assertEqual(config["area_slots"]["slots"]["L"]["observe_pose_name"], "observe_L")
        self.assertAlmostEqual(config["area_slots"]["slots"]["L"]["observe_pose"]["pos_y"], -0.18)
        self.assertAlmostEqual(config["area_slots"]["slots"]["L"]["observe_pose"]["pos_roll"], -0.01)
        self.assertAlmostEqual(config["area_slots"]["slots"]["L"]["observe_pose"]["pos_yaw"], 0.44)

        slots = configured_area_slot_map(config)
        self.assertEqual(slots["R"]["observe_pose_name"], "observe_R")
        self.assertEqual(slots["L"]["observe_pose_name"], "observe_L")
        self.assertAlmostEqual(slots["R"]["observe_pose"]["pos_y"], 0.18)

    def test_report_includes_observe_pose(self):
        config = load_config()
        save_area_observe_poses(
            config,
            source_slot="R",
            mirror_slot="L",
            source_pose_name="observe_R",
            mirror_pose_name="observe_L",
            source_pose={
                "mode": "xyz_rpy",
                "pos_x": 0.12,
                "pos_y": 0.18,
                "pos_z": 0.24,
                "pos_roll": 0.01,
                "pos_pitch": 1.31,
                "pos_yaw": -0.44,
            },
        )
        report = collect_area_slot_report(config)
        formatted = format_area_slot_report(report)
        self.assertIn("observe_pose_name: observe_R", formatted)
        self.assertIn("observe_pose_name: observe_L", formatted)
        self.assertIn("observe xyz/rpy", formatted)

    def test_fixed_slot_smoke_pose_from_slot_observe(self):
        script_path = package_root() / "scripts" / "sagittarius_remote_fixed_slot_smoke.py"
        spec = importlib.util.spec_from_file_location("fixed_slot_smoke_test_module", str(script_path))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        pose = module._pose_from_slot_observe(
            {
                "observe_pose": {
                    "mode": "xyz_rpy",
                    "pos_x": 0.12,
                    "pos_y": 0.18,
                    "pos_z": 0.24,
                    "pos_roll": 0.01,
                    "pos_pitch": 1.31,
                    "pos_yaw": -0.44,
                }
            }
        )
        self.assertEqual(pose, [0.12, 0.18, 0.24, 0.01, 1.31, -0.44])
        self.assertIsNone(module._pose_from_slot_observe({}))


if __name__ == "__main__":
    unittest.main()
