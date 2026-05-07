import tempfile
import unittest
from pathlib import Path

from sagittarius_language_control_remote.agent.runtime import BlockStackingAgentRuntime
from sagittarius_language_control_remote.mcp.client import InProcessMcpClient
from sagittarius_language_control_remote.monitor import (
    STATIC_OVERLAY_CONFIG_KEYS,
    area_slot_calibration_image_polygon,
    area_slot_candidate_annotations,
    area_slot_summary_lines,
    blueprint_panel_layout,
    build_blueprint_lines,
    build_runtime_lines,
    draw_runtime_action_overlay,
    set_static_overlay_config,
    source_zone_image_polygon,
    target_zone_image_polygon,
)
from sagittarius_language_control_remote.schemas import BlockObservation
from sagittarius_language_control_remote.runtime_state import load_runtime_state
from sagittarius_language_control_remote.settings import load_config
from sagittarius_language_control_remote.vision_pipeline import load_vision_config


class MonitorTests(unittest.TestCase):
    def test_monitor_defaults_are_available(self):
        config = load_config()
        self.assertIn("monitor", config)
        self.assertEqual(config["monitor"]["enabled"], False)
        self.assertEqual(config["monitor"]["refresh_hz"], 10)
        self.assertEqual(config["monitor"]["draw_detections"], True)
        for key in STATIC_OVERLAY_CONFIG_KEYS:
            self.assertEqual(config["monitor"][key], False)

    def test_static_overlay_config_can_be_toggled(self):
        config = {"monitor": {}}
        set_static_overlay_config(config, True)
        for key in STATIC_OVERLAY_CONFIG_KEYS:
            self.assertEqual(config["monitor"][key], True)
        set_static_overlay_config(config, False)
        for key in STATIC_OVERLAY_CONFIG_KEYS:
            self.assertEqual(config["monitor"][key], False)

    def test_runtime_writes_runtime_state_file(self):
        config = load_config()
        with tempfile.TemporaryDirectory() as temp_dir:
            config["cache_dir"] = temp_dir
            config["backend_mode"] = "mock"
            client = InProcessMcpClient(config)
            runtime = BlockStackingAgentRuntime(config, client=client)
            try:
                result = runtime.run_goal("build a 2 level pyramid")
            finally:
                runtime.close()
            self.assertTrue(result["final_inspection"]["is_complete"])
            state = load_runtime_state(Path(temp_dir))
            self.assertEqual(state["phase"], "goal.completed")
            self.assertEqual(state["goal_text"], "build a 2 level pyramid")
            self.assertEqual(state["completed_count"], 3)
            self.assertEqual(state["target_count"], 3)

    def test_runtime_lines_include_phase_and_error(self):
        lines = build_runtime_lines(
            {
                "phase": "task.pick_block.retryable_failure",
                "execution_step": "pick_down",
                "goal_text": "build a 2 level pyramid",
                "current_target_id": "pyramid-1",
                "completed_count": 1,
                "target_count": 3,
                "selected_block": {"block_id": "red-101-99", "color": "red"},
                "detected_blocks": 4,
                "usable_candidates": 2,
                "last_error": {"code": "action_result_4", "message": "pick failed"},
                "updated_at": 123456789,
            },
            verbose_overlay=True,
        )
        self.assertTrue(any("阶段 Phase:" in line for line in lines))
        self.assertTrue(any("步骤 Step:" in line for line in lines))
        self.assertTrue(any("已选 Selected:" in line for line in lines))
        self.assertTrue(any("错误 Error:" in line for line in lines))

    def test_blueprint_lines_include_plan_refill_and_recovery(self):
        lines = build_blueprint_lines(
            {
                "blueprint": {
                    "name": "demo_pyramid",
                    "expected_picks": 3,
                    "layer_counts": [{"layer": 0, "blocks": 2}, {"layer": 1, "blocks": 1}],
                },
                "plan_rationale": "stable supported structure",
                "refill_request": {"needed": 2},
                "recovery_status": "retry 1/2",
            }
        )
        self.assertTrue(any("施工蓝图 Blueprint:" in line for line in lines))
        self.assertTrue(any("第 0 层 Layer 0: 2 blocks" in line for line in lines))
        self.assertTrue(any("计划理由 Plan rationale:" in line for line in lines))
        self.assertTrue(any("补块 Refill R slot" in line for line in lines))
        self.assertTrue(any("恢复 Recovery:" in line for line in lines))

    def test_blueprint_panel_uses_right_side_on_narrow_frames(self):
        origin, width = blueprint_panel_layout(640, (10, 10, 390, 170))
        self.assertGreater(origin[0], 300)
        self.assertEqual(origin[1], 10)
        self.assertEqual(width, 260)

    def test_blueprint_panel_uses_right_side_on_wide_frames(self):
        origin, width = blueprint_panel_layout(1120, (10, 10, 390, 170))
        self.assertGreater(origin[0], 390)
        self.assertEqual(width, 260)

    def test_blueprint_lines_keep_long_rationale_for_wrapping(self):
        rationale = "I chose this structure because it is stable, supported, and suitable for the current gripper."
        lines = build_blueprint_lines(
            {
                "blueprint": {"name": "demo", "expected_picks": 3, "layer_counts": []},
                "plan_rationale": rationale,
            }
        )
        joined = "\n".join(lines)
        self.assertIn(rationale, joined)

    def test_runtime_action_overlay_hides_place_target_by_default(self):
        class FakeCv2:
            FONT_HERSHEY_SIMPLEX = 0
            LINE_AA = 16

            def __init__(self):
                self.calls = []

            def circle(self, *args):
                self.calls.append(("circle", args))

            def putText(self, *args):
                self.calls.append(("putText", args))

            def line(self, *args):
                self.calls.append(("line", args))

        cv2 = FakeCv2()
        frame = type("FakeFrame", (), {"shape": (480, 640, 3)})()
        draw_runtime_action_overlay(
            cv2,
            frame,
            {
                "phase": "r_slot.detecting",
                "candidate_overlays": [{"index": 1, "image_xy": [100, 120], "status": "usable"}],
                "selected_pick": {"index": 1, "image_xy": [100, 120]},
                "current_place_target": {"label": "top", "image_xy": [180, 200]},
            },
        )
        text_labels = [call[1][1] for call in cv2.calls if call[0] == "putText"]
        self.assertIn("#1", text_labels)
        self.assertIn("PICK #1", text_labels)
        self.assertNotIn("PLACE top", text_labels)

    def test_runtime_action_overlay_hides_source_candidates_away_from_observe(self):
        class FakeCv2:
            FONT_HERSHEY_SIMPLEX = 0
            LINE_AA = 16

            def __init__(self):
                self.calls = []

            def circle(self, *args):
                self.calls.append(("circle", args))

            def putText(self, *args):
                self.calls.append(("putText", args))

            def line(self, *args):
                self.calls.append(("line", args))

        cv2 = FakeCv2()
        frame = type("FakeFrame", (), {"shape": (480, 640, 3)})()
        draw_runtime_action_overlay(
            cv2,
            frame,
            {
                "phase": "r_slot.grasping",
                "candidate_overlays": [{"index": 1, "image_xy": [100, 120], "status": "usable"}],
                "selected_pick": {"index": 1, "image_xy": [100, 120]},
            },
        )
        text_labels = [call[1][1] for call in cv2.calls if call[0] == "putText"]
        self.assertNotIn("#1", text_labels)
        self.assertNotIn("PICK #1", text_labels)

    def test_runtime_action_overlay_can_draw_place_target_when_enabled(self):
        class FakeCv2:
            FONT_HERSHEY_SIMPLEX = 0
            LINE_AA = 16

            def __init__(self):
                self.calls = []

            def circle(self, *args):
                self.calls.append(("circle", args))

            def putText(self, *args):
                self.calls.append(("putText", args))

            def line(self, *args):
                self.calls.append(("line", args))

        cv2 = FakeCv2()
        frame = type("FakeFrame", (), {"shape": (480, 640, 3)})()
        draw_runtime_action_overlay(
            cv2,
            frame,
            {"current_place_target": {"label": "top", "image_xy": [180, 200]}},
            draw_place_target_overlay=True,
        )
        text_labels = [call[1][1] for call in cv2.calls if call[0] == "putText"]
        self.assertIn("PLACE top", text_labels)

    def test_target_zone_polygon_is_computable(self):
        config = load_config()
        vision_config = load_vision_config(Path(config["vision"]["vision_config_path"]))
        polygon = target_zone_image_polygon(config, vision_config)
        self.assertIsNotNone(polygon)
        self.assertEqual(len(polygon), 4)

    def test_source_zone_polygon_is_computable(self):
        config = load_config()
        vision_config = load_vision_config(Path(config["vision"]["vision_config_path"]))
        polygon = source_zone_image_polygon(config, vision_config)
        self.assertIsNotNone(polygon)
        self.assertEqual(len(polygon), 4)

    def test_area_slot_calibration_polygon_is_computable(self):
        config = load_config()
        config.setdefault("area_slots", {}).setdefault("slots", {})["R"] = {
            "mode": "xyz_rpy",
            "pos_x": 0.05,
            "pos_y": 0.15,
            "pos_z": 0.17,
            "pick_z": 0.09,
            "place_z": 0.10,
            "visual_calibration": {
                "samples": [
                    {"image_xy": [100, 100], "world_xy": [0.00, 0.12]},
                    {"image_xy": [200, 100], "world_xy": [0.10, 0.12]},
                    {"image_xy": [100, 200], "world_xy": [0.00, 0.22]},
                ],
                "affine": [[0.001, 0.0, -0.1], [0.0, 0.001, 0.02]],
            },
        }
        polygon = area_slot_calibration_image_polygon(config, "R", margin=0.0)
        self.assertIsNotNone(polygon)
        self.assertEqual(len(polygon), 4)
        self.assertEqual(polygon[0], (100, 100))

    def test_area_slot_candidate_annotations_mark_out_of_bounds(self):
        config = load_config()
        config.setdefault("area_slots", {}).setdefault("slots", {})["R"] = {
            "mode": "xyz_rpy",
            "pos_x": 0.05,
            "pos_y": 0.15,
            "pos_z": 0.17,
            "pick_z": 0.09,
            "place_z": 0.10,
            "visual_calibration": {
                "samples": [
                    {"image_xy": [100, 100], "world_xy": [0.00, 0.12]},
                    {"image_xy": [200, 100], "world_xy": [0.10, 0.12]},
                    {"image_xy": [100, 200], "world_xy": [0.00, 0.22]},
                ],
                "affine": [[0.001, 0.0, -0.1], [0.0, 0.001, 0.02]],
            },
        }
        detections = [
            {
                "block": BlockObservation("inside", "red", [150, 150], [0.0, 0.0], 0.9),
                "image_xy": [150, 150],
            },
            {
                "block": BlockObservation("outside", "blue", [260, 150], [0.0, 0.0], 0.9),
                "image_xy": [260, 150],
            },
        ]
        annotations = area_slot_candidate_annotations(config, detections, slot_names=["R"], margin=0.0)
        by_id = {item["block_id"]: item for item in annotations}
        self.assertEqual(by_id["inside"]["status"], "usable")
        self.assertEqual(by_id["outside"]["status"], "rejected")
        self.assertIn("x>", by_id["outside"]["reason"])

    def test_area_slot_summary_lines_count_usable_and_rejected(self):
        lines = area_slot_summary_lines(
            [
                {"slot": "R", "status": "usable"},
                {"slot": "R", "status": "usable"},
                {"slot": "R", "status": "rejected"},
            ]
        )
        self.assertEqual(lines, ["R usable:2 rejected:1"])


if __name__ == "__main__":
    unittest.main()
