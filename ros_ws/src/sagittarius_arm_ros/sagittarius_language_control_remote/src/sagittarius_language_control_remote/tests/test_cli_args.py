import importlib.util
import json
import tempfile
import unittest

from sagittarius_language_control_remote.agent import runtime as agent_runtime
from sagittarius_language_control_remote.cli_utils import strip_ros_special_args
from sagittarius_language_control_remote.mcp import server as mcp_server
from sagittarius_language_control_remote.settings import package_root


def _load_monitor_script_module():
    script_path = package_root() / "scripts" / "sagittarius_remote_camera_monitor.py"
    spec = importlib.util.spec_from_file_location("sglc_monitor_script", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_r_slot_pyramid_script_module():
    script_path = package_root() / "scripts" / "sagittarius_remote_r_slot_pyramid.py"
    spec = importlib.util.spec_from_file_location("sglc_r_slot_pyramid_script", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_llm_r_slot_pyramid_script_module():
    script_path = package_root() / "scripts" / "sagittarius_remote_llm_r_slot_pyramid.py"
    spec = importlib.util.spec_from_file_location("sglc_llm_r_slot_pyramid_script", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class CliArgumentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.monitor_script = _load_monitor_script_module()
        cls.r_slot_pyramid_script = _load_r_slot_pyramid_script_module()
        cls.llm_r_slot_pyramid_script = _load_llm_r_slot_pyramid_script_module()

    def test_strip_ros_special_args_keeps_real_cli_tokens(self):
        argv = ["--verbose", "build", "__name:=agent", "__log:=/tmp/agent.log", "pyramid"]
        self.assertEqual(strip_ros_special_args(argv), ["--verbose", "build", "pyramid"])

    def test_agent_parse_args_accepts_roslaunch_style_tokens(self):
        args = agent_runtime.parse_args(
            [
                "--verbose",
                "build",
                "a",
                "2",
                "level",
                "pyramid",
                "__name:=sagittarius_remote_agent_runtime",
                "__log:=/tmp/agent.log",
            ]
        )
        self.assertEqual(
            agent_runtime.normalize_goal_text(args.goal),
            "build a 2 level pyramid",
        )
        self.assertEqual(args.verbose, True)

    def test_agent_parse_args_keeps_single_token_goal_compatible(self):
        args = agent_runtime.parse_args(["build a 2 level pyramid"])
        self.assertEqual(
            agent_runtime.normalize_goal_text(args.goal),
            "build a 2 level pyramid",
        )

    def test_agent_unknown_non_ros_argument_still_fails(self):
        with self.assertRaises(SystemExit):
            agent_runtime.parse_args(["--unknown-flag", "build", "a", "2", "level", "pyramid"])

    def test_mcp_server_parse_args_ignores_ros_special_args(self):
        args = mcp_server.parse_args(
            [
                "--backend",
                "ros",
                "__name:=sagittarius_remote_mcp_server",
                "__log:=/tmp/mcp.log",
            ]
        )
        self.assertEqual(args.backend, "ros")

    def test_monitor_script_parse_args_ignores_ros_special_args(self):
        args = self.monitor_script.parse_args(
            [
                "--verbose-overlay",
                "true",
                "--save-frames",
                "false",
                "__name:=sagittarius_remote_camera_monitor",
                "__log:=/tmp/monitor.log",
            ]
        )
        self.assertEqual(args.verbose_overlay, "true")
        self.assertEqual(args.save_frames, "false")

    def test_r_slot_pyramid_accepts_three_level_layout_and_seven_blocks(self):
        args = self.r_slot_pyramid_script.parse_args(
            [
                "--layout",
                "pyramid3_4_2_1",
                "--max-blocks",
                "7",
                "__name:=sagittarius_remote_r_slot_pyramid",
            ]
        )
        self.assertEqual(args.layout, "pyramid3_4_2_1")
        self.assertEqual(args.max_blocks, 7)
        self.assertEqual(self.r_slot_pyramid_script._initial_detection_requirement(args, 7), 1)
        self.assertTrue(self.r_slot_pyramid_script._allows_source_reuse(args))

    def test_r_slot_pyramid_accepts_llm_custom_layout_and_ten_blocks(self):
        args = self.r_slot_pyramid_script.parse_args(
            [
                "--layout",
                "llm_custom",
                "--plan-json",
                "/tmp/safe_plan.json",
                "--max-blocks",
                "10",
                "--director-state",
                "true",
                "--director-tts",
                "false",
                "--plan-rationale",
                "safe demo",
                "--wait-for-refill",
                "true",
                "--required-color-timeout-sec",
                "5",
                "--pre-pick-reobserve",
                "true",
                "--recovery-retries",
                "2",
            ]
        )
        self.assertEqual(args.layout, "llm_custom")
        self.assertEqual(args.plan_json, "/tmp/safe_plan.json")
        self.assertEqual(args.max_blocks, 10)
        self.assertEqual(args.director_state, "true")
        self.assertEqual(args.director_tts, "false")
        self.assertEqual(args.plan_rationale, "safe demo")
        self.assertEqual(args.wait_for_refill, "true")
        self.assertEqual(args.required_color_timeout_sec, 5)
        self.assertEqual(args.pre_pick_reobserve, "true")
        self.assertEqual(args.recovery_retries, 2)
        self.assertEqual(self.r_slot_pyramid_script._initial_detection_requirement(args, 10), 1)
        self.assertTrue(self.r_slot_pyramid_script._allows_source_reuse(args))

    def test_llm_r_slot_pyramid_accepts_free_plan_cap(self):
        args = self.llm_r_slot_pyramid_script.parse_args(
            [
                "build",
                "a",
                "tower",
                "--max-blocks",
                "10",
                "--place-approach-clearance",
                "0.056",
                "--director-mode",
                "true",
                "--director-tts",
                "false",
                "--session-id",
                "demo",
                "--wait-for-refill",
                "true",
                "--recovery-retries",
                "2",
            ]
        )
        self.assertEqual(args.goal, ["build", "a", "tower"])
        self.assertEqual(args.max_blocks, 10)
        self.assertEqual(args.place_approach_clearance, 0.056)
        self.assertEqual(args.director_mode, "true")
        self.assertEqual(args.director_tts, "false")
        self.assertEqual(args.session_id, "demo")
        self.assertEqual(args.wait_for_refill, "true")
        self.assertEqual(args.recovery_retries, 2)

    def test_llm_custom_targets_recompute_z_from_cli_place_height(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            json.dump(
                {
                    "targets": [
                        {"label": "bottom", "xy": [0.18, 0.0], "z": 0.10, "layer": 0, "placement_order": 1},
                        {"label": "top", "xy": [0.205, 0.0], "z": 0.14, "layer": 1, "placement_order": 2},
                    ]
                },
                handle,
            )
            path = handle.name
        args = self.r_slot_pyramid_script.parse_args(
            [
                "--layout",
                "llm_custom",
                "--plan-json",
                path,
                "--bottom-place-z",
                "0.114",
                "--layer-height",
                "0.04",
            ]
        )
        targets = self.r_slot_pyramid_script._target_plan({"grid": {"origin_world": [0.18, 0.0], "cell_size": 0.05, "layer_height": 0.04}}, args)
        self.assertAlmostEqual(targets[0]["z"], 0.114)
        self.assertAlmostEqual(targets[1]["z"], 0.154)


if __name__ == "__main__":
    unittest.main()
