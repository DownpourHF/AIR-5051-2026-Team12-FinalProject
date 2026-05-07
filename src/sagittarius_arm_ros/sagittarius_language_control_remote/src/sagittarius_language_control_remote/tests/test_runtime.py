import json
import tempfile
import unittest
from pathlib import Path

from sagittarius_language_control_remote.agent.runtime import BlockStackingAgentRuntime
from sagittarius_language_control_remote.mcp.client import InProcessMcpClient
from sagittarius_language_control_remote.settings import load_config


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.config["backend_mode"] = "mock"
        self.client = InProcessMcpClient(self.config)
        self.runtime = BlockStackingAgentRuntime(self.config, client=self.client)

    def tearDown(self):
        self.runtime.close()

    def test_end_to_end_mock_pyramid(self):
        result = self.runtime.run_goal("build a 2 level pyramid")
        self.assertEqual(result["final_inspection"]["is_complete"], True)
        self.assertEqual(len(result["steps"]), 3)

    def test_runtime_prefers_observe_workspace_wide_for_detection(self):
        self.assertEqual(self.runtime._preferred_pick_pose(), "observe_workspace_wide")
        self.assertEqual(self.runtime._preferred_detect_pose(), "observe_workspace_wide")

    def test_scene_detect_blocks_tool(self):
        response = self.client.call_tool("scene.detect_blocks", {})
        self.assertEqual(response["structuredContent"]["ok"], True)
        self.assertGreaterEqual(len(response["structuredContent"]["observation"]["blocks"]), 3)

    def test_select_block_excludes_target_zone(self):
        spec = {
            "name": "line",
            "grid": self.config["grid"],
            "blocks": [
                {"target_id": "target-1", "layer": 0, "row": 0, "col": 0, "placement_order": 1, "any_color": True},
            ],
        }
        detections = {
            "structuredContent": {
                "observation": {
                    "blocks": [
                        {"block_id": "tower-red", "color": "red", "world_xy": [0.19, 0.01], "confidence": 0.95},
                        {"block_id": "source-red", "color": "red", "world_xy": [0.30, -0.15], "confidence": 0.80},
                    ]
                }
            }
        }
        block_ref = self.runtime._select_block(spec["blocks"][0], detections, spec, set())
        self.assertEqual(block_ref["block_id"], "source-red")

    def test_select_block_respects_source_zone(self):
        self.config["zones"]["source_zone"].update(
            {"enabled": True, "x_min": 0.30, "x_max": 0.50, "y_min": -0.30, "y_max": -0.05}
        )
        runtime = BlockStackingAgentRuntime(self.config, client=self.client)
        try:
            spec = {
                "name": "line",
                "grid": self.config["grid"],
                "blocks": [{"target_id": "target-1", "layer": 0, "row": 0, "col": 0, "placement_order": 1, "any_color": True}],
            }
            detections = {
                "structuredContent": {
                    "observation": {
                        "blocks": [
                            {"block_id": "out-zone", "color": "red", "world_xy": [0.18, 0.12], "confidence": 0.99},
                            {"block_id": "in-zone", "color": "red", "world_xy": [0.33, -0.12], "confidence": 0.40},
                        ]
                    }
                }
            }
            block_ref = runtime._select_block(spec["blocks"][0], detections, spec, set())
            self.assertEqual(block_ref["block_id"], "in-zone")
        finally:
            runtime.close()

    def test_run_summary_is_written(self):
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
            summary = json.loads((Path(temp_dir) / "run_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["structure_name"], "pyramid-2-levels-3-blocks")
            self.assertEqual(len(summary["targets"]), 3)


class StableDetectionClient:
    def __init__(self):
        self.calls = []
        self.detect_cycle = 0

    def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if name == "robot.move_named_pose":
            return {"structuredContent": {"ok": True, "observation": {"moved_to": arguments["name"]}}}
        if name == "scene.detect_blocks":
            self.detect_cycle += 1
            image_x = {1: 100.0, 2: 114.0, 3: 102.0}.get(self.detect_cycle, 103.0)
            world_x = {1: 0.30, 2: 0.32, 3: 0.301}.get(self.detect_cycle, 0.302)
            return {
                "structuredContent": {
                    "ok": True,
                    "observation": {
                        "blocks": [
                            {
                                "block_id": "stable-red",
                                "color": "red",
                                "image_xy": [image_x, 150.0],
                                "world_xy": [world_x, -0.12],
                                "confidence": 0.90,
                            }
                        ]
                    },
                }
            }
        if name == "task.abort":
            return {"structuredContent": {"ok": True, "observation": {"aborted": True}}}
        raise AssertionError("Unexpected tool call: %s" % name)

    def close(self):
        return None


class JitteredIdStableDetectionClient:
    def __init__(self):
        self.calls = []
        self.detect_cycle = 0

    def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if name == "robot.move_named_pose":
            return {"structuredContent": {"ok": True, "observation": {"moved_to": arguments["name"]}}}
        if name == "scene.detect_blocks":
            self.detect_cycle += 1
            samples = {
                1: {"block_id": "green-578-74", "image_xy": [578.4, 74.1], "world_xy": [0.321, -0.141]},
                2: {"block_id": "green-578-73", "image_xy": [578.2, 73.7], "world_xy": [0.3205, -0.1407]},
                3: {"block_id": "green-579-74", "image_xy": [578.8, 74.0], "world_xy": [0.3212, -0.1409]},
            }
            sample = samples.get(self.detect_cycle, samples[3])
            return {
                "structuredContent": {
                    "ok": True,
                    "observation": {
                        "blocks": [
                            {
                                "block_id": sample["block_id"],
                                "color": "green",
                                "image_xy": list(sample["image_xy"]),
                                "world_xy": list(sample["world_xy"]),
                                "confidence": 0.92,
                            }
                        ]
                    },
                }
            }
        if name == "task.abort":
            return {"structuredContent": {"ok": True, "observation": {"aborted": True}}}
        raise AssertionError("Unexpected tool call: %s" % name)

    def close(self):
        return None


class StickyAnyColorClient:
    def __init__(self):
        self.calls = []
        self.detect_cycle = 0

    def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if name == "robot.move_named_pose":
            return {"structuredContent": {"ok": True, "observation": {"moved_to": arguments["name"]}}}
        if name == "scene.detect_blocks":
            self.detect_cycle += 1
            frames = {
                1: [
                    {"block_id": "green-200-120", "color": "green", "image_xy": [200.0, 120.0], "world_xy": [0.30, -0.11], "confidence": 0.88},
                    {"block_id": "blue-260-130", "color": "blue", "image_xy": [260.0, 130.0], "world_xy": [0.34, -0.14], "confidence": 0.87},
                ],
                2: [
                    {"block_id": "green-201-121", "color": "green", "image_xy": [201.0, 121.0], "world_xy": [0.301, -0.1105], "confidence": 0.86},
                    {"block_id": "blue-259-129", "color": "blue", "image_xy": [259.0, 129.0], "world_xy": [0.339, -0.139], "confidence": 0.95},
                ],
                3: [
                    {"block_id": "green-200-121", "color": "green", "image_xy": [200.4, 120.7], "world_xy": [0.3007, -0.1102], "confidence": 0.84},
                    {"block_id": "blue-258-129", "color": "blue", "image_xy": [258.0, 129.0], "world_xy": [0.338, -0.1385], "confidence": 0.96},
                ],
            }
            return {"structuredContent": {"ok": True, "observation": {"blocks": frames.get(self.detect_cycle, frames[3])}}}
        if name == "task.abort":
            return {"structuredContent": {"ok": True, "observation": {"aborted": True}}}
        raise AssertionError("Unexpected tool call: %s" % name)

    def close(self):
        return None


class EmptyVisionClient:
    def __init__(self):
        self.calls = []
        self.detect_cycle = 0

    def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if name == "robot.move_named_pose":
            return {"structuredContent": {"ok": True, "observation": {"moved_to": arguments["name"]}}}
        if name == "scene.detect_blocks":
            self.detect_cycle += 1
            return {"structuredContent": {"ok": True, "observation": {"blocks": []}}}
        if name == "task.abort":
            return {"structuredContent": {"ok": True, "observation": {"aborted": True}}}
        raise AssertionError("Unexpected tool call: %s" % name)

    def close(self):
        return None


class SequencedClient:
    def __init__(self, place_fail_once=False):
        self.calls = []
        self.detect_cycle = 0
        self.pick_attempts = 0
        self.inspect_count = 0
        self.place_attempts = 0
        self.place_fail_once = place_fail_once

    def _detect_blocks_payload(self):
        self.detect_cycle += 1
        if self.detect_cycle <= 3:
            return [
                {"block_id": "bad-red", "color": "red", "image_xy": [120.0, 180.0], "world_xy": [0.34, -0.14], "confidence": 0.95},
                {"block_id": "good-red", "color": "red", "image_xy": [110.0, 175.0], "world_xy": [0.32, -0.14], "confidence": 0.90},
            ]
        return [
            {"block_id": "good-red", "color": "red", "image_xy": [110.0, 175.0], "world_xy": [0.32, -0.14], "confidence": 0.90},
            {"block_id": "next-red", "color": "red", "image_xy": [111.0, 176.0], "world_xy": [0.29, -0.10], "confidence": 0.88},
        ]

    def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if name == "robot.move_named_pose":
            return {"structuredContent": {"ok": True, "observation": {"moved_to": arguments["name"]}}}
        if name == "scene.detect_blocks":
            return {"structuredContent": {"ok": True, "observation": {"blocks": self._detect_blocks_payload()}}}
        if name == "task.pick_block":
            self.pick_attempts += 1
            block_id = arguments["block_ref"]["block_id"]
            if self.pick_attempts == 1:
                return {
                    "structuredContent": {
                        "ok": False,
                        "error_code": "action_result_4",
                        "observation": {
                            "message": "pick failed",
                            "action_result": {"code": 4, "label": "grasp_failed"},
                        },
                        "state": {"held_block": None},
                    }
                }
            return {
                "structuredContent": {
                    "ok": True,
                    "observation": {"picked_block": {"block_id": block_id, "color": "red"}},
                    "state": {"held_block": block_id},
                }
            }
        if name == "task.place_block":
            self.place_attempts += 1
            if self.place_fail_once and self.place_attempts == 1:
                return {
                    "structuredContent": {
                        "ok": False,
                        "error_code": "action_result_1",
                        "observation": {
                            "message": "place failed",
                            "action_result": {"code": 1, "label": "error"},
                        },
                        "state": {"held_block": "good-red"},
                    }
                }
            return {
                "structuredContent": {
                    "ok": True,
                    "observation": {"target_cell": arguments["target_cell"]},
                    "state": {"held_block": None},
                }
            }
        if name == "scene.inspect_structure":
            self.inspect_count += 1
            if self.place_fail_once and self.place_attempts == 1 and self.inspect_count == 1:
                return {
                    "structuredContent": {
                        "ok": True,
                        "observation": {
                            "is_complete": False,
                            "missing_blocks": ["target-1", "target-2"],
                            "misplaced_blocks": [],
                            "recommended_fix": "continue_build",
                        },
                    }
                }
            if self.inspect_count == 1:
                return {
                    "structuredContent": {
                        "ok": True,
                        "observation": {
                            "is_complete": False,
                            "missing_blocks": ["target-2"],
                            "misplaced_blocks": [],
                            "recommended_fix": "continue_build",
                        },
                    }
                }
            return {
                "structuredContent": {
                    "ok": True,
                    "observation": {
                        "is_complete": True,
                        "missing_blocks": [],
                        "misplaced_blocks": [],
                        "recommended_fix": None,
                    },
                }
            }
        if name == "task.abort":
            return {"structuredContent": {"ok": True, "observation": {"aborted": True}}}
        raise AssertionError("Unexpected tool call: %s" % name)

    def close(self):
        return None


class RuntimeExecutionStrategyTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.config["backend_mode"] = "mock"
        self.config["retry_policy"]["pick_retries"] = 2
        self.spec = {
            "name": "two-block-line",
            "grid": self.config["grid"],
            "blocks": [
                {"target_id": "target-1", "layer": 0, "row": 0, "col": 0, "placement_order": 1, "required_color": "red", "any_color": False},
                {"target_id": "target-2", "layer": 0, "row": 0, "col": 1, "placement_order": 2, "required_color": "red", "any_color": False},
            ],
        }

    def test_acquire_stable_block_waits_for_consistent_frames(self):
        client = StableDetectionClient()
        runtime = BlockStackingAgentRuntime(self.config, client=client)
        try:
            stable = runtime.acquire_stable_block(self.spec["blocks"][0], self.spec, [])
        finally:
            runtime.close()
        self.assertIsNotNone(stable)
        self.assertGreaterEqual(client.detect_cycle, 4)
        self.assertEqual(stable["block_ref"]["block_id"], "stable-red")

    def test_acquire_stable_block_accepts_jittered_block_ids(self):
        client = JitteredIdStableDetectionClient()
        runtime = BlockStackingAgentRuntime(self.config, client=client)
        try:
            stable = runtime.acquire_stable_block(self.spec["blocks"][0], self.spec, [])
        finally:
            runtime.close()
        self.assertIsNotNone(stable)
        self.assertEqual(stable["stable_frames"], 3)
        self.assertEqual(stable["block_ref"]["color"], "green")
        self.assertEqual(client.detect_cycle, 3)

    def test_acquire_stable_block_keeps_anchor_in_any_color_mode(self):
        client = StickyAnyColorClient()
        runtime = BlockStackingAgentRuntime(self.config, client=client)
        any_color_target = {
            "target_id": "target-1",
            "layer": 0,
            "row": 0,
            "col": 0,
            "placement_order": 1,
            "required_color": None,
            "any_color": True,
        }
        try:
            stable = runtime.acquire_stable_block(any_color_target, self.spec, [])
        finally:
            runtime.close()
        self.assertIsNotNone(stable)
        self.assertEqual(stable["block_ref"]["color"], "green")
        self.assertTrue(stable["block_ref"]["block_id"].startswith("green-"))

    def test_acquire_stable_block_falls_back_to_fixed_source_slot(self):
        config = load_config()
        config["backend_mode"] = "mock"
        config["area_slots"]["enabled"] = True
        config["area_slots"]["allow_fixed_source_fallback"] = True
        config["area_slots"]["source_slots"] = ["A"]
        client = EmptyVisionClient()
        runtime = BlockStackingAgentRuntime(config, client=client)
        try:
            stable = runtime.acquire_stable_block(self.spec["blocks"][0], self.spec, [])
        finally:
            runtime.close()
        self.assertIsNotNone(stable)
        self.assertEqual(stable["source"], "fixed_slot")
        self.assertEqual(stable["block_ref"]["slot_name"], "A")
        self.assertEqual(stable["block_ref"]["world_xy"], [0.05, 0.15])
        self.assertEqual(client.detect_cycle, config["vision"]["stability"]["max_wait_cycles"])

    def test_acquire_stable_block_does_not_use_missing_fixed_source_slot(self):
        config = load_config()
        config["backend_mode"] = "mock"
        config["area_slots"]["enabled"] = True
        config["area_slots"]["allow_fixed_source_fallback"] = True
        config["area_slots"]["source_slots"] = ["C"]
        client = EmptyVisionClient()
        runtime = BlockStackingAgentRuntime(config, client=client)
        try:
            stable = runtime.acquire_stable_block(self.spec["blocks"][0], self.spec, [])
        finally:
            runtime.close()
        self.assertIsNone(stable)

    def test_fixed_source_capacity_counts_only_configured_slots(self):
        config = load_config()
        config["backend_mode"] = "mock"
        config["area_slots"]["enabled"] = True
        config["area_slots"]["allow_fixed_source_fallback"] = True
        config["area_slots"]["source_slots"] = ["A", "C", "D"]
        runtime = BlockStackingAgentRuntime(config, client=EmptyVisionClient())
        try:
            self.assertEqual(runtime._fixed_source_capacity(), 1)
        finally:
            runtime.close()

    def test_filter_candidate_blocks_excludes_failed_near_neighbor(self):
        runtime = BlockStackingAgentRuntime(self.config, client=StickyAnyColorClient())
        try:
            blocks = [
                {"block_id": "green-578-73", "color": "green", "image_xy": [578.2, 73.7], "world_xy": [0.3205, -0.1407], "confidence": 0.92},
                {"block_id": "blue-600-100", "color": "blue", "image_xy": [600.0, 100.0], "world_xy": [0.30, -0.10], "confidence": 0.80},
            ]
            failed_blocks = [
                {"block_id": "green-578-74", "color": "green", "image_xy": [578.4, 74.1], "world_xy": [0.321, -0.141]},
            ]
            filtered = runtime._filter_candidate_blocks(blocks, self.spec, failed_blocks)
        finally:
            runtime.close()
        self.assertEqual([block["block_id"] for block in filtered], ["blue-600-100"])

    def test_filter_candidate_blocks_excludes_outside_source_zone(self):
        runtime = BlockStackingAgentRuntime(self.config, client=StickyAnyColorClient())
        try:
            blocks = [
                {"block_id": "inside", "color": "green", "image_xy": [580.0, 74.0], "world_xy": [0.30, -0.10], "confidence": 0.9},
                {"block_id": "outside", "color": "red", "image_xy": [404.0, 80.0], "world_xy": [0.40, -0.03], "confidence": 0.99},
            ]
            filtered = runtime._filter_candidate_blocks(blocks, self.spec, [])
        finally:
            runtime.close()
        self.assertEqual([block["block_id"] for block in filtered], ["inside"])

    def test_filter_candidate_blocks_excludes_near_source_edge(self):
        runtime = BlockStackingAgentRuntime(self.config, client=StickyAnyColorClient())
        try:
            blocks = [
                {"block_id": "edge", "color": "green", "image_xy": [570.0, 74.0], "world_xy": [0.2605, -0.10], "confidence": 0.9},
                {"block_id": "safe", "color": "green", "image_xy": [580.0, 74.0], "world_xy": [0.30, -0.10], "confidence": 0.85},
            ]
            filtered = runtime._filter_candidate_blocks(blocks, self.spec, [])
        finally:
            runtime.close()
        self.assertEqual([block["block_id"] for block in filtered], ["safe"])

    def test_filter_candidate_blocks_excludes_inside_smaller_build_zone(self):
        runtime = BlockStackingAgentRuntime(self.config, client=StickyAnyColorClient())
        try:
            blocks = [
                {"block_id": "build-zone", "color": "red", "image_xy": [500.0, 90.0], "world_xy": [0.19, 0.01], "confidence": 0.99},
                {"block_id": "source-safe", "color": "green", "image_xy": [580.0, 74.0], "world_xy": [0.30, -0.10], "confidence": 0.85},
            ]
            filtered = runtime._filter_candidate_blocks(blocks, self.spec, [])
        finally:
            runtime.close()
        self.assertEqual([block["block_id"] for block in filtered], ["source-safe"])

    def test_annotate_candidates_reports_rejection_reasons(self):
        runtime = BlockStackingAgentRuntime(self.config, client=StickyAnyColorClient())
        try:
            blocks = [
                {"block_id": "outside", "color": "red", "image_xy": [404.0, 80.0], "world_xy": [0.40, -0.03], "confidence": 0.99},
                {"block_id": "inside", "color": "green", "image_xy": [580.0, 74.0], "world_xy": [0.30, -0.10], "confidence": 0.85},
            ]
            annotations = runtime._annotate_candidates(blocks, self.spec, [])
        finally:
            runtime.close()
        reasons = {item["block_id"]: item["reason"] for item in annotations}
        status = {item["block_id"]: item["status"] for item in annotations}
        self.assertEqual(status["inside"], "usable")
        self.assertEqual(reasons["inside"], None)
        self.assertEqual(status["outside"], "rejected")
        self.assertEqual(reasons["outside"], "outside_source_zone")

    def test_execute_structure_reobserves_before_each_detection_and_replaces_failed_block(self):
        client = SequencedClient(place_fail_once=False)
        runtime = BlockStackingAgentRuntime(self.config, client=client)
        try:
            result = runtime.execute_structure(self.spec)
        finally:
            runtime.close()
        self.assertTrue(result["final_inspection"]["is_complete"])
        pose_calls = [args["name"] for name, args in client.calls if name == "robot.move_named_pose"]
        self.assertGreaterEqual(pose_calls.count(runtime._preferred_detect_pose()), 2)
        pick_calls = [args["block_ref"]["block_id"] for name, args in client.calls if name == "task.pick_block"]
        self.assertEqual(pick_calls[0], "good-red")
        self.assertNotEqual(pick_calls[1], "bad-red")

    def test_place_failure_retries_after_inspection(self):
        client = SequencedClient(place_fail_once=True)
        runtime = BlockStackingAgentRuntime(self.config, client=client)
        try:
            result = runtime.execute_structure(self.spec)
        finally:
            runtime.close()
        self.assertTrue(result["final_inspection"]["is_complete"])
        self.assertGreaterEqual(client.place_attempts, 2)
        abort_calls = [name for name, _ in client.calls if name == "task.abort"]
        self.assertEqual(abort_calls, [])


if __name__ == "__main__":
    unittest.main()
