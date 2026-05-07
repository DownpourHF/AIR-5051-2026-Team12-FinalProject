import tempfile
import unittest

from sagittarius_language_control_remote.demo_director import (
    apply_color_semantics,
    blueprint_from_safe_plan,
    caption_for_phase,
    load_director_session,
    merge_goal_with_session,
    save_director_session,
    template_spec_from_goal,
)
from sagittarius_language_control_remote.llm_r_pyramid import validate_safe_structure_spec


GRID = {"origin_world": [0.18, 0.0, 0.02], "cell_size": 0.05, "layer_height": 0.04}


class DemoDirectorTests(unittest.TestCase):
    def test_blueprint_counts_three_block_pyramid_layers(self):
        plan = {
            "name": "demo_pyramid",
            "source_slot": "R",
            "targets": [
                {"label": "bottom_left", "layer": 0, "xy": [0.18, 0.0], "z": 0.114},
                {"label": "bottom_right", "layer": 0, "xy": [0.23, 0.0], "z": 0.114},
                {"label": "top", "layer": 1, "xy": [0.205, 0.0], "z": 0.154},
            ],
        }
        blueprint = blueprint_from_safe_plan(plan)
        self.assertEqual(blueprint["target_count"], 3)
        self.assertEqual(blueprint["expected_picks"], 3)
        self.assertEqual(blueprint["layer_counts"], [{"layer": 0, "blocks": 2}, {"layer": 1, "blocks": 1}])

    def test_caption_for_phase_is_bilingual(self):
        caption = caption_for_phase("r_slot.observing", fallback_step="observe_R")
        self.assertIn("Observing", caption["director_caption"])
        self.assertIn("观察", caption["director_caption_zh"])
        self.assertIn("observe_R", caption["director_caption"])

    def test_templates_are_valid_safe_specs(self):
        goals = [
            "build a pyramid",
            "build a y pyramid",
            "build a 2x2 platform",
            "build a stair",
            "build a monument",
            "build a safe bridge",
        ]
        for goal in goals:
            with self.subTest(goal=goal):
                spec = template_spec_from_goal(goal)
                self.assertIsNotNone(spec)
                plan = validate_safe_structure_spec(spec, grid=GRID)
                self.assertGreaterEqual(len(plan.targets), 3)

    def test_plain_pyramid_is_not_misread_as_y_pyramid(self):
        spec = template_spec_from_goal("build a three block pyramid")
        self.assertEqual(spec["name"], "template_pyramid")
        y_spec = template_spec_from_goal("build a y direction pyramid")
        self.assertEqual(y_spec["name"], "template_y_pyramid")

    def test_color_semantics_apply_to_topmost_target(self):
        spec = template_spec_from_goal("build a pyramid")
        colored = apply_color_semantics(spec, "build a pyramid, use red on top")
        top = max(colored["targets"], key=lambda target: int(target["layer"]))
        self.assertEqual(top["required_color"], "red")
        self.assertEqual(top["any_color"], False)

    def test_color_semantics_apply_bottom_and_top_roles(self):
        spec = template_spec_from_goal("build a pyramid")
        colored = apply_color_semantics(spec, "build a three block pyramid, bottom red and top blue")
        bottom_targets = [target for target in colored["targets"] if int(target["layer"]) == 0]
        top = max(colored["targets"], key=lambda target: int(target["layer"]))
        self.assertEqual([target["required_color"] for target in bottom_targets], ["red", "red"])
        self.assertEqual([target["any_color"] for target in bottom_targets], [False, False])
        self.assertEqual(top["required_color"], "blue")
        self.assertEqual(top["any_color"], False)

    def test_session_merge_keeps_short_modification_context(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            save_director_session(temp_dir, "demo", {"goal": "build a pyramid"})
            previous = load_director_session(temp_dir, "demo")
            self.assertEqual(merge_goal_with_session("改成沿 Y 方向", previous), "build a pyramid. Modification: 改成沿 Y 方向")
            self.assertEqual(merge_goal_with_session("build a stair", previous), "build a stair")


if __name__ == "__main__":
    unittest.main()
