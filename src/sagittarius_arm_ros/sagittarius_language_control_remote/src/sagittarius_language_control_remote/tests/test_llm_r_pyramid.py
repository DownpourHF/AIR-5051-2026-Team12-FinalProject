import unittest

from sagittarius_language_control_remote.llm_r_pyramid import validate_safe_structure_spec, validate_three_block_pyramid_spec


GRID = {"origin_world": [0.18, 0.0, 0.02], "cell_size": 0.05, "layer_height": 0.04}


class LlmRPyramidTests(unittest.TestCase):
    def test_validates_three_block_two_layer_plan(self):
        spec = {
            "name": "three_block_pyramid",
            "blocks": [
                {"target_id": "a", "layer": 0, "row": 0, "col": 0, "any_color": True, "placement_order": 1},
                {"target_id": "b", "layer": 0, "row": 0, "col": 1, "any_color": True, "placement_order": 2},
                {"target_id": "c", "layer": 1, "row": 0, "col": 0, "any_color": True, "placement_order": 3},
            ],
        }
        plan = validate_three_block_pyramid_spec(spec)
        self.assertEqual(plan.source_slot, "R")
        self.assertEqual([target["label"] for target in plan.targets], ["bottom_left", "bottom_right", "top_center"])
        self.assertEqual(plan.targets[2]["xy"], [0.205, 0.0])
        self.assertEqual(plan.targets[2]["z"], 0.14)

    def test_rejects_large_pyramid(self):
        spec = {
            "name": "too_large",
            "blocks": [
                {"target_id": str(index), "layer": 0 if index < 9 else 1, "row": 0, "col": index, "any_color": True, "placement_order": index}
                for index in range(10)
            ],
        }
        with self.assertRaisesRegex(ValueError, "Expected exactly 3 blocks"):
            validate_three_block_pyramid_spec(spec)

    def test_rejects_wrong_layer_distribution(self):
        spec = {
            "name": "flat_three",
            "blocks": [
                {"target_id": "a", "layer": 0, "row": 0, "col": 0, "any_color": True, "placement_order": 1},
                {"target_id": "b", "layer": 0, "row": 0, "col": 1, "any_color": True, "placement_order": 2},
                {"target_id": "c", "layer": 0, "row": 0, "col": 2, "any_color": True, "placement_order": 3},
            ],
        }
        with self.assertRaisesRegex(ValueError, "2 bottom blocks"):
            validate_three_block_pyramid_spec(spec)

    def test_rejects_top_block_before_bottom_blocks(self):
        spec = {
            "name": "unsafe_order",
            "blocks": [
                {"target_id": "top", "layer": 1, "row": 0, "col": 0, "any_color": True, "placement_order": 1},
                {"target_id": "left", "layer": 0, "row": 0, "col": 0, "any_color": True, "placement_order": 2},
                {"target_id": "right", "layer": 0, "row": 0, "col": 1, "any_color": True, "placement_order": 3},
            ],
        }
        with self.assertRaisesRegex(ValueError, "bottom blocks before the top block"):
            validate_three_block_pyramid_spec(spec)

    def test_validates_free_safe_structure_plan(self):
        spec = {
            "name": "two_level_columns",
            "source_slot": "R",
            "targets": [
                {"label": "base_a", "layer": 0, "row": 0, "col": 0, "any_color": True, "placement_order": 1},
                {"label": "base_b", "layer": 0, "row": 1, "col": 0, "any_color": True, "placement_order": 2},
                {"label": "top_a", "layer": 1, "row": 0, "col": 0, "any_color": True, "placement_order": 3},
            ],
        }
        plan = validate_safe_structure_spec(spec, grid=GRID)
        self.assertEqual(plan.source_slot, "R")
        self.assertEqual([target["label"] for target in plan.targets], ["base_a", "base_b", "top_a"])
        self.assertEqual(plan.targets[1]["xy"], [0.18, 0.042])
        self.assertAlmostEqual(plan.targets[2]["z"], 0.14)

    def test_normalizes_three_block_pyramid_top_to_bottom_midpoint(self):
        spec = {
            "name": "three_block_pyramid",
            "source_slot": "R",
            "targets": [
                {"label": "bottom_left", "layer": 0, "row": 0, "col": 0, "any_color": True, "placement_order": 1},
                {"label": "bottom_right", "layer": 0, "row": 0, "col": 1, "any_color": True, "placement_order": 2},
                {"label": "top", "layer": 1, "row": 0, "col": 0, "any_color": True, "placement_order": 3},
            ],
        }
        plan = validate_safe_structure_spec(spec, grid=GRID)
        self.assertEqual(plan.targets[0]["xy"], [0.18, 0.0])
        self.assertAlmostEqual(plan.targets[1]["xy"][0], 0.23)
        self.assertAlmostEqual(plan.targets[1]["xy"][1], 0.0)
        self.assertEqual(plan.targets[2]["xy"], [0.205, 0.0])

    def test_normalizes_y_direction_three_block_pyramid_to_safe_dense_spacing(self):
        spec = {
            "name": "y_pyramid",
            "source_slot": "R",
            "targets": [
                {"label": "bottom_near", "layer": 0, "row": 0, "col": 0, "any_color": True, "placement_order": 1},
                {"label": "bottom_far", "layer": 0, "row": 1, "col": 0, "any_color": True, "placement_order": 2},
                {"label": "top", "layer": 1, "row": 0, "col": 0, "any_color": True, "placement_order": 3},
            ],
        }
        plan = validate_safe_structure_spec(spec, grid=GRID)
        self.assertEqual(plan.targets[0]["xy"], [0.18, 0.0])
        self.assertEqual(plan.targets[1]["xy"], [0.18, 0.042])
        self.assertEqual(plan.targets[2]["xy"], [0.18, 0.021])

    def test_rejects_free_structure_with_more_than_ten_blocks(self):
        spec = {
            "targets": [
                {"label": str(index), "layer": 0, "row": index, "col": 0, "any_color": True, "placement_order": index + 1}
                for index in range(11)
            ]
        }
        with self.assertRaisesRegex(ValueError, "at most 10"):
            validate_safe_structure_spec(spec, grid=GRID)

    def test_rejects_free_structure_floating_target(self):
        spec = {
            "targets": [
                {"label": "floating", "layer": 1, "row": 0, "col": 0, "any_color": True, "placement_order": 1}
            ]
        }
        with self.assertRaisesRegex(ValueError, "Floating"):
            validate_safe_structure_spec(spec, grid=GRID)

    def test_rejects_free_structure_duplicate_target(self):
        spec = {
            "targets": [
                {"label": "a", "layer": 0, "row": 0, "col": 0, "any_color": True, "placement_order": 1},
                {"label": "b", "layer": 0, "row": 0, "col": 0, "any_color": True, "placement_order": 2},
            ]
        }
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_safe_structure_spec(spec, grid=GRID)

    def test_rejects_free_structure_unsupported_color(self):
        spec = {
            "targets": [
                {"label": "a", "layer": 0, "row": 0, "col": 0, "required_color": "purple", "any_color": False, "placement_order": 1}
            ]
        }
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            validate_safe_structure_spec(spec, grid=GRID)


if __name__ == "__main__":
    unittest.main()
