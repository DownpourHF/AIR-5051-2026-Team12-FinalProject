import unittest

from sagittarius_language_control_remote.r_slot_pyramid import (
    calibrated_candidates,
    calibration_sample_bounds,
    effective_vertical_grasp_z_bias,
    place_release_z,
    plane_2x2_targets,
    pyramid_3_4_2_1_targets,
    pyramid_targets,
    select_next_candidate,
    vertical_pick_z,
)


class FakeBlock:
    def __init__(self, block_id, color):
        self.block_id = block_id
        self.color = color


class RSlotPyramidTests(unittest.TestCase):
    def test_pyramid_targets_are_two_bottom_and_one_top(self):
        targets = pyramid_targets(origin_x=0.18, origin_y=0.0, cell_size=0.05, bottom_z=0.10, layer_height=0.04)
        self.assertEqual([target["label"] for target in targets], ["bottom_left", "bottom_right", "top_center"])
        self.assertEqual(targets[0]["xy"], (0.18, 0.0))
        self.assertAlmostEqual(targets[1]["xy"][0], 0.23)
        self.assertAlmostEqual(targets[1]["xy"][1], 0.0)
        self.assertAlmostEqual(targets[2]["xy"][0], 0.205)
        self.assertAlmostEqual(targets[2]["xy"][1], 0.0)
        self.assertAlmostEqual(targets[2]["z"], 0.14)

    def test_plane_2x2_targets_are_four_dense_bottom_cells(self):
        targets = plane_2x2_targets(origin_x=0.18, origin_y=0.0, cell_size=0.05, place_z=0.10)
        self.assertEqual([target["label"] for target in targets], ["row0_col0", "row1_col0", "row0_col1", "row1_col1"])
        for actual, expected in zip([target["xy"] for target in targets], [(0.18, 0.0), (0.18, 0.05), (0.23, 0.0), (0.23, 0.05)]):
            self.assertAlmostEqual(actual[0], expected[0])
            self.assertAlmostEqual(actual[1], expected[1])
        self.assertEqual([target["layer"] for target in targets], [0, 0, 0, 0])
        self.assertEqual([target["z"] for target in targets], [0.10, 0.10, 0.10, 0.10])

    def test_three_level_pyramid_targets_are_bottom_four_middle_two_top_one(self):
        targets = pyramid_3_4_2_1_targets(
            origin_x=0.18,
            origin_y=0.0,
            cell_size=0.05,
            bottom_z=0.10,
            layer_height=0.04,
        )
        self.assertEqual(
            [target["label"] for target in targets],
            [
                "bottom_row0_col0",
                "bottom_row1_col0",
                "bottom_row0_col1",
                "bottom_row1_col1",
                "middle_row0_center",
                "middle_row1_center",
                "top_center",
            ],
        )
        expected = [
            ((0.18, 0.0), 0.10, 0),
            ((0.18, 0.05), 0.10, 0),
            ((0.23, 0.0), 0.10, 0),
            ((0.23, 0.05), 0.10, 0),
            ((0.205, 0.0), 0.14, 1),
            ((0.205, 0.05), 0.14, 1),
            ((0.205, 0.025), 0.18, 2),
        ]
        for target, (xy, z, layer) in zip(targets, expected):
            self.assertAlmostEqual(target["xy"][0], xy[0])
            self.assertAlmostEqual(target["xy"][1], xy[1])
            self.assertAlmostEqual(target["z"], z)
            self.assertEqual(target["layer"], layer)

    def test_calibration_sample_bounds_include_margin(self):
        slot = {
            "visual_calibration": {
                "samples": [
                    {"world_xy": [0.05, 0.15]},
                    {"world_xy": [0.07, 0.15]},
                    {"world_xy": [0.05, 0.17]},
                ]
            }
        }
        self.assertEqual(calibration_sample_bounds(slot, margin=0.01), (0.04, 0.08, 0.13999999999999999, 0.18000000000000002))

    def test_candidates_are_calibrated_filtered_and_sorted(self):
        affine = ((0.001, 0.0, 0.0), (0.0, 0.001, 0.0))
        detections = [
            {"block": FakeBlock("red-1", "red"), "image_xy": [60, 160], "confidence": 0.60},
            {"block": FakeBlock("green-1", "green"), "image_xy": [50, 150], "confidence": 0.90},
            {"block": FakeBlock("blue-out", "blue"), "image_xy": [200, 200], "confidence": 0.99},
        ]
        candidates = calibrated_candidates(detections, affine, bounds=(0.04, 0.08, 0.14, 0.18))
        self.assertEqual([candidate["block_id"] for candidate in candidates], ["green-1", "red-1"])
        self.assertEqual(candidates[0]["calibrated_xy"], (0.05, 0.15))

    def test_select_next_candidate_rejects_near_used(self):
        candidates = [
            {"block_id": "near", "calibrated_xy": [0.051, 0.151], "confidence": 0.9},
            {"block_id": "far", "calibrated_xy": [0.075, 0.170], "confidence": 0.8},
        ]
        selected = select_next_candidate(candidates, used_xy=[[0.05, 0.15]], min_distance=0.01)
        self.assertEqual(selected["block_id"], "far")

    def test_center_grasp_keeps_pick_z_unchanged(self):
        self.assertAlmostEqual(vertical_pick_z(0.09, grasp_profile="center"), 0.09)

    def test_high_side_grasp_uses_default_bias(self):
        self.assertAlmostEqual(vertical_pick_z(0.09, grasp_profile="high_side"), 0.10)
        self.assertAlmostEqual(effective_vertical_grasp_z_bias(grasp_profile="high_side"), 0.010)

    def test_vertical_grasp_bias_above_safety_limit_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "exceeds safe max"):
            vertical_pick_z(0.09, grasp_profile="center", vertical_grasp_z_bias=0.03)

    def test_place_release_bias_only_affects_upper_layers(self):
        bottom = {"label": "bottom", "xy": (0.18, 0.0), "z": 0.10, "layer": 0}
        top = {"label": "top", "xy": (0.205, 0.0), "z": 0.14, "layer": 1}
        self.assertAlmostEqual(place_release_z(bottom, place_release_z_bias=0.006), 0.10)
        self.assertAlmostEqual(place_release_z(top, place_release_z_bias=0.006), 0.146)

    def test_place_release_bias_can_apply_to_all_layers_for_dense_planar_insert(self):
        bottom = {"label": "bottom", "xy": (0.18, 0.0), "z": 0.10, "layer": 0}
        self.assertAlmostEqual(place_release_z(bottom, place_release_z_bias=0.006, scope="all"), 0.106)

    def test_place_release_bias_rejects_unknown_scope(self):
        target = {"label": "bottom", "xy": (0.18, 0.0), "z": 0.10, "layer": 0}
        with self.assertRaisesRegex(ValueError, "unsupported"):
            place_release_z(target, place_release_z_bias=0.006, scope="sideways")


if __name__ == "__main__":
    unittest.main()
