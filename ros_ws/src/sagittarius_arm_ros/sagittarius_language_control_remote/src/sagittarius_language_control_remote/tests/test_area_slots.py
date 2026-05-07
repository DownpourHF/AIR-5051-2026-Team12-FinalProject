import unittest

from sagittarius_language_control_remote.area_slot_report import collect_area_slot_report, format_area_slot_report
from sagittarius_language_control_remote.area_slots import (
    configured_area_slot_map,
    fixed_slot_block_ref,
    missing_area_slot_names,
    source_zone_recommendation,
)
from sagittarius_language_control_remote.settings import load_config


class AreaSlotTests(unittest.TestCase):
    def test_defaults_include_physical_l_r_and_legacy_a_b_tmp_slots(self):
        config = load_config()
        slots = configured_area_slot_map(config)
        self.assertIn("L", slots)
        self.assertIn("R", slots)
        self.assertIn("A", slots)
        self.assertIn("B", slots)
        self.assertIn("tmp", slots)
        self.assertAlmostEqual(slots["R"]["pos_x"], 0.05)
        self.assertAlmostEqual(slots["R"]["pos_y"], 0.15)
        self.assertAlmostEqual(slots["L"]["pos_x"], 0.05)
        self.assertAlmostEqual(slots["L"]["pos_y"], -0.15)
        self.assertAlmostEqual(slots["A"]["pos_x"], 0.05)
        self.assertAlmostEqual(slots["A"]["pos_y"], 0.15)
        self.assertAlmostEqual(slots["A"]["pick_z"], 0.09)
        self.assertAlmostEqual(slots["tmp"]["place_z"], 0.10)

    def test_fixed_slot_block_ref_has_direct_pick_shape(self):
        config = load_config()
        block_ref = fixed_slot_block_ref(config, "A", "red")
        self.assertEqual(block_ref["source"], "fixed_slot")
        self.assertEqual(block_ref["slot_name"], "A")
        self.assertEqual(block_ref["color"], "red")
        self.assertEqual(block_ref["world_xy"], [0.05, 0.15])
        self.assertEqual(block_ref["pick_z"], 0.09)

    def test_slot_visual_target_image_xy_is_loaded_when_configured(self):
        config = load_config()
        config["area_slots"]["slots"]["R"]["visual_target_image_xy"] = [250, 310]
        slots = configured_area_slot_map(config)
        self.assertEqual(slots["R"]["visual_target_image_xy"], [250.0, 310.0])

    def test_missing_slots_are_reported_explicitly(self):
        config = load_config()
        config["area_slots"]["source_slots"] = ["A", "C", "D"]
        self.assertEqual(missing_area_slot_names(config, "source_slots"), ["C", "D"])

    def test_report_contains_recommended_bounds(self):
        config = load_config()
        report = collect_area_slot_report(config, margin=0.01)
        self.assertEqual(report["missing_source_slots"], [])
        self.assertIsNotNone(report["recommended_source_zone"])
        self.assertIsNotNone(report["recommended_build_zone"])
        formatted = format_area_slot_report(report)
        self.assertIn("physical L area", formatted)
        self.assertIn("physical R area", formatted)
        self.assertIn("recommended_source_zone", formatted)

    def test_source_zone_recommendation_uses_source_slots_only(self):
        config = load_config()
        bounds = source_zone_recommendation(config, margin=0.0)
        self.assertEqual(bounds["x_min"], 0.05)
        self.assertEqual(bounds["x_max"], 0.05)
        self.assertEqual(bounds["y_min"], -0.15)
        self.assertEqual(bounds["y_max"], 0.15)


if __name__ == "__main__":
    unittest.main()
