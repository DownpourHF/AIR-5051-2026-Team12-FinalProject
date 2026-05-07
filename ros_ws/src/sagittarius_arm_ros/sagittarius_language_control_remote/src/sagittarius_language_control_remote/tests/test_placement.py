import unittest

from sagittarius_language_control_remote.placement import resolved_pick_contact_z, resolved_place_contact_offset_z, target_cell_to_world
from sagittarius_language_control_remote.settings import load_config


class PlacementTests(unittest.TestCase):
    def test_legacy_motion_fields_are_normalized(self):
        config = load_config()
        self.assertEqual(resolved_pick_contact_z(config), config["motion"]["pick_z"])
        expected_offset = config["motion"]["place_z"] - config["grid"]["origin_world"][2]
        self.assertAlmostEqual(resolved_place_contact_offset_z(config), expected_offset, places=6)

    def test_target_cell_world_applies_contact_offset(self):
        config = load_config()
        config["motion"]["place_contact_offset_z"] = 0.015
        world = target_cell_to_world(
            config,
            {"target_id": "target-1", "layer": 2, "row": 1, "col": 3},
        )
        self.assertAlmostEqual(world["z"], 0.02 + 2 * 0.04 + 0.015, places=6)


if __name__ == "__main__":
    unittest.main()
