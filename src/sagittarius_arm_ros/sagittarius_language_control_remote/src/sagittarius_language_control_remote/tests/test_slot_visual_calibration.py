import unittest

from sagittarius_language_control_remote.slot_visual_calibration import (
    affine_from_samples,
    affine_from_three_samples,
    apply_affine,
    calibration_config_fragment,
)


class SlotVisualCalibrationTests(unittest.TestCase):
    def test_affine_from_three_samples_maps_image_to_world(self):
        samples = [
            {"image_xy": [300, 250], "world_xy": [0.05, 0.15]},
            {"image_xy": [280, 250], "world_xy": [0.058, 0.15]},
            {"image_xy": [300, 230], "world_xy": [0.05, 0.158]},
        ]
        affine = affine_from_three_samples(samples)
        x, y = apply_affine(affine, [290, 240])
        self.assertAlmostEqual(x, 0.054)
        self.assertAlmostEqual(y, 0.154)

    def test_calibration_fragment_contains_affine_and_samples(self):
        samples = [
            {"image_xy": [300, 250], "world_xy": [0.05, 0.15]},
            {"image_xy": [280, 250], "world_xy": [0.058, 0.15]},
            {"image_xy": [300, 230], "world_xy": [0.05, 0.158]},
        ]
        fragment = calibration_config_fragment(samples)
        self.assertEqual(fragment["mode"], "image_to_world_affine")
        self.assertEqual(len(fragment["samples"]), 3)
        self.assertEqual(len(fragment["affine"]), 2)

    def test_affine_from_samples_accepts_more_than_three_samples(self):
        samples = [
            {"image_xy": [300, 250], "world_xy": [0.05, 0.15]},
            {"image_xy": [280, 250], "world_xy": [0.058, 0.15]},
            {"image_xy": [300, 230], "world_xy": [0.05, 0.158]},
            {"image_xy": [350, 210], "world_xy": [0.03, 0.166]},
        ]
        affine = affine_from_samples(samples)
        x, y = apply_affine(affine, [350, 210])
        self.assertAlmostEqual(x, 0.03, places=3)
        self.assertAlmostEqual(y, 0.166, places=3)

    def test_calibration_fragment_preserves_extra_samples(self):
        samples = [
            {"image_xy": [300, 250], "world_xy": [0.05, 0.15]},
            {"image_xy": [280, 250], "world_xy": [0.058, 0.15]},
            {"image_xy": [300, 230], "world_xy": [0.05, 0.158]},
            {"image_xy": [350, 210], "world_xy": [0.03, 0.166]},
        ]
        fragment = calibration_config_fragment(samples)
        self.assertEqual(len(fragment["samples"]), 4)


if __name__ == "__main__":
    unittest.main()
