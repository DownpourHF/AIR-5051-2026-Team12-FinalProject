import unittest

from sagittarius_language_control_remote.area_visual_servo import (
    clamp_delta,
    corrected_xy,
    estimate_pixel_jacobian,
    visual_pick_correction,
)


class AreaVisualServoTests(unittest.TestCase):
    def test_estimate_pixel_jacobian_from_two_safe_probes(self):
        jacobian = estimate_pixel_jacobian(
            base_image_xy=[320.0, 240.0],
            x_probe_image_xy=[300.0, 242.0],
            y_probe_image_xy=[322.0, 218.0],
            probe_step=0.01,
        )
        self.assertAlmostEqual(jacobian[0][0], -2000.0)
        self.assertAlmostEqual(jacobian[0][1], 200.0)
        self.assertAlmostEqual(jacobian[1][0], 200.0)
        self.assertAlmostEqual(jacobian[1][1], -2200.0)

    def test_visual_pick_correction_solves_world_delta_to_target_pixel(self):
        correction = visual_pick_correction(
            base_image_xy=[340.0, 260.0],
            x_probe_image_xy=[320.0, 260.0],
            y_probe_image_xy=[340.0, 240.0],
            target_image_xy=[320.0, 240.0],
            probe_step=0.01,
            max_correction=0.03,
        )
        self.assertAlmostEqual(correction["delta_xy"][0], 0.01)
        self.assertAlmostEqual(correction["delta_xy"][1], 0.01)
        self.assertFalse(correction["clamped"])
        pick_x, pick_y = corrected_xy([0.05, -0.15], correction["delta_xy"])
        self.assertAlmostEqual(pick_x, 0.06)
        self.assertAlmostEqual(pick_y, -0.14)

    def test_correction_is_clamped_for_safety(self):
        delta, clamped = clamp_delta([0.06, 0.08], 0.02)
        self.assertTrue(clamped)
        self.assertAlmostEqual((delta[0] ** 2 + delta[1] ** 2) ** 0.5, 0.02)


if __name__ == "__main__":
    unittest.main()
