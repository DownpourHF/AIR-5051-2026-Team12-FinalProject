import tempfile
import unittest
from pathlib import Path

from sagittarius_language_control_remote.schemas import BlockObservation
from sagittarius_language_control_remote.vision_pipeline import (
    deduplicate_config,
    deduplicate_detections,
    load_runtime_vision_config,
)


def _vision_config():
    return {
        "LinearRegression": {"k1": -0.001, "b1": 0.3, "k2": -0.001, "b2": 0.1},
        "green": {"hmin": 73, "hmax": 256, "smin": 68, "smax": 200, "vmin": 0, "vmax": 255},
        "blue": {"hmin": 126, "hmax": 265, "smin": 43, "smax": 159, "vmin": 0, "vmax": 255},
        "red": {"hmin": 0, "hmax": 24, "smin": 77, "smax": 255, "vmin": 0, "vmax": 255},
    }


def _detection(block_id, color, image_xy, mean_hsv, confidence=0.8, area=3000.0):
    return {
        "block": BlockObservation(block_id, color, list(image_xy), [0.0, 0.0], confidence),
        "bbox": [[0, 0], [1, 0], [1, 1], [0, 1]],
        "image_xy": list(image_xy),
        "world_xy": [0.0, 0.0],
        "confidence": confidence,
        "area": area,
        "mean_hsv": list(mean_hsv),
    }


class VisionPipelineDeduplicationTests(unittest.TestCase):
    def test_defaults_enable_deduplication(self):
        config = deduplicate_config({})
        self.assertTrue(config["enabled"])
        self.assertEqual(config["center_distance_px"], 22.0)

    def test_merges_near_blue_green_duplicate_as_blue(self):
        detections = [
            _detection("blue-100-100", "blue", [100, 100], [105, 100, 120], confidence=0.80),
            _detection("green-108-105", "green", [108, 105], [105, 100, 120], confidence=0.95),
        ]
        result = deduplicate_detections(detections, _vision_config())
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["block"].color, "blue")
        self.assertEqual(result[0]["deduplicate"]["status"], "merged_duplicate")
        self.assertIn("blue/green -> blue", result[0]["deduplicate"]["reason"])

    def test_far_candidates_are_not_merged(self):
        detections = [
            _detection("blue-100-100", "blue", [100, 100], [105, 100, 120]),
            _detection("green-150-100", "green", [150, 100], [82, 120, 120]),
        ]
        result = deduplicate_detections(detections, _vision_config())
        self.assertEqual(len(result), 2)
        self.assertEqual({item["block"].color for item in result}, {"blue", "green"})

    def test_runtime_vision_config_merges_deduplicate_options(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "vision.yaml"
            path.write_text("blue: {hmin: 126, hmax: 265, smin: 43, smax: 159, vmin: 0, vmax: 255}\n", encoding="utf-8")
            config = {
                "vision": {
                    "vision_config_path": str(path),
                    "deduplicate": {"center_distance_px": 18, "enabled": True},
                }
            }
            vision_config = load_runtime_vision_config(config)
            self.assertEqual(vision_config["deduplicate"]["center_distance_px"], 18)
            self.assertTrue(vision_config["deduplicate"]["enabled"])


if __name__ == "__main__":
    unittest.main()
