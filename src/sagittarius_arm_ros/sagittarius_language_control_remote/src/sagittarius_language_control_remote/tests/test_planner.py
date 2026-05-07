import unittest

from sagittarius_language_control_remote.planner import compile_structure_text
from sagittarius_language_control_remote.settings import load_config


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()

    def test_compile_two_level_pyramid(self):
        spec = compile_structure_text("build a 2 level pyramid", self.config)
        self.assertEqual(spec.name, "pyramid-2-levels-3-blocks")
        self.assertEqual(len(spec.blocks), 3)
        self.assertEqual(spec.blocks[0].placement_order, 1)

    def test_compile_square_matrix(self):
        spec = compile_structure_text("build a 2x2 square matrix", self.config)
        self.assertEqual(len(spec.blocks), 4)
        coords = {(block.layer, block.row, block.col) for block in spec.blocks}
        self.assertIn((0, 1, 1), coords)

    def test_compile_line_with_color(self):
        spec = compile_structure_text("place 3 blue blocks in a line", self.config)
        self.assertEqual(len(spec.blocks), 3)
        self.assertTrue(all(block.required_color == "blue" for block in spec.blocks))


if __name__ == "__main__":
    unittest.main()
