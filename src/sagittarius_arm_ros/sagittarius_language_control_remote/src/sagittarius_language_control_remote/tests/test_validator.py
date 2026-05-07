import unittest

from sagittarius_language_control_remote.schemas import BlockTarget, GridSpec, StructureSpec
from sagittarius_language_control_remote.validator import validate_structure
from sagittarius_language_control_remote.errors import ValidationError
from sagittarius_language_control_remote.settings import load_config


class ValidatorTests(unittest.TestCase):
    def setUp(self):
        config = load_config()
        self.workspace = config["workspace"]
        self.grid = GridSpec(origin_world=[0.0, 0.0, 0.0], cell_size=0.05, layer_height=0.04)

    def test_rejects_floating_block(self):
        spec = StructureSpec(
            name="invalid",
            grid=self.grid,
            blocks=[
                BlockTarget(target_id="top", layer=1, row=0, col=0, any_color=True),
            ],
        )
        with self.assertRaises(ValidationError):
            validate_structure(spec, self.workspace, available_block_count=1)

    def test_rejects_out_of_bounds(self):
        spec = StructureSpec(
            name="bounds",
            grid=self.grid,
            blocks=[
                BlockTarget(target_id="base", layer=0, row=99, col=0, any_color=True),
            ],
        )
        with self.assertRaises(ValidationError):
            validate_structure(spec, self.workspace, available_block_count=1)

    def test_accepts_simple_tower(self):
        spec = StructureSpec(
            name="tower",
            grid=self.grid,
            blocks=[
                BlockTarget(target_id="b1", layer=0, row=0, col=0, any_color=True),
                BlockTarget(target_id="b2", layer=1, row=0, col=0, any_color=True),
            ],
        )
        validate_structure(spec, self.workspace, available_block_count=3)


if __name__ == "__main__":
    unittest.main()

