from __future__ import annotations

from typing import Dict

from .schemas import BlockTarget, GridSpec


def target_to_world(grid: GridSpec, block: BlockTarget, contact_offset_z: float = 0.0) -> Dict[str, float]:
    x = grid.origin_world[0] + (block.col * grid.cell_size)
    y = grid.origin_world[1] + (block.row * grid.cell_size)
    z = grid.origin_world[2] + (block.layer * grid.layer_height) + contact_offset_z
    return {"x": x, "y": y, "z": z}

