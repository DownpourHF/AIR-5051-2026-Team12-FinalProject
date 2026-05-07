from __future__ import annotations

from typing import Any, Dict

from .mapping import target_to_world
from .schemas import BlockTarget, GridSpec


def resolved_pick_contact_z(config: Dict[str, Any]) -> float:
    return float(config["motion"]["pick_contact_z"])


def resolved_place_contact_offset_z(config: Dict[str, Any]) -> float:
    return float(config["motion"]["place_contact_offset_z"])


def grid_spec_from_config(config: Dict[str, Any]) -> GridSpec:
    return GridSpec(
        origin_world=list(config["grid"]["origin_world"]),
        cell_size=float(config["grid"]["cell_size"]),
        layer_height=float(config["grid"]["layer_height"]),
    )


def target_cell_to_world(config: Dict[str, Any], target_cell: Dict[str, Any]) -> Dict[str, float]:
    grid = grid_spec_from_config(config)
    block = BlockTarget(
        target_id=target_cell["target_id"],
        layer=int(target_cell["layer"]),
        row=int(target_cell["row"]),
        col=int(target_cell["col"]),
        any_color=True,
    )
    return target_to_world(grid, block, contact_offset_z=resolved_place_contact_offset_z(config))

