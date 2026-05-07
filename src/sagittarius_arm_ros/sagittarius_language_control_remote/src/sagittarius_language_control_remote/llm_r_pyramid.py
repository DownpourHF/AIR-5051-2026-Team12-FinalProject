"""Validation utilities for LLM-generated block construction plans.

The planner accepts flexible JSON-like output from an LLM, but the real robot
needs a strict, bounded representation.  This module checks colors, placement
order, source slot, grid coordinates, and support constraints before any plan
is passed to the motion executor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence


SUPPORTED_COLORS = {"red", "green", "blue"}
MAX_SAFE_STRUCTURE_BLOCKS = 10


@dataclass
class SafePyramidPlan:
    name: str
    source_slot: str
    targets: List[Dict[str, object]]

    def to_dict(self) -> Dict[str, object]:
        return {"name": self.name, "source_slot": self.source_slot, "targets": list(self.targets)}


@dataclass
class SafeStructurePlan:
    name: str
    source_slot: str
    targets: List[Dict[str, object]]

    def to_dict(self) -> Dict[str, object]:
        return {"name": self.name, "source_slot": self.source_slot, "targets": list(self.targets)}


def _sorted_blocks(spec: Mapping[str, object]) -> List[Mapping[str, object]]:
    blocks = spec.get("blocks")
    if not isinstance(blocks, list):
        raise ValueError("LLM plan must contain a blocks list")
    return sorted(blocks, key=lambda item: int(item.get("placement_order", 0)))


def validate_three_block_pyramid_spec(spec: Mapping[str, object]) -> SafePyramidPlan:
    blocks = _sorted_blocks(spec)
    if len(blocks) != 3:
        raise ValueError("Expected exactly 3 blocks for the safe R-slot pyramid, got %d" % len(blocks))

    layer_counts = {}
    for block in blocks:
        layer = int(block.get("layer", -1))
        layer_counts[layer] = layer_counts.get(layer, 0) + 1
        if layer not in (0, 1):
            raise ValueError("Only layers 0 and 1 are allowed for the safe R-slot pyramid")
        if not bool(block.get("any_color", False)) and block.get("required_color") not in (None, "red", "green", "blue"):
            raise ValueError("Unsupported required_color in LLM plan")

    if layer_counts.get(0) != 2 or layer_counts.get(1) != 1:
        raise ValueError("Expected 2 bottom blocks on layer 0 and 1 top block on layer 1")

    for index, block in enumerate(blocks):
        layer = int(block.get("layer", -1))
        if index < 2 and layer != 0:
            raise ValueError("Safe placement order must place the two bottom blocks before the top block")
        if index == 2 and layer != 1:
            raise ValueError("Safe placement order must place the top block last")

    return SafePyramidPlan(
        name=str(spec.get("name") or "safe_r_slot_three_block_pyramid"),
        source_slot="R",
        targets=[
            {"label": "bottom_left", "xy": [0.18, 0.0], "z": 0.10, "layer": 0},
            {"label": "bottom_right", "xy": [0.23, 0.0], "z": 0.10, "layer": 0},
            {"label": "top_center", "xy": [0.205, 0.0], "z": 0.14, "layer": 1},
        ],
    )


def _targets_from_spec(spec: Mapping[str, object]) -> List[Mapping[str, object]]:
    targets = spec.get("targets")
    if targets is None:
        targets = spec.get("blocks")
    if not isinstance(targets, list):
        raise ValueError("LLM plan must contain a targets list")
    return sorted(targets, key=lambda item: int(item.get("placement_order", 0)))


def _validate_target_color(target: Mapping[str, object]) -> None:
    required_color = target.get("required_color")
    if required_color not in (None, "") and str(required_color) not in SUPPORTED_COLORS:
        raise ValueError("Unsupported required_color in LLM plan: %s" % required_color)


def _target_label(target: Mapping[str, object], index: int) -> str:
    return str(target.get("label") or target.get("target_id") or "target_%02d" % index)


def validate_safe_structure_spec(
    spec: Mapping[str, object],
    *,
    grid: Mapping[str, object],
    max_blocks: int = MAX_SAFE_STRUCTURE_BLOCKS,
) -> SafeStructurePlan:
    """Convert an LLM structure specification into a safe executable plan.

    Safety checks here are intentionally geometry-level rather than language
    level: source slot must be R, colors must be supported, targets must be
    unique, and upper-layer blocks must have support below them.
    """
    targets = _targets_from_spec(spec)
    if not targets:
        raise ValueError("LLM plan must contain at least one target")
    if len(targets) > int(max_blocks):
        raise ValueError("Expected at most %d blocks for the safe R-slot executor, got %d" % (max_blocks, len(targets)))

    source_slot = str(spec.get("source_slot") or "R")
    if source_slot != "R":
        raise ValueError("Only source_slot=R is supported by the safe executor")

    origin = grid["origin_world"]
    origin_x = float(origin[0])
    origin_y = float(origin[1])
    bottom_z = float(spec.get("bottom_place_z", 0.10))
    cell_size = float(spec.get("cell_size", grid["cell_size"]))
    layer_height = float(spec.get("layer_height", grid["layer_height"]))

    pyramid_top_xy = None
    pyramid_bottom_xy_by_label = {}
    if len(targets) == 3:
        bottom_targets = [target for target in targets if int(target.get("layer", -1)) == 0]
        upper_targets = [target for target in targets if int(target.get("layer", -1)) == 1]
        if len(bottom_targets) == 2 and len(upper_targets) == 1:
            bottom_cells = sorted((int(target.get("row", -1)), int(target.get("col", -1))) for target in bottom_targets)
            same_row = bottom_cells[0][0] == bottom_cells[1][0]
            adjacent_cols = abs(bottom_cells[0][1] - bottom_cells[1][1]) == 1
            if same_row and adjacent_cols:
                pyramid_bottom_xy_by_label = {
                    _target_label(bottom_targets[0], 1): [origin_x, origin_y],
                    _target_label(bottom_targets[1], 2): [origin_x + cell_size, origin_y],
                }
                pyramid_top_xy = (origin_x + cell_size / 2.0, origin_y)
            same_col = bottom_cells[0][1] == bottom_cells[1][1]
            adjacent_rows = abs(bottom_cells[0][0] - bottom_cells[1][0]) == 1
            if same_col and adjacent_rows:
                y_step = min(cell_size, 0.042)
                pyramid_bottom_xy_by_label = {
                    _target_label(bottom_targets[0], 1): [origin_x, origin_y],
                    _target_label(bottom_targets[1], 2): [origin_x, origin_y + y_step],
                }
                pyramid_top_xy = (origin_x, origin_y + y_step / 2.0)

    occupied = set()
    safe_targets: List[Dict[str, object]] = []
    for index, target in enumerate(targets, start=1):
        _validate_target_color(target)
        layer = int(target.get("layer", -1))
        row = int(target.get("row", -1))
        col = int(target.get("col", -1))
        if layer < 0 or row < 0 or col < 0:
            raise ValueError("layer, row, and col must be non-negative")
        key = (layer, row, col)
        if key in occupied:
            raise ValueError("Duplicate target cell layer=%d row=%d col=%d" % key)
        if layer > 0 and pyramid_top_xy is None and (layer - 1, row, col) not in occupied:
            raise ValueError("Floating target is not allowed at layer=%d row=%d col=%d" % key)
        occupied.add(key)
        xy = [origin_x + col * cell_size, origin_y + row * cell_size]
        label = _target_label(target, index)
        if label in pyramid_bottom_xy_by_label:
            xy = pyramid_bottom_xy_by_label[label]
        if pyramid_top_xy is not None and layer == 1:
            xy = [pyramid_top_xy[0], pyramid_top_xy[1]]
        safe_targets.append(
            {
                "label": label,
                "xy": xy,
                "z": bottom_z + layer * layer_height,
                "layer": layer,
                "row": row,
                "col": col,
                "required_color": target.get("required_color"),
                "any_color": bool(target.get("any_color", True)),
                "placement_order": index,
            }
        )

    return SafeStructurePlan(
        name=str(spec.get("name") or "safe_r_slot_custom_structure"),
        source_slot=source_slot,
        targets=safe_targets,
    )
