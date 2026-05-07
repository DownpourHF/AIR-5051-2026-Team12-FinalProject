from __future__ import annotations

from typing import Dict, Optional

from .errors import ValidationError
from .schemas import StructureSpec


def validate_structure(
    spec: StructureSpec,
    workspace_limits: Dict[str, int],
    available_block_count: Optional[int] = None,
) -> None:
    if not spec.blocks:
        raise ValidationError("Structure must contain at least one target block.")

    if available_block_count is not None and len(spec.blocks) > available_block_count:
        raise ValidationError(
            "Requested structure needs %d blocks but only %d are available."
            % (len(spec.blocks), available_block_count)
        )

    occupied = {(block.layer, block.row, block.col): block for block in spec.blocks}

    for block in spec.blocks:
        if block.layer < 0 or block.row < 0 or block.col < 0:
            raise ValidationError("Negative grid coordinates are not allowed.")
        if block.layer >= workspace_limits["max_layers"]:
            raise ValidationError("Structure exceeds maximum layer limit.")
        if block.row >= workspace_limits["max_rows"]:
            raise ValidationError("Structure exceeds maximum row limit.")
        if block.col >= workspace_limits["max_cols"]:
            raise ValidationError("Structure exceeds maximum column limit.")
        if block.layer > 0 and (block.layer - 1, block.row, block.col) not in occupied:
            raise ValidationError(
                "Floating block detected at layer=%d row=%d col=%d."
                % (block.layer, block.row, block.col)
            )

