from __future__ import annotations

from typing import Dict, List, Sequence

from .schemas import BlockObservation, InspectionResult, StructureSpec


def compare_structure_state(
    target_spec: StructureSpec,
    completed_targets: Sequence[str],
    placed_cells: Dict[str, Dict[str, int]],
) -> InspectionResult:
    expected_ids = {block.target_id for block in target_spec.blocks}
    missing = [block.target_id for block in target_spec.blocks if block.target_id not in completed_targets]

    misplaced: List[Dict[str, object]] = []
    for target_id, actual in placed_cells.items():
        target = next((block for block in target_spec.blocks if block.target_id == target_id), None)
        if target is None:
            misplaced.append({"target_id": target_id, "reason": "unknown_target", "actual": actual})
            continue
        if actual["layer"] != target.layer or actual["row"] != target.row or actual["col"] != target.col:
            misplaced.append(
                {
                    "target_id": target_id,
                    "reason": "wrong_cell",
                    "actual": actual,
                    "expected": {"layer": target.layer, "row": target.row, "col": target.col},
                }
            )

    recommended_fix = None
    if misplaced:
        recommended_fix = "remove_or_reposition_misplaced_block"
    elif missing:
        recommended_fix = "continue_build"

    return InspectionResult(
        is_complete=not missing and not misplaced and expected_ids == set(completed_targets),
        missing_blocks=missing,
        misplaced_blocks=misplaced,
        recommended_fix=recommended_fix,
    )


def summarize_detected_blocks(observations: Sequence[BlockObservation]) -> Dict[str, object]:
    colors: Dict[str, int] = {}
    for item in observations:
        colors[item.color] = colors.get(item.color, 0) + 1
    return {"count": len(observations), "colors": colors}

