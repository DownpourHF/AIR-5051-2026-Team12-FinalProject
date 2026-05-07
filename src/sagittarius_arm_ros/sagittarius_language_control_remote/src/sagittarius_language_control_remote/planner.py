from __future__ import annotations

import re
from typing import Iterable, List, Optional

from .errors import UnsupportedStructureError
from .schemas import BlockTarget, GridSpec, StructureSpec


COLOR_ALIASES = {
    "red": "red",
    "blue": "blue",
    "green": "green",
    "hong": "red",
    "lan": "blue",
    "lv": "green",
    "\u7ea2": "red",
    "\u7ea2\u8272": "red",
    "\u84dd": "blue",
    "\u84dd\u8272": "blue",
    "\u7eff": "green",
    "\u7eff\u8272": "green",
}


def _extract_color(text: str) -> Optional[str]:
    lowered = text.lower()
    for alias, canonical in COLOR_ALIASES.items():
        if alias in lowered:
            return canonical
    return None


def _extract_first_int(text: str) -> Optional[int]:
    match = re.search(r"(\d+)", text)
    return int(match.group(1)) if match else None


def _assign_order(blocks: Iterable[BlockTarget]) -> List[BlockTarget]:
    ordered = sorted(
        blocks,
        key=lambda block: (
            block.layer,
            abs(block.col),
            abs(block.row),
            block.row,
            block.col,
        ),
    )
    for index, block in enumerate(ordered, start=1):
        block.placement_order = index
    return ordered


def _default_grid(config: dict) -> GridSpec:
    grid = config["grid"]
    return GridSpec(
        origin_world=list(grid["origin_world"]),
        cell_size=float(grid["cell_size"]),
        layer_height=float(grid["layer_height"]),
    )


def _make_line(count: int, color: Optional[str]) -> List[BlockTarget]:
    return [
        BlockTarget(
            target_id="line-%d" % (index + 1),
            layer=0,
            row=0,
            col=index,
            required_color=color,
            any_color=color is None,
        )
        for index in range(count)
    ]


def _make_rectangle(rows: int, cols: int, color: Optional[str]) -> List[BlockTarget]:
    blocks: List[BlockTarget] = []
    count = 1
    for row in range(rows):
        for col in range(cols):
            blocks.append(
                BlockTarget(
                    target_id="rect-%d" % count,
                    layer=0,
                    row=row,
                    col=col,
                    required_color=color,
                    any_color=color is None,
                )
            )
            count += 1
    return blocks


def _make_pyramid(levels: int, color: Optional[str]) -> List[BlockTarget]:
    blocks: List[BlockTarget] = []
    count = 1
    for level in range(levels):
        width = levels - level
        for col in range(width):
            blocks.append(
                BlockTarget(
                    target_id="pyramid-%d" % count,
                    layer=level,
                    row=0,
                    col=col,
                    required_color=color,
                    any_color=color is None,
                )
            )
            count += 1
    return blocks


def compile_structure_text(text: str, config: dict) -> StructureSpec:
    lowered = text.strip().lower()
    color = _extract_color(text)
    grid = _default_grid(config)

    match = re.search(r"(\d+)\s*[xX*\u4e58]\s*(\d+)", text)
    if match:
        rows = int(match.group(1))
        cols = int(match.group(2))
        blocks = _assign_order(_make_rectangle(rows, cols, color))
        return StructureSpec(name="rectangle-%dx%d" % (rows, cols), grid=grid, blocks=blocks)

    if "\u65b9\u9635" in text:
        size = _extract_first_int(text)
        if not size:
            raise UnsupportedStructureError("Square matrix descriptions require an explicit size.")
        blocks = _assign_order(_make_rectangle(size, size, color))
        return StructureSpec(name="square-%dx%d" % (size, size), grid=grid, blocks=blocks)

    if "line" in lowered or "\u76f4\u7ebf" in text or "\u4e00\u6761\u7ebf" in text or "\u4e00\u884c" in text:
        count = _extract_first_int(text) or 3
        blocks = _assign_order(_make_line(count, color))
        return StructureSpec(name="line-%d" % count, grid=grid, blocks=blocks)

    if "pyramid" in lowered or "\u91d1\u5b57\u5854" in text:
        levels = _extract_first_int(text)
        if levels is None:
            levels = 2
        if levels < 1:
            raise UnsupportedStructureError("Pyramid levels must be at least 1.")
        total_blocks = levels * (levels + 1) // 2
        blocks = _assign_order(_make_pyramid(levels, color))
        return StructureSpec(
            name="pyramid-%d-levels-%d-blocks" % (levels, total_blocks),
            grid=grid,
            blocks=blocks,
        )

    if "tower" in lowered or "\u7ad6\u5854" in text or "\u5854" in text:
        count = _extract_first_int(text) or 3
        blocks = _assign_order(
            [
                BlockTarget(
                    target_id="tower-%d" % (index + 1),
                    layer=index,
                    row=0,
                    col=0,
                    required_color=color,
                    any_color=color is None,
                )
                for index in range(count)
            ]
        )
        return StructureSpec(name="tower-%d" % count, grid=grid, blocks=blocks)

    raise UnsupportedStructureError(
        "Unsupported structure description. v1 supports lines, rectangles, squares, pyramids, and towers."
    )


def compile_structure_with_fallback(text: str, config: dict, llm_json: Optional[dict] = None) -> StructureSpec:
    if llm_json:
        return StructureSpec.from_dict(llm_json)
    return compile_structure_text(text, config)
