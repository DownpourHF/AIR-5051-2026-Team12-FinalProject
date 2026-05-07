from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class GridSpec:
    origin_world: List[float]
    cell_size: float
    layer_height: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BlockTarget:
    target_id: str
    layer: int
    row: int
    col: int
    required_color: Optional[str] = None
    any_color: bool = False
    placement_order: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StructureSpec:
    name: str
    grid: GridSpec
    blocks: List[BlockTarget]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "grid": self.grid.to_dict(),
            "blocks": [block.to_dict() for block in self.blocks],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StructureSpec":
        grid = GridSpec(**data["grid"])
        blocks = [BlockTarget(**item) for item in data["blocks"]]
        return cls(name=data["name"], grid=grid, blocks=blocks)


@dataclass
class BlockObservation:
    block_id: str
    color: str
    image_xy: Optional[List[float]]
    world_xy: List[float]
    confidence: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class InspectionResult:
    is_complete: bool
    missing_blocks: List[str] = field(default_factory=list)
    misplaced_blocks: List[Dict[str, Any]] = field(default_factory=list)
    unsupported_observation: Optional[str] = None
    recommended_fix: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ExecutionState:
    phase: str = "idle"
    held_block: Optional[str] = None
    completed_targets: List[str] = field(default_factory=list)
    pending_targets: List[str] = field(default_factory=list)
    last_observation: Dict[str, Any] = field(default_factory=dict)
    last_error: Optional[Dict[str, Any]] = None
    busy: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ToolEnvelope:
    ok: bool
    state: Dict[str, Any]
    observation: Dict[str, Any]
    error_code: Optional[str] = None
    retryable: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

