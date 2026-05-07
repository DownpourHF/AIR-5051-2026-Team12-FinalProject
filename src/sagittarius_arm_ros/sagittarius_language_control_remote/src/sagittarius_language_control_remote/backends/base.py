from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from ..schemas import ExecutionState, StructureSpec, ToolEnvelope


class BaseRobotBackend(ABC):
    def __init__(self, config: Dict[str, Any], state: ExecutionState):
        self.config = config
        self.state = state

    @abstractmethod
    def get_status(self) -> ToolEnvelope:
        raise NotImplementedError

    @abstractmethod
    def move_named_pose(self, name: str) -> ToolEnvelope:
        raise NotImplementedError

    @abstractmethod
    def capture_frame(self) -> ToolEnvelope:
        raise NotImplementedError

    @abstractmethod
    def detect_blocks(self) -> ToolEnvelope:
        raise NotImplementedError

    @abstractmethod
    def inspect_structure(self, target_spec: StructureSpec) -> ToolEnvelope:
        raise NotImplementedError

    @abstractmethod
    def pick_block(self, block_ref: Dict[str, Any]) -> ToolEnvelope:
        raise NotImplementedError

    @abstractmethod
    def place_block(self, target_cell: Dict[str, Any]) -> ToolEnvelope:
        raise NotImplementedError

    @abstractmethod
    def abort(self) -> ToolEnvelope:
        raise NotImplementedError

    def close(self) -> None:
        return None

