from __future__ import annotations

from typing import Dict, Iterable

from .schemas import ExecutionState


def build_execution_state(pending_targets: Iterable[str]) -> ExecutionState:
    return ExecutionState(phase="idle", pending_targets=list(pending_targets))


def set_error(state: ExecutionState, code: str, message: str) -> None:
    state.last_error = {"code": code, "message": message}


def clear_error(state: ExecutionState) -> None:
    state.last_error = None


def record_observation(state: ExecutionState, observation: Dict[str, object]) -> None:
    state.last_observation = dict(observation)

