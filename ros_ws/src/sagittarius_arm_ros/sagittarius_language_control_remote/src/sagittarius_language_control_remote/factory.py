from __future__ import annotations

from .backends import MockRobotBackend, RosRobotBackend
from .state import build_execution_state


def build_backend(config: dict):
    state = build_execution_state([])
    mode = config["backend_mode"].lower()
    if mode == "ros":
        return RosRobotBackend(config, state)
    return MockRobotBackend(config, state)

