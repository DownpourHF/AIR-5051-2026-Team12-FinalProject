from __future__ import annotations

import sys
from typing import List, Optional, Sequence


def is_ros_special_arg(argument: str) -> bool:
    return argument.startswith("__") and ":=" in argument


def strip_ros_special_args(argv: Optional[Sequence[str]] = None) -> List[str]:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    return [argument for argument in raw_args if not is_ros_special_arg(argument)]
