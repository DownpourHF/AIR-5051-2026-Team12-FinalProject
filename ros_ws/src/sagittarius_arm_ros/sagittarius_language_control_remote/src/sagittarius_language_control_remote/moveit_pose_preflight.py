from __future__ import annotations

import glob
import os
import shutil
import stat
import subprocess
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence


@dataclass(frozen=True)
class PreflightCheck:
    name: str
    status: str
    message: str


PROCESS_PATTERNS = (
    "roslaunch",
    "move_group",
    "sdk_sagittarius_arm",
    "sgr_ctrl",
    "usb_cam",
    "rviz",
)


def check_status(ok: bool, message: str, *, warn: bool = False) -> PreflightCheck:
    status = "PASS" if ok else ("WARN" if warn else "FAIL")
    return PreflightCheck("", status, message)


def named(name: str, check: PreflightCheck) -> PreflightCheck:
    return PreflightCheck(name, check.status, check.message)


def command_exists(command: str) -> bool:
    return shutil.which(command) is not None


def check_commands(commands: Sequence[str]) -> List[PreflightCheck]:
    checks: List[PreflightCheck] = []
    for command in commands:
        checks.append(
            named(
                f"command:{command}",
                check_status(command_exists(command), f"{command} is available" if command_exists(command) else f"{command} not found"),
            )
        )
    return checks


def check_ros_environment() -> List[PreflightCheck]:
    checks: List[PreflightCheck] = []
    ros_master_uri = os.environ.get("ROS_MASTER_URI", "")
    ros_ip = os.environ.get("ROS_IP", "")
    checks.append(
        named(
            "env:ROS_MASTER_URI",
            check_status(bool(ros_master_uri), f"ROS_MASTER_URI={ros_master_uri}" if ros_master_uri else "ROS_MASTER_URI is empty", warn=True),
        )
    )
    checks.append(
        named(
            "env:ROS_IP",
            check_status(bool(ros_ip), f"ROS_IP={ros_ip}" if ros_ip else "ROS_IP is empty", warn=True),
        )
    )
    return checks


def device_mode(path: str) -> Optional[str]:
    try:
        mode = os.stat(path).st_mode
    except OSError:
        return None
    return stat.filemode(mode)


def check_device(path: str, *, require_write: bool) -> PreflightCheck:
    mode = device_mode(path)
    if mode is None:
        return PreflightCheck(f"device:{path}", "FAIL", f"{path} does not exist")
    readable = os.access(path, os.R_OK)
    writable = os.access(path, os.W_OK)
    if require_write:
        ok = readable and writable
        detail = "read/write"
    else:
        ok = readable
        detail = "read"
    return PreflightCheck(
        f"device:{path}",
        "PASS" if ok else "FAIL",
        f"{path} mode={mode}; current user {'has' if ok else 'lacks'} {detail} permission",
    )


def check_camera_devices(pattern: str = "/dev/video*") -> List[PreflightCheck]:
    paths = sorted(glob.glob(pattern))
    if not paths:
        return [PreflightCheck("device:/dev/video*", "FAIL", "no /dev/video* camera devices found")]
    return [check_device(path, require_write=False) for path in paths]


def run_command(command: Sequence[str], *, timeout: float = 3.0) -> subprocess.CompletedProcess:
    return subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout)


def list_matching_processes(patterns: Iterable[str] = PROCESS_PATTERNS) -> List[str]:
    try:
        result = run_command(["ps", "-eo", "pid=,args="], timeout=3.0)
    except (OSError, subprocess.SubprocessError):
        return []
    if result.returncode != 0:
        return []
    pattern_list = tuple(patterns)
    matches = []
    own_pid = str(os.getpid())
    for line in result.stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        pid = stripped.split(None, 1)[0]
        if pid == own_pid:
            continue
        if any(pattern in stripped for pattern in pattern_list):
            if "sagittarius_remote_moveit_pose_preflight.py" not in stripped:
                matches.append(stripped)
    return matches


def check_processes() -> PreflightCheck:
    matches = list_matching_processes()
    if not matches:
        return PreflightCheck("process:old_ros_nodes", "PASS", "no existing roslaunch/move_group/sdk/sgr_ctrl/usb_cam/rviz processes found")
    return PreflightCheck(
        "process:old_ros_nodes",
        "WARN",
        "existing ROS/MoveIt-related processes found; stop old launch terminals before starting demo_true.launch:\n" + "\n".join(matches),
    )


def check_ros_graph(require_ros_graph: bool) -> PreflightCheck:
    if not command_exists("rosnode"):
        return PreflightCheck("ros:graph", "FAIL" if require_ros_graph else "WARN", "rosnode command not found")
    try:
        result = run_command(["rosnode", "list"], timeout=4.0)
    except subprocess.TimeoutExpired:
        return PreflightCheck("ros:graph", "FAIL" if require_ros_graph else "WARN", "rosnode list timed out")
    except OSError as exc:
        return PreflightCheck("ros:graph", "FAIL" if require_ros_graph else "WARN", f"rosnode list failed: {exc}")
    if result.returncode != 0:
        status = "FAIL" if require_ros_graph else "WARN"
        detail = (result.stderr or result.stdout).strip() or "ROS graph is not reachable"
        return PreflightCheck("ros:graph", status, detail)
    nodes = [line for line in result.stdout.splitlines() if line.strip()]
    return PreflightCheck("ros:graph", "PASS", f"ROS graph reachable; {len(nodes)} nodes visible")


def collect_preflight_checks(*, require_ros_graph: bool = False) -> List[PreflightCheck]:
    checks: List[PreflightCheck] = []
    checks.extend(check_commands(["roslaunch", "rosrun", "rosnode", "rviz", "rqt_image_view"]))
    checks.extend(check_ros_environment())
    checks.append(check_processes())
    checks.append(check_device("/dev/sagittarius", require_write=True))
    checks.extend(check_camera_devices())
    checks.append(check_ros_graph(require_ros_graph))
    return checks


def has_failures(checks: Sequence[PreflightCheck]) -> bool:
    return any(check.status == "FAIL" for check in checks)


def format_checks(checks: Sequence[PreflightCheck]) -> str:
    lines = []
    for check in checks:
        lines.append(f"[{check.status}] {check.name}: {check.message}")
    return "\n".join(lines)
