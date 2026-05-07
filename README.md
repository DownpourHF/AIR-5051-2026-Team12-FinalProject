# LLM-Guided Robotic Block Construction

This repository contains the curated source code and documentation for an AIR5021 final project: an LLM-guided Sagittarius robotic arm system that plans, verifies, and physically builds block structures with visual feedback and safety constraints.

## Highlights

- LLM-to-safe-plan pipeline for natural-language block construction tasks.
- ROS/MoveIt execution stack for the Sagittarius arm, with an R-slot safe executor.
- Vision-based block candidate detection, multi-frame confirmation, color filtering, and duplicate suppression.
- Demo Director monitor with bilingual captions, construction blueprint, candidate IDs, selected pick points, and recovery/refill messages.
- Safer manipulation strategies including high-side grasping and two-stage release for dense or stable placement.
- Single-host and dual-machine deployment support for lab hardware constraints.

## Repository Layout

```text
.
├── docs/
│   ├── media/        # Lightweight screenshots and GIFs used in the presentation/report
│   ├── report/       # Final report and QA PDF
│   └── slides/       # Speaker notes
└── ros_ws/
    └── src/
        └── sagittarius_arm_ros/
            └── sagittarius_language_control_remote/
                ├── config/
                ├── launch/
                ├── scripts/
                └── src/
```

## Core ROS Package

The main package is:

```text
ros_ws/src/sagittarius_arm_ros/sagittarius_language_control_remote
```

Important entry points:

- `scripts/sagittarius_remote_llm_r_slot_pyramid.py`: LLM demo entry and safe-plan generation.
- `scripts/sagittarius_remote_r_slot_pyramid.py`: R-slot safe executor for physical pick-and-place construction.
- `scripts/sagittarius_remote_camera_monitor.py`: visual monitor and Demo Director overlay.
- `scripts/sagittarius_remote_mcp_server.py`: MCP/ROS bridge for tool-based robot control.
- `scripts/sagittarius_remote_slot_visual_calibration.py`: local visual calibration for the source slot.
- `launch/controller_vm_runtime.launch`: controller-side runtime launcher.
- `launch/lab_host_minimal.launch`: minimal lab-host hardware launcher.

## LLM Configuration

Private credentials are intentionally excluded from Git.

Use:

```text
config/llm.local.example.json
```

as the template, then create a local untracked file:

```text
config/llm.local.json
```

The `.gitignore` file prevents the local credential file from being committed.

## Typical Lab Commands

Start the hardware/MoveIt stack on the lab computer:

```bash
cd ~/HS_GYX_0423/src/sagittarius_ws
source devel/setup.bash
export ROS_MASTER_URI=http://localhost:11311
export ROS_IP=127.0.0.1
roslaunch sagittarius_moveit demo_true.launch robot_name:=sgr532 use_rviz:=true use_default_rviz:=false
```

Start the monitor/runtime:

```bash
roslaunch sagittarius_language_control_remote controller_vm_runtime.launch start_agent:=false start_monitor:=true
```

Run an LLM plan-only demo:

```bash
rosrun sagittarius_language_control_remote sagittarius_remote_llm_r_slot_pyramid.py \
  "build a three block pyramid with red blocks on the bottom and a blue block on top"
```

Execute after preflight verification:

```bash
rosrun sagittarius_language_control_remote sagittarius_remote_llm_r_slot_pyramid.py \
  "build a three block pyramid with red blocks on the bottom and a blue block on top" \
  --execute
```

## What Is Not Included

- Private local LLM config: `llm.local.json`.
- Raw/high-resolution demo videos.
- Catkin build products such as `build/`, `devel/`, and `install/`.
- Python cache files and runtime session state.

This keeps the Git repository small, reproducible, and safe to share.

