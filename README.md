# LLM-Guided Robotic Block Construction

An AIR 5051 final project that connects large language model planning, visual perception, MoveIt motion planning, and a real Sagittarius robotic arm to build block structures from natural language commands.

> Course repository naming rule: publish this project as `AIR 5051 (2026)-Team12-FinalProject` and keep the repository public.

Public GitHub repository:

https://github.com/DownpourHF/AIR-5051-2026-Team12-FinalProject

Instead of running a fixed pick-and-place script, the system accepts task descriptions such as:

> Build a three-layer pyramid with red blocks on the bottom, blue blocks in the middle, and a green block on top.

The LLM generates a structured construction plan, the safety executor verifies that the plan is physically valid, the vision system selects real blocks from the source area, and the arm executes the plan with monitored recovery behavior.

## Demo Preview

### Complete Physical Demo Video

The full physical demonstration video is included in the repository:

[Watch/download final_demo.mp4](docs/media/final_demo.mp4)

### Dense Placement With Upper-Edge Grasping

Upper-edge grasping reduces side clearance requirements and helps place blocks closer together.

![Upper-edge grasp demo](docs/media/upper_edge_grasp_540px_12fps_ppt.gif)

### Stable Placement With Two-Stage Release

Two-stage release is designed for more stable placement: the gripper first loosens slightly, lifts back to a safer height, and then fully releases.

![Two-stage release demo](docs/media/two_stage_release_540px_12fps_ppt.gif)

## System Overview

```mermaid
flowchart LR
    U["User natural language command"] --> L["LLM planner"]
    L --> V["Safe plan validator"]
    V --> E["R-slot safety executor"]
    C["Camera perception"] --> E
    E --> M["MoveIt / ROS control"]
    M --> A["Sagittarius robotic arm"]
    E --> D["Demo Director monitor"]
    D --> U
```

The system is intentionally split into planning, validation, perception, and execution layers. The LLM proposes what to build, but it never directly controls the robot. Every generated plan must pass the safety validator and the R-slot executor before the real arm moves.

## Key Features

- Natural-language structure planning with an LLM-generated safe construction plan.
- Template and grid-based structures such as pyramids, Y-direction pyramids, platforms, stairs, monuments, and safe bridge-like layouts.
- Vision-based source block selection from the R slot, with multi-frame confirmation and candidate filtering.
- Color semantics, such as requiring red blocks for the bottom layer and a green block for the top layer.
- Runtime recovery behavior for missing colors, unsafe candidates, planning failures, and source refill prompts.
- Bilingual Demo Director monitor showing construction blueprint, current phase, candidate IDs, selected pick points, and natural-language captions.
- Real-arm execution through ROS, MoveIt, and a Sagittarius arm hardware stack.
- Deployment support for both single-lab-computer operation and dual-machine ROS communication.
- No Qualcomm device code is required for this project.

## Visual Perception and Monitor

The monitor displays the LLM plan, runtime state, and visual candidates. It is used both for debugging and for live demonstration.

### LLM Planning View

The monitor shows the generated construction blueprint and plan rationale before execution.

![LLM planning monitor](docs/media/llm_planning.png)

### Visual Candidate Selection

Detected blocks are assigned candidate IDs. The executor selects a usable candidate only after filtering by calibration range, color constraints, and multi-frame visual confidence.

![Vision candidates](docs/media/vision_candidates.png)

### Color Shortage Handling

If the plan requires a color that is not currently visible, the system stops safely and asks the operator to refill the source area instead of blindly grasping another block.

![Color shortage handling](docs/media/color_shortage.png)

### Out-of-Safe-Zone Rejection

Candidates outside the calibrated safe source region are rejected to avoid unreachable or unsafe grasps.

![Out of safe zone](docs/media/out_of_safe_zone.png)

## Innovation Highlights

### 1. LLM Planning With a Safety Boundary

The LLM is used as a high-level construction planner, not as a low-level robot controller. It outputs a constrained structure plan, including layers, target positions, order, and optional color requirements. The safety validator then rejects unsupported or unsafe structures.

### 2. Demo Director for Explainable Robot Behavior

The monitor makes the robot's internal state visible to the audience:

- What structure is being built.
- Why the plan is considered safe.
- Which visual candidate is selected.
- Which step is currently being executed.
- Whether the system is waiting for a missing color or a refill.

This makes the demo feel like a thinking-and-acting robotic system rather than a hidden script.

### 3. Robust R-Slot Source Execution

Because the wrist camera cannot see the entire workspace at once, the project uses a practical local-vision strategy. Blocks are detected in the calibrated R source slot, transformed into robot coordinates, and selected one at a time. The robot re-observes before each grasp, which allows continuous manual refill during longer demonstrations.

### 4. Manipulation Strategy Tuning

Two placement strategies were developed and compared:

- Upper-edge grasping for dense block placement with smaller spacing.
- Two-stage release for more stable contact placement when blocks need to sit firmly on the surface.

These strategies were tuned on real hardware rather than only in simulation.

## Core Source Files

The main ROS package is:

```text
src/sagittarius_arm_ros/sagittarius_language_control_remote
```

Important files:

- `scripts/sagittarius_remote_llm_r_slot_pyramid.py`: LLM demo entry, structure planning, and safe-plan generation.
- `scripts/sagittarius_remote_r_slot_pyramid.py`: R-slot safe executor for real pick-and-place construction.
- `scripts/sagittarius_remote_camera_monitor.py`: monitor launcher for Demo Director visualization.
- `scripts/sagittarius_remote_slot_visual_calibration.py`: R-slot visual calibration tool.
- `scripts/sagittarius_remote_mcp_server.py`: MCP/ROS bridge for higher-level tool integration.
- `config/remote_defaults.json`: robot, vision, slot, monitor, and motion defaults.
- `config/demo_motion_profiles.json`: tuned manipulation profiles for demo execution.
- `config/llm.local.example.json`: example local LLM configuration template.

## Typical Usage

### 1. Start the Real-Arm MoveIt Stack

Run on the lab computer:

```bash
cd ~/HS_GYX_0423/src/sagittarius_ws
source devel/setup.bash
export ROS_MASTER_URI=http://localhost:11311
export ROS_IP=127.0.0.1
roslaunch sagittarius_moveit demo_true.launch robot_name:=sgr532 use_rviz:=true use_default_rviz:=false
```

### 2. Start the Monitor

```bash
roslaunch sagittarius_language_control_remote controller_vm_runtime.launch \
  start_agent:=false \
  start_monitor:=true
```

### 3. Run an LLM Plan-Only Check

```bash
rosrun sagittarius_language_control_remote sagittarius_remote_llm_r_slot_pyramid.py \
  "build a three block pyramid with red blocks on the bottom and a blue block on top"
```

### 4. Execute After Preflight Verification

```bash
rosrun sagittarius_language_control_remote sagittarius_remote_llm_r_slot_pyramid.py \
  "build a three block pyramid with red blocks on the bottom and a blue block on top" \
  --execute
```

## LLM Configuration

Private LLM credentials are not included in this repository.

Create a local configuration file from the example:

```bash
cp src/sagittarius_arm_ros/sagittarius_language_control_remote/config/llm.local.example.json \
  src/sagittarius_arm_ros/sagittarius_language_control_remote/config/llm.local.json
```

Then fill in the local endpoint and API key. The real `llm.local.json` file is ignored by Git.

## Repository Structure

The repository follows the course submission structure:

```text
.
|-- src/
|   `-- sagittarius_arm_ros/
|       `-- sagittarius_language_control_remote/
|           |-- config/
|           |-- launch/
|           |-- scripts/
|           `-- src/
`-- docs/
    |-- media/        # Final demo video, screenshots, GIFs, and GIF poster frames
    |-- report/       # Team12_FinalReport.pdf and editable DOCX source
```

## Notes for Reviewers

This repository is curated for code review and project explanation. It intentionally excludes private credentials, catkin build artifacts, Python caches, and raw uncompressed videos. The required final report PDF is `docs/report/Team12_FinalReport.pdf`. The complete compressed physical demo is provided as `docs/media/final_demo.mp4`, with additional screenshots and GIFs as lightweight evidence.
