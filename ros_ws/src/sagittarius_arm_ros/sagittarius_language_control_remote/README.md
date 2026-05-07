# Sagittarius Language Control Remote

This package is a two-machine deployment variant of the language-control stack for the Sagittarius arm.

It is designed for split responsibilities:

- Lab host computer:
  - Runs only minimal ROS hardware and motion nodes
  - Keeps the real robot, MoveIt, `sgr_ctrl`, and camera local
- Controller VM:
  - Runs MCP server, agent runtime, structure planning, and LLM integrations
  - Connects to the lab host through ROS networking

## Package Contents

- A stdio MCP server exposing safe, high-level robot tools
- A ROS-backed remote adapter that reuses `/<robot_name>/sgr_ctrl` and `/usb_cam/image_raw`
- A mock backend for offline development and tests
- An OpenAI-compatible agent runtime for structure planning and execution

Primary entrypoints:

- `rosrun sagittarius_language_control_remote sagittarius_remote_mcp_server.py`
- `rosrun sagittarius_language_control_remote sagittarius_remote_agent_runtime.py`
- `rosrun sagittarius_language_control_remote sagittarius_remote_camera_monitor.py`
- `rosrun sagittarius_language_control_remote sagittarius_remote_dump_pose.py`
- `rosrun sagittarius_language_control_remote sagittarius_remote_moveit_pose_preflight.py`

Environment variables:

- `SGLC_BACKEND`: `mock` or `ros`
- `SGLC_REMOTE_CONFIG`: optional path to a remote JSON config override
- `OPENAI_API_KEY`: optional API key for planning fallback or multimodal inspection
- `OPENAI_BASE_URL`: optional chat completions endpoint base URL
- `OPENAI_MODEL`: optional planning model
- `OPENAI_VISION_MODEL`: optional multimodal inspection model
- `SGLC_LLM_CONFIG`: optional path to a local LLM JSON config; defaults to `config/llm.local.json`
- `ROS_MASTER_URI`: remote ROS master URI
- `ROS_IP`: local ROS IP on the current machine

## Deployment Topology

### Lab Host Computer

Runs only:

- `sagittarius_moveit/launch/demo_true.launch`
- `sagittarius_object_color_detector/nodes/sgr_ctrl.py`
- `sagittarius_object_color_detector/launch/usb_cam.launch`

Recommended launch:

```bash
roslaunch sagittarius_language_control_remote lab_host_minimal.launch
```

### Controller VM

Runs only:

- MCP server
- optional agent runtime

Recommended launch:

```bash
roslaunch sagittarius_language_control_remote controller_vm_runtime.launch
```

or directly:

```bash
rosrun sagittarius_language_control_remote sagittarius_remote_mcp_server.py
rosrun sagittarius_language_control_remote sagittarius_remote_agent_runtime.py "build a 2 level pyramid"
```

## ROS Network Setup

Default pattern:

- Lab host runs `roscore`
- Controller VM connects to the lab host ROS master

### Lab Host

```bash
export ROS_MASTER_URI=http://<lab_host_ip>:11311
export ROS_IP=<lab_host_ip>
roscore
```

New terminal:

```bash
export ROS_MASTER_URI=http://<lab_host_ip>:11311
export ROS_IP=<lab_host_ip>
cd ~/sagittarius_ws
source devel/setup.bash
roslaunch sagittarius_language_control_remote lab_host_minimal.launch
```

### Controller VM

```bash
export ROS_MASTER_URI=http://<lab_host_ip>:11311
export ROS_IP=<controller_vm_ip>
cd ~/sagittarius_ws
source devel/setup.bash
roslaunch sagittarius_language_control_remote controller_vm_runtime.launch
```

## Validation Order

Run the following checks in order on the controller VM:

1. `rostopic list`
2. `rostopic echo /usb_cam/image_raw -n 1`
3. `rostopic list | grep sgr_ctrl`
4. Start MCP server
5. Start agent runtime

If needed, test offline first:

```bash
export SGLC_BACKEND=mock
rosrun sagittarius_language_control_remote sagittarius_remote_agent_runtime.py "build a 2 level pyramid"
```

## Config

Default config:

- `config/remote_defaults.json`

Local LLM config:

- Copy `config/llm.local.example.json` to `config/llm.local.json`
- Fill `api_key`, `base_url`, `model`, and optionally `vision_model`
- `config/llm.local.json` is intentionally ignored by git so secrets stay local
- Existing `OPENAI_*` environment variables override values from the local file

Important keys:

- `backend_mode`
- `deployment.mode`
- `deployment.role`
- `robot_name`
- `image_topic`
- `grid`
- `motion`
- `vision.vision_config_path`
- `named_poses.observe_workspace_wide`
- `execution.pre_pick_pose`
- `motion.detect_approach_pose`

Override config:

```bash
export SGLC_REMOTE_CONFIG=/path/to/remote_config.json
```

## Finding A Wide Camera Pose With MoveIt

For a hand-eye camera mounted on the gripper, use MoveIt only as a temporary pose-finding tool. During this workflow, do not run `lab_host_minimal.launch` or `controller_vm_runtime.launch` at the same time as `demo_true.launch`, because `demo_true.launch` already starts `sdk_sagittarius_arm` and duplicate hardware nodes can steal the serial device.

1. Stop old launch terminals, then run the read-only preflight on the lab host:

```bash
cd /home/robotics/HS_GYX_0423/src/sagittarius_ws
source devel/setup.bash
export ROS_MASTER_URI=http://localhost:11311
export ROS_IP=127.0.0.1
rosrun sagittarius_language_control_remote sagittarius_remote_moveit_pose_preflight.py
```

2. Start real MoveIt with RViz on the lab host GUI desktop:

```bash
cd /home/robotics/HS_GYX_0423/src/sagittarius_ws
source devel/setup.bash
export ROS_MASTER_URI=http://localhost:11311
export ROS_IP=127.0.0.1
roslaunch sagittarius_moveit demo_true.launch robot_name:=sgr532 use_rviz:=true use_default_rviz:=false
```

3. In RViz, drag only in a high, safe region. Use `Plan` first and execute only after the displayed path is safe. Avoid free dragging near blocks or the table.

4. In another lab-host terminal, watch the gripper camera:

```bash
cd /home/robotics/HS_GYX_0423/src/sagittarius_ws
source devel/setup.bash
export ROS_MASTER_URI=http://localhost:11311
export ROS_IP=127.0.0.1
rqt_image_view /usb_cam/image_raw
```

5. When the camera sees both source and build zones, keep MoveIt running and dump the current end-effector pose:

```bash
cd /home/robotics/HS_GYX_0423/src/sagittarius_ws
source devel/setup.bash
export ROS_MASTER_URI=http://localhost:11311
export ROS_IP=127.0.0.1
rosrun sagittarius_language_control_remote sagittarius_remote_dump_pose.py --pose-name observe_workspace_wide
```

6. Copy the printed `named_pose_json` block into `config/remote_defaults.json` or a config override and use it for:

- `named_poses.observe_workspace_wide`
- `execution.pre_pick_pose`
- `motion.detect_approach_pose`

7. Stop MoveIt, then verify the fixed pose with monitor-only:

```bash
cd /home/robotics/HS_GYX_0423/src/sagittarius_ws
source devel/setup.bash
export ROS_MASTER_URI=http://localhost:11311
export ROS_IP=127.0.0.1
roslaunch sagittarius_language_control_remote lab_host_minimal.launch
roslaunch sagittarius_language_control_remote controller_vm_runtime.launch start_agent:=false start_monitor:=true
```

Default remote config uses `observe_workspace_wide` as the pre-pick detection pose, while `search` remains available as a fallback. If `observe_workspace_wide` returns `plan_not_found`, pick a more conservative high pose closer to `search` and dump again.
