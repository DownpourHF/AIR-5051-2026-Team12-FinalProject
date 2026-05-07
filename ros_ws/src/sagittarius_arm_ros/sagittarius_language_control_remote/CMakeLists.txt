cmake_minimum_required(VERSION 3.0.2)
project(sagittarius_language_control_remote)

find_package(catkin REQUIRED COMPONENTS
  actionlib
  actionlib_msgs
  cv_bridge
  geometry_msgs
  moveit_commander
  roscpp
  rospy
  sagittarius_object_color_detector
  sensor_msgs
  std_msgs
)

catkin_python_setup()

catkin_package(
  CATKIN_DEPENDS actionlib actionlib_msgs cv_bridge geometry_msgs moveit_commander roscpp rospy sagittarius_object_color_detector sensor_msgs std_msgs
)

include_directories(
  ${catkin_INCLUDE_DIRS}
)

catkin_install_python(PROGRAMS
  scripts/sagittarius_remote_mcp_server.py
  scripts/sagittarius_remote_agent_runtime.py
  scripts/sagittarius_remote_camera_monitor.py
  scripts/sagittarius_remote_dump_pose.py
  scripts/sagittarius_remote_moveit_pose_preflight.py
  scripts/sagittarius_remote_area_slots_report.py
  scripts/sagittarius_remote_fixed_slot_smoke.py
  scripts/sagittarius_remote_r_slot_pyramid.py
  scripts/sagittarius_remote_llm_r_slot_pyramid.py
  scripts/sagittarius_remote_save_area_observe_pose.py
  scripts/sagittarius_remote_slot_visual_calibration.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

