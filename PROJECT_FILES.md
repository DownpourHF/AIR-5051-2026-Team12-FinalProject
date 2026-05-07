# Curated Project File List

This repository is a cleaned GitHub-ready copy of the LLM robotic block construction project.

Public repository URL: https://github.com/DownpourHF/AIR-5051-2026-Team12-FinalProject

## Course Structure

- `/src`: source code for the ROS/MoveIt/LLM robotic construction system.
- `/docs`: report PDF/DOCX, speaker notes, screenshots, and supplementary visual material.
- `/Qualcomm device code`: not applicable to this project.

## Included

- `src/sagittarius_arm_ros/sagittarius_language_control_remote/`
  - ROS package metadata: `CMakeLists.txt`, `package.xml`, `setup.py`
  - Launch files for lab host and controller runtime
  - Runtime scripts for LLM planning, safe R-slot execution, monitor overlay, MCP bridge, pose tools, and calibration
  - Python source modules and unit tests
  - Shareable configuration files, including `llm.local.example.json`
- `docs/report/`
  - Required final report PDF: `Team12_FinalReport.pdf`
  - Editable report source: `Team12_FinalReport.docx`
- `docs/media/`
  - Complete compressed demo video: `final_demo.mp4`
  - Lightweight screenshots, GIFs, and GIF poster frames for visual evidence

## Excluded

- `config/llm.local.json`, because it may contain local API keys or private endpoint settings.
- Raw uncompressed demo videos, because they are too large for a normal Git submission.
- Catkin build outputs: `build/`, `devel/`, `install/`.
- Python caches and runtime state files.
- Temporary QA pages, old PPT versions, and editor temporary files.

## Rationale

The repository keeps the parts needed to understand, build, review, and reproduce the LLM block-construction system, while avoiding private credentials and large generated media.
