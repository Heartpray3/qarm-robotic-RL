# Robotique RL — QArm Reinforcement Learning

Reinforcement learning control for the Quanser QArm (4-DOF manipulator). Project P19 — Pôle projet Robotics, CentraleSupélec.

## Overview

- **Goal:** Train an RL agent (TD3) to reach Cartesian target positions in simulation and on the real QArm.
- **Stack:** MATLAB/Simulink, Reinforcement Learning Toolbox, Quanser QLabs (simulation) and QArm hardware, Intel RealSense D415, YOLO for vision.

## Repository structure

| Path | Description |
|------|-------------|
| `simulation/` | TD3 training and simulation: run_training.m/slx, savedTD3Agent.mat, training.m, simulation.m, validation.m, config and FK. save/ = hardware demo with XYZ hold and UDP scripts. |
| `benchmark/` | Validation and comparison: reach_comparison.m, reach_comparison_single.m, reach_comparison_avg.m, QLabs.m, RandomStart_PickAndPlace.slx. |
| `hardware/` | Simulink demos and scripts for physical QArm. |
| `vision/` | YOLO + RealSense: object detection and UDP stream to Simulink. |
| `docs/` | Project report. |

## Requirements

- **Simulation:** MATLAB R2025a/b, Simulink, Reinforcement Learning Toolbox, Quanser QLabs, Virtual QArm.
- **Hardware:** Same + Quanser QUARC, Python 3.12, ultralytics, pyrealsense2, Intel RealSense D415.

## Quick start (simulation)

1. Register on Quanser Academic Portal and install QLabs + Virtual QArm.
2. Open simulation/run_training.m in MATLAB, then open and run simulation/run_training.slx.
3. Launch QLabs (QLabs.launch()), open QArm Workspace, run run_training.m to train or simulate.

## License

MIT License — see LICENSE.
