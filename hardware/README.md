# Hardware — QArm demos

Simulink models and scripts for running the RL agent on the physical QArm or in QLabs.

- **qarm_quick_start.slx** / **test_bis.m** — Quick-start demo.
- **qarm_quick_start_early.slx** / **test_early.m** — Earlier variant.

Point the agent block to the trained policy (e.g. `simulation/savedTD3Agent.mat`). For vision-based target, run `vision/udp_yolo_realsense.py` and use the Quanser Stream Server block with the same UDP port.
