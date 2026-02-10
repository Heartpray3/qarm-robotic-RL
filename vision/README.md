# Vision — YOLO + RealSense

- **udp_yolo_realsense.py** — Detects objects (e.g. tennis ball) with YOLO, gets 3D position via RealSense depth, sends (x,y,z) over UDP to Simulink.
- **my_model.pt** — Place your trained YOLO weights here. Optional: export to my_model.onnx for Simulink Deep Learning block.

Requirements: `ultralytics`, `pyrealsense2`, `opencv-python`. Set `UDP_IP` and `UDP_PORT` to match the Quanser Stream Server in Simulink.
