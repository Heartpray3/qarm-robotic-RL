# Simulation — Training and TD3

- **run_training.m / run_training.slx** — Main entry: TD3 agent, training and simulation with QLabs.
- **savedTD3Agent.mat** — Saved trained agent.
- **training.m**, **training_inv.m** — Training scripts (full trajectory vs inverse-kinematics).
- **simulation.m**, **simulation_inv.m** — Simulation runners.
- **validation.m** — Validation script.
- **configQArmRL.m** — Joint limits, observation/action specs for RL.
- **localResetFcn.m** — Episode reset: target sampling in admissible set P.
- **cart2polar.m**, **qarmForwardKinematics.m** — Geometry and FK (Quanser convention).
- **rlQArm.slx**, **qArm_reverse_kin.slx** — Simulink models (RL loop, reverse kinematics).
- **save/** — Hardware demo: `qarm_quick_start_avec_xyz_hold.slx`, UDP vision scripts.
