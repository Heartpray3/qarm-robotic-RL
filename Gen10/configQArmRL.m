%% ============================================================
%  configRobotRL.m | Common configuration for RL Training/Sim
% ============================================================

%% --- Model Name ---
mdl = "rlQArm"; 

%% --- Joint limits ---
yaw_joint_limit = 3;
shoulder_joint_limit = pi/2;
upper_elbow_joint_limit = 1.39;
lower_elbow_joint_limit = 1.74;
wrist_joint_limit = 3;

actLowerLimits = [-yaw_joint_limit; ...
                  -shoulder_joint_limit; ...
                  -lower_elbow_joint_limit; ...
                  -wrist_joint_limit];

actUpperLimits = [ yaw_joint_limit; ...
                   shoulder_joint_limit; ...
                   upper_elbow_joint_limit; ...
                   wrist_joint_limit];

%% --- Observation/Action Space ---
obsInfo = rlNumericSpec([13 1]);
actInfo = rlNumericSpec([4 1], ...
        "LowerLimit", actLowerLimits, ...
        "UpperLimit", actUpperLimits);

%% --- Sample Time ---
Ts = 0.01;

%% --- RL Block Path ---
agentBlk = mdl + "/RL Agent";