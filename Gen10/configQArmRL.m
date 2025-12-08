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
obsInfoYaw = rlNumericSpec([2 1]);
actInfoYaw = rlNumericSpec([1 1], ...
        "LowerLimit", actLowerLimits(1:1), ...
        "UpperLimit", actUpperLimits(1:1));

obsInfoAng = rlNumericSpec([5 1]);
actInfoAng = rlNumericSpec([3 1], ...
        "LowerLimit", actLowerLimits(2:end), ...
        "UpperLimit", actUpperLimits(2:end));

obsInfoYaw.Name = "YawObservations";
actInfoYaw.Name = "YawAction";
obsInfoAng.Name = "AngObservations";
actInfoAng.Name = "AngActions";


%% --- Sample Time ---
Ts = 0.01;