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
lower_gripper_limit = 0.0;
upper_gripper_limit = 1.0;

actLowerLimits = [-yaw_joint_limit; ...
                  -shoulder_joint_limit; ...
                  -lower_elbow_joint_limit; ...
                  -wrist_joint_limit;
                  lower_gripper_limit];

actUpperLimits = [ yaw_joint_limit; ...
                   shoulder_joint_limit; ...
                   upper_elbow_joint_limit; ...
                   wrist_joint_limit;
                   upper_gripper_limit];

%% --- Observation/Action Space ---
obsInfo = rlNumericSpec([6 1]);
actInfo = rlNumericSpec([3 1], ...
        "LowerLimit", actLowerLimits(1:3), ...
        "UpperLimit", actUpperLimits(1:3));

% obsInfoYaw = rlNumericSpec([2 1]);
% actInfoYaw = rlNumericSpec([1 1], ...
%         "LowerLimit", actLowerLimits(1:1), ...
%         "UpperLimit", actUpperLimits(1:1));

% obsInfoAng = rlNumericSpec([4 1]);
% actInfoAng = rlNumericSpec([2 1], ...
%         "LowerLimit", actLowerLimits(2:3), ...
%         "UpperLimit", actUpperLimits(2:3));

% obsInfoHand = rlNumericSpec([4 1]); % TODO
% actInfoHand = rlNumericSpec([2 1], ...
%         "LowerLimit", actLowerLimits(4:5), ...
%         "UpperLimit", actUpperLimits(4:5));


% obsInfoYaw.Name = "YawObservations";
% actInfoYaw.Name = "YawAction";
% obsInfoAng.Name = "AngObservations";
% actInfoAng.Name = "AngActions";
% obsInfoHand.Name = "HandObservations";
% actInfoHand.Name = "HandActions";


%% --- Sample Time ---
Ts = 0.1;