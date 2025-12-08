%% ================= SimulateAgent.m =====================
clear; clc; close all;

%% --- Load Shared Config & Model ---
configQArmRL;
open_system(mdl);

%% --- Load Trained Agent ---
load("TrainedAgent_RobotArm.mat", "agent");
agent.UseExplorationPolicy = false;

%% --- Create Environment ---
simEnv = rlSimulinkEnv(mdl,agentBlk,obsInfo,actInfo);
simEnv.ResetFcn = @localResetFcn;

%% --- Simulation Parameters ---
Tf = 3; 
maxSteps = ceil(Tf/Ts);

simOpts = rlSimulationOptions(MaxSteps=maxSteps);
simResult = sim(agent, simEnv, simOpts);

%% --- Read Logs ---
observations = simResult(1).Observation.obs1;

% à vérifier

obsData = observations.Data;
% Extract time data for plotting
time = observations.Time;

%% ==== Plot Joint Angles (séparés) ====

ang1      = squeeze(obsData(1,1,:));
ang2 = squeeze(obsData(2,1,:));
ang3    = squeeze(obsData(3,1,:));
ang4    = squeeze(obsData(4,1,:));
target   = squeeze(obsData(5:7,1,:));   % 3 x N (normalement constante)

%% 1) Angles en degrés, tous sur la même figure
yaw_deg      = rad2deg(ang1);
shoulder_deg = rad2deg(ang2);
elbow_deg    = rad2deg(ang3);
wrist_deg    = rad2deg(ang4);

figure; hold on; grid on;
plot(time, yaw_deg);
plot(time, shoulder_deg);
plot(time, elbow_deg);
plot(time, wrist_deg);
xlabel('Time (s)');
ylabel('Angle (deg)');
title('Joint angles');
legend('Yaw','Shoulder','Elbow','Wrist');

%% 2) Reconstruction position EE avec la cinématique directe
nSteps = numel(time);
eePos  = zeros(3, nSteps);   % [x;y;z] sur le temps

for k = 1:nSteps
    phi = [ang1(k); ang2(k); ang3(k); ang4(k)];
    [p4, ~] = qarmForwardKinematics(phi);
    eePos(:,k) = p4;
end

% si la target est constante dans le temps, on prend la première colonne
target_single = target(:,1);

%% 3) Plot 3D trajectoire vs target
figure; hold on; grid on;
plot3(eePos(1,:), eePos(2,:), eePos(3,:), 'LineWidth', 1.5);          % trajectoire
plot3(target_single(1), target_single(2), target_single(3), ...
      'r*', 'MarkerSize', 10, 'LineWidth', 2);                        % cible
xlabel('X (m)');
ylabel('Y (m)');
zlabel('Z (m)');
title('End-effector trajectory vs target');
legend('EE trajectory','Target');
axis equal;
view(3);
