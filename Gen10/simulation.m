%% ================= SimulateAgents.m =====================
clear; clc; close all;

rng(0);
%% --- Load Shared Config & Model ---
configQArmRL;
open_system(mdl);

agentOpts = rlTD3AgentOptions(...
    SampleTime = Ts, ...
    ExperienceBufferLength = 1e7, ...
    MiniBatchSize = 256);

agentOpts.ActorOptimizerOptions.LearnRate = 1e-4;
agentOpts.ActorOptimizerOptions.GradientThreshold = 1;
agentOpts.CriticOptimizerOptions(1).LearnRate = 1e-4;
agentOpts.CriticOptimizerOptions(2).LearnRate = 1e-4;
agentOpts.CriticOptimizerOptions(1).GradientThreshold = 1;
agentOpts.CriticOptimizerOptions(2).GradientThreshold = 1;
agentOpts.LearningFrequency = 1;
agentOpts.MaxMiniBatchPerEpoch = 1;

initOptsHand = rlAgentInitializationOptions(NumHiddenUnit = 64);
agentHand = rlTD3Agent(obsInfoHand, actInfoHand, initOptsHand, agentOpts);

%% --- Load Trained Agents ---
load("TrainedAgents_Yaw_Ang_Hand.mat", "agentYaw", "agentAng");

% Désactiver l'exploration (on veut exploiter la policy apprise)
agentYaw.UseExplorationPolicy = false;
agentAng.UseExplorationPolicy = false;

%% --- Create Multi-Agent Environment ---
agentBlkYaw = mdl + '/RL Agent Yaw';
agentBlkAng = mdl + '/RL Agent Angles';
agentBlkHand= mdl + '/RL Agent Hand';

% Simulink Environment Multi-Agent
simEnv = rlSimulinkEnv(mdl, ...
    [agentBlkYaw, agentBlkAng, agentBlkHand], ...
    {obsInfoYaw,  obsInfoAng, obsInfoHand}, ...
    {actInfoYaw,  actInfoAng, actInfoHand});
simEnv.ResetFcn = @localResetFcn;

%% --- Simulation Parameters ---
Tf = 3;
maxSteps = ceil(Tf/Ts);
simOpts = rlSimulationOptions(MaxSteps=maxSteps);

%% --- SIMULATE TWO AGENTS TOGETHER ---
simResult = sim([agentYaw, agentAng, agentHand], simEnv, simOpts);

%% --- READ LOGS ---
yawObs  = simResult(1).Observation.YawObservations;
angObs  = simResult(2).Observation.AngObservations;
handObs = simResult(3).Observation.HandObservations;

yawData = yawObs.Data;
angData = angObs.Data;
handData = handObs.Data;
time    = yawObs.Time;  % identique pour les deux

%% ========= Extract Joint Angles ============
ang1 = squeeze(yawData(2,1,:));     % yaw
ang2 = squeeze(angData(3,1,:));     % first angle of agent 2
ang3 = squeeze(angData(4,1,:));
ang4 = squeeze(handData(1,1,:));

% target 3D position (normalement obs envoyée au 2e agent)
target_az = squeeze(yawData(1, 1, :));
target_r = squeeze(angData(1, 1, :));
target_el = squeeze(angData(2, 1, :));

r  = target_r(1);
az = target_az(1);
el = target_el(1);

target_single = [ ...
    r * cos(el) * cos(az);   % x
    r * cos(el) * sin(az);   % y
    r * sin(el)             % z
];


%% ===== Plot Joint Angles ======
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

%% ===== Compute End-Effector Trajectory =====
nSteps = numel(time);
eePos  = zeros(3, nSteps);

for k = 1:nSteps
    phi = [ang1(k); ang2(k); ang3(k); ang4(k)];
    [p4, ~] = qarmForwardKinematics(phi);
    eePos(:,k) = p4;
end

%% ===== Plot 3D Trajectory =====
N = size(eePos,2);
cmap = colormap(jet(N));

figure; hold on; grid on;
for k = 1:N-1
    plot3(eePos(1,k:k+1), eePos(2,k:k+1), eePos(3,k:k+1), ...
        'Color', cmap(k,:), 'LineWidth', 2);
end

pTarget = plot3(target_single(1), target_single(2), target_single(3), ...
      'm*', 'MarkerSize', 12, 'LineWidth', 2);

xlabel('X (m)'); ylabel('Y (m)'); zlabel('Z (m)');
title('EE Trajectory vs Target');
axis equal; view(3);

colormap(jet);
cb = colorbar;
cb.Label.String = 'Time progression';

%% ===== Plot EE Position vs Time (X, Y, Z) =====
figure;

% --- X ---
subplot(3,1,1); hold on; grid on;
plot(time, eePos(1,:), 'LineWidth', 1.5);
yline(target_single(1), '--r', 'LineWidth', 1.2);
ylabel('X (m)');
title('End-Effector Position vs Target');
legend('EE X', 'Target X');

% --- Y ---
subplot(3,1,2); hold on; grid on;
plot(time, eePos(2,:), 'LineWidth', 1.5);
yline(target_single(2), '--r', 'LineWidth', 1.2);
ylabel('Y (m)');
legend('EE Y', 'Target Y');

% --- Z ---
subplot(3,1,3); hold on; grid on;
plot(time, eePos(3,:), 'LineWidth', 1.5);
yline(target_single(3), '--r', 'LineWidth', 1.2);
xlabel('Time (s)');
ylabel('Z (m)');
legend('EE Z', 'Target Z');


disp("Simulation complete!");
