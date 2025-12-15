%% ================= SimulateAgents.m =====================
clear; clc; close all;

%% --- Load Shared Config & Model ---
configQArmRL;
open_system(mdl);

%% --- Load Trained Agents ---
load("TrainedAgents_Yaw_Ang.mat", "agentYaw", "agentAng");

% Désactiver l'exploration (on veut exploiter la policy apprise)
agentYaw.UseExplorationPolicy = false;
agentAng.UseExplorationPolicy = false;

%% --- Create Multi-Agent Environment ---
agentBlkYaw = mdl + '/RL Agent Yaw';
agentBlkAng = mdl + '/RL Agent Angles';

simEnv = rlSimulinkEnv(mdl, ...
    [agentBlkYaw, agentBlkAng], ...
    {obsInfoYaw,  obsInfoAng}, ...
    {actInfoYaw,  actInfoAng});

simEnv.ResetFcn = @localResetFcn;
% multiEnv = rlMultiAgentEnv(simEnv);

%% --- Simulation Parameters ---
Tf = 3;
maxSteps = ceil(Tf/Ts);
simOpts = rlSimulationOptions(MaxSteps=maxSteps);

%% --- SIMULATE TWO AGENTS TOGETHER ---
simResult = sim([agentYaw, agentAng], simEnv, simOpts);

%% --- READ LOGS ---
yawObs  = simResult(1).Observation.YawObservations;
angObs  = simResult(2).Observation.AngObservations;

yawData = yawObs.Data;
angData = angObs.Data;
time    = yawObs.Time;  % identique pour les deux

%% ========= Extract Joint Angles ============
ang1 = squeeze(yawData(2,1,:));     % yaw
ang2 = squeeze(angData(3,1,:));     % first angle of agent 2
ang3 = squeeze(angData(4,1,:));
ang4 = squeeze(angData(5,1,:));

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

disp("Simulation complete!");
