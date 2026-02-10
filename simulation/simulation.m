%% ================= SimulateAgents_SINGLE_OBS6_FIXEDORDER.m =====================
clear; clc; close all;
rng(10);

%% --- Load Shared Config & Model ---
configQArmRL;
open_system(mdl);

%% --- Load Trained Agent (SINGLE) ---
load("TrainedAgents_RLQARM.mat", "agent", "stats");
agent.UseExplorationPolicy = false;

%% --- Create SINGLE-Agent Environment ---
agentBlk = mdl + "/RL Agent Angles";    % <-- seul agent
simEnv   = rlSimulinkEnv(mdl, agentBlk, obsInfo, actInfo);
simEnv.ResetFcn = @localResetFcn;

%% --- Simulation Options ---
maxSteps = 300;
simOpts  = rlSimulationOptions(MaxSteps=maxSteps);

%% --- Simulate ---
simResult = sim(agent, simEnv, simOpts);

%% --- READ OBS LOGS ---
obsStruct = simResult.Observation;
obsNames  = fieldnames(obsStruct);
obsTS     = obsStruct.(obsNames{1});        % timeseries

t = obsTS.Time;
obsData = obsTS.Data;

% Normalise en [6 x T]
if ndims(obsData) == 3
    obsData = squeeze(obsData(:,1,:));
end
if size(obsData,1) ~= 6 && size(obsData,2) == 6
    obsData = obsData.'; % au cas où ça arrive en [T x 6]
end
assert(size(obsData,1) == 6, "Observation attendue: 6 éléments. Taille reçue: %s", mat2str(size(obsData)));

%% --- INDICES CORRECTS ---
% [az_t, r_t, r_c, el_t, az_c, el_c]
az_t = obsData(1,:);
r_t  = obsData(2,:);
r_c  = obsData(3,:);
el_t = obsData(4,:);
az_c = obsData(5,:);
el_c = obsData(6,:);

% Wrap azimuth (évite les sauts +/-pi)
az_t = wrapToPi(az_t);
az_c = wrapToPi(az_c);

%% --- Convert spherical -> Cartesian (ta convention cart2polar) ---
target_xyz = [ ...
    r_t .* cos(el_t) .* cos(az_t);
    r_t .* cos(el_t) .* sin(az_t);
    r_t .* sin(el_t)
];

current_xyz = [ ...
    r_c .* cos(el_c) .* cos(az_c);
    r_c .* cos(el_c) .* sin(az_c);
    r_c .* sin(el_c)
];

target_single = target_xyz(:,1);

%% --- Erreur Euclidienne (doit matcher ta "precision") ---
errXYZ = vecnorm(target_xyz - current_xyz, 2, 1);

figure; grid on;
plot(t, errXYZ, 'LineWidth', 1.5); hold on;
yline(1e-3,'--r','1e-3');
xlabel('Time (s)'); ylabel('||target-current|| (m)');
title("Precision reconstruite depuis l'observation");
legend('error XYZ','1e-3','Location','best');

%% --- Plot des 6 observations ---
figure;

subplot(3,1,1); hold on; grid on;
plot(t, az_t, 'LineWidth', 1.5);
plot(t, az_c, 'LineWidth', 1.5);
xlabel('Time (s)'); ylabel('Azimuth (rad)');
title('Azimuth: Target vs Current');
legend('az\_t','az\_c');

subplot(3,1,2); hold on; grid on;
plot(t, r_t, 'LineWidth', 1.5);
plot(t, r_c, 'LineWidth', 1.5);
xlabel('Time (s)'); ylabel('r (m)');
title('Radius: Target vs Current');
legend('r\_t','r\_c');

subplot(3,1,3); hold on; grid on;
plot(t, el_t, 'LineWidth', 1.5);
plot(t, el_c, 'LineWidth', 1.5);
xlabel('Time (s)'); ylabel('Elevation (rad)');
title('Elevation: Target vs Current');
legend('el\_t','el\_c');

%% --- Trajectoire 3D de la position courante + cible ---
N = size(current_xyz, 2);
cmap = colormap(jet(N));

figure; hold on; grid on; axis equal;
for k = 1:N-1
    plot3(current_xyz(1,k:k+1), current_xyz(2,k:k+1), current_xyz(3,k:k+1), ...
        'Color', cmap(k,:), 'LineWidth', 2);
end
plot3(target_single(1), target_single(2), target_single(3), ...
      'm*', 'MarkerSize', 12, 'LineWidth', 2);

xlabel('X (m)'); ylabel('Y (m)'); zlabel('Z (m)');
title('EE (reconstructed) vs Target');
view(3);
cb = colorbar; cb.Label.String = 'Time progression';

%% --- EE Position vs Time (X,Y,Z) ---
figure;

subplot(3,1,1); hold on; grid on;
plot(t, current_xyz(1,:), 'LineWidth', 1.5);
yline(target_single(1), '--r', 'LineWidth', 1.2);
ylabel('X (m)'); title('End-Effector Position vs Target');
legend('EE X','Target X');

subplot(3,1,2); hold on; grid on;
plot(t, current_xyz(2,:), 'LineWidth', 1.5);
yline(target_single(2), '--r', 'LineWidth', 1.2);
ylabel('Y (m)');
legend('EE Y','Target Y');

subplot(3,1,3); hold on; grid on;
plot(t, current_xyz(3,:), 'LineWidth', 1.5);
yline(target_single(3), '--r', 'LineWidth', 1.2);
xlabel('Time (s)'); ylabel('Z (m)');
legend('EE Z','Target Z');

disp("Simulation complete (single agent, obs order fixed)!");
