%% ===== SimulateAndPlotMetrics_MultiRun_WristZero.m =====
clear; clc; close all;

configQArmRL;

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

%% ===== Experiment setup =====
nRuns    = 10;
baseSeed = 100;

finalError = zeros(1,nRuns);
meanError  = zeros(1,nRuns);
maxError   = zeros(1,nRuns);
convTime   = nan(1,nRuns);

%% ===== Load config & model =====
configQArmRL;
open_system(mdl);

%% ===== Load trained agents =====
load("TrainedAgents_Yaw_Ang_Hand.mat","agentYaw","agentAng");
agentYaw.UseExplorationPolicy = false;
agentAng.UseExplorationPolicy = false;

%% ===== Create environment =====
agentBlkYaw = mdl + "/RL Agent Yaw";
agentBlkAng = mdl + "/RL Agent Angles";
agentBlkHand= mdl + '/RL Agent Hand';

% Simulink Environment Multi-Agent
simEnv = rlSimulinkEnv(mdl, ...
    [agentBlkYaw, agentBlkAng, agentBlkHand], ...
    {obsInfoYaw,  obsInfoAng, obsInfoHand}, ...
    {actInfoYaw,  actInfoAng, actInfoHand});

simEnv.ResetFcn = @localResetFcn;

%% ===== Simulation parameters =====
Tf = 3;
maxSteps = ceil(Tf/Ts);
simOpts = rlSimulationOptions(MaxSteps=maxSteps);

%% ================= RUN LOOP =================
for i = 1:nRuns
    seed = baseSeed + i;
    rng(seed,'twister');

    fprintf("Run %d / %d | seed = %d\n", i, nRuns, seed);

    %% --- Run simulation ---
    simResult = sim([agentYaw, agentAng, agentHand], simEnv, simOpts);

    %% --- Read observations ---
    yawObs = simResult(1).Observation.YawObservations;
    angObs = simResult(2).Observation.AngObservations;

    yawData = yawObs.Data;
    angData = angObs.Data;
    time    = yawObs.Time;

    %% --- Joint angles ---
    ang1 = squeeze(yawData(2,1,:));   % yaw
    ang2 = squeeze(angData(3,1,:));   % shoulder
    ang3 = squeeze(angData(4,1,:));   % elbow
    ang4 = zeros(size(ang1));         % wrist FIXED TO 0

    %% --- Target from observations ---
    r  = angData(1,1,1);
    el = angData(2,1,1);
    az = yawData(1,1,1);

    target = [ ...
        r*cos(el)*cos(az); ...
        r*cos(el)*sin(az); ...
        r*sin(el)];

    %% --- EE trajectory (wrist = 0) ---
    nSteps = numel(time);
    eePos = zeros(3,nSteps);

    for k = 1:nSteps
        phi = [ang1(k); ang2(k); ang3(k); ang4(k)];
        [p4,~] = qarmForwardKinematics(phi);
        eePos(:,k) = p4;
    end

    %% --- Metrics ---
    errTraj = vecnorm(eePos - target,2,1);

    finalError(i) = errTraj(end);
    meanError(i)  = mean(errTraj);
    maxError(i)   = max(errTraj);

    threshold = 0.02; % 2 cm
    idx = find(errTraj < threshold,1);
    if ~isempty(idx)
        convTime(i) = time(idx);
    end
end

%% ================= PLOTS =================
figure('Name','Multi-Run Performance (Wrist = 0)','Color','w');

subplot(2,2,1); grid on;
bar(finalError);
xlabel('Run');
ylabel('Error (m)');
title('Final Position Error');

subplot(2,2,2); grid on;
plot(meanError,'o-','LineWidth',2); hold on;
plot(maxError,'s-','LineWidth',2);
xlabel('Run');
ylabel('Error (m)');
legend('Mean','Max');
title('Trajectory Errors');

subplot(2,2,3); grid on;
bar(convTime);
xlabel('Run');
ylabel('Time (s)');
title('Convergence Time (2 cm)');

subplot(2,2,4); grid on;
boxplot([finalError', meanError', maxError'], ...
    'Labels',{'Final','Mean','Max'});
ylabel('Error (m)');
title('Error Distributions');

sgtitle(sprintf('Performance over %d runs (Wrist fixed at 0)', nRuns));

disp("Multi-run simulation completed (wrist = 0).");
