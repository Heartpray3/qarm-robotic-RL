%% =================== TrainAgent.m ======================
clear; clc; close all;

%% --- Load Shared Config ---
configQArmRL;   % doit définir : mdl, Ts, obsInfo*, actInfo*
mdl = "qArm_reverse_kin"; 
%% --- Open and Initialize Environment ---
open_system(mdl);

agentBlkYaw = mdl + '/RL Agent Yaw';
agentBlkAng = mdl + '/RL Agent Angles';

% Multi-agent Simulink environment
simEnv = rlSimulinkEnv( ...
    mdl, ...
    [agentBlkYaw, agentBlkAng], ...
    {obsInfoYaw, obsInfoAng}, ...
    {actInfoYaw, actInfoAng});

simEnv.ResetFcn = @localResetFcn;

%% --- Create TD3 Agents ---
rng(13);

agentOpts = rlTD3AgentOptions( ...
    SampleTime = Ts, ...
    ExperienceBufferLength = 1e6, ...
    MiniBatchSize = 256);

agentOpts.ActorOptimizerOptions.LearnRate = 1e-4;
agentOpts.ActorOptimizerOptions.GradientThreshold = 10;

agentOpts.CriticOptimizerOptions(1).LearnRate = 3e-4;
agentOpts.CriticOptimizerOptions(2).LearnRate = 3e-4;
agentOpts.CriticOptimizerOptions(1).GradientThreshold = 10;
agentOpts.CriticOptimizerOptions(2).GradientThreshold = 10;

agentOpts.LearningFrequency = 8;
agentOpts.MaxMiniBatchPerEpoch = 4;

% Network sizes
initOptsYaw = rlAgentInitializationOptions(NumHiddenUnit = 32);
initOptsAng = rlAgentInitializationOptions(NumHiddenUnit = 64);

agentYaw = rlTD3Agent(obsInfoYaw, actInfoYaw, initOptsYaw, agentOpts);
agentAng = rlTD3Agent(obsInfoAng, actInfoAng, initOptsAng, agentOpts);

%% --- Training Options ---
maxSteps = 100;        % ajuste selon ta tâche
maxEpisodes = 4500;    % ton objectif final

trainOpts = rlTrainingOptions( ...
    MaxEpisodes = maxEpisodes, ...
    MaxStepsPerEpisode = maxSteps, ...
    ScoreAveragingWindowLength = 100, ...
    Verbose = false, ...
    Plots = "training-progress", ...
    UseParallel = false ...
    );
%% --- Train ---
disp("🚀 Training started...")
stats = train([agentYaw, agentAng], simEnv, trainOpts);

%% --- Save Final Agents ---
save("TrainedAgents_Yaw_Ang.mat", "agentYaw", "agentAng", "stats");
disp("💾 Agents saved successfully.");
