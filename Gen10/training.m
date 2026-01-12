%% =================== TrainAgent.m ======================
clear; clc; close all;

%% --- Load Shared Config ---
configQArmRL;

%% --- Open and Initialize Environment ---
open_system(mdl);
agentBlkYaw = mdl + '/RL Agent Yaw';
agentBlkAng = mdl + '/RL Agent Angles';
agentBlkHand= mdl + '/RL Agent Hand';

% Simulink Environment Multi-Agent
simEnv = rlSimulinkEnv(mdl, ...
    [agentBlkYaw, agentBlkAng, agentBlkHand], ...
    {obsInfoYaw,  obsInfoAng, obsInfoHand}, ...
    {actInfoYaw,  actInfoAng, actInfoHand});

simEnv.ResetFcn = @localResetFcn;

%% --- Create TD3 Agent ---
%% ========== 3) CREATE TD3 AGENTS =============
rng(13);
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

% Neural network size
initOptsYaw = rlAgentInitializationOptions(NumHiddenUnit = 32);
initOptsAng = rlAgentInitializationOptions(NumHiddenUnit = 64);
initOptsHand = rlAgentInitializationOptions(NumHiddenUnit = 64);
% Create agents
agentYaw = rlTD3Agent(obsInfoYaw, actInfoYaw, initOptsYaw, agentOpts);
agentAng = rlTD3Agent(obsInfoAng, actInfoAng, initOptsAng, agentOpts);
agentHand = rlTD3Agent(obsInfoHand, actInfoHand, initOptsHand, agentOpts);

%% ========== 4) TRAINING OPTIONS =============
Tf = 3; 
maxSteps = ceil(Tf/Ts);

trainOpts = rlTrainingOptions(...
    MaxEpisodes = 1500, ...
    MaxStepsPerEpisode = maxSteps, ...
    ScoreAveragingWindowLength = 50, ...
    Verbose = false, ...
    Plots = "training-progress", ...
    SaveAgentCriteria = "EpisodeReward", ...
    SaveAgentValue = 100);

%% ========== 5) TRAIN ALL AGENTS ============
disp("🚀 Training started...")
stats = train([agentYaw, agentAng, agentHand], simEnv, trainOpts);

%% ========== 6) SAVE TRAINED AGENTS ==========
save("TrainedAgents_Yaw_Ang_Hand.mat", "agentYaw", "agentAng", "agentHand");
disp("💾 Agents sauvegardés avec succès !");