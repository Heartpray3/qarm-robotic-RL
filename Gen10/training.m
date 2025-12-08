%% =================== TrainAgent.m ======================
clear; clc; close all;

%% --- Load Shared Config ---
configQArmRL;

%% --- Open and Initialize Environment ---
open_system(mdl);
% set_param(mdl,'SimulationMode','rapid-accelerator');

simEnv = rlSimulinkEnv(mdl,agentBlk,obsInfo,actInfo);
simEnv.ResetFcn = @localResetFcn;

%% --- Create TD3 Agent ---
rng(13);
agentOpts = rlTD3AgentOptions(...
    SampleTime = Ts, ...
    ExperienceBufferLength = 1e8, ...
    MiniBatchSize = 128);

agentOpts.LearningFrequency = 1;
agentOpts.MaxMiniBatchPerEpoch = 1;

agentOpts.ActorOptimizerOptions.LearnRate = 1e-4;
agentOpts.ActorOptimizerOptions.GradientThreshold = 1;
agentOpts.CriticOptimizerOptions(1).LearnRate = 1e-4;
agentOpts.CriticOptimizerOptions(2).LearnRate = 1e-4;
agentOpts.CriticOptimizerOptions(1).GradientThreshold = 1;
agentOpts.CriticOptimizerOptions(2).GradientThreshold = 1;

initOpts = rlAgentInitializationOptions(NumHiddenUnit = 64);
agent = rlTD3Agent(obsInfo,actInfo,initOpts,agentOpts);

%% --- Training Settings ---
Tf = 3; 
maxSteps = ceil(Tf/Ts);

trainOpts = rlTrainingOptions(...
    MaxEpisodes = 100, ...
    MaxStepsPerEpisode = maxSteps, ...
    ScoreAveragingWindowLength = 10, ...
    Verbose = false, ...
    Plots = "training-progress");

%% --- Train ---
x0 = 0;  
y0 = 0;  
z0 = 0;
stats = train(agent, simEnv, trainOpts);

%% --- Save Agent ---
save("TrainedAgent_RobotArm.mat","agent");
disp("Agent sauvegardé avec succès !");
