%% ================= SimulateAgents.m =====================
clear; clc; close all;

rng(10);
%% --- Load Shared Config & Model ---
configQArmRL;
mdl = "qArm_reverse_kin";
open_system(mdl);

load("TrainedAgents_Yaw_Ang.mat", "agentAng");

agentAng.UseExplorationPolicy = false;

agentBlkAng = mdl + '/RL Agent Angles';

simEnv = rlSimulinkEnv(mdl, ...
    agentBlkAng, ...
    obsInfoAng, ...
    actInfoAng);

simEnv.ResetFcn = @localResetFcn;

simOpts = rlSimulationOptions(MaxSteps=300);

simResult = sim(agentAng, simEnv, simOpts);
