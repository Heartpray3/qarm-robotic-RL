%% ================= SimulateAgent.m =====================
clear; clc; close all;

%% --- Load Shared Config & Model ---
configRobotRL;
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
info = simResult(1).SimulationInfo;
yaw = get(info.logsout,"yaw_wrapped");
shoulder = get(info.logsout,"shoulder_wrapped");
elbow = get(info.logsout,"elbow_wrapped");
wrist = get(info.logsout,"wrist_wrapped");

%% --- Plot ---
figure;
tiledlayout(4,1)
nexttile, plot(yaw.Values);      title("Yaw")
nexttile, plot(shoulder.Values); title("Shoulder")
nexttile, plot(elbow.Values);    title("Elbow")
nexttile, plot(wrist.Values);    title("Wrist")
