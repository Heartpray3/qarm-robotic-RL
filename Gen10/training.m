%% =================== Train_resume_checkpoint.m ======================
clear; clc; close all;

%% --- Load Shared Config ---
configQArmRL;

%% --- Settings ---
Tf = 10;
maxSteps = 300;                 % tes steps/episode
MaxEpisodesTotal = 1500;          % total que tu vises
ckptDir = fullfile(pwd,"autosave_agents");
if ~exist(ckptDir,"dir"), mkdir(ckptDir); end

%% --- Open and Initialize Environment ---
open_system(mdl);
agentBlkYaw = mdl + '/RL Agent Yaw';
agentBlkAng = mdl + '/RL Agent Angles';

simEnv = rlSimulinkEnv(mdl, ...
    [agentBlkYaw, agentBlkAng], ...
    {obsInfoYaw,  obsInfoAng}, ...
    {actInfoYaw,  actInfoAng});
simEnv.ResetFcn = @localResetFcn;

%% --- Create (or Load) Agents ---
rng(13);

agentOpts = rlTD3AgentOptions(...
    SampleTime = Ts, ...
    ExperienceBufferLength = 1e6, ...
    MiniBatchSize = 256);

agentOpts.ActorOptimizerOptions.LearnRate = 1e-4;
agentOpts.ActorOptimizerOptions.GradientThreshold = 10;
agentOpts.CriticOptimizerOptions(1).LearnRate = 3e-4;
agentOpts.CriticOptimizerOptions(2).LearnRate = 3e-4;
agentOpts.CriticOptimizerOptions(1).GradientThreshold = 10;
agentOpts.CriticOptimizerOptions(2).GradientThreshold = 10;
agentOpts.LearningFrequency = 4;
agentOpts.MaxMiniBatchPerEpoch = 8;

initOptsYaw = rlAgentInitializationOptions(NumHiddenUnit = 64);
initOptsAng = rlAgentInitializationOptions(NumHiddenUnit = 128);

% Agents "neufs" (au cas où aucun checkpoint)
agentYaw = rlTD3Agent(obsInfoYaw, actInfoYaw, initOptsYaw, agentOpts);
agentAng = rlTD3Agent(obsInfoAng, actInfoAng, initOptsAng, agentOpts);

% --- Try to resume from latest checkpoint ---
[agentYaw, agentAng, startEpisode] = localLoadLatestCheckpoint(ckptDir, agentYaw, agentAng);

fprintf("▶️ Resume starting at episode %d / %d\n", startEpisode, MaxEpisodesTotal);

%% --- Train in chunks so you can resume after crashes ---
% Ici on entraîne "jusqu'à la fin", mais si crash -> emergency save.
% On fait un seul appel train() (donc 1 seul training-progress) par "run".
episodesRemaining = MaxEpisodesTotal - startEpisode + 1;
if episodesRemaining <= 0
    disp("✅ Training already completed based on checkpoints.");
    return;
end

trainOpts = rlTrainingOptions(...
    MaxEpisodes = episodesRemaining, ...
    MaxStepsPerEpisode = maxSteps, ...
    ScoreAveragingWindowLength = 75, ...
    Verbose = false, ...
    Plots = "training-progress", ...
    SaveAgentCriteria = "EpisodeCount", ...   % checkpoint à chaque épisode
    SaveAgentValue = 1, ...
    SaveAgentDirectory = ckptDir);

disp("🚀 Training started...")

try
    stats = train([agentYaw, agentAng], simEnv, trainOpts);

    % Save final
    save(fullfile(ckptDir,"FINAL_TrainedAgents.mat"),"agentYaw","agentAng","stats");
    disp("💾 Final agents saved (FINAL_TrainedAgents.mat).");

catch ME
    % Emergency save (agents in memory)
    ts = datestr(now,"yyyymmdd_HHMMSS");
    emergencyFile = fullfile(ckptDir, "EMERGENCY_"+string(ts)+".mat");
    save(emergencyFile,"agentYaw","agentAng");
    fprintf(2, "❌ Training crashed. Emergency saved: %s\n", emergencyFile);
    fprintf(2, "➡️ Fix Quanser, then rerun this script to resume from latest checkpoint.\n");
    rethrow(ME);
end


%% =================== Local helper functions ===================

function [agentYaw, agentAng, startEpisode] = localLoadLatestCheckpoint(ckptDir, agentYaw, agentAng)
% Find latest saved agent file in SaveAgentDirectory and load it.
% The RL toolbox saves files with a naming pattern; we just pick the newest .mat.

    files = dir(fullfile(ckptDir,"*.mat"));
    if isempty(files)
        startEpisode = 1;
        return;
    end

    % Ignore FINAL / EMERGENCY when selecting the resume point (optional)
    keep = true(size(files));
    for k=1:numel(files)
        nm = files(k).name;
        if contains(nm,"FINAL") || contains(nm,"EMERGENCY")
            keep(k) = false;
        end
    end
    files = files(keep);

    if isempty(files)
        startEpisode = 1;
        return;
    end

    % Pick newest by datenum
    [~, idx] = max([files.datenum]);
    latest = fullfile(ckptDir, files(idx).name);

    S = load(latest);

    % Depending on MATLAB version, saved variables names differ.
    % Common cases:
    % - saved_agent
    % - agent
    % - agentYaw/agentAng (if you saved them yourself)
    %
    % We'll try a few possibilities safely.

    if isfield(S,"agentYaw") && isfield(S,"agentAng")
        agentYaw = S.agentYaw;
        agentAng = S.agentAng;
    elseif isfield(S,"saved_agent")
        % For multi-agent, saved_agent might be an array/cell
        sa = S.saved_agent;
        try
            agentYaw = sa(1);
            agentAng = sa(2);
        catch
            try
                agentYaw = sa{1};
                agentAng = sa{2};
            catch
                % fallback: keep original
            end
        end
    elseif isfield(S,"agent")
        a = S.agent;
        try
            agentYaw = a(1);
            agentAng = a(2);
        catch
            try
                agentYaw = a{1};
                agentAng = a{2};
            catch
            end
        end
    end

    % Best effort to infer episode number from filename
    startEpisode = 1;
    % If your saved files include episode in name, you can parse it here
end
