% opening the model
mdl = "qarm_quick_start";
open_system(mdl);

% defining the limits for each joint
yaw_joint_limit = 3;
shoulder_joint_limit = pi/2;
upper_elbow_joint_limit = 1.39;
lower_elbow_joint_limit = 1.74;
wrist_joint_limit = 3;
gripper_voltage_limit = 0.5;

actLowerLimits = [-yaw_joint_limit; ...
                  -shoulder_joint_limit; ...
                  -lower_elbow_joint_limit; ...
                  -wrist_joint_limit; ...
                  0];

actUpperLimits = [ yaw_joint_limit; ...
                   shoulder_joint_limit; ...
                   upper_elbow_joint_limit; ...
                   wrist_joint_limit; ...
                   gripper_voltage_limit];

Ts = 0.002;

% set randomness for reproducibility
rng(12)

% set observation and action
obsInfo = rlNumericSpec([9 1]);
actInfo = rlNumericSpec([5 1], ...
    'LowerLimit', actLowerLimits, ...
    'UpperLimit', actUpperLimits);

% create the RL agent
agentBlk = mdl + "/RL Agent";
simEnv = rlSimulinkEnv(mdl,agentBlk,obsInfo,actInfo);
simEnv.ResetFcn = @localResetFcn;

% setting agent options
agentOpts = rlTD3AgentOptions( SampleTime=Ts, ...
    ExperienceBufferLength=1e6, ...
    MiniBatchSize=128);
agentOpts.LearningFrequency = 1;
agentOpts.MaxMiniBatchPerEpoch = 1;

agentOpts.ActorOptimizerOptions.LearnRate = 1e-4;
agentOpts.ActorOptimizerOptions.GradientThreshold = 1;
agentOpts.CriticOptimizerOptions(1).LearnRate = 1e-3;
agentOpts.CriticOptimizerOptions(1).GradientThreshold = 1;
agentOpts.CriticOptimizerOptions(2).LearnRate = 1e-3;
agentOpts.CriticOptimizerOptions(2).GradientThreshold = 1;

% setting number of neurons in each hidden layer
initOpts = rlAgentInitializationOptions(NumHiddenUnit=64);
TD3agent = rlTD3Agent(obsInfo,actInfo,initOpts,agentOpts);

% defining training options
Tf = 5;
maxSteps = ceil(Tf/Ts);

trainOpts = rlTrainingOptions(...
    MaxEpisodes=300, ...
    MaxStepsPerEpisode=maxSteps, ...
    ScoreAveragingWindowLength= 10, ...
    Verbose= false, ...
    Plots="training-progress",...
    StopTrainingCriteria="AverageReward",...
    StopTrainingValue=inf);

% create data logger
logger = rlDataLogger();
logger.EpisodeFinishedFcn = @localEpisodeFinishedFcn;
logger.LoggingOptions.LoggingDirectory = "SimulatedPendulumDataSet";

% training
doTD3Training = true;
if doTD3Training
    trainStats = train(TD3agent,...
        simEnv,trainOpts,Logger=logger);    
else
    load("rlQuanserQubeAgents.mat","TD3agent");
end

% evaluate agent
testingSeed = 1;
rng(testingSeed)

TD3agent.UseExplorationPolicy = false;

numTestEpisodes = 1;
simOpts = rlSimulationOptions(...
    MaxSteps=maxSteps,...
    Numsimulations=numTestEpisodes);

simResult = sim(TD3agent,simEnv,simOpts);

% extract signals.
simInfo = simResult(1).SimulationInfo(1);
yaw = get(simInfo.logsout,"yaw_wrapped");
shoulder = get(simInfo.logsout,"shoulder_wrapped");
elbow = get(simInfo.logsout,"elbow_wrapped");
wrist = get(simInfo.logsout,"wrist_wrapped");
gripper = get(simInfo.logsout,"gripper");

% plot values.
figure
tiledlayout(5,1)
nexttile
plot(yaw.Values); title("Yaw Angle")
nexttile
plot(shoulder.Values); title("Shoulder Angle")
nexttile
plot(elbow.Values); title("Elbow Angle")
nexttile
plot(wrist.Values); title("Wrist Angle")
nexttile
plot(gripper.Values); title("Gripper Voltage")


function in = localResetFcn(in)
    yaw0 = -3 + (2*3)*rand;
    %yaw0 = 0;
    shoulder0 = -pi/2 + (pi)*rand;
    elbow0 = -1.74 + (1.39 - (-1.74))*rand;
    wrist0 = -3 + (2*3)*rand;
    %wrist0 = 0;
    %gripper0 = -0.5 + (2*0.5)*rand;
    gripper0 = 0;

    % set variables in workspace
    in = setVariable(in, "yaw0", yaw0);
    in = setVariable(in, "shoulder0", shoulder0);
    in = setVariable(in, "elbow0", elbow0);
    in = setVariable(in, "wrist0", wrist0);
    in = setVariable(in, "gripper0", gripper0);
end

function dataToLog = localEpisodeFinishedFcn(data)
dataToLog = struct("data",data.Experience);
end