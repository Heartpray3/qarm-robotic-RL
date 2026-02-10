% opening the model
mdl = "run_training";
open_system(mdl);

% defining the limits for each joint
yaw_joint_limit = 3;
shoulder_joint_limit = pi/2;
upper_elbow_joint_limit = 1.39;
lower_elbow_joint_limit = 1.74;
wrist_joint_limit = 3;

actLowerLimits = [-yaw_joint_limit; ...
                  -shoulder_joint_limit; ...
                  -lower_elbow_joint_limit; ...
                  -wrist_joint_limit];

actUpperLimits = [ yaw_joint_limit; ...
                   shoulder_joint_limit; ...
                   upper_elbow_joint_limit; ...
                   wrist_joint_limit];

Ts = 0.01;

% set randomness for reproducibility
rng(13)

% set observation and action
obsInfo = rlNumericSpec([13 1]);
actInfo = rlNumericSpec([4 1], ...
    'LowerLimit', actLowerLimits, ...
    'UpperLimit', actUpperLimits);

% create the RL agent
agentBlk = mdl + "/RL Agent";
simEnv = rlSimulinkEnv(mdl,agentBlk,obsInfo,actInfo);
simEnv.ResetFcn = @localResetFcn;



% setting agent options
agentOpts = rlTD3AgentOptions( SampleTime=Ts, ...
    ExperienceBufferLength=1e8, ...
    MiniBatchSize=128);
agentOpts.LearningFrequency = 1;
agentOpts.MaxMiniBatchPerEpoch = 1;

agentOpts.ActorOptimizerOptions.LearnRate = 1e-20;
agentOpts.ActorOptimizerOptions.GradientThreshold = 1;
agentOpts.CriticOptimizerOptions(1).LearnRate = 1e-20;
agentOpts.CriticOptimizerOptions(1).GradientThreshold = 1;
agentOpts.CriticOptimizerOptions(2).LearnRate = 1e-20;
agentOpts.CriticOptimizerOptions(2).GradientThreshold = 1;

% setting number of neurons in each hidden layer
initOpts = rlAgentInitializationOptions(NumHiddenUnit=256);
TD3agent = rlTD3Agent(obsInfo,actInfo,initOpts,agentOpts);


% defining training options
Tf = 3;
maxSteps = ceil(Tf/Ts);

trainOpts = rlTrainingOptions(...
    MaxEpisodes=1, ...
    MaxStepsPerEpisode=maxSteps, ...
    ScoreAveragingWindowLength= 10, ...
    Verbose= false, ...
    Plots="training-progress",...
    StopTrainingCriteria="AverageReward",...
    StopTrainingValue=inf);

 % create data logger
 % logger = rlDataLogger();
 % logger.EpisodeFinishedFcn = @localEpisodeFinishedFcn;
 % logger.LoggingOptions.LoggingDirectory = "SimulatedPendulumDataSet";

% training
doTD3Training = false;
if doTD3Training
    trainStats = train(TD3agent,...
        simEnv,trainOpts,Logger=logger);    
else
    load("savedTD3Agent.mat","TD3agent");
    % trainStats = train(TD3agent,...
    %      simEnv,trainOpts,Logger=logger);  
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


% function in = localResetFcn(in)
%     yaw0 = -3 + (2*3)*rand;
%     %yaw0 = 0;
%     shoulder0 = -pi/2 + (pi)*rand;
%     elbow0 = -1.74 + (1.39 - (-1.74))*rand;
%     wrist0 = -3 + (2*3)*rand;
%     %wrist0 = 0;
%     %gripper0 = -0.5 + (2*0.5)*rand;
%     gripper0 = 0;
% 
%     % set variables in workspace
%     in = setVariable(in, "yaw0", yaw0);
%     in = setVariable(in, "shoulder0", shoulder0);
%     in = setVariable(in, "elbow0", elbow0);
%     in = setVariable(in, "wrist0", wrist0);
%     in = setVariable(in, "gripper0", gripper0);
% end


function in = localResetFcn(in)
    % Rayon de la sphère
    maxRadius = 0.55;

    % Générer un point aléatoire avec x>0, z>0, y réel
    theta = pi*rand - pi/2;     % theta dans [-pi/2, pi/2] pour x>0, y libre
    cosPhi = rand;               % cos(phi) dans [0,1] pour z>0
    phi = acos(cosPhi);

    % Générer le rayon avec poids vers la surface
    r = maxRadius * sqrt(0.8 + 0.2*rand);

    % Coordonnées cartésiennes
    % x0 = r * sin(phi) * cos(theta);
    % y0 = r * sin(phi) * sin(theta);
    % z0 = r * cos(phi);

    x0 = 0.4;
    y0 = 0.4;
    z0 = 0.1;

    x0_set = [0.4, 0.4, 0.2, 0.1, 0.45,0.1,0.1,0.65]
    y0_set = [0.5, -0.45, 0.5, 0.6, 0.45,0.55,-0.55,0]
    z0_set = [0.1, 0.1, 0.1, 0.1, 0.4,0.2,0.2,0.055]
    indice = 3
    x0 = x0_set(indice)
    y0 = y0_set(indice)
    z0 = z0_set(indice)

    % Injecter dans Simulink
    in = setVariable(in, "x0", x0);
    in = setVariable(in, "y0", y0);
    in = setVariable(in, "z0", z0);
end



function dataToLog = localEpisodeFinishedFcn(data)
dataToLog = struct("data",data.Experience);




end