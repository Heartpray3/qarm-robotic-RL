% FOLDER LOADING
project_root = fileparts(mfilename('fullpath'));
simulation_folder = fullfile(project_root, '..', 'simulation');
addpath(genpath(project_root));
addpath(genpath(simulation_folder));

% SETUP
clearvars -except project_root simulation_folder; clc;
Simulink.sdi.clear;
rng(978653); % Fixed seed for reproducibility (Change to 'shuffle' for random)

config_script = fullfile(simulation_folder, 'configQArmRL.m');
if exist(config_script, 'file')
    fprintf('   Running configuration: configQArmRL.m\n');
    run(config_script);
else
    error('configQArmRL.m not found in simulation folder.');
end

config_script = fullfile(simulation_folder, 'configQArmRL.m');
if exist(config_script, 'file')
    fprintf('   Running configuration: configQArmRL.m\n');
    run(config_script);
else
    error('configQArmRL.m not found in simulation folder.');
end

% PARAMETERS
% num_iterations = 1; % Number of tests to execute
success_threshold = 0.05; % Success radius (meters)

% Metrics matrix
results_class = zeros(num_iterations, 4);
results_rl    = zeros(num_iterations, 4);

% Classical Constraints
theta_rand = (rand() * 140 - 70) * (pi/180);
r_rand     = 0.3 + (0.6 - 0.3) * rand();
target_x = r_rand * cos(theta_rand);
target_y = r_rand * sin(theta_rand);
target_z = 0.2 + (0.5 - 0.2) * rand();
pick_target = [target_x; target_y; target_z];
assignin('base', 'x0', target_x);
assignin('base', 'y0', target_y);
assignin('base', 'z0', target_z);

% Defined fixed positions
place = [-0.425; 0.5; 0.35];
home  = [0.45; 0; 0.49];
assignin('base', 'place', place);
assignin('base', 'home', home);

% RUN CLASSICAL CONTROL
fprintf('>> Running Classical Control Simulation...\n');

% Waypoints: Start -> Pick -> Pick (Wait) -> Place -> Place (Wait) -> Home
waypoints = [pick_target]';

% Classical Simulation Parameters
duration = 2.0;
num_waypoints = size(waypoints, 1);
total_sim_time_class = num_waypoints * duration + 0.001;

% Push variables to Workspace for Simulink
assignin('base', 'pick', pick_target);
assignin('base', 'place', place);
assignin('base', 'home', home);
assignin('base', 'waypoints', waypoints);
assignin('base', 'duration', duration);

try
    mdl_class = 'RandomStart_PickAndPlace';
    load_system(mdl_class);
    simOut_Class = sim(mdl_class, 'StopTime', num2str(total_sim_time_class));
    
    % Extract Data (Timeseries)
    ts_class = simOut_Class.position_classical;
    time_class = ts_class.Time;
    pos_class = ts_class.Data; % Nx3 matrix (x,y,z)
    
    fprintf('   Classical Simulation Complete.\n');
catch ME
    warning('Classical Simulation Failed: %s', ME.message);
    pos_class = []; time_class = [];
end

% RUN RL AGENT
fprintf('>> Running RL Agent Simulation...\n');
run(config_script)

% RL Configuration
% mdl_rl = "rlQArm";
% load_system(mdl_rl);
% set_param(mdl_rl, 'FastRestart', 'off');
load_system(mdl);
set_param(mdl, 'FastRestart', 'off');

% if ~exist('Ts', 'var')
%     Ts = 0.01; % Standard RL decision period
%     assignin('base', 'Ts', Ts);
% end

try
    agents_path = fullfile(model_folder, 'trained_agents', 'TrainedAgents_Yaw_Ang_Hand.mat');
    if ~exist(agents_path, 'file')
        agents_path = fullfile(model_folder, 'TrainedAgents_Yaw_Ang_Hand.mat');
    end
    load(agents_path, "agentYaw", "agentAng", "agentHand");
    % Disable exploration
    agentYaw.UseExplorationPolicy = false;
    agentAng.UseExplorationPolicy = false;
    agentHand.UseExplorationPolicy = false;

catch ME
    error('Could not load agents. Check file "TrainedAgents_Yaw_Ang_Hand.mat" location.');
end

% Multi-Agent Environment Setup:
agentBlkYaw  = mdl + '/RL Agent Yaw';
agentBlkAng  = mdl + '/RL Agent Angles';
agentBlkHand = mdl + '/RL Agent Hand';

simEnv = rlSimulinkEnv(mdl, ...
        [agentBlkYaw, agentBlkAng, agentBlkHand], ...
        {obsInfoYaw,  obsInfoAng, obsInfoHand}, ...
        {actInfoYaw,  actInfoAng, actInfoHand});
simEnv.ResetFcn = @(in) localResetFcn_Benchmark(in, pick_target);

% Run Simulation:
maxSteps = ceil(3/0.01); 
    simOpts = rlSimulationOptions('MaxSteps', maxSteps, 'NumSimulations', 1);

try
        simResult_RL = sim([agentYaw, agentAng, agentHand], simEnv, simOpts);
        % Data Extraction
        fprintf('   Extracting Multi-Agent Data...\n');
        yawObs  = simResult_RL(1).Observation.YawObservations;
        angObs  = simResult_RL(2).Observation.AngObservations;
        handObs = simResult_RL(3).Observation.HandObservations;
        yawData = yawObs.Data;
        angData = angObs.Data;
        handData = handObs.Data;
        ang1 = squeeze(yawData(2,1,:));  % Yaw
        ang2 = squeeze(angData(3,1,:));  % Shoulder
        ang3 = squeeze(angData(4,1,:));  % Elbow
        ang4 = squeeze(handData(1,1,:)); % Wrist
        
        % Reconstruct XYZ using Forward Kinematics
        num_steps = length(ang1);
        pos_r = zeros(num_steps, 3);
        for k = 1:num_steps
            phi = [ang1(k); ang2(k); ang3(k); ang4(k)];
            [p4_val, ~] = qarmForwardKinematics(phi);
            pos_r(k, :) = p4_val';
        end
        time_r = yawObs.Time;
        
        % RL Metrics
        dist_r = vecnorm(pos_r - pick_target', 2, 2);
        [min_err_r, idx_r] = min(dist_r);
        succ_idx_r = find(dist_r < success_threshold, 1);
        
        if ~isempty(succ_idx_r), time_val_r = time_r(succ_idx_r); else, time_val_r = NaN; end
        limit_r = max(idx_r, succ_idx_r);
        if isempty(limit_r), limit_r = length(pos_r); end
        path_r = sum(vecnorm(diff(pos_r(1:limit_r,:)), 2, 2));
        
        results_rl(iter, :) = [min_err_r, time_val_r, path_r, double(min_err_r < success_threshold)];
        
    catch ME
        fprintf(2, 'RL Simulation Failed: %s\n', ME.message);
        results_rl(iter, :) = [NaN, NaN, NaN, 0];
        pos_r = []; time_r = [];
    end
end

% ---------------------------------------------------------
% 4. COMPARISON METRICS & PLOTTING
% ---------------------------------------------------------

if ~isempty(pos_class) && ~isempty(pos_rl)
    fprintf('\n=================================================\n');
    fprintf(' COMPARISON RESULTS (Target: [%.2f, %.2f, %.2f])\n', pick_target);
    fprintf('=================================================\n');
    fprintf('| Metric                  | Classical     | Multi-Agent RL|\n');
    fprintf('|-------------------------|---------------|---------------|\n');
    fprintf('| Accuracy (Min Error)    | %6.2f mm      | %6.2f mm      |\n', results_class(1,1)*1000, results_rl(1,1)*1000);
    fprintf('| Time to Reach Target    | %6.2f s       | %6.2f s       |\n', results_class(1,2), results_rl(1,2));
    fprintf('| Path Length             | %6.2f m       | %6.2f m       |\n', results_class(1,3), results_rl(1,3));
    fprintf('=================================================\n');


figure('Name', 'Reach Task Comparison');
    
    % 3D Plot
    subplot(2,2, [1 3]);
    plot3(pick_target(1), pick_target(2), pick_target(3), 'mo', 'MarkerSize', 10, 'LineWidth', 3, 'DisplayName', 'Target'); hold on;
    plot3(pos_c(:,1), pos_c(:,2), pos_c(:,3), 'b-', 'LineWidth', 1.5, 'DisplayName', 'Classical');
    plot3(pos_r(:,1), pos_r(:,2), pos_r(:,3), 'r--', 'LineWidth', 1.5, 'DisplayName', 'Multi-Agent RL');
    grid on; axis equal; view(45, 30); legend('Location', 'best');
    title('3D Path Comparison');
    xlabel('X'); ylabel('Y'); zlabel('Z');
    
    % Error Plot
    subplot(2,2,2);
    plot(time_class, dist_c, 'b', 'LineWidth', 1.5); hold on;
    plot(time_r, dist_r, 'r--', 'LineWidth', 1.5);
    yline(success_threshold, 'k:', 'Success');
    grid on; legend('Classical', 'RL');
    xlabel('Time (s)'); ylabel('Error (m)');
    
    % Accuracy Bar
    subplot(2,2,4);
    bar([results_class(1,1)*1000, results_rl(1,1)*1000]);
    xticklabels({'Classical', 'RL'});
    ylabel('Final Error (mm)');
    title('Accuracy (Lower is Better)');
end

% ---------------------------------------------------------
% HELPER FUNCTIONS
% ---------------------------------------------------------
function in = localResetFcn_Benchmark(in, target_pos)
    % Overrides the RL reset function to use the specific target
    % passed from the benchmarking script.
    % 
    % x0 = target_pos(1);
    % y0 = target_pos(2);
    % z0 = target_pos(3);
    
    % Inject into RL Simulink Model workspace
    in = setVariable(in, "x0", x0);
    in = setVariable(in, "y0", y0);
    in = setVariable(in, "z0", z0);
end