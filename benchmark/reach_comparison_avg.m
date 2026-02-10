% SETUP
clear; clc;
Simulink.sdi.clear;
rng(78493); % Keep fixed seed so 'Random' is repeatable

% FOLDER LOADING
project_root = fileparts(mfilename('fullpath'));
simulation_folder = fullfile(project_root, '..', 'simulation');
addpath(genpath(project_root));
addpath(genpath(simulation_folder));

if exist(fullfile(simulation_folder, 'configQArmRL.m'), 'file')
        run(fullfile(simulation_folder, 'configQArmRL.m'));
else
        assignin('base', 'Ts', 0.01);
end

% CONFIGURATION
num_iterations = 5;       % Set to 1 for single test, >1 for average statistics
success_threshold = 0.05; % Success radius (meters)

% Storage for results
results_class = zeros(num_iterations, 4);
results_rl    = zeros(num_iterations, 4);

% Fixed positions
place = [-0.425; 0.5; 0.35];
home  = [0.45; 0; 0.49];
assignin('base', 'place', place);
assignin('base', 'home', home);

fprintf('>> Pre-loading RL Model and Agent...\n');

% B. Load Model & Apply Fixes
mdl_rl = "rlQArm";
load_system(mdl_rl);
set_param(mdl_rl, 'FastRestart', 'off'); % Disable to prevent HIL crash

% C. Load Agent
try
    load(fullfile(simulation_folder, 'savedTD3Agent.mat'), 'TD3agent');
catch
    error('Could not load savedTD3Agent.mat. Check simulation folder path.');
end

% D. Create Environment Object
yaw_lim = 3; shoulder_lim = pi/2; u_elbow_lim = 1.39; l_elbow_lim = 1.74; wrist_lim = 3;
actLowerLimits = [-yaw_lim; -shoulder_lim; -l_elbow_lim; -wrist_lim];
actUpperLimits = [ yaw_lim;  shoulder_lim;  u_elbow_lim;  wrist_lim];
obsInfo = rlNumericSpec([13 1]);
actInfo = rlNumericSpec([4 1], 'LowerLimit', actLowerLimits, 'UpperLimit', actUpperLimits);
agentBlk = mdl_rl + "/RL Agent";

% E. Simulation Options
TD3agent.UseExplorationPolicy = false;
maxSteps = ceil(3/0.01); 
simOpts = rlSimulationOptions('MaxSteps', maxSteps, 'NumSimulations', 1);

fprintf('   RL Assets Loaded.\n');

fprintf('Starting Benchmark with %d iteration(s)...\n', num_iterations);

% LOOP
for iter = 1:num_iterations
    
    if num_iterations > 1
        fprintf('--- Iteration %d / %d ---\n', iter, num_iterations);
    end

    % GENERATE RANDOM TARGET
    theta_rand = (rand() * 140 - 70) * (pi/180);
    r_rand     = 0.3 + (0.6 - 0.3) * rand();
    tx = r_rand * cos(theta_rand);
    ty = r_rand * sin(theta_rand);
    tz = 0.2 + (0.5 - 0.2) * rand();
    pick_target = [tx; ty; tz];
    assignin('base', 'pick', pick_target);
    assignin('base', 'x0', tx);
    assignin('base', 'y0', ty);
    assignin('base', 'z0', tz);

    % -----------------------------------------------------
    % RUN CLASSICAL CONTROL
    % -----------------------------------------------------
    if num_iterations == 1, fprintf('>> Running Classical Control...\n'); end
    
    random_start = [0.4; 0.0; 0.4]; 
    waypoints = [pick_target]'; % Reach task only
    duration = 2.0;
    num_waypoints = size(waypoints, 1);
    total_sim_time_class = num_waypoints * duration + 0.001;
    
    assignin('base', 'waypoints', waypoints);
    assignin('base', 'duration', duration);
    
    try
        mdl_class = 'RandomStart_PickAndPlace';
        load_system(mdl_class);
        simOut_Class = sim(mdl_class, 'StopTime', num2str(total_sim_time_class));
        
        ts_class = simOut_Class.position_classical;
        time_c = ts_class.Time;
        pos_c  = ts_class.Data;
        
        % Metrics
        dist_c = vecnorm(pos_c - pick_target', 2, 2);
        [min_err_c, idx_c] = min(dist_c);
        
        succ_idx_c = find(dist_c < success_threshold, 1);
        if ~isempty(succ_idx_c), time_val_c = time_c(succ_idx_c); else, time_val_c = NaN; end
        
        % Calculate path length up to success (or end)
        limit_c = max(idx_c, succ_idx_c);
        if isempty(limit_c), limit_c = length(pos_c); end
        path_c = sum(vecnorm(diff(pos_c(1:limit_c,:)), 2, 2));
        
        is_succ_c = min_err_c < success_threshold;
        
        results_class(iter, :) = [min_err_c, time_val_c, path_c, double(is_succ_c)];
        
    catch ME
        warning('Classical Failed: %s', ME.message);
        results_class(iter, :) = [NaN, NaN, NaN, 0];
        pos_c = []; % Prevent plotting
    end
    
    pause(2);

    if exist(fullfile(model_folder, 'configQArmRL.m'), 'file')
        run(fullfile(model_folder, 'configQArmRL.m'));
    else
        assignin('base', 'Ts', 0.01);
    end
    if exist('simEnv', 'var'), clear simEnv; end

    % -----------------------------------------------------
    % RUN RL AGENT
    % -----------------------------------------------------
    if num_iterations == 1, fprintf('>> Running RL Agent...\n'); end

    mdl_rl = "rlQArm";
    load_system(mdl_rl);
    set_param(mdl_rl, 'FastRestart', 'off');


% Run Agent
    try
        if exist('simEnv', 'var'), clear simEnv; end
        agentBlk = mdl_rl + "/RL Agent";
        simEnv = rlSimulinkEnv(mdl_rl, agentBlk, obsInfo, actInfo);
        % Override Reset
        simEnv.ResetFcn = @(in) localResetFcn_Benchmark(in, pick_target);
        simResult_RL = sim(TD3agent, simEnv, simOpts);
        
        % --- ROBUST DATA RECOVERY STRATEGY ---
        % (Because HIL Drivers break standard logging)
        
        signalFound = false;
        
        % Method A: Try SDI
        runIDs = Simulink.sdi.getAllRunIDs;
        if ~isempty(runIDs)
            runData = Simulink.sdi.getRun(runIDs(end));
            signalID = runData.getSignalIDsByName('position_RL');
            if ~isempty(signalID)
                sigData = runData.getSignal(signalID(1));
                time_r = sigData.Values.Time;
                pos_r  = sigData.Values.Data;
                signalFound = true;
            end
        end
        
        % Method B: Recover from Agent Observations
        if ~signalFound
            % fprintf('   Recovering data from Agent memory...\n');
            obsStruct = simResult_RL.Observation;
            fn = fieldnames(obsStruct);
            rawObs = obsStruct.(fn{1}).Data;
            
            % Fix Dimensions
            if ndims(rawObs) == 3, rawObs = squeeze(rawObs); end
            if size(rawObs, 1) == 13, rawObs = rawObs'; end
            
            % Extract Angles (First 4 columns) & Calculate FK
            angles = rawObs(:, 1:4);
            pos_r = zeros(size(angles, 1), 3);
            for k = 1:size(angles, 1)
                [p4_val, ~] = qarmForwardKinematics(angles(k,:)');
                pos_r(k, :) = p4_val';
            end
            time_r = (0:size(pos_r,1)-1)' * 0.01;
        end
        
        % Metrics
        dist_r = vecnorm(pos_r - pick_target', 2, 2);
        [min_err_r, idx_r] = min(dist_r);
        
        succ_idx_r = find(dist_r < success_threshold, 1);
        if ~isempty(succ_idx_r), time_val_r = time_r(succ_idx_r); else, time_val_r = NaN; end
        
        limit_r = max(idx_r, succ_idx_r);
        if isempty(limit_r), limit_r = length(pos_r); end
        path_r = sum(vecnorm(diff(pos_r(1:limit_r,:)), 2, 2));
        
        is_succ_r = min_err_r < success_threshold;
        
        results_rl(iter, :) = [min_err_r, time_val_r, path_r, double(is_succ_r)];
        
    catch ME
        % --- DETAILED ERROR PRINTING ---
        fprintf(2, '\n!!! RL FAILED on Iteration %d !!!\n', iter);
        fprintf(2, 'Top Error: %s\n', ME.message);
        
        % Print hidden causes
        if ~isempty(ME.cause)
            fprintf(2, 'Caused by:\n');
            for k = 1:length(ME.cause)
                fprintf(2, '   -> %s\n', ME.cause{k}.message);
            end
        end
        fprintf('\n');
        
        results_rl(iter, :) = [NaN, NaN, NaN, 0];
    end
end

% ---------------------------------------------------------
% 4. REPORTING & PLOTTING
% ---------------------------------------------------------

if num_iterations == 1
    % --- SINGLE RUN REPORT ---
    fprintf('\n=================================================\n');
    fprintf(' SINGLE RUN RESULTS (Target: [%.2f, %.2f, %.2f])\n', pick_target);
    fprintf('=================================================\n');
    fprintf('| Metric                  | Classical     | RL Agent      |\n');
    fprintf('|-------------------------|---------------|---------------|\n');
    fprintf('| Accuracy (Min Error)    | %6.2f mm      | %6.2f mm      |\n', results_class(1,1)*1000, results_rl(1,1)*1000);
    fprintf('| Time to Reach Target    | %6.2f s       | %6.2f s       |\n', results_class(1,2), results_rl(1,2));
    fprintf('| Path Length             | %6.2f m       | %6.2f m       |\n', results_class(1,3), results_rl(1,3));
    fprintf('=================================================\n');
    
    if ~isempty(pos_c) && ~isempty(pos_r)
        % Plotting (Only for Single Run)
        figure('Name', 'Reach Task Comparison');
        subplot(2,2, [1 3]);
        plot3(pick_target(1), pick_target(2), pick_target(3), 'go', 'MarkerSize', 10, 'LineWidth', 3, 'DisplayName', 'Target'); hold on;
        plot3(pos_c(:,1), pos_c(:,2), pos_c(:,3), 'b-', 'LineWidth', 1.5, 'DisplayName', 'Classical');
        plot3(pos_r(:,1), pos_r(:,2), pos_r(:,3), 'r--', 'LineWidth', 1.5, 'DisplayName', 'RL Agent');
        grid on; axis equal; view(45, 30); legend('Location', 'best');
        title('3D Path Comparison');
        
        subplot(2,2,2);
        plot(time_c, dist_c, 'b', 'LineWidth', 1.5); hold on;
        plot(time_r, dist_r, 'r--', 'LineWidth', 1.5);
        yline(success_threshold, 'k:', 'Success');
        grid on; legend('Classical', 'RL');
        xlabel('Time'); ylabel('Error (m)');
        
        subplot(2,2,4);
        bar([results_class(1,1)*1000, results_rl(1,1)*1000]);
        xticklabels({'Classical', 'RL'});
        ylabel('Final Error (mm)');
        title('Accuracy (Lower is Better)');
    end
    
else
    % --- AGGREGATE REPORT (Monte Carlo) ---
    avg_class = mean(results_class, 1, 'omitnan');
    avg_rl    = mean(results_rl, 1, 'omitnan');
    
    succ_rate_c = (sum(results_class(:,4)) / num_iterations) * 100;
    succ_rate_r = (sum(results_rl(:,4)) / num_iterations) * 100;
    
    fprintf('\n========================================================\n');
    fprintf(' MONTE CARLO RESULTS (Average over %d runs)\n', num_iterations);
    fprintf('========================================================\n');
    fprintf('| Metric                  | Classical     | RL Agent      |\n');
    fprintf('|-------------------------|---------------|---------------|\n');
    fprintf('| Success Rate            | %6.1f %%       | %6.1f %%       |\n', succ_rate_c, succ_rate_r);
    fprintf('| Avg Accuracy (Error)    | %6.2f mm      | %6.2f mm      |\n', avg_class(1)*1000, avg_rl(1)*1000);
    fprintf('| Avg Time to Reach       | %6.2f s       | %6.2f s       |\n', avg_class(2), avg_rl(2));
    fprintf('| Avg Path Length         | %6.2f m       | %6.2f m       |\n', avg_class(3), avg_rl(3));
    fprintf('========================================================\n');
end

% ---------------------------------------------------------
% HELPER FUNCTIONS
% ---------------------------------------------------------
function in = localResetFcn_Benchmark(in, target_pos)
    in = setVariable(in, "x0", target_pos(1));
    in = setVariable(in, "y0", target_pos(2));
    in = setVariable(in, "z0", target_pos(3));
end