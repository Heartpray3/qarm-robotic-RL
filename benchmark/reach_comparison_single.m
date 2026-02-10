%  BENCHMARK: Classical vs. Multi-Agent RL

% 1. SETUP & CLEANUP
bdclose('all');
clearvars; clc;
Simulink.sdi.clear;
current_folder = fileparts(mfilename('fullpath'));
addpath(current_folder);
addpath(genpath(fullfile(current_folder, '..', 'simulation')));
fprintf('Working in: %s\n', current_folder);

% 2. CONFIGURATION
rng(978653); % Fixed seed for reproducibility
if exist('configQArmRL.m', 'file')
    fprintf('   Running configuration: configQArmRL.m\n');
    run('configQArmRL.m'); 
else
    error('File "configQArmRL.m" is missing!');
end

% PARAMETERS 
% ================================================
% YOU CAN ADJUST THE NUMBER OF ITERATIONS HERE
% ================================================
num_iterations = 1; % Set to 1 for plots, >1 for statistics 
success_threshold = 0.05; 

% Storage Matrices
results_class = zeros(num_iterations, 4);
results_rl    = zeros(num_iterations, 4);

% Fixed positions
place = [-0.425; 0.5; 0.35];
home  = [0.45; 0; 0.49];
assignin('base', 'place', place);
assignin('base', 'home', home);
fprintf('Starting Benchmark with %d iteration(s)...\n', num_iterations);

%  MAIN LOOP
for iter = 1:num_iterations
    
    fprintf('\n--- Iteration %d / %d ---\n', iter, num_iterations);

    % A. GENERATE RANDOM TARGET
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

    % B. RUN CLASSICAL CONTROL
    fprintf('   Running Classical Control...\n');
    waypoints = [pick_target]'; 
    duration = 2.0;
    total_sim_time_class = size(waypoints, 1) * duration + 0.001;
    assignin('base', 'waypoints', waypoints);
    assignin('base', 'duration', duration);
    
    try
        mdl_class = 'RandomStart_PickAndPlace';
        load_system(mdl_class);
        simOut_Class = sim(mdl_class, 'StopTime', num2str(total_sim_time_class));
        
        pos_c = simOut_Class.position_classical.Data;
        dist_c = vecnorm(pos_c - pick_target', 2, 2);
        [min_err_c, idx_c] = min(dist_c);
        succ_idx_c = find(dist_c < success_threshold, 1);
        
        if ~isempty(succ_idx_c), time_val_c = simOut_Class.position_classical.Time(succ_idx_c); else, time_val_c = NaN; end
        limit_c = max(idx_c, succ_idx_c);
        if isempty(limit_c), limit_c = length(pos_c); end
        path_c = sum(vecnorm(diff(pos_c(1:limit_c,:)), 2, 2));
        
        results_class(iter, :) = [min_err_c, time_val_c, path_c, double(min_err_c < success_threshold)];
        time_class = simOut_Class.position_classical.Time; % Save for plot (only last iter kept)
        
    catch ME
        warning('Classical Failed: %s', ME.message);
        results_class(iter, :) = [NaN, NaN, NaN, 0];
        pos_c = [];
    end
    
    % Pause to release ports between simulations
    % pause(2);

    % C. RUN MULTI-AGENT RL
    fprintf('   Running Multi-Agent RL...\n');
    run('configQArmRL.m');
    load_system(mdl); 
    set_param(mdl, 'FastRestart', 'off'); 

    % Load Agents
    try
        agent_file = fullfile('trained_agents', 'TrainedAgents_Yaw_Ang_Hand.mat');
        if ~exist(agent_file, 'file')
            if exist('TrainedAgents_Yaw_Ang_Hand.mat', 'file')
                agent_file = 'TrainedAgents_Yaw_Ang_Hand.mat';
            else
                 error('Agent file not found.');
            end
        end
        
        load(agent_file, 'agentYaw', 'agentAng', 'agentHand');
        
        % Disable Exploration
        agentYaw.UseExplorationPolicy = false;
        agentAng.UseExplorationPolicy = false;
        agentHand.UseExplorationPolicy = false;
        
    catch ME
        error('Agent Loading Failed: %s', ME.message);
    end

    % 4. Setup Environment
    agentBlkYaw  = mdl + '/RL Agent Yaw';
    agentBlkAng  = mdl + '/RL Agent Angles';
    agentBlkHand = mdl + '/RL Agent Hand';

    simEnv = rlSimulinkEnv(mdl, ...
        [agentBlkYaw, agentBlkAng, agentBlkHand], ...
        {obsInfoYaw,  obsInfoAng, obsInfoHand}, ...
        {actInfoYaw,  actInfoAng, actInfoHand});
        
    simEnv.ResetFcn = @(in) localResetFcn_Benchmark(in, pick_target);

    % 5. Run Simulation
    maxSteps = ceil(3/0.01); 
    simOpts = rlSimulationOptions('MaxSteps', maxSteps, 'NumSimulations', 1);

    try
        simResult_RL = sim([agentYaw, agentAng, agentHand], simEnv, simOpts);
        
        % 6. Extract Data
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
        
        % Forward Kinematics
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

% 4. REPORTS
% SINGLE RUN PLOTTING
if num_iterations == 1 && ~isempty(pos_c) && ~isempty(pos_r)
    fprintf('\n=================================================\n');
    fprintf(' SINGLE RUN RESULTS (Target: [%.2f, %.2f, %.2f])\n', pick_target);
    fprintf('=================================================\n');
    fprintf('| Metric                  | Classical     | Multi-Agent RL|\n');
    fprintf('|-------------------------|---------------|---------------|\n');
    fprintf('| Accuracy (Min Error)    | %6.2f mm      | %6.2f mm      |\n', results_class(1,1)*1000, results_rl(1,1)*1000);
    fprintf('| Time to Reach Target    | %6.2f s       | %6.2f s       |\n', results_class(1,2), results_rl(1,2));
    fprintf('| Path Length             | %6.2f m       | %6.2f m       |\n', results_class(1,3), results_rl(1,3));
    fprintf('=================================================\n');
    
    figure('Name', 'Reach Task Comparison');
    subplot(2,2, [1 3]);
    plot3(pick_target(1), pick_target(2), pick_target(3), 'mo', 'MarkerSize', 10, 'LineWidth', 3, 'DisplayName', 'Target'); hold on;
    plot3(pos_c(:,1), pos_c(:,2), pos_c(:,3), 'b-', 'LineWidth', 1.5, 'DisplayName', 'Classical');
    plot3(pos_r(:,1), pos_r(:,2), pos_r(:,3), 'r--', 'LineWidth', 1.5, 'DisplayName', 'Multi-Agent RL');
    grid on; axis equal; view(45, 30); legend('Location', 'best');
    title('3D Path Comparison'); xlabel('X'); ylabel('Y'); zlabel('Z');
    
    subplot(2,2,2);
    plot(time_class, dist_c, 'b', 'LineWidth', 1.5); hold on;
    plot(time_r, dist_r, 'r--', 'LineWidth', 1.5);
    yline(success_threshold, 'k:', 'Success');
    grid on; legend('Classical', 'RL'); xlabel('Time'); ylabel('Error (m)');
    
    subplot(2,2,4);
    bar([results_class(1,1)*1000, results_rl(1,1)*1000]);
    xticklabels({'Classical', 'RL'}); ylabel('Final Error (mm)'); title('Accuracy');

% MULTI-RUN STATISTICS
elseif num_iterations > 1
    avg_class = mean(results_class, 1, 'omitnan');
    avg_rl    = mean(results_rl, 1, 'omitnan');
    
    succ_rate_c = (sum(results_class(:,4)) / num_iterations) * 100;
    succ_rate_r = (sum(results_rl(:,4)) / num_iterations) * 100;
    
    fprintf('\n========================================================\n');
    fprintf(' MONTE CARLO RESULTS (Average over %d runs)\n', num_iterations);
    fprintf('========================================================\n');
    fprintf('| Metric                  | Classical     | Multi-Agent RL|\n');
    fprintf('|-------------------------|---------------|---------------|\n');
    fprintf('| Success Rate            | %6.1f %%       | %6.1f %%       |\n', succ_rate_c, succ_rate_r);
    fprintf('| Avg Accuracy (Error)    | %6.2f mm      | %6.2f mm      |\n', avg_class(1)*1000, avg_rl(1)*1000);
    fprintf('| Avg Time to Reach       | %6.2f s       | %6.2f s       |\n', avg_class(2), avg_rl(2));
    fprintf('| Avg Path Length         | %6.2f m       | %6.2f m       |\n', avg_class(3), avg_rl(3));
    fprintf('========================================================\n');
end

% HELPER FUNCTION
function in = localResetFcn_Benchmark(in, target_pos)
    in = setVariable(in, "x0", target_pos(1));
    in = setVariable(in, "y0", target_pos(2));
    in = setVariable(in, "z0", target_pos(3));
end