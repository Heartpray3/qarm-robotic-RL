%% ===== PARAMETERS (same as in your reward function) =====
E_switch = 0.20;     % 20 cm
E_max    = 1.50;     % max error (m)

R_peak   = 100;      % reward near perfect
E_peak   = 1e-4;     % ~perfect error
R_switch = 0;        % reward at 20 cm
R_far    = -10;      % reward far away

%% ===== LINEAR PART (E >= E_switch) =====
m = (R_far - R_switch) / (E_max - E_switch);

%% ===== FIND k FOR EXPONENTIAL PART =====
fun = @(k) (-k * R_peak * exp(-k*E_switch) / ...
           (exp(-k*E_peak) - exp(-k*E_switch))) - m;

k = fzero(fun, 10);   % good initial guess

%% ===== EXP COEFFICIENTS =====
denom = (exp(-k*E_peak) - exp(-k*E_switch));
A = (R_peak - R_switch) / denom;
B = R_switch - A * exp(-k*E_switch);

%% ===== COMPUTE REWARD CURVE =====
E = linspace(0, E_max, 1000);
R = zeros(size(E));

for i = 1:length(E)
    if E(i) <= E_switch
        R(i) = A * exp(-k * E(i)) + B;
    else
        R(i) = R_switch + m * (E(i) - E_switch);
    end
end

R = max(R_far, min(R_peak, R));   % clamp

%% ===== PLOT =====
figure;
plot(E, R, 'LineWidth', 2);
grid on;
xlabel('Erreur E (m)');
ylabel('Reward ang');
title('Reward angulaire : linéaire loin / exponentiel proche');

xline(E_switch, '--r', '20 cm');
yline(0, '--k');

