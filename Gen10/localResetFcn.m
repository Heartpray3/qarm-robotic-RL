function in = localResetFcn(in)

%génère des valeurs initiales aléatoires selon des pdf personnalisées.

N = 10000;

% Intervalles limites des paramètres r, phi, theta, en m et rad (coordonnées sphériques)
ar = 0.29; br = 0.70;
aphi= -2,96; bphi = 2,96;
atheta = 0.17; btheta = 1.35;

r_grid = linspace(ar,br,10000);
theta_grid = linspace(atheta,btheta,8000);
phi_grid = linspace(aphi,bphi,9000);



% ------ DENSITES------ A ADAPTER
% ------ Pour r ------
pdf_r = r_grid;

% ------ Pour phi ------
%paramètres
a = 1.5;
b = pi/2;
%densité
pdf_phi = exp(-(phi_grid-b).^2/a^2) + exp(-(phi_grid+b).^2/a^2);

%------ Pour teta ------
%paramètres
a_t = 50;
b_t = pi/2;

%densité
pdf_theta = exp(-(theta_grid-b).^2/a_t^2) + exp(-(theta_grid+b).^2/a_t^2);



% --- fonction de génération des valeurs aléatoires :
    function samples = sample_truncated(grid, pdf_vals, a, b, M)
        % grid, pdf_vals can be row/column; ensure column
        grid = grid(:);
        pdf_vals = pdf_vals(:);
        N = numel(grid);

        % Calcul CDF (intégration nnumérique avec cumtrapz (trapèzes))
        cdf = cumtrapz(grid, pdf_vals);
        if cdf(end) == 0
            error('PDF uniformément nulle');
        end
        cdf = cdf / cdf(end);   % normalise
        % Keep only region where pdf>0 to avoid long flat plateaus (optional)
        pos = pdf_vals > 0;
        if any(pos)
            first = find(pos,1,'first');
            last  = find(pos,1,'last');
            grid = grid(first:last);
            cdf = cdf(first:last);
        else
            %   if pdf all zeros, keep full grid (will error later)
        end

        % Ensure column vectors
        grid = grid(:);
        cdf  = cdf(:);

        % Sort (should already be sorted but safe)
        [cdf_s, idx] = sort(cdf);
        grid_s = grid(idx);

        % Remove duplicates / plateaus: keep first occurrence of each unique cdf
        % Use a tolerance to catch near-duplicates due to numerical noise
        tol = 1e-12;
        diffs = [Inf; diff(cdf_s)];
        keep = diffs > tol;
        if sum(keep) < 2
            error('CDF has not enough distinct points after cleaning');
        end
        cdf_u = cdf_s(keep);
        grid_u = grid_s(keep);

        % Final monotonicity check
        if any(diff(cdf_u) <= 0)
            error('CDF is not strictly increasing after cleanup');
        end

        % Compute Fa,Fb (ensure a,b within grid range to avoid large extrapolation)
        Fa = interp1(grid_u, cdf_u, a, 'linear', 'extrap');
        Fb = interp1(grid_u, cdf_u, b, 'linear', 'extrap');
        if ~(Fa < Fb)
            error('Invalid interval or zero probability in [a,b] (Fa=%g, Fb=%g)', Fa, Fb);
        end

        % Draw U uniformly in [Fa,Fb]
        U = rand(M,1) * (Fb - Fa) + Fa;

        % Invert CDF: interp1 requires unique, increasing cdf_u
        samples = interp1(cdf_u, grid_u, U, 'linear', 'extrap');
    end


% --- tirages ---
r_list= sample_truncated(r_grid, pdf_r, ar, br, N);
phi_list = sample_truncated(phi_grid, pdf_phi, aphi, bphi, N);
theta_list = sample_truncated(theta_grid, pdf_theta, atheta, btheta, N);

% Coordonnées cartésiennes

 r     = r_list(randi(N))
 phi   = phi_list(randi(N))
 theta = theta_list(randi(N))

x0 = r * sin(theta) * cos(phi);
y0 = r * sin(theta) * sin(phi);
z0 = r * cos(theta);

%Enregistrement de la position cible pour chaque épisode
fname = 'targets.csv';
fid = fopen(fname, 'a');
if fid == -1
    warning('Impossible d''ouvrir %s pour écriture.', fname);
else
    fprintf(fid, '%.8g,%.8g,%.8g\n', x0, y0, z0);
    fclose(fid);
end

in = setVariable(in, 'x0', x0);
in = setVariable(in, 'y0', y0);
in = setVariable(in, 'z0', z0);

end
