function in = localResetFcn(in)

    %% ========= Nbre d'échantillons =========
    N = 10000;

    %% ========= Grilles =========
    r_grid     = linspace(0,10,1000);
    theta_grid = linspace(-10,10,8000);
    phi_grid   = linspace(-10,10,9000);

    %% ========= PDF définies par l'utilisateur =========

    % --- Pour r ---
    pdf_r = r_grid.^2;

    % --- Pour phi ---
    a = 2.3;
    b = pi/2;
    pdf_phi = 0.5*(1+erf((phi_grid - b)/(a*sqrt(2)))) ...
            + 0.5*(1+erf((phi_grid + b)/(a*sqrt(2))));

    % --- Pour theta ---
    a_t = 50;
    b_t = pi/2;
    pdf_theta = 0.5*(1+erf((theta_grid - b_t)/(a_t*sqrt(2)))) ...
              + 0.5*(1+erf((theta_grid + b_t)/(a_t*sqrt(2))));

    %% ========= Intervalles de tirage =========
    ar = 0.15;  br = 1;
    aphi = -5.93;  bphi = 5.93;
    atheta = -2.97; btheta = 2.97;

    %% ========= Générateur de tirage tronqué =========
    function samples = sample_truncated(grid, pdf_vals, a, b, M)
        grid = grid(:);
        pdf_vals = pdf_vals(:);

        cdf = cumtrapz(grid, pdf_vals);
        cdf = cdf / cdf(end);

        U = rand(M,1) * (interp1(grid,cdf,b) - interp1(grid,cdf,a)) + interp1(grid,cdf,a);
        samples = interp1(cdf, grid, U);
    end

    %% ========= Tirages =========
    r_list     = sample_truncated(r_grid,     pdf_r,     ar,     br,     N);
    phi_list   = sample_truncated(phi_grid,   pdf_phi,   aphi,   bphi,   N);
    theta_list = sample_truncated(theta_grid, pdf_theta, atheta, btheta, N);

    r     = r_list(randi(N));
    phi   = phi_list(randi(N));
    theta = theta_list(randi(N));

    %% ========= Conversion en cartésien =========
    x0 = r * sin(phi) * cos(theta);
    y0 = r * sin(phi) * sin(theta);
    z0 = r * cos(phi);

    %% ========= Envoi aux variables Simulink =========
    in = setVariable(in, "x0", x0);
    in = setVariable(in, "y0", y0);
    in = setVariable(in, "z0", z0);

end
