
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
    x0 = r * sin(phi) * cos(theta);
    y0 = r * sin(phi) * sin(theta);
    z0 = r * cos(phi);

    % Injecter dans Simulink
    in = setVariable(in, "x0", x0);
    in = setVariable(in, "y0", y0);
    in = setVariable(in, "z0", z0);
end
