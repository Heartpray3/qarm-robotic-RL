function in = localResetFcn(in)

    R1   = 0.25;
    R2   = 0.70;
    Rmax = 0.70;
    zMin = 0.05;

    angMin = deg2rad(-150);
    angMax = deg2rad( 150);

    % Rayon XY max faisable à cause de zMin
    R2_eff = min(R2, sqrt(Rmax^2 - zMin^2));

    % (x,y) uniforme en aire dans l'anneau faisable
    r_xy = sqrt(R1^2 + (R2_eff^2 - R1^2)*rand());
    ang  = angMin + (angMax - angMin)*rand();

    x0 = r_xy*cos(ang);
    y0 = r_xy*sin(ang);

    % z dans l'intervalle autorisé par la sphère
    zMax = sqrt(Rmax^2 - r_xy^2);
    z0   = zMin + (zMax - zMin)*rand();

    in = setVariable(in,"x0",x0);
    in = setVariable(in,"y0",y0);
    in = setVariable(in,"z0",z0);
end
