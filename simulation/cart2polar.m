function sph = cart2polar(cart)
    % cart2sph_vec : Convertit [x y z] -> [r azimuth elevation]
    %
    % Input  : cart = [x y z]
    % Output : sph  = [r azimuth elevation]
    %
    % - azimuth   : angle dans le plan XY
    % - elevation : angle par rapport au plan XY

    x = cart(1);
    y = cart(2);
    z = cart(3);

    r = sqrt(x^2 + y^2 + z^2);
    azimuth = atan2(y, x);
    elevation = atan2(z, sqrt(x^2 + y^2));

    sph = [r; azimuth; elevation];
end
