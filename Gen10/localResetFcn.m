function in = localResetFcn(in)

    x0 = [0.4, 0.4, 0.2, 0.1, 0.45,0.1,0.1,0.65];
    y0 = [0.5,-0.45,0.5,0.6,0.45,0.55,-0.55,0];
    z0 = [0.1,0.1,0.1,0.1,0.4,0.2,0.2,0.055];

    idx = randi(numel(x0));
    is_done = [false, false];

    in = setVariable(in, "isdone", is_done);
    in = setVariable(in,"x0",x0(idx));
    in = setVariable(in,"y0",y0(idx));
    in = setVariable(in,"z0",z0(idx));
end
