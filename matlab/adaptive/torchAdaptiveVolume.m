function V = torchAdaptiveVolume(c, lo, hi)
%TORCHADAPTIVEVOLUME Exact volumes of logical boxes (one per row).
d = c.dimension;
w = hi - lo;
if strcmp(c.geometry, 'cartesian')
    V = prod(w, 2);
    return;
end
if strcmp(c.geometry, 'spherical')
    V = (hi(:, 1).^3 - lo(:, 1).^3) / 3;
    if d == 1
        V = 4*pi * V;
    else
        V = V .* (cos(lo(:, 2)) - cos(hi(:, 2)));
        if d == 2
            V = 2*pi * V;
        else
            V = V .* w(:, 3);
        end
    end
    return;
end
V = (hi(:, 1).^2 - lo(:, 1).^2) / 2 .* prod(w(:, 2:end), 2);
if torchAzimuthalAxis(c) == 0
    V = 2*pi * V;
end
end
