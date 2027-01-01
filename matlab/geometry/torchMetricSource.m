function S = torchMetricSource(P, divergence, c)
%TORCHMETRICSOURCE Pressure and inertial terms of curved local bases.
%   divergence{k} is the discrete divergence of unit vector k, one value
%   per cell, which keeps uniform rest states balanced.
d = c.dimension;
S = zeros(size(P));
rho = P(1, :);
p = P(end, :);
radial = divergence{1};
S(2, :) = p .* radial;
if strcmp(c.geometry, 'spherical')
    invr = radial / 2;
    S(2, :) = S(2, :) + rho .* sum(P(3:end-1, :).^2, 1) .* invr;
    if d >= 2
        cotr = divergence{2};
        S(3, :) = p .* cotr - rho .* P(2, :) .* P(3, :) .* invr;
        if d == 3
            S(3, :) = S(3, :) + rho .* P(4, :).^2 .* cotr;
            S(4, :) = -rho .* P(4, :) ...
                .* (P(2, :) .* invr + P(3, :) .* cotr);
        end
    end
elseif torchAzimuthalAxis(c) == 2
    S(2, :) = S(2, :) + rho .* P(3, :).^2 .* radial;
    S(3, :) = -rho .* P(2, :) .* P(3, :) .* radial;
end
end
