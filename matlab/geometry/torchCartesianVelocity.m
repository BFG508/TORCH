function out = torchCartesianVelocity(c, V, X)
%TORCHCARTESIANVELOCITY Local velocity rows to three Cartesian rows.
%   X holds the logical cell centers, one column per cell.
d = c.dimension;
out = zeros(3, size(V, 2));
out(1:d, :) = V;
if strcmp(c.geometry, 'cartesian') || d == 1
    return;
end
v = out;
if strcmp(c.geometry, 'cylindrical') && d == 2
    out = [v(1, :); v(3, :); v(2, :)];
    return;
end
t = X(2, :);
if strcmp(c.geometry, 'spherical')
    phi = zeros(size(t));
    if d == 3
        phi = X(3, :);
    end
    planar = v(1, :) .* sin(t) + v(2, :) .* cos(t);
    out = [planar .* cos(phi) - v(3, :) .* sin(phi); ...
           planar .* sin(phi) + v(3, :) .* cos(phi); ...
           v(1, :) .* cos(t) - v(2, :) .* sin(t)];
else
    out(1:2, :) = [v(1, :) .* cos(t) - v(2, :) .* sin(t); ...
                   v(1, :) .* sin(t) + v(2, :) .* cos(t)];
end
end
