function out = torchMapPoints(c, P)
%TORCHMAPPOINTS Rows of three logical coordinates to Cartesian positions.
out = P;
d = c.dimension;
if strcmp(c.geometry, 'cartesian') || d == 1
    return;
end
r = P(:, 1);
theta = P(:, 2);
if strcmp(c.geometry, 'spherical')
    phi = P(:, 3) * (d == 3);
    out = [r .* sin(theta) .* cos(phi), r .* sin(theta) .* sin(phi), ...
           r .* cos(theta)];
elseif strcmp(c.geometry, 'cylindrical') && d == 2
    out = [r, zeros(size(r)), theta];
else
    out(:, 1:2) = [r .* cos(theta), r .* sin(theta)];
end
end
