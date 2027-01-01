function A = torchAdaptiveArea(c, k, position, lo, hi)
%TORCHADAPTIVEAREA Exact areas normal to k at a coordinate, one per row.
%   lo and hi bound the transverse extent of each face.
d = c.dimension;
w = hi - lo;
if strcmp(c.geometry, 'cartesian')
    A = prod(w(:, [1:k-1, k+1:d]), 2);
    return;
end
shell = (hi(:, 1).^2 - lo(:, 1).^2) / 2;
if strcmp(c.geometry, 'spherical')
    if d == 1
        A = 4*pi * position.^2;
        return;
    end
    azimuth = 2*pi;
    if d == 3
        azimuth = w(:, 3);
    end
    switch k
        case 1
            A = position.^2 .* (cos(lo(:, 2)) - cos(hi(:, 2))) .* azimuth;
        case 2
            A = shell .* sin(position) .* azimuth;
        otherwise
            A = shell .* w(:, 2);
    end
    return;
end
revolution = 1;
if torchAzimuthalAxis(c) == 0
    revolution = 2*pi;
end
if k == 1
    A = revolution * position .* prod(w(:, 2:end), 2);
elseif k == 2 && revolution > 1
    A = revolution * shell;
elseif k == 2
    A = prod(w(:, [1, 3:d]), 2);
else
    A = shell .* w(:, 2);
end
end
