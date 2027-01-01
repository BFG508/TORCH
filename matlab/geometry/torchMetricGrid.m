function G = torchMetricGrid(c)
%TORCHMETRICGRID Exact volumes and face areas of a uniform logical grid.
%   G.axes{k}        face coordinates along axis k
%   G.volume         cell volumes, x fastest
%   G.area{k}        areas of the faces normal to k, x fastest
%   G.divergence{k}  discrete divergence of unit vector k (curved grids)
d = c.dimension;
g = c.geometry;
n = c.counts_xyz;
L = c.lengths_xyz;
o = c.origins_xyz;
assert(any(strcmp(g, {'cartesian', 'cylindrical', 'annular', ...
    'spherical'})), 'Unknown geometry');
assert(numel(o) == d && all(isfinite(o)), 'Invalid origins');
validateDomain(c);
a = cell(1, d);
w = a;
for k = 1:d
    a{k} = linspace(o(k), o(k) + L(k), n(k) + 1);
    w{k} = diff(a{k});
end
F = repmat({w}, 1, d);
for k = 1:d
    F{k}{k} = ones(1, n(k) + 1);
end
V = w;
if ~strcmp(g, 'cartesian')
    r = a{1};
    shell = diff(r.^2) / 2;
    if strcmp(g, 'spherical')
        factor = 1;
        if d == 1
            factor = 4*pi;
        elseif d == 2
            factor = 2*pi;
        end
        V{1} = factor * diff(r.^3) / 3;
        F{1}{1} = factor * r.^2;
        if d >= 2
            solid = -diff(cos(a{2}));
            V{2} = solid;
            F{1}{2} = solid;
            F{2}{1} = factor * shell;
            F{2}{2} = sin(a{2});
        end
        if d == 3
            F{3}{1} = shell;
        end
    else
        % Full revolution unless the azimuth is a mesh coordinate.
        factor = 2*pi;
        if torchAzimuthalAxis(c) == 2
            factor = 1;
        end
        V{1} = factor * shell;
        F{1}{1} = factor * r;
        if d >= 2 && factor > 1
            F{2}{1} = factor * shell;
        end
        if d == 3
            F{3}{1} = shell;
        end
    end
end
G = struct('axes', {a}, 'volume', product(V), 'area', {cell(1, d)}, ...
    'divergence', {cell(1, d)});
assert(all(isfinite(G.volume)) && all(G.volume > 0), 'Invalid volumes');
for k = 1:d
    G.area{k} = product(F{k});
    if ~strcmp(g, 'cartesian')
        shape = [prod(n(1:k-1)), n(k) + 1, prod(n(k+1:end))];
        change = diff(reshape(G.area{k}, shape), 1, 2);
        G.divergence{k} = change(:)' ./ G.volume;
    end
end
end

function validateDomain(c)
d = c.dimension;
o = c.origins_xyz;
L = c.lengths_xyz;
g = c.geometry;
if strcmp(g, 'cartesian')
    return;
end
assert(o(1) >= 0 && (~strcmp(g, 'annular') || o(1) > 0), ...
    'Radius must be nonnegative; an annulus needs a positive inner radius');
assert(~strcmp(g, 'cylindrical') || d < 3 || o(1) > 0, ...
    '3D cylindrical grids require a positive inner radius');
if strcmp(g, 'spherical') && d >= 2
    assert(o(2) >= 0 && o(2) + L(2) <= pi + 1e-14, ...
        'Spherical theta must lie in [0, pi]');
    assert(d < 3 || (o(1) > 0 && o(2) > 0 && o(2) + L(2) < pi), ...
        '3D spherical grids require r>0 and 0<theta<pi');
end
azimuth = torchAzimuthalAxis(c);
if azimuth > 0
    assert(L(azimuth) <= 2*pi + 1e-14, ...
        'Azimuthal extent cannot exceed 2*pi');
    assert(L(azimuth) / c.counts_xyz(azimuth) < pi, ...
        'Azimuthal cells must span less than pi radians');
end
end

function v = product(factors)
v = 1;
for k = 1:numel(factors)
    v = kron(factors{k}(:)', v);
end
end
