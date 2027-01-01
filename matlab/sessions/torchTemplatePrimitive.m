function P = torchTemplatePrimitive(name, c, varargin)
%TORCHTEMPLATEPRIMITIVE Initial states available on every geometry.
%   torchTemplatePrimitive                 names of all templates
%   torchTemplatePrimitive(name, c, ...)   c holds dimension, geometry,
%       counts_xyz, lengths_xyz and origins_xyz
%   Options: density (1), pressure (101325), velocities (0) and rotation
%   (20 rad/s). 'radial_blast' multiplies the pressure by ten in the inner
%   quarter; 'rotating_equilibrium' adds solid rotation about the axis.
templates = {'uniform', 'radial_blast', 'rotating_equilibrium'};
if nargin == 0
    P = templates;
    return;
end
assert(any(strcmp(name, templates)), 'Unknown template %s', name);
d = c.dimension;
p = inputParser;
addParameter(p, 'density', 1);
addParameter(p, 'pressure', 101325);
addParameter(p, 'velocities', zeros(1, d));
addParameter(p, 'rotation', 20);
parse(p, varargin{:});
o = p.Results;
assert(numel(o.velocities) == d, 'Enter one local velocity per active axis');
assert(o.density > 0 && o.pressure > 0, ...
    'Density and pressure must be positive');
X = torchCellCenters(c);
P = repmat([o.density; o.velocities(:); o.pressure], 1, size(X, 2));
if strcmp(name, 'radial_blast')
    core = X(1, :) < c.origins_xyz(1) + 0.25 * c.lengths_xyz(1);
    P(end, core) = 10 * P(end, core);
elseif strcmp(name, 'rotating_equilibrium')
    azimuth = torchAzimuthalAxis(c);
    assert(azimuth > 0, ...
        'Rotating equilibrium requires an azimuthal coordinate');
    speed = o.rotation * X(1, :);
    if strcmp(c.geometry, 'spherical')
        speed = speed .* sin(X(2, :));
    end
    P(2:end-1, :) = 0;
    P(azimuth + 1, :) = speed;
    P(end, :) = P(end, :) + 0.5 * o.density * speed.^2;
end
P = torchGridOrder(P, c, 'restore');
end
