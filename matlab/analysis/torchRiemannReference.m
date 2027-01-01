function [x, rho, u, p] = torchRiemannReference(s, name, points)
%TORCHRIEMANNREFERENCE Exact solution for a 1D Riemann-preset session.
%   Evaluated at the cell centers, or at the given points. The session must
%   be inert, uniform and stopped before waves reach the boundaries.
c = s.config;
preset = torchPreset(name);
assert(preset.dimension == 1 && preset.riemann, ...
    '%s is not a 1D Riemann preset', name);
assert(c.dimension == 1 && ~c.reactive && ~isfield(s, 'mesh'), ...
    'Exact Riemann references need inert uniform 1D sessions');
x = torchCellCenters(c);
if nargin > 2 && ~isempty(points)
    x = points;
end
right = preset.background;
left = right;
for key = fieldnames(preset.regions.state)'
    left.(key{1}) = preset.regions.state.(key{1});
end
[rho, u, p] = torchExactRiemann(x, s.time, 'gamma', c.gamma, ...
    'x0', c.origins_xyz + preset.regions.below * c.lengths_xyz, ...
    'rho_l', left.density, 'u_l', left.velocity, 'p_l', left.pressure, ...
    'rho_r', right.density, 'u_r', right.velocity, 'p_r', right.pressure);
end
