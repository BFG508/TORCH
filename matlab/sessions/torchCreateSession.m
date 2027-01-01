function s = torchCreateSession(P, lengths, varargin)
%TORCHCREATESESSION Start a resumable simulation from primitive states.
%   s = torchCreateSession(P, lengths, 't_end', t, ...)
%   P is [3,nx], [4,ny,nx] or [5,nz,ny,nx] with components [rho,u_1..u_d,p]
%   in the local coordinate basis. lengths and origins are in x,y,z order.
%
%   Options: cfl (0.4), gamma (1.4), boundaries ([], see torchBoundaryFaces),
%   limiter ('VanLeer'), flux ('hllc' or 'rusanov'), reactive (false),
%   kinetic_model ('arrhenius' or 'znd'), mixture ('h2_o2', see
%   torchMixture), chemistry (struct of parameters that replace those of
%   the mixture, see torchChemistry), lambda_init and beta_init (1),
%   max_steps, geometry ('cartesian'), origins, workers (1) and adaptive
%   (true or a torchAdaptiveOptions struct).
p = inputParser;
addParameter(p, 't_end', []);
addParameter(p, 'cfl', 0.4);
addParameter(p, 'gamma', 1.4);
addParameter(p, 'boundaries', []);
addParameter(p, 'limiter', 'VanLeer');
addParameter(p, 'flux', 'hllc');
addParameter(p, 'reactive', false);
addParameter(p, 'kinetic_model', 'arrhenius');
addParameter(p, 'mixture', '');
addParameter(p, 'chemistry', []);
addParameter(p, 'lambda_init', []);
addParameter(p, 'beta_init', []);
addParameter(p, 'max_steps', 100000);
addParameter(p, 'geometry', 'cartesian');
addParameter(p, 'origins', []);
addParameter(p, 'workers', 1);
addParameter(p, 'adaptive', []);
parse(p, varargin{:});
o = p.Results;
d = size(P, 1) - 2;
shape = size(P);
assert(any(d == 1:3) && numel(shape) == d + 1 && numel(lengths) == d, ...
    'Primitives need shape [dimension+2, reversed spatial axes]');
assert(~isempty(o.t_end), 'An end time t_end is required');
if isempty(o.origins)
    o.origins = zeros(1, d);
end
c = struct('dimension', d, 'counts_xyz', shape(end:-1:2), ...
    'lengths_xyz', lengths(:)', 'origins_xyz', o.origins(:)', ...
    'geometry', o.geometry, 'face_boundaries', {[]}, 't_end', o.t_end, ...
    'cfl', o.cfl, 'gamma', o.gamma, 'limiter', o.limiter, 'flux', o.flux, ...
    'reactive', o.reactive, 'kinetic_model', o.kinetic_model, ...
    'max_steps', o.max_steps);
c.face_boundaries = o.boundaries;
if isequal(o.reactive, true)
    c.chemistry = torchChemistry(o.mixture, o.chemistry);
else
    assert(isempty(o.mixture) && (isempty(o.chemistry) ...
        || isempty(fieldnames(o.chemistry))), ...
        'A mixture requires reactive chemistry');
end
c = torchValidateConfig(c);
torchSessionGrid(c);
torchWorkers(o.workers);

P = torchGridOrder(double(P), c, 'flatten');
assert(all(isfinite(P(:))) && all(P(1, :) > 0) && all(P(end, :) > 0), ...
    'Initial density and pressure must be positive and finite');
znd = c.reactive && strcmp(c.kinetic_model, 'znd');
assert(c.reactive || isempty(o.lambda_init) && isempty(o.beta_init), ...
    'Composition requires reactive chemistry');
assert(znd || isempty(o.beta_init), ...
    'An induction fraction requires ZND kinetics');
Q = zeros(0, size(P, 2));
if c.reactive
    Q = fraction(o.lambda_init, c, 'lambda');
end
if znd
    Q = [Q; fraction(o.beta_init, c, 'beta')];
end
U = torchConservative(P, torchGas(Q, c));
assert(torchPhysicalState(U), 'Nonphysical initial conservative state');
[~, identity] = fileparts(tempname);
s = struct('config', c, 'state', [], 'lam', [], 'beta', [], 'time', 0, ...
    'steps', 0, 'run_id', identity, 'initial_integral', [], ...
    'boundary_integral', zeros(d+2, 1), 'source_integral', zeros(d+2, 1), ...
    'workers', o.workers);
s = torchRestoreState(s, U, Q);
s.initial_integral = torchSessionIntegral(s);
if isstruct(o.adaptive)
    s = torchAdaptiveSession(s, o.adaptive);
elseif isequal(o.adaptive, true)
    s = torchAdaptiveSession(s);
end
end

function row = fraction(values, c, name)
n = prod(c.counts_xyz);
if isempty(values)
    values = 1;
end
if isscalar(values)
    row = values * ones(1, n);
else
    expected = c.counts_xyz(end:-1:1);
    if c.dimension == 1
        expected = [1, expected];
    end
    assert(isequal(size(values), expected), ...
        '%s must have the spatial shape', name);
    row = torchGridOrder(reshape(values, [1, c.counts_xyz(end:-1:1)]), c, ...
        'flatten');
end
assert(all(row >= 0 & row <= 1), '%s must lie in [0,1]', name);
end
