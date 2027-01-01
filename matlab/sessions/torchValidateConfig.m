function c = torchValidateConfig(c)
%TORCHVALIDATECONFIG Check and normalize a session configuration.
%   Row vectors, complete face conditions and, for adaptive sessions, all
%   c.amr settings are guaranteed on return.
known = {'dimension', 'counts_xyz', 'lengths_xyz', 'origins_xyz', ...
    'geometry', 'face_boundaries', 't_end', 'cfl', 'gamma', 'limiter', ...
    'flux', 'reactive', 'kinetic_model', 'max_steps'};
missing = setdiff(known, fieldnames(c));
assert(isempty(missing), 'Missing configuration keys: %s', ...
    strjoin(missing, ', '));
unknown = setdiff(fieldnames(c), [known, {'amr', 'chemistry'}]);
assert(isempty(unknown), 'Unknown configuration keys: %s', ...
    strjoin(unknown, ', '));
d = c.dimension;
assert(isscalar(d) && any(d == 1:3), 'Invalid dimension');
for key = {'counts_xyz', 'lengths_xyz', 'origins_xyz'}
    value = c.(key{1});
    assert(isnumeric(value) && numel(value) == d && all(isfinite(value(:))), ...
        'Incomplete mesh metadata');
    c.(key{1}) = double(value(:)');
end
assert(all(c.counts_xyz >= 2 & c.counts_xyz == fix(c.counts_xyz)), ...
    'Each active axis needs at least two cells');
assert(all(c.lengths_xyz > 0), 'Lengths must be finite and positive');
number = @(x) isnumeric(x) && isscalar(x) && isfinite(x);
assert(number(c.cfl) && c.cfl > 0 && c.cfl <= 0.5, ...
    'CFL must lie in (0, 0.5]');
assert(number(c.t_end) && c.t_end >= 0, ...
    'End time must be finite and nonnegative');
assert(number(c.gamma) && c.gamma > 1, ...
    'gamma must be finite and greater than one');
assert(any(strcmp(c.limiter, {'VanLeer', 'Albada', 'MINBEE', 'Superbee', ...
    'Unos'})), 'Unknown limiter');
assert(any(strcmp(c.flux, {'hllc', 'rusanov'})), 'Unknown flux');
assert(any(strcmp(c.kinetic_model, {'arrhenius', 'znd'})), ...
    'Unknown kinetic model');
assert(isscalar(c.reactive) && any(c.reactive == [0, 1]), ...
    'reactive must be true or false');
c.reactive = logical(c.reactive);
assert(number(c.max_steps) && c.max_steps >= 1 ...
    && c.max_steps == fix(c.max_steps), 'Invalid maximum steps');
assert(c.reactive == isfield(c, 'chemistry'), ...
    'Exactly the reactive runs need a chemistry');
if c.reactive
    c.chemistry = torchChemistry(c.chemistry);
end
c.face_boundaries = torchBoundaryFaces(c, c.face_boundaries);
if isfield(c, 'amr')
    c.amr = torchAdaptiveOptions(c.amr);
end
end
