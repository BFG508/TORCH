function data = torchSessionData(s)
%TORCHSESSIONDATA Validated metadata and named cell fields for all writers.
%   data.metadata  checkpoint metadata (see spec/checkpoint.md)
%   data.names     names of the conservative components
%   data.fields    column vectors, x fastest or in canonical leaf order
c = torchValidateConfig(s.config);
d = c.dimension;
adaptive = isfield(s, 'mesh');
[U, Q] = torchFlatState(s);
cells = prod(c.counts_xyz);
if adaptive
    cells = size(s.mesh.keys, 1);
end
assert(isequal(size(U), [d+2, cells]) && torchPhysicalState(U), ...
    'Cannot save a nonphysical or mismatched state');
znd = c.reactive && strcmp(c.kinetic_model, 'znd');
assert(size(Q, 1) == c.reactive + znd && all(Q(:) >= 0 & Q(:) <= 1), ...
    'Invalid reactive composition');
whole = @(x) isscalar(x) && isfinite(x) && x >= 0 && x == fix(x);
assert(isscalar(s.time) && s.time >= 0 && s.time <= c.t_end ...
    && whole(s.steps) && s.steps <= c.max_steps, ...
    'Cannot save invalid integration counters');
assert(ischar(s.run_id) && ~isempty(s.run_id), 'Invalid run identity');
for key = {'initial_integral', 'boundary_integral', 'source_integral'}
    value = s.(key{1});
    assert(numel(value) == d+2 && all(isfinite(value(:))), ...
        'Cannot save invalid conservation balances');
end
assert(s.initial_integral(1) > 0, 'Invalid initial mass');

axes = torchCoordinates(c);
names = [{'rho'}, strcat('momentum_', axes), {'energy'}];
P = torchPrimitive(U, torchGas(Q, c));
fields = struct;
for k = 1:d+2
    fields.(names{k}) = U(k, :)';
end
fields.pressure = P(end, :)';
for k = 1:d
    fields.(['velocity_' axes{k}]) = P(k+1, :)';
end
if adaptive
    fields.refinement_level = s.mesh.levels;
    fields.cell_volume = s.mesh.volumes';
end
if ~strcmp(c.geometry, 'cartesian')
    if adaptive
        X = s.mesh.centers';
    else
        X = torchCellCenters(c);
    end
    V = torchCartesianVelocity(c, P(2:end-1, :), X);
    fields.velocity_cartesian_x = V(1, :)';
    fields.velocity_cartesian_y = V(2, :)';
    fields.velocity_cartesian_z = V(3, :)';
end
fractions = {'lambda', 'beta'};
for k = 1:size(Q, 1)
    fields.(fractions{k}) = Q(k, :)';
end

meta = struct('format', 'TORCH checkpoint', 'schema_version', 2, ...
    'solver_version', '3.0', 'geometry', c.geometry, 'units', 'SI', ...
    'layout', 'x-fastest', 'config', c, 'run_id', s.run_id, ...
    'time', s.time, 'steps', s.steps, ...
    'initial_integral', s.initial_integral, ...
    'boundary_integral', s.boundary_integral, ...
    'source_integral', s.source_integral, ...
    'current_integral', torchSessionIntegral(s));
if adaptive
    assert(whole(s.regrids) && whole(s.mesh_revision) ...
        && s.mesh_revision <= s.regrids && islogical(s.budget_limited), ...
        'Invalid adaptive regrid metadata');
    meta.schema_version = 3;
    meta.layout = 'leaf-level-z-y-x';
    meta.cell_count = cells;
    meta.regrids = s.regrids;
    meta.mesh_revision = s.mesh_revision;
    meta.budget_limited = s.budget_limited;
end
data = struct('metadata', meta, 'names', {names}, 'fields', fields);
end
