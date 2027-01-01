function s = torchReadCheckpoint(path, varargin)
%TORCHREADCHECKPOINT Validate and load a uniform or adaptive restart file.
%   s = torchReadCheckpoint(path, 't_end', t) optionally extends the run.
%   Files written by any TORCH implementation since v1.1 are accepted; older
%   configurations are converted by torchUpgradeConfig.
p = inputParser;
addParameter(p, 't_end', []);
parse(p, varargin{:});
try
    s = readSession(path);
catch ME
    error('TORCH:Checkpoint', ...
        'Invalid or unsupported TORCH checkpoint: %s', ME.message);
end
t_end = p.Results.t_end;
if ~isempty(t_end)
    assert(isscalar(t_end) && isfinite(t_end) && t_end >= s.time, ...
        'New end time must be finite and not precede the checkpoint');
    s.config.t_end = t_end;
end
end

function s = readSession(path)
bytes = h5read(path, '/metadata');
assert(isa(bytes, 'uint8') && numel(bytes) <= 1e6, ...
    'Invalid checkpoint metadata encoding');
meta = jsondecode(native2unicode(bytes(:)', 'UTF-8'));
adaptive = meta.schema_version == 3;
if adaptive
    layout = 'leaf-level-z-y-x';
    families = {'2.0', '3.0'};
elseif meta.schema_version == 2
    layout = 'x-fastest';
    families = {'1.2', '1.4', '3.0'};
else
    assert(meta.schema_version == 1, 'Unsupported schema');
    layout = 'x-fastest';
    families = {'1.1'};
end
assert(strcmp(meta.format, 'TORCH checkpoint') && strcmp(meta.units, 'SI') ...
    && strcmp(meta.layout, layout) ...
    && any(strcmp(meta.solver_version, families)), ...
    'Unsupported checkpoint schema, solver family or units');
c = torchUpgradeConfig(meta.config, adaptive);
assert(strcmp(meta.geometry, c.geometry), 'Checkpoint geometry mismatch');
assert(adaptive == isfield(c, 'amr'), 'Adaptive configuration mismatch');
c = torchValidateConfig(c);
d = c.dimension;
s = struct('config', c, 'state', [], 'lam', [], 'beta', [], ...
    'time', meta.time, 'steps', meta.steps, 'run_id', meta.run_id, ...
    'initial_integral', meta.initial_integral(:), ...
    'boundary_integral', meta.boundary_integral(:), ...
    'source_integral', meta.source_integral(:), 'workers', 1);
n = prod(c.counts_xyz);
if adaptive
    n = meta.cell_count;
    assert(n > 0 && n <= c.amr.max_cells, 'Invalid adaptive cell count');
    levels = dataset(path, '/mesh/levels', n, 'int64');
    indices = dataset(path, '/mesh/indices', n*d, 'int64');
    keys = double([levels, reshape(indices, d, n)']);
    s.mesh = torchAdaptiveMesh(c, keys);
    assert(isequal(keys, s.mesh.keys) && all(levels >= c.amr.min_level), ...
        'Noncanonical or undersized adaptive leaves');
    s.regrids = meta.regrids;
    s.mesh_revision = meta.mesh_revision;
    s.budget_limited = meta.budget_limited;
end
names = [{'rho'}, strcat('momentum_', torchCoordinates(c)), {'energy'}];
if c.reactive
    names{end+1} = 'lambda';
    if strcmp(c.kinetic_model, 'znd')
        names{end+1} = 'beta';
    end
end
info = h5info(path, '/state');
assert(isequal(sort({info.Datasets.Name}), sort(names)), ...
    'Unexpected or missing state datasets');
values = zeros(numel(names), n);
for k = 1:numel(names)
    values(k, :) = dataset(path, ['/state/' names{k}], n, 'double');
end
s = torchRestoreState(s, values(1:d+2, :), values(d+3:end, :));
torchSessionData(s);
current = torchSessionIntegral(s);
saved = meta.current_integral(:);
assert(numel(saved) == d+2 ...
    && all(abs(saved - current) <= 1e-12 + 1e-12*abs(current)), ...
    'Checkpoint state/integral mismatch');
end

function values = dataset(path, location, n, kind)
info = h5info(path, location);
assert(isequal(info.Dataspace.Size, n), 'Incompatible dataset shape');
values = h5read(path, location);
assert(isa(values, kind) && all(isfinite(values)), ...
    'Incompatible dataset precision or values');
end
