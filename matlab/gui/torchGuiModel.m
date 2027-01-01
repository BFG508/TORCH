function out = torchGuiModel(action, varargin)
%TORCHGUIMODEL Window-independent inputs of the TORCH desktop.
%   spec = torchGuiModel('defaults', dimension, geometry)
%   names = torchGuiModel('presets', dimension, geometry)
%   values = torchGuiModel('preset', name)       form values of a preset
%   faces = torchGuiModel('faces', spec)         2*dimension face structs
%   case_ = torchGuiModel('case', spec)          portable TORCH case
%   spec = torchGuiModel('session', s)           inputs shown for a session
switch action
    case 'defaults'
        out = defaults(varargin{:});
    case 'presets'
        out = presets(varargin{:});
    case 'preset'
        out = presetValues(varargin{:});
    case 'faces'
        out = faces(varargin{:});
    case 'case'
        out = portableCase(varargin{:});
    case 'session'
        out = fromSession(varargin{:});
    otherwise
        error('Unknown desktop model operation');
end
end

function spec = defaults(d, geometry)
if nargin < 2
    geometry = 'cartesian';
end
lengths = ones(1, d);
origins = zeros(1, d);
curved = ~strcmp(geometry, 'cartesian');
if strcmp(geometry, 'annular') || (d == 3 && curved)
    lengths(1) = 0.5;
    origins(1) = 0.5;
end
if strcmp(geometry, 'spherical') && d >= 2
    lengths(2) = pi;
    if d == 3
        lengths(2:3) = [pi - 0.4, 2*pi];
        origins(2) = 0.2;
    end
end
azimuth = torchAzimuthalAxis(struct('dimension', d, 'geometry', geometry));
if azimuth > 0
    lengths(azimuth) = 2*pi;
end
counts = {100, [40, 32], [20, 16, 12]};
initial = {'sod_standard', 'explosion_2d', 'explosion_3d'};
spec = struct('dimension', d, 'geometry', geometry, 'counts', counts{d}, ...
    'lengths', lengths, 'origins', origins, 'preset', 'uniform', ...
    't_end', 1e-4, 'cfl', 0.4, 'gamma', 1.4, 'limiter', 'VanLeer', ...
    'flux', 'hllc', 'reactive', false, 'kinetic_model', 'arrhenius', ...
    'mixture', 'h2_o2', 'chemistry', struct, ...
    'density', 1, 'pressure', 101325, 'velocities', zeros(1, d), ...
    'rotation', 20, 'fraction', 1, 'beta', 1, 'face_edits', struct, ...
    'workers', 1, 'adaptive', false, 'amr', torchAdaptiveOptions());
if ~curved
    spec.preset = initial{d};
    values = presetValues(spec.preset);
    for key = fieldnames(values)'
        spec.(key{1}) = values.(key{1});
    end
end
end

function names = presets(d, geometry)
names = torchTemplatePrimitive();
if torchAzimuthalAxis(struct('dimension', d, 'geometry', geometry)) == 0
    names = setdiff(names, {'rotating_equilibrium'}, 'stable');
end
if strcmp(geometry, 'cartesian')
    names = [torchPreset(d), names];
end
end

function values = presetValues(name)
if any(strcmp(name, torchTemplatePrimitive()))
    values = struct('reactive', false, 't_end', 1e-4);
    return;
end
p = torchPreset(name);
values = struct('counts', p.cells(:)', 'lengths', p.lengths(:)', ...
    'origins', zeros(1, p.dimension), 't_end', p.t_end, 'cfl', p.cfl, ...
    'limiter', p.limiter, 'gamma', p.gamma, 'reactive', p.reactive, ...
    'mixture', 'h2_o2');
if ~isempty(p.mixture)
    values.mixture = p.mixture;
end
end

function out = faces(spec)
grid = struct('dimension', spec.dimension, 'geometry', spec.geometry, ...
    'counts_xyz', spec.counts, 'lengths_xyz', spec.lengths, ...
    'origins_xyz', spec.origins);
base = [];
if strcmp(spec.geometry, 'cartesian') ...
        && any(strcmp(spec.preset, torchPreset()))
    base = torchPreset(spec.preset).boundaries;
end
out = torchBoundaryFaces(grid, base, false);
keys = torchFaceKeys(spec.dimension);
for k = 1:numel(keys)
    if isfield(spec.face_edits, keys{k})
        out{k} = spec.face_edits.(keys{k});
    end
end
end

function out = portableCase(spec)
d = spec.dimension;
assert(any(strcmp(spec.preset, presets(d, spec.geometry))), ...
    'Initial condition does not match the grid');
assert(numel(spec.counts) == d && all(spec.counts >= 2 ...
    & spec.counts == fix(spec.counts)), ...
    'Enter at least two integer cells per active axis');
out = struct('format', 'TORCH case', 'version', 1, 'cells', spec.counts, ...
    'lengths', spec.lengths, 'origins', spec.origins, ...
    'geometry', spec.geometry, ...
    'boundaries', cell2struct(faces(spec), torchFaceKeys(d), 2), ...
    't_end', spec.t_end, 'cfl', spec.cfl, 'gamma', spec.gamma, ...
    'limiter', spec.limiter, 'flux', spec.flux, ...
    'reactive', spec.reactive, 'kinetic_model', spec.kinetic_model, ...
    'workers', spec.workers);
if spec.reactive
    if spec.fraction ~= 1       % a preset may hold burned gas
        out.lambda = spec.fraction;
    end
    if any(strcmp(spec.mixture, torchMixture()))
        out.mixture = spec.mixture;
    end
    if ~isempty(fieldnames(spec.chemistry))
        out.chemistry = spec.chemistry;
    end
    if strcmp(spec.kinetic_model, 'znd')
        out.beta = spec.beta;
    end
end
if any(strcmp(spec.preset, torchTemplatePrimitive()))
    out.template = struct('name', spec.preset, 'density', spec.density, ...
        'pressure', spec.pressure, 'velocities', spec.velocities, ...
        'rotation', spec.rotation);
else
    out.preset = spec.preset;
end
if spec.adaptive
    out.adaptive = spec.amr;
end
end

function spec = fromSession(s)
c = s.config;
spec = defaults(c.dimension, c.geometry);
spec.preset = 'uniform';
spec.counts = c.counts_xyz;
spec.lengths = c.lengths_xyz;
spec.origins = c.origins_xyz;
for key = {'t_end', 'cfl', 'gamma', 'limiter', 'flux', 'reactive', ...
        'kinetic_model'}
    spec.(key{1}) = c.(key{1});
end
if c.reactive
    % Only the parameters that the catalog does not give.
    spec.mixture = 'custom';
    spec.chemistry = rmfield(c.chemistry, 'mixture');
    if any(strcmp(c.chemistry.mixture, torchMixture()))
        spec.mixture = c.chemistry.mixture;
        limit = c.chemistry.reaction_cfl;
        spec.chemistry = struct;
        if limit > 0
            spec.chemistry.reaction_cfl = limit;
        end
    end
end
spec.workers = s.workers;
spec.adaptive = isfield(s, 'mesh');
if spec.adaptive
    spec.amr = c.amr;
end
spec.face_edits = cell2struct(c.face_boundaries(:)', ...
    torchFaceKeys(c.dimension), 2);
end
