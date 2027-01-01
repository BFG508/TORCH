function faces = torchBoundaryFaces(c, specification, validate)
%TORCHBOUNDARYFACES Validate face conditions and fill omitted faces.
%   faces = torchBoundaryFaces(c) returns the geometry defaults: outflow,
%   walls at the radial origin and poles, and periodic azimuth over 2*pi.
%   faces = torchBoundaryFaces(c, specification) accepts
%     - a cell with one type name per axis, applied to both faces;
%     - a scalar struct with fields x_min, x_max, ... overriding defaults;
%     - a complete list of 2*dimension face structs (cell or struct array).
%   The result is a 1-by-2*dimension cell ordered x_min, x_max, y_min, ...
d = c.dimension;
if nargin < 2
    specification = [];
end
if nargin < 3
    validate = true;
end
keys = torchFaceKeys(d);
if ischar(specification)
    specification = {specification};
end
if isstruct(specification) && isscalar(specification) ...
        && ~isfield(specification, 'type')
    names = fieldnames(specification);
    assert(all(ismember(names, keys)), ...
        'Face keys must use logical x_min,x_max,y_min,...');
    faces = defaultFaces(c);
    for k = 1:2*d
        if isfield(specification, keys{k})
            faces{k} = specification.(keys{k});
        end
    end
elseif isempty(specification)
    faces = defaultFaces(c);
elseif iscell(specification) && numel(specification) == d ...
        && all(cellfun(@ischar, specification))
    faces = cell(1, 2*d);
    faces(1:2:end) = specification;
    faces(2:2:end) = specification;
elseif iscell(specification)
    faces = specification(:)';
else
    faces = num2cell(specification(:)');
end
for k = 1:numel(faces)
    if ischar(faces{k})
        faces{k} = struct('type', faces{k});
    end
end
if ~validate
    return;
end
assert(numel(faces) == 2*d, 'Require one boundary per face');
for k = 1:2*d
    faces{k} = validateFace(faces{k}, k, c);
end
validateGeometry(c, faces);
end

function faces = defaultFaces(c)
d = c.dimension;
faces = repmat({'outflow'}, 1, 2*d);
if strcmp(c.geometry, 'cartesian')
    return;
end
if c.origins_xyz(1) == 0
    faces{1} = 'wall';
end
if strcmp(c.geometry, 'spherical') && d >= 2
    if c.origins_xyz(2) == 0
        faces{3} = 'wall';
    end
    if abs(c.origins_xyz(2) + c.lengths_xyz(2) - pi) <= 1e-14
        faces{4} = 'wall';
    end
end
azimuth = torchAzimuthalAxis(c);
if azimuth > 0 && abs(c.lengths_xyz(azimuth) - 2*pi) <= 1e-14
    faces(2*azimuth-1:2*azimuth) = {'periodic'};
end
end

function f = validateFace(f, k, c)
d = c.dimension;
kinds = {'outflow', 'wall', 'periodic', 'inflow', 'pressure_outlet', ...
         'stagnation_inlet'};
assert(isstruct(f) && isfield(f, 'type') && any(strcmp(f.type, kinds)), ...
    'Unknown face boundary type');
allowed = {'type', 'lambda', 'beta'};
positive = {};
switch f.type
    case 'inflow'
        allowed{end+1} = 'primitive';
        assert(isfield(f, 'primitive'), 'Inflow requires primitive state');
    case 'pressure_outlet'
        allowed = [allowed, {'pressure', 'backflow'}];
        positive = {'pressure'};
    case 'stagnation_inlet'
        positive = {'total_pressure', 'total_temperature', 'gas_constant'};
        allowed = [allowed, positive, {'one_way'}];
        if ~isfield(f, 'gas_constant')
            f.gas_constant = 287;
            if isfield(c, 'chemistry')
                fraction = 1;
                if isfield(f, 'lambda')
                    fraction = f.lambda;
                end
                [~, f.gas_constant] = torchMixtureGamma(fraction, ...
                    c.chemistry);
            end
        end
        if isfield(f, 'one_way')
            assert(isscalar(f.one_way) && any(f.one_way == [0, 1]), ...
                'one_way must be true or false');
            f.one_way = logical(f.one_way);
            if ~f.one_way
                f = rmfield(f, 'one_way');
            end
        end
end
assert(all(ismember(fieldnames(f), allowed)), 'Unknown boundary parameters');
for name = positive
    assert(isfield(f, name{1}), 'Missing boundary parameter %s', name{1});
    value = f.(name{1});
    assert(isscalar(value) && isfinite(value) && value > 0, ...
        'Boundary pressures, temperatures and gas constant must be positive');
end
for name = {'lambda', 'beta'}
    if isfield(f, name{1})
        value = f.(name{1});
        assert(isscalar(value) && isfinite(value) && value >= 0 ...
            && value <= 1, 'Boundary fractions must lie in [0,1]');
    end
end
for name = {'primitive', 'backflow'}
    if isfield(f, name{1})
        P = f.(name{1});
        P = P(:)';
        outward = 1 - 2 * mod(k, 2);
        assert(numel(P) == d + 2 && all(isfinite(P)) && P(1) > 0 ...
            && P(end) > 0, 'Invalid boundary primitive state');
        assert(outward * P(ceil(k/2) + 1) < 0, ...
            'Inlet/backflow velocity must point into the domain');
        f.(name{1}) = P;
    end
end
end

function validateGeometry(c, faces)
d = c.dimension;
periodic = cellfun(@(f) strcmp(f.type, 'periodic'), faces);
wall = cellfun(@(f) strcmp(f.type, 'wall'), faces);
assert(isequal(periodic(1:2:end), periodic(2:2:end)), ...
    'Periodic boundaries must be paired on an axis');
if strcmp(c.geometry, 'cartesian')
    return;
end
assert(~periodic(1), 'Radius cannot be periodic');
assert(c.origins_xyz(1) ~= 0 || wall(1), ...
    'The radial origin requires a reflective wall');
if strcmp(c.geometry, 'spherical') && d >= 2
    south = abs(c.origins_xyz(2) + c.lengths_xyz(2) - pi) <= 1e-14;
    assert((c.origins_xyz(2) ~= 0 || wall(3)) && (~south || wall(4)), ...
        'A spherical pole requires a reflective wall');
    assert(~periodic(3), 'Polar theta cannot be periodic');
end
azimuth = torchAzimuthalAxis(c);
if azimuth > 0 && periodic(2*azimuth)
    assert(abs(c.lengths_xyz(azimuth) - 2*pi) <= 1e-14, ...
        'Azimuthal periodicity requires a complete 2*pi domain');
end
end
