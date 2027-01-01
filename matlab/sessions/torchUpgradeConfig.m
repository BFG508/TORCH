function c = torchUpgradeConfig(c, adaptive)
%TORCHUPGRADECONFIG Convert a v1.x/v2.x configuration to the v3 schema.
%   Older Cartesian sessions without face conditions used the removed
%   Hancock-HLLC kernel and continue with HLLC. Older metric, face and
%   adaptive sessions used Rusanov and keep it. Older reactive sessions keep
%   their original chemistry.
if ~isfield(c, 'geometry')
    c.geometry = 'cartesian';
end
if ~isfield(c, 'flux')
    c.flux = 'hllc';
    if adaptive || ~strcmp(c.geometry, 'cartesian') ...
            || isfield(c, 'face_boundaries')
        c.flux = 'rusanov';
    end
end
if ~isfield(c, 'origins_xyz')
    c.origins_xyz = zeros(1, c.dimension);
end
if ~isfield(c, 'face_boundaries') && isfield(c, 'boundaries_xyz')
    names = c.boundaries_xyz;
    if ischar(names)
        names = {names};
    end
    c.face_boundaries = cell(1, 2*c.dimension);
    for k = 1:c.dimension
        low = struct('type', legacyType(names{k}));
        high = low;
        if strcmp(low.type, 'inflow')
            high.type = 'outflow';
            low.primitive = [1, 0, 100, 101325];
            if isfield(c, 'inlet_primitive')
                low.primitive = c.inlet_primitive(:)';
            end
        end
        c.face_boundaries(2*k-1:2*k) = {low, high};
    end
end
old = {'boundaries_xyz', 'inlet_primitive', 'controller', 'variant', ...
    'wavespeed'};
c = rmfield(c, intersect(old, fieldnames(c)));
if c.reactive && ~isfield(c, 'chemistry')
    warning('TORCH:Legacy', ['This file predates v3.0. It keeps its ' ...
        'original chemistry, whose heat release is about ten times too high']);
    c.chemistry = torchChemistry('legacy');
end
end

function kind = legacyType(name)
kind = name;
old = {'Open', 'Reflective', 'Periodic', 'Inflow'};
new = {'outflow', 'wall', 'periodic', 'inflow'};
match = strcmp(name, old);
if any(match)
    kind = new{match};
end
end
