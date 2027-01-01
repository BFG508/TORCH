function plane = torchSessionPlane(s, name, normal, index)
%TORCHSESSIONPLANE Cell polygons and centerline profile of a session field.
%   plane = torchSessionPlane(s, name, normal, index)
%   3D sessions are cut at slice index (one-based, middle by default) of the
%   axis normal (3 by default). In 2D and 3D, plane.faces indexes the rows
%   of plane.vertices (x, y, z) and plane.map (drawing plane).
c = s.config;
d = c.dimension;
names = torchCoordinates(c);
if nargin < 2
    name = 'Pressure';
end
if nargin < 3 || isempty(normal)
    normal = 3;
end
if nargin < 4
    index = [];
end
[values, label] = torchSessionFields(s, name);
plane = struct('values', values(:), 'vertices', [], 'map', [], ...
    'faces', [], 'profile_x', [], 'profile', [], 'x_label', '', ...
    'y_label', '', 'field_label', label, 'slice_label', '', ...
    'profile_label', coordinateLabel(names{1}));
if d == 1
    if isfield(s, 'mesh')
        [x, order] = sort(s.mesh.centers');
    else
        x = torchCellCenters(c);
        order = 1:numel(x);
    end
    plane.profile_x = x;
    plane.profile = values(order);
    plane.x_label = plane.profile_label;
    plane.slice_label = 'Profile';
    return;
end

remaining = 1:d;
position = 0;
plane.slice_label = '2D field';
if d == 3
    assert(any(normal == 1:3), 'Select a valid slice axis');
    count = torchSliceCount(s, normal);
    if isempty(index)
        index = floor(count/2) + 1;
    end
    assert(isscalar(index) && index == fix(index) && index >= 1 ...
        && index <= count, 'Slice index is outside the mesh');
    position = c.origins_xyz(normal) ...
        + (index - 0.5) * c.lengths_xyz(normal) / count;
    remaining(normal) = [];
    label = coordinateLabel(names{normal});
    unit = label(find(label == '[') + 1:end-1);
    plane.slice_label = sprintf('%s = %.6g %s', names{normal}, position, unit);
end
onCenterline = [];
h = remaining(1);
v = remaining(2);
if isfield(s, 'mesh')
    [ids, low, high, center] = leavesInPlane();
else
    [ids, low, high, center] = cellsInPlane();
end
plane.values = values(ids)';

n = numel(ids);
corners = zeros(4*n, 3);
corners(:, h) = [low(:, 1); high(:, 1); high(:, 1); low(:, 1)];
corners(:, v) = [low(:, 2); low(:, 2); high(:, 2); high(:, 2)];
if d == 3
    corners(:, normal) = position;
end
plane.vertices = torchMapPoints(c, corners);
plane.faces = (1:n)' + (0:3)*n;
plane.map = corners(:, [h, v]);
plane.x_label = coordinateLabel(names{h});
plane.y_label = coordinateLabel(names{v});
plane.profile_label = plane.x_label;
if d == 2 && ~strcmp(c.geometry, 'cartesian')
    pair = [1, 2];
    if ~strcmp(c.geometry, 'annular')
        pair = [1, 3];
    end
    plane.map = plane.vertices(:, pair);
    plane.x_label = [char('w' + pair(1)) ' [m]'];
    plane.y_label = [char('w' + pair(2)) ' [m]'];
end
[plane.profile_x, order] = sort(center');
plane.profile = plane.values(onCenterline(order))';

    function [ids, low, high, center] = leavesInPlane()
        M = s.mesh;
        ids = (1:numel(M.levels))';
        if d == 3
            ids = ids(M.low(:, normal) <= position ...
                & position < M.high(:, normal));
        end
        low = M.low(ids, [h, v]);
        high = M.high(ids, [h, v]);
        middle = c.origins_xyz(v) + 0.5 * c.lengths_xyz(v);
        onCenterline = find(low(:, 2) <= middle & middle < high(:, 2));
        center = M.centers(ids(onCenterline), h);
    end

    function [ids, low, high, center] = cellsInPlane()
        counts = [c.counts_xyz, 1];
        [i, j] = ndgrid(1:counts(h), 1:counts(v));
        i = i(:);
        j = j(:);
        stride = [1, cumprod(counts)];
        ids = 1 + (i - 1) * stride(h) + (j - 1) * stride(v);
        if d == 3
            ids = ids + (index - 1) * stride(normal);
        end
        edges = torchSessionGrid(c).axes;
        x = edges{h}(:);
        y = edges{v}(:);
        low = [x(i), y(j)];
        high = [x(i+1), y(j+1)];
        onCenterline = find(j == floor(counts(v)/2) + 1);
        center = 0.5 * (x(1:end-1) + x(2:end));
    end
end

function text = coordinateLabel(name)
unit = 'm';
if any(strcmp(name, {'theta', 'phi'}))
    unit = 'rad';
end
text = [name ' [' unit ']'];
end
