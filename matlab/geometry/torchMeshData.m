function [points, cells] = torchMeshData(s)
%TORCHMESHDATA Cartesian vertices and zero-based line/quad/hexa cells.
%   Uniform grids share vertices; each adaptive leaf owns its vertices.
c = s.config;
d = c.dimension;
if isfield(s, 'mesh')
    corners = [0 0 0; 1 0 0; 1 1 0; 0 1 0; 0 0 1; 1 0 1; 1 1 1; 0 1 1];
    corners = corners(1:2^d, 1:d);
    n = size(s.mesh.keys, 1);
    nodes = size(corners, 1);
    points = zeros(n*nodes, 3);
    for k = 1:nodes
        points(k:nodes:end, 1:d) = s.mesh.low + corners(k, :) .* s.mesh.widths;
    end
    cells = reshape(int64(0:n*nodes-1), nodes, n)';
else
    n = [c.counts_xyz, ones(1, 3-d)];
    a = torchSessionGrid(c).axes;
    a(d+1:3) = {0};
    [X, Y, Z] = ndgrid(a{:});
    points = [X(:), Y(:), Z(:)];
    [I, J, K] = ndgrid(0:n(1)-1, 0:n(2)-1, 0:n(3)-1);
    row = n(1) + 1;
    plane = row * (n(2) + 1);
    base = I + row * (J + (n(2) + 1) * K);
    offsets = [0, 1, row+1, row, plane, plane+1, plane+row+1, plane+row];
    cells = int64(base(:) + offsets(1:2^d));
end
points = torchMapPoints(c, points);
end
