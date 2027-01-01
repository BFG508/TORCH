function X = torchCellCenters(c)
%TORCHCELLCENTERS Logical cell centers [dimension, x-fastest cells].
d = c.dimension;
a = {0, 0, 0};
for k = 1:d
    n = c.counts_xyz(k);
    a{k} = c.origins_xyz(k) + ((1:n) - 0.5) * c.lengths_xyz(k) / n;
end
[x, y, z] = ndgrid(a{:});
X = [x(:)'; y(:)'; z(:)'];
X = X(1:d, :);
end
