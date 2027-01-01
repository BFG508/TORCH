function out = torchGridOrder(values, c, action)
%TORCHGRIDORDER Convert between session and x-fastest cell ordering.
%   torchGridOrder(A, c, 'flatten')  [components, reversed axes] to columns
%   torchGridOrder(A, c, 'restore')  columns to [components, reversed axes]
d = c.dimension;
nv = size(values, 1);
if d == 1
    out = values;
elseif strcmp(action, 'flatten')
    values = reshape(values, [nv, c.counts_xyz(end:-1:1)]);
    out = reshape(permute(values, [1, d+1:-1:2]), nv, []);
else
    out = permute(reshape(values, [nv, c.counts_xyz]), [1, d+1:-1:2]);
end
end
