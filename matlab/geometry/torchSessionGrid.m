function G = torchSessionGrid(c)
%TORCHSESSIONGRID Metric grid of a configuration, reused between calls.
%   Only the latest grid is kept; "clear torchSessionGrid" releases it.
persistent previous grid
key = {c.geometry, c.counts_xyz, c.lengths_xyz, c.origins_xyz};
if isempty(grid) || ~isequal(previous, key)
    grid = torchMetricGrid(c);
    previous = key;
end
G = grid;
end
