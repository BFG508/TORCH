function [P, reactant] = torchPresetPrimitive(name, counts, lengths, origins)
%TORCHPRESETPRIMITIVE Initial primitives of a catalog preset.
%   [P, reactant] = torchPresetPrimitive(name, counts, lengths, origins)
%   returns the primitives and the reactant fraction. Empty or
%   omitted arguments use the catalog mesh. Later regions override earlier
%   ones and the background state.
preset = torchPreset(name);
d = preset.dimension;
if nargin < 2 || isempty(counts)
    counts = preset.cells;
end
if nargin < 3 || isempty(lengths)
    lengths = preset.lengths;
end
if nargin < 4 || isempty(origins)
    origins = zeros(1, d);
end
assert(numel(counts) == d && numel(lengths) == d, 'Preset %s is %dD', name, d);
c = struct('dimension', d, 'counts_xyz', counts(:)', ...
    'lengths_xyz', lengths(:)', 'origins_xyz', origins(:)');
X = torchCellCenters(c);
P = repmat([preset.background.density; preset.background.velocity(:); ...
    preset.background.pressure; 1], 1, size(X, 2));
rows = struct('density', 1, 'velocity', 2:d+1, 'pressure', d+2, ...
    'reactant', d+3);
if isfield(preset.background, 'reactant')
    P(end, :) = preset.background.reactant;
end
for region = reshape(asCell(preset.regions), 1, [])
    mask = inside(region{1}, X);
    state = region{1}.state;
    for key = fieldnames(state)'
        P(rows.(key{1}), mask) = repmat(state.(key{1})(:), 1, sum(mask));
    end
end
shape = c.counts_xyz(end:-1:1);
reactant = reshape(torchGridOrder(P(end, :), c, 'restore'), [shape, 1]);
if d == 1
    reactant = reactant(:)';
end
P = torchGridOrder(P(1:end-1, :), c, 'restore');
end

function mask = inside(region, X)
switch region.shape
    case 'halfspace'
        mask = X(region.axis + 1, :) <= region.below;
    case 'sphere'
        mask = sum((X - region.center(:)).^2, 1) <= region.radius^2;
    case 'box'
        low = bounds(region.min, -Inf);
        high = bounds(region.max, Inf);
        mask = all(X >= low & X < high, 1);
    otherwise
        error('Unknown preset region shape %s', region.shape);
end
end

function values = bounds(values, open)
% JSON null marks an unbounded side: NaN, or [] inside a cell.
if iscell(values)
    values(cellfun(@isempty, values)) = {NaN};
    values = cell2mat(values);
end
values = values(:);
values(isnan(values)) = open;
end

function items = asCell(items)
if isstruct(items)
    items = num2cell(items);
end
end
