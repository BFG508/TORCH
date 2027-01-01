function varargout = torchFiniteVolume(action, U, Q, c, G, workers, dt)
%TORCHFINITEVOLUME Canonical MUSCL finite volumes on uniform logical grids.
%   dt = torchFiniteVolume('dt', U, Q, c, G)
%   [dU, dQ, boundary, source] = torchFiniteVolume('rhs', U, Q, c, G, workers)
%   [U, Q, boundary, source] = ...
%       torchFiniteVolume('advance', U, Q, c, G, workers, dt)
%   U holds [components, x-fastest cells] and Q one row per species; see
%   torchFlatState. G comes from torchSessionGrid. Reconstruction is second
%   order in primitives, the flux is c.flux and species are first order.
%
%   Each direction is swept in blocks. Their size never depends on the
%   worker count, so neither do the results.
if nargin < 6
    workers = 1;
end
switch action
    case 'dt'
        varargout = {stableStep(U, Q, c, G)};
    case 'rhs'
        [dU, dQ, boundary, source] = rates(U, Q, c, G, workers, false);
        varargout = {dU, dQ, boundary, source};
    case 'advance'
        operator = @(U, Q, first) rates(U, Q, c, G, workers, first);
        [U, Q, boundary, source] = torchAdvance(operator, U, Q, dt);
        varargout = {U, Q, boundary, source};
    otherwise
        error('Unknown finite-volume operation');
end
end

function [change, species, boundary, integrated] = ...
        rates(U, Q, c, G, workers, firstOrder)
nv = size(U, 1);
nq = size(Q, 1);
g = torchGas(Q, c);
P = torchPrimitive(U, g);
integrated = zeros(nv, 1);
if strcmp(c.geometry, 'cartesian')
    change = zeros(size(U));
else
    change = torchMetricSource(P, G.divergence, c);
    integrated = sum(change .* G.volume, 2);
end
species = zeros(size(Q));
boundary = zeros(nv, 1);
for k = 1:c.dimension
    [shape, blocks] = partition(c.counts_xyz, k);
    Pk = reshape(P, [nv, shape]);
    Qk = reshape(Q, [nq, shape]);
    gk = g;
    if ~isscalar(g)
        gk = reshape(g, [1, shape]);
    end
    if strcmp(c.geometry, 'cartesian')
        volume = G.volume(1);
        area = G.area{k}(1);
    else
        volume = reshape(G.volume, [1, shape]);
        area = reshape(G.area{k}, [1, shape + [0, 1, 0]]);
    end
    if numel(blocks) == 1
        [rate, carried, outward] = torchSweep(Pk, gk, Qk, area, volume, ...
            c, k, firstOrder);
        change = change + reshape(rate, size(U));
        species = species + reshape(carried, size(Q));
        boundary = boundary + outward;
        continue;
    end
    results = torchParallelMap(@torchSweep, 3, @arguments, ...
        numel(blocks), workers);
    rate = zeros([nv, shape]);
    carried = zeros([nq, shape]);
    for b = 1:numel(blocks)
        ix = blocks{b};
        rate(:, ix{:}) = results{b}{1};
        carried(:, ix{:}) = results{b}{2};
        boundary = boundary + results{b}{3};
    end
    change = change + reshape(rate, size(U));
    species = species + reshape(carried, size(Q));
end

    function args = arguments(b)
        ix = blocks{b};
        gb = gk;
        if ~isscalar(gk)
            gb = gk(:, ix{:});
        end
        args = {Pk(:, ix{:}), gb, Qk(:, ix{:}), area, volume, ...
                c, k, firstOrder};
        if ~isscalar(volume)
            args(4:5) = {area(:, ix{:}), volume(:, ix{:})};
        end
    end
end

function [shape, blocks] = partition(counts, k)
% [faster, along, slower] cell counts and index blocks of whole pencils.
BLOCK_CELLS = 16384;
n = counts(k);
shape = [prod(counts(1:k-1)), n, prod(counts(k+1:end))];
if shape(3) > 1
    size3 = max(1, floor(BLOCK_CELLS / (shape(1) * n)));
    starts = 1:size3:shape(3);
    blocks = arrayfun(@(a) {':', ':', a:min(a+size3-1, shape(3))}, ...
        starts, 'UniformOutput', false);
else
    size1 = max(1, floor(BLOCK_CELLS / n));
    starts = 1:size1:shape(1);
    blocks = arrayfun(@(a) {a:min(a+size1-1, shape(1)), ':', ':'}, ...
        starts, 'UniformOutput', false);
end
end

function dt = stableStep(U, Q, c, G)
% Acoustic face speeds, including prescribed exterior states.
g = torchGas(Q, c);
P = torchPrimitive(U, g);
sound = sqrt(g .* P(end, :) ./ P(1, :));
rate = zeros(1, size(U, 2));
for k = 1:c.dimension
    shape = partition(c.counts_xyz, k);
    speed = reshape(abs(P(k+1, :)) + sound, shape);
    if strcmp(c.face_boundaries{2*k-1}.type, 'periodic')
        low = speed(:, end, :);
        high = speed(:, 1, :);
    else
        low = exteriorSpeed(P, g, c, k, -1, shape);
        high = exteriorSpeed(P, g, c, k, 1, shape);
    end
    face = max(cat(2, low, speed), cat(2, speed, high)) ...
        .* reshape(G.area{k}, shape + [0, 1, 0]);
    rate = rate + reshape(max(face(:, 1:end-1, :), face(:, 2:end, :)), 1, []);
end
dt = c.cfl / max(rate ./ G.volume);
end

function speed = exteriorSpeed(P, g, c, k, side, shape)
index = 1 + (side == 1) * (shape(2) - 1);
face = c.face_boundaries{2*k-1 + (side == 1)};
P = reshape(P, [size(P, 1), shape]);
P = reshape(P(:, :, index, :), size(P, 1), []);
if isscalar(g)
    g = repmat(g, 1, size(P, 2));
else
    g = reshape(g, shape);
    g = reshape(g(:, index, :), 1, []);
end
[P, g] = torchBoundaryGhost(P, g, zeros(0, size(P, 2)), face, k, side, ...
    c.reactive);
speed = abs(P(k+1, :)) + sqrt(g .* P(end, :) ./ P(1, :));
speed = reshape(speed, shape(1), 1, shape(3));
end
