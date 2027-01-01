function M = torchAdaptiveMesh(c, K)
%TORCHADAPTIVEMESH Balanced dyadic forest with one flux per subface.
%   M = torchAdaptiveMesh(c)     base mesh of a configuration with c.amr
%   M = torchAdaptiveMesh(c, K)  leaves with keys [level, i, j, k]
%   Leaves are sorted by level, then z, y, x with x fastest. Faces are
%   grouped by direction (M.ranges{k}); M.left and M.right hold the adjacent
%   leaves, or 0 outside the domain.
d = c.dimension;
o = c.amr;
counts = c.counts_xyz;
assert(prod(counts) * 2^(d*o.min_level) <= o.max_cells, ...
    'AMR capacity cannot cover the minimum level');
if nargin < 2
    a = {0, 0, 0};
    for k = 1:d
        a{k} = 0:counts(k)-1;
    end
    [x, y, z] = ndgrid(a{:});
    K = [x(:), y(:), z(:)];
    K = [zeros(size(K, 1), 1), K(:, 1:d)];
end
assert(isnumeric(K) && size(K, 2) == d+1 && ~isempty(K) ...
    && size(K, 1) <= o.max_cells && all(K(:) == fix(K(:))), ...
    'Invalid adaptive leaf keys');
K = sortrows(double(K), [1, d+1:-1:2]);
levels = K(:, 1);
index = K(:, 2:end);
N = numel(levels);
assert(all(levels >= 0 & levels <= o.max_level), ...
    'Leaf level is outside configured bounds');
inside = index >= 0 & index < counts .* 2.^levels;
assert(all(inside(:)), 'Leaf indices are outside the domain');
% Codes increase in canonical order. They stay below 2^53 by construction.
total = counts * 2^o.max_level;
stride = [1, cumprod(total)];
codes = encode(levels, index);
validateCover();

scale = 2.^(o.max_level - levels);
low = index .* scale;
unit = c.lengths_xyz ./ total;
origin = c.origins_xyz;
lo = origin + low .* unit;
hi = origin + (low + scale) .* unit;
centers = 0.5 * (lo + hi);
widths = hi - lo;
V = torchAdaptiveVolume(c, lo, hi);
assert(all(isfinite(V) & V > 0), 'Invalid adaptive volumes');
divergence = cell(1, d);
for k = 1:d
    divergence{k} = ((torchAdaptiveArea(c, k, hi(:, k), lo, hi) ...
        - torchAdaptiveArea(c, k, lo(:, k), lo, hi)) ./ V)';
end

ranges = cell(1, d);
parts = cell(1, d);
first = 1;
for k = 1:d
    parts{k} = facesAlong(k);
    ranges{k} = first:first + size(parts{k}, 1) - 1;
    first = first + size(parts{k}, 1);
end
faces = vertcat(parts{:});
L = faces(:, 1);
R = faces(:, 2);
facelo = origin + faces(:, 4:3+d) .* unit;
facehi = origin + faces(:, 4+d:3+2*d) .* unit;
center = 0.5 * (facelo + facehi);
A = zeros(numel(L), 1);
offL = zeros(numel(L), d);
offR = offL;
for k = 1:d
    r = ranges{k};
    center(r, k) = origin(k) + faces(r, 3) * unit(k);
    A(r) = torchAdaptiveArea(c, k, center(r, k), facelo(r, :), facehi(r, :));
end
hasL = L > 0;
hasR = R > 0;
offL(hasL, :) = center(hasL, :) - centers(L(hasL), :);
offR(hasR, :) = center(hasR, :) - centers(R(hasR), :);
for k = 1:d
    % Normal offsets are exact half widths, also across a periodic seam.
    r = ranges{k}(hasL(ranges{k}));
    offL(r, k) = 0.5 * widths(L(r), k);
    r = ranges{k}(hasR(ranges{k}));
    offR(r, k) = -0.5 * widths(R(r), k);
end
delta = offL - offR;
delta(~hasL, :) = -2 * offR(~hasL, :);
delta(~hasR, :) = 2 * offL(~hasR, :);

% Sparse incidence turns face values into leaf sums in one product.
F = numel(L);
onLeft = sparse(find(hasL), L(hasL), 1, F, N);
onRight = sparse(find(hasR), R(hasR), 1, F, N);
weighted = delta ./ sum(delta.^2, 2);
matrix = zeros(N, d, d);
for a = 1:d
    for b = 1:d
        matrix(:, a, b) = (onLeft + onRight)' * (weighted(:, a) .* delta(:, b));
    end
end
M = struct('keys', K, 'levels', levels, 'low', lo, 'high', hi, ...
    'centers', centers, 'widths', widths, 'volumes', V', ...
    'divergence', {divergence}, 'left', L, 'right', R, ...
    'sides', double(~hasR) - double(~hasL), 'ranges', {ranges}, ...
    'areas', A', 'offset_left', offL, 'offset_right', offR, ...
    'weighted_displacement', weighted, 'inverse', invert(matrix), ...
    'outflow', onLeft - onRight, 'touching', onLeft + onRight, ...
    'interior', hasL & hasR);

    function code = encode(level, idx)
        code = level * stride(end) + idx * stride(1:d)';
    end

    function leaf = lookup(level, idx)
        [~, leaf] = ismember(encode(level, idx), codes);
    end

    function validateCover()
        assert(all(diff(codes) > 0), 'Duplicate leaf keys');
        level = levels;
        idx = index;
        while any(level > 0)
            keep = level > 0;
            level = level(keep) - 1;
            idx = floor(idx(keep, :) / 2);
            assert(~any(lookup(level, idx)), 'Overlapping adaptive cells');
        end
        root = floor(index ./ 2.^levels) * [1, cumprod(counts(1:end-1))]';
        covered = accumarray(root + 1, 2.^(-d*levels), [prod(counts), 1]);
        assert(all(covered == 1), 'Adaptive leaves leave domain holes');
    end

    function rows = facesAlong(k)
        % Rows [left, right, position, integer low, integer high].
        neighbor = index;
        neighbor(:, k) = neighbor(:, k) + 1;
        outside = neighbor(:, k) == counts(k) * 2.^levels;
        high = low + scale;
        rows = zeros(0, 3 + 2*d);
        ids = (1:N)';
        if strcmp(c.face_boundaries{2*k-1}.type, 'periodic')
            neighbor(outside, k) = 0;
        else
            e = ids(outside);
            rows = [e, 0*e, high(e, k), low(e, :), high(e, :)];
            e = ids(index(:, k) == 0);
            rows = [rows; 0*e, e, low(e, k), low(e, :), high(e, :)];
            ids = ids(~outside);
        end
        % The neighbor is at the same level, one coarser or one finer;
        % anything else violates the 2:1 balance.
        found = lookup(levels(ids), neighbor(ids, :));
        e = found == 0 & levels(ids) > 0;
        found(e) = lookup(levels(ids(e)) - 1, ...
            floor(neighbor(ids(e), :) / 2));
        e = ids(found > 0);
        rows = [rows; e, found(found > 0), high(e, k), low(e, :), high(e, :)];
        e = ids(found == 0);
        if isempty(e)
            return;
        end
        half = scale(e) / 2;
        for child = 0:2^d-1
            bits = bitget(child, 1:d);
            if bits(k)
                continue;
            end
            found = lookup(levels(e) + 1, 2*neighbor(e, :) + bits);
            assert(all(found), 'Adaptive mesh must be face-balanced 2:1');
            sub = low(e, :) + bits .* half;
            rows = [rows; e, found, high(e, k), sub, sub + half]; %#ok<AGROW>
        end
    end
end

function inverse = invert(A)
% Explicit inverses of N symmetric d-by-d matrices stored as [N, d, d].
d = size(A, 2);
if d == 1
    inverse = 1 ./ A;
    return;
end
if d == 2
    inverse = cat(3, [A(:, 2, 2), -A(:, 2, 1)], [-A(:, 1, 2), A(:, 1, 1)]);
    determinant = A(:, 1, 1) .* A(:, 2, 2) - A(:, 1, 2) .* A(:, 2, 1);
else
    inverse = zeros(size(A));
    for i = 1:3
        for j = 1:3
            p = mod(j + [0, 1], 3) + 1;
            q = mod(i + [0, 1], 3) + 1;
            inverse(:, i, j) = A(:, p(1), q(1)) .* A(:, p(2), q(2)) ...
                - A(:, p(1), q(2)) .* A(:, p(2), q(1));
        end
    end
    determinant = sum(squeeze(A(:, 1, :)) .* inverse(:, :, 1), 2);
end
inverse = inverse ./ determinant;
end
