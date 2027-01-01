function s = torchAdaptiveRegrid(s, refine, coarsen)
%TORCHADAPTIVEREGRID Conservative refinement and sibling coarsening.
%   s = torchAdaptiveRegrid(s) adapts by the density/pressure jump indicator.
%   s = torchAdaptiveRegrid(s, refine, coarsen) refines an explicit leaf mask
%   and optionally disables coarsening. Meshes stay 2:1 balanced, and the
%   cell capacity defers a refinement as a whole, never partially.
if nargin < 3
    coarsen = true;
end
M = s.mesh;
c = s.config;
o = c.amr;
d = c.dimension;
[U, Q] = torchFlatState(s);
N = size(U, 2);
[L, R, gl, gr] = torchAdaptiveFaces(M, U, Q, c, false);
a = L([1, end], :);
b = R([1, end], :);
jumps = max(abs(a - b) ./ max(abs(a) + abs(b), 1e-14), [], 1)';
cells = [M.left(M.left > 0); M.right(M.right > 0)];
indicator = accumarray(cells, [jumps(M.left > 0); jumps(M.right > 0)], ...
    [N, 1], @max);
if nargin < 2 || isempty(refine)
    refine = indicator > o.refine_threshold;
end
assert(numel(refine) == N, 'Refinement mask must match leaves');
tag = (logical(refine(:)) | M.levels < o.min_level) & M.levels < o.max_level;
i = M.left(M.interior);
j = M.right(M.interior);
for iteration = 1:o.max_level+1
    level = M.levels + tag;
    low = [j(level(i) > level(j) + 1); i(level(j) > level(i) + 1)];
    if isempty(low)
        break;
    end
    tag(low) = true;
end
eligible = coarsen & M.levels > o.min_level & ~tag ...
    & indicator < o.coarsen_threshold;
[group, parents] = coarseningGroups(M, eligible, tag, i, j);
growth = 2^d - 1;
count = N + (sum(tag) - size(parents, 1)) * growth;
s.budget_limited = count > o.max_cells;
if s.budget_limited
    tag(:) = false;
end
s.regrids = s.regrids + 1;
if ~any(tag) && isempty(parents)
    return;
end

kept = ~tag & group == 0;
keys = M.keys(kept, :);
state = U(:, kept);
species = Q(:, kept);
if ~isempty(parents)
    ids = find(group > 0);
    n = numel(ids);
    total = sparse(1:n, group(ids), 1, n, size(parents, 1));
    weights = M.volumes(ids);
    keys = [keys; parents];
    state = [state, ((U(:, ids) .* weights) * total) ./ (weights * total)];
    mass = U(1, ids) .* weights;
    mean = ((Q(:, ids) .* mass) * total) ./ (mass * total);
    species = [species, max(0, min(1, mean))];
end
if any(tag)
    gradient = {};
    if o.order == 2
        gradient = torchAdaptiveGradient(M, U, torchConservative(L, gl), ...
            torchConservative(R, gr));
    end
    ids = find(tag);
    [children, values] = prolong(M, U, gradient, ids, c);
    keys = [keys; children];
    state = [state, values];
    species = [species, Q(:, repelem(ids, growth + 1, 1))];
end
[keys, order] = sortrows(keys, [1, d+1:-1:2]);
s.mesh = torchAdaptiveMesh(c, keys);
s = torchRestoreState(s, state(:, order), species(:, order));
s.mesh_revision = s.mesh_revision + 1;
end

function [group, parents] = coarseningGroups(M, eligible, tag, i, j)
% Complete sibling sets whose removal keeps the 2:1 balance.
group = zeros(numel(tag), 1);
ids = find(eligible);
if isempty(ids)
    parents = zeros(0, size(M.keys, 2));
    return;
end
[parents, ~, member] = unique( ...
    [M.levels(ids) - 1, floor(M.keys(ids, 2:end) / 2)], 'rows');
group(ids) = member;
accepted = accumarray(member, 1) == 2^(size(M.keys, 2) - 1);
for pair = {i, j; j, i}'
    [a, b] = pair{:};
    blocked = group(a) > 0 & group(a) ~= group(b) ...
        & M.levels(b) + tag(b) > M.levels(a);
    accepted(group(a(blocked))) = false;
end
number = [0; cumsum(accepted) .* accepted];
group = number(group + 1);
parents = parents(accepted, :);
end

function [keys, values] = prolong(M, U, gradient, ids, c)
% Conservative linear child states of the refined leaves.
d = c.dimension;
n = numel(ids);
siblings = 2^d;
bits = zeros(siblings, d);
for k = 1:d
    bits(:, k) = bitget(0:siblings-1, k);
end
parent = repelem((1:n)', siblings, 1);
source = ids(parent);
keys = [M.levels(source) + 1, 2*M.keys(source, 2:end) + repmat(bits, n, 1)];
values = U(:, source);
if isempty(gradient)
    return;
end
lo = c.origins_xyz + keys(:, 2:end) .* (c.lengths_xyz ./ c.counts_xyz ...
    ./ 2.^keys(:, 1));
hi = lo + 0.5 * M.widths(source, :);
offset = 0.5 * (lo + hi) - M.centers(source, :);
change = zeros(size(values));
for a = 1:d
    change = change + offset(:, a)' .* gradient{a}(:, source);
end
% Correct the volume-weighted mean on curved cells.
weights = torchAdaptiveVolume(c, lo, hi)';
total = sparse(1:n*siblings, parent, 1, n*siblings, n);
mean = ((change .* weights) * total) ./ (weights * total);
trial = values + change - mean(:, parent);
internal = trial(end, :) - 0.5 * sum(trial(2:end-1, :).^2, 1) ./ trial(1, :);
bad = ~(trial(1, :) > 1e-12 & internal > 1e-12) * total > 0;
trial(:, bad(parent)) = values(:, bad(parent));
values = trial;
end
