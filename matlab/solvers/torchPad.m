function [P, g, Q] = torchPad(P, g, Q, c, k)
%TORCHPAD Add one boundary layer on both sides of swept direction k.
%   Arrays are [components, faster cells, cells along k, slower cells].
[nv, lo, n, hi] = size(P);
nq = size(Q, 1);
low = c.face_boundaries{2*k-1};
if strcmp(low.type, 'periodic')
    wrap = [n, 1:n, 1];
    P = P(:, :, wrap, :);
    Q = Q(:, :, wrap, :);
    if ~isscalar(g)
        g = g(:, :, wrap, :);
    end
    return;
end
wrap = [1, 1:n, n];
interior = P;
fractions = Q;
gammas = g;
P = P(:, :, wrap, :);
Q = Q(:, :, wrap, :);
if ~isscalar(g)
    g = g(:, :, wrap, :);
end
for side = [-1, 1]
    from = 1 + (side == 1) * (n - 1);
    to = 1 + (side == 1) * (n + 1);
    face = c.face_boundaries{2*k-1 + (side == 1)};
    plane = gammas;
    if isscalar(plane)
        plane = repmat(plane, 1, lo*hi);
    else
        plane = reshape(plane(:, :, from, :), 1, []);
    end
    [ghost, plane, q] = torchBoundaryGhost( ...
        reshape(interior(:, :, from, :), nv, []), plane, ...
        reshape(fractions(:, :, from, :), nq, lo*hi), face, k, side, ...
        c.reactive);
    P(:, :, to, :) = reshape(ghost, nv, lo, 1, hi);
    Q(:, :, to, :) = reshape(q, nq, lo, 1, hi);
    if ~isscalar(g)
        g(:, :, to, :) = reshape(plane, 1, lo, 1, hi);
    end
end
end
