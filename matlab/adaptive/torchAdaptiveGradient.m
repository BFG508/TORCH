function [gradient, dL, dR] = torchAdaptiveGradient(M, values, L, R)
%TORCHADAPTIVEGRADIENT Least-squares slopes with an extrema limiter.
%   L and R are the unreconstructed face states of the leaf values. Returns
%   gradient{direction}(component, leaf) and the reconstructed increments of
%   the left and right face states.
[nv, N] = size(values);
d = size(M.centers, 2);
hasL = M.left > 0;
hasR = M.right > 0;
left = M.left(hasL);
right = M.right(hasR);
difference = R - L;
vector = cell(1, d);
for a = 1:d
    vector{a} = (difference .* M.weighted_displacement(:, a)') * M.touching;
end
gradient = cell(1, d);
for a = 1:d
    gradient{a} = zeros(nv, N);
    for b = 1:d
        gradient{a} = gradient{a} + M.inverse(:, a, b)' .* vector{b};
    end
end
dL = zeros(size(L));
dR = dL;
for a = 1:d
    dL(:, hasL) = dL(:, hasL) + M.offset_left(hasL, a)' .* gradient{a}(:, left);
    dR(:, hasR) = dR(:, hasR) + M.offset_right(hasR, a)' ...
        .* gradient{a}(:, right);
end
theta = ones(nv, N);
cells = [left; right];
for v = 1:nv
    seen = [R(v, hasL)'; L(v, hasR)'];
    own = values(v, :)';
    room = [min(accumarray(cells, seen, [N, 1], @min), own) - own, ...
            max(accumarray(cells, seen, [N, 1], @max), own) - own];
    change = [dL(v, hasL)'; dR(v, hasR)'];
    ratio = ones(size(change));
    up = change > 1e-14;
    ratio(up) = room(cells(up), 2) ./ change(up);
    down = change < -1e-14;
    ratio(down) = room(cells(down), 1) ./ change(down);
    theta(v, :) = min(1, accumarray(cells, ratio, [N, 1], @min))';
end
for a = 1:d
    gradient{a} = gradient{a} .* theta;
end
dL(:, hasL) = dL(:, hasL) .* theta(:, left);
dR(:, hasR) = dR(:, hasR) .* theta(:, right);
end
