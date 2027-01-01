function [rate, species, outward] = ...
        torchSweep(P, g, Q, area, volume, c, k, firstOrder)
%TORCHSWEEP MUSCL rates of one block of pencils along direction k.
%   Arrays are [components, faster cells, cells along k, slower cells].
%   Returns the rates of the conservative state and of rho*Q, and the
%   outward flux through both domain ends. area and volume may be scalar.
%   Pure, for parallel workers.
[nv, lo, n, hi] = size(P);
nq = size(Q, 1);
low = c.face_boundaries{2*k-1}.type;
high = c.face_boundaries{2*k}.type;
[P, g, Q] = torchPad(P, g, Q, c, k);
L = P(:, :, 1:end-1, :);
R = P(:, :, 2:end, :);
if ~firstOrder
    D = R - L;
    half = 0.5 * limited(D(:, :, 1:end-1, :), D(:, :, 2:end, :), c.limiter);
    % Limited faces stay between the neighboring cells, so density and
    % pressure can only vanish up to roundoff next to a near vacuum.
    lowest = min(P(:, :), [], 2);
    highest = max(P(:, :), [], 2);
    if any(lowest([1, end]) <= 2e-12 + 1e-14 * highest([1, end]))
        inner = P([1, end], :, 2:end-1, :) - abs(half([1, end], :, :, :));
        half = half .* all(inner > 1e-12, 1);
    end
    first = zeros(nv, lo, 1, hi);
    last = first;
    if strcmp(low, 'periodic')
        first = half(:, :, end, :);
        last = half(:, :, 1, :);
    end
    L = L + cat(3, first, half);
    R = R - cat(3, half, last);
end
gl = g;
gr = g;
if ~isscalar(g)
    gl = g(:, :, 1:end-1, :);
    gr = g(:, :, 2:end, :);
end
% A wall reflects the reconstructed interior state, so mass, energy and
% species fluxes vanish up to roundoff.
if strcmp(low, 'wall')
    L(:, :, 1, :) = R(:, :, 1, :);
    L(k+1, :, 1, :) = -L(k+1, :, 1, :);
    if ~isscalar(g)
        gl(:, :, 1, :) = gr(:, :, 1, :);
    end
end
if strcmp(high, 'wall')
    R(:, :, end, :) = L(:, :, end, :);
    R(k+1, :, end, :) = -R(k+1, :, end, :);
    if ~isscalar(g)
        gr(:, :, end, :) = gl(:, :, end, :);
    end
end
F = torchFlux(c.flux, reshape(L, nv, []), reshape(R, nv, []), ...
    gl(:)', gr(:)', k);
F = reshape(F, nv, lo, n + 1, hi) .* area;
rate = (F(:, :, 1:end-1, :) - F(:, :, 2:end, :)) ./ volume;
outward = sum(reshape(F(:, :, end, :) - F(:, :, 1, :), nv, []), 2);
species = zeros(nq, lo, n, hi);
if nq > 0
    mass = F(1, :, :, :);
    carried = max(mass, 0) .* Q(:, :, 1:end-1, :) ...
        + min(mass, 0) .* Q(:, :, 2:end, :);
    species = (carried(:, :, 1:end-1, :) - carried(:, :, 2:end, :)) ...
        ./ volume;
end
end

function slope = limited(a, b, name)
% Limited slope from backward and forward differences.
switch name
    case 'VanLeer'
        slope = 2 * max(a .* b, 0) ./ (a + b + 1e-300);
    case 'Albada'
        slope = max(a .* b, 0) .* (a + b) ./ (a.^2 + b.^2 + 1e-300);
    case 'MINBEE'
        slope = oneSided(min(abs(a), abs(b)), a, b);
    case 'Superbee'
        x = abs(a);
        y = abs(b);
        slope = oneSided(max(min(2*x, y), min(x, 2*y)), a, b);
    otherwise
        x = abs(a);
        y = abs(b);
        slope = oneSided(min(2 * min(x, y), ...
            min((2*y + x) / 3, (y + 2*x) / 3)), a, b);
end
end

function slope = oneSided(magnitude, a, b)
slope = magnitude .* sign(b) .* (a .* b > 0);
end
