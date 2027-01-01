function [P, g, Q] = torchBoundaryGhost(P, g, Q, f, d, side, c)
%TORCHBOUNDARYGHOST Exterior face states from interior primitive columns.
%   side is the outward normal sign along local direction d. Q holds one row
%   per species (lambda, then beta); c is the session configuration.
normal = d + 1;
switch f.type
    case 'wall'
        P(normal, :) = -P(normal, :);
    case {'inflow', 'stagnation_inlet'}
        interior = {P, g, Q};
        if c.reactive
            g(:) = torchMixtureGamma(parameter(f, 'lambda'), c.chemistry);
        end
        Q = fillFractions(Q, f, true(1, size(Q, 2)));
        if strcmp(f.type, 'inflow')
            P = repmat(f.primitive(:), 1, size(P, 2));
        elseif parameter(f, 'one_way', false)
            closed = P(end, :) >= f.total_pressure;
            P = expansion(P, g, f, normal, side);
            P(:, closed) = interior{1}(:, closed);
            P(normal, closed) = -P(normal, closed);
            g(closed) = interior{2}(closed);
            Q(:, closed) = interior{3}(:, closed);
        else
            P = reservoir(P, interior{2}, g, f, normal, side);
        end
    case 'pressure_outlet'
        [P, g, Q] = outlet(P, g, Q, f, normal, side, c);
end
end

function P = expansion(P, g, f, normal, side)
% Isentropic expansion to the interior pressure, at most choked.
power = g ./ (g - 1);
total = f.total_pressure;
throat = min(max(P(end, :), total * (2 ./ (g + 1)).^power), total);
heat = f.gas_constant * f.total_temperature;
ratio = (throat / total).^(1 ./ power);
P(2:end-1, :) = 0;
P(normal, :) = -side * sqrt(2 * power .* heat .* (1 - ratio));
P(end, :) = throat;
P(1, :) = throat ./ (heat * ratio);
end

function P = reservoir(P, interior, g, f, normal, side)
% Subsonic inlet from total conditions and the outgoing invariant.
sound = sqrt(interior .* P(end, :) ./ P(1, :));
J = -side * P(normal, :) - 2 * sound ./ (interior - 1);
a0sq = g * f.gas_constant * f.total_temperature;
A = (g + 1) ./ (g - 1);
D = J.^2 - A .* (0.5 * (g - 1) .* J.^2 - a0sq);
assert(all(D >= 0), 'No subsonic reservoir-inlet solution');
a = (-J + sqrt(D)) ./ A;
speed = J + 2 * a ./ (g - 1);
choked = speed >= a;
a(choked) = sqrt(2 * a0sq(choked) ./ (g(choked) + 1));
speed(choked) = a(choked);
assert(all(speed >= 0 & a > 0), ...
    'Reservoir cannot supply inflow against the interior pressure');
P(2:end-1, :) = 0;
P(normal, :) = -side * speed;
P(end, :) = f.total_pressure * (a.^2 ./ a0sq).^(g ./ (g - 1));
P(1, :) = g .* P(end, :) ./ a.^2;
end

function [P, g, Q] = outlet(P, g, Q, f, normal, side, c)
% Isentropic pressure outlet; supersonic outflow is extrapolated.
a = sqrt(g .* P(end, :) ./ P(1, :));
un = side * P(normal, :);
subsonic = un < a;
rho = P(1, :) .* (f.pressure ./ P(end, :)).^(1 ./ g);
speed = un + 2 * (a - sqrt(g * f.pressure ./ rho)) ./ (g - 1);
back = subsonic & (speed < 0 | un < 0);
assert(~any(back) || isfield(f, 'backflow'), ...
    'Pressure outlet backflow requires an explicit backflow primitive state');
P(1, subsonic) = rho(subsonic);
P(end, subsonic) = f.pressure;
P(normal, subsonic) = side * speed(subsonic);
if any(back)
    P(:, back) = repmat(f.backflow(:), 1, sum(back));
    if c.reactive
        g(back) = torchMixtureGamma(parameter(f, 'lambda'), c.chemistry);
    end
    Q = fillFractions(Q, f, back);
end
end

function Q = fillFractions(Q, f, mask)
names = {'lambda', 'beta'};
for k = 1:size(Q, 1)
    Q(k, mask) = parameter(f, names{k});
end
end

function value = parameter(f, name, value)
if nargin < 3
    value = 1;
end
if isfield(f, name)
    value = f.(name);
end
end
