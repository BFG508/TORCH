function [rho, u, p] = torchExactRiemann(x, t, varargin)
%TORCHEXACTRIEMANN Exact ideal-gas Riemann solution (Toro, chapter 4).
%   [rho, u, p] = torchExactRiemann(x, t, 'rho_l', 1, ...)
%   Options with Sod's problem as default: x0, gamma, rho_l, u_l, p_l,
%   rho_r, u_r, p_r, max_iter and tol. Vacuum is unsupported.
o = inputParser;
addParameter(o, 'x0', 0.5);
addParameter(o, 'gamma', 1.4);
addParameter(o, 'rho_l', 1);
addParameter(o, 'u_l', 0);
addParameter(o, 'p_l', 1);
addParameter(o, 'rho_r', 0.125);
addParameter(o, 'u_r', 0);
addParameter(o, 'p_r', 0.1);
addParameter(o, 'max_iter', 100);
addParameter(o, 'tol', 1e-8);
parse(o, varargin{:});
o = o.Results;
g = o.gamma;
assert(isvector(x) && all(isfinite(x)) && isfinite(t) && t >= 0 && g > 1 ...
    && min([o.rho_l, o.p_l, o.rho_r, o.p_r, o.tol]) > 0, ...
    'Require physical Riemann states, gamma > 1 and t >= 0');
left = x <= o.x0;
if t == 0
    rho = o.rho_r + (o.rho_l - o.rho_r) * left;
    u = o.u_r + (o.u_l - o.u_r) * left;
    p = o.p_r + (o.p_l - o.p_r) * left;
    return;
end
al = sqrt(g * o.p_l / o.rho_l);
ar = sqrt(g * o.p_r / o.rho_r);
assert(o.u_r - o.u_l < 2 * (al + ar) / (g - 1), ...
    'Vacuum-generating Riemann states are not supported');
ps = max(o.tol, 0.5 * (o.p_l + o.p_r) ...
    - 0.125 * (o.u_r - o.u_l) * (o.rho_l + o.rho_r) * (al + ar));
converged = false;
for iteration = 1:o.max_iter
    [fl, dfl] = pressureFunction(ps, o.p_l, o.rho_l, al, g);
    [fr, dfr] = pressureFunction(ps, o.p_r, o.rho_r, ar, g);
    next = max(1e-10, ps - (fl + fr + o.u_r - o.u_l) / (dfl + dfr));
    converged = abs(next - ps) / (0.5 * (next + ps)) < o.tol;
    ps = next;
    if converged
        break;
    end
end
assert(converged, 'Exact Riemann pressure iteration did not converge');
us = 0.5 * (o.u_l + o.u_r) + 0.5 * ( ...
    pressureFunction(ps, o.p_r, o.rho_r, ar, g) ...
    - pressureFunction(ps, o.p_l, o.rho_l, al, g));

% The right side is the mirror image of the left one.
s = (x - o.x0) / t;
left = s < us;
rho = zeros(size(x));
u = rho;
p = rho;
[rho(left), u(left), p(left)] = ...
    sample(s(left), o.rho_l, o.u_l, o.p_l, al, us, ps, g);
[rho(~left), u(~left), p(~left)] = ...
    sample(-s(~left), o.rho_r, -o.u_r, o.p_r, ar, -us, ps, g);
u(~left) = -u(~left);
end

function [f, df] = pressureFunction(p, pk, rhok, ak, g)
if p > pk
    a = 2 / ((g + 1) * rhok);
    b = (g - 1) / (g + 1) * pk;
    f = (p - pk) * sqrt(a / (p + b));
    df = sqrt(a / (p + b)) * (1 - 0.5 * (p - pk) / (p + b));
else
    f = 2 * ak / (g - 1) * ((p / pk)^((g - 1) / (2*g)) - 1);
    df = (p / pk)^(-(g + 1) / (2*g)) / (rhok * ak);
end
end

function [rho, u, p] = sample(s, rhok, uk, pk, ak, us, ps, g)
% States left of the contact at the similarity coordinates s.
rho = rhok * ones(size(s));
u = uk * ones(size(s));
p = pk * ones(size(s));
if ps > pk
    ratio = (g - 1) / (g + 1);
    shock = uk - ak * sqrt((g + 1) / (2*g) * ps / pk + (g - 1) / (2*g));
    star = s >= shock;
    rho(star) = rhok * (ps / pk + ratio) / (1 + ratio * ps / pk);
else
    tail = us - ak * (ps / pk)^((g - 1) / (2*g));
    star = s > tail;
    rho(star) = rhok * (ps / pk)^(1 / g);
    fan = s >= uk - ak & ~star;
    a = 2 / (g + 1) * (ak + 0.5 * (g - 1) * (uk - s(fan)));
    rho(fan) = rhok * (a / ak).^(2 / (g - 1));
    u(fan) = 2 / (g + 1) * (ak + 0.5 * (g - 1) * uk + s(fan));
    p(fan) = pk * (a / ak).^(2*g / (g - 1));
end
u(star) = us;
p(star) = ps;
end
