function U = torchReference(kind, n, time, d)
%TORCHREFERENCE Analytic Euler cell averages, independent of the solver.
%   U = torchReference(kind, n, time, d) returns conservative states with
%   shape [d+2, reversed spatial axes] for gamma = 1.4.
%   'vortex'    translating isentropic vortex (NASA 20150018403)
%   'acoustic'  right-running linear mode along the diagonal
%   'shock'     stationary Mach 2 normal shock (NACA Report 1135)
if nargin < 3
    time = 0;
end
if nargin < 4
    d = 2;
end
assert(isscalar(n) && n >= 2 && n == fix(n) && any(d == 1:3) ...
    && isfinite(time), 'Invalid reference mesh, dimension or time');
x = ((1:n) - 0.5) / n;
switch kind
    case 'vortex'
        assert(d >= 2, 'The vortex requires two or three dimensions');
        U = vortex(10*x - 5, 10/n, time, d);
    case 'acoustic'
        U = acoustic(x, time, d);
    case 'shock'
        mach = 2;
        ratio = 2.4 * mach^2 / (0.4 * mach^2 + 2);
        up = [1; mach * sqrt(1.4); 1];
        down = [ratio; up(2) / ratio; (2.8 * mach^2 - 0.4) / 2.4];
        P = zeros(d + 2, n);
        P([1, 2, end], :) = up * (x < 0.5) + down * (x >= 0.5);
        U = conservative(P);
        if d > 1
            U = repmat(reshape(U, [d+2, ones(1, d-1), n]), ...
                [1, repmat(4, 1, d-1), 1]);
        end
    otherwise
        error('Unknown analytic reference');
end
end

function U = vortex(x, h, time, d)
% Two-point Gauss averages; 3D is a four-cell extrusion.
n = numel(x);
[Y, X] = ndgrid(x, x);
U = zeros(d + 2, n*n);
for sx = [-1, 1]
    for sy = [-1, 1]
        xx = mod(X(:)' + sx*h/sqrt(12) - time + 5, 10) - 5;
        yy = mod(Y(:)' + sy*h/sqrt(12) - time + 5, 10) - 5;
        r2 = xx.^2 + yy.^2;
        swirl = 5 / (2*pi) * exp(0.5 * (1 - r2));
        rho = (1 - 0.4 * 25 / (8 * 1.4 * pi^2) * exp(1 - r2)).^2.5;
        axial = 0.25 * ones(d - 2, n*n);
        U = U + 0.25 * conservative( ...
            [rho; 1 - yy.*swirl; 1 + xx.*swirl; axial; rho.^1.4]);
    end
end
U = reshape(U, [d + 2, n, n]);
if d == 3
    U = repmat(reshape(U, [5, 1, n, n]), [1, 4, 1, 1]);
end
end

function U = acoustic(x, time, d)
n = numel(x);
grids = cell(1, 3);
sides = {0, 0, 0};
sides(1:d) = {x};
[grids{:}] = ndgrid(sides{:});
phase = 2*pi * (grids{1} + grids{2} + grids{3} ...
    - (0.2*d + sqrt(1.4*d)) * time);
wave = 1e-6 * sin(phase(:)') * (sin(pi/n) / (pi/n))^d;
sound = sqrt(1.4 / d);
kinetic = 0.5 * d * 0.2^2;
U = [1 + wave; repmat(0.2 + (0.2 + sound) * wave, d, 1); ...
    2.5 + kinetic + (3.5 + kinetic + d*0.2*sound) * wave];
U = reshape(U, [d + 2, repmat(n, 1, d)]);
end

function U = conservative(P)
kinetic = 0.5 * P(1, :) .* sum(P(2:end-1, :).^2, 1);
U = [P(1, :); P(1, :) .* P(2:end-1, :); P(end, :) / 0.4 + kinetic];
end
