function thrust = torchExitThrust(s, face, ambient)
%TORCHEXITTHRUST Momentum thrust through one face of a uniform session.
%   Integrates (rho*u_n^2 + p - ambient)*area over the boundary cell layer.
%   In 2D the result is per unit depth [N/m]; in 3D it is a force [N].
if nargin < 2
    face = 'y_max';
end
if nargin < 3
    ambient = 101325;
end
c = s.config;
assert(~isfield(s, 'mesh'), 'Exit thrust needs a uniform session');
assert(isfinite(ambient) && ambient >= 0, ...
    'Ambient pressure must be finite and nonnegative');
position = find(strcmp(face, torchFaceKeys(c.dimension)));
assert(~isempty(position), 'Unknown face %s', face);
k = ceil(position / 2);
high = mod(position, 2) == 0;
n = c.counts_xyz;
shape = [prod(n(1:k-1)), n(k), prod(n(k+1:end))];
[U, Q] = torchFlatState(s);
P = torchPrimitive(U, torchGas(Q, c));
P = reshape(P, [size(P, 1), shape]);
G = torchSessionGrid(c);
area = reshape(G.area{k}, shape + [0, 1, 0]);
layer = reshape(P(:, :, 1 + high*(n(k) - 1), :), size(P, 1), []);
area = reshape(area(:, 1 + high*n(k), :), 1, []);
thrust = sum((layer(1, :) .* layer(k+1, :).^2 + layer(end, :) - ambient) ...
    .* area);
end
