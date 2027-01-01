function testPhysics
%TESTPHYSICS Gas model, fluxes, chemistry, exact Riemann and boundaries.
P = [1, 2, 0.5; 30, -20, 0; 5, 1, -3; 1e5, 2e5, 1e4];
U = torchConservative(P, 1.4);
assert(all(all(abs(torchPrimitive(U, 1.4) - P) < 1e-9)));
assert(torchPhysicalState(U));
U(end, 2) = -1;
assert(~torchPhysicalState(U));

% Equal states give the physical flux; mirrored states mirrored fluxes.
for flux = {'hllc', 'rusanov'}
    for k = 1:2
        F = torchFlux(flux{1}, P, P, 1.4, 1.4, k);
        H = torchConservative(P, 1.4);
        exact = H .* P(k+1, :);
        exact(k+1, :) = exact(k+1, :) + P(end, :);
        exact(end, :) = exact(end, :) + P(end, :) .* P(k+1, :);
        assert(max(max(abs(F - exact) ./ max(abs(exact), 1))) < 1e-12);
        R = P(:, [2, 3, 1]);
        a = torchFlux(flux{1}, P, R, 1.4, 1.4, k);
        sign = ones(4, 1);
        sign(k+1) = -1;
        b = -sign .* torchFlux(flux{1}, sign .* R, sign .* P, 1.4, 1.4, k);
        assert(max(abs(a(:) - b(:))) < 1e-8 * max(abs(a(:))));
    end
end
throws(@() torchPresetSession('sod_standard', 20, 'flux', 'roe'), 'flux');

% Chemistry conserves total energy plus chemical energy and stays bounded.
c = struct('reactive', true, 'gamma', 1.4, ...
    'kinetic_model', 'arrhenius', 'chemistry', torchChemistry('h2_air'));
Q = [1, 0.5, 0];
U = torchConservative([1, 1, 1; 0, 10, 0; 1e6, 1e6, 1e6], torchGas(Q, c));
[V, B] = torchReaction('advance', U, Q, c, 1e-5);
assert(all(B >= 0 & B <= Q) && B(1) < 1 && isequal(V(:, 3), U(:, 3)));
release = (V(end, 1) - U(end, 1)) / (1 - B(1));
assert(abs((V(end, 2) - U(end, 2)) / (0.5 - B(2)) / release - 1) < 1e-9);

% Exact Riemann solution of Sod's problem (Toro, table 4.2).
[rho, u, p] = torchExactRiemann([0, 0.55, 0.75, 1], 0.2);
assert(max(abs(rho - [1, 0.42632, 0.26557, 0.125])) < 1e-4);
assert(max(abs(u([2, 3]) - 0.92745)) < 1e-4);
assert(max(abs(p([2, 3]) - 0.30313)) < 1e-4);
throws(@() torchExactRiemann(0.5, 1, 'u_l', -20, 'u_r', 20), 'vacuum');
errors = torchRiemannErrors(torchRunSession( ...
    torchPresetSession('sod_standard', 200)), 'sod_standard');
assert(errors.density.l1 < 4e-3);

% Boundary specifications.
c = struct('dimension', 2, 'geometry', 'annular', ...
    'counts_xyz', [8, 8], 'lengths_xyz', [0.5, 2*pi], ...
    'origins_xyz', [0.5, 0]);
faces = torchBoundaryFaces(c);
assert(strcmp(faces{1}.type, 'outflow') && strcmp(faces{3}.type, 'periodic'));
faces = torchBoundaryFaces(c, struct('x_min', 'wall'));
assert(strcmp(faces{1}.type, 'wall') && strcmp(faces{4}.type, 'periodic'));
throws(@() torchBoundaryFaces(c, struct('y_min', 'wall')), 'paired');
throws(@() torchBoundaryFaces(c, struct('left', 'wall')), 'face keys');
throws(@() torchBoundaryFaces(c, struct('x_min', struct('type', ...
    'inflow', 'primitive', [1, -5, 0, 1]))), 'into the domain');
end
