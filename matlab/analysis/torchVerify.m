function report = torchVerify(varargin)
%TORCHVERIFY Mesh studies against analytic solutions, for both fluxes.
%   report = torchVerify('quick', true, 'output', 'out/verification.json')
%   Every case checks the observed order of the density error and the
%   conservation balances. output '' skips the JSON report.
p = inputParser;
addParameter(p, 'quick', false);
addParameter(p, 'output', 'out/verification-matlab.json');
parse(p, varargin{:});
o = p.Results;
studies = { ... % case, dimensions, full meshes, quick meshes, minimum order
    'vortex', 2:3, [24, 48, 96], [16, 32], 1.0; ...
    'acoustic', 1:3, [12, 24, 48], [8, 16], 1.0; ...
    'shock', 1:3, [80, 160, 320], [40, 80], 0.6; ...
    'adaptive_advection', 1:3, [16, 32, 64], [12, 24], 1.7; ...
    'detonation', 1, [200, 400, 800], [100, 200], 0.3};
checks = {};
results = {};
for flux = {'hllc', 'rusanov'}
    for k = 1:size(studies, 1)
        [kind, dimensions, meshes, small, order] = studies{k, :};
        if o.quick
            meshes = small;
        end
        for d = dimensions
            minimum = order;
            if strcmp(kind, 'acoustic') && d == 1 && ~o.quick
                minimum = 1.6;
            end
            [check, rows] = verifyCase(kind, d, flux{1}, meshes, minimum);
            checks{end+1} = check; %#ok<AGROW>
            results = [results, rows]; %#ok<AGROW>
            printCheck(check);
        end
    end
end
passed = cellfun(@(check) check.passed, checks);
report = struct('schema_version', 2, ...
    'suite', 'TORCH analytic verification', 'implementation', 'matlab', ...
    'runtime', version, 'quick', o.quick, 'passed', all(passed), ...
    'checks', {checks}, 'results', {results});
if ~isempty(o.output)
    torchAtomicText(o.output, jsonencode(report));
    fprintf('Report: %s\n', o.output);
end
end

function [check, rows] = verifyCase(kind, d, flux, meshes, minimum)
roundoff = 5e-13;
rows = cell(1, numel(meshes));
ok = true;
for j = 1:numel(meshes)
    if strcmp(kind, 'adaptive_advection')
        row = adaptiveAdvection(meshes(j), d, flux);
    elseif strcmp(kind, 'detonation')
        row = detonation(meshes(j), flux);
    else
        row = measureCase(kind, meshes(j), d, flux);
    end
    ok = ok && row.balance_linf < 2e-10;
    if strcmp(kind, 'shock')
        ok = ok && row.plateau_linf < 0.03 ...
            && row.shock_position_error < 2 / meshes(1);
    end
    rows{j} = row;
end
if strcmp(kind, 'detonation')
    ok = ok && row.speed_error < 0.01 * (1 + (numel(meshes) < 3));
end
errors = cellfun(@(row) row.density_l1, rows);
orders = log2(errors(1:end-1) ./ errors(2:end));
exact = errors(2:end) <= roundoff;
orders(exact | errors(1:end-1) <= roundoff) = NaN;
if strcmp(kind, 'shock')
    % The position of a captured shock inside its cells makes single
    % orders oscillate: require decreasing errors and the mean order.
    ok = ok && all(orders > 0) && mean(orders) > minimum;
else
    ok = ok && all(exact | orders > minimum);
end
check = struct('case', kind, 'dimension', d, 'flux', flux, ...
    'observed_density_orders', orders, 'passed', ok);
end

function row = measureCase(kind, n, d, flux)
initial = torchReference(kind, n, 0, d);
lengths = ones(1, d);
options = {'t_end', 0.05, 'boundaries', repmat({'periodic'}, 1, d)};
if strcmp(kind, 'vortex')
    lengths(1:2) = 10;
    origins = zeros(1, d);
    origins(1:2) = -5;
    options = [options, {'t_end', 0.5, 'origins', origins}];
end
P = reshape(torchPrimitive(reshape(initial, d+2, []), 1.4), size(initial));
if strcmp(kind, 'shock')
    faces = struct('x_min', struct('type', 'inflow', 'primitive', P(:, 1)'), ...
        'x_max', struct('type', 'pressure_outlet', 'pressure', P(end)));
    for axis = 'yz'
        if axis - 'w' <= d
            faces.([axis '_min']) = 'periodic';
            faces.([axis '_max']) = 'periodic';
        end
    end
    options{4} = faces;
end
s = torchCreateSession(P, lengths, options{:}, 'flux', flux);
s = torchRunSession(s);
exact = initial;
if ~strcmp(kind, 'shock')
    exact = torchReference(kind, n, s.time, d);
end
difference = reshape(abs(s.state - exact), d + 2, []);
row = struct('case', kind, 'dimension', d, 'flux', flux, ...
    'counts', s.config.counts_xyz, 'time', s.time, 'steps', s.steps, ...
    'density_l1', mean(difference(1, :)), ...
    'conservative_l1', mean(difference(:)), 'balance_linf', balance(s));
if strcmp(kind, 'shock')
    x = ((1:n) - 0.5) / n;
    density = reshape(difference(1, :), [], n);
    row.plateau_linf = max(max(density(:, x < 0.3 | x > 0.7)));
    [~, position] = max(abs(diff(mean(reshape(s.state(1, :), [], n), 1))));
    row.shock_position_error = abs(position/n - 0.5);
end
end

function row = adaptiveAdvection(n, d, flux)
% Entropy wave advected across a fixed coarse/fine interface.
wave = @(x, h) 1 + 0.2 * sin(pi*h) ./ (pi*h) .* sin(2*pi*x);
P = ones(d + 2, 4^(d-1), n);
P(1, :, :) = repmat(wave(((1:n) - 0.5) / n, 1/n), 4^(d-1), 1);
P(2:end-1, :, :) = 0;
P(2, :, :) = 0.5;
P = reshape(P, [d + 2, repmat(4, 1, d-1), n]);
s = torchCreateSession(P, ones(1, d), 't_end', 0.1, 'flux', flux, ...
    'boundaries', repmat({'periodic'}, 1, d));
s = torchAdaptiveSession(s, struct('max_level', 1, 'refine_threshold', 1, ...
    'coarsen_threshold', 0, 'regrid_every', 10000));
s = torchAdaptiveRegrid(s, s.mesh.centers(:, 1) < 0.5, false);
s = torchRunSession(s);
exact = wave(s.mesh.centers(:, 1) - 0.5 * s.time, s.mesh.widths(:, 1))';
row = struct('case', 'adaptive_advection', 'dimension', d, 'flux', flux, ...
    'counts', s.config.counts_xyz, 'leaves', numel(s.mesh.levels), ...
    'time', s.time, 'steps', s.steps, ...
    'density_l1', sum(abs(s.state(1, :) - exact) .* s.mesh.volumes), ...
    'balance_linf', balance(s));
end

function row = detonation(n, flux)
% Steady Zeldovich-von Neumann-Doring wave of the ideal mixture.
width = 40;
start = 15;
gas = torchChemistry('ideal');
wave = torchZndProfile(gas, 1, 1);
[P, fraction] = profile(0);
s = torchRunSession(torchCreateSession(P, width, 't_end', 3, 'flux', flux, ...
    'reactive', true, 'mixture', 'ideal', 'lambda_init', fraction));
[exact, fraction] = profile(s.time);
exact = torchConservative(exact, torchMixtureGamma(fraction, gas));
difference = abs(s.state - exact);
P = torchPrimitive(s.state, torchGas(s.lam, s.config));
k = find(P(end, :) > 10, 1, 'last');
front = k - 0.5 + (P(end, k) - 10) / (P(end, k) - P(end, k+1));
speed = (front * width / n - start) / s.time;
row = struct('case', 'detonation', 'dimension', 1, 'flux', flux, ...
    'counts', n, 'time', s.time, 'steps', s.steps, ...
    'density_l1', mean(difference(1, :)), ...
    'conservative_l1', mean(difference(:)), 'balance_linf', balance(s), ...
    'speed', speed, 'speed_error', abs(speed / wave.speed - 1));

    function [P, fraction] = profile(time)
        behind = start + wave.speed * time - ((1:n) - 0.5) * width / n;
        burned = behind > 0;
        behind = min(behind(burned), wave.distance(end));
        P = repmat([1; 0; 1; 1], 1, n);
        P(:, burned) = interp1(wave.distance', ...
            [wave.primitive; wave.reactant]', behind')';
        fraction = P(4, :);
        P = P(1:3, :);
    end
end

function value = balance(s)
value = max(abs(torchBalanceResidual(s)) ./ max(abs(s.initial_integral), 1));
end

function printCheck(check)
status = {'FAIL', 'PASS'};
orders = strrep(sprintf(' %.2f', check.observed_density_orders), ...
    'NaN', 'roundoff');
fprintf('%s %s %dD %s: density orders%s\n', status{1 + check.passed}, ...
    check.flux, check.dimension, check.('case'), orders);
end
