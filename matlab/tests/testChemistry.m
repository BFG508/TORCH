function testChemistry
%TESTCHEMISTRY Mixtures, ideal detonations, one-way inlets and probes.
for name = torchMixture()
    gas = torchChemistry(name{1});
    entry = torchMixture(name{1});
    at = {101325, 298.15};
    if strcmp(name{1}, 'ideal')
        at = {1, 1};
    end
    wave = torchChapmanJouguet(gas, at{:});
    for key = {'speed', 'pressure', 'temperature'}
        close(wave.(key{1}), entry.reference.(key{1}), 1e-3);
    end
    for model = {'arrhenius', 'znd'}
        wave = torchZndProfile(gas, at{:}, model{1});
        P = wave.primitive;
        D = wave.speed;
        close(P(1, :) .* (D - P(2, :)), wave.initial_density * D, 1e-12);
        close(P(3, :) + P(1, :) .* (D - P(2, :)).^2, ...
            at{1} + wave.initial_density * D^2, 1e-12);
        close(P(3, 1), wave.shocked_pressure, 1e-7);
        close(wave.initial_density * D / wave.density, ...
            sqrt(gas.gamma_product * wave.pressure / wave.density), 1e-7);
    end
end
wave = torchZndProfile(torchChemistry('ideal'), 1, 1);
close(wave.speed, 6.80947, 1e-6);
close(wave.half_reaction_length, 1, 1e-6);
assert(isempty(torchChapmanJouguet(torchChemistry('h2_o2', ...
    struct('heat_release', 0)), 101325, 298.15)));

% A closed vessel releases exactly the heat of the mixture.
for model = {'arrhenius', 'znd'}
    s = torchCreateSession(repmat([1; 0; 2e6], 1, 4), 1, 't_end', 1e-3, ...
        'boundaries', {'wall'}, 'reactive', true, 'mixture', 'h2_air', ...
        'kinetic_model', model{1});
    r = torchRunSession(s);
    total = torchSessionIntegral(r);
    assert(all(r.lam < 1e-6));
    close((total(end) - s.initial_integral(end)) / total(1), ...
        s.config.chemistry.heat_release, 1e-5);
    residual = torchBalanceResidual(r);
    assert(abs(residual(end)) < 1e-12 * s.initial_integral(end));
end

% Parameters can be replaced, and are checked.
gas = torchChemistry('h2_air', struct('heat_release', 1e6));
assert(strcmp(gas.mixture, 'custom') && gas.heat_release == 1e6);
gas = torchChemistry('h2_air', struct('reaction_cfl', 0.1));
assert(strcmp(gas.mixture, 'h2_air'));
for bad = {struct('gamma_product', 1), struct('heat_release', -1), ...
        struct('molar_mass_reactant', 0), struct('pre_exponential', NaN), ...
        struct('activation_energy', 'high'), struct('unknown', 1)}
    throws(@() torchChemistry('h2_o2', bad{1}), 'chemistry');
end
throws(@() torchChemistry('kerosene'), 'unknown mixture');
throws(@() torchPresetSession('sod_standard', 8, 'mixture', 'h2_o2'), ...
    'reactive');
time = zeros(1, 2);
for k = 1:2
    s = torchPresetSession('detonation_tube_1d', 60, ...
        'chemistry', struct('reaction_cfl', 0.01 * (k - 1)));
    s = torchRunSession(s, 'step_limit', 1);
    time(k) = s.time;
end
assert(time(2) < time(1));

% One-way reservoir: closed, subsonic and choked cells.
face = struct('type', 'stagnation_inlet', 'total_pressure', 2, ...
    'total_temperature', 1, 'gas_constant', 1, 'one_way', true);
P = torchBoundaryGhost([1, 1, 1; 0.3, 0.3, 0.3; 3, 1.8, 0.1], ...
    1.4 * ones(1, 3), zeros(0, 3), face, 1, -1, struct('reactive', false));
assert(isequal(P(:, 1), [1; -0.3; 3]));
mach = P(2, :) ./ sqrt(1.4 * P(3, :) ./ P(1, :));
assert(mach(2) > 0 && mach(2) < 1);
close(mach(3), 1, 1e-12);
close(P(3, 2:3) .* (1 + 0.2 * mach(2:3).^2).^3.5, 2, 1e-12);

% Probes time the exact shock of the Sod problem.
case_ = struct('preset', 'sod_standard', 'cells', 200, ...
    'outputs', struct('probes', [0.7; 0.75; 0.8]));
for adaptive = {false, struct('max_level', 1)}
    case_.adaptive = adaptive{1};
    [~, report] = torchRun(case_);
    close(report.probes.wave_speed, 1.7522, 0.02);
end
case_.outputs.probes = 2;
throws(@() torchRun(case_), 'inside the domain');
end

function close(actual, expected, tolerance)
assert(all(abs(actual ./ expected - 1) < tolerance), ...
    '%.10g is not %.10g', actual(1), expected(1));
end
