function testSession
%TESTSESSION Integration contracts, metric equilibria and validation.
geometries = {'cartesian', 'cylindrical', 'annular', 'spherical'};
for d = 1:3
    for geometry = geometries
        spec = torchGuiModel('defaults', d, geometry{1});
        counts = [8, 6, 5];
        spec.counts = counts(1:d);
        % Each preset and template of every geometry starts physical.
        for name = torchGuiModel('presets', d, geometry{1})
            spec.preset = name{1};
            s = torchCaseSession(torchGuiModel('case', spec));
            assert(torchPhysicalState(torchFlatState(s)));
        end
        % A uniform gas at rest stays at rest up to roundoff.
        spec.preset = 'uniform';
        spec.t_end = 1;
        s = torchCaseSession(torchGuiModel('case', spec));
        r = torchRunSession(s, 'step_limit', 5);
        U = torchFlatState(r);
        assert(max(max(abs(U(2:end-1, :)))) < 1e-7 * 101325, ...
            '%dD %s: gas at rest moves', d, geometry{1});
        assert(r.steps == 5 && balance(r) < 1e-12);
    end
end

% Pausing at any step repeats the uninterrupted run exactly.
for model = {'arrhenius', 'znd'}
    s = torchPresetSession('rde_chamber_2d', [10, 8], ...
        'kinetic_model', model{1});
    a = torchRunSession(s, 'step_limit', 6);
    b = torchRunSession(torchRunSession(s, 'step_limit', 2), 'step_limit', 4);
    assert(isequal(a, b));
    assert(balance(a) < 1e-12);
end
s = torchRunSession(torchPresetSession('sod_standard', 40));
assert(s.time == s.config.t_end && abs(balance(s)) < 1e-12);

% Closed walls conserve mass and energy up to roundoff.
s = torchRunSession(torchPresetSession('explosion_2d', [12, 12], ...
    't_end', 0.05, 'boundaries', {'wall', 'wall'}));
assert(all(abs(s.boundary_integral([1, end])) < 1e-15));

% Thrust of a uniform jet through its exit plane.
P = repmat([2; 0; 50; 2e5], 1, 4 * 5);
s = torchCreateSession(reshape(P, [4, 5, 4]), [3, 1], 't_end', 1);
assert(abs(torchExitThrust(s, 'y_max', 1e5) / (3 * (5000 + 1e5)) - 1) < 1e-12);

% Invalid input is rejected before any computation.
make = @(varargin) torchCreateSession(ones(3, 8), 1, varargin{:});
throws(@() make(), 't_end');
throws(@() make('t_end', 1, 'limiter', 'none'), 'limiter');
throws(@() make('t_end', 1, 'cfl', 2), 'cfl');
throws(@() make('t_end', 1, 'beta_init', 1), 'composition');
throws(@() make('t_end', 1, 'boundaries', {'open'}), 'boundary');
throws(@() torchPreset('sod'), 'Unknown preset');
throws(@() torchCaseSession(struct('preset', 'sod_standard', 'cfd', 1)), ...
    'Unknown case keys');
throws(@() torchCaseSession(struct('cells', 10)), 'exactly one');
limited = make('t_end', 1, 'max_steps', 2);
throws(@() torchRunSession(limited), 'maximum steps');
end

function value = balance(s)
value = max(abs(torchBalanceResidual(s)) ./ max(abs(s.initial_integral), 1));
end
