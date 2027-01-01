function report = torchBenchmark(varargin)
%TORCHBENCHMARK Median step times of representative sessions.
%   report = torchBenchmark('quick', true, 'workers', [1, 4], ...
%       'steps', 5, 'repeats', 3, 'output', 'out/benchmark-matlab.json')
%   The cases match python/torchBenchmark.py. Timings are informational:
%   they depend on the machine and never fail a check.
p = inputParser;
addParameter(p, 'quick', false);
addParameter(p, 'workers', 1);
addParameter(p, 'steps', 5);
addParameter(p, 'repeats', 3);
addParameter(p, 'warmup', 2);
addParameter(p, 'output', 'out/benchmark-matlab.json');
parse(p, varargin{:});
o = p.Results;
for value = [o.steps, o.repeats, o.warmup]
    assert(value >= 1 && value == fix(value), ...
        'Steps, repeats and warmup must be positive');
end
cases = { ... % dimension, geometry, full and quick cells, reactive, adaptive
    1, 'cartesian', 2000, 512, false, false; ...
    2, 'cartesian', 200, 96, false, false; ...
    3, 'cartesian', 48, 24, false, false; ...
    3, 'spherical', 48, 24, false, false; ...
    3, 'annular', 32, 16, true, false; ...
    2, 'cartesian', 48, 16, false, true; ...
    3, 'cartesian', 16, 8, false, true};
rows = {};
for k = 1:size(cases, 1)
    [d, geometry, n, small, reactive, adaptive] = cases{k, :};
    if o.quick
        n = small;
    end
    initial = makeSession(d, geometry, n, reactive, adaptive);
    for workers = o.workers
        initial.workers = workers;
        warm = torchRunSession(initial, 'step_limit', o.warmup);
        samples = zeros(1, o.repeats);
        for trial = 1:o.repeats
            start = tic;
            s = torchRunSession(warm, 'step_limit', o.steps);
            samples(trial) = toc(start) / o.steps;
        end
        cells = numel(s.state) / (d + 2);
        residual = abs(torchBalanceResidual(s)) ...
            ./ max(abs(s.initial_integral), 1);
        row = struct('dimension', d, 'geometry', geometry, ...
            'cells', cells, 'reactive', reactive, 'adaptive', adaptive, ...
            'workers', workers, 'measured_steps', o.steps, ...
            'seconds_per_step', median(samples), ...
            'seconds_per_step_samples', samples, ...
            'cell_updates_per_second', cells / median(samples), ...
            'relative_balance_linf', max(residual));
        rows{end+1} = row; %#ok<AGROW>
        fprintf(['%dD %-11s reactive=%d adaptive=%d workers=%d ' ...
            'cells=%7d: %8.2f ms/step\n'], d, geometry, reactive, ...
            adaptive, workers, cells, 1000 * row.seconds_per_step);
    end
end
report = struct('schema_version', 2, 'suite', 'TORCH session benchmark', ...
    'implementation', 'matlab', 'runtime', version, ...
    'platform', computer, 'results', {rows});
if ~isempty(o.output)
    torchAtomicText(o.output, jsonencode(report));
    fprintf('Report: %s\n', o.output);
end
end

function s = makeSession(d, geometry, n, reactive, adaptive)
% Smooth pressure pulse along x with a uniform drift.
x = ((1:n) - 0.5) / n;
pulse = (1 + (1e6 - 1) * reactive) * (1 + 0.3 * exp(-((x - 0.5) / 0.1).^2));
P = 0.1 * ones(d + 2, n^(d-1), n);
P(1, :, :) = 1;
P(end, :, :) = repmat(pulse, n^(d-1), 1);
P = reshape(P, [d + 2, repmat(n, 1, d)]);
origins = zeros(1, d);
lengths = ones(1, d);
if ~strcmp(geometry, 'cartesian')
    origins = [0.5, 0.3, 0];
    lengths = [0.5, 1, 1];
end
s = torchCreateSession(P, lengths, 'origins', origins, ...
    'geometry', geometry, 'reactive', reactive, 't_end', 10);
if adaptive
    s = torchAdaptiveSession(s, struct('max_level', 1, ...
        'refine_threshold', 0.02, 'coarsen_threshold', 0.005));
end
end
