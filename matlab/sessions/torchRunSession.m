function s = torchRunSession(s, varargin)
%TORCHRUNSESSION Run to the end time, or pause at a completed step.
%   s = torchRunSession(s, 'step_limit', n, ...) advances at most n steps.
%   Options: checkpoint, checkpoint_every (0), output_prefix, output_every
%   (1), formats ({'vtk','xdmf'}) and callback, called as callback(s) after
%   each step. Outputs never shorten a step, so a restarted run repeats the
%   uninterrupted sequence exactly.
p = inputParser;
addParameter(p, 'step_limit', Inf);
addParameter(p, 'checkpoint', '');
addParameter(p, 'checkpoint_every', 0);
addParameter(p, 'output_prefix', '');
addParameter(p, 'output_every', 1);
addParameter(p, 'formats', {'vtk', 'xdmf'});
addParameter(p, 'callback', []);
parse(p, varargin{:});
o = p.Results;
if isempty(o.step_limit)
    o.step_limit = Inf;
end
whole = @(x) isscalar(x) && x >= 0 && (isinf(x) || x == fix(x));
assert(whole(o.step_limit) && whole(o.checkpoint_every) ...
    && whole(o.output_every) && o.output_every >= 1, ...
    'Step intervals must be nonnegative integers');
assert(o.checkpoint_every == 0 || ~isempty(o.checkpoint), ...
    'checkpoint_every requires a checkpoint destination');
torchWorkers(s.workers);
c = s.config;
if ~isempty(o.output_prefix)
    torchWriteSeries(o.output_prefix, s, o.formats);
end
% Work on flat arrays; the session layout is rebuilt only when needed.
[U, Q] = torchFlatState(s);
operator = spatialOperator(s);
count = 0;
while s.time < c.t_end && count < o.step_limit
    [U, Q, dt, boundary, source] = step(s, U, Q, operator);
    s.time = min(s.time + dt, c.t_end);
    s.steps = s.steps + 1;
    s.boundary_integral = s.boundary_integral + boundary;
    s.source_integral = s.source_integral + source;
    count = count + 1;
    if isfield(s, 'mesh') && mod(s.steps, c.amr.regrid_every) == 0
        revision = s.mesh_revision;
        s = torchAdaptiveRegrid(torchRestoreState(s, U, Q));
        if s.mesh_revision > revision
            [U, Q] = torchFlatState(s);
            operator = spatialOperator(s);
        end
    end
    save = o.checkpoint_every > 0 && mod(s.steps, o.checkpoint_every) == 0;
    emit = ~isempty(o.output_prefix) && mod(s.steps, o.output_every) == 0;
    if save || emit || ~isempty(o.callback)
        s = torchRestoreState(s, U, Q);
    end
    if save
        torchWriteCheckpoint(o.checkpoint, s);
    end
    if emit
        torchWriteSeries(o.output_prefix, s, o.formats);
    end
    if ~isempty(o.callback)
        o.callback(s);
    end
end
s = torchRestoreState(s, U, Q);
if ~isempty(o.checkpoint)
    torchWriteCheckpoint(o.checkpoint, s);
end
if ~isempty(o.output_prefix)
    torchWriteSeries(o.output_prefix, s, o.formats);
end
end

function operator = spatialOperator(s)
c = s.config;
if isfield(s, 'mesh')
    kernel = @torchAdaptiveOperator;
    grid = s.mesh;
    volume = grid.volumes;
else
    kernel = @torchFiniteVolume;
    grid = torchSessionGrid(c);
    volume = grid.volume;
end
operator = struct('volume', volume, ...
    'dt', @(U, Q) kernel('dt', U, Q, c, grid), ...
    'advance', @(U, Q, dt) kernel('advance', U, Q, c, grid, s.workers, dt));
end

function [U, Q, dt, boundary, source] = step(s, U0, Q0, operator)
% One Strang-split step: half reaction, SSPRK2 transport, half reaction.
c = s.config;
assert(s.steps < c.max_steps, ...
    'Maximum steps reached before requested final time');
dt = min(operator.dt(U0, Q0), c.t_end - s.time);
if c.reactive
    dt = min(dt, torchReaction('dt', U0, Q0, c));
end
for retry = 1:60
    assert(isfinite(dt) && dt > 0 && s.time + dt > s.time, ...
        'Integration stalled before requested final time');
    U = U0;
    Q = Q0;
    if c.reactive
        [U, Q] = torchReaction('advance', U0, Q0, c, dt/2);
        allowed = operator.dt(U, Q);
        if dt > allowed * (1 + 1e-12)
            dt = min(dt/2, allowed);
            continue;
        end
        released = U(end, :) - U0(end, :);
    end
    try
        [U, Q, boundary, source] = operator.advance(U, Q, dt);
    catch ME
        if strcmp(ME.identifier, 'TORCH:Positivity')
            dt = dt/2;
            continue;
        end
        rethrow(ME);
    end
    if c.reactive
        transported = U(end, :);
        [U, Q] = torchReaction('advance', U, Q, c, dt/2);
        released = released + (U(end, :) - transported);
        source(end) = source(end) + sum(released .* operator.volume);
        assert(torchPhysicalState(U), ...
            'Reaction produced a nonphysical state');
    end
    return;
end
error('Could not find a positive, stable step');
end
