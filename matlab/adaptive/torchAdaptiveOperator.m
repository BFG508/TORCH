function varargout = torchAdaptiveOperator(action, U, Q, c, M, workers, dt)
%TORCHADAPTIVEOPERATOR Finite volumes on adaptive leaves.
%   Same actions and results as torchFiniteVolume, with the mesh M from
%   torchAdaptiveMesh in place of the metric grid. All leaves share one
%   global time step and one conservative flux per coarse/fine subface.
if nargin < 6
    workers = 1;
end
switch action
    case 'dt'
        varargout = {stableStep(U, Q, c, M)};
    case 'rhs'
        [dU, dQ, boundary, source] = rates(U, Q, c, M, workers, false);
        varargout = {dU, dQ, boundary, source};
    case 'advance'
        operator = @(U, Q, first) rates(U, Q, c, M, workers, first);
        [U, Q, boundary, source] = torchAdvance(operator, U, Q, dt);
        varargout = {U, Q, boundary, source};
    otherwise
        error('Unknown adaptive operation');
end
end

function dt = stableStep(U, Q, c, M)
[L, R, gl, gr] = torchAdaptiveFaces(M, U, Q, c, true);
speed = max(sqrt(gl .* L(end, :) ./ L(1, :)), 0);
other = sqrt(gr .* R(end, :) ./ R(1, :));
for k = 1:c.dimension
    r = M.ranges{k};
    speed(r) = max(speed(r) + abs(L(k+1, r)), other(r) + abs(R(k+1, r)));
end
rate = (speed .* M.areas) * M.touching;
dt = c.cfl / max(0.5 * rate ./ M.volumes);
end

function [change, species, boundary, integrated] = ...
        rates(U, Q, c, M, workers, firstOrder)
BATCH_FACES = 16384;
[L, R, gl, gr, ql, qr] = torchAdaptiveFaces(M, U, Q, c, ~firstOrder);
jobs = cell(0, 2);
for k = 1:c.dimension
    r = M.ranges{k};
    for start = 1:BATCH_FACES:numel(r)
        jobs(end+1, :) = {k, r(start:min(end, start+BATCH_FACES-1))}; %#ok<AGROW>
    end
end
results = torchParallelMap(@torchFlux, 1, @arguments, size(jobs, 1), workers);
F = zeros(size(L));
for j = 1:size(jobs, 1)
    F(:, jobs{j, 2}) = results{j}{1};
end
F = F .* M.areas;
change = -(F * M.outflow) ./ M.volumes;
species = zeros(size(Q));
if ~isempty(Q)
    carried = max(F(1, :), 0) .* ql + min(F(1, :), 0) .* qr;
    species = -(carried * M.outflow) ./ M.volumes;
end
boundary = sum(F(:, M.sides == 1), 2) - sum(F(:, M.sides == -1), 2);
integrated = zeros(size(U, 1), 1);
if ~strcmp(c.geometry, 'cartesian')
    source = torchMetricSource(torchPrimitive(U, torchGas(Q, c)), ...
        M.divergence, c);
    change = change + source;
    integrated = sum(source .* M.volumes, 2);
end

    function args = arguments(j)
        [direction, ids] = jobs{j, :};
        if isscalar(gl)
            args = {c.flux, L(:, ids), R(:, ids), gl, gr, direction};
        else
            args = {c.flux, L(:, ids), R(:, ids), gl(ids), gr(ids), direction};
        end
    end
end
