function out = torchProbes(action, varargin)
%TORCHPROBES Time histories of the cells that contain fixed points.
%   h = torchProbes('start', s, points)  one row of x,y,z per point
%   h = torchProbes('record', h, s)      add the state of a session
%   r = torchProbes('report', h)         peaks, arrivals and wave speeds
%   torchProbes('write', h, path)        CSV, one row per step and point
%   A wave arrives when the pressure first reaches twice its initial value;
%   the time is interpolated between steps. Missing values are NaN.
switch action
    case 'start'
        out = start(varargin{:});
    case 'record'
        out = record(varargin{:});
    case 'report'
        out = summary(varargin{:});
    case 'write'
        write(varargin{:});
    otherwise
        error('Unknown probe operation');
end
end

function h = start(s, points)
c = s.config;
if c.dimension == 1
    points = points(:);
end
assert(isnumeric(points) && ~isempty(points) ...
    && size(points, 2) == c.dimension && all(all( ...
    points >= c.origins_xyz & points < c.origins_xyz + c.lengths_xyz)), ...
    'Probes need one point inside the domain each');
h = struct('config', c, 'points', points, 'time', [], 'values', {{}}, ...
    'arrival', NaN(1, size(points, 1)));
h = record(h, s);
end

function h = record(h, s)
c = h.config;
place = (h.points - c.origins_xyz) ./ c.lengths_xyz .* c.counts_xyz;
count = size(place, 1);
cells = zeros(1, count);
for k = 1:count
    if isfield(s, 'mesh')
        index = floor(place(k, :) .* 2.^s.mesh.levels);
        cells(k) = find(all(s.mesh.keys(:, 2:end) == index, 2), 1);
    else
        index = min(floor(place(k, :)), c.counts_xyz - 1);
        cells(k) = 1 + index * cumprod([1, c.counts_xyz(1:end-1)])';
    end
end
[U, Q] = torchFlatState(s);
Q = Q(:, cells);
P = [torchPrimitive(U(:, cells), torchGas(Q, c)); Q];
pressure = c.dimension + 2;
if ~isempty(h.values)
    level = 2 * h.values{1}(pressure, :);
    before = h.values{end}(pressure, :);
    now = P(pressure, :);
    new = isnan(h.arrival) & now >= level;
    h.arrival(new) = h.time(end) + (s.time - h.time(end)) ...
        * (level(new) - before(new)) ./ (now(new) - before(new));
end
h.time(end+1) = s.time;
h.values{end+1} = P;
end

function r = summary(h)
d = h.config.dimension;
pressure = cellfun(@(P) P(d + 2, :), h.values, 'UniformOutput', false);
X = [h.points, zeros(size(h.points, 1), 3 - d)];
X = torchMapPoints(h.config, X);
distance = sqrt(sum(diff(X, 1, 1).^2, 2))';
time = abs(diff(h.arrival));
time(time == 0) = NaN;
r = struct('points', h.points, ...
    'peak_pressure', max(vertcat(pressure{:}), [], 1), ...
    'arrival_time', h.arrival, 'wave_speed', distance ./ time);
end

function write(h, path)
names = [{'time', 'probe', 'rho'}, ...
    strcat('u_', torchCoordinates(h.config)), {'p', 'lambda', 'beta'}];
width = size(h.values{1}, 1) + 2;
row = [strjoin(repmat({'%.17g'}, 1, width), ','), '\n'];
torchAtomicText(path, @stream);

    function stream(fid)
        fprintf(fid, '%s\n', strjoin(names(1:width), ','));
        for k = 1:numel(h.time)
            P = h.values{k};
            probe = 0:size(P, 2)-1;
            fprintf(fid, row, [h.time(k) * ones(size(probe)); probe; P]);
        end
    end
end
