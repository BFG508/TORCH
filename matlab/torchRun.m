function [s, report] = torchRun(case_, callback)
%TORCHRUN Build, run and report a portable TORCH case.
%   [s, report] = torchRun('case.json')
%   [s, report] = torchRun(struct('preset', 'sod_standard', ...))
%   Runs the case described in spec/case.md, writes the requested outputs and
%   returns the final session and its diagnostics. The optional callback is
%   called with the session after every step.
setupTorch;
if nargin < 2
    callback = [];
end
if ischar(case_) || isa(case_, 'string')
    case_ = jsondecode(fileread(char(case_)));
end
[s, case_] = torchCaseSession(case_);
out = struct('checkpoint', '', 'checkpoint_every', 0, 'series', '', ...
    'output_every', 1, 'formats', {{'vtk', 'xdmf'}}, 'csv', '', ...
    'report', '', 'vtk', '', 'xdmf', '', 'figure', '', ...
    'field', 'Pressure', 'slice_axis', 'z', 'slice_index', [], ...
    'probes', [], 'probes_csv', '');
out = merge(out, case_, 'outputs');
diagnostics = struct('riemann', false, 'exit_face', '', ...
    'ambient_pressure', 101325);
diagnostics = merge(diagnostics, case_, 'diagnostics');
limit = Inf;
if isfield(case_, 'stop_after_steps')
    limit = case_.stop_after_steps;
end
detonation = torchDetonationReport(s);
after = callback;
if ~isempty(out.probes)
    probes = torchProbes('start', s, out.probes);
    after = @follow;
end
start = tic;
s = torchRunSession(s, 'step_limit', limit, 'checkpoint', out.checkpoint, ...
    'checkpoint_every', out.checkpoint_every, 'output_prefix', out.series, ...
    'output_every', out.output_every, ...
    'formats', reshape(cellstr(out.formats), 1, []), 'callback', after);

report = struct('format', 'TORCH report', 'version', 1, ...
    'implementation', 'matlab', 'case', case_, 'config', s.config, ...
    'time', s.time, 'steps', s.steps, ...
    'completed', s.time == s.config.t_end, 'run_id', s.run_id, ...
    'conservation', torchConservationReport(s), 'wall_time_s', toc(start));
if isfield(s, 'mesh')
    report.leaves = numel(s.mesh.levels);
    report.budget_limited = s.budget_limited;
end
if diagnostics.riemann
    report.riemann_errors = torchRiemannErrors(s, case_.preset);
end
if ~isempty(diagnostics.exit_face)
    report.exit_thrust = struct('face', diagnostics.exit_face, ...
        'ambient_pressure', diagnostics.ambient_pressure, ...
        'value', torchExitThrust(s, diagnostics.exit_face, ...
            diagnostics.ambient_pressure));
end

if ~isempty(detonation)
    report.detonation = detonation;
end
written = struct;
if ~isempty(out.probes)
    report.probes = torchProbes('report', probes);
    if ~isempty(out.probes_csv)
        torchProbes('write', probes, out.probes_csv);
        written.probes_csv = out.probes_csv;
    end
end
for key = {'csv', 'vtk', 'xdmf'}
    path = out.(key{1});
    if ~isempty(path)
        torchExportSession(path, s);
        written.(key{1}) = path;
    end
end
if ~isempty(out.figure)
    preset = '';
    if diagnostics.riemann
        preset = case_.preset;
    end
    index = out.slice_index;
    if ~isempty(index)
        index = index + 1;      % case files count from zero
    end
    written.figure = torchSaveFigure(out.figure, s, 'field', out.field, ...
        'normal', out.slice_axis - 'w', 'index', index, 'riemann', preset);
end
report.outputs = written;
if ~isempty(out.report)
    file = report;
    if isfield(file, 'probes')      % lists also for a single value
        file.probes = structfun(@num2cell, file.probes, ...
            'UniformOutput', false);
        file.probes.points = cellfun(@num2cell, ...
            num2cell(report.probes.points, 2), 'UniformOutput', false);
    end
    torchAtomicText(out.report, jsonencode(file));
    report.outputs.report = out.report;
end

    function follow(current)
        probes = torchProbes('record', probes, current);
        if ~isempty(callback)
            callback(current);
        end
    end
end

function defaults = merge(defaults, case_, key)
if ~isfield(case_, key) || isempty(case_.(key))
    return;
end
for name = fieldnames(case_.(key))'
    if ~isempty(case_.(key).(name{1}))
        defaults.(name{1}) = case_.(key).(name{1});
    end
end
end
