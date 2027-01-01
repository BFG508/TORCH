function [s, case_] = torchCaseSession(case_)
%TORCHCASESESSION Validate a TORCH case and create or restart its session.
%   See spec/case.md for the portable case format.
case_ = validateCase(case_);
sessionKeys = {'t_end', 'cfl', 'gamma', 'limiter', 'flux', 'reactive', ...
    'kinetic_model', 'mixture', 'chemistry', 'max_steps', 'geometry', ...
    'origins', 'workers'};
options = {};
for key = sessionKeys
    if isfield(case_, key{1})
        options(end+1:end+2) = {key{1}, case_.(key{1})};
    end
end
if given(case_, 'restart')
    assert(all(ismember(options(1:2:end), {'t_end', 'workers'})), ...
        ['A restart keeps its saved configuration; only t_end and ' ...
         'workers may change']);
    s = torchReadCheckpoint(case_.restart, 't_end', pick(case_, 't_end', []));
    s.workers = pick(case_, 'workers', 1);
    return;
end
if given(case_, 'boundaries')
    options = [options, {'boundaries', case_.boundaries}];
end
if given(case_, 'preset')
    preset = torchPreset(case_.preset);
    reactive = pick(case_, 'reactive', preset.reactive);
else
    reactive = pick(case_, 'reactive', false);
end
if reactive
    if given(case_, 'lambda')
        options = [options, {'lambda_init', case_.lambda}];
    end
    if strcmp(pick(case_, 'kinetic_model', 'arrhenius'), 'znd')
        options = [options, {'beta_init', pick(case_, 'beta', 1)}];
    end
end
if given(case_, 'adaptive') && ~isequal(case_.adaptive, false)
    options = [options, {'adaptive', case_.adaptive}];
end
if given(case_, 'preset')
    s = torchPresetSession(case_.preset, pick(case_, 'cells', []), ...
        'lengths', pick(case_, 'lengths', []), options{:});
    return;
end
template = case_.template;
d = numel(case_.cells);
c = struct('dimension', d, 'counts_xyz', case_.cells(:)', ...
    'geometry', pick(case_, 'geometry', 'cartesian'), ...
    'lengths_xyz', reshape(pick(case_, 'lengths', ones(1, d)), 1, []), ...
    'origins_xyz', reshape(pick(case_, 'origins', zeros(1, d)), 1, []));
state = rmfield(template, 'name');
state = [fieldnames(state), struct2cell(state)]';
P = torchTemplatePrimitive(template.name, c, state{:});
if ~isfield(case_, 't_end')
    options = [options, {'t_end', 1e-4}];
end
s = torchCreateSession(P, c.lengths_xyz, options{:});
end

function case_ = validateCase(case_)
assert(isstruct(case_) && isscalar(case_), 'A case must be a JSON object');
known(case_, 'case', {'format', 'version', 'preset', 'template', 'restart', ...
    'dimension', 'cells', 'lengths', 'boundaries', 'lambda', 'beta', ...
    'adaptive', 'stop_after_steps', 'outputs', 'diagnostics', 't_end', ...
    'cfl', 'gamma', 'limiter', 'flux', 'reactive', 'kinetic_model', ...
    'mixture', 'chemistry', 'max_steps', 'geometry', 'origins', 'workers'});
assert(strcmp(pick(case_, 'format', 'TORCH case'), 'TORCH case') ...
    && pick(case_, 'version', 1) == 1, 'Unsupported case format or version');
assert(given(case_, 'preset') + given(case_, 'template') ...
    + given(case_, 'restart') == 1, ...
    'Give exactly one of preset, template or restart');
assert(~given(case_, 'template') || given(case_, 'cells'), ...
    'Template cases need cells');
known(pick(case_, 'outputs', struct), 'outputs', {'checkpoint', ...
    'checkpoint_every', 'series', 'output_every', 'formats', 'csv', ...
    'report', 'vtk', 'xdmf', 'figure', 'field', 'slice_axis', 'slice_index', ...
    'probes', 'probes_csv'});
known(pick(case_, 'diagnostics', struct), 'diagnostics', ...
    {'riemann', 'exit_face', 'ambient_pressure'});
end

function known(value, name, allowed)
extra = setdiff(fieldnames(value), allowed);
assert(isempty(extra), 'Unknown %s keys: %s', name, strjoin(extra, ', '));
end

function yes = given(value, key)
yes = isfield(value, key) && ~isempty(value.(key));
end

function value = pick(value, key, default)
if given(value, key)
    value = value.(key);
else
    value = default;
end
end
