function testFixtures
%TESTFIXTURES Agreement with the shared reference data in fixtures/.
root = fullfile(fileparts(mfilename('fullpath')), '..', '..');
records = jsondecode(fileread(fullfile(root, 'fixtures', 'cases.json')));
if isstruct(records)
    records = num2cell(records);
end
for k = 1:numel(records)
    record = records{k};
    s = torchCaseSession(record.input);
    wave = torchDetonationReport(s);
    assert(isempty(wave) == ~isfield(record, 'detonation'), record.name);
    if ~isempty(wave)
        for key = fieldnames(record.detonation)'
            close(wave.(key{1}), record.detonation.(key{1}), 1e-11, ...
                [record.name ' ' key{1}]);
        end
    end
    s = torchRunSession(s, 'step_limit', 3);
    compare(s, stage(record, 1), record.name);
end

for name = {'presets.json', 'mixtures.json'}
    catalog = fullfile(fileparts(which('torchPreset')), name{1});
    assert(isequal(fileread(catalog), ...
        fileread(fullfile(root, 'spec', name{1}))), ...
        'The catalog differs from spec/%s', name{1});
end

if ~torchHasHdf5
    disp('testFixtures: checkpoints skipped (no HDF5 support)');
    return;
end
files = dir(fullfile(root, 'fixtures', 'checkpoints', '*.h5'));
assert(~isempty(files), 'Checkpoint fixtures are missing');
names = cellfun(@(r) r.name, records, 'UniformOutput', false);
for k = 1:numel(files)
    % <implementation>_<case>.h5, paused at the first stage.
    name = regexprep(files(k).name, '^[a-z]+_(.*)\.h5$', '$1');
    record = records{strcmp(names, name)};
    s = torchReadCheckpoint(fullfile(files(k).folder, files(k).name));
    compare(s, stage(record, 1), files(k).name);
    s = torchRunSession(s, 'step_limit', 3);
    compare(s, stage(record, 2), files(k).name);
end

legacy = fullfile(root, 'fixtures', 'legacy');
state = warning('off', 'TORCH:Legacy');
restore = onCleanup(@() warning(state));
files = dir(fullfile(legacy, '*.h5'));
assert(numel(files) >= 8, 'Legacy fixtures are missing');
for k = 1:numel(files)
    s = torchReadCheckpoint(fullfile(legacy, files(k).name));
    s = torchRunSession(s, 'step_limit', 2);
    residual = abs(torchBalanceResidual(s)) ./ max(abs(s.initial_integral), 1);
    assert(max(residual) < 1e-12, '%s loses conservation', files(k).name);
end
for name = {'annular_2d', 'adaptive_2d'}
    path = fullfile(legacy, ['v2.0_' name{1}]);
    s = torchRunSession(torchReadCheckpoint([path '.h5']), 'step_limit', 3);
    expected = torchReadCheckpoint([path '_plus3.h5']);
    close(torchFlatState(s), torchFlatState(expected), 1e-12, name{1});
end
end

function out = stage(record, index)
out = record.stages;
if iscell(out)
    out = out{index};
else
    out = out(index);
end
end

function compare(s, expected, name)
[U, Q] = torchFlatState(s);
assert(s.steps == expected.steps, '%s: different step count', name);
close(s.time, expected.time, 1e-12, name);
if isfield(s, 'mesh')
    assert(isequal(s.mesh.keys, expected.leaves), '%s: other mesh', name);
end
close(U, expected.state, 1e-11, name);
if ~isempty(Q)
    close(Q, reshape(expected.fractions, size(Q)), 1e-10, name);
end
scale = max(abs(s.initial_integral), 1);
for pair = {s.boundary_integral, expected.outward_flux; ...
        s.source_integral, expected.sources}'
    error_ = abs(pair{1} - pair{2}(:)) ./ scale;
    assert(all(error_ < 1e-10), '%s: different balances', name);
end
end

function close(actual, expected, tolerance, name)
% Every component is compared on the scale of its largest value.
scale = max(max(abs(expected), [], 2), 1e-3 * max(abs(expected(:))));
worst = max(max(abs(actual - expected) ./ scale));
assert(worst < tolerance, '%s: relative difference %.2e', name, worst);
end
