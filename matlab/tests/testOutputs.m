function testOutputs
%TESTOUTPUTS Checkpoints, exports, temporal series, cases and figures.
folder = tempname;
mkdir(folder);
cleanup = onCleanup(@() rmdir(folder, 's'));
file = @(name) fullfile(folder, name);
sessions = { ...
    torchPresetSession('sod_standard', 20), ...
    torchPresetSession('rde_chamber_2d', [8, 8], 'kinetic_model', 'znd'), ...
    torchCaseSession(struct('template', struct('name', 'radial_blast'), ...
        'geometry', 'annular', 'cells', [6, 5, 4], ...
        'lengths', [0.5, 1, 1], 'origins', [0.5, 0, 0])), ...
    torchPresetSession('explosion_2d', [8, 8], ...
        'adaptive', struct('max_level', 1))};
extensions = {'.vtr', '.vtr', '.vts', '.vtu'};
for k = 1:numel(sessions)
    s = torchRunSession(sessions{k}, 'step_limit', 2);
    [U, Q] = torchFlatState(s);

    % CSV: one header plus one full-precision row per cell.
    torchExportSession(file('state.csv'), s);
    table = dlmread(file('state.csv'), ',', 1, 0); %#ok<DLMRD>
    header = regexp(fileread(file('state.csv')), '^[^\n]*', 'match', 'once');
    column = strcmp(strsplit(header, ','), 'rho');
    assert(isequal(table(:, column)', U(1, :)));

    path = file(['state' extensions{k}]);
    torchExportSession(path, s);
    text = fileread(path);
    rho = regexp(text, 'Name="rho"[^>]*>([^<]*)<', 'tokens', 'once');
    assert(isequal(sscanf(rho{1}, '%f')', U(1, :)));
    throws(@() torchWriteVTK(file('state.vtp'), s), extensions{k});

    % Every field can be drawn; slices default to the middle.
    for name = torchSessionFields(s)
        plane = torchSessionPlane(s, name{1});
        assert(all(isfinite(plane.values)) && ~isempty(plane.profile));
    end
    if ~torchHasHdf5
        continue;
    end

    % A restart is exact and continues the uninterrupted run.
    torchWriteCheckpoint(file('state.h5'), s);
    r = torchReadCheckpoint(file('state.h5'));
    assert(isequal(r.state, s.state) && isequal(r.time, s.time));
    assert(isequal(r.config, s.config) && strcmp(r.run_id, s.run_id));
    a = torchRunSession(s, 'step_limit', 3);
    b = torchRunSession(r, 'step_limit', 3);
    assert(isequal(a.state, b.state) && isequal(a.beta, b.beta));
    throws(@() torchReadCheckpoint(file('state.h5'), 't_end', 0), 'end time');

    % XDMF snapshots are restart files too.
    torchExportSession(file('view.xdmf'), s);
    r = torchReadCheckpoint(file('view.h5'));
    assert(isequal(r.state, s.state));
    cells = h5read(file('view.h5'), '/mesh/cells');
    assert(isequal(size(cells), [2^s.config.dimension, size(U, 2)]));
    stored = h5read(file('view.h5'), '/fields/rho');
    assert(isequal(stored', U(1, :)) && size(Q, 2) == size(U, 2));

    % Series grow across restarts and reject other runs.
    prefix = file(sprintf('series%d', k));
    r = torchRunSession(s, 'step_limit', 2, 'output_prefix', prefix);
    torchRunSession(r, 'step_limit', 1, 'output_prefix', prefix);
    data = torchReadSeries(prefix);
    assert(isequal([data.frames.step], 2:5));
    assert(numel(strfind(fileread([prefix '.pvd']), '<DataSet')) == 4);
    throws(@() torchWriteSeries(prefix, s), 'ahead');
    other = s;
    other.run_id = 'other';
    throws(@() torchWriteSeries(prefix, other), 'another run');
end

if torchHasHdf5
    % Corrupt files are rejected with one error identifier.
    h5write(file('state.h5'), '/state/rho', -U(1, :)');
    try
        torchReadCheckpoint(file('state.h5'));
        error('A nonphysical checkpoint was accepted');
    catch ME
        assert(strcmp(ME.identifier, 'TORCH:Checkpoint'), ME.message);
    end
end

% A case file produces its report, exports and figure.
case_ = torchGuiModel('case', torchGuiModel('defaults', 1));
case_.cells = 50;
case_.outputs = struct('csv', file('case.csv'), ...
    'report', file('report.json'), 'figure', file('figure'), ...
    'field', 'Density');
case_.diagnostics = struct('riemann', true);
torchWriteCase(file('case.json'), case_);
assert(~isempty(strfind(fileread(file('case.json')), '"cells":[50]'))); %#ok<STREMP>
count = 0;
[s, report] = torchRun(file('case.json'), @(~) tick());
assert(report.completed && count == s.steps);
assert(report.riemann_errors.density.l1 < 0.02);
saved = jsondecode(fileread(file('report.json')));
assert(saved.steps == s.steps && strcmp(saved.implementation, 'matlab'));
assert(exist(file('figure.png'), 'file') && exist(file('figure.svg'), 'file'));

    function tick()
        count = count + 1;
    end
end
