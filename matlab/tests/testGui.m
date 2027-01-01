function testGui
%TESTGUI Desktop model and the real window: run, pause, replay, restart.
for d = 1:3
    spec = torchGuiModel('defaults', d);
    s = torchCaseSession(torchGuiModel('case', spec));
    back = torchGuiModel('session', s);
    gas = torchCaseSession(struct('preset', 'reactive_ignition_1d', ...
        'cells', 8, 'chemistry', struct('heat_release', 5e6)));
    form = torchGuiModel('session', gas);
    form.preset = 'reactive_ignition_1d';
    copy = torchCaseSession(torchGuiModel('case', form));
    assert(isequal(copy.config.chemistry, gas.config.chemistry));
    for key = {'dimension', 'counts', 'lengths', 't_end', 'flux', 'reactive'}
        assert(isequal(back.(key{1}), spec.(key{1})), key{1});
    end
end
if exist('OCTAVE_VERSION', 'builtin')
    disp('testGui: window skipped (needs MATLAB)');
    return;
end
folder = tempname;
mkdir(folder);
removeFolder = onCleanup(@() rmdir(folder, 's'));
app = torchGui(2, 'Visible', 'off');
closeApp = onCleanup(@() delete(app));
app.Inputs.folder.Value = folder;

% Editing a face: an invalid pair of conditions is refused.
app.set('preset', 'rde_chamber_2d');
assert(strcmp(app.Inputs.mixture.Value, 'ideal'));
app.set('kinetic_model', 'znd');
app.Inputs.cells1.Value = 24;
app.Inputs.cells2.Value = 16;
app.set('face_type', 'Slip wall');
app.applyFace();
assert(strcmp(app.FaceEdits.x_min.type, 'wall'));
assert(strcmp(app.FaceEdits.x_max.type, 'outflow'));
app.saveCase(fullfile(folder, 'case.json'));
saved = jsondecode(fileread(fullfile(folder, 'case.json')));
assert(strcmp(saved.boundaries.x_min.type, 'wall'));
assert(strcmp(saved.mixture, 'ideal') && saved.boundaries.y_min.one_way);

% Run, pause and resume; the window shows the latest state.
app.run();
assert(app.Running, app.Status.Text);
app.pause();
wait(app);
assert(startsWith(app.Status.Text, 'Paused'), app.Status.Text);
steps = app.Session.steps;
assert(steps > 0 && app.Session.time < app.Session.config.t_end);
app.Inputs.t_end.Value = app.Session.time * 1.5;
app.run();
wait(app);
assert(startsWith(app.Status.Text, 'Completed'), app.Status.Text);
assert(app.Session.steps > steps && ~isempty(app.Plane));
final = app.Session;

% Recorded frames replay from disk without touching the session.
app.showFrame(1);
assert(app.Displayed.steps == 0 && app.Session.steps == final.steps);
app.play();
pause(1);
app.play();
assert(app.Displayed.steps > 0);
manifest = [app.Prefix '.series.json'];
app.load(manifest);
assert(isequal(app.Session.state, final.state));
restart = fullfile(folder, 'restart.h5');
torchWriteCheckpoint(restart, final);
app.load(restart);
assert(isempty(app.Frames) && isequal(app.Session.state, final.state));

% Adaptive 3D slices on a curved mesh.
app.reset();
app.set('dimension', '3D');
app.set('geometry', 'annular');
app.set('preset', 'radial_blast');
app.set('adaptive', true);
app.Inputs.amr_max_level.Value = 1;
for k = 1:3
    app.Inputs.(sprintf('cells%d', k)).Value = 6;
end
app.Inputs.t_end.Value = 1e-5;
app.run();
wait(app);
assert(startsWith(app.Status.Text, 'Completed'), app.Status.Text);
assert(isfield(app.Displayed, 'mesh') && size(app.Plane.faces, 2) == 4);

% The window reports errors and stays open.
app.reset();
app.Inputs.cells1.Value = 1;
app.run();
assert(~app.Running && startsWith(app.Status.Text, 'Error'));
end

function wait(app)
start = tic;
while app.Running
    pause(0.05);
    assert(toc(start) < 120, 'The simulation did not stop');
end
end
