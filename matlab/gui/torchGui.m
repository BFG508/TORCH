classdef torchGui < handle
%TORCHGUI TORCH desktop: one native window for 1D, 2D and 3D simulations.
%   app = torchGui            opens a 2D setup
%   app = torchGui(1)         opens a 1D setup
%   app = torchGui(2, 'Visible', 'off')
%
%   Configure a preset or template, run and pause, inspect fields, slices
%   and exact Riemann references, record frames to disk, replay them and
%   export data, figures, restarts and case files. A timer advances the
%   session in short batches, so the window stays responsive.

    properties (SetAccess = private)
        Figure              % main window
        Inputs = struct     % setup controls by input name
        Session = []        % latest simulation state
        Displayed = []      % session currently drawn (may be an old frame)
        Prefix = ''         % output series prefix
        Frames = []         % recorded frames of the series
        FaceEdits = struct  % user face conditions by logical face name
        Plane = []          % latest drawn plane
        Running = false
        Field               % displayed field, slice and mode controls
        Mode
        Normal
        Slice
        Frame               % timeline slider
        Status
        Audit
        ViewTime
    end

    properties (Access = private)
        Chemistry = struct  % parameters that replace those of the mixture
        Labels = struct
        SetupKeys = {}      % inputs locked while a session exists
        Buttons = struct
        Face
        Backflow
        PlotAxes
        ProfileAxes
        StepTimer = []
        PlayTimer = []
        Riemann = ''
        PauseRequested = false
        Busy = false
    end

    properties (Constant, Access = private)
        Interval = 0.25     % seconds of stepping between screen updates
        Conditions = {'Outflow', 'Slip wall', 'Periodic', ...
            'Prescribed inflow', 'Pressure outlet', 'Reservoir inlet'}
        ConditionTypes = {'outflow', 'wall', 'periodic', 'inflow', ...
            'pressure_outlet', 'stagnation_inlet'}
    end

    methods
        function app = torchGui(dimension, varargin)
            if nargin < 1
                dimension = 2;
            end
            p = inputParser;
            addParameter(p, 'Visible', 'on');
            parse(p, varargin{:});
            app.build(p.Results.Visible);
            app.configure(torchGuiModel('defaults', dimension));
        end

        function delete(app)
            app.stopTimer('StepTimer');
            app.stopTimer('PlayTimer');
            if ~isempty(app.Figure) && isvalid(app.Figure)
                delete(app.Figure);
            end
        end

        function configure(app, spec)
            %CONFIGURE Fill the setup form from a model specification.
            assert(~app.Running, 'Pause before changing the setup');
            d = spec.dimension;
            app.Inputs.dimension.Value = sprintf('%dD', d);
            app.Inputs.preset.Items = ...
                torchGuiModel('presets', d, spec.geometry);
            app.Chemistry = spec.chemistry;
            app.Inputs.mixture.Items = ...
                unique([torchMixture(), {spec.mixture}], 'stable');
            for key = {'geometry', 'preset', 't_end', 'cfl', 'gamma', ...
                    'limiter', 'flux', 'reactive', 'kinetic_model', ...
                    'mixture', 'density', 'pressure', 'rotation', ...
                    'fraction', 'beta', 'workers', 'adaptive'}
                app.Inputs.(key{1}).Value = spec.(key{1});
            end
            for key = fieldnames(spec.amr)'
                app.Inputs.(['amr_' key{1}]).Value = spec.amr.(key{1});
            end
            app.setAxes(spec);
            for k = 1:d
                app.Inputs.(sprintf('velocity%d', k)).Value = ...
                    spec.velocities(k);
            end
            names = torchCoordinates(spec);
            for k = 1:d
                unit = 'm';
                if any(strcmp(names{k}, {'theta', 'phi'}))
                    unit = 'rad';
                end
                velocity = sprintf('Velocity %s [m/s]', names{k});
                app.Labels.(sprintf('cells%d', k)).Text = ['Cells ' names{k}];
                app.Labels.(sprintf('length%d', k)).Text = ...
                    sprintf('Extent %s [%s]', names{k}, unit);
                app.Labels.(sprintf('origin%d', k)).Text = ...
                    sprintf('Origin %s [%s]', names{k}, unit);
                app.Labels.(sprintf('velocity%d', k)).Text = velocity;
                app.Labels.(sprintf('face_velocity%d', k)).Text = velocity;
            end
            app.FaceEdits = spec.face_edits;
            app.Face.Items = reshape([strcat(names, {' minimum'}); ...
                strcat(names, {' maximum'})], 1, []);
            app.Face.ItemsData = torchFaceKeys(d);
            app.Face.Value = 'x_min';
            app.showFace();
            app.updateControls();
        end

        function spec = specification(app)
            %SPECIFICATION Model specification of the current form.
            d = app.dimension();
            spec = torchGuiModel('defaults', d, app.Inputs.geometry.Value);
            for key = {'preset', 't_end', 'cfl', 'gamma', 'limiter', ...
                    'flux', 'reactive', 'kinetic_model', 'mixture', ...
                    'density', ...
                    'pressure', 'rotation', 'fraction', 'beta', ...
                    'workers', 'adaptive'}
                spec.(key{1}) = app.Inputs.(key{1}).Value;
            end
            for k = 1:d
                spec.counts(k) = app.Inputs.(sprintf('cells%d', k)).Value;
                spec.lengths(k) = app.Inputs.(sprintf('length%d', k)).Value;
                spec.origins(k) = app.Inputs.(sprintf('origin%d', k)).Value;
                spec.velocities(k) = ...
                    app.Inputs.(sprintf('velocity%d', k)).Value;
            end
            spec.counts = spec.counts(1:d);
            for key = fieldnames(spec.amr)'
                spec.amr.(key{1}) = app.Inputs.(['amr_' key{1}]).Value;
            end
            spec.chemistry = app.Chemistry;
            spec.face_edits = app.FaceEdits;
        end

        function set(app, key, value)
            %SET Change one setup input as if the user had edited it.
            control = app.Inputs.(key);
            control.Value = value;
            if ~isempty(control.ValueChangedFcn)
                control.ValueChangedFcn(control, []);
            end
        end

        function run(app)
            %RUN Start the configured case or resume the paused one.
            if app.Running
                return;
            end
            app.stopPlayback();
            try
                app.prepare();
                app.record();
            catch ME
                app.fail(ME);
                return;
            end
            app.PauseRequested = false;
            app.Running = true;
            app.Status.Text = 'Running; Pause stops after a complete step.';
            app.updateControls();
            app.StepTimer = timer('ExecutionMode', 'fixedSpacing', ...
                'Period', 0.02, 'BusyMode', 'drop', ...
                'TimerFcn', @(~, ~) app.advance());
            start(app.StepTimer);
        end

        function pause(app)
            %PAUSE Stop after the current batch of complete steps.
            if app.Running
                app.PauseRequested = true;
                app.Status.Text = 'Pausing after the current step...';
            end
        end

        function reset(app)
            %RESET Discard the session and unlock the setup form.
            if app.Running
                return;
            end
            app.stopPlayback();
            app.Session = [];
            app.Displayed = [];
            app.Plane = [];
            app.Prefix = '';
            app.Frames = [];
            app.Riemann = '';
            cla(app.PlotAxes);
            cla(app.ProfileAxes);
            title(app.PlotAxes, '');
            colorbar(app.PlotAxes, 'off');
            view(app.PlotAxes, 2);
            app.Status.Text = 'Configure a new simulation, then Run.';
            app.Audit.Text = 'No results yet';
            app.ViewTime.Text = 'No recorded frames';
            app.updateControls();
        end

        function load(app, path)
            %LOAD Open a restart file (.h5) or a recorded .series.json.
            assert(~app.Running, 'Pause before loading another simulation');
            suffix = '.series.json';
            series = numel(path) > numel(suffix) ...
                && strcmp(path(end-numel(suffix)+1:end), suffix);
            if series
                prefix = path(1:end-numel(suffix));
                data = torchReadSeries(prefix);
                s = torchReadCheckpoint(framePath(prefix, data.frames(end)));
                assert(strcmp(s.run_id, data.run_id), ...
                    'Series identity does not match its final frame');
            else
                s = torchReadCheckpoint(path);
                prefix = app.freshPrefix();
            end
            app.reset();
            app.configure(torchGuiModel('session', s));
            app.Session = s;
            app.Prefix = prefix;
            if series
                app.refreshFrames();
            end
            app.show(s);
            app.updateControls();
            app.Status.Text = ...
                'Loaded. Resume uses the saved mesh and physics.';
        end

        function applyFace(app)
            %APPLYFACE Validate and store the edited face condition.
            try
                spec = app.specification();
                d = spec.dimension;
                key = app.Face.Value;
                face = app.editedFace(d);
                opposite = [key(1:2) 'min'];
                if strcmp(key(3:5), 'min')
                    opposite = [key(1:2) 'max'];
                end
                current = cell2struct(torchGuiModel('faces', spec), ...
                    torchFaceKeys(d), 2);
                spec.face_edits.(key) = face;
                if strcmp(face.type, 'periodic')
                    spec.face_edits.(opposite) = face;
                elseif strcmp(faceType(current.(opposite)), 'periodic')
                    spec.face_edits.(opposite) = struct('type', 'outflow');
                end
                torchCaseSession(torchGuiModel('case', spec));
                app.FaceEdits = spec.face_edits;
                app.Status.Text = ['Applied ' key ': ' ...
                    app.Inputs.face_type.Value];
            catch ME
                app.fail(ME);
            end
        end

        function showFrame(app, index)
            %SHOWFRAME Display one recorded frame (one-based).
            index = min(max(1, round(index)), numel(app.Frames));
            app.Frame.Value = index;
            app.show(torchReadCheckpoint( ...
                framePath(app.Prefix, app.Frames(index))));
        end

        function play(app)
            %PLAY Start or stop playback of the recorded frames.
            if ~isempty(app.PlayTimer)
                app.stopPlayback();
                return;
            end
            if isempty(app.Frames) || app.Running
                return;
            end
            app.Buttons.play.Text = 'Pause playback';
            app.PlayTimer = timer('ExecutionMode', 'fixedSpacing', ...
                'Period', 0.25, 'BusyMode', 'drop', ...
                'TimerFcn', @(~, ~) app.playNext());
            start(app.PlayTimer);
        end

        function saveCase(app, path)
            %SAVECASE Write the current setup as a portable case file.
            torchWriteCase(path, torchGuiModel('case', app.specification()));
            app.Status.Text = ['Saved case ' path];
        end
    end

    methods (Access = private)
        %% Simulation
        function prepare(app)
            target = app.Inputs.t_end.Value;
            if isempty(app.Session)
                spec = app.specification();
                s = torchCaseSession(torchGuiModel('case', spec));
                app.Prefix = app.freshPrefix();
                app.Riemann = '';
                if any(strcmp(spec.preset, torchPreset(1))) ...
                        && torchPreset(spec.preset).riemann ...
                        && ~spec.reactive && ~spec.adaptive
                    app.Riemann = spec.preset;
                end
            else
                s = app.Session;
                assert(target > s.time, ...
                    'Set a later end time, or choose New');
                s.config.t_end = target;
            end
            s.workers = app.Inputs.workers.Value;
            torchWorkers(s.workers);
            app.Session = s;
        end

        function advance(app)
            % Timer callback: step until the batch time or a recording.
            if app.Busy || ~app.Running
                return;
            end
            app.Busy = true;
            message = [];
            try
                start = tic;
                every = app.Inputs.interval.Value;
                s = app.Session;
                while s.time < s.config.t_end && toc(start) < app.Interval
                    s = torchRunSession(s, 'step_limit', 1);
                    app.Session = s;
                    if mod(s.steps, every) == 0
                        app.record();
                    end
                end
                finished = s.time >= s.config.t_end;
                if finished || app.PauseRequested
                    app.record();
                end
                app.show(s);
            catch ME
                message = ME;
                finished = true;
            end
            app.Busy = false;
            if finished || app.PauseRequested
                app.finish(message);
            else
                app.Status.Text = sprintf('Running: t=%.6g s, step %d', ...
                    s.time, s.steps);
            end
            drawnow limitrate;
        end

        function finish(app, problem)
            app.Running = false;
            timerObject = app.StepTimer;
            app.StepTimer = [];
            stop(timerObject);
            delete(timerObject);
            if ~isempty(problem)
                app.fail(problem);
            elseif app.Session.time >= app.Session.config.t_end
                app.Status.Text = ['Completed. Results: ' ...
                    fileparts(app.Prefix)];
            else
                app.Status.Text = 'Paused; ready to resume.';
            end
            app.updateControls();
        end

        function record(app)
            formats = {'xdmf'};
            manifest = [app.Prefix '.series.json'];
            if exist(manifest, 'file')
                formats = jsondecode(fileread(manifest)).formats;
            end
            torchWriteSeries(app.Prefix, app.Session, formats);
            app.refreshFrames();
        end

        function refreshFrames(app)
            app.Frames = torchReadSeries(app.Prefix).frames;
            n = numel(app.Frames);
            app.Frame.Limits = [1, max(2, n)];
            app.Frame.Value = max(1, n);
        end

        function prefix = freshPrefix(app)
            folder = strtrim(app.Inputs.folder.Value);
            assert(~isempty(folder), 'Choose a results folder');
            [~, name] = fileparts(tempname);
            prefix = fullfile(folder, ['run_' name], 'history');
        end

        %% Display
        function show(app, s)
            changed = isempty(app.Displayed) ...
                || app.Displayed.config.dimension ~= s.config.dimension ...
                || ~strcmp(app.Displayed.config.geometry, s.config.geometry);
            app.Displayed = s;
            d = s.config.dimension;
            app.Field.Items = torchSessionFields(s);
            app.Normal.Items = torchCoordinates(s.config);
            app.Normal.ItemsData = 1:d;
            if changed
                app.Normal.Value = d;
                app.centerSlice();
                volume = onOff(d == 3);
                app.Normal.Enable = volume;
                app.Slice.Enable = volume;
                app.Mode.Enable = onOff(d > 1);
                app.ProfileAxes.Visible = onOff(d > 1);
                app.ProfileAxes.Parent.RowHeight{2} = 180 * (d > 1);
                drawnow;
                colorbar(app.PlotAxes, 'off');
                legend(app.PlotAxes, 'off');
                view(app.PlotAxes, 2);
                axis(app.PlotAxes, 'normal');
                axis(app.PlotAxes, 'auto');
            end
            app.redraw();
            residual = torchBalanceResidual(s);
            total = torchSessionIntegral(s);
            text = sprintf(['Displayed mass: %.6g | relative mass ' ...
                'balance: %.3e | energy balance: %.3e'], total(1), ...
                residual(1) / max(abs(s.initial_integral(1)), 1e-15), ...
                residual(end));
            if isfield(s, 'mesh')
                text = sprintf('%s | leaves: %d', text, ...
                    numel(s.mesh.levels));
                if s.budget_limited
                    text = [text ' | refinement deferred: cell limit'];
                end
            end
            app.Audit.Text = text;
            app.ViewTime.Text = sprintf('Displayed: t=%.6g s, step %d', ...
                s.time, s.steps);
        end

        function centerSlice(app)
            n = torchSliceCount(app.Displayed, app.Normal.Value);
            app.Slice.Limits = [1, n];
            app.Slice.Value = floor(n/2) + 1;
        end

        function redraw(app)
            if isempty(app.Displayed)
                return;
            end
            s = app.Displayed;
            index = [];
            if s.config.dimension == 3
                index = round(app.Slice.Value);
            end
            app.Plane = torchDrawSession(s, app.PlotAxes, ...
                app.ProfileAxes, 'field', app.Field.Value, ...
                'normal', app.Normal.Value, 'index', index, ...
                'mode', app.Mode.Value, 'riemann', app.Riemann);
        end

        function playNext(app)
            try
                next = round(app.Frame.Value) + 1;
                if next > numel(app.Frames)
                    next = 1;
                end
                app.showFrame(next);
                drawnow limitrate;
            catch ME
                app.stopPlayback();
                app.fail(ME);
            end
        end

        function stopPlayback(app)
            app.stopTimer('PlayTimer');
            app.Buttons.play.Text = 'Play';
        end

        function stopTimer(app, name)
            if ~isempty(app.(name))
                stop(app.(name));
                delete(app.(name));
                app.(name) = [];
            end
        end

        function fail(app, ME)
            app.Status.Text = ['Error: ' ME.message];
            if strcmp(app.Figure.Visible, 'on')
                uialert(app.Figure, ME.message, 'TORCH');
            end
        end

        %% Form
        function d = dimension(app)
            d = str2double(app.Inputs.dimension.Value(1));
        end

        function setAxes(app, values)
            names = {'cells', 'length', 'origin'};
            sources = {'counts', 'lengths', 'origins'};
            for j = 1:3
                if isfield(values, sources{j})
                    data = values.(sources{j});
                    for k = 1:numel(data)
                        app.Inputs.(sprintf('%s%d', names{j}, k)).Value = ...
                            data(k);
                    end
                end
            end
        end

        function changeDomain(app)
            app.configure(torchGuiModel('defaults', app.dimension(), ...
                app.Inputs.geometry.Value));
        end

        function changePreset(app)
            app.FaceEdits = struct;
            app.Chemistry = struct;
            values = torchGuiModel('preset', app.Inputs.preset.Value);
            for key = {'t_end', 'cfl', 'limiter', 'gamma', 'reactive', ...
                    'mixture'}
                if isfield(values, key{1})
                    app.Inputs.(key{1}).Value = values.(key{1});
                end
            end
            app.setAxes(values);
            app.showFace();
            app.updateControls();
        end

        function changeMixture(app)
            app.Chemistry = struct;
        end

        function showFace(app)
            spec = app.specification();
            d = spec.dimension;
            position = find(strcmp(app.Face.Value, torchFaceKeys(d)));
            faces = torchGuiModel('faces', spec);
            face = faces{position};
            if ischar(face)
                face = struct('type', face);
            end
            app.Inputs.face_type.Value = ...
                app.Conditions{strcmp(face.type, app.ConditionTypes)};
            P = [1, zeros(1, d), 101325];
            P(1 + ceil(position/2)) = 10 * (2*mod(position, 2) - 1);
            if isfield(face, 'primitive')
                P = face.primitive;
            elseif isfield(face, 'backflow')
                P = face.backflow;
            end
            app.Inputs.face_density.Value = P(1);
            for k = 1:d
                app.Inputs.(sprintf('face_velocity%d', k)).Value = P(k+1);
            end
            app.Inputs.face_pressure.Value = P(end);
            sources = {'pressure', 'total_pressure', 'total_temperature', ...
                'gas_constant', 'lambda', 'beta'};
            for name = sources
                if isfield(face, name{1})
                    app.Inputs.(['face_' name{1}]).Value = face.(name{1});
                end
            end
            app.Inputs.face_one_way.Value = isfield(face, 'one_way') ...
                && logical(face.one_way);
            app.Backflow.Value = isfield(face, 'backflow');
            app.updateFace();
        end

        function face = editedFace(app, d)
            kind = app.ConditionTypes{strcmp( ...
                app.Inputs.face_type.Value, app.Conditions)};
            face = struct('type', kind);
            value = @(name) app.Inputs.(['face_' name]).Value;
            P = value('density');
            for k = 1:d
                P(end+1) = value(sprintf('velocity%d', k)); %#ok<AGROW>
            end
            P(end+1) = value('pressure');
            names = {'lambda', 'beta'};
            switch kind
                case 'inflow'
                    face.primitive = P;
                case 'pressure_outlet'
                    names{end+1} = 'pressure';
                    if app.Backflow.Value
                        face.backflow = P;
                    end
                case 'stagnation_inlet'
                    names = [names, {'total_pressure', ...
                        'total_temperature'}];
                    if ~app.Inputs.reactive.Value
                        names{end+1} = 'gas_constant';
                    end
                    if value('one_way')
                        face.one_way = true;
                    end
                otherwise
                    names = {};
            end
            for name = names
                face.(name{1}) = value(name{1});
            end
        end

        function updateFace(app)
            % Enable only the values the selected condition uses.
            kind = app.ConditionTypes{strcmp( ...
                app.Inputs.face_type.Value, app.Conditions)};
            free = isempty(app.Session);
            outlet = strcmp(kind, 'pressure_outlet');
            reservoir = strcmp(kind, 'stagnation_inlet');
            state = strcmp(kind, 'inflow') || (outlet && app.Backflow.Value);
            incoming = (state || outlet || reservoir) ...
                && app.Inputs.reactive.Value;
            app.enable({'face_type'}, free);
            app.enable({'face_density'}, free && state);
            for k = 1:3
                app.enable({sprintf('face_velocity%d', k)}, ...
                    free && state && k <= app.dimension());
            end
            app.enable({'face_pressure'}, free && (state || outlet));
            app.enable({'face_total_pressure', 'face_total_temperature', ...
                'face_one_way'}, free && reservoir);
            % A mixture sets its own gas constant.
            app.enable({'face_gas_constant'}, free && reservoir ...
                && ~app.Inputs.reactive.Value);
            app.enable({'face_lambda'}, free && incoming);
            app.enable({'face_beta'}, free && incoming ...
                && strcmp(app.Inputs.kinetic_model.Value, 'znd'));
            app.Backflow.Enable = onOff(free && outlet);
            app.Buttons.applyFace.Enable = onOff(free);
        end

        function updateControls(app)
            busy = app.Running;
            free = isempty(app.Session);
            d = app.dimension();
            app.enable(app.SetupKeys, free);
            for k = 2:3
                app.enable({sprintf('cells%d', k), sprintf('length%d', k), ...
                    sprintf('origin%d', k)}, free && k <= d);
            end
            name = app.Inputs.preset.Value;
            template = any(strcmp(name, torchTemplatePrimitive()));
            rotating = strcmp(name, 'rotating_equilibrium');
            app.enable({'density', 'pressure'}, free && template);
            app.enable({'rotation'}, free && rotating);
            for k = 1:3
                app.enable({sprintf('velocity%d', k)}, ...
                    free && template && ~rotating && k <= d);
            end
            reactive = app.Inputs.reactive.Value;
            app.enable({'gamma'}, free && ~reactive);
            app.enable({'kinetic_model', 'mixture', 'fraction'}, free && reactive);
            app.enable({'beta'}, free && reactive ...
                && strcmp(app.Inputs.kinetic_model.Value, 'znd'));
            adaptive = app.Inputs.adaptive.Value;
            app.enable({'limiter'}, free && ~adaptive);
            app.enable(strcat('amr_', fieldnames(torchAdaptiveOptions())'), ...
                free && adaptive);
            app.enable({'t_end', 'workers', 'folder', 'interval'}, ~busy);
            app.updateFace();

            displayed = ~busy && ~isempty(app.Displayed);
            states = struct('run', ~busy, 'pause', busy, 'reset', ~busy, ...
                'folder', ~busy, 'load', ~busy, ...
                'save', ~busy && ~free, 'export', displayed, ...
                'figure', displayed, 'case', free, ...
                'play', ~busy && ~isempty(app.Frames), ...
                'latest', ~busy && ~isempty(app.Frames));
            for key = fieldnames(states)'
                app.Buttons.(key{1}).Enable = onOff(states.(key{1}));
            end
            app.Frame.Enable = onOff(states.play);
        end

        function enable(app, keys, state)
            for key = keys
                app.Inputs.(key{1}).Enable = onOff(state);
            end
        end

        %% File dialogs
        function chooseFolder(app)
            folder = uigetdir(app.Inputs.folder.Value);
            if ischar(folder)
                app.Inputs.folder.Value = folder;
            end
        end

        function openDialog(app)
            [name, folder] = uigetfile({'*.h5;*.series.json', ...
                'TORCH restart or recorded series'});
            if ischar(name)
                app.attempt(@() app.load(fullfile(folder, name)));
            end
        end

        function saveDialog(app, filter, action, message)
            [name, folder] = uiputfile(filter);
            if ischar(name)
                path = fullfile(folder, name);
                if app.attempt(@() action(path))
                    app.Status.Text = [message ': ' path];
                end
            end
        end

        function exportDialog(app)
            vtk = '*.vtr';
            if isfield(app.Displayed, 'mesh')
                vtk = '*.vtu';
            elseif ~strcmp(app.Displayed.config.geometry, 'cartesian')
                vtk = '*.vts';
            end
            app.saveDialog({'*.xdmf', 'XDMF'; vtk, 'VTK'; '*.csv', 'CSV'; ...
                '*.h5', 'HDF5 snapshot'}, ...
                @(path) torchExportSession(path, app.Displayed), ...
                'Exported displayed frame');
        end

        function saveFigure(app, path)
            [folder, name] = fileparts(path);
            index = [];
            if app.Displayed.config.dimension == 3
                index = round(app.Slice.Value);
            end
            torchSaveFigure(fullfile(folder, name), app.Displayed, ...
                'field', app.Field.Value, 'normal', app.Normal.Value, ...
                'index', index, 'mode', app.Mode.Value, ...
                'riemann', app.Riemann);
        end

        function ok = attempt(app, action)
            ok = true;
            try
                action();
            catch ME
                ok = false;
                app.fail(ME);
            end
        end

        %% Construction
        function build(app, visible)
            app.Figure = uifigure('Name', 'TORCH | Simulation Desktop', ...
                'Position', [60, 60, 1360, 860], 'Visible', visible, ...
                'Icon', fullfile(fileparts(mfilename('fullpath')), ...
                'icon.png'), ...
                'CloseRequestFcn', @(~, ~) delete(app));
            root = uigridlayout(app.Figure, [3, 2], ...
                'ColumnWidth', {390, '1x'}, 'RowHeight', {'1x', 22, 22});
            left = uigridlayout(root, [2, 3], 'Padding', 0, ...
                'RowHeight', {'1x', 32});
            tabs = uitabgroup(left);
            tabs.Layout.Column = [1, 3];
            app.buildSetup(uitab(tabs, 'Title', 'Setup'));
            app.buildMesh(uitab(tabs, 'Title', 'Mesh'));
            app.buildBoundaries(uitab(tabs, 'Title', 'Boundaries'));
            app.buildExecution(uitab(tabs, 'Title', 'Execution'));
            app.button(left, 'run', 'Run / resume', @() app.run());
            app.button(left, 'pause', 'Pause', @() app.pause());
            app.button(left, 'reset', 'New', @() app.reset());
            app.buildView(root);
            app.buildFiles(uitab(tabs, 'Title', 'Files'));
            app.Audit = uilabel(root, 'Text', 'No results yet');
            app.Audit.Layout.Row = 2;
            app.Audit.Layout.Column = [1, 2];
            app.Status = uilabel(root, ...
                'Text', 'Configure a simulation, then Run.');
            app.Status.Layout.Row = 3;
            app.Status.Layout.Column = [1, 2];
        end

        function buildSetup(app, tab)
            grid = form(tab, 21);
            domain = @() app.changeDomain();
            states = @() app.updateControls();
            app.choice(grid, 'dimension', 'Dimensions', ...
                {'1D', '2D', '3D'}, domain);
            app.choice(grid, 'geometry', 'Geometry', ...
                {'cartesian', 'cylindrical', 'annular', 'spherical'}, domain);
            app.choice(grid, 'preset', 'Initial condition', {'uniform'}, ...
                @() app.changePreset());
            app.number(grid, 't_end', 'End time [s]', 0.05);
            app.number(grid, 'cfl', 'CFL', 0.4);
            app.number(grid, 'gamma', 'Inert gamma', 1.4);
            app.choice(grid, 'limiter', 'Limiter', {'VanLeer', 'Albada', ...
                'MINBEE', 'Superbee', 'Unos'}, []);
            app.choice(grid, 'flux', 'Riemann flux', {'hllc', 'rusanov'}, []);
            note(grid, 'Template initial data');
            app.number(grid, 'density', 'Density [kg/m^3]', 1);
            for k = 1:3
                app.number(grid, sprintf('velocity%d', k), ...
                    sprintf('Velocity %d [m/s]', k), 0);
            end
            app.number(grid, 'pressure', 'Static pressure [Pa]', 101325);
            app.number(grid, 'rotation', 'Rotation rate [rad/s]', 20);
            app.check(grid, 'reactive', 'Reactive flow', states);
            app.choice(grid, 'kinetic_model', 'Chemistry', ...
                {'arrhenius', 'znd'}, states);
            app.choice(grid, 'mixture', 'Mixture', torchMixture(), ...
                @() app.changeMixture());
            app.number(grid, 'fraction', 'Initial unburned fraction', 1);
            app.number(grid, 'beta', 'Initial induction fraction', 1);
            app.SetupKeys = {'dimension', 'geometry', 'preset', 'cfl', ...
                'flux', 'reactive', 'adaptive', 'cells1', 'length1', ...
                'origin1'};
        end

        function buildMesh(app, tab)
            grid = form(tab, 10);
            for k = 1:3
                app.number(grid, sprintf('cells%d', k), 'Cells', 20);
                app.number(grid, sprintf('length%d', k), 'Extent', 1);
                app.number(grid, sprintf('origin%d', k), 'Origin', 0);
            end
            note(grid, ['Lengths in m, angles in rad. Cylindrical 2D uses ' ...
                'r,z; annular r,theta; spherical r,theta,phi.']);
        end

        function buildBoundaries(app, tab)
            grid = form(tab, 17);
            uilabel(grid, 'Text', 'Face');
            app.Face = uidropdown(grid, ...
                'ValueChangedFcn', @(~, ~) app.showFace());
            app.choice(grid, 'face_type', 'Condition', app.Conditions, ...
                @() app.updateFace());
            app.number(grid, 'face_density', 'Inlet / backflow density', 1);
            for k = 1:3
                app.number(grid, sprintf('face_velocity%d', k), ...
                    sprintf('Velocity %d [m/s]', k), 0);
            end
            app.number(grid, 'face_pressure', 'Static pressure [Pa]', 101325);
            app.number(grid, 'face_total_pressure', ...
                'Total pressure [Pa]', 110000);
            app.number(grid, 'face_total_temperature', ...
                'Total temperature [K]', 300);
            app.number(grid, 'face_gas_constant', ...
                'Gas constant [J/(kg K)]', 287);
            app.number(grid, 'face_lambda', 'Incoming unburned fraction', 1);
            app.number(grid, 'face_beta', 'Incoming induction fraction', 1);
            app.check(grid, 'face_one_way', ...
                'One-way reservoir (closes against higher pressure)', ...
                @() app.updateFace());
            app.Backflow = uicheckbox(grid, 'Text', ...
                'Specify pressure-outlet backflow', ...
                'ValueChangedFcn', @(~, ~) app.updateFace());
            app.Backflow.Layout.Column = [1, 2];
            apply = app.button(grid, 'applyFace', 'Apply face condition', ...
                @() app.applyFace());
            apply.Layout.Column = [1, 2];
            note(grid, ['Periodic applies to both faces of the axis. ' ...
                'Apply before Run.']);
        end

        function buildExecution(app, tab)
            grid = form(tab, 11);
            app.number(grid, 'workers', 'Workers', 1);
            app.check(grid, 'adaptive', 'Adaptive mesh (AMR)', ...
                @() app.updateControls());
            options = torchAdaptiveOptions();
            for key = fieldnames(options)'
                text = strrep(key{1}, '_', ' ');
                text(1) = upper(text(1));
                app.number(grid, ['amr_' key{1}], text, options.(key{1}));
            end
            note(grid, ['AMR uses its own limited linear reconstruction ' ...
                '(order 2) or constant states (order 1).']);
        end

        function buildFiles(app, tab)
            grid = form(tab, 9);
            uilabel(grid, 'Text', 'Results folder');
            app.Inputs.folder = uieditfield(grid, 'text', ...
                'Value', fullfile('out', 'desktop'));
            app.number(grid, 'interval', 'Record every N steps', 5);
            app.Inputs.interval.Limits = [1, Inf];
            app.Inputs.interval.RoundFractionalValues = 'on';
            actions = { ...
                'folder', 'Choose folder', @() app.chooseFolder(); ...
                'load', 'Load restart or series', @() app.openDialog(); ...
                'save', 'Save current restart', @() app.saveDialog( ...
                    {'*.h5', 'TORCH restart'}, ...
                    @(path) torchWriteCheckpoint(path, app.Session), ...
                    'Saved current restart'); ...
                'export', 'Export displayed data', @() app.exportDialog(); ...
                'figure', 'Export displayed figure', @() app.saveDialog( ...
                    {'*.png', 'PNG and SVG'}, ...
                    @(path) app.saveFigure(path), ...
                    'Exported displayed figure'); ...
                'case', 'Save case file', @() app.saveDialog( ...
                    {'*.json', 'TORCH case'}, ...
                    @(path) app.saveCase(path), 'Saved case')};
            for k = 1:size(actions, 1)
                control = app.button(grid, actions{k, :});
                control.Layout.Column = [1, 2];
            end
            note(grid, ['Exports use the displayed frame; the restart and ' ...
                'Resume use the latest state.']);
        end

        function buildView(app, root)
            right = uigridlayout(root, [4, 1], 'Padding', 0, ...
                'RowHeight', {30, '1x', 34, 20});
            right.Layout.Row = 1;
            right.Layout.Column = 2;
            bar = uigridlayout(right, [1, 5], 'Padding', 0, ...
                'ColumnWidth', {150, 100, 80, 40, '1x'});
            redraw = @(~, ~) app.redraw();
            app.Field = uidropdown(bar, 'Items', {'Pressure'}, ...
                'ValueChangedFcn', redraw);
            app.Mode = uidropdown(bar, 'Items', {'Map', '3D plane'}, ...
                'ValueChangedFcn', redraw);
            app.Normal = uidropdown(bar, 'Items', {'x', 'y', 'z'}, ...
                'ItemsData', 1:3, 'Value', 3, 'Enable', 'off', ...
                'ValueChangedFcn', @(~, ~) app.changeNormal());
            uilabel(bar, 'Text', 'Slice');
            app.Slice = uispinner(bar, 'Limits', [1, 2], 'Enable', 'off', ...
                'RoundFractionalValues', 'on', 'ValueChangedFcn', redraw);
            % The axes get a panel of their own: resizing their rows must
            % not move the controls around them.
            plots = uigridlayout(uipanel(right, 'BorderType', 'none'), ...
                [2, 1], 'Padding', [0, 0, 16, 0], 'RowHeight', {'1x', 180});
            app.PlotAxes = uiaxes(plots);
            app.ProfileAxes = uiaxes(plots);
            timeline = uigridlayout(right, [1, 3], 'Padding', 0, ...
                'ColumnWidth', {110, 70, '1x'});
            app.button(timeline, 'play', 'Play', @() app.play());
            app.button(timeline, 'latest', 'Latest', ...
                @() app.jump(numel(app.Frames)));
            app.Frame = uislider(timeline, 'Limits', [1, 2], 'Value', 1, ...
                'MajorTicks', [], 'MinorTicks', [], ...
                'ValueChangedFcn', @(control, ~) app.jump(control.Value));
            app.ViewTime = uilabel(right, 'Text', 'No recorded frames');
        end

        function changeNormal(app)
            app.centerSlice();
            app.redraw();
        end

        function jump(app, index)
            app.stopPlayback();
            app.attempt(@() app.showFrame(index));
        end

        function control = button(app, parent, key, text, action)
            control = uibutton(parent, 'Text', text, ...
                'ButtonPushedFcn', @(~, ~) action());
            app.Buttons.(key) = control;
        end

        function number(app, parent, key, text, value)
            app.Labels.(key) = uilabel(parent, 'Text', text);
            app.Inputs.(key) = uieditfield(parent, 'numeric', ...
                'Value', value, 'ValueDisplayFormat', '%.10g');
        end

        function choice(app, parent, key, text, items, action)
            app.Labels.(key) = uilabel(parent, 'Text', text);
            app.Inputs.(key) = uidropdown(parent, 'Items', items);
            if ~isempty(action)
                app.Inputs.(key).ValueChangedFcn = @(~, ~) action();
            end
        end

        function check(app, parent, key, text, action)
            app.Inputs.(key) = uicheckbox(parent, 'Text', text, ...
                'ValueChangedFcn', @(~, ~) action());
            app.Inputs.(key).Layout.Column = [1, 2];
        end
    end
end

function grid = form(tab, rows)
grid = uigridlayout(tab, [rows, 2], 'ColumnWidth', {175, '1x'}, ...
    'RowHeight', repmat({24}, 1, rows), 'RowSpacing', 6, ...
    'Scrollable', 'on');
end

function note(grid, text)
label = uilabel(grid, 'Text', text, 'WordWrap', 'on', 'FontAngle', 'italic');
label.Layout.Column = [1, 2];
if numel(text) > 40
    grid.RowHeight{label.Layout.Row} = 50;
end
end

function text = onOff(state)
names = {'off', 'on'};
text = names{1 + logical(state)};
end

function type = faceType(face)
type = face;
if isstruct(face)
    type = face.type;
end
end

function path = framePath(prefix, frame)
path = fullfile(fileparts(prefix), [frame.stem '.h5']);
end
