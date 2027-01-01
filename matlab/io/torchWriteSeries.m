function torchWriteSeries(prefix, s, formats)
%TORCHWRITESERIES Append one immutable frame to a temporal output series.
%   Writes <prefix>_<step> files, ParaView collections (.pvd, .xdmf) and the
%   manifest <prefix>.series.json, which holds metadata only. A series
%   belongs to one run and continues after a restart.
if nargin < 3
    formats = {'vtk', 'xdmf'};
end
assert(iscell(formats) && ~isempty(formats) ...
    && all(ismember(formats, {'vtk', 'xdmf'})), ...
    'Formats must be vtk and/or xdmf');
formats = formats(:)';
adaptive = isfield(s, 'mesh');
extension = '.vtr';
if adaptive
    extension = '.vtu';
elseif ~strcmp(s.config.geometry, 'cartesian')
    extension = '.vts';
end
manifest = [prefix '.series.json'];
frames = [];
if exist(manifest, 'file')
    data = jsondecode(fileread(manifest));
    recorded = data.formats(:)';
    assert(data.schema_version == 1 && strcmp(data.run_id, s.run_id) ...
        && isequal(recorded, formats), ...
        'Output prefix belongs to another run or format selection');
    saved = torchValidateConfig(torchUpgradeConfig(data.config, adaptive));
    current = torchValidateConfig(s.config);
    for key = {'t_end', 'max_steps'}
        saved.(key{1}) = current.(key{1});
    end
    assert(isequal(saved, current), 'Output series configuration mismatch');
    frames = data.frames;
end
if ~isempty(frames)
    last = frames(end);
    assert(last.time <= s.time, ...
        'Series is ahead of checkpoint; choose a new output prefix');
    if last.time == s.time
        assert(last.step == s.steps, ...
            'Duplicate series time at a different step');
        assert(~adaptive || last.mesh_revision == s.mesh_revision, ...
            'Topology changed at recorded time; choose a new prefix');
        return;
    end
end
[parent, name] = fileparts([prefix '.x']);
stem = sprintf('%s_%08d', name, s.steps);
if any(strcmp(formats, 'vtk'))
    torchWriteVTK(fullfile(parent, [stem extension]), s);
end
if any(strcmp(formats, 'xdmf'))
    torchWriteCheckpoint(fullfile(parent, [stem '.h5']), s, true);
end
data = torchSessionData(s);
frame = struct('time', s.time, 'step', s.steps, 'stem', stem, ...
    'fields', {fieldnames(data.fields)});
if adaptive
    frame.cell_count = numel(s.mesh.levels);
    frame.mesh_revision = s.mesh_revision;
end
frames = [frames; frame];
if any(strcmp(formats, 'vtk'))
    text = cell(1, numel(frames));
    for k = 1:numel(frames)
        text{k} = sprintf(['<DataSet timestep="%.17g" group="" part="0" ' ...
            'file="%s%s"/>'], frames(k).time, ...
            torchEscapeXML(frames(k).stem), extension);
    end
    torchAtomicText([prefix '.pvd'], ['<?xml version="1.0"?>' ...
        '<VTKFile type="Collection" version="1.0" ' ...
        'byte_order="LittleEndian"><Collection>', text{:}, ...
        '</Collection></VTKFile>']);
end
if any(strcmp(formats, 'xdmf'))
    torchWriteXDMF([prefix '.xdmf'], s, frames);
end
% A cell keeps "frames" a JSON list even with a single frame.
torchAtomicText(manifest, jsonencode(struct('schema_version', 1, ...
    'run_id', s.run_id, 'formats', {formats}, 'config', s.config, ...
    'frames', {num2cell(frames)})));
end
