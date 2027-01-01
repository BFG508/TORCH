function torchWriteXDMF(path, s, frames)
%TORCHWRITEXDMF XDMF description of HDF5 snapshots.
%   torchWriteXDMF(path, s) writes path and a sibling .h5 checkpoint.
%   torchWriteXDMF(path, s, frames) writes only a temporal collection for
%   the recorded frames of torchWriteSeries.
[parent, name, extension] = fileparts(path);
assert(any(strcmpi(extension, {'.xdmf', '.xmf'})), ...
    'XDMF output requires .xdmf or .xmf');
if nargin < 3
    torchWriteCheckpoint(fullfile(parent, [name '.h5']), s, true);
    data = torchSessionData(s);
    frame = struct('stem', name, 'fields', {fieldnames(data.fields)});
    if isfield(s, 'mesh')
        frame.cell_count = numel(s.mesh.levels);
    end
    body = grid(frame, s.config, '');
else
    body = cell(1, numel(frames));
    for k = 1:numel(frames)
        time = sprintf('<Time Value="%.17g"/>', frames(k).time);
        body{k} = grid(frames(k), s.config, time);
    end
    body = ['<Grid Name="TORCH" GridType="Collection" ' ...
        'CollectionType="Temporal">', body{:}, '</Grid>'];
end
torchAtomicText(path, ['<?xml version="1.0"?>' ...
    '<Xdmf Version="3.0"><Domain>', body, '</Domain></Xdmf>']);
end

function text = grid(frame, c, time)
shapes = {'Polyline', 'Quadrilateral', 'Hexahedron'};
nodes = 2^c.dimension;
n = prod(c.counts_xyz);
points = prod(c.counts_xyz + 1);
if isfield(frame, 'cell_count')
    n = frame.cell_count;
    points = n * nodes;
end
file = [torchEscapeXML(frame.stem) '.h5'];
item = @(dimensions, type, location) sprintf( ...
    ['<DataItem Dimensions="%s" NumberType="%s" Precision="8" ' ...
     'Format="HDF">%s:%s</DataItem>'], dimensions, type, file, location);
text = [sprintf('<Grid Name="%s" GridType="Uniform">%s', ...
        torchEscapeXML(frame.stem), time), ...
    sprintf(['<Topology TopologyType="%s" NumberOfElements="%d" ' ...
        'NodesPerElement="%d">'], shapes{c.dimension}, n, nodes), ...
    item(sprintf('%d %d', n, nodes), 'Int', '/mesh/cells'), ...
    '</Topology><Geometry GeometryType="XYZ">', ...
    item(sprintf('%d 3', points), 'Float', '/mesh/points'), '</Geometry>'];
for name = frame.fields(:)'
    text = [text, sprintf(['<Attribute Name="%s" ' ...
        'AttributeType="Scalar" Center="Cell">'], name{1}), ...
        item(sprintf('%d', n), 'Float', ['/fields/' name{1}]), ...
        '</Attribute>']; %#ok<AGROW>
end
text = [text, '</Grid>'];
end
