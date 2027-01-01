function torchWriteVTK(path, s)
%TORCHWRITEVTK Cell-centered ASCII VTK XML with full double precision.
%   Cartesian grids use .vtr, curved grids .vts and adaptive leaves .vtu.
c = s.config;
if isfield(s, 'mesh')
    expected = '.vtu';
    kind = 'UnstructuredGrid';
elseif strcmp(c.geometry, 'cartesian')
    expected = '.vtr';
    kind = 'RectilinearGrid';
else
    expected = '.vts';
    kind = 'StructuredGrid';
end
[~, ~, extension] = fileparts(path);
assert(strcmpi(extension, expected), 'VTK output requires a %s path', expected);
data = torchSessionData(s);
torchAtomicText(path, @write);

    function write(fid)
        extent = sprintf('0 %d 0 %d 0 %d', ...
            [c.counts_xyz, zeros(1, 3 - c.dimension)]);
        whole = sprintf(' WholeExtent="%s"', extent);
        piece = sprintf(' Extent="%s"', extent);
        if isfield(s, 'mesh') || ~strcmp(c.geometry, 'cartesian')
            [points, cells] = torchMeshData(s);
        end
        if isfield(s, 'mesh')
            whole = '';
            piece = sprintf(' NumberOfPoints="%d" NumberOfCells="%d"', ...
                size(points, 1), size(cells, 1));
        end
        fprintf(fid, ['<?xml version="1.0"?>\n<VTKFile type="%s" ' ...
            'version="1.0" byte_order="LittleEndian"><%s%s><FieldData>'], ...
            kind, kind, whole);
        array(fid, 'TimeValue', s.time, 'NumberOfTuples="1" ');
        fprintf(fid, '</FieldData><Piece%s><CellData Scalars="rho">', piece);
        for name = fieldnames(data.fields)'
            array(fid, name{1}, data.fields.(name{1}));
        end
        fprintf(fid, '</CellData>');
        if strcmp(kind, 'RectilinearGrid')
            fprintf(fid, '<Coordinates>');
            edges = torchSessionGrid(c).axes;
            edges(end+1:3) = {0};
            for k = 1:3
                array(fid, char('w' + k), edges{k});
            end
            fprintf(fid, '</Coordinates>');
        else
            fprintf(fid, '<Points>');
            array(fid, 'Points', points', 'NumberOfComponents="3" ');
            fprintf(fid, '</Points>');
        end
        if isfield(s, 'mesh')
            [n, nodes] = size(cells);
            types = [3, 9, 12];
            fprintf(fid, '<Cells>');
            array(fid, 'connectivity', cells', '', 'Int64');
            array(fid, 'offsets', (1:n) * nodes, '', 'Int64');
            array(fid, 'types', repmat(types(c.dimension), 1, n), '', 'UInt8');
            fprintf(fid, '</Cells>');
        end
        fprintf(fid, '</Piece></%s></VTKFile>\n', kind);
    end
end

function array(fid, name, values, attributes, type)
if nargin < 4
    attributes = '';
end
format = '%d ';
if nargin < 5
    type = 'Float64';
    format = '%.17g ';
end
fprintf(fid, '<DataArray type="%s" Name="%s" %sformat="ascii">', ...
    type, name, attributes);
fprintf(fid, format, values);
fprintf(fid, '</DataArray>');
end
