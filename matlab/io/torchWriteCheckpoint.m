function torchWriteCheckpoint(path, s, visualization)
%TORCHWRITECHECKPOINT Atomically write a portable HDF5 restart file.
%   torchWriteCheckpoint(path, s, true) also stores the mesh and derived
%   fields that XDMF files refer to. See spec/checkpoint.md.
if nargin < 3
    visualization = false;
end
data = torchSessionData(s);
parent = fileparts(path);
if isempty(parent)
    parent = pwd;
end
if ~exist(parent, 'dir')
    mkdir(parent);
end
temporary = [tempname(parent) '.h5'];
cleanup = onCleanup(@() removeFile(temporary));
write('/metadata', unicode2native(jsonencode(data.metadata), 'UTF-8')');
fractions = {'lambda', 'beta'};
fractions = fractions(isfield(data.fields, fractions));
for name = [data.names, fractions]
    write(['/state/' name{1}], data.fields.(name{1}));
end
if isfield(s, 'mesh')
    write('/mesh/levels', int64(s.mesh.levels));
    write('/mesh/indices', reshape(int64(s.mesh.keys(:, 2:end))', [], 1));
end
if visualization
    [points, cells] = torchMeshData(s);
    write('/mesh/points', points');
    write('/mesh/cells', cells');
    for name = fieldnames(data.fields)'
        write(['/fields/' name{1}], data.fields.(name{1}));
    end
end
[ok, message] = movefile(temporary, path, 'f');
assert(ok, message);

    function write(location, values)
        shape = size(values);
        if iscolumn(values)
            shape = numel(values);
        end
        h5create(temporary, location, shape, 'Datatype', class(values));
        h5write(temporary, location, values);
    end
end

function removeFile(path)
if exist(path, 'file')
    delete(path);
end
end
