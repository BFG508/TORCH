function torchWriteCSV(path, s)
%TORCHWRITECSV Cell centers, primitives and composition as CSV.
%   Columns: logical coordinates, p, rho, local velocities u_<coordinate>,
%   adaptive leaf widths, level and volume, then lambda/beta when present.
c = s.config;
names = torchCoordinates(c);
[U, Q] = torchFlatState(s);
P = torchPrimitive(U, torchGas(Q, c));
headers = [names, {'p', 'rho'}, strcat('u_', names)];
if isfield(s, 'mesh')
    M = s.mesh;
    headers = [headers, strcat('width_', names), ...
        {'refinement_level', 'cell_volume'}];
    X = M.centers';
    extra = [M.widths, M.levels, M.volumes']';
else
    X = torchCellCenters(c);
    extra = zeros(0, size(X, 2));
end
fractions = {'lambda', 'beta'};
headers = [headers, fractions(1:size(Q, 1))];
table = [X; P(end, :); P(1, :); P(2:end-1, :); extra; Q];
row = [strjoin(repmat({'%.17g'}, 1, size(table, 1)), ','), '\n'];
torchAtomicText(path, @write);

    function write(fid)
        fprintf(fid, '%s\n', strjoin(headers, ','));
        fprintf(fid, row, table);
    end
end
