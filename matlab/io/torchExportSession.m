function torchExportSession(path, s)
%TORCHEXPORTSESSION Write a session in the format named by the suffix.
%   CSV, HDF5 checkpoint (.h5), VTK (.vtr/.vts/.vtu) or XDMF.
[~, ~, extension] = fileparts(path);
switch lower(extension)
    case '.h5'
        torchWriteCheckpoint(path, s);
    case {'.vtr', '.vts', '.vtu'}
        torchWriteVTK(path, s);
    case {'.xdmf', '.xmf'}
        torchWriteXDMF(path, s);
    case '.csv'
        torchWriteCSV(path, s);
    otherwise
        error('Choose CSV, HDF5, VTK or XDMF output');
end
end
