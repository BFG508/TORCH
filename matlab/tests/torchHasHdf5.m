function yes = torchHasHdf5
%TORCHHASHDF5 True when the high-level HDF5 functions exist.
%   Octave lacks them unless the hdf5oct package is loaded.
yes = ~isempty(which('h5create'));
end
