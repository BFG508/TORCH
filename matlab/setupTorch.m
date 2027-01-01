function setupTorch
%SETUPTORCH Add the TORCH folders to the MATLAB/Octave path.
%   addpath('/path/to/TORCH/matlab'); setupTorch
%   Paths are relative to this file, independent of the current folder.
root = fileparts(mfilename('fullpath'));
addpath(root);
for name = {'adaptive', 'analysis', 'geometry', 'gui', 'io', 'physics', ...
        'sessions', 'solvers', 'visualization'}
    addpath(fullfile(root, name{1}));
end
end
