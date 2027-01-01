function runTests(varargin)
%RUNTESTS Run the TORCH test suites; an error reports any failure.
%   runTests                          every suite
%   runTests('testPhysics', ...)      selected suites
%   Suites that need MATLAB (HDF5, uifigure, process pools) say so and skip
%   those parts under Octave.
here = fileparts(mfilename('fullpath'));
addpath(here, fullfile(here, '..'));
setupTorch;
suites = varargin;
if isempty(suites)
    suites = {'testPhysics', 'testChemistry', 'testFixtures', ...
        'testSession', 'testAdaptive', 'testOutputs', 'testParallel', 'testGui'};
end
for suite = suites
    start = tic;
    feval(suite{1});
    fprintf('%s: PASS (%.1f s)\n', suite{1}, toc(start));
end
end
