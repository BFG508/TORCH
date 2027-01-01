function testParallel
%TESTPARALLEL Worker processes reproduce the serial results exactly.
throws(@() torchWorkers(0), 'workers');
if exist('OCTAVE_VERSION', 'builtin') || isempty(ver('parallel'))
    disp('testParallel: worker pool skipped (needs Parallel Computing Toolbox)');
    return;
end
sessions = { ...
    torchPresetSession('ignition_3d', [40, 36, 32], 't_end', 1), ...
    torchPresetSession('explosion_2d', [40, 40], ...
        'adaptive', struct('max_level', 1))};
for k = 1:numel(sessions)
    s = sessions{k};
    serial = torchRunSession(s, 'step_limit', 2);
    s.workers = 2;
    parallel = torchRunSession(s, 'step_limit', 2);
    assert(isequal(serial.state, parallel.state));
    assert(isequal(serial.boundary_integral, parallel.boundary_integral));
end
end
