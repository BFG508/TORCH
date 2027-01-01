function testAdaptive
%TESTADAPTIVE Adaptive meshes: partition, conservation and regridding.
geometries = {'cartesian', 'cylindrical', 'annular', 'spherical'};
for d = 1:3
    for geometry = geometries
        spec = torchGuiModel('defaults', d, geometry{1});
        counts = [8, 6, 4];
        spec.counts = counts(1:d);
        spec.preset = 'uniform';
        spec.adaptive = true;
        spec.amr.max_level = 2;
        s = torchCaseSession(torchGuiModel('case', spec));
        volume = sum(s.mesh.volumes);
        before = torchSessionIntegral(s);
        % Refining any leaf keeps the volume and every conserved total.
        mask = false(numel(s.mesh.levels), 1);
        mask(1:5:end) = true;
        s = torchAdaptiveRegrid(s, mask, false);
        s = torchAdaptiveRegrid(s, s.mesh.levels == 1, false);
        assert(any(s.mesh.levels == 2));
        assert(abs(sum(s.mesh.volumes) / volume - 1) < 1e-13);
        change = abs(torchSessionIntegral(s) - before);
        assert(all(change < 1e-12 * max(abs(before), 1)));
        % Gas at rest stays at rest across coarse/fine interfaces.
        s.config.amr.regrid_every = 1000;
        s = torchRunSession(s, 'step_limit', 3);
        assert(max(max(abs(s.state(2:end-1, :)))) < 1e-7 * 101325, ...
            '%dD %s: gas at rest moves', d, geometry{1});
    end
end

% Refinement follows a blast and conserves mass, energy and species.
s = torchPresetSession('explosion_2d', [12, 12], ...
    'boundaries', {'wall', 'wall'}, 'adaptive', struct('max_level', 2));
s = torchRunSession(s, 'step_limit', 12);
assert(s.regrids > 1 && s.mesh_revision > 0 && max(s.mesh.levels) == 2);
residual = abs(torchBalanceResidual(s));
assert(max(residual) < 1e-13);

% Smooth flow coarsens back to the base mesh.
s.state = torchConservative(repmat([1; 0; 0; 1], 1, size(s.state, 2)), 1.4);
for k = 1:3
    s = torchAdaptiveRegrid(s);
end
assert(all(s.mesh.levels == 0));

% A refinement above the capacity is deferred completely.
s = torchPresetSession('explosion_2d', [12, 12], ...
    'adaptive', struct('max_level', 2, 'max_cells', 160));
assert(s.budget_limited && numel(s.mesh.levels) <= 160);

% Invalid trees and options.
c = s.config;
throws(@() torchAdaptiveMesh(c, [0, 0, 0]), 'holes');
throws(@() torchAdaptiveMesh(c, [0, 0, 0; 0, 0, 0]), 'duplicate');
throws(@() torchAdaptiveOptions(struct('levels', 2)), 'unknown');
throws(@() torchAdaptiveOptions(struct('refine_threshold', 0)), 'threshold');
end
