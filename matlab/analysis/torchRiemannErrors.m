function errors = torchRiemannErrors(s, name)
%TORCHRIEMANNERRORS Error norms against the exact Riemann solution.
%   errors.density, .velocity and .pressure hold l1, l2 and linf.
exact = cell(1, 3);
[~, exact{:}] = torchRiemannReference(s, name);
P = torchPrimitive(s.state, s.config.gamma);
names = {'density', 'velocity', 'pressure'};
errors = struct;
for k = 1:3
    [l1, l2, linf] = torchErrorNorms(P(k, :), exact{k});
    errors.(names{k}) = struct('l1', l1, 'l2', l2, 'linf', linf);
end
end
