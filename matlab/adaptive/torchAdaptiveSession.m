function s = torchAdaptiveSession(s, options)
%TORCHADAPTIVESESSION Convert a uniform session to an adaptive one.
%   The current uniform mesh becomes level zero; conserved totals and
%   balances are preserved. See torchAdaptiveOptions for the settings.
if nargin < 2
    options = struct;
end
assert(~isfield(s, 'mesh'), 'Session is already adaptive');
[U, Q] = torchFlatState(s);
s.config.amr = torchAdaptiveOptions(options);
s.config = torchValidateConfig(s.config);
s.mesh = torchAdaptiveMesh(s.config);
s.regrids = 0;
s.mesh_revision = 0;
s.budget_limited = false;
s = torchRestoreState(s, U, Q);
for level = 1:s.config.amr.max_level
    s = torchAdaptiveRegrid(s);
end
end
