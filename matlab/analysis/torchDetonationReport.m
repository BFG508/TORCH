function report = torchDetonationReport(s)
%TORCHDETONATIONREPORT Ideal detonation of the gas in a session.
%   Uses the coldest unburned cell and adds cells_per_half_reaction, the
%   finest cells along the half-reaction length. [] for inert sessions,
%   burned gas and mixtures without a detonation.
report = [];
c = s.config;
if ~c.reactive
    return;
end
[U, Q] = torchFlatState(s);
[gamma, R] = torchMixtureGamma(Q(1, :), c.chemistry);
P = torchPrimitive(U, gamma);
temperature = P(end, :) ./ (P(1, :) .* R);
temperature(Q(1, :) < 0.5) = Inf;
[coldest, cell] = min(temperature);
if isinf(coldest)
    return;
end
report = torchZndProfile(c.chemistry, P(end, cell), coldest, c.kinetic_model);
if isempty(report)
    return;
end
report = rmfield(report, {'distance', 'reactant', 'induction', 'primitive'});
width = c.lengths_xyz ./ c.counts_xyz;
width = max(width(~ismember(torchCoordinates(c), {'theta', 'phi'})));
if isfield(s, 'mesh')
    width = width / 2^c.amr.max_level;
end
report.cells_per_half_reaction = report.half_reaction_length / width;
end
