function [out, label] = torchSessionFields(s, name)
%TORCHSESSIONFIELDS Plottable cell fields of a session.
%   names = torchSessionFields(s)
%   [values, label] = torchSessionFields(s, name)  row, x fastest or leaves
c = s.config;
axes = torchCoordinates(c);
if nargin < 2
    out = [{'Pressure', 'Density', 'Speed'}, strcat({'Velocity '}, axes)];
    if isfield(s, 'mesh')
        out = [out, {'Refinement level', 'Cell volume'}];
    end
    if c.reactive
        out{end+1} = 'Temperature';
        out{end+1} = 'Reactant fraction';
        if strcmp(c.kinetic_model, 'znd')
            out{end+1} = 'Induction fraction';
        end
    end
    return;
end
assert(any(strcmp(name, torchSessionFields(s))), ...
    'This field is unavailable in the current simulation');
[U, Q] = torchFlatState(s);
P = torchPrimitive(U, torchGas(Q, c));
label = name;
switch name
    case 'Pressure'
        out = P(end, :);
        label = 'Pressure [Pa]';
    case 'Density'
        out = P(1, :);
        label = 'Density [kg/m^3]';
    case 'Speed'
        out = sqrt(sum(P(2:end-1, :).^2, 1));
        label = 'Speed [m/s]';
    case 'Refinement level'
        out = s.mesh.levels';
    case 'Cell volume'
        out = s.mesh.volumes;
        label = 'Metric cell volume';
    case 'Temperature'
        [~, gasConstant] = torchMixtureGamma(Q(1, :), c.chemistry);
        out = P(end, :) ./ (P(1, :) .* gasConstant);
        label = 'Temperature [K]';
    case 'Reactant fraction'
        out = Q(1, :);
        label = 'Unburned fraction';
    case 'Induction fraction'
        out = Q(2, :);
    otherwise
        out = P(1 + find(strcmp(axes, name(10:end))), :);
        label = [name ' [m/s]'];
end
end
