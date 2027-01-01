function plane = torchDrawSession(s, plotAxes, profileAxes, varargin)
%TORCHDRAWSESSION Draw a field and its centerline on existing axes.
%   plane = torchDrawSession(s, plotAxes, profileAxes, 'field', 'Density', ...)
%   Options: field ('Pressure'), normal (3), index ([], one-based), mode
%   ('Map' or '3D plane') and riemann, a 1D Riemann preset whose exact
%   solution is drawn over the profile. profileAxes is unused in 1D.
p = inputParser;
addParameter(p, 'field', 'Pressure');
addParameter(p, 'normal', 3);
addParameter(p, 'index', []);
addParameter(p, 'mode', 'Map');
addParameter(p, 'riemann', '');
parse(p, varargin{:});
o = p.Results;
plane = torchSessionPlane(s, o.field, o.normal, o.index);
cla(plotAxes);
if s.config.dimension == 1
    profile(plotAxes, plane);
    if ~isempty(o.riemann)
        overlay(plotAxes, s, o);
    end
else
    vertices = plane.map;
    if strcmp(o.mode, '3D plane')
        vertices = plane.vertices;
    end
    lines = 'none';
    if isfield(s, 'mesh')
        lines = [0.3, 0.3, 0.3];
    end
    patch('Parent', plotAxes, 'Vertices', vertices, 'Faces', plane.faces, ...
        'FaceVertexCData', plane.values, 'FaceColor', 'flat', ...
        'EdgeColor', lines, 'LineWidth', 0.2);
    axis(plotAxes, 'normal');
    axis(plotAxes, 'tight');
    if strcmp(o.mode, '3D plane')
        view(plotAxes, 3);
        xlabel(plotAxes, 'x [m]');
        ylabel(plotAxes, 'y [m]');
        zlabel(plotAxes, 'z [m]');
        axis(plotAxes, 'equal');
    else
        view(plotAxes, 2);
        xlabel(plotAxes, plane.x_label);
        ylabel(plotAxes, plane.y_label);
        % One scale for both axes if both are lengths.
        if all(endsWith({plane.x_label, plane.y_label}, '[m]'))
            axis(plotAxes, 'equal');
            axis(plotAxes, 'tight');
        end
    end
    limits = [min(plane.values), max(plane.values)];
    if limits(1) == limits(2)
        limits = limits + max(1, abs(limits(1))) * 1e-9 * [-1, 1];
    end
    set(plotAxes, 'CLim', limits);
    ylabel(colorbar(plotAxes), plane.field_label);
    cla(profileAxes);
    profile(profileAxes, plane);
    title(profileAxes, 'Slice centerline');
end
text = sprintf('%s | t=%.6g s | step %d', plane.slice_label, s.time, s.steps);
if isfield(s, 'mesh')
    text = sprintf('%s | %d leaves', text, numel(s.mesh.levels));
end
title(plotAxes, text);
end

function profile(target, plane)
plot(target, plane.profile_x, plane.profile, '.-');
xlabel(target, plane.profile_label);
ylabel(target, plane.field_label);
grid(target, 'on');
end

function overlay(target, s, o)
column = find(strcmp(o.field, {'Density', 'Velocity x', 'Pressure'}));
if isempty(column)
    return;
end
c = s.config;
x = linspace(c.origins_xyz, c.origins_xyz + c.lengths_xyz, 800);
exact = cell(1, 3);
[~, exact{:}] = torchRiemannReference(s, o.riemann, x);
hold(target, 'on');
plot(target, x, exact{column}, 'k--');
hold(target, 'off');
legend(target, {'TORCH', 'Exact Riemann'});
end
