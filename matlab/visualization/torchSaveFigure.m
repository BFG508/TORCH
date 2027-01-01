function png = torchSaveFigure(prefix, s, varargin)
%TORCHSAVEFIGURE Write prefix.png and prefix.svg; return the PNG path.
%   Accepts the options of torchDrawSession.
parent = fileparts(prefix);
if ~isempty(parent) && ~exist(parent, 'dir')
    mkdir(parent);
end
tall = s.config.dimension > 1;
fig = figure('Visible', 'off', 'Color', 'w', ...
    'Position', [100, 100, 800, 400 + 300*tall]);
cleanup = onCleanup(@() close(fig));
if tall
    plotAxes = axes('Parent', fig, 'Position', [0.13, 0.42, 0.7, 0.51]);
    profileAxes = axes('Parent', fig, 'Position', [0.13, 0.09, 0.8, 0.2]);
else
    plotAxes = axes('Parent', fig);
    profileAxes = [];
end
torchDrawSession(s, plotAxes, profileAxes, varargin{:});
set(fig, 'PaperPositionMode', 'auto');
png = [prefix '.png'];
print(fig, png, '-dpng', '-r200');
print(fig, [prefix '.svg'], '-dsvg');
end
