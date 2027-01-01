function study = torchConvergenceStudy(name, cells, varargin)
%TORCHCONVERGENCESTUDY Density errors and orders on a 1D Riemann preset.
%   study = torchConvergenceStudy('sod_standard', [50 100 200], ...
%       'flux', 'rusanov')
if nargin < 1
    name = 'sod_standard';
end
if nargin < 2 || isempty(cells)
    cells = [50, 100, 200, 400];
end
rows = cell(1, numel(cells));
for k = 1:numel(cells)
    s = torchRunSession(torchPresetSession(name, cells(k), varargin{:}));
    e = torchRiemannErrors(s, name);
    order = [];
    if k > 1
        order = log(rows{k-1}.l1 / e.density.l1) / log(cells(k) / cells(k-1));
    end
    rows{k} = struct('cells', cells(k), 'steps', s.steps, ...
        'l1', e.density.l1, 'l2', e.density.l2, 'linf', e.density.linf, ...
        'observed_order_l1', order);
end
study = struct('preset', name, 'options', {varargin}, ...
    'results', vertcat(rows{:}));
end
