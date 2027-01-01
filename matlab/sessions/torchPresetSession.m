function s = torchPresetSession(name, counts, varargin)
%TORCHPRESETSESSION Session of a catalog preset with optional overrides.
%   s = torchPresetSession('explosion_2d', [80, 80], 'flux', 'rusanov')
%   counts may be empty. 'lengths' and every torchCreateSession option can
%   follow; a boundaries struct overrides individual preset faces.
preset = torchPreset(name);
if nargin < 2
    counts = [];
end
o = struct('t_end', preset.t_end, 'cfl', preset.cfl, ...
    'limiter', preset.limiter, 'gamma', preset.gamma, ...
    'reactive', preset.reactive, 'boundaries', preset.boundaries, ...
    'lengths', preset.lengths, 'origins', []);
for k = 1:2:numel(varargin)
    key = varargin{k};
    value = varargin{k+1};
    if strcmp(key, 'boundaries') && isstruct(value) && isscalar(value)
        for face = fieldnames(value)'
            o.boundaries.(face{1}) = value.(face{1});
        end
    elseif ~strcmp(key, 'lengths') || ~isempty(value)
        o.(key) = value;
    end
end
[P, reactant] = torchPresetPrimitive(name, counts, o.lengths, o.origins);
if isequal(o.reactive, true)
    if ~isfield(o, 'mixture')
        o.mixture = preset.mixture;
    end
    if ~isfield(o, 'lambda_init')
        o.lambda_init = reactant;
    end
end
lengths = o.lengths;
o = rmfield(o, 'lengths');
options = [fieldnames(o), struct2cell(o)]';
s = torchCreateSession(P, lengths, options{:});
end
