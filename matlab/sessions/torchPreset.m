function out = torchPreset(name)
%TORCHPRESET Benchmark catalog shared by every TORCH implementation.
%   torchPreset(name)    definition of one preset
%   torchPreset(d)       names of the presets of dimension d
%   torchPreset          names of all presets
%   The catalog is presets.json next to this file, an identical copy of
%   spec/presets.json.
persistent catalog
if isempty(catalog)
    folder = fileparts(mfilename('fullpath'));
    data = jsondecode(fileread(fullfile(folder, 'presets.json')));
    assert(strcmp(data.format, 'TORCH presets') && data.version == 1, ...
        'Unsupported preset catalog');
    items = data.presets;       % a cell when optional fields differ
    if isstruct(items)
        items = num2cell(items);
    end
    for k = 1:numel(items)
        if ~isfield(items{k}, 'mixture')
            items{k}.mixture = '';
        end
        items{k} = orderfields(items{k});
    end
    catalog = [items{:}];
end
names = {catalog.id};
if nargin == 0
    out = names;
elseif isnumeric(name)
    out = names([catalog.dimension] == name);
else
    match = strcmp(names, name);
    assert(any(match), 'Unknown preset %s; choose one of %s', name, ...
        strjoin(names, ', '));
    out = catalog(match);
end
end
