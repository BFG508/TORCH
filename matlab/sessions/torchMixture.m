function out = torchMixture(name)
%TORCHMIXTURE Catalog of reacting gases shared by every implementation.
%   torchMixture(name)  definition: chemistry parameters and reference
%   torchMixture        names of all mixtures
%   The catalog is mixtures.json next to this file, an identical copy of
%   spec/mixtures.json.
persistent catalog
if isempty(catalog)
    folder = fileparts(mfilename('fullpath'));
    data = jsondecode(fileread(fullfile(folder, 'mixtures.json')));
    assert(strcmp(data.format, 'TORCH mixtures') && data.version == 1, ...
        'Unsupported mixture catalog');
    catalog = data.mixtures;
end
names = {catalog.id};
if nargin == 0
    out = names;
    return;
end
match = strcmp(names, name);
assert(any(match), 'Unknown mixture %s; choose one of %s', name, ...
    strjoin(names, ', '));
out = catalog(match);
end
