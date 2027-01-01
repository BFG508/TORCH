function torchAtomicText(path, text)
%TORCHATOMICTEXT Replace a UTF-8 text file only once it is complete.
%   text is a character vector or a function handle that receives an open
%   file identifier and streams the content.
parent = fileparts(path);
if isempty(parent)
    parent = pwd;
end
if ~exist(parent, 'dir')
    mkdir(parent);
end
temporary = tempname(parent);
fid = fopen(temporary, 'w', 'n', 'UTF-8');
assert(fid >= 0, 'Cannot create output in %s', parent);
try
    if ischar(text)
        fprintf(fid, '%s', text);
    else
        text(fid);
    end
    fclose(fid);
catch ME
    fclose(fid);
    delete(temporary);
    rethrow(ME);
end
[ok, message] = movefile(temporary, path, 'f');
assert(ok, message);
end
