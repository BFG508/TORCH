function data = torchReadSeries(prefix)
%TORCHREADSERIES Validate the HDF5 frames of a recorded series.
data = jsondecode(fileread([prefix '.series.json']));
data.formats = data.formats(:)';
frames = data.frames;
assert(data.schema_version == 1 && any(strcmp(data.formats, 'xdmf')), ...
    'Playback requires a series with HDF5/XDMF frames');
assert(isstruct(frames) && ~isempty(frames), 'This series has no frames');
assert(all(diff([-1, frames.time]) > 0) && all(diff([-1, frames.step]) > 0), ...
    'Series frames are not ordered');
for k = 1:numel(frames)
    stem = frames(k).stem;
    assert(~any(stem == '/' | stem == '\'), 'Invalid series frame path');
    assert(exist(fullfile(fileparts(prefix), [stem '.h5']), 'file') == 2, ...
        'A series frame is missing');
end
end
