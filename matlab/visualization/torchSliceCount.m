function count = torchSliceCount(s, normal)
%TORCHSLICECOUNT Slices along an axis, at the finest level when adaptive.
count = s.config.counts_xyz(normal);
if isfield(s, 'mesh')
    count = count * 2^s.config.amr.max_level;
end
end
