function total = torchSessionIntegral(s)
%TORCHSESSIONINTEGRAL Volume integral of every conservative component.
if isfield(s, 'mesh')
    total = sum(s.state .* s.mesh.volumes, 2);
else
    grid = torchSessionGrid(s.config);
    total = sum(torchFlatState(s) .* grid.volume, 2);
end
end
