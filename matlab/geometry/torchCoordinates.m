function names = torchCoordinates(c)
%TORCHCOORDINATES Logical coordinate names; vectors use the same local basis.
switch c.geometry
    case 'cartesian'
        names = {'x', 'y', 'z'};
    case 'spherical'
        names = {'r', 'theta', 'phi'};
    otherwise
        names = {'r', 'theta', 'z'};
        if strcmp(c.geometry, 'cylindrical') && c.dimension == 2
            names = {'r', 'z'};
        end
end
names = names(1:c.dimension);
end
