function axis = torchAzimuthalAxis(c)
%TORCHAZIMUTHALAXIS Index of the angular coordinate, or 0 without one.
d = c.dimension;
axis = 0;
if strcmp(c.geometry, 'spherical') && d == 3
    axis = 3;
elseif (strcmp(c.geometry, 'annular') && d >= 2) ...
        || (strcmp(c.geometry, 'cylindrical') && d == 3)
    axis = 2;
end
end
