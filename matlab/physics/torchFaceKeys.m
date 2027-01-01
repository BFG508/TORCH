function keys = torchFaceKeys(dimension)
%TORCHFACEKEYS Logical face names in storage order.
keys = {'x_min', 'x_max', 'y_min', 'y_max', 'z_min', 'z_max'};
keys = keys(1:2*dimension);
end
