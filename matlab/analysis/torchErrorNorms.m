function [l1, l2, linf] = torchErrorNorms(numerical, exact)
%TORCHERRORNORMS Discrete L1, L2 and L-infinity norms of a difference.
difference = abs(numerical(:) - exact(:));
l1 = mean(difference);
l2 = sqrt(mean(difference.^2));
linf = max(difference);
end
