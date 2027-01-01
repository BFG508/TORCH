function yes = torchPhysicalState(U)
%TORCHPHYSICALSTATE True for finite, positive density and internal energy.
internal = U(end, :) - 0.5 * sum(U(2:end-1, :).^2, 1) ./ U(1, :);
yes = all(isfinite(U(:))) && all(U(1, :) > 1e-12) && all(internal > 1e-12);
end
