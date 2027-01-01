function P = torchPrimitive(U, gamma)
%TORCHPRIMITIVE Conservative [rho; rho*u; E] columns to [rho; u; p].
rho = U(1, :);
square = U(2, :).^2;
for k = 3:size(U, 1)-1
    square = square + U(k, :).^2;
end
P = U ./ rho;
P(1, :) = rho;
P(end, :) = (gamma - 1) .* (U(end, :) - 0.5 * square ./ rho);
end
