function U = torchConservative(P, gamma)
%TORCHCONSERVATIVE Primitive [rho; u; p] columns to [rho; rho*u; E].
% Whole-array products and single rows avoid slow copies of row ranges.
rho = P(1, :);
square = P(2, :).^2;
for k = 3:size(P, 1)-1
    square = square + P(k, :).^2;
end
U = P .* rho;
U(1, :) = rho;
U(end, :) = P(end, :) ./ (gamma - 1) + 0.5 * rho .* square;
end
