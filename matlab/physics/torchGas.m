function gamma = torchGas(Q, c)
%TORCHGAS Heat-capacity ratio: scalar if inert, else one value per cell.
%   Q holds the reactant fraction lambda in its first row.
gamma = c.gamma;
if c.reactive
    gamma = torchMixtureGamma(Q(1, :), c.chemistry);
end
end
