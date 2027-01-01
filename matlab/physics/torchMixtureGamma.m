function [gamma, gasConstant, heatCapacity] = torchMixtureGamma(fraction, c)
%TORCHMIXTUREGAMMA Ideal blend of reactant and product gases.
%   [gamma, gasConstant, heatCapacity] = torchMixtureGamma(fraction, c)
%   fraction is the reactant mass fraction and c a torchChemistry struct.
%   The gas constant and the constant-volume heat capacity are J/(kg K).
burned = 1 - fraction;
moles = fraction / c.molar_mass_reactant + burned / c.molar_mass_product;
capacity = ...
    fraction / (c.molar_mass_reactant * (c.gamma_reactant - 1)) ...
    + burned / (c.molar_mass_product * (c.gamma_product - 1));
gamma = 1 + moles ./ capacity;
gasConstant = 1000 * 8.314462618 * moles;
heatCapacity = 1000 * 8.314462618 * capacity;
end
