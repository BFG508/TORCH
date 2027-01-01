function gamma = torchMixtureGamma(fraction)
%TORCHMIXTUREGAMMA Heat-capacity ratio of a reactant/product mixture.
gamma = (4.5 - fraction) ./ (3.5 - fraction);
end
