function [U, Q] = torchReaction(U, Q, dt, model)
%TORCHREACTION Reduced H2/O2 chemistry with an exponential midpoint rule.
%   [U, Q] = torchReaction(U, Q, dt, 'arrhenius'|'znd')
%   U holds conservative columns in SI units. Q holds the reactant fraction
%   lambda and, for ZND, the induction fraction beta as a second row.
%   Arrhenius depletes lambda at A*exp(-Ea/(R*T)). ZND first consumes beta at
%   that rate, then releases heat at five times the rate.
znd = strcmp(model, 'znd');
assert(znd || strcmp(model, 'arrhenius'), 'Unknown kinetic model');
assert(isfinite(dt) && dt >= 0, ...
    'Reaction time must be finite and nonnegative');
assert(torchPhysicalState(U), 'Reaction requires a physical state');
assert(size(Q, 1) == 1 + znd && all(Q(:) >= 0 & Q(:) <= 1), ...
    'Reaction fractions must lie in [0,1]');
HEAT_RELEASE = 1.41584e8;                       % J/kg of reactant
rho = U(1, :);
fraction = Q(1, :);
internal = U(end, :) - 0.5 * sum(U(2:end-1, :).^2, 1) ./ rho;

[middle, energy] = advance(rateAt(rho, fraction, internal), 0.5 * dt);
[lambda, energy, beta] = advance(rateAt(rho, middle, energy), dt);
U(end, :) = U(end, :) + (energy - internal);
Q(1, :) = lambda;
if znd
    Q(2, :) = beta;
end

    function [lambda, energy, beta] = advance(rate, duration)
        beta = [];
        if znd
            active = max(0, duration - Q(2, :) ./ max(rate, 1e-300));
            lambda = fraction .* exp(-5 * rate .* active);
            beta = min(1, max(0, Q(2, :) - rate * duration));
        else
            lambda = fraction .* exp(-rate * duration);
        end
        energy = internal + HEAT_RELEASE * rho .* (fraction - lambda);
    end
end

function rate = rateAt(rho, lambda, energy)
% Molar masses of H2, O2 and H2O in kg/kmol; activation energy in J/mol.
mass = lambda * (2/3) * 2.016 + lambda * (1/3) * 32 + (1 - lambda) * 18.016;
pressure = max((torchMixtureGamma(lambda) - 1) .* energy, 1e-12);
temperature = max(pressure .* mass ./ (max(rho, 1e-12) * 8314.46), 1e-12);
rate = 1.76e5 * exp(-(17.15 * 4184) ./ (8.314 * temperature));
end
