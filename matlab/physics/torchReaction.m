function varargout = torchReaction(operation, U, Q, c, dt)
%TORCHREACTION Reduced chemistry of the gas in configuration c.
%   dt = torchReaction('dt', U, Q, c)
%   [U, Q] = torchReaction('advance', U, Q, c, dt)
%   U holds conservative columns in SI units. Q holds the reactant fraction
%   lambda and, for ZND, the induction fraction beta as a second row.
%   Arrhenius depletes lambda at the reaction rate. ZND first consumes beta
%   at that rate, then releases heat at exothermic_factor times the rate.
%   'advance' is an exponential midpoint rule; 'dt' is the largest step
%   that keeps every fraction change below reaction_cfl.
gas = c.chemistry;
znd = strcmp(c.kinetic_model, 'znd');
rho = U(1, :);
fraction = Q(1, :);
internal = U(end, :) - 0.5 * sum(U(2:end-1, :).^2, 1) ./ rho;
switch operation
    case 'dt'
        varargout = {Inf};
        if gas.reaction_cfl > 0
            change = rateAt(rho, fraction, internal, gas);
            if znd
                burning = Q(2, :) <= 0;
                change(burning) = change(burning) .* fraction(burning) ...
                    * gas.exothermic_factor;
            else
                change = change .* fraction;
            end
            varargout = {gas.reaction_cfl / max(change)};
        end
        return;
    case 'advance'
    otherwise
        error('Unknown reaction operation');
end
assert(isfinite(dt) && dt >= 0, ...
    'Reaction time must be finite and nonnegative');
assert(torchPhysicalState(U), 'Reaction requires a physical state');
assert(size(Q, 1) == 1 + znd && all(Q(:) >= 0 & Q(:) <= 1), ...
    'Reaction fractions must lie in [0,1]');
[middle, energy] = advance(rateAt(rho, fraction, internal, gas), 0.5 * dt);
[lambda, energy, beta] = advance(rateAt(rho, middle, energy, gas), dt);
U(end, :) = U(end, :) + (energy - internal);
Q(1, :) = lambda;
if znd
    Q(2, :) = beta;
end
varargout = {U, Q};

    function [lambda, energy, beta] = advance(rate, duration)
        beta = [];
        if znd
            active = max(0, duration - Q(2, :) ./ max(rate, 1e-300));
            lambda = fraction .* exp(-gas.exothermic_factor * rate .* active);
            beta = min(1, max(0, Q(2, :) - rate * duration));
        else
            lambda = fraction .* exp(-rate * duration);
        end
        energy = internal + gas.heat_release * rho .* (fraction - lambda);
    end
end

function rate = rateAt(rho, lambda, energy, gas)
energy = max(energy, 1e-12);
[gamma, ~, capacity] = torchMixtureGamma(lambda, gas);
temperature = energy ./ (max(rho, 1e-12) .* capacity);
rate = torchReactionRate(temperature, (gamma - 1) .* energy, gas);
end
