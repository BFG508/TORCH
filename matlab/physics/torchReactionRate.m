function rate = torchReactionRate(temperature, pressure, c)
%TORCHREACTIONRATE Rate [1/s] of the one-step and induction reactions.
rate = c.pre_exponential ...
    * exp(-c.activation_energy ./ (8.314462618 * temperature));
if c.pressure_exponent ~= 0
    rate = rate .* (pressure / c.reference_pressure).^c.pressure_exponent;
end
end
