function wave = torchZndProfile(c, pressure, temperature, model)
%TORCHZNDPROFILE Steady reaction zone behind a Chapman-Jouguet shock.
%   wave = torchZndProfile(c, pressure, temperature, 'arrhenius'|'znd')
%   Adds to torchChapmanJouguet the half-reaction length and the rows
%   distance (from the shock), reactant, induction and primitive, which
%   holds [rho; u; p] in the laboratory frame. [] without a detonation.
if nargin < 4
    model = 'arrhenius';
end
wave = torchChapmanJouguet(c, pressure, temperature);
if isempty(wave)
    return;
end
znd = strcmp(model, 'znd');
half = 400;                                     % points per halving
step = log(2) / half;
fraction = exp(-step * (0:10*half));
flux = wave.initial_density * wave.speed;
total = pressure + flux * wave.speed;
g = torchMixtureGamma(1, c);
energy = g / (g - 1) * pressure / wave.initial_density + c.heat_release ...
    + 0.5 * wave.speed^2;
[g, R] = torchMixtureGamma(fraction, c);
g = g ./ (g - 1);
b = g * total / flux;
root = b.^2 - 4 * (g - 0.5) .* (energy - fraction * c.heat_release);
if any(root < -1e-9 * b.^2)
    wave = [];
    return;
end
velocity = (b - sqrt(max(root, 0))) ./ (2 * (g - 0.5));
p = total - flux * velocity;
rho = flux ./ velocity;
rate = torchReactionRate(p ./ (rho .* R), p, c);
start = 0;
if znd
    start = velocity(1) / rate(1);
    rate = rate * c.exothermic_factor;
end
weight = velocity ./ rate;
distance = start + step * ...
    [0, cumsum(0.5 * (weight(2:end) + weight(1:end-1)))];
wave.half_reaction_length = distance(half + 1);
primitive = [rho; wave.speed - velocity; p];
if znd
    distance = [0, distance];
    fraction = [1, fraction];
    primitive = primitive(:, [1, 1:end]);
end
wave.distance = distance;
wave.reactant = fraction;
wave.induction = [ones(1, znd), zeros(1, 10*half + 1)];
wave.primitive = primitive;
end
