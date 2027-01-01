function wave = torchChapmanJouguet(c, pressure, temperature)
%TORCHCHAPMANJOUGUET Ideal detonation of a mixture into gas at rest.
%   wave = torchChapmanJouguet(torchChemistry('h2_air'), 101325, 298.15)
%   Returns the speed, the burned state and the shocked (von Neumann)
%   state, or [] when the gas supports no detonation.
wave = [];
[g1, R1] = torchMixtureGamma(1, c);
[g2, R2] = torchMixtureGamma(0, c);
a = R1 * temperature;
rho = pressure / a;
enthalpy = g1 / (g1 - 1) * a + c.heat_release;
b = (g2^2 - 1) * enthalpy - g2^2 * a;
discriminant = b^2 - (g2 * a)^2;
if b <= 0 || discriminant <= 0 || b + sqrt(discriminant) <= g1 * a
    return;
end
square = b + sqrt(discriminant);
speed = sqrt(square);
burned = (pressure + rho * square) / (1 + g2);
velocity = g2 * burned / (rho * speed);
density = rho * speed / velocity;
mach = square / (g1 * a);
shocked = pressure * (1 + 2 * g1 / (g1 + 1) * (mach - 1));
compressed = rho * (g1 + 1) * mach / ((g1 - 1) * mach + 2);
wave = struct('speed', speed, 'initial_pressure', pressure, ...
    'initial_temperature', temperature, 'initial_density', rho, ...
    'pressure', burned, 'density', density, ...
    'temperature', burned / (density * R2), ...
    'shocked_pressure', shocked, 'shocked_density', compressed, ...
    'shocked_temperature', shocked / (compressed * R1));
end
