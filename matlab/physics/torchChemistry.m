function c = torchChemistry(mixture, overrides)
%TORCHCHEMISTRY Thermodynamic and kinetic parameters of a reacting gas.
%   c = torchChemistry                     hydrogen-oxygen
%   c = torchChemistry('h2_air')           a mixture of the catalog
%   c = torchChemistry('h2_air', struct('heat_release', 3e6))
%   c = torchChemistry('legacy')           chemistry of files before v3.0
%   c = torchChemistry(c)                  validate complete parameters
%   SI units with molar masses in kg/kmol. The rate of the one-step and
%   induction reactions is A*(p/p_ref)^n*exp(-Ea/(R*T)). reaction_cfl
%   limits the fraction change per step; zero leaves the step free.
if nargin < 1 || isempty(mixture)
    mixture = 'h2_o2';
end
if nargin < 2 || isempty(overrides)
    overrides = struct;
end
if isstruct(mixture)
    c = validate(mixture);
elseif strcmp(mixture, 'legacy')
    c = struct('mixture', 'legacy', 'heat_release', 1.41584e8, ...
        'gamma_reactant', 1.4, 'gamma_product', 4.5/3.5, ...
        'molar_mass_reactant', (2*2.016 + 32)/3, ...
        'molar_mass_product', 18.016, 'pre_exponential', 1.76e5, ...
        'activation_energy', 17.15*4184*8.314462618/8.314, ...
        'pressure_exponent', 0, 'reference_pressure', 101325, ...
        'exothermic_factor', 5, 'reaction_cfl', 0);
else
    entry = torchMixture(mixture);
    c = entry.chemistry;
    c.mixture = mixture;
    assert(isstruct(overrides) && isscalar(overrides), ...
        'Chemistry overrides must be a struct');
    for key = fieldnames(overrides)'
        c.(key{1}) = overrides.(key{1});
        if ~strcmp(key{1}, 'reaction_cfl')
            c.mixture = 'custom';
        end
    end
    c = validate(c);
end
end

function c = validate(c)
positive = {'gamma_reactant', 'gamma_product', 'molar_mass_reactant', ...
    'molar_mass_product', 'pre_exponential', 'reference_pressure', ...
    'exothermic_factor'};
nonnegative = {'heat_release', 'activation_energy', 'reaction_cfl'};
if ~isfield(c, 'reaction_cfl')
    c.reaction_cfl = 0;
end
known = [{'mixture', 'pressure_exponent'}, positive, nonnegative];
assert(isempty(setxor(fieldnames(c), known)), ...
    'Chemistry needs exactly the parameters %s', strjoin(known, ', '));
assert(ischar(c.mixture), 'The mixture name must be text');
for key = known(2:end)
    value = c.(key{1});
    assert(isnumeric(value) && isscalar(value) && isreal(value) ...
        && isfinite(value), 'Chemistry %s must be a finite number', key{1});
    low = 0;
    if strncmp(key{1}, 'gamma', 5)
        low = 1;
    end
    assert(~any(strcmp(key{1}, positive)) || value > low, ...
        'Chemistry %s must exceed %d', key{1}, low);
    assert(~any(strcmp(key{1}, nonnegative)) || value >= 0, ...
        'Chemistry %s cannot be negative', key{1});
end
end
