# Numerical methods and physical model

Every implementation follows this page. Results agree to about eleven significant digits on the cases in `fixtures/`.

## Units

All dimensional input is SI: kg/m³, m/s, Pa, J/m³, m, s and rad. TORCH does not guess pressure units. Inert Riemann benchmarks keep their usual dimensionless values, such as Sod's `p = 1` and `p = 0.1`.

## Equations

The conservative state is `[rho, rho*u_1 … rho*u_d, E]` with

```text
E = p/(gamma-1) + rho*|u|²/2
```

Velocities are components in the local orthonormal basis of the geometry. Reactive runs also transport `rho*lambda` and, for ZND, `rho*beta`. `lambda` is the unburned fraction and `beta` the remaining induction fraction; both go from 1 (fresh) to 0.

## Chemistry

A premixed gas burns from a reactant (`r`) to a product (`p`), each an ideal gas with constant heat capacities. `R = 8.314462618 J/(mol K)`.

```text
n(lambda)  = lambda/M_r + (1-lambda)/M_p                                [kmol/kg]
cv(lambda) = lambda/(M_r*(gamma_r-1)) + (1-lambda)/(M_p*(gamma_p-1))    [in units of 1000*R]
gamma      = 1 + n/cv
T          = p/(rho*1000*R*n)                                           [K]
rate       = A*(p/p_ref)^n_p*exp(-E_a/(R*T))                            [1/s]
delta_E    = rho*q*(lambda_old-lambda_new)                              [J/m³]
```

* **arrhenius**. `lambda` decays at `rate`.
* **znd**. `beta` decreases first at `rate` without heat release. Then `lambda` decays at `exothermic_factor*rate`.

| Parameter | Symbol | Unit |
| --- | --- | --- |
| `heat_release` | q | J per kg of mixture |
| `gamma_reactant`, `gamma_product` | gamma_r, gamma_p | |
| `molar_mass_reactant`, `molar_mass_product` | M_r, M_p | kg/kmol |
| `pre_exponential` | A | 1/s |
| `activation_energy` | E_a | J/mol |
| `pressure_exponent`, `reference_pressure` | n_p, p_ref | -, Pa |
| `exothermic_factor` | | |
| `reaction_cfl` | | Largest fraction change per step, which limits the time step. 0 (default) turns the limit off |

### Mixtures

[`mixtures.json`](mixtures.json) gives these parameters for stoichiometric hydrogen and ethylene with oxygen or air, methane with oxygen, and for a dimensionless `ideal` gas. Each entry states its sources and the detonation that it reproduces. `chemistry` replaces single parameters, so any other premixed gas needs only data. The mixture is then called `custom`.

The heat release and the product gas are effective values. They are fitted so that the model has the detonation speed, pressure and temperature of chemical equilibrium at 1 atm and 298 K. They therefore include dissociation and are not the heating value of the fuel. `1/rate` at the shocked state is the ignition delay of detailed kinetics, and `exothermic_factor` is the ratio of that delay to the width of the heat release. These are the two stages of **znd**, so use it when the length of the reaction zone matters. **arrhenius** releases heat from the start at the same rate. Its detonation has the same speed, but the reaction zone is 3 to 11 times shorter in these mixtures. `fixtures/calibrate.py` repeats the fit for another composition or initial state.

Files written before v3.0 continue with their original constants under the name `legacy`, and reading them shows a warning. Their heat release applied the value per kilogram of hydrogen to each kilogram of mixture, which is about ten times too high. The blend of gases above replaces the old `gamma(lambda)`, so partly burned gas does not continue exactly as before.

### Ideal detonations

The Chapman-Jouguet solution gives the speed of a steady detonation into gas at rest and its burned and shocked states. The ZND profile integrates the reaction zone behind the shock. Its half-reaction length, from the shock to `lambda = 0.5`, is the scale that the mesh must resolve.

A reactive run reports the ideal detonation of its coldest unburned gas and the number of cells in one half-reaction length. The command lines warn below 5 cells. With fewer cells, the wave speed may still be close to the theoretical one, because it depends mainly on the energy balance. The mesh does not resolve the structure, ignition or failure of the detonation.

Probes record the state of the cell that contains a point after every step. A wave arrives when the pressure first reaches twice its initial value. The speed between two probes is their straight-line distance over the time between arrivals.

## One time step

1. The time step satisfies the CFL condition with the acoustic speed at every face, including prescribed exterior states, and `reaction_cfl` if it is set.
2. Half a chemistry step with an exponential midpoint rule. The CFL condition is checked again because heating raises the sound speed.
3. Transport with SSPRK2. Primitive variables are reconstructed with a limited MUSCL slope. The face flux is **HLLC** (default, Davis wave speeds) or **Rusanov**. Species use first-order upwinding with the mass flux.
4. The second half chemistry step.

If a stage loses positive density, pressure or bounded fractions, the step is repeated with constant reconstruction, and then with a halved time step. A run that cannot continue raises an error; it never returns a partial result as if it were complete.

Limiters: `VanLeer`, `Albada`, `MINBEE`, `Superbee` and `Unos`.

## Geometries

`x`, `y` and `z` in configuration keys mean the first, second and third logical axis.

| Geometry | 1D | 2D | 3D | Integrals cover |
| --- | --- | --- | --- | --- |
| `cartesian` | x | x, y | x, y, z | length, area per unit depth, or volume |
| `cylindrical` | r | r, z (no swirl) | r, theta, z | full circumference (1D per unit length, 2D); the given sector (3D) |
| `annular` | r | r, theta | r, theta, z | full circumference (1D); the given sector (2D per unit depth, 3D) |
| `spherical` | r | r, theta (no swirl) | r, theta, phi | full solid angle (1D), full azimuth (2D), the given sector (3D) |

* Angles are in radians; spherical theta is the colatitude in `[0, pi]`.
* The radial origin and the poles are allowed in 1D and 2D with wall conditions, which are selected automatically.
* Annular grids and 3D curved grids need a positive inner radius; 3D spherical grids also need `0 < theta < pi`.
* Periodic azimuth needs the full `2*pi`, and is the default there.

Face fluxes use exact areas and volumes. The momentum equations add the geometric pressure and inertial sources, discretized so that a uniform gas at rest stays at rest. Angular momentum is not conserved exactly.

## Boundary conditions

| Type | Data | Behavior |
| --- | --- | --- |
| `outflow` | none | Zero-gradient extrapolation; it can reflect weak waves |
| `wall` | none | Slip wall with no mass, energy or species flux |
| `periodic` | both faces of the axis | Wraps states and reconstruction |
| `inflow` | `primitive` | Prescribed exterior state; the normal velocity must point inward |
| `pressure_outlet` | `pressure`, optional `backflow` | Imposes the static pressure in subsonic outflow and extrapolates supersonic outflow. Reverse flow needs the `backflow` primitive state |
| `stagnation_inlet` | `total_pressure`, `total_temperature`, optional `gas_constant` (that of the mixture, or 287 if inert) and `one_way` | Reservoir inflow normal to the face, choked at Mach 1. A reservoir that cannot supply the interior pressure raises an error. With `one_way`, the gas expands isentropically to the interior pressure and the face becomes a wall where that pressure is higher |

Inflow types accept `lambda` and `beta` (default 1, fresh mixture). Omitted faces take the preset or geometry default.

The `rde_chamber_2d` preset is periodic in x with a one-way reservoir of fresh gas at `y_min`. It does not model an injector. The exit-thrust diagnostic integrates `rho*u_n² + p - p_ambient` over one face, in N/m in 2D and in N in 3D.

## Conservation balances

Every session accumulates outward boundary fluxes and sources. For each component

```text
residual = current - initial + outward_flux - sources
```

vanishes to roundoff. Sources contain the chemical heat release and the geometric momentum terms.

## Adaptive meshes

* Leaves refine every axis by two and differ by at most one level across a face, including periodic faces.
* The indicator is the largest normalized jump of density or pressure across the faces of a leaf. Values above `refine_threshold` refine; complete sibling groups below `coarsen_threshold` merge.
* Refinement and coarsening conserve mass, momentum, energy and species to roundoff.
* A coarse face next to fine leaves is split into matching subfaces with one flux each, so no flux correction is needed. All levels share one time step.
* `order: 2` uses least-squares gradients with a neighbor limiter, independent of the `limiter` option; `order: 1` uses constant states.
* If a refinement would exceed `max_cells`, it is deferred as a whole and `budget_limited` is set.

Defaults: `max_level` 2, `min_level` 0, `refine_threshold` 0.08, `coarsen_threshold` 0.02, `regrid_every` 3, `max_cells` 100000, `order` 2.

## Accuracy and limits

* Hydrodynamics is second order in smooth flow; species transport is first order. Shocks, limiters at extrema and the positivity fallback reduce the observed order.
* The analytic study propagates the ZND wave of the `ideal` mixture. At 20 cells per half-reaction length its speed is within 0.1 % of the Chapman-Jouguet value.
* Each mixture is fitted at one composition and initial state. Far from them, or for deflagrations and weak ignition, use other parameters. One reaction cannot reproduce intermediate species or the temperature along the whole reaction zone.
* At 1 atm, the half-reaction length of these mixtures with `znd` is between 0.03 and 0.6 mm. Most engine-size meshes do not resolve it.
* The flow is inviscid, without injector losses, turbulence or wall heat transfer.

References: Toro, *Riemann Solvers and Numerical Methods for Fluid Dynamics*; [Clawpack's axisymmetric Euler equations](https://www.clawpack.org/gallery/pyclaw/gallery/shock_bubble_interaction.html); [Athena++ coordinate sources](https://doi.org/10.3847/1538-4365/ab929b); [AMReX coarse/fine fluxes](https://amrex-codes.github.io/amrex/docs_html/AmrCore.html).
