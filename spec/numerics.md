# Numerical methods and physical model

Every implementation follows this page. Results agree to about eleven significant digits or better on the cases in `fixtures/`.

## Units

All dimensional input is SI: kg/m³, m/s, Pa, J/m³, m, s and rad. Pressure units are never guessed. Inert Riemann benchmarks keep their usual dimensionless values, such as Sod's `p = 1` and `p = 0.1`.

## Equations

The conservative state is `[rho, rho*u_1 … rho*u_d, E]` with

```text
E = p/(gamma-1) + rho*|u|²/2
```

Velocities are components in the local orthonormal basis of the geometry. Reactive runs also transport `rho*lambda` and, for ZND, `rho*beta`. `lambda` is the unburned fraction and `beta` the remaining induction fraction; both go from 1 (fresh) to 0.

## Chemistry

```text
gamma(lambda) = (4.5-lambda)/(3.5-lambda)
M(lambda) = (2/3)*lambda*2.016 + (1/3)*lambda*32 + (1-lambda)*18.016  [kg/kmol]
T = p*M/(rho*8314.46)                                                 [K]
rate = 1.76e5*exp(-(17.15*4184)/(8.314*T))                            [1/s]
delta_E = rho*141584000*(lambda_old-lambda_new)                       [J/m³]
```

* **arrhenius:** `lambda` decays at `rate`.
* **znd:** `beta` is consumed first at `rate` without heat release; then `lambda` decays at `5*rate`.

## One time step

1. The time step satisfies the CFL condition with the acoustic speed at every face, including prescribed exterior states.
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
| `stagnation_inlet` | `total_pressure`, `total_temperature`, optional `gas_constant` (287) | Reservoir inflow normal to the face, choked at Mach 1. A reservoir that cannot supply the interior pressure raises an error |

Inflow types accept `lambda` and `beta` (default 1, fresh mixture). Omitted faces take the preset or geometry default.

The `rde_chamber_2d` preset is periodic in x with a prescribed fresh inflow at `y_min`. It is not a calibrated injector model. The exit-thrust diagnostic integrates `rho*u_n² + p - p_ambient` over one face: N/m in 2D and N in 3D.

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
* The chemistry is a reduced model. No preset certifies a Chapman–Jouguet speed or engine performance.
* The flow is inviscid: no injector losses, turbulence or wall heat transfer.

References: Toro, *Riemann Solvers and Numerical Methods for Fluid Dynamics*; [Clawpack's axisymmetric Euler equations](https://www.clawpack.org/gallery/pyclaw/gallery/shock_bubble_interaction.html); [Athena++ coordinate sources](https://doi.org/10.3847/1538-4365/ab929b); [AMReX coarse/fine fluxes](https://amrex-codes.github.io/amrex/docs_html/AmrCore.html).
