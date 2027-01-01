# TORCH case, version 1

A case is a JSON object that describes one run. `torchCli.py --case`, `torchRun` and the three desktops use it. Unknown keys are errors.

## Initial data

Exactly one of:

| Key | Value |
| --- | --- |
| `preset` | Name from [`presets.json`](presets.json) |
| `template` | `{"name": …, "density": 1, "pressure": 101325, "velocities": […], "rotation": 20}`; needs `cells` and works on every geometry. Names: `uniform`, `radial_blast` (ten times the pressure in the inner quarter), `rotating_equilibrium` (solid rotation, needs an azimuthal axis) |
| `restart` | Checkpoint path; only `t_end` and `workers` may be given as well |

## Setup

| Key | Default | Value |
| --- | --- | --- |
| `cells`, `lengths`, `origins` | preset, or 1 and 0 | One value per axis, in x, y, z order |
| `geometry` | `cartesian` | `cartesian`, `cylindrical`, `annular`, `spherical` |
| `boundaries` | preset and geometry defaults | `{"x_min": "wall", "y_max": {"type": "pressure_outlet", "pressure": 9e4}}`; see [boundary conditions](numerics.md#boundary-conditions) |
| `t_end` | preset, or 1e-4 | End time [s] |
| `cfl` | preset, or 0.4 | In (0, 0.5] |
| `gamma` | preset, or 1.4 | Inert heat-capacity ratio |
| `limiter` | preset, or `VanLeer` | `VanLeer`, `Albada`, `MINBEE`, `Superbee`, `Unos` |
| `flux` | `hllc` | `hllc`, `rusanov` |
| `reactive` | preset, or false | Boolean |
| `kinetic_model` | `arrhenius` | `arrhenius`, `znd` |
| `mixture` | preset, or `h2_o2` | Name from [`mixtures.json`](mixtures.json) |
| `chemistry` | none | Object of [parameters](numerics.md#chemistry) that replace those of the mixture |
| `lambda`, `beta` | preset, or 1 | Uniform initial fractions of a reactive run |
| `adaptive` | false | `true` or an object of [options](numerics.md#adaptive-meshes) |
| `max_steps` | 100000 | Steps before the run is declared stalled |
| `stop_after_steps` | none | Pause after this many steps |
| `workers` | 1 | CPU workers; never changes the results |

`format` (`"TORCH case"`) and `version` (`1`) are optional.

## `outputs`

`checkpoint`, `checkpoint_every`, `series` (prefix), `output_every`, `formats` (`["vtk", "xdmf"]`), `csv`, `vtk`, `xdmf`, `report` (JSON), `figure` (prefix for PNG and SVG), `field`, `slice_axis` (`x`, `y`, `z`) and `slice_index` (zero-based).

`probes` is a list of points in logical coordinates, such as `[[0.2], [0.4]]` in 1D, and `probes_csv` writes their history with one row per step and point.

## `diagnostics`

`riemann` (errors against the exact solution of a 1D Riemann preset), `exit_face` and `ambient_pressure` (thrust through a face).

## Report

`format` is `"TORCH report"`, `version` 1. It contains `implementation`, the `case`, the full `config`, `time`, `steps`, `completed`, `run_id`, `conservation`, `wall_time_s` and, when they apply, `leaves`, `budget_limited`, `riemann_errors`, `exit_thrust`, `detonation`, `probes` and `outputs`.

* `detonation`: [ideal detonation](numerics.md#ideal-detonations) of the initial gas, with `speed`, the initial, burned and shocked states, `half_reaction_length` and `cells_per_half_reaction`.
* `probes`: `points`, `peak_pressure`, `arrival_time` and the `wave_speed` between consecutive points. Waves that never arrive give `null`.
