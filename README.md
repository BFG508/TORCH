<p><img src=".github/assets/social-preview.png" alt="TORCH, Transient Omni-dimensional Reactive Computational Hydrodynamics: reactive gas dynamics in 1D, 2D and 3D" width="100%"></p>

# TORCH

**T**ransient **O**mni-dimensional **R**eactive **C**omputational **H**ydrodynamics

TORCH simulates shocks, explosions and detonations. It solves the compressible Euler equations with reduced chemistry of premixed gases in 1D, 2D and 3D, on Cartesian, cylindrical, annular and spherical grids.

There are three independent implementations, in Python, MATLAB and Rust. They have the same features, run the same case files and read each other's checkpoints. Each has its own native desktop.

| | |
|:---:|:---:|
| ![The Python desktop with the pressure of a detonation that travels around a 2D chamber](brand/screenshots/python-2d.png) | ![The MATLAB desktop with the pressure of a 2D Riemann problem on 200 by 200 cells](brand/screenshots/matlab-2d.png) |
| ![The Rust desktop with the pressure of a 2D Riemann problem on an adaptive mesh](brand/screenshots/rust-2d.png) | ![The Rust desktop with a slice of a 3D explosion and its centerline](brand/screenshots/rust-3d.png) |
| ![The Python desktop with a Sod shock tube drawn over the exact solution](brand/screenshots/python-1d.png) | ![The MATLAB desktop with a slice of a blast in a 3D annular chamber](brand/screenshots/matlab-3d.png) |

## What it does

| Area | Details |
|:---|:---|
| Flow | Finite volumes, MUSCL reconstruction with five limiters, HLLC or Rusanov fluxes, SSPRK2 time stepping. Conservative to roundoff |
| Chemistry | One-step Arrhenius or two-step ZND kinetics with pressure dependence. Hydrogen, methane and ethylene mixtures with their sources, or your own parameters |
| Detonations | Chapman-Jouguet and ZND solutions, pressure probes with wave speeds, and a check that the mesh resolves the reaction zone |
| Geometries | Cartesian, cylindrical, annular and spherical, with exact cell volumes and face areas |
| Boundaries | Outflow, slip wall, periodic, prescribed inflow, pressure outlet and reservoir inlet that can close against higher pressure, chosen per face |
| Adaptive meshes | Balanced trees with conservative refinement and coarsening on every geometry |
| Cases | 17 presets, including shock tubes, explosions and detonations, three templates and portable JSON case files |
| Output | Exact HDF5 restarts, CSV, VTK, XDMF, time series, PNG and SVG figures, JSON reports |
| Desktop | Set up, run, pause, inspect slices, replay and export, in Tk for Python, `uifigure` for MATLAB and egui for Rust |

## Quick start

### Python (3.10 or newer)

```bash
pip install .                    # adds torch-cfd and torch-cfd-gui
python python/torchGui.py        # desktop
python python/torchCli.py --preset sod_standard --riemann --figure out/sod --report out/sod.json
```

```python
from cfdSolver import Simulation

sim = Simulation.preset("explosion_2d", [80, 80], flux="hllc")
sim.run(checkpoint="out/explosion.h5")
print(sim.time, sim.balance_residual)
```

### MATLAB (R2024a)

```matlab
addpath('matlab'); setupTorch;
torchGui                         % desktop

s = torchPresetSession('explosion_2d', [80, 80], 'flux', 'hllc');
s = torchRunSession(s, 'checkpoint', 'out/explosion.h5');
disp(torchBalanceResidual(s))
```

### Rust (1.89 or newer)

```bash
cd rust
cargo run --release -- gui       # desktop
cargo run --release -- --preset sod_standard --riemann --figure out/sod --report out/sod.json
```

```rust
use torch_cfd::{case::Case, session::RunOptions};

let case = Case::parse(r#"{"preset": "explosion_2d", "cells": [80, 80], "flux": "hllc"}"#)?;
let mut sim = case.build()?;
sim.run(&RunOptions::default(), |_| {})?;
sim.save("out/explosion.h5")?;
println!("{} {:?}", sim.time, sim.balance_residual());
```

### The same case in all three

```json
{"preset": "detonation_tube_1d", "flux": "hllc",
 "outputs": {"report": "out/tube.json", "figure": "out/tube", "probes": [[30], [50]]}}
```

```bash
python python/torchCli.py --case case.json
```

```matlab
torchRun('case.json')
```

```bash
cargo run --release --manifest-path rust/Cargo.toml -- --case case.json
```

## Usage notes

* Primitive arrays are `[rho, u_1 … u_d, p]` with the spatial axes reversed: `[4, ny, nx]` in 2D. Rust takes one flat vector per component, with x varying fastest. Cells, lengths and origins are in x, y, z order.
* `boundaries` takes one type per axis, or a dictionary or struct of faces (`x_min`, `x_max`, `y_min`, …) that overrides the defaults.
* `python python/torchCli.py --help`, `torch-rs --help` and MATLAB's `help <function>` list every option. The [function table](#functions-in-each-language) lists the equivalent functions of the three languages.
* Slice indices count from one in MATLAB functions and from zero in Python, Rust and case files.
* In the desktops, exports use the displayed frame, while the restart file and Resume use the latest state. Press New to edit the mesh or physics after a run.
* `workers` never changes the results. Rust threads speed up 2D and 3D meshes, Python threads rarely help, and MATLAB pools need large meshes. Measure your case with the benchmark first.

## How it works

1. A case sets the grid, the initial state, the boundaries and the chemistry. It comes from a preset, a template, a JSON file or your own arrays.
2. Each step reconstructs the state at the cell faces, solves a Riemann problem on each one and updates every cell with the same face fluxes, so what leaves one cell enters its neighbor.
3. With chemistry, half a reaction step runs before the flow and half after it.
4. Adaptive meshes refine where the solution changes. A coarse face next to finer cells is split to match them, so the balance stays exact.
5. TORCH tracks what crosses the boundaries and reports the mass, momentum and energy balance of every run.

[spec/](spec/) has the full [numerics](spec/numerics.md), the [case](spec/case.md) and [checkpoint](spec/checkpoint.md) formats, and the [preset](spec/presets.json) and [mixture](spec/mixtures.json) catalogs. It is only a reference: each language ships its own copy of the catalogs, and its tests compare them.

## Functions in each language

<details>
<summary>Show the table</summary>

| Feature | Python | MATLAB | Rust |
| --- | --- | --- | --- |
| Start a run | `Simulation` | `torchCreateSession` | `Simulation::new` |
| Catalog case | `Simulation.preset` | `torchPresetSession` | `Case` with `preset` |
| Templates | `template_primitive` | `torchTemplatePrimitive` | `Template` |
| Advance | `run`, `step` | `torchRunSession` | `run`, `step` |
| Adaptive mesh | `to_adaptive`, `regrid` | `torchAdaptiveSession`, `torchAdaptiveRegrid` | `to_adaptive`, `regrid` |
| Checkpoint | `save`, `load` | `torchWriteCheckpoint`, `torchReadCheckpoint` | `save`, `load` |
| Time series | `output_prefix`, `TemporalWriter` | `output_prefix`, `torchWriteSeries` | `RunOptions`, `SeriesWriter` |
| Exports | `export_session`, `save_figure` | `torchExportSession`, `torchSaveFigure` | `output::export`, `figure::export` |
| Case file | `torchCli.py --case`, `run_case` | `torchRun` | `torch-rs --case`, `Case::run` |
| Balances | `balance_residual`, `conservation_report` | `torchBalanceResidual`, `torchConservationReport` | `balance_residual`, `conservation_report` |
| Mixtures | `make_chemistry`, `mixture_names` | `torchChemistry`, `torchMixture` | `Chemistry::new`, `mixtures` |
| Ideal detonation | `chapman_jouguet`, `znd_profile`, `detonation_report` | `torchChapmanJouguet`, `torchZndProfile`, `torchDetonationReport` | `chapman_jouguet`, `znd_profile`, `detonation_report` |
| Probes | `Probes` | `torchProbes` | `Probes` |
| Exit thrust | `exit_thrust` | `torchExitThrust` | `exit_thrust` |
| Exact Riemann | `exact_riemann`, `riemann_errors` | `torchExactRiemann`, `torchRiemannErrors` | `ExactRiemann`, `riemann_errors` |
| Convergence | `convergence_study` | `torchConvergenceStudy` | `convergence_study` |
| Analytic studies | `torchVerify.py` | `torchVerify` | `torch-rs verify` |
| Benchmark | `torchBenchmark.py` | `torchBenchmark` | `torch-rs benchmark` |
| Desktop | `torchGui.py` (Tk) | `torchGui` (`uifigure`) | `torch-rs gui` (egui) |
| Workers | threads | Parallel Computing Toolbox pool | threads (Rayon) |

Python and Rust also have a command line with the same options. MATLAB runs the same cases with `torchRun`.

</details>

## Accuracy and limits

Each mixture reproduces the detonation speed, pressure and temperature of chemical equilibrium at 1 atm and 298 K. In the analytic study, a resolved detonation travels within 0.1 % of its theoretical speed. Use `znd` kinetics when the length of the reaction zone matters. The chemistry has one or two reactions, and the flow has no viscosity, turbulence or heat losses. Predictions for a specific engine need their own data and validation. See [the accuracy limits](spec/numerics.md#accuracy-and-limits).

## Compatibility

| | Python | MATLAB | Rust |
|:---|:---|:---|:---|
| Version | 3.10 or newer | R2024a | 1.89 or newer |
| Needs | NumPy, h5py and Matplotlib | Nothing else. Parallel Computing Toolbox for `workers` | Nothing else. `--no-default-features` builds without the desktop |
| GNU Octave | | Everything except the desktop, HDF5 files and worker pools | |
| Older files | Checkpoints from v1.1 onwards, with their original flux and chemistry constants | The same | The same |

## Tests and benchmarks

| | Python | MATLAB | Rust, in `rust/` |
| --- | --- | --- | --- |
| Setup | `pip install -e ".[test]"` | | |
| Tests | `python -m unittest discover -s python/tests` | `addpath('matlab/tests'); runTests` | `cargo test` |
| Analytic studies | `python python/torchVerify.py --quick` | `torchVerify('quick', true)` | `cargo run --release -- verify --quick` |
| Benchmark | `python python/torchBenchmark.py --quick` | `torchBenchmark('quick', true)` | `cargo run --release -- benchmark --quick` |

Each language is tested on its own. All must reproduce the results in [fixtures/](fixtures/) and continue each other's checkpoints. The analytic studies check the convergence order on an isentropic vortex, acoustic waves, a Mach 2 shock, a wave crossing a refinement interface and a steady detonation.

## Project layout

| Path | Contents |
|:---|:---|
| `python/` | The `cfdSolver` package, the desktop, the command line and tests |
| `matlab/` | The MATLAB functions by topic, the desktop and tests |
| `rust/` | The `torch-cfd` library, and the `torch-rs` program with the command line and desktop |
| `spec/` | Numerics and file formats that every implementation follows |
| `fixtures/` | Reference results and old checkpoints that each language tests against, and the mixture calibration tool |
| `references/` | The thesis that the project builds on |
| `brand/` | Logo, design proposals and screenshots |

## Acknowledgments

TORCH follows the numerical formulation that Paul Augustus Aliaga Brown presented in the Bachelor's thesis [*Desarrollo de herramienta de simulación de una cámara de detonación rotativa*](https://hdl.handle.net/10115/382337), at Universidad Rey Juan Carlos. The repository includes a [copy](<references/Desarrollo de herramienta de simulación de una cámara de detonación rotativa.pdf>) under its [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. The MATLAB implementation started from that work. The 2D and 3D solvers and the Python and Rust implementations came later.

See also [RDE Simulator](https://uk.mathworks.com/matlabcentral/fileexchange/183636-rde-simulator) on MATLAB Central File Exchange.

## License

[BSD 2-Clause](LICENSE).
