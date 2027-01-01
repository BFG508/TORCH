# Specification

Every TORCH implementation follows these documents and works without the others. This folder is a reference: no implementation reads it at run time.

* [case.md](case.md): portable case and report files
* [checkpoint.md](checkpoint.md): restart files and time series
* [presets.json](presets.json): benchmark catalog. Each implementation ships an identical copy, which its tests compare with this one.
* [Numerics](numerics.md): equations, kernels, geometries and boundaries

## Feature table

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
| Exit thrust | `exit_thrust` | `torchExitThrust` | `exit_thrust` |
| Exact Riemann | `exact_riemann`, `riemann_errors` | `torchExactRiemann`, `torchRiemannErrors` | `ExactRiemann`, `riemann_errors` |
| Convergence | `convergence_study` | `torchConvergenceStudy` | `convergence_study` |
| Analytic studies | `torchVerify.py` | `torchVerify` | `torch-rs verify` |
| Benchmark | `torchBenchmark.py` | `torchBenchmark` | `torch-rs benchmark` |
| Desktop | `torchGui.py` (Tk) | `torchGui` (`uifigure`) | `torch-rs gui` (egui) |
| Workers | threads | Parallel Computing Toolbox pool | threads (Rayon) |

Python and Rust also have a command line with the same options. MATLAB runs the same cases with `torchRun`.
