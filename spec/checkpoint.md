# TORCH checkpoint

An HDF5 file that any implementation can write and continue.

| Dataset | Type | Contents |
| --- | --- | --- |
| `/metadata` | uint8 vector | UTF-8 JSON, at most 1 MB |
| `/state/rho`, `/state/momentum_<axis>`, `/state/energy` | float64 vector | Conservative components, one value per cell |
| `/state/lambda`, `/state/beta` | float64 vector | Fractions of reactive and ZND runs |
| `/mesh/levels`, `/mesh/indices` | int64 vectors | Adaptive leaves only; indices are stored leaf by leaf |
| `/mesh/points`, `/mesh/cells`, `/fields/*` | | Only in XDMF snapshots, which are also valid checkpoints |

`<axis>` is the logical coordinate: `x`, `r`, `theta`, `phi` or `z`. All vectors are flat, so array order in each language does not matter.

## Metadata

`format` `"TORCH checkpoint"`, `units` `"SI"`, `solver_version` `"3.0"`, `geometry`, `run_id`, `time`, `steps`, `initial_integral`, `boundary_integral`, `source_integral`, `current_integral` and

| | Uniform | Adaptive |
| --- | --- | --- |
| `schema_version` | 2 | 3 |
| `layout` | `x-fastest` | `leaf-level-z-y-x`: by level, then z, y, x with x fastest |
| extra keys | | `cell_count`, `regrids`, `mesh_revision`, `budget_limited` |

`config` holds `dimension`, `counts_xyz`, `lengths_xyz`, `origins_xyz`, `geometry`, `face_boundaries` (x_min, x_max, y_min, …), `t_end`, `cfl`, `gamma`, `limiter`, `flux`, `reactive`, `kinetic_model`, `max_steps`, `chemistry` (the mixture name and all its [parameters](numerics.md#chemistry)) if reactive, and `amr` if adaptive. In 1D, per-axis values may be a number instead of a list.

## Readers

* Reject unknown schemas, missing or extra state datasets, wrong types, nonphysical states, invalid trees and a `current_integral` that does not match the state.
* Accept uniform (schema, family) pairs (1, 1.1), (2, 1.2), (2, 1.4) and (2, 3.0), and adaptive families 2.0 and 3.0.
* Convert old configurations: `Open` becomes `outflow` and `Reflective` becomes `wall`. Old Cartesian files without face conditions continue with HLLC and all others with Rusanov. Reactive files without `chemistry` take the `legacy` constants and show a warning.

Writers complete a temporary file and then rename it. Continuing a checkpoint in the same environment repeats the uninterrupted run exactly; another implementation agrees to rounding error.

# Time series

`<prefix>_<step>.h5` / `.vtr` / `.vts` / `.vtu` hold the frames, `<prefix>.pvd` and `<prefix>.xdmf` the collections, and `<prefix>.series.json` the manifest: `schema_version` 1, `run_id`, `formats`, `config` and `frames` (`time`, `step`, `stem`, `fields` and, if adaptive, `cell_count` and `mesh_revision`). A series accepts only its own run and rejects frames earlier than its last one.
