//! TORCH command line.

use clap::{Args, CommandFactory, FromArgMatches, Parser, Subcommand};
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use torch_cfd::analysis::convergence_study;
use torch_cfd::case::Case;
use torch_cfd::chemistry::mixtures;
use torch_cfd::config::Amr;
use torch_cfd::error::{Result, invalid};
use torch_cfd::physics::{Flux, Kinetics, Limiter};
use torch_cfd::presets::{Template, TemplateName, presets};
use torch_cfd::view::short;
use torch_cfd::{Geometry, benchmark, output, verify};

/// TORCH finite-volume Euler solver: 1D, 2D and 3D, HLLC and Rusanov
/// fluxes, Arrhenius and ZND chemistry, adaptive meshes.
///
/// Runs a preset, a template, a checkpoint or a case file. Command-line
/// values override the matching entries of --case.
#[derive(Parser)]
#[command(version, args_conflicts_with_subcommands = true, arg_required_else_help = true)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
    #[command(flatten)]
    run: Run,
}

#[derive(Subcommand)]
enum Command {
    /// Open the desktop, optionally with a checkpoint or .series.json.
    #[cfg(feature = "gui")]
    Gui { file: Option<PathBuf> },
    /// Run the analytic mesh studies and save a JSON report.
    Verify {
        /// Two smaller meshes per case.
        #[arg(long)]
        quick: bool,
        #[arg(long, default_value = "out/verification-rust.json")]
        out: PathBuf,
    },
    /// Time the reference problems and save a JSON report.
    Benchmark {
        #[arg(long)]
        quick: bool,
        #[arg(long, num_args = 1.., default_value = "1")]
        workers: Vec<usize>,
        #[arg(long, default_value_t = 5)]
        steps: usize,
        #[arg(long, default_value_t = 3)]
        repeats: usize,
        #[arg(long, default_value = "out/benchmark-rust.json")]
        out: PathBuf,
    },
}

#[derive(Args)]
struct Run {
    /// JSON case file (spec/case.md)
    #[arg(long, help_heading = "Initial data")]
    case: Option<PathBuf>,
    #[arg(long, help_heading = "Initial data", value_parser = preset_names())]
    preset: Option<String>,
    /// uniform, radial_blast or rotating_equilibrium
    #[arg(long, help_heading = "Initial data")]
    template: Option<TemplateName>,
    /// Checkpoint to continue
    #[arg(long, help_heading = "Initial data")]
    restart: Option<String>,
    /// Template density
    #[arg(long, help_heading = "Initial data")]
    density: Option<f64>,
    /// Template pressure
    #[arg(long, help_heading = "Initial data")]
    pressure: Option<f64>,
    /// Template velocities
    #[arg(long, num_args = 1.., allow_negative_numbers = true, help_heading = "Initial data")]
    velocity: Option<Vec<f64>>,
    /// Template rotation rate [rad/s]
    #[arg(long, allow_negative_numbers = true, help_heading = "Initial data")]
    rotation: Option<f64>,

    #[arg(long, num_args = 1.., help_heading = "Mesh and boundaries")]
    cells: Option<Vec<usize>>,
    #[arg(long, num_args = 1.., help_heading = "Mesh and boundaries")]
    lengths: Option<Vec<f64>>,
    #[arg(long, num_args = 1.., allow_negative_numbers = true, help_heading = "Mesh and boundaries")]
    origins: Option<Vec<f64>>,
    /// cartesian, cylindrical, annular or spherical
    #[arg(long, help_heading = "Mesh and boundaries")]
    geometry: Option<Geometry>,
    /// Condition of one face, e.g. x_min=wall, or a JSON object
    #[arg(long, value_name = "FACE=TYPE", value_parser = face, help_heading = "Mesh and boundaries")]
    boundary: Vec<(String, Value)>,

    #[arg(long, help_heading = "Physics and numerics")]
    t_end: Option<f64>,
    #[arg(long, help_heading = "Physics and numerics")]
    cfl: Option<f64>,
    #[arg(long, help_heading = "Physics and numerics")]
    gamma: Option<f64>,
    /// VanLeer, Albada, MINBEE, Superbee or Unos
    #[arg(long, help_heading = "Physics and numerics")]
    limiter: Option<Limiter>,
    /// hllc or rusanov
    #[arg(long, help_heading = "Physics and numerics")]
    flux: Option<Flux>,
    #[arg(long, help_heading = "Physics and numerics", overrides_with = "no_reactive")]
    reactive: bool,
    #[arg(long, help_heading = "Physics and numerics", overrides_with = "reactive")]
    no_reactive: bool,
    /// arrhenius or znd
    #[arg(long, help_heading = "Physics and numerics")]
    kinetic_model: Option<Kinetics>,
    /// Catalog name of the reacting gas
    #[arg(long, value_parser = mixture_names(), help_heading = "Physics and numerics")]
    mixture: Option<String>,
    /// Mixture parameters to change, e.g. '{"heat_release": 1e7}'
    #[arg(long, value_name = "JSON", value_parser = parameters, help_heading = "Physics and numerics")]
    chemistry: Option<Map<String, Value>>,
    #[arg(long, help_heading = "Physics and numerics")]
    lambda: Option<f64>,
    #[arg(long, help_heading = "Physics and numerics")]
    beta: Option<f64>,
    #[arg(long, help_heading = "Physics and numerics")]
    max_steps: Option<u64>,
    /// CPU workers; never changes the results
    #[arg(long, help_heading = "Physics and numerics")]
    workers: Option<usize>,

    #[arg(long, help_heading = "Adaptive mesh")]
    adaptive: bool,
    #[arg(long, help_heading = "Adaptive mesh")]
    amr_max_level: Option<u32>,
    #[arg(long, help_heading = "Adaptive mesh")]
    amr_min_level: Option<u32>,
    #[arg(long, help_heading = "Adaptive mesh")]
    amr_refine_threshold: Option<f64>,
    #[arg(long, help_heading = "Adaptive mesh")]
    amr_coarsen_threshold: Option<f64>,
    #[arg(long, help_heading = "Adaptive mesh")]
    amr_regrid_every: Option<u64>,
    #[arg(long, help_heading = "Adaptive mesh")]
    amr_max_cells: Option<usize>,
    #[arg(long, help_heading = "Adaptive mesh")]
    amr_order: Option<u32>,

    /// Pause after this many steps
    #[arg(long, help_heading = "Run control and outputs")]
    stop_after_steps: Option<u64>,
    #[arg(long, help_heading = "Run control and outputs")]
    checkpoint: Option<String>,
    #[arg(long, help_heading = "Run control and outputs")]
    checkpoint_every: Option<u64>,
    /// Prefix of a time series
    #[arg(long, help_heading = "Run control and outputs")]
    series: Option<String>,
    #[arg(long, help_heading = "Run control and outputs")]
    output_every: Option<u64>,
    #[arg(long, num_args = 1.., value_parser = ["vtk", "xdmf"], help_heading = "Run control and outputs")]
    formats: Option<Vec<String>>,
    #[arg(long, help_heading = "Run control and outputs")]
    csv: Option<String>,
    /// JSON report
    #[arg(long, help_heading = "Run control and outputs")]
    report: Option<String>,
    #[arg(long, help_heading = "Run control and outputs")]
    vtk: Option<String>,
    #[arg(long, help_heading = "Run control and outputs")]
    xdmf: Option<String>,
    /// Prefix of a PNG and SVG figure
    #[arg(long, help_heading = "Run control and outputs")]
    figure: Option<String>,
    #[arg(long, help_heading = "Run control and outputs")]
    field: Option<String>,
    #[arg(long, value_parser = ["x", "y", "z"], help_heading = "Run control and outputs")]
    slice_axis: Option<String>,
    #[arg(long, help_heading = "Run control and outputs")]
    slice_index: Option<usize>,
    /// Coordinates of a pressure probe; repeat for more points
    #[arg(long, num_args = 1.., value_name = "X", allow_negative_numbers = true, help_heading = "Run control and outputs")]
    probe: Option<Vec<f64>>,
    /// The values of `probe` grouped by point
    #[arg(skip)]
    probes: Option<Vec<Vec<f64>>>,
    /// Time histories of the probes
    #[arg(long, help_heading = "Run control and outputs")]
    probes_csv: Option<String>,

    /// Compare a 1D Riemann preset with its exact solution
    #[arg(long, help_heading = "Diagnostics")]
    riemann: bool,
    /// Face of the thrust diagnostic
    #[arg(long, help_heading = "Diagnostics")]
    exit_face: Option<String>,
    #[arg(long, help_heading = "Diagnostics")]
    ambient_pressure: Option<f64>,
    /// Convergence study of a 1D Riemann preset on these meshes
    #[arg(long, num_args = 1.., value_name = "CELLS", help_heading = "Diagnostics")]
    study: Option<Vec<usize>>,
}

fn preset_names() -> Vec<&'static str> {
    presets().iter().map(|p| p.id.as_str()).collect()
}

fn mixture_names() -> Vec<&'static str> {
    mixtures().iter().map(|m| m.id.as_str()).collect()
}

fn parameters(text: &str) -> std::result::Result<Map<String, Value>, String> {
    serde_json::from_str(text).map_err(|e| e.to_string())
}

fn face(text: &str) -> std::result::Result<(String, Value), String> {
    let (face, value) = text.split_once('=').ok_or("Use FACE=TYPE, e.g. x_min=wall")?;
    Ok((face.into(), serde_json::from_str(value).unwrap_or(value.into())))
}

/// Replace a setting only when the command line gives it.
fn set<T>(target: &mut Option<T>, value: Option<T>) {
    if value.is_some() {
        *target = value;
    }
}

impl Run {
    fn into_case(self) -> Result<Case> {
        let mut case = self.case.as_ref().map(Case::load).transpose()?.unwrap_or_default();
        if self.preset.is_some() || self.template.is_some() || self.restart.is_some() {
            (case.preset, case.restart) = (self.preset, self.restart);
            case.template = self.template.map(Template::new);
        }
        if let Some(template) = &mut case.template {
            template.density = self.density.unwrap_or(template.density);
            template.pressure = self.pressure.unwrap_or(template.pressure);
            template.rotation = self.rotation.unwrap_or(template.rotation);
            set(&mut template.velocities, self.velocity);
        }
        set(&mut case.cells, self.cells);
        set(&mut case.lengths, self.lengths);
        set(&mut case.origins, self.origins);
        set(&mut case.geometry, self.geometry);
        set(&mut case.t_end, self.t_end);
        set(&mut case.cfl, self.cfl);
        set(&mut case.gamma, self.gamma);
        set(&mut case.limiter, self.limiter);
        set(&mut case.flux, self.flux);
        set(&mut case.reactive, (self.reactive || self.no_reactive).then_some(self.reactive));
        set(&mut case.kinetic_model, self.kinetic_model);
        set(&mut case.mixture, self.mixture);
        set(&mut case.chemistry, self.chemistry);
        set(&mut case.lambda, self.lambda);
        set(&mut case.beta, self.beta);
        set(&mut case.max_steps, self.max_steps);
        set(&mut case.workers, self.workers);
        set(&mut case.stop_after_steps, self.stop_after_steps);
        if !self.boundary.is_empty() {
            let faces = case.boundaries.get_or_insert(Value::Object(Default::default()));
            let Some(faces) = faces.as_object_mut() else {
                return invalid("--boundary needs a case whose boundaries are an object");
            };
            faces.extend(self.boundary);
        }

        let mut amr = case.adaptive.clone().unwrap_or_default();
        amr.max_level = self.amr_max_level.unwrap_or(amr.max_level);
        amr.min_level = self.amr_min_level.unwrap_or(amr.min_level);
        amr.refine_threshold = self.amr_refine_threshold.unwrap_or(amr.refine_threshold);
        amr.coarsen_threshold = self.amr_coarsen_threshold.unwrap_or(amr.coarsen_threshold);
        amr.regrid_every = self.amr_regrid_every.unwrap_or(amr.regrid_every);
        amr.max_cells = self.amr_max_cells.unwrap_or(amr.max_cells);
        amr.order = self.amr_order.unwrap_or(amr.order);
        if self.adaptive || case.adaptive.is_some() {
            case.adaptive = Some(amr);
        } else if amr != Amr::default() {
            return invalid("--amr-* options require --adaptive");
        }

        let outputs = &mut case.outputs;
        set(&mut outputs.checkpoint, self.checkpoint);
        set(&mut outputs.checkpoint_every, self.checkpoint_every);
        set(&mut outputs.series, self.series);
        set(&mut outputs.output_every, self.output_every);
        set(&mut outputs.formats, self.formats);
        set(&mut outputs.csv, self.csv);
        set(&mut outputs.report, self.report);
        set(&mut outputs.vtk, self.vtk);
        set(&mut outputs.xdmf, self.xdmf);
        set(&mut outputs.figure, self.figure);
        set(&mut outputs.field, self.field);
        set(&mut outputs.slice_axis, self.slice_axis);
        set(&mut outputs.slice_index, self.slice_index);
        set(&mut outputs.probes, self.probes);
        set(&mut outputs.probes_csv, self.probes_csv);
        let diagnostics = &mut case.diagnostics;
        diagnostics.riemann |= self.riemann;
        set(&mut diagnostics.exit_face, self.exit_face);
        set(&mut diagnostics.ambient_pressure, self.ambient_pressure);
        case.validate()?;
        Ok(case)
    }
}

fn save_json(path: &Path, value: &impl serde::Serialize) -> Result<()> {
    let text = serde_json::to_string_pretty(value)? + "\n";
    output::atomic(path, |temporary| Ok(std::fs::write(temporary, text)?))
}

fn run(mut options: Run) -> Result<()> {
    if let Some(cells) = options.study.take() {
        let case = options.into_case()?;
        let study = convergence_study(&case, &cells)?;
        if let Some(path) = &case.outputs.report {
            save_json(Path::new(path), &study)?;
        }
        println!("{}", serde_json::to_string_pretty(&study)?);
        return Ok(());
    }
    let (session, report) = options.into_case()?.run(|_| {})?;
    let residual = session.balance_residual().iter().fold(0.0f64, |m, r| m.max(r.abs()));
    println!(
        "t={} s, steps={}, completed={}, max balance residual={residual:.3e}",
        short(session.time),
        session.steps,
        session.completed()
    );
    if let Some(error) = report["riemann_errors"]["density"]["l1"].as_f64() {
        println!("density L1 error vs exact Riemann: {error:.6e}");
    }
    if let Some(value) = report["exit_thrust"]["value"].as_f64() {
        println!("exit thrust: {}", short(value));
    }
    if let Some(ideal) = report.get("detonation") {
        let value = |key: &str| ideal[key].as_f64().unwrap_or(f64::NAN);
        let cells = value("cells_per_half_reaction");
        println!(
            "ideal detonation: speed={}, pressure={}, half-reaction length={} ({} cells)",
            short(value("speed")),
            short(value("pressure")),
            short(value("half_reaction_length")),
            short(cells)
        );
        if cells < 4.99 {
            eprintln!(
                "torch-rs: warning: the mesh does not resolve the reaction zone; use at least 5 cells per \
                 half-reaction length"
            );
        }
    }
    for speed in report["probes"]["wave_speed"].as_array().into_iter().flatten() {
        println!("wave speed between probes: {}", speed.as_f64().map_or("no arrival".into(), short));
    }
    for (kind, path) in report["outputs"].as_object().into_iter().flatten() {
        println!("{kind}: {}", path.as_str().unwrap_or_default());
    }
    Ok(())
}

fn verification(quick: bool, out: &Path) -> Result<ExitCode> {
    let report = verify::report(quick)?;
    save_json(out, &report)?;
    for check in &report.checks {
        let order = |o: &Option<f64>| o.map_or("roundoff".into(), |o| format!("{o:.2}"));
        let orders: Vec<String> = check.observed_density_orders.iter().map(order).collect();
        println!(
            "{} {} {}D {}: density orders {}",
            if check.passed { "PASS" } else { "FAIL" },
            check.flux,
            check.dimension,
            check.case,
            orders.join(", ")
        );
    }
    println!("Report: {}", out.display());
    Ok(if report.passed { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}

fn timings(quick: bool, workers: &[usize], steps: usize, repeats: usize, out: &Path) -> Result<()> {
    let report = benchmark::report(quick, workers, steps, repeats)?;
    save_json(out, &report)?;
    for row in &report.results {
        println!(
            "{}D {:<11} reactive={} adaptive={} workers={} cells={:>7}: {:8.3} ms/step",
            row.dimension,
            row.geometry.name(),
            row.reactive as u8,
            row.adaptive as u8,
            row.workers,
            row.cells,
            1e3 * row.seconds_per_step
        );
    }
    println!("Report: {}", out.display());
    Ok(())
}

fn main() -> ExitCode {
    Cli::command().debug_assert();
    let matches = Cli::command().get_matches();
    let mut cli = Cli::from_arg_matches(&matches).unwrap_or_else(|error| error.exit());
    if let Some(points) = matches.get_occurrences::<f64>("probe") {
        cli.run.probes = Some(points.map(|point| point.copied().collect()).collect());
    }
    let result = match cli.command {
        #[cfg(feature = "gui")]
        Some(Command::Gui { file }) => torch_cfd::gui::launch(file).map(|()| ExitCode::SUCCESS),
        Some(Command::Verify { quick, out }) => verification(quick, &out),
        Some(Command::Benchmark { quick, workers, steps, repeats, out }) => {
            timings(quick, &workers, steps, repeats, &out).map(|()| ExitCode::SUCCESS)
        }
        None => run(cli.run).map(|()| ExitCode::SUCCESS),
    };
    result.unwrap_or_else(|error| {
        eprintln!("torch-rs: error: {error}");
        ExitCode::from(2)
    })
}
