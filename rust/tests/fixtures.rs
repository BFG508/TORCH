//! The reference cases and checkpoints that every implementation
//! reproduces.

use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
use torch_cfd::Simulation;
use torch_cfd::case::Case;
use torch_cfd::detonation::detonation_report;
use torch_cfd::mesh::Key;

const TOLERANCE: f64 = 1e-11;
const CHECKPOINTS: &str = "../fixtures/checkpoints";

#[derive(Deserialize)]
struct Fixture {
    name: String,
    input: Value,
    stages: Vec<Stage>,
    detonation: Option<BTreeMap<String, f64>>,
}

#[derive(Deserialize)]
struct Stage {
    time: f64,
    steps: u64,
    state: Vec<Vec<f64>>,
    fractions: Vec<Vec<f64>>,
    outward_flux: Vec<f64>,
    sources: Vec<f64>,
    leaves: Option<Vec<Vec<i64>>>,
}

fn fixtures() -> Vec<Fixture> {
    serde_json::from_str(&std::fs::read_to_string("../fixtures/cases.json").unwrap()).unwrap()
}

fn largest(values: &[f64]) -> f64 {
    values.iter().fold(0.0, |m, v| m.max(v.abs()))
}

/// Advance to a stage and return the largest relative difference.
fn compare(session: &mut Simulation, stage: &Stage) -> f64 {
    while session.steps < stage.steps {
        session.step().unwrap();
    }
    let c = &session.config;
    let leaf = |k: &Key| {
        let index = k.index[..c.dimension].iter().copied();
        std::iter::once(k.level as i64).chain(index).collect::<Vec<_>>()
    };
    let leaves = session.tree().map(|t| t.mesh.keys.iter().map(leaf).collect::<Vec<_>>());
    assert!(leaves == stage.leaves, "different leaves");
    assert_eq!(session.state.q.len(), stage.fractions.len());
    // Momenta at rest hold only roundoff: compare them with rho*c.
    let momentum = (largest(&stage.state[0]) * largest(&stage.state[c.dimension + 1])).sqrt();
    let scale = |v: usize, b: &[f64]| if (1..=c.dimension).contains(&v) { momentum } else { largest(b) };
    let mut worst = (session.time - stage.time).abs() / stage.time;
    let fields = session.state.u.iter().chain(&session.state.q);
    for (v, (a, b)) in fields.zip(stage.state.iter().chain(&stage.fractions)).enumerate() {
        assert_eq!(a.len(), b.len());
        let error = a.iter().zip(b).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        worst = worst.max(error / scale(v, b));
    }
    for v in 0..stage.outward_flux.len() {
        let scale = session.initial_integral[v].abs().max(stage.outward_flux[v].abs()).max(1.0);
        worst = worst.max((session.boundary_integral[v] - stage.outward_flux[v]).abs() / scale);
        worst = worst.max((session.source_integral[v] - stage.sources[v]).abs() / scale);
    }
    println!("{worst:.1e}");
    worst
}

#[test]
fn cases_reproduce_every_stage() {
    let fixtures = fixtures();
    assert_eq!(fixtures.len(), 42);
    for fixture in fixtures {
        let mut session = Case::parse(&fixture.input.to_string()).unwrap().build().unwrap();
        let report = detonation_report(&session).map(|r| serde_json::to_value(r).unwrap());
        assert_eq!(report.is_some(), fixture.detonation.is_some(), "{}", fixture.name);
        for (key, value) in fixture.detonation.iter().flatten() {
            let error = (report.as_ref().unwrap()[key].as_f64().unwrap() / value - 1.0).abs();
            assert!(error < TOLERANCE, "{} {key}: {error:e}", fixture.name);
        }
        for stage in &fixture.stages {
            let error = compare(&mut session, stage);
            assert!(error < TOLERANCE, "{}: {error:e}", fixture.name);
        }
    }
}

#[test]
fn checkpoints_of_every_implementation_continue() {
    let fixtures = fixtures();
    let mut count = 0;
    for entry in std::fs::read_dir(CHECKPOINTS).unwrap() {
        let path = entry.unwrap().path();
        let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
        let (_, name) = stem.split_once('_').unwrap();
        let fixture = fixtures.iter().find(|f| f.name == name).unwrap();
        let mut session = Simulation::load(&path).unwrap();
        for stage in &fixture.stages {
            let error = compare(&mut session, stage);
            assert!(error < TOLERANCE, "{stem}: {error:e}");
        }
        count += 1;
    }
    assert_eq!(count, 9);
}

/// Regenerates the checkpoints of this implementation.
#[test]
#[ignore = "writes reference data"]
fn write_checkpoints() {
    for fixture in fixtures().iter().filter(|f| f.stages.len() == 2) {
        let mut session = Case::parse(&fixture.input.to_string()).unwrap().build().unwrap();
        compare(&mut session, &fixture.stages[0]);
        session.save(format!("{CHECKPOINTS}/rust_{}.h5", fixture.name)).unwrap();
    }
}
