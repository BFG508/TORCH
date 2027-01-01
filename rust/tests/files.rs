//! Checkpoints, series and exported files.

use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use torch_cfd::case::Case;
use torch_cfd::output;
use torch_cfd::session::RunOptions;
use torch_cfd::{Boundary, Simulation, physics::Flux};

/// A folder that disappears with the test.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("torch-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn case(value: Value) -> Case {
    Case::parse(&value.to_string()).unwrap()
}

fn fixture(name: &str) -> PathBuf {
    Path::new("../fixtures").join(name)
}

fn steps(session: &mut Simulation, count: usize) {
    (0..count).for_each(|_| session.step().unwrap());
}

fn difference(a: &Simulation, b: &Simulation) -> f64 {
    let fields = |s: &Simulation| s.state.u.iter().chain(&s.state.q).cloned().collect::<Vec<_>>();
    let largest = |v: &[f64]| v.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let (d, u) = (b.config.dimension, &b.state.u);
    // Momenta at rest hold only roundoff: compare them with rho*c.
    let momentum = (largest(&u[0]) * largest(&u[d + 1])).sqrt();
    let mut worst = (a.time - b.time).abs() / b.time.max(1e-300);
    for (v, (a, b)) in fields(a).iter().zip(&fields(b)).enumerate() {
        assert_eq!(a.len(), b.len());
        let scale = if (1..=d).contains(&v) { momentum } else { largest(b) };
        worst = a.iter().zip(b).fold(worst, |m, (a, b)| m.max((a - b).abs() / scale));
    }
    worst
}

#[test]
fn continues_legacy_files() {
    let load = |name: &str| Simulation::load(fixture(&format!("legacy/{name}.h5"))).unwrap();
    for name in ["v2.0_adaptive_2d", "v2.0_annular_2d"] {
        let mut session = load(name);
        assert_eq!(session.config.flux, Flux::Rusanov);
        steps(&mut session, 3);
        let error = difference(&session, &load(&format!("{name}_plus3")));
        assert!(error < 1e-11, "{name}: {error:e}");
    }
    assert_eq!(load("v1.1_sod_1d").config.flux, Flux::Hllc);
    let old = load("v1.1_rde_2d");
    assert_eq!(old.config.face_boundaries[0].kind, Boundary::Periodic);
    for name in
        ["v1.1_sod_1d", "v1.1_rde_2d", "v1.2_rde_2d", "v1.2_spherical_3d", "v1.4_rde_2d", "v2.0_rde_2d_znd"]
    {
        let mut session = load(name);
        session.extend(1.0).unwrap();
        session.step().unwrap();
        let residual = session.balance_residual();
        assert!(residual[0].abs() < 1e-10 * session.initial_integral[0], "{name}");
    }
}

#[test]
fn restart_repeats_the_uninterrupted_run() {
    let folder = Folder::new("restart");
    let adaptive = json!({"preset": "rde_chamber_2d", "cells": [12, 12], "adaptive": true,
        "kinetic_model": "znd", "beta": 0.5});
    let uniform = json!({"template": {"name": "radial_blast"}, "geometry": "spherical",
        "cells": [16], "t_end": 1e-3});
    for (i, input) in [adaptive, uniform].into_iter().enumerate() {
        let mut whole = case(input).build().unwrap();
        steps(&mut whole, 4);
        let path = folder.join(&format!("{i}.h5"));
        whole.save(&path).unwrap();
        let mut restarted = Simulation::load(&path).unwrap();
        assert_eq!(restarted.config, whole.config);
        steps(&mut whole, 4);
        steps(&mut restarted, 4);
        assert_eq!(restarted.state, whole.state);
        assert_eq!(restarted.time, whole.time);
        assert_eq!(restarted.boundary_integral, whole.boundary_integral);
        assert_eq!(restarted.run_id, whole.run_id);
    }
}

#[test]
fn rejects_damaged_checkpoints() {
    let folder = Folder::new("damaged");
    let path = folder.join("run.h5");
    let session = case(json!({"preset": "sod_standard", "cells": [64]})).build().unwrap();
    session.save(&path).unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    // Flip one bit inside the stored density.
    let one = 1.0f64.to_le_bytes();
    let at = bytes.windows(16).position(|w| w[..8] == one && w[8..] == one).unwrap();
    bytes[at + 2] ^= 1;
    std::fs::write(&path, &bytes).unwrap();
    assert!(Simulation::load(&path).is_err());
    std::fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
    assert!(Simulation::load(&path).is_err());
    assert!(Simulation::load(folder.join("missing.h5")).is_err());
}

#[test]
fn exports_follow_the_mesh() {
    let folder = Folder::new("exports");
    let cases = [
        (json!({"preset": "explosion_2d", "cells": [6, 5]}), "vtr"),
        (
            json!({"template": {"name": "uniform"}, "geometry": "annular", "cells": [4, 5, 3],
            "origins": [0.5, 0, 0], "lengths": [0.5, 1, 1]}),
            "vts",
        ),
        (json!({"preset": "explosion_2d", "cells": [6, 6], "adaptive": true}), "vtu"),
    ];
    for (input, suffix) in cases {
        let session = case(input).build().unwrap();
        output::export(&folder.join(&format!("a.{suffix}")), &session).unwrap();
        output::export(&folder.join("a.xdmf"), &session).unwrap();
        assert_eq!(Simulation::load(folder.join("a.h5")).unwrap().state, session.state);
        output::export(&folder.join("a.csv"), &session).unwrap();
        let csv = std::fs::read_to_string(folder.join("a.csv")).unwrap();
        assert_eq!(csv.lines().count(), session.cells() + 1);
        assert!(output::export(&folder.join("a.txt"), &session).is_err());
    }
    let session = case(json!({"preset": "sod_standard", "cells": [8]})).build().unwrap();
    assert!(output::export(&folder.join("b.vtu"), &session).is_err());
}

#[test]
fn series_accepts_only_its_run() {
    let folder = Folder::new("series");
    let formats: Vec<String> = vec!["vtk".into(), "xdmf".into()];
    let options = |limit| RunOptions {
        step_limit: Some(limit),
        checkpoint: Some(folder.join("run.h5")),
        series: Some((folder.join("run"), formats.clone(), 2)),
        ..RunOptions::default()
    };
    let input = json!({"preset": "explosion_2d", "cells": [6, 6], "adaptive": {"regrid_every": 2}});
    let mut session = case(input.clone()).build().unwrap();
    session.run(&options(3), |_| {}).unwrap();
    let mut restarted = Simulation::load(folder.join("run.h5")).unwrap();
    restarted.run(&options(3), |_| {}).unwrap();
    let manifest: Value =
        serde_json::from_str(&std::fs::read_to_string(folder.join("run.series.json")).unwrap()).unwrap();
    let recorded: Vec<u64> =
        manifest["frames"].as_array().unwrap().iter().map(|f| f["step"].as_u64().unwrap()).collect();
    assert_eq!(recorded, [0, 2, 3, 4, 6]);
    for frame in manifest["frames"].as_array().unwrap() {
        let stem = frame["stem"].as_str().unwrap();
        let saved = Simulation::load(folder.join(&format!("{stem}.h5"))).unwrap();
        assert_eq!(saved.steps, frame["step"].as_u64().unwrap());
    }
    // An earlier state or another run must not touch the series.
    assert!(session.run(&options(1), |_| {}).is_err());
    assert!(case(input).build().unwrap().run(&options(1), |_| {}).is_err());
}
