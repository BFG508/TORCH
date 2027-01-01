//! Cases, configuration, conservation and analytic references.

use serde_json::{Map, Value, json};
use torch_cfd::analysis::{ExactRiemann, convergence_study, exit_thrust, riemann_errors};
use torch_cfd::case::Case;
use torch_cfd::chemistry::Chemistry;
use torch_cfd::physics::{Flux, react};
use torch_cfd::presets::presets;
use torch_cfd::verify::{self, Study};
use torch_cfd::{Geometry, Simulation, benchmark};

fn build(value: Value) -> torch_cfd::Result<Simulation> {
    Case::parse(&value.to_string())?.build()
}

#[test]
fn catalog_is_the_reference_copy() {
    let read = |path: &str| std::fs::read_to_string(path).unwrap();
    for name in ["presets.json", "mixtures.json"] {
        assert_eq!(read(&format!("src/{name}")), read(&format!("../spec/{name}")));
    }
    assert_eq!(presets().len(), 17);
    for preset in presets() {
        build(json!({"preset": preset.id, "cells": vec![4; preset.dimension]})).unwrap();
    }
}

#[test]
fn rejects_invalid_cases() {
    let sod = |key: &str, value: Value| {
        let mut case = json!({"preset": "sod_standard", "cells": [8]});
        case[key] = value;
        case
    };
    let invalid = [
        json!({}),
        json!({"preset": "unknown"}),
        json!({"template": {"name": "uniform"}}),
        json!({"restart": "a.h5", "cfl": 0.2}),
        sod("template", json!({"name": "uniform"})),
        sod("unknown", json!(1)),
        sod("version", json!(2)),
        sod("cells", json!([1])),
        sod("cells", json!([8, 8])),
        sod("cells", json!([8.5])),
        sod("cfl", json!(0.6)),
        sod("gamma", json!(1.0)),
        sod("limiter", json!("vanleer")),
        sod("workers", json!(0)),
        sod("outputs", json!({"unknown": 1})),
        sod("boundaries", json!({"y_min": "wall"})),
        sod("boundaries", json!({"x_min": "periodic"})),
        sod("boundaries", json!({"x_min": {"type": "inflow"}})),
        sod("boundaries", json!({"x_min": {"type": "inflow", "primitive": [1, -1, 1]}})),
        sod("boundaries", json!({"x_min": {"type": "wall", "pressure": 1}})),
        sod("adaptive", json!({"max_level": 9})),
        json!({"template": {"name": "uniform"}, "cells": [4, 4, 4], "geometry": "cylindrical"}),
        json!({"template": {"name": "rotating_equilibrium"}, "cells": [8]}),
    ];
    for case in invalid {
        assert!(build(case.clone()).is_err(), "{case}");
    }
}

#[test]
fn accepts_short_forms() {
    let short = build(json!({"preset": "sod_standard", "cells": 8, "boundaries": ["wall"]})).unwrap();
    let long = build(json!({"preset": "sod_standard", "cells": [8],
        "boundaries": {"x_min": "wall", "x_max": {"type": "wall"}}}))
    .unwrap();
    assert_eq!(short.config, long.config);
    for (adaptive, expected) in [(json!(true), true), (json!({}), true), (json!(false), false)] {
        let session =
            build(json!({"preset": "explosion_2d", "cells": [8, 8], "adaptive": adaptive})).unwrap();
        assert_eq!(session.tree().is_some(), expected);
    }
}

#[test]
fn workers_do_not_change_results() {
    let cases = [
        json!({"preset": "rde_chamber_2d", "cells": [130, 90], "kinetic_model": "znd"}),
        json!({"preset": "explosion_3d", "cells": [22, 21, 20]}),
        json!({"template": {"name": "radial_blast"}, "geometry": "annular", "cells": [40, 48],
            "origins": [0.5, 0], "lengths": [0.5, 1], "adaptive": true}),
    ];
    for mut case in cases {
        let mut run = |workers: usize| {
            case["workers"] = workers.into();
            let mut session = build(case.clone()).unwrap();
            (0..3).for_each(|_| session.step().unwrap());
            (session.state, session.time, session.boundary_integral, session.source_integral)
        };
        let serial = run(1);
        assert!(serial == run(3) && serial == run(8));
    }
}

#[test]
fn closed_domains_conserve_and_rest_stays_at_rest() {
    for geometry in Geometry::ALL {
        for d in 1..=3 {
            let cells = &[8, 6, 5][..d];
            let polar = if *geometry == Geometry::Spherical { [0.5, 0.6, 0.0] } else { [0.5, 0.0, 0.0] };
            let walls = vec!["wall"; d];
            let input = |template: &str, reactive: bool| {
                json!({"template": {"name": template}, "geometry": geometry, "cells": cells,
                    "origins": &polar[..d], "lengths": &[0.5, 1.0, 1.0][..d], "boundaries": walls,
                    "reactive": reactive, "t_end": 1e-3})
            };
            let mut blast = build(input("radial_blast", true)).unwrap();
            (0..5).for_each(|_| blast.step().unwrap());
            let (residual, total) = (blast.balance_residual(), blast.integral());
            assert!(residual[0].abs() < 1e-12 * total[0], "{geometry} {d}D mass");
            assert!(residual[d + 1].abs() < 1e-12 * total[d + 1], "{geometry} {d}D energy");
            assert_eq!(blast.boundary_integral[0], 0.0);

            let mut rest = build(input("uniform", false)).unwrap();
            (0..5).for_each(|_| rest.step().unwrap());
            let p = rest.primitive();
            let fastest = p[1..=d].iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
            assert!(fastest < 1e-9, "{geometry} {d}D speed {fastest:e}");
        }
    }
}

#[test]
fn chemistry_releases_bounded_energy() {
    let u = [1.0, 0.0, 0.0, 0.0, 1e7];
    let gas = Chemistry::new(Some("h2_air"), &Map::new()).unwrap();
    for model in torch_cfd::physics::Kinetics::ALL {
        let (released, mix) = react(&gas, &u, [1.0, 0.1], 1e-5, *model);
        assert!(released > 0.0 && (0.0..1.0).contains(&mix[0]) && (0.0..=0.1).contains(&mix[1]));
        let (none, same) = react(&gas, &u, [0.0, 0.0], 1e-5, *model);
        assert_eq!((none, same[0]), (0.0, 0.0));
    }
}

#[test]
fn exact_riemann_solution() {
    // Toro, table 4.2, test 1.
    let sod = ExactRiemann::new([1.0, 0.0, 1.0], [0.125, 0.0, 0.1], 1.4).unwrap();
    let star = sod.sample(0.9);
    assert!((star[1] - 0.92745).abs() < 1e-4 && (star[2] - 0.30313).abs() < 1e-4);
    assert!((star[0] - 0.42632).abs() < 1e-4);
    assert_eq!(sod.sample(-5.0), [1.0, 0.0, 1.0]);
    assert_eq!(sod.sample(5.0), [0.125, 0.0, 0.1]);
    assert!(ExactRiemann::new([1.0, -20.0, 1.0], [1.0, 20.0, 1.0], 1.4).is_err());
}

#[test]
fn riemann_presets_converge() {
    for preset in presets().iter().filter(|p| p.riemann) {
        for flux in ["hllc", "rusanov"] {
            let case = Case::parse(&json!({"preset": preset.id, "flux": flux}).to_string()).unwrap();
            let study = convergence_study(&case, &[50, 100, 200]).unwrap();
            for row in &study["results"].as_array().unwrap()[1..] {
                let order = row["observed_order_l1"].as_f64().unwrap();
                assert!(order > 0.4, "{} {flux}: order {order}", preset.id);
            }
        }
    }
    let session = build(json!({"preset": "explosion_2d", "cells": [8, 8]})).unwrap();
    assert!(riemann_errors(&session, "explosion_2d").is_err());
}

#[test]
fn exit_thrust_of_a_uniform_jet() {
    let session = build(json!({"template": {"name": "uniform", "density": 2, "pressure": 3e5,
        "velocities": [0, 10]}, "cells": [5, 4], "lengths": [0.5, 1]}))
    .unwrap();
    let thrust = exit_thrust(&session, "y_max", 1e5).unwrap();
    assert!((thrust - 0.5 * (2.0 * 100.0 + 2e5)).abs() < 1e-6);
    assert!(exit_thrust(&session, "z_max", 1e5).is_err());
}

#[test]
fn analytic_studies_run() {
    let record = verify::measure(Study::Vortex, 16, 2, Flux::Hllc).unwrap();
    assert!(record.density_l1 < 0.02 && record.balance_linf < 1e-12);
    let report = verify::report(true).unwrap();
    assert!(report.passed, "{:#?}", report.checks);
}

#[test]
fn benchmark_covers_every_problem() {
    let report = benchmark::report(true, &[1], 1, 1).unwrap();
    assert_eq!(report.results.len(), 7);
    assert!(report.results.iter().all(|r| r.seconds_per_step > 0.0 && r.relative_balance_linf < 1e-10));
}

#[test]
fn short_numbers() {
    let cases = [
        (0.0, "0"),
        (0.25, "0.25"),
        (-1.5e-9, "-1.5e-9"),
        (101325.0, "101325"),
        (1e7, "1e7"),
        (2e-4, "0.0002"),
    ];
    for (value, text) in cases {
        assert_eq!(torch_cfd::view::short(value), text);
    }
}
