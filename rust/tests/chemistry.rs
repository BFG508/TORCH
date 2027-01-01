//! Mixtures, ideal detonations, one-way inlets and probes.

use serde_json::{Map, Value, json};
use torch_cfd::Simulation;
use torch_cfd::boundary::ghost;
use torch_cfd::case::Case;
use torch_cfd::chemistry::{Chemistry, mixtures};
use torch_cfd::config::{Boundary, Config, Face, Geometry};
use torch_cfd::detonation::{chapman_jouguet, znd_profile};
use torch_cfd::physics::Kinetics;

fn gas(name: &str, overrides: Value) -> torch_cfd::Result<Chemistry> {
    Chemistry::new(Some(name), overrides.as_object().unwrap_or(&Map::new()))
}

fn case(value: Value) -> torch_cfd::Result<Case> {
    Case::parse(&value.to_string())
}

fn standard(name: &str) -> (f64, f64) {
    if name == "ideal" { (1.0, 1.0) } else { (101325.0, 298.15) }
}

fn close(a: f64, b: f64, tolerance: f64) {
    assert!((a / b - 1.0).abs() < tolerance, "{a} is not {b}");
}

#[test]
fn every_mixture_reproduces_its_reference_detonation() {
    for m in mixtures() {
        let (p, t) = standard(&m.id);
        let wave = chapman_jouguet(&gas(&m.id, json!({})).unwrap(), p, t).unwrap();
        close(wave.speed, m.reference.speed, 1e-3);
        close(wave.pressure, m.reference.pressure, 1e-3);
        close(wave.temperature, m.reference.temperature, 1e-3);
    }
}

#[test]
fn detonations_satisfy_the_jump_conditions() {
    for m in mixtures() {
        let c = gas(&m.id, json!({})).unwrap();
        let (p0, t0) = standard(&m.id);
        for model in Kinetics::ALL {
            let profile = znd_profile(&c, p0, t0, *model).unwrap();
            let (d, r) = (profile.wave.speed, profile.wave.initial_density);
            for [rho, u, p] in &profile.primitive {
                close(rho * (d - u), r * d, 1e-12);
                close(p + rho * (d - u).powi(2), p0 + r * d * d, 1e-12);
            }
            close(profile.primitive[0][2], profile.wave.shocked_pressure, 1e-7);
            let sound = (c.gamma_product * profile.wave.pressure / profile.wave.density).sqrt();
            close(d * r / profile.wave.density, sound, 1e-7);
        }
    }
    let ideal = znd_profile(&gas("ideal", json!({})).unwrap(), 1.0, 1.0, Kinetics::Arrhenius).unwrap();
    close(ideal.wave.speed, 6.80947, 1e-6);
    close(ideal.half_reaction_length, 1.0, 1e-6);
}

#[test]
fn closed_vessels_release_the_mixture_energy() {
    for model in Kinetics::ALL {
        let mut c = Config::new(Geometry::Cartesian, &[4], &[1.0], &[0.0]);
        c.face_boundaries.fill(Face::new(Boundary::Wall));
        (c.t_end, c.reactive, c.kinetic_model) = (1e-3, true, *model);
        c.chemistry = Some(gas("h2_air", json!({})).unwrap());
        let fractions = vec![vec![1.0; 4]; c.fractions()];
        let mut s = Simulation::new(c, &[vec![1.0; 4], vec![0.0; 4], vec![2e6; 4]], fractions).unwrap();
        let before = s.integral()[2];
        while !s.completed() {
            s.step().unwrap();
        }
        assert!(s.state.q[0].iter().all(|q| *q < 1e-6));
        let heat = s.config.chemistry.as_ref().unwrap().heat_release;
        close((s.integral()[2] - before) / s.integral()[0], heat, 1e-5);
        assert!(s.balance_residual()[2].abs() < 1e-12 * before);
    }
}

#[test]
fn overrides_and_invalid_parameters() {
    let changed = gas("h2_air", json!({"heat_release": 1e6})).unwrap();
    assert_eq!((changed.mixture.as_str(), changed.heat_release), ("custom", 1e6));
    assert_eq!(gas("h2_air", json!({"reaction_cfl": 0.1})).unwrap().mixture, "h2_air");
    for bad in [
        json!({"gamma_product": 1.0}),
        json!({"heat_release": -1.0}),
        json!({"molar_mass_reactant": 0.0}),
        json!({"activation_energy": "high"}),
        json!({"unknown": 1.0}),
    ] {
        assert!(gas("h2_o2", bad.clone()).is_err(), "{bad}");
    }
    assert!(gas("kerosene", json!({})).is_err());
    assert!(case(json!({"preset": "sod_standard", "mixture": "h2_o2"})).and_then(|c| c.build()).is_err());
    let inert = gas("h2_o2", json!({"heat_release": 0.0})).unwrap();
    assert!(chapman_jouguet(&inert, 101325.0, 298.15).is_none());
}

#[test]
fn reaction_step_limit() {
    let first = |limit: f64| {
        let mut s = case(json!({"preset": "detonation_tube_1d", "cells": [60],
            "chemistry": {"reaction_cfl": limit}}))
        .unwrap()
        .build()
        .unwrap();
        s.step().unwrap();
        s.time
    };
    assert!(first(0.01) < first(0.0));
}

#[test]
fn one_way_reservoir() {
    let mut c = Config::new(Geometry::Cartesian, &[4], &[1.0], &[0.0]);
    c.face_boundaries[0] = Face {
        total_pressure: Some(2.0),
        total_temperature: Some(1.0),
        gas_constant: Some(1.0),
        one_way: true,
        ..Face::new(Boundary::StagnationInlet)
    };
    let outside = |p: f64| ghost(&c, 0, false, &[1.0, 0.3, 0.0, 0.0, p], 1.4, [0.0; 2]).unwrap().0;
    assert_eq!(outside(3.0), [1.0, -0.3, 0.0, 0.0, 3.0]);
    for (pressure, choked) in [(1.8, false), (0.1, true)] {
        let q = outside(pressure);
        let mach = q[1] / (1.4 * q[4] / q[0]).sqrt();
        assert!(if choked { (mach - 1.0).abs() < 1e-12 } else { 0.0 < mach && mach < 1.0 });
        close(q[4] * (1.0 + 0.2 * mach * mach).powf(3.5), 2.0, 1e-12);
    }
}

#[test]
fn probes_time_a_shock() {
    let run = |adaptive: Value, points: Value| {
        let input = json!({"preset": "sod_standard", "cells": [200], "adaptive": adaptive,
            "outputs": {"probes": points}});
        case(input)?.run(|_| {})
    };
    for adaptive in [json!(false), json!({"max_level": 1})] {
        let (_, report) = run(adaptive, json!([[0.7], [0.75], [0.8]])).unwrap();
        for speed in report["probes"]["wave_speed"].as_array().unwrap() {
            // Exact shock speed of the Sod problem.
            close(speed.as_f64().unwrap(), 1.7522, 0.02);
        }
    }
    assert!(run(json!(false), json!([[2.0]])).is_err());
}
