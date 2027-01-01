//! The desktop without a window.
#![cfg(feature = "gui")]

use eframe::egui;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use torch_cfd::case::Case;
use torch_cfd::gui::Desktop;
use torch_cfd::gui::model::{Spec, initial_names};
use torch_cfd::{Boundary, Face, Geometry, Simulation};

fn folder(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("torch-desktop-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&path).unwrap();
    path
}

fn wait(desktop: &mut Desktop) {
    let start = Instant::now();
    while desktop.running() {
        assert!(start.elapsed() < Duration::from_secs(60));
        std::thread::sleep(Duration::from_millis(2));
        desktop.poll();
    }
}

/// Draw one frame without a graphics device.
fn draw(ctx: &egui::Context, desktop: &mut Desktop, events: Vec<egui::Event>) {
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1400.0, 900.0));
    let input = egui::RawInput { screen_rect: Some(screen), events, ..Default::default() };
    ctx.run_ui(input, |ui| desktop.draw(ui)).textures_delta.clear();
}

#[test]
fn every_form_choice_builds() {
    for geometry in Geometry::ALL {
        for dimension in 1..=3 {
            for name in initial_names(dimension, *geometry) {
                let mut spec = Spec::new(dimension, *geometry);
                spec.select(name);
                spec.counts = [6, 6, 6];
                let session = spec
                    .case()
                    .unwrap()
                    .build()
                    .unwrap_or_else(|e| panic!("{geometry} {dimension}D {name}: {e}"));
                let kinds = |faces: &[Face]| faces.iter().map(|f| f.kind).collect::<Vec<_>>();
                assert_eq!(kinds(&session.config.face_boundaries), kinds(&spec.faces()));
            }
        }
    }
}

#[test]
fn faces_keep_periodic_pairs() {
    let mut spec = Spec::new(2, Geometry::Cartesian);
    spec.set_face(0, Face::new(Boundary::Periodic));
    assert_eq!(spec.faces()[1].kind, Boundary::Periodic);
    spec.set_face(1, Face::new(Boundary::Wall));
    assert_eq!(spec.faces()[0].kind, Boundary::Outflow);
    assert_eq!(spec.faces()[1].kind, Boundary::Wall);
    spec.select("rde_chamber_2d");
    assert!(spec.edits.is_empty());
    assert_eq!(spec.faces()[2].kind, Boundary::StagnationInlet);
    assert!(spec.faces()[2].one_way);
    assert_eq!(spec.chemistry.mixture, "ideal");
}

#[test]
fn run_pause_resume_replay_and_export() {
    let folder = folder("run");
    let mut desktop = Desktop::default();
    (desktop.folder, desktop.interval) = (folder.display().to_string(), 2);
    desktop.spec.counts = [16, 16, 2];
    desktop.spec.t_end = 0.02;
    desktop.save_case(&folder.join("case.json")).unwrap();
    let mut reference = Case::load(folder.join("case.json")).unwrap().build().unwrap();

    desktop.run(|| {}).unwrap();
    desktop.pause();
    wait(&mut desktop);
    assert!(desktop.error.is_none(), "{:?}", desktop.error);
    desktop.run(|| {}).unwrap();
    wait(&mut desktop);
    assert!(desktop.error.is_none(), "{:?}", desktop.error);
    let session = desktop.session.as_ref().unwrap();
    assert!(session.completed() && desktop.status.starts_with("Completed"));
    while !reference.completed() {
        reference.step().unwrap();
    }
    assert!(session.state == reference.state);

    // The same end time is refused and keeps the session.
    assert!(desktop.run(|| {}).is_err());
    assert!(desktop.session.is_some());
    desktop.seek(0).unwrap();
    assert_eq!(desktop.shown.as_ref().unwrap().steps, 0);
    for name in ["figure.png", "figure.svg"] {
        desktop.save_figure(&folder.join(name)).unwrap();
    }
    desktop.save_restart(&folder.join("restart.h5")).unwrap();
    assert_eq!(Simulation::load(folder.join("restart.h5")).unwrap().steps, reference.steps);

    let manifest = desktop.frames[0].with_file_name("history.series.json");
    let frames = desktop.frames.len();
    desktop.reset();
    assert!(desktop.session.is_none() && desktop.frames.is_empty());
    desktop.load(&manifest).unwrap();
    assert_eq!(desktop.frames.len(), frames);
    assert_eq!(desktop.spec.counts, [16, 16, 2]);
    desktop.spec.t_end = 0.03;
    desktop.run(|| {}).unwrap();
    wait(&mut desktop);
    assert!(desktop.error.is_none() && desktop.frames.len() > frames);
    std::fs::remove_dir_all(folder).unwrap();
}

#[test]
fn errors_are_reported() {
    let mut desktop = Desktop::default();
    desktop.spec.cfl = 2.0;
    assert!(desktop.run(|| {}).is_err());
    assert!(!desktop.running());
    assert!(desktop.load("missing.h5".as_ref()).is_err());
    desktop.folder = " ".into();
    desktop.spec.cfl = 0.4;
    assert!(desktop.run(|| {}).is_err());
}

#[test]
fn window_draws_every_dimension() {
    let folder = folder("draw");
    let ctx = egui::Context::default();
    let mut desktop = Desktop::default();
    draw(&ctx, &mut desktop, vec![]);
    for dimension in 1..=3 {
        for adaptive in [false, true] {
            desktop.reset();
            desktop.spec = Spec::new(dimension, Geometry::Cartesian);
            desktop.spec.counts = [8, 8, 8];
            desktop.spec.adaptive = adaptive;
            desktop.spec.amr.max_level = 1;
            desktop.show(desktop.spec.case().unwrap().build().unwrap());
            for spatial in [false, true] {
                desktop.view.spatial = spatial;
                // Every tab, then a zoom over the plot.
                for x in [30.0, 80.0, 140.0, 210.0, 270.0] {
                    let pos = egui::pos2(x, 18.0);
                    let press = |pressed| egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: Default::default(),
                    };
                    draw(&ctx, &mut desktop, vec![egui::Event::PointerMoved(pos), press(true)]);
                    draw(&ctx, &mut desktop, vec![press(false)]);
                }
                let wheel = egui::Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Point,
                    delta: egui::vec2(0.0, 50.0),
                    phase: egui::TouchPhase::Move,
                    source: egui::MouseWheelSource::Wheel,
                    modifiers: Default::default(),
                };
                draw(&ctx, &mut desktop, vec![egui::Event::PointerMoved(egui::pos2(850.0, 300.0)), wheel]);
                draw(&ctx, &mut desktop, vec![]);
            }
            assert!(desktop.error.is_none());
            desktop.save_figure(&folder.join(format!("{dimension}-{adaptive}.png"))).unwrap();
        }
    }
    if std::env::var_os("TORCH_KEEP_FIGURES").is_none() {
        std::fs::remove_dir_all(folder).unwrap();
    }
}
