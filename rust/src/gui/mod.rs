//! Native desktop: configure, run, pause, inspect, replay and export.

pub mod model;
pub mod plot;
pub mod runner;

use crate::chemistry::mixtures;
use crate::config::{Boundary, Face, Geometry};
use crate::error::{Error, Result, invalid};
use crate::figure;
use crate::output::{self, MANIFEST, Series};
use crate::physics::{Flux, Kinetics, Limiter};
use crate::presets::TemplateName;
use crate::session::Simulation;
use crate::view::{View, field_names, short, slice_count};
use eframe::egui::{self, Button, Color32, ComboBox, DragValue, RichText, Sense, Slider, Ui};
use model::{Spec, gas, initial_names};
use plot::Plot;
use runner::{Finished, Runner};
use std::fmt::Display;
use std::path::{Path, PathBuf};
use std::time::Duration;

const PAPER: Color32 = Color32::from_rgb(246, 244, 241);
const INK: Color32 = Color32::from_rgb(42, 35, 32);
const LINE: Color32 = Color32::from_rgb(217, 211, 204);
const ACCENT: Color32 = Color32::from_rgb(179, 51, 15);
const PLAYBACK: Duration = Duration::from_millis(250);

#[derive(Clone, Copy, PartialEq)]
enum Tab {
    Setup,
    Mesh,
    Boundaries,
    Files,
    Execution,
}

/// State of the window. Everything except drawing works without one.
pub struct Desktop {
    pub spec: Spec,
    /// Latest state; `None` before the first run and while it runs.
    pub session: Option<Simulation>,
    /// State on display, which may be an earlier frame.
    pub shown: Option<Simulation>,
    pub view: View,
    pub folder: String,
    pub interval: u64,
    pub frames: Vec<PathBuf>,
    pub frame: usize,
    pub status: String,
    pub error: Option<String>,
    prefix: Option<PathBuf>,
    runner: Option<Runner>,
    riemann: Option<String>,
    /// Window time of the next frame while replaying.
    playing: Option<f64>,
    tab: Tab,
    face: usize,
    plot: Option<Plot>,
}

impl Default for Desktop {
    fn default() -> Self {
        Self {
            spec: Spec::new(2, Geometry::Cartesian),
            session: None,
            shown: None,
            view: View::default(),
            folder: "out/desktop".into(),
            interval: 5,
            frames: vec![],
            frame: 0,
            status: "Configure a simulation, then Run.".into(),
            error: None,
            prefix: None,
            runner: None,
            riemann: None,
            playing: None,
            tab: Tab::Setup,
            face: 0,
            plot: None,
        }
    }
}

impl Desktop {
    pub fn running(&self) -> bool {
        self.runner.is_some()
    }

    /// The form describes a session that already exists.
    fn locked(&self) -> bool {
        self.running() || self.session.is_some()
    }

    fn check(&mut self, result: Result<()>) {
        if let Err(error) = result {
            self.status = format!("Error: {error}");
            self.error = Some(error.to_string());
        }
    }

    /// A fresh folder for every run or checkpoint branch.
    fn new_prefix(&self) -> Result<PathBuf> {
        if self.folder.trim().is_empty() {
            return invalid("Choose a results folder");
        }
        let id = uuid::Uuid::new_v4().simple().to_string();
        Ok(Path::new(&self.folder).join(format!("run_{}", &id[..12])).join("history"))
    }

    /// Start the configured run or continue the current one.
    pub fn run(&mut self, notify: impl Fn() + Send + 'static) -> Result<()> {
        if self.running() {
            return Ok(());
        }
        if self.interval < 1 {
            return invalid("Record every N steps must be positive");
        }
        if !(1..=64).contains(&self.spec.workers) {
            return invalid("Workers must be an integer from 1 to 64");
        }
        self.playing = None;
        if let Some(session) = &self.session {
            if self.spec.t_end == session.time {
                return invalid("Set a later end time, or choose New");
            }
            if !(self.spec.t_end > session.time && self.spec.t_end.is_finite()) {
                return invalid("End time cannot precede the current state");
            }
        }
        let prefix = match &self.prefix {
            Some(prefix) => prefix.clone(),
            None => self.new_prefix()?,
        };
        let mut session = match self.session.take() {
            Some(session) => session,
            None => {
                let session = self.spec.case()?.build()?;
                self.riemann = self.spec.riemann();
                session
            }
        };
        // The checks above leave nothing that could drop the session here.
        session.config.t_end = self.spec.t_end;
        session.set_workers(self.spec.workers)?;
        if self.shown.is_none() {
            self.show(session.clone());
        }
        self.prefix = Some(prefix.clone());
        self.runner = Some(Runner::start(session, prefix, self.interval, notify)?);
        self.status = "Running; Pause stops after a complete step.".into();
        Ok(())
    }

    pub fn pause(&mut self) {
        if let Some(runner) = &self.runner {
            runner.pause();
            self.status = "Pausing after the current step...".into();
        }
    }

    /// Take progress and results from the worker.
    pub fn poll(&mut self) {
        let Some(runner) = &self.runner else { return };
        if !runner.is_finished() {
            let progress = runner.progress();
            if progress.steps > 0 {
                let action = if runner.pausing() { "Pausing" } else { "Running" };
                self.status = format!("{action}: t={} s, step {}", short(progress.time), progress.steps);
            }
            if let Some(frame) = progress.frame {
                self.show(frame);
            }
            return;
        }
        let Finished { session, error } = self.runner.take().unwrap().join();
        if let Some(session) = session {
            self.status = match &self.prefix {
                Some(prefix) if session.completed() => {
                    format!("Completed. Results: {}", prefix.parent().unwrap_or(prefix).display())
                }
                _ => "Paused; ready to resume.".into(),
            };
            self.show(session.clone());
            self.session = Some(session);
        }
        let history = self.read_history();
        self.check(error.map_or(history, Err));
    }

    fn read_history(&mut self) -> Result<()> {
        if let Some(prefix) = &self.prefix {
            self.frames = Series::read(prefix)?.frames;
            self.frame = self.frames.len() - 1;
        }
        Ok(())
    }

    /// Display a session, keeping the view where it still applies.
    pub fn show(&mut self, session: Simulation) {
        let c = &session.config;
        if self.shown.as_ref().is_none_or(|s| s.config.dimension != c.dimension) {
            self.view = View { field: self.view.field.clone(), ..View::default() };
        }
        if !field_names(c).contains(&self.view.field) {
            self.view.field = "Pressure".into();
        }
        self.shown = Some(session);
        self.plot = None;
    }

    /// Display a recorded frame.
    pub fn seek(&mut self, frame: usize) -> Result<()> {
        self.frame = frame.min(self.frames.len().saturating_sub(1));
        if let Some(path) = self.frames.get(self.frame) {
            let session = Simulation::load(path)?;
            self.show(session);
        }
        Ok(())
    }

    /// Discard the session and unlock the form.
    pub fn reset(&mut self) {
        if !self.running() {
            *self = Self {
                spec: self.spec.clone(),
                folder: self.folder.clone(),
                interval: self.interval,
                tab: self.tab,
                status: "Configure a new simulation, then Run.".into(),
                ..Self::default()
            };
        }
    }

    /// Open a checkpoint, or a recorded series by its manifest.
    pub fn load(&mut self, path: &Path) -> Result<()> {
        if self.running() {
            return invalid("Pause before loading another simulation");
        }
        let text = path.to_string_lossy();
        let (session, prefix, frames) = match text.strip_suffix(MANIFEST) {
            Some(prefix) => {
                let prefix = PathBuf::from(prefix);
                let series = Series::read(&prefix)?;
                let session = Simulation::load(series.frames.last().unwrap())?;
                if session.run_id != series.run_id {
                    return invalid("Series identity does not match its final frame");
                }
                (session, prefix, series.frames)
            }
            None => (Simulation::load(path)?, self.new_prefix()?, vec![]),
        };
        self.reset();
        self.spec = Spec::from_session(&session);
        self.face = 0;
        self.frame = frames.len().saturating_sub(1);
        (self.frames, self.prefix) = (frames, Some(prefix));
        self.show(session.clone());
        self.session = Some(session);
        self.status = "Loaded. Resume uses the saved mesh and physics.".into();
        Ok(())
    }

    /// Mass and balance summary of the displayed state.
    pub fn audit(&self) -> String {
        let Some(s) = &self.shown else { return "No results yet".into() };
        let residual = s.balance_residual();
        let mut text = format!(
            "Displayed mass: {} | relative mass balance: {:.3e} | energy balance: {:.3e}",
            short(s.integral()[0]),
            residual[0] / s.initial_integral[0].abs().max(1e-15),
            residual[s.config.dimension + 1]
        );
        if let Some(tree) = s.tree() {
            text += &format!(" | leaves: {}", tree.mesh.len());
            if tree.budget_limited {
                text += " | refinement deferred: cell limit";
            }
        }
        text
    }
}

fn choose<T: Copy + PartialEq + Display>(ui: &mut Ui, label: &str, value: &mut T, options: &[T]) -> bool {
    let before = *value;
    ui.label(label);
    ComboBox::from_id_salt(label).selected_text(value.to_string()).width(190.0).show_ui(ui, |ui| {
        for option in options {
            ui.selectable_value(value, *option, option.to_string());
        }
    });
    ui.end_row();
    *value != before
}

/// An exact number field: typed, not dragged.
fn number<T: egui::emath::Numeric>(ui: &mut Ui, label: &str, value: &mut T, enabled: bool) -> bool {
    ui.label(label);
    let text = |v: f64, _: std::ops::RangeInclusive<usize>| {
        if v != 0.0 && !(1e-3..1e7).contains(&v.abs()) { format!("{v:e}") } else { format!("{v}") }
    };
    let field =
        DragValue::new(value).speed(0.0).custom_formatter(text).custom_parser(|t| t.trim().parse().ok());
    let changed = ui.add_enabled_ui(enabled, |ui| ui.add_sized([190.0, 22.0], field)).inner.changed();
    ui.end_row();
    changed
}

fn form(ui: &mut Ui, id: &str, enabled: bool, content: impl FnOnce(&mut Ui)) {
    let grid = egui::Grid::new(id).num_columns(2).min_col_width(176.0).spacing([10.0, 7.0]);
    ui.add_enabled_ui(enabled, |ui| grid.show(ui, content));
}

impl Desktop {
    fn setup_tab(&mut self, ui: &mut Ui) {
        let (free, idle) = (!self.locked(), !self.running());
        let spec = &mut self.spec;
        form(ui, "domain", free, |ui| {
            let mut grid = (spec.dimension, spec.geometry);
            choose(ui, "Dimensions", &mut grid.0, &[1, 2, 3]);
            choose(ui, "Geometry", &mut grid.1, Geometry::ALL);
            if grid != (spec.dimension, spec.geometry) {
                *spec = Spec::new(grid.0, grid.1);
                self.face = 0;
            }
            let names = initial_names(spec.dimension, spec.geometry);
            let mut name = names.iter().copied().find(|n| *n == spec.initial).unwrap_or(names[0]);
            if choose(ui, "Initial condition", &mut name, &names) {
                spec.select(name);
            }
        });
        form(ui, "end", idle, |ui| {
            number(ui, "End time [s]", &mut spec.t_end, true);
        });
        form(ui, "physics", free, |ui| {
            number(ui, "CFL", &mut spec.cfl, true);
            number(ui, "Inert gamma", &mut spec.gamma, !spec.reactive);
            choose(ui, "Limiter", &mut spec.limiter, Limiter::ALL);
            choose(ui, "Riemann flux", &mut spec.flux, Flux::ALL);
        });
        ui.add_space(8.0);
        ui.strong("Template initial data");
        let template = spec.template();
        let moving = template.is_some_and(|t| t != TemplateName::RotatingEquilibrium);
        let names = spec.geometry_axes();
        form(ui, "template", free && template.is_some(), |ui| {
            number(ui, "Density [kg/m³]", &mut spec.density, true);
            number(ui, "Static pressure [Pa]", &mut spec.pressure, true);
            for (name, velocity) in names.iter().zip(&mut spec.velocities) {
                number(ui, &format!("Velocity {name} [m/s]"), velocity, moving);
            }
            number(ui, "Rotation rate [rad/s]", &mut spec.rotation, !moving);
        });
        ui.add_space(8.0);
        if ui.add_enabled(free, egui::Checkbox::new(&mut spec.reactive, "Reactive flow")).changed() {
            // A mixture sets its own gas constant.
            for face in spec.edits.values_mut().filter(|f| f.kind == Boundary::StagnationInlet) {
                face.gas_constant = (!spec.reactive).then_some(287.0);
            }
        }
        form(ui, "chemistry", free && spec.reactive, |ui| {
            choose(ui, "Chemistry", &mut spec.kinetics, Kinetics::ALL);
            let names: Vec<&str> = mixtures().iter().map(|m| m.id.as_str()).collect();
            let current = spec.chemistry.mixture.clone();
            let mut name = current.as_str();
            if choose(ui, "Mixture", &mut name, &names) {
                spec.chemistry = gas(Some(name));
            }
            number(ui, "Initial unburned fraction", &mut spec.fractions[0], true);
            let znd = spec.kinetics == Kinetics::Znd;
            number(ui, "Initial induction fraction", &mut spec.fractions[1], znd);
        });
    }

    fn mesh_tab(&mut self, ui: &mut Ui) {
        let free = !self.locked();
        let spec = &mut self.spec;
        ui.label("Cells, extent and lower coordinate on each axis.");
        ui.add_space(6.0);
        form(ui, "mesh", free, |ui| {
            for (k, name) in spec.geometry_axes().iter().enumerate() {
                let unit = if name.len() > 1 { "rad" } else { "m" };
                number(ui, &format!("Cells {name}"), &mut spec.counts[k], true);
                number(ui, &format!("Extent {name} [{unit}]"), &mut spec.lengths[k], true);
                number(ui, &format!("Origin {name} [{unit}]"), &mut spec.origins[k], true);
            }
        });
        ui.add_space(8.0);
        ui.label(
            "Lengths: m. Angles: rad. Cylindrical 2D uses r,z; annular uses r,theta; spherical uses \
             r,theta,phi. 3D curved domains require a positive inner radius.",
        );
    }

    fn boundary_tab(&mut self, ui: &mut Ui) {
        let free = !self.locked();
        let axes = self.spec.geometry_axes();
        let sides = |i: usize| format!("{} {}", axes[i / 2], ["minimum", "maximum"][i % 2]);
        form(ui, "face", true, |ui| {
            ui.label("Face");
            ComboBox::from_id_salt("face").selected_text(sides(self.face)).width(190.0).show_ui(ui, |ui| {
                for i in 0..2 * axes.len() {
                    ui.selectable_value(&mut self.face, i, sides(i));
                }
            });
            ui.end_row();
        });
        let before = self.spec.faces()[self.face].clone();
        let mut face = before.clone();
        let default_state = self.spec.face_state(self.face);
        let (reactive, znd) = (self.spec.reactive, self.spec.kinetics == Kinetics::Znd);
        form(ui, "condition", free, |ui| {
            let mut kind = face.kind;
            ui.label("Condition");
            ComboBox::from_id_salt("condition").selected_text(condition_name(kind)).width(190.0).show_ui(
                ui,
                |ui| {
                    for option in Boundary::ALL {
                        ui.selectable_value(&mut kind, *option, condition_name(*option));
                    }
                },
            );
            ui.end_row();
            if kind != face.kind {
                face = Face::new(kind);
                match kind {
                    Boundary::Inflow => face.primitive = Some(default_state.clone()),
                    Boundary::PressureOutlet => face.pressure = Some(101325.0),
                    Boundary::StagnationInlet => {
                        face.total_pressure = Some(110000.0);
                        face.total_temperature = Some(300.0);
                        face.gas_constant = (!reactive).then_some(287.0);
                    }
                    _ => {}
                }
            }
            let optional = |ui: &mut Ui, label: &str, value: &mut Option<f64>| {
                if let Some(value) = value {
                    number(ui, label, value, true);
                }
            };
            optional(ui, "Static pressure [Pa]", &mut face.pressure);
            optional(ui, "Total pressure [Pa]", &mut face.total_pressure);
            optional(ui, "Total temperature [K]", &mut face.total_temperature);
            optional(ui, "Gas constant [J/(kg K)]", &mut face.gas_constant);
            if kind == Boundary::StagnationInlet {
                ui.label("One-way reservoir").on_hover_text("Closes against higher pressure");
                ui.checkbox(&mut face.one_way, "");
                ui.end_row();
            }
            if kind == Boundary::PressureOutlet {
                let mut backflow = face.backflow.is_some();
                ui.label("Specify backflow");
                ui.checkbox(&mut backflow, "");
                ui.end_row();
                if backflow != face.backflow.is_some() {
                    face.backflow = backflow.then(|| default_state.clone());
                }
            }
            for state in [&mut face.primitive, &mut face.backflow].into_iter().flatten() {
                let (pressure, rest) = state.split_last_mut().unwrap();
                number(ui, "Density [kg/m³]", &mut rest[0], true);
                for (name, velocity) in axes.iter().zip(&mut rest[1..]) {
                    number(ui, &format!("Velocity {name} [m/s]"), velocity, true);
                }
                number(ui, "Incoming pressure [Pa]", pressure, true);
            }
            let incoming =
                matches!(kind, Boundary::Inflow | Boundary::PressureOutlet | Boundary::StagnationInlet);
            if incoming && reactive {
                number(ui, "Incoming unburned fraction", face.lambda.get_or_insert(1.0), true);
                if znd {
                    number(ui, "Incoming induction fraction", face.beta.get_or_insert(1.0), true);
                }
            }
        });
        if face != before {
            self.spec.set_face(self.face, face);
        }
        ui.add_space(8.0);
        ui.label(
            "Periodic applies to both faces of an axis. Local velocities follow the axes of the geometry.",
        );
        if free && let Err(error) = self.spec.case().and_then(|c| c.config()).and_then(|mut c| c.validate()) {
            ui.add_space(8.0);
            ui.colored_label(ACCENT, error.to_string());
        }
    }

    fn files_tab(&mut self, ui: &mut Ui) {
        let idle = !self.running();
        form(ui, "files", idle, |ui| {
            ui.label("Results folder");
            ui.add_sized([190.0, 22.0], egui::TextEdit::singleline(&mut self.folder));
            ui.end_row();
            number(ui, "Record every N steps", &mut self.interval, true);
        });
        ui.add_space(8.0);
        let mut action = |enabled: bool, text: &str| {
            let width = ui.available_width();
            ui.add_enabled(enabled, Button::new(text).min_size([width, 28.0].into())).clicked()
        };
        let (current, shown) = (self.session.is_some(), idle && self.shown.is_some());
        let clicked = [
            action(idle, "Choose results folder"),
            action(idle, "Load restart"),
            action(idle, "Open recorded series"),
            action(current, "Save current restart"),
            action(shown, "Export displayed data"),
            action(shown, "Export displayed figure"),
            action(!self.locked(), "Save case file"),
        ];
        ui.add_space(8.0);
        ui.label(
            "Recorded frames stay on disk. Save current restart uses the latest simulation state; displayed \
             exports may use an earlier frame. Resume always continues the latest state.",
        );
        if let Some(i) = clicked.iter().position(|c| *c) {
            let result = self.file_action(i);
            self.check(result);
        }
    }

    fn file_action(&mut self, action: usize) -> Result<()> {
        let dialog = |title: &str, kinds: &[(&str, &str)]| {
            kinds
                .iter()
                .fold(rfd::FileDialog::new().set_title(title), |d, (name, end)| d.add_filter(*name, &[*end]))
        };
        let done = match action {
            0 => dialog("Results folder", &[]).pick_folder().map(|path| {
                self.folder = path.display().to_string();
                Ok(())
            }),
            1 => dialog("Load restart", &[("TORCH restart", "h5")]).pick_file().map(|p| self.load(&p)),
            2 => dialog("Open series", &[("TORCH series", "series.json")]).pick_file().map(|p| self.load(&p)),
            3 => dialog("Save restart", &[("TORCH restart", "h5")])
                .set_file_name("restart.h5")
                .save_file()
                .map(|p| self.save_restart(&p)),
            4 => {
                let Some(shown) = &self.shown else { return Ok(()) };
                let vtk = output::vtk_suffix(shown);
                dialog(
                    "Export data",
                    &[("XDMF", "xdmf"), ("VTK", vtk), ("CSV", "csv"), ("HDF5 snapshot", "h5")],
                )
                .set_file_name("frame.xdmf")
                .save_file()
                .map(|p| output::export(&p, shown))
            }
            5 => dialog("Export figure", &[("PNG", "png"), ("SVG", "svg")])
                .set_file_name("figure.png")
                .save_file()
                .map(|p| self.save_figure(&p)),
            _ => dialog("Save case file", &[("TORCH case", "json")])
                .set_file_name("case.json")
                .save_file()
                .map(|p| self.save_case(&p)),
        };
        if let Some(result) = done {
            result?;
            self.status = "Done.".into();
        }
        Ok(())
    }

    pub fn save_restart(&self, path: &Path) -> Result<()> {
        self.session.as_ref().map_or(invalid("There is no paused session to save"), |s| s.save(path))
    }

    pub fn save_figure(&self, path: &Path) -> Result<()> {
        let Some(shown) = &self.shown else { return invalid("Nothing is displayed") };
        figure::export(path, shown, &self.view, self.riemann.as_deref())
    }

    pub fn save_case(&self, path: &Path) -> Result<()> {
        let text = serde_json::to_string_pretty(&self.spec.case()?)?;
        output::atomic(path, |temporary| Ok(std::fs::write(temporary, text)?))
    }

    fn execution_tab(&mut self, ui: &mut Ui) {
        let (free, idle) = (!self.locked(), !self.running());
        let spec = &mut self.spec;
        form(ui, "workers", idle, |ui| {
            number(ui, "CPU workers", &mut spec.workers, true);
        });
        ui.add_enabled(free, egui::Checkbox::new(&mut spec.adaptive, "Adaptive mesh (AMR)"));
        form(ui, "amr", free && spec.adaptive, |ui| {
            let amr = &mut spec.amr;
            number(ui, "Max level", &mut amr.max_level, true);
            number(ui, "Min level", &mut amr.min_level, true);
            number(ui, "Refine threshold", &mut amr.refine_threshold, true);
            number(ui, "Coarsen threshold", &mut amr.coarsen_threshold, true);
            number(ui, "Regrid every", &mut amr.regrid_every, true);
            number(ui, "Max cells", &mut amr.max_cells, true);
            number(ui, "Order", &mut amr.order, true);
        });
        ui.add_space(8.0);
        ui.label(
            "AMR uses limited linear reconstruction (order 2) or constant states (order 1). The limiter of \
             the Setup tab applies to uniform meshes. A shared global time step preserves coarse/fine flux \
             balances.",
        );
    }

    /// Field, mode and slice of the plot.
    fn view_controls(&mut self, ui: &mut Ui) {
        let Some(shown) = &self.shown else {
            ui.label("No results yet");
            return;
        };
        let c = &shown.config;
        let mut view = self.view.clone();
        ComboBox::from_id_salt("field").selected_text(&view.field).width(170.0).show_ui(ui, |ui| {
            for name in field_names(c) {
                ui.selectable_value(&mut view.field, name.clone(), name);
            }
        });
        if c.dimension > 1 {
            ui.selectable_value(&mut view.spatial, false, "Map");
            ui.selectable_value(&mut view.spatial, true, "3D plane");
        }
        if c.dimension == 3 {
            ui.separator();
            ui.label("Slice");
            for (k, name) in c.coordinates().iter().enumerate() {
                ui.selectable_value(&mut view.normal, k, *name);
            }
            let count = slice_count(c, view.normal);
            let mut index =
                if view.normal == self.view.normal { view.index } else { None }.unwrap_or(count / 2);
            index = index.min(count - 1);
            ui.spacing_mut().slider_width = (ui.available_width() - 70.0).max(80.0);
            ui.add(Slider::new(&mut index, 0..=count - 1));
            view.index = Some(index);
        }
        if view != self.view {
            self.view = View { window: None, ..view };
            self.plot = None;
        }
    }

    fn plot_area(&mut self, ui: &mut Ui) {
        let (response, painter) = ui.allocate_painter(ui.available_size(), Sense::click_and_drag());
        let rect = response.rect;
        painter.rect_filled(rect, 4.0, Color32::WHITE);
        let Some(shown) = &self.shown else { return };
        if rect.width() < 320.0 || rect.height() < 240.0 {
            return;
        }
        if self.plot.as_ref().is_none_or(|p| p.rect != rect) {
            let size = [rect.width() as f64, rect.height() as f64];
            match figure::draw(shown, &self.view, size, self.riemann.as_deref()) {
                Ok(scene) => self.plot = Some(Plot::new(scene, rect)),
                Err(error) => {
                    painter.text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        error,
                        Default::default(),
                        ACCENT,
                    );
                    return;
                }
            }
        }
        let plot = self.plot.as_ref().unwrap();
        plot.paint(&painter);

        // Scroll zooms, drag moves or rotates, double click resets.
        let mut view = self.view.clone();
        let drag = response.drag_delta();
        if response.double_clicked() {
            view = View { window: None, camera: View::default().camera, ..view };
        } else if self.view.spatial {
            view.camera[0] -= 0.4 * drag.x as f64;
            view.camera[1] = (view.camera[1] + 0.4 * drag.y as f64).clamp(-89.0, 89.0);
        } else if let Some(axes) = plot.scene.main {
            let local = |p: egui::Pos2| [(p.x - rect.min.x) as f64, (p.y - rect.min.y) as f64];
            let mut limits = axes.limits;
            if drag != egui::Vec2::ZERO {
                let (from, to) = (axes.read([0.0, 0.0]), axes.read([drag.x as f64, drag.y as f64]));
                for (i, limit) in limits.iter_mut().enumerate() {
                    *limit -= to[i / 2] - from[i / 2];
                }
            }
            let scroll = ui.input(|i| i.smooth_scroll_delta().y) as f64;
            if let Some(p) = response.hover_pos()
                && scroll != 0.0
            {
                let (center, scale) = (axes.read(local(p)), (-0.002 * scroll).exp());
                for (i, limit) in limits.iter_mut().enumerate() {
                    *limit = center[i / 2] + scale * (*limit - center[i / 2]);
                }
            }
            if limits != axes.limits && limits[1] > limits[0] && limits[3] > limits[2] {
                view.window = Some(limits);
            }
        }
        if view != self.view {
            self.view = view;
            self.plot = None;
            ui.ctx().request_repaint();
        }
    }

    fn timeline(&mut self, ui: &mut Ui) {
        let available = !self.frames.is_empty() && !self.running();
        let mut target = None;
        if ui
            .add_enabled(available, Button::new(if self.playing.is_some() { "Stop" } else { "Play" }))
            .clicked()
        {
            self.playing = if self.playing.is_some() { None } else { Some(0.0) };
        }
        if ui.add_enabled(available, Button::new("Latest")).clicked() {
            self.playing = None;
            target = Some(self.frames.len() - 1);
        }
        ui.label(match &self.shown {
            Some(s) => format!("Displayed: t={} s, step {}", short(s.time), s.steps),
            None => "No recorded frames".into(),
        });
        let mut frame = self.frame;
        ui.spacing_mut().slider_width = (ui.available_width() - 20.0).max(80.0);
        let last = self.frames.len().saturating_sub(1);
        if last > 0
            && ui.add_enabled(available, Slider::new(&mut frame, 0..=last).show_value(false)).changed()
        {
            self.playing = None;
            target = Some(frame);
        }
        if let Some(next) = self.playing
            && available
        {
            let now = ui.input(|i| i.time);
            if now >= next {
                target = Some(if self.frame >= last { 0 } else { self.frame + 1 });
                self.playing = Some(now + PLAYBACK.as_secs_f64());
            }
            ui.ctx().request_repaint_after(PLAYBACK);
        }
        if let Some(frame) = target {
            let result = self.seek(frame);
            if result.is_err() {
                self.playing = None;
            }
            self.check(result);
        }
    }

    /// Draw the whole window.
    pub fn draw(&mut self, ui: &mut Ui) {
        self.poll();
        egui::Panel::bottom("status").show(ui, |ui| {
            ui.add_space(4.0);
            ui.label(self.audit());
            ui.label(&self.status);
            ui.add_space(2.0);
        });
        egui::Panel::left("setup").resizable(false).exact_size(400.0).show(ui, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                for (tab, name) in [
                    (Tab::Setup, "Setup"),
                    (Tab::Mesh, "Mesh"),
                    (Tab::Boundaries, "Boundaries"),
                    (Tab::Files, "Files"),
                    (Tab::Execution, "Execution"),
                ] {
                    ui.selectable_value(&mut self.tab, tab, name);
                }
            });
            ui.separator();
            egui::Panel::bottom("actions").show_separator_line(false).show(ui, |ui| {
                ui.add_space(4.0);
                ui.columns(3, |ui| {
                    let mut button = |k: usize, enabled: bool, text: RichText| {
                        let size = [ui[k].available_width(), 32.0];
                        ui[k].add_enabled(enabled, Button::new(text).min_size(size.into())).clicked()
                    };
                    let busy = self.runner.is_some();
                    let run = button(0, !busy, RichText::new("Run / resume").color(ACCENT).strong());
                    let pause = button(1, busy, "Pause".into());
                    if button(2, !busy, "New".into()) {
                        self.reset();
                    } else if pause {
                        self.pause();
                    } else if run {
                        let ctx = ui[0].ctx().clone();
                        let result = self.run(move || ctx.request_repaint());
                        self.check(result);
                    }
                });
                ui.add_space(4.0);
            });
            egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| match self.tab {
                Tab::Setup => self.setup_tab(ui),
                Tab::Mesh => self.mesh_tab(ui),
                Tab::Boundaries => self.boundary_tab(ui),
                Tab::Files => self.files_tab(ui),
                Tab::Execution => self.execution_tab(ui),
            });
        });
        egui::CentralPanel::default().show(ui, |ui| {
            ui.horizontal(|ui| self.view_controls(ui));
            egui::Panel::bottom("timeline").show_separator_line(false).show(ui, |ui| {
                ui.add_space(4.0);
                ui.horizontal(|ui| self.timeline(ui));
            });
            self.plot_area(ui);
        });
        if let Some(text) = self.error.clone() {
            let modal = egui::Modal::new(egui::Id::unique("error")).show(ui.ctx(), |ui| {
                ui.set_max_width(420.0);
                ui.heading("TORCH");
                ui.label(text);
                ui.add_space(8.0);
                ui.button("Close").clicked()
            });
            if modal.inner || modal.should_close() {
                self.error = None;
            }
        }
    }

    /// Stop a run after its current step and keep its last frame.
    pub fn close(&mut self) {
        if let Some(runner) = self.runner.take() {
            runner.pause();
            runner.join();
        }
    }
}

fn condition_name(kind: Boundary) -> &'static str {
    match kind {
        Boundary::Outflow => "Outflow",
        Boundary::Wall => "Slip wall",
        Boundary::Periodic => "Periodic",
        Boundary::Inflow => "Prescribed inflow",
        Boundary::PressureOutlet => "Pressure outlet",
        Boundary::StagnationInlet => "Reservoir inlet",
    }
}

impl eframe::App for Desktop {
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        self.draw(ui);
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.close();
    }
}

/// Flat light look shared with the other TORCH desktops.
fn style(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Light);
    ctx.style_mut_of(egui::Theme::Light, |style| {
        style.spacing.item_spacing = [8.0, 6.0].into();
        style.spacing.button_padding = [8.0, 4.0].into();
        let v = &mut style.visuals;
        (v.panel_fill, v.window_fill) = (PAPER, PAPER);
        v.override_text_color = Some(INK);
        v.selection.bg_fill = Color32::from_rgb(240, 205, 190);
        v.selection.stroke.color = ACCENT;
        for widget in
            [&mut v.widgets.inactive, &mut v.widgets.hovered, &mut v.widgets.active, &mut v.widgets.open]
        {
            (widget.bg_fill, widget.weak_bg_fill) = (Color32::WHITE, Color32::WHITE);
            widget.bg_stroke = egui::Stroke::new(1.0, LINE);
        }
        v.widgets.inactive.bg_fill = LINE;
        v.widgets.hovered.bg_stroke.color = ACCENT;
    });
}

/// Open the window, optionally with a checkpoint or recorded series.
pub fn launch(file: Option<PathBuf>) -> Result<()> {
    let mut desktop = Desktop::default();
    if let Some(path) = file {
        desktop.load(&path)?;
    }
    let icon = eframe::icon_data::from_png_bytes(include_bytes!("icon.png")).expect("valid embedded icon");
    let viewport = egui::ViewportBuilder::default()
        .with_title("TORCH | Simulation Desktop")
        .with_app_id("torch-cfd")
        .with_inner_size([1420.0, 920.0])
        .with_min_inner_size([1000.0, 680.0])
        .with_icon(icon);
    let options = eframe::NativeOptions { viewport, renderer: eframe::Renderer::Glow, ..Default::default() };
    let create: eframe::AppCreator = Box::new(|context| {
        style(&context.egui_ctx);
        Ok(Box::new(desktop))
    });
    eframe::run_native("TORCH", options, create)
        .map_err(|e| Error::Io(format!("Cannot open the window: {e}")))
}
