//! Fields of a session on a line, a plane or a slice.

use crate::config::{Config, Geometry};
use crate::error::{Result, invalid};
use crate::geometry::{Corner, indices, map_point};
use crate::physics::{kinetic_energy, primitive};
use crate::session::{Grid, Simulation};

/// What to show of a session.
#[derive(Debug, Clone, PartialEq)]
pub struct View {
    pub field: String,
    /// Slice direction and index of 3D sessions; the middle by default.
    pub normal: usize,
    pub index: Option<usize>,
    /// Draw the slice in space instead of as a flat map.
    pub spatial: bool,
    /// Azimuth and elevation of the spatial view, in degrees.
    pub camera: [f64; 2],
    /// Limits `[x0, x1, y0, y1]` of a zoomed plot.
    pub window: Option<[f64; 4]>,
}

impl Default for View {
    fn default() -> Self {
        Self {
            field: "Pressure".into(),
            normal: 2,
            index: None,
            spatial: false,
            camera: [-60.0, 30.0],
            window: None,
        }
    }
}

/// A number with six significant digits and no padding.
pub fn short(value: f64) -> String {
    if value != 0.0 && !(1e-4..1e6).contains(&value.abs()) {
        let text = format!("{value:.5e}");
        let (digits, power) = text.split_once('e').unwrap_or((&text, "0"));
        return format!("{}e{power}", digits.trim_end_matches('0').trim_end_matches('.'));
    }
    let whole = value.abs().max(1e-4).log10().floor() as i32;
    let text = format!("{value:.*}", (5 - whole).max(0) as usize);
    if text.contains('.') { text.trim_end_matches('0').trim_end_matches('.').into() } else { text }
}

/// Cell values with their outlines and a profile through the middle.
pub struct Plane {
    pub values: Vec<f64>,
    /// Corners of each cell in space and on the flat map.
    pub vertices: Vec<[Corner; 4]>,
    pub map: Vec<[[f64; 2]; 4]>,
    pub profile: Vec<[f64; 2]>,
    /// Box of the whole domain in space, or of the plane in 2D.
    pub bounds: [[f64; 2]; 3],
    /// Labels of the map axes and of the profile axis.
    pub labels: [String; 2],
    pub profile_label: String,
    pub field_label: String,
    pub title: String,
}

/// Names of the fields a session offers.
pub fn field_names(c: &Config) -> Vec<String> {
    let mut names: Vec<String> = ["Pressure", "Density", "Speed"].map(String::from).to_vec();
    names.extend(c.coordinates().iter().map(|a| format!("Velocity {a}")));
    if c.amr.is_some() {
        names.extend(["Refinement level", "Cell volume"].map(String::from));
    }
    if c.reactive {
        names.push("Temperature".into());
    }
    names.extend(
        ["Reactant fraction", "Induction fraction"].iter().take(c.fractions()).map(|s| s.to_string()),
    );
    names
}

fn field_label(name: &str) -> String {
    match name {
        "Pressure" => "Pressure [Pa]".into(),
        "Density" => "Density [kg/m³]".into(),
        "Reactant fraction" => "Unburned fraction".into(),
        "Temperature" => "Temperature [K]".into(),
        "Cell volume" => "Metric cell volume".into(),
        _ if name == "Speed" || name.starts_with("Velocity ") => format!("{name} [m/s]"),
        _ => name.into(),
    }
}

/// Function from a cell to the value of a field.
fn field<'a>(session: &'a Simulation, name: &str) -> Result<Box<dyn Fn(usize) -> f64 + 'a>> {
    let c = &session.config;
    if !field_names(c).iter().any(|n| n == name) {
        return invalid(format!("Field '{name}' is unavailable in this simulation"));
    }
    let state = &session.state;
    let point = move |i: usize| {
        primitive(&state.point(i), if c.reactive { c.gas_gamma(state.q[0][i]) } else { c.gamma })
    };
    Ok(match (name, session.tree()) {
        ("Pressure", _) => Box::new(move |i| point(i)[4]),
        ("Density", _) => Box::new(move |i| state.u[0][i]),
        ("Speed", _) => Box::new(move |i| {
            let p = point(i);
            (p[1] * p[1] + p[2] * p[2] + p[3] * p[3]).sqrt()
        }),
        ("Temperature", _) => Box::new(move |i| {
            let u = state.point(i);
            let gas = c.chemistry.as_ref().unwrap();
            gas.temperature(u[0], u[4] - kinetic_energy(&u), state.q[0][i])
        }),
        ("Reactant fraction", _) => Box::new(move |i| state.q[0][i]),
        ("Induction fraction", _) => Box::new(move |i| state.q[1][i]),
        ("Refinement level", Some(tree)) => Box::new(move |i| tree.mesh.keys[i].level as f64),
        ("Cell volume", _) => Box::new(move |i| session.volume(i)),
        _ => {
            let k = c.coordinates().iter().position(|a| name.ends_with(&format!(" {a}"))).unwrap();
            Box::new(move |i| point(i)[k + 1])
        }
    })
}

fn unit(name: &str) -> &'static str {
    if name == "theta" || name == "phi" { "rad" } else { "m" }
}

/// Slices along one direction, counted in the finest cells.
pub fn slice_count(c: &Config, normal: usize) -> usize {
    c.counts_xyz[normal] << c.amr.as_ref().map_or(0, |a| a.max_level)
}

pub fn plane(session: &Simulation, view: &View) -> Result<Plane> {
    let c = &session.config;
    let d = c.dimension;
    let names = c.coordinates();
    let value = field(session, &view.field)?;
    let label = |k: usize| format!("{} [{}]", names[k], unit(names[k]));
    let adaptive = session.tree().is_some();
    let center = |i: usize, k: usize| {
        let (low, high) = session.cell_box(i);
        0.5 * (low[k] + high[k])
    };
    let mut out = Plane {
        values: vec![],
        vertices: vec![],
        map: vec![],
        profile: vec![],
        bounds: [[f64::INFINITY, f64::NEG_INFINITY]; 3],
        labels: [label(0), String::new()],
        profile_label: label(0),
        field_label: field_label(&view.field),
        title: match (adaptive, names[0]) {
            (true, _) => "Adaptive profile",
            (_, "r") => "Radial profile",
            _ => "Profile",
        }
        .into(),
    };
    let mut cells: Vec<usize> = (0..session.cells()).collect();
    let (mut axes, mut position) = ((0, 1), 0.0);
    if d == 3 {
        let n = view.normal;
        if n > 2 {
            return invalid("Select a valid slice axis");
        }
        let count = slice_count(c, n);
        let index = view.index.unwrap_or(count / 2);
        if index >= count {
            return invalid("Slice index is outside the mesh");
        }
        position = c.origins_xyz[n] + (index as f64 + 0.5) * c.lengths_xyz[n] / count as f64;
        match &session.grid {
            Grid::Adaptive(tree) => {
                let mesh = &tree.mesh;
                cells.retain(|&i| mesh.low[i][n] <= position && position < mesh.high[i][n]);
            }
            Grid::Uniform(_) => {
                let stride: usize = c.counts_xyz[..n].iter().product();
                cells.retain(|i| i / stride % c.counts_xyz[n] == index);
            }
        }
        axes = [(1, 2), (0, 2), (0, 1)][n];
        out.title = format!("{} = {} {}", names[n], short(position), unit(names[n]));
    } else if d == 2 {
        out.title = if adaptive { "Adaptive 2D field" } else { "2D field" }.into();
    }
    let (h, v) = axes;
    if d > 1 {
        out.labels = [label(h), label(v)];
        out.profile_label = label(h);
        // Curved 2D grids are drawn in physical coordinates.
        let physical = (d == 2 && c.geometry != Geometry::Cartesian)
            .then_some(if c.geometry == Geometry::Annular { [0, 1] } else { [0, 2] });
        if let Some(pair) = physical {
            out.labels = pair.map(|k| format!("{} [m]", ["x", "y", "z"][k]));
        }
        for &i in &cells {
            let (low, high) = session.cell_box(i);
            let logical = [(low[h], low[v]), (high[h], low[v]), (high[h], high[v]), (low[h], high[v])];
            let corners = logical.map(|(a, b)| {
                let mut x = [0.0; 3];
                if d == 3 {
                    x[view.normal] = position;
                }
                (x[h], x[v]) = (a, b);
                map_point(c, x)
            });
            out.map.push(match physical {
                Some([a, b]) => corners.map(|p| [p[a], p[b]]),
                None => logical.map(|(a, b)| [a, b]),
            });
            out.vertices.push(corners);
        }
        // Curved domains reach their extremes inside a side, so sample them.
        const SAMPLES: usize = 24;
        for i in indices(&[SAMPLES + 1, SAMPLES + 1, if d == 3 { SAMPLES + 1 } else { 1 }]) {
            let logical = |k: usize| c.origins_xyz[k] + c.lengths_xyz[k] * i[k] as f64 / SAMPLES as f64;
            let p = map_point(c, std::array::from_fn(|k| if k < d { logical(k) } else { 0.0 }));
            for (b, v) in out.bounds.iter_mut().zip(p) {
                *b = [b[0].min(v), b[1].max(v)];
            }
        }
        out.values = cells.iter().map(|&i| value(i)).collect();
        let middle = c.origins_xyz[v] + 0.5 * c.lengths_xyz[v];
        cells.retain(|&i| {
            let (low, high) = session.cell_box(i);
            low[v] <= middle && middle < high[v]
        });
    }
    cells.sort_by(|&a, &b| center(a, h).total_cmp(&center(b, h)));
    out.profile = cells.iter().map(|&i| [center(i, h), value(i)]).collect();
    Ok(out)
}
