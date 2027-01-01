//! Plots as resolution-independent scenes, shared by the desktop and by
//! SVG and PNG export.

use crate::analysis::riemann_reference;
use crate::error::{Error, Result, invalid};
use crate::output::atomic;
use crate::session::Simulation;
use crate::view::{Plane, View, plane, short};
use std::fmt::Write;
use std::path::Path;
use std::sync::LazyLock;

pub type Color = [u8; 3];
pub type Position = [f64; 2];

const INK: Color = [34, 34, 34];
const GRID: Color = [224, 224, 224];
const CURVE: Color = [31, 119, 180];
const TEXT: f64 = 13.0;

/// The viridis map from a polynomial fit by M. Zucker.
pub static VIRIDIS: LazyLock<[Color; 256]> = LazyLock::new(|| {
    const FIT: [[f64; 3]; 7] = [
        [0.2777273272, 0.0054073445, 0.3340998053],
        [0.1050930431, 1.4046135298, 1.3845901628],
        [-0.3308618287, 0.2148475595, 0.0950951630],
        [-4.6342304989, -5.7991009734, -19.3324409562],
        [6.2282699363, 14.1799333667, 56.6905526007],
        [4.7763849974, -13.7451453777, -65.3530326334],
        [-5.4354558559, 4.6458526122, 26.3124352495],
    ];
    std::array::from_fn(|i| {
        let t = i as f64 / 255.0;
        std::array::from_fn(|k| {
            let value = FIT.iter().rev().fold(0.0, |sum, row| sum * t + row[k]);
            (255.0 * value.clamp(0.0, 1.0)).round() as u8
        })
    })
});

#[derive(Clone, Copy, PartialEq)]
pub enum Anchor {
    Start,
    Middle,
    End,
}

/// A drawing primitive in points from the top left corner.
pub enum Shape {
    /// Cells with an index into [`VIRIDIS`], optionally outlined.
    Cells {
        corners: Vec<[Position; 4]>,
        colors: Vec<u8>,
        outline: bool,
    },
    Line {
        points: Vec<Position>,
        color: Color,
        width: f64,
        dashed: bool,
    },
    /// Markers of a curve.
    Dots {
        points: Vec<Position>,
        color: Color,
    },
    /// Text centered vertically at its position, or rotated upwards.
    Text {
        at: Position,
        text: String,
        anchor: Anchor,
        vertical: bool,
    },
}

/// Pixel rectangle and data limits of a plot, both `[x0, x1, y0, y1]`.
#[derive(Clone, Copy)]
pub struct Axes {
    pub area: [f64; 4],
    pub limits: [f64; 4],
}

impl Axes {
    pub fn place(&self, p: Position) -> Position {
        let ([x0, x1, y0, y1], [a0, a1, b0, b1]) = (self.area, self.limits);
        [x0 + (p[0] - a0) / (a1 - a0) * (x1 - x0), y1 - (p[1] - b0) / (b1 - b0) * (y1 - y0)]
    }

    /// Data coordinates of a pixel.
    pub fn read(&self, p: Position) -> Position {
        let ([x0, x1, y0, y1], [a0, a1, b0, b1]) = (self.area, self.limits);
        [a0 + (p[0] - x0) / (x1 - x0) * (a1 - a0), b0 + (y1 - p[1]) / (y1 - y0) * (b1 - b0)]
    }
}

pub struct Scene {
    pub size: Position,
    /// Shapes with the area they are clipped to.
    pub shapes: Vec<(Option<[f64; 4]>, Shape)>,
    /// The main plot, unless the view is spatial.
    pub main: Option<Axes>,
}

/// Round tick positions inside a range, and their spacing.
fn ticks(low: f64, high: f64, count: f64) -> (Vec<f64>, f64) {
    let raw = (high - low) / count;
    let power = 10f64.powf(raw.log10().floor());
    let step = power * [1.0, 2.0, 5.0, 10.0].into_iter().find(|m| m * power >= raw * 0.999).unwrap_or(10.0);
    let first = (low / step - 1e-9).ceil() as i64;
    let last = (high / step + 1e-9).floor() as i64;
    ((first..=last).map(|i| i as f64 * step).collect(), step)
}

/// Tick texts and the power of ten they omit, if any.
fn tick_texts(values: &[f64], step: f64) -> (Vec<String>, Option<i32>) {
    let largest = values.iter().fold(step, |m, v| m.max(v.abs()));
    let power = largest.log10().floor() as i32;
    let scaled = !(-3..5).contains(&power);
    let scale = if scaled { 10f64.powi(power) } else { 1.0 };
    let digits = (-(step / scale).log10().floor()).max(0.0) as usize;
    let digits = digits.min(8);
    (values.iter().map(|v| format!("{:.digits$}", v / scale + 0.0)).collect(), scaled.then_some(power))
}

/// Widen an empty range so that it can be drawn.
fn range(values: impl Iterator<Item = f64>) -> [f64; 2] {
    let [low, high] =
        values.fold([f64::INFINITY, f64::NEG_INFINITY], |[low, high], v| [low.min(v), high.max(v)]);
    if high - low > 1e-12 * high.abs().max(low.abs()) {
        return [low, high];
    }
    let margin = 1e-9 * low.abs().max(1.0);
    [low - margin, high + margin]
}

impl Scene {
    fn add(&mut self, shape: Shape) {
        self.shapes.push((None, shape));
    }

    fn line(&mut self, points: &[Position], color: Color, width: f64) {
        self.add(Shape::Line { points: points.to_vec(), color, width, dashed: false });
    }

    fn text(&mut self, at: Position, text: impl Into<String>, anchor: Anchor) {
        self.add(Shape::Text { at, text: text.into(), anchor, vertical: false });
    }

    fn vertical_text(&mut self, at: Position, text: impl Into<String>) {
        self.add(Shape::Text { at, text: text.into(), anchor: Anchor::Middle, vertical: true });
    }

    fn frame(&mut self, [x0, x1, y0, y1]: [f64; 4]) {
        self.line(&[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], INK, 1.0);
    }

    /// Frame, ticks and labels around a plot.
    fn decorate(&mut self, axes: &Axes, labels: [&str; 2], grid: bool) {
        let [x0, x1, y0, y1] = axes.area;
        let [a0, a1, b0, b1] = axes.limits;
        let (values, step) = ticks(a0, a1, ((x1 - x0) / 80.0).clamp(2.0, 9.0));
        let (texts, power) = tick_texts(&values, step);
        for (v, text) in values.iter().zip(texts) {
            let x = axes.place([*v, b0])[0];
            if grid {
                self.shapes.insert(
                    0,
                    (
                        None,
                        Shape::Line {
                            points: vec![[x, y0], [x, y1]],
                            color: GRID,
                            width: 1.0,
                            dashed: false,
                        },
                    ),
                );
            }
            self.line(&[[x, y1], [x, y1 + 4.0]], INK, 1.0);
            self.text([x, y1 + 13.0], text, Anchor::Middle);
        }
        if let Some(power) = power {
            self.text([x1, y1 + 29.0], format!("×1e{power}"), Anchor::End);
        }
        let (values, step) = ticks(b0, b1, ((y1 - y0) / 45.0).clamp(2.0, 8.0));
        let (texts, power) = tick_texts(&values, step);
        for (v, text) in values.iter().zip(texts) {
            let y = axes.place([a0, *v])[1];
            if grid {
                self.shapes.insert(
                    0,
                    (
                        None,
                        Shape::Line {
                            points: vec![[x0, y], [x1, y]],
                            color: GRID,
                            width: 1.0,
                            dashed: false,
                        },
                    ),
                );
            }
            self.line(&[[x0 - 4.0, y], [x0, y]], INK, 1.0);
            self.text([x0 - 7.0, y], text, Anchor::End);
        }
        if let Some(power) = power {
            self.text([x0, y0 - 9.0], format!("×1e{power}"), Anchor::Start);
        }
        self.frame(axes.area);
        self.text([0.5 * (x0 + x1), y1 + 30.0], labels[0], Anchor::Middle);
        self.vertical_text([x0 - 52.0, 0.5 * (y0 + y1)], labels[1]);
    }

    /// Profile with markers and an optional dashed reference.
    fn profile(
        &mut self,
        area: [f64; 4],
        p: &Plane,
        exact: Option<&[Position]>,
        window: Option<[f64; 4]>,
    ) -> Axes {
        let curves = || p.profile.iter().chain(exact.unwrap_or_default());
        let [a0, a1] = range(curves().map(|q| q[0]));
        let [b0, b1] = range(curves().map(|q| q[1]));
        let margin = 0.05 * (b1 - b0);
        let axes = Axes { area, limits: window.unwrap_or([a0, a1, b0 - margin, b1 + margin]) };
        self.decorate(&axes, [&p.profile_label, &p.field_label], true);
        let place = |points: &[Position]| points.iter().map(|q| axes.place(*q)).collect::<Vec<_>>();
        let points = place(&p.profile);
        if points.len() as f64 <= 0.25 * (area[1] - area[0]) {
            self.shapes.push((Some(area), Shape::Dots { points: points.clone(), color: CURVE }));
        }
        self.shapes.push((Some(area), Shape::Line { points, color: CURVE, width: 1.6, dashed: false }));
        if let Some(exact) = exact {
            self.shapes.push((
                Some(area),
                Shape::Line { points: place(exact), color: INK, width: 1.3, dashed: true },
            ));
            for (i, (text, color, dashed)) in
                [("TORCH", CURVE, false), ("Exact Riemann", INK, true)].into_iter().enumerate()
            {
                let y = area[2] + 16.0 + 18.0 * i as f64;
                let x = area[1] - 130.0;
                self.add(Shape::Line { points: vec![[x, y], [x + 26.0, y]], color, width: 1.6, dashed });
                self.text([x + 32.0, y], text, Anchor::Start);
            }
        }
        axes
    }

    fn color_bar(&mut self, [x0, x1, y0, y1]: [f64; 4], [low, high]: [f64; 2], label: &str) {
        let edge = |i: usize| y1 + (y0 - y1) * i as f64 / 256.0;
        let cell = |i: usize| [[x0, edge(i)], [x1, edge(i)], [x1, edge(i + 1)], [x0, edge(i + 1)]];
        self.add(Shape::Cells {
            corners: (0..256).map(cell).collect(),
            colors: (0..=255).collect(),
            outline: false,
        });
        self.frame([x0, x1, y0, y1]);
        // Nearly constant fields need their offset in the labels.
        let (values, step) = ticks(low, high, ((y1 - y0) / 45.0).clamp(2.0, 8.0));
        let (texts, power) = tick_texts(&values, step);
        for (v, text) in values.iter().zip(texts) {
            let y = y1 - (v - low) / (high - low) * (y1 - y0);
            self.line(&[[x1, y], [x1 + 4.0, y]], INK, 1.0);
            self.text([x1 + 7.0, y], text, Anchor::Start);
        }
        if let Some(power) = power {
            self.text([x0, y0 - 9.0], format!("×1e{power}"), Anchor::Start);
        }
        self.vertical_text([x1 + 62.0, 0.5 * (y0 + y1)], label);
    }

    /// The slice in space, seen by an orthographic camera.
    fn spatial(
        &mut self,
        [x0, x1, y0, y1]: [f64; 4],
        p: &Plane,
        colors: Vec<u8>,
        camera: [f64; 2],
        outline: bool,
    ) {
        let [(sa, ca), (se, ce)] = camera.map(|a| a.to_radians().sin_cos());
        // Screen axes and depth of a point; z points up.
        let project = |q: &[f64; 3]| {
            let depth = q[0] * ca + q[1] * sa;
            ([q[1] * ca - q[0] * sa, q[2] * ce - depth * se], depth * ce + q[2] * se)
        };
        let limits = p.bounds;
        let widest = limits.iter().fold(0.0f64, |m, l| m.max(l[1] - l[0]));
        let corner = |bits: usize| -> [f64; 3] { std::array::from_fn(|k| limits[k][bits >> k & 1]) };
        let flat: Vec<Position> = (0..8).map(|b| project(&corner(b)).0).collect();
        let ([a0, a1], [b0, b1]) = (range(flat.iter().map(|q| q[0])), range(flat.iter().map(|q| q[1])));
        let scale = ((x1 - x0 - 120.0) / (a1 - a0)).min((y1 - y0 - 60.0) / (b1 - b0));
        let place = |q: Position| {
            [
                0.5 * (x0 + x1) + scale * (q[0] - 0.5 * (a0 + a1)),
                0.5 * (y0 + y1) - scale * (q[1] - 0.5 * (b0 + b1)),
            ]
        };
        for a in 0..8usize {
            for k in (0..3).filter(|k| a >> k & 1 == 0) {
                let b = a | 1 << k;
                self.line(&[place(flat[a]), place(flat[b])], GRID, 1.0);
            }
        }
        let depth = |v: &[[f64; 3]; 4]| v.iter().map(|q| project(q).1).sum::<f64>();
        let mut order: Vec<(f64, usize)> =
            p.vertices.iter().enumerate().map(|(i, v)| (depth(v), i)).collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        self.add(Shape::Cells {
            corners: order.iter().map(|&(_, i)| p.vertices[i].map(|q| place(project(&q).0))).collect(),
            colors: order.iter().map(|&(_, i)| colors[i]).collect(),
            outline,
        });
        let middle = place([0.5 * (a0 + a1), 0.5 * (b0 + b1)]);
        for (k, name) in ["x", "y", "z"].iter().enumerate() {
            if limits[k][1] - limits[k][0] < 1e-6 * widest {
                continue; // A 2D field has no extent along z.
            }
            // Label the lower edge of this direction nearest the camera,
            // and the leftmost vertical edge.
            let edges = (0..8usize).filter(|b| b >> k & 1 == 0 && (k == 2 || b >> 2 & 1 == 0));
            let key = |b: usize| {
                let m: [f64; 3] = std::array::from_fn(|j| 0.5 * (corner(b)[j] + corner(b | 1 << k)[j]));
                let (flat, depth) = project(&m);
                if k == 2 { -flat[0] } else { depth }
            };
            let b = edges.max_by(|&a, &b| key(a).total_cmp(&key(b))).unwrap();
            let (from, to) = (place(flat[b]), place(flat[b | 1 << k]));
            let center = [0.5 * (from[0] + to[0]), 0.5 * (from[1] + to[1])];
            let length = ((center[0] - middle[0]).powi(2) + (center[1] - middle[1]).powi(2)).sqrt().max(1.0);
            let away = |q: Position, distance: f64| {
                [0, 1].map(|j| q[j] + distance * (center[j] - middle[j]) / length)
            };
            self.line(&[from, to], INK, 1.0);
            for (q, text) in [from, to].into_iter().zip(limits[k].map(|v| short((v * 1e12).round() / 1e12))) {
                let q = [q[0] + 0.12 * (center[0] - q[0]), q[1] + 0.12 * (center[1] - q[1])];
                self.text(away(q, 16.0), text, Anchor::Middle);
            }
            self.text(away(center, 30.0), format!("{name} [m]"), Anchor::Middle);
        }
    }
}

/// Exact curve of a 1D Riemann preset for the shown field, if it has one.
fn exact_curve(session: &Simulation, view: &View, preset: &str) -> Result<Option<Vec<Position>>> {
    let c = &session.config;
    let component = match view.field.as_str() {
        "Density" => 0,
        "Pressure" => 2,
        name if name == format!("Velocity {}", c.coordinates()[0]) => 1,
        _ => return Ok(None),
    };
    let x: Vec<f64> = (0..1000).map(|i| c.origins_xyz[0] + c.lengths_xyz[0] * i as f64 / 999.0).collect();
    let exact = riemann_reference(session, preset, &x)?;
    Ok(Some(x.iter().zip(exact).map(|(x, e)| [*x, e[component]]).collect()))
}

/// Draw a session. `riemann` names the preset whose exact solution is
/// drawn over a 1D profile.
pub fn draw(session: &Simulation, view: &View, size: Position, riemann: Option<&str>) -> Result<Scene> {
    let p = plane(session, view)?;
    let c = &session.config;
    let [width, height] = size;
    let mut scene = Scene { size, shapes: vec![], main: None };
    let mut title = format!("{} | t={} s", p.title, short(session.time));
    if let Some(tree) = session.tree() {
        let _ = write!(title, " | {} leaves", tree.mesh.len());
    }
    let _ = write!(title, " | step {}", session.steps);
    if c.dimension == 1 {
        let exact = riemann.map(|name| exact_curve(session, view, name)).transpose()?.flatten();
        let area = [80.0, width - 24.0, 46.0, height - 48.0];
        scene.main = Some(scene.profile(area, &p, exact.as_deref(), view.window));
    } else {
        let [low, high] = range(p.values.iter().copied());
        let color = |v: &f64| (255.0 * (v - low) / (high - low)).round().clamp(0.0, 255.0) as u8;
        let colors: Vec<u8> = p.values.iter().map(color).collect();
        let outline = session.tree().is_some();
        let split = height - 0.24 * height;
        let mut area = [90.0, width - 130.0, 50.0, split - 62.0];
        if view.spatial {
            scene.spatial(area, &p, colors, view.camera, outline);
        } else {
            let corners = || p.map.iter().flatten();
            let ([a0, a1], [b0, b1]) = (range(corners().map(|q| q[0])), range(corners().map(|q| q[1])));
            if p.labels.iter().all(|label| label.ends_with("[m]")) {
                // One scale for both lengths, centered.
                let scale = ((area[1] - area[0]) / (a1 - a0)).min((area[3] - area[2]) / (b1 - b0));
                let (w, h) = (0.5 * scale * (a1 - a0), 0.5 * scale * (b1 - b0));
                let (x, y) = (0.5 * (area[0] + area[1]), 0.5 * (area[2] + area[3]));
                area = [x - w, x + w, y - h, y + h];
            }
            let axes = Axes { area, limits: view.window.unwrap_or([a0, a1, b0, b1]) };
            let corners = p.map.iter().map(|q| q.map(|q| axes.place(q))).collect();
            scene.shapes.push((Some(area), Shape::Cells { corners, colors, outline }));
            scene.decorate(&axes, [&p.labels[0], &p.labels[1]], false);
            scene.main = Some(axes);
        }
        scene.color_bar([area[1] + 16.0, area[1] + 34.0, area[2], area[3]], [low, high], &p.field_label);
        let below = [90.0, width - 24.0, split + 12.0, height - 46.0];
        scene.profile(below, &p, None, None);
        scene.text([0.5 * (below[0] + below[1]), below[2] - 12.0], "Slice centerline", Anchor::Middle);
    }
    scene.text([0.5 * width, 18.0], title, Anchor::Middle);
    Ok(scene)
}

impl Scene {
    pub fn to_svg(&self) -> String {
        let [width, height] = self.size;
        let mut clips: Vec<[f64; 4]> = vec![];
        let mut body = String::new();
        let hex = |c: Color| format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2]);
        let path = |points: &[Position]| {
            let mut text = String::new();
            for (i, [x, y]) in points.iter().enumerate() {
                let _ = write!(text, "{}{x:.2} {y:.2}", if i == 0 { 'M' } else { 'L' });
            }
            text
        };
        for (clip, shape) in &self.shapes {
            if let Some(area) = clip {
                let id = clips.iter().position(|c| c == area).unwrap_or_else(|| {
                    clips.push(*area);
                    clips.len() - 1
                });
                let _ = write!(body, "<g clip-path=\"url(#c{id})\">");
            }
            match shape {
                Shape::Cells { corners, colors, outline } => {
                    // One path per color keeps files of large maps small.
                    let mut paths = vec![String::new(); 256];
                    for (q, color) in corners.iter().zip(colors) {
                        paths[*color as usize] += &(path(q) + "Z");
                    }
                    for (color, path) in paths.iter().enumerate().filter(|(_, p)| !p.is_empty()) {
                        let fill = hex(VIRIDIS[color]);
                        let _ = writeln!(
                            body,
                            "<path fill=\"{fill}\" shape-rendering=\"crispEdges\" d=\"{path}\"/>"
                        );
                    }
                    if *outline {
                        let all: String = corners.iter().map(|q| path(q) + "Z").collect();
                        let _ = writeln!(
                            body,
                            "<path fill=\"none\" stroke=\"#000\" stroke-opacity=\"0.2\" stroke-width=\"0.5\" d=\"{all}\"/>"
                        );
                    }
                }
                Shape::Line { points, color, width, dashed } => {
                    let dash = if *dashed { " stroke-dasharray=\"6 4\"" } else { "" };
                    let _ = writeln!(
                        body,
                        "<path fill=\"none\" stroke=\"{}\" stroke-width=\"{width}\"{dash} d=\"{}\"/>",
                        hex(*color),
                        path(points)
                    );
                }
                Shape::Dots { points, color } => {
                    for [x, y] in points {
                        let _ = writeln!(
                            body,
                            "<circle cx=\"{x:.2}\" cy=\"{y:.2}\" r=\"2.6\" fill=\"{}\"/>",
                            hex(*color)
                        );
                    }
                }
                Shape::Text { at: [x, y], text, anchor, vertical } => {
                    let anchor = match anchor {
                        Anchor::Start => "start",
                        Anchor::Middle => "middle",
                        Anchor::End => "end",
                    };
                    let turn = if *vertical {
                        format!(" transform=\"rotate(-90 {x:.2} {y:.2})\"")
                    } else {
                        String::new()
                    };
                    let base = y + 0.35 * TEXT;
                    let _ = writeln!(
                        body,
                        "<text x=\"{x:.2}\" y=\"{base:.2}\" text-anchor=\"{anchor}\"{turn}>{text}</text>"
                    );
                }
            }
            if clip.is_some() {
                body += "</g>\n";
            }
        }
        let mut defs = String::new();
        for (id, [x0, x1, y0, y1]) in clips.iter().enumerate() {
            let (w, h) = (x1 - x0, y1 - y0);
            let _ = write!(
                defs,
                "<clipPath id=\"c{id}\"><rect x=\"{x0:.2}\" y=\"{y0:.2}\" width=\"{w:.2}\" height=\"{h:.2}\"/></clipPath>"
            );
        }
        format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {width} {height}\" width=\"{width}\" \
             height=\"{height}\" font-family=\"Ubuntu, 'DejaVu Sans', Arial, sans-serif\" font-size=\"{TEXT}\" \
             fill=\"{}\">\n<defs>{defs}</defs>\n<rect width=\"100%\" height=\"100%\" fill=\"#fff\"/>\n{body}</svg>\n",
            hex(INK)
        )
    }
}

/// Render an SVG at twice its size, independently of installed fonts.
fn rasterize(svg: &str) -> Result<Vec<u8>> {
    use resvg::{tiny_skia, usvg};
    let fail = |e: &dyn std::fmt::Display| Error::Io(format!("Cannot render the figure: {e}"));
    let fonts = usvg::FontdbResolver::new(|| {
        let mut fonts = usvg::fontdb::Database::new();
        fonts.load_font_data(epaint_default_fonts::UBUNTU_LIGHT.to_vec());
        let name = fonts.faces().next().expect("embedded font").families[0].0.clone();
        fonts.set_sans_serif_family(name);
        fonts
    });
    let resolvers = usvg::Resolvers { font: &fonts, ..Default::default() };
    let tree = usvg::Tree::from_str(svg, &usvg::Options::default(), &resolvers).map_err(|e| fail(&e))?;
    let size = tree.size();
    let (w, h) = ((2.0 * size.width()) as u32, (2.0 * size.height()) as u32);
    let mut image = tiny_skia::Pixmap::new(w, h).ok_or_else(|| fail(&"empty image"))?;
    resvg::render(&tree, tiny_skia::Transform::from_scale(2.0, 2.0), &mut image.as_mut());
    image.encode_png().map_err(|e| fail(&e))
}

/// Write a figure as PNG or SVG by its suffix.
pub fn export(path: &Path, session: &Simulation, view: &View, riemann: Option<&str>) -> Result<()> {
    let size = [800.0, if session.config.dimension > 1 { 700.0 } else { 400.0 }];
    let svg = draw(session, view, size, riemann)?.to_svg();
    let content = match path.extension().and_then(|e| e.to_str()) {
        Some("svg") => svg.into_bytes(),
        Some("png") => rasterize(&svg)?,
        _ => return invalid("Figures require a .png or .svg path"),
    };
    atomic(path, |temporary| Ok(std::fs::write(temporary, content)?))
}
