//! VTK, XDMF and CSV files and append-only time series.

use crate::checkpoint::{self, upgrade_config};
use crate::config::{Config, Geometry};
use crate::error::{Result, invalid};
use crate::geometry::{Corner, cartesian_velocity, map_point};
use crate::session::{Grid, Simulation};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt::Write;
use std::path::{Path, PathBuf};

/// Write a temporary file next to `path` and rename it when complete.
pub fn atomic(path: &Path, write: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
    let folder = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    std::fs::create_dir_all(folder)?;
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let temporary = folder.join(format!(".{name}.{}.tmp", uuid::Uuid::new_v4()));
    let finish = || {
        std::fs::File::open(&temporary)?.sync_all()?;
        std::fs::rename(&temporary, path)
    };
    let result = write(&temporary).and_then(|()| Ok(finish()?));
    if result.is_err() {
        // Return the first error, not one from the cleanup.
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

fn write_text(path: &Path, text: &str) -> Result<()> {
    atomic(path, |temporary| Ok(std::fs::write(temporary, text)?))
}

/// Cell fields of every output format, in file order.
pub fn fields(session: &Simulation) -> Vec<(String, Vec<f64>)> {
    let c = &session.config;
    let (d, n) = (c.dimension, session.cells());
    let mut primitive = session.primitive();
    let mut out: Vec<_> = c.component_names().into_iter().zip(session.state.u.iter().cloned()).collect();
    let curved = (c.geometry != Geometry::Cartesian).then(|| {
        let boxes = session.boxes();
        let velocity = |i: usize| {
            let center = std::array::from_fn(|k| 0.5 * (boxes[i].0[k] + boxes[i].1[k]));
            let local = |k: usize| if k <= d { primitive[k][i] } else { 0.0 };
            cartesian_velocity(c, &center, &[0.0, local(1), local(2), local(3), 0.0])
        };
        (0..n).map(velocity).collect::<Vec<_>>()
    });
    out.push(("pressure".into(), primitive.pop().unwrap()));
    for (name, values) in c.coordinates().iter().zip(primitive.drain(1..)) {
        out.push((format!("velocity_{name}"), values));
    }
    let cartesian = curved.iter().flat_map(|velocity| {
        let component = |k: usize| velocity.iter().map(|v| v[k]).collect();
        (0..3).map(move |k| (format!("velocity_cartesian_{}", ["x", "y", "z"][k]), component(k)))
    });
    let species = ["lambda", "beta"].into_iter().map(String::from).zip(session.state.q.iter().cloned());
    if let Some(tree) = session.tree() {
        out.push(("refinement_level".into(), tree.mesh.keys.iter().map(|k| k.level as f64).collect()));
        out.push(("cell_volume".into(), tree.mesh.volumes.clone()));
        out.extend(species);
        out.extend(cartesian);
    } else {
        out.extend(cartesian);
        out.extend(species);
    }
    out
}

/// Corner offsets of a cell in VTK order.
fn corners(dimension: usize) -> &'static [[usize; 3]] {
    const ALL: [[usize; 3]; 8] =
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]];
    &ALL[..1 << dimension]
}

/// Connectivity, nodes per cell and mapped points. Uniform grids share
/// points; leaves own theirs.
pub fn cells_and_points(session: &Simulation) -> (Vec<i64>, usize, Vec<Corner>) {
    let c = &session.config;
    let corners = corners(c.dimension);
    let nodes = corners.len();
    match &session.grid {
        Grid::Adaptive(tree) => {
            let mesh = &tree.mesh;
            let point = |i: usize, o: &[usize; 3]| {
                let x = std::array::from_fn(|k| if o[k] == 1 { mesh.high[i][k] } else { mesh.low[i][k] });
                map_point(c, x)
            };
            let points: Vec<Corner> =
                (0..mesh.len()).flat_map(|i| corners.iter().map(move |o| point(i, o))).collect();
            ((0..points.len() as i64).collect(), nodes, points)
        }
        Grid::Uniform(metrics) => {
            let counts: Vec<usize> = c.counts_xyz.iter().map(|n| n + 1).collect();
            let position = |i: &[usize; 3]| {
                map_point(c, std::array::from_fn(|k| metrics.edges.get(k).map_or(0.0, |e| e[i[k]])))
            };
            let points = crate::geometry::indices(&counts).iter().map(position).collect();
            let stride = [1, counts[0], counts[0] * counts.get(1).unwrap_or(&1)];
            let node =
                |i: &[usize; 3], o: &[usize; 3]| (0..3).map(|k| (i[k] + o[k]) * stride[k]).sum::<usize>();
            let cells = crate::geometry::indices(&c.counts_xyz)
                .iter()
                .flat_map(|i| corners.iter().map(|o| node(i, o) as i64).collect::<Vec<_>>())
                .collect();
            (cells, nodes, points)
        }
    }
}

/// Shortest decimal text that reads back as the same numbers.
fn numbers<T: std::fmt::Debug>(values: impl IntoIterator<Item = T>) -> String {
    let mut text = String::new();
    for value in values {
        let _ = write!(text, "{value:?} ");
    }
    text.pop();
    text
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('"', "&quot;")
}

fn array(kind: &str, attributes: &str, text: &str) -> String {
    format!("<DataArray type=\"{kind}\" {attributes} format=\"ascii\">{text}</DataArray>\n")
}

/// File suffix of the VTK format that fits the session's mesh.
pub fn vtk_suffix(session: &Simulation) -> &'static str {
    match (&session.grid, session.config.geometry) {
        (Grid::Adaptive(_), _) => "vtu",
        (_, Geometry::Cartesian) => "vtr",
        _ => "vts",
    }
}

fn suffix(path: &Path) -> String {
    path.extension().unwrap_or_default().to_string_lossy().to_lowercase()
}

/// Cell-centered VTK XML: `.vtr`, `.vts` or `.vtu` by mesh type.
pub fn write_vtk(path: &Path, session: &Simulation) -> Result<()> {
    let expected = vtk_suffix(session);
    if suffix(path) != expected {
        return invalid(format!("VTK output of this mesh requires a .{expected} path"));
    }
    let c = &session.config;
    let cells: String = fields(session)
        .iter()
        .map(|(name, v)| array("Float64", &format!("Name=\"{name}\""), &numbers(v)))
        .collect();
    let cells = format!("<CellData Scalars=\"rho\">\n{cells}</CellData>\n");
    let time = array("Float64", "Name=\"TimeValue\" NumberOfTuples=\"1\"", &numbers([session.time]));
    let extent =
        (0..3).map(|k| format!("0 {}", c.counts_xyz.get(k).unwrap_or(&0))).collect::<Vec<_>>().join(" ");
    let (connectivity, nodes, points) = cells_and_points(session);
    let points_text = || array("Float64", "NumberOfComponents=\"3\"", &numbers(points.iter().flatten()));
    let (kind, whole, piece, mesh) = match &session.grid {
        Grid::Adaptive(tree) => {
            let n = tree.mesh.len();
            let code = [3, 9, 12][c.dimension - 1];
            let mesh = format!(
                "<Points>\n{}</Points>\n<Cells>\n{}{}{}</Cells>\n",
                points_text(),
                array("Int64", "Name=\"connectivity\"", &numbers(connectivity)),
                array("Int64", "Name=\"offsets\"", &numbers((1..=n).map(|i| i * nodes))),
                array("UInt8", "Name=\"types\"", &numbers(vec![code; n])),
            );
            let piece = format!("NumberOfPoints=\"{}\" NumberOfCells=\"{n}\"", points.len());
            ("UnstructuredGrid", String::new(), piece, mesh)
        }
        Grid::Uniform(metrics) => {
            let whole = format!(" WholeExtent=\"{extent}\"");
            let piece = format!("Extent=\"{extent}\"");
            if c.geometry == Geometry::Cartesian {
                let axis = |k: usize| {
                    let values = metrics.edges.get(k).map_or("0.0".into(), numbers);
                    array("Float64", &format!("Name=\"{}\"", ["x", "y", "z"][k]), &values)
                };
                let axes: String = (0..3).map(axis).collect();
                ("RectilinearGrid", whole, piece, format!("<Coordinates>\n{axes}</Coordinates>\n"))
            } else {
                ("StructuredGrid", whole, piece, format!("<Points>\n{}</Points>\n", points_text()))
            }
        }
    };
    let text = format!(
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n\
         <VTKFile type=\"{kind}\" version=\"1.0\" byte_order=\"LittleEndian\">\n<{kind}{whole}>\n\
         <FieldData>\n{time}</FieldData>\n<Piece {piece}>\n{cells}{mesh}</Piece>\n</{kind}>\n</VTKFile>\n"
    );
    write_text(path, &text)
}

/// One XDMF grid that refers to an HDF5 frame.
fn xdmf_grid(c: &Config, file: &str, time: Option<f64>, names: &[String], leaves: Option<usize>) -> String {
    let d = c.dimension;
    let nodes = 1usize << d;
    let cells = leaves.unwrap_or(c.cells());
    let points = leaves.map_or(c.counts_xyz.iter().map(|n| n + 1).product(), |n| n * nodes);
    let (file, stem) = (escape(file), escape(file.trim_end_matches(".h5")));
    let item = |shape: &str, kind: &str, path: &str| {
        format!(
            "<DataItem Dimensions=\"{shape}\" NumberType=\"{kind}\" Precision=\"8\" Format=\"HDF\">\
             {file}:/{path}</DataItem>\n"
        )
    };
    let mut text = format!("<Grid Name=\"{stem}\" GridType=\"Uniform\">\n");
    if let Some(time) = time {
        let _ = writeln!(text, "<Time Value=\"{time:?}\"/>");
    }
    let topology = ["Polyline", "Quadrilateral", "Hexahedron"][d - 1];
    let _ = write!(
        text,
        "<Topology TopologyType=\"{topology}\" NumberOfElements=\"{cells}\" NodesPerElement=\"{nodes}\">\n\
         {}</Topology>\n<Geometry GeometryType=\"XYZ\">\n{}</Geometry>\n",
        item(&format!("{cells} {nodes}"), "Int", "mesh/cells"),
        item(&format!("{points} 3"), "Float", "mesh/points"),
    );
    for name in names {
        let data = item(&cells.to_string(), "Float", &format!("fields/{name}"));
        let _ = write!(
            text,
            "<Attribute Name=\"{name}\" AttributeType=\"Scalar\" Center=\"Cell\">\n{data}</Attribute>\n"
        );
    }
    text + "</Grid>\n"
}

fn xdmf(content: &str) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n\
         <Xdmf Version=\"3.0\">\n<Domain>\n{content}</Domain>\n</Xdmf>\n"
    )
}

/// XDMF with an HDF5 file next to it that is also a checkpoint. Returns
/// the path of that file.
pub fn write_xdmf(path: &Path, session: &Simulation) -> Result<PathBuf> {
    if !["xdmf", "xmf"].contains(&suffix(path).as_str()) {
        return invalid("XDMF output requires .xdmf or .xmf");
    }
    let data = path.with_extension("h5");
    checkpoint::write(&data, session, true)?;
    let names: Vec<String> = fields(session).into_iter().map(|f| f.0).collect();
    let file = data.file_name().unwrap_or_default().to_string_lossy();
    let grid = xdmf_grid(&session.config, &file, None, &names, session.tree().map(|t| t.mesh.len()));
    write_text(path, &xdmf(&grid))?;
    Ok(data)
}

/// Cell centers, primitives and composition, one row per cell.
pub fn write_csv(path: &Path, session: &Simulation) -> Result<()> {
    let c = &session.config;
    let d = c.dimension;
    let labels = c.coordinates();
    let prefixed = |prefix: &str| labels.iter().map(|a| format!("{prefix}{a}")).collect::<Vec<_>>();
    let (boxes, p) = (session.boxes(), session.primitive());
    let along = |f: &dyn Fn(&(Corner, Corner), usize) -> f64| -> Vec<Vec<f64>> {
        (0..d).map(|k| boxes.iter().map(|b| f(b, k)).collect()).collect()
    };
    let mut names = prefixed("");
    let mut columns = along(&|b, k| 0.5 * (b.0[k] + b.1[k]));
    names.extend(["p".to_string(), "rho".to_string()]);
    columns.extend([p[d + 1].clone(), p[0].clone()]);
    names.extend(prefixed("u_"));
    columns.extend(p[1..=d].iter().cloned());
    if let Some(tree) = session.tree() {
        names.extend(prefixed("width_"));
        columns.extend(along(&|b, k| b.1[k] - b.0[k]));
        names.extend(["refinement_level".to_string(), "cell_volume".to_string()]);
        columns.push(tree.mesh.keys.iter().map(|k| k.level as f64).collect());
        columns.push(tree.mesh.volumes.clone());
    }
    names.extend(["lambda", "beta"].iter().take(session.state.q.len()).map(|s| s.to_string()));
    columns.extend(session.state.q.iter().cloned());
    let mut text = names.join(",") + "\n";
    for i in 0..session.cells() {
        for column in &columns {
            let _ = write!(text, "{:?},", column[i]);
        }
        text.pop();
        text.push('\n');
    }
    write_text(path, &text)
}

/// Write a session in the format that the file suffix names.
pub fn export(path: &Path, session: &Simulation) -> Result<()> {
    match suffix(path).as_str() {
        "vtr" | "vts" | "vtu" => write_vtk(path, session),
        "xdmf" | "xmf" => write_xdmf(path, session).map(drop),
        "h5" => checkpoint::write(path, session, false),
        "csv" => write_csv(path, session),
        _ => invalid("Choose CSV, HDF5, VTK or XDMF output"),
    }
}

#[derive(Serialize, Deserialize)]
struct Frame {
    time: f64,
    step: u64,
    stem: String,
    fields: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cell_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mesh_revision: Option<u64>,
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    schema_version: u32,
    run_id: String,
    formats: Vec<String>,
    config: Value,
    frames: Vec<Frame>,
}

/// Suffix of the manifest of a series prefix.
pub const MANIFEST: &str = ".series.json";

impl Manifest {
    /// Read a manifest and check its frames and their files.
    fn read(prefix: &Path, vtk_suffix: &str) -> Result<Self> {
        let text = std::fs::read_to_string(with_suffix(prefix, MANIFEST))?;
        let manifest: Self = serde_json::from_str(&text)?;
        if manifest.schema_version != 1 {
            return invalid("Unsupported output manifest version");
        }
        if manifest.frames.windows(2).any(|f| f[1].time <= f[0].time || f[1].step <= f[0].step) {
            return invalid("Output series has nonmonotone frames");
        }
        for frame in &manifest.frames {
            if Path::new(&frame.stem).file_name() != Some(frame.stem.as_ref()) {
                return invalid("Invalid series frame path");
            }
            for format in &manifest.formats {
                let end = if format == "vtk" { vtk_suffix } else { "h5" };
                if !prefix.with_file_name(format!("{}.{end}", frame.stem)).is_file() {
                    return invalid("Output series references a missing frame");
                }
            }
        }
        Ok(manifest)
    }
}

/// A recorded series that can be replayed from its HDF5 frames.
pub struct Series {
    pub run_id: String,
    pub formats: Vec<String>,
    pub frames: Vec<PathBuf>,
}

impl Series {
    pub fn read(prefix: &Path) -> Result<Self> {
        // The mesh type, and so the VTK suffix, is in the configuration.
        let text = std::fs::read_to_string(with_suffix(prefix, MANIFEST))?;
        let config = serde_json::from_str::<Value>(&text)?["config"].take();
        let suffix = match (config.get("amr"), config.get("geometry")) {
            (Some(_), _) => "vtu",
            (_, Some(geometry)) if geometry != "cartesian" => "vts",
            _ => "vtr",
        };
        let Manifest { run_id, formats, frames, .. } = Manifest::read(prefix, suffix)?;
        if frames.is_empty() || !formats.iter().any(|f| f == "xdmf") {
            return invalid("Playback requires a series with HDF5/XDMF frames");
        }
        let frames = frames.iter().map(|f| prefix.with_file_name(format!("{}.h5", f.stem))).collect();
        Ok(Self { run_id, formats, frames })
    }
}

/// Appends immutable frames; the manifest holds only metadata.
pub struct SeriesWriter {
    prefix: PathBuf,
    suffix: &'static str,
    manifest: Manifest,
}

fn with_suffix(prefix: &Path, suffix: &str) -> PathBuf {
    let mut name = prefix.as_os_str().to_owned();
    name.push(suffix);
    name.into()
}

/// Configuration without the limits that a restart may extend.
fn comparable(c: &Config) -> Config {
    Config { t_end: 0.0, max_steps: 1, ..c.clone() }
}

impl SeriesWriter {
    pub fn new(prefix: impl Into<PathBuf>, session: &Simulation, formats: &[String]) -> Result<Self> {
        let prefix = prefix.into();
        let suffix = vtk_suffix(session);
        if formats.is_empty() || formats.iter().any(|f| f != "vtk" && f != "xdmf") {
            return invalid("Formats must be vtk and/or xdmf");
        }
        if !with_suffix(&prefix, MANIFEST).exists() {
            let manifest = Manifest {
                schema_version: 1,
                run_id: session.run_id.clone(),
                formats: formats.to_vec(),
                config: serde_json::to_value(&session.config)?,
                frames: vec![],
            };
            return Ok(Self { prefix, suffix, manifest });
        }
        let mut manifest = Manifest::read(&prefix, suffix)?;
        if manifest.run_id != session.run_id || manifest.formats != formats {
            return invalid("Output prefix belongs to another run or format selection");
        }
        let config = upgrade_config(&manifest.config, session.tree().is_some())?;
        if comparable(&config) != comparable(&session.config) {
            return invalid("Output series configuration mismatch");
        }
        manifest.config = serde_json::to_value(config)?;
        if manifest.frames.last().is_some_and(|f| f.time > session.time) {
            return invalid("Series is ahead of checkpoint; choose a new output prefix");
        }
        Ok(Self { prefix, suffix, manifest })
    }

    fn has(&self, format: &str) -> bool {
        self.manifest.formats.iter().any(|f| f == format)
    }

    /// Add the current state unless its time is already recorded.
    pub fn append(&mut self, session: &Simulation) -> Result<()> {
        let revision = session.tree().map(|t| t.revision);
        if let Some(last) = self.manifest.frames.last()
            && last.time == session.time
        {
            if last.step != session.steps || last.mesh_revision != revision {
                return invalid("Step or mesh changed at a recorded time; choose a new prefix");
            }
            return Ok(());
        }
        let name = self.prefix.file_name().unwrap_or_default().to_string_lossy();
        let stem = format!("{name}_{:08}", session.steps);
        let sibling = |end: &str| self.prefix.with_file_name(format!("{stem}.{end}"));
        if self.has("vtk") {
            write_vtk(&sibling(self.suffix), session)?;
        }
        if self.has("xdmf") {
            checkpoint::write(&sibling("h5"), session, true)?;
        }
        self.manifest.frames.push(Frame {
            time: session.time,
            step: session.steps,
            fields: fields(session).into_iter().map(|f| f.0).collect(),
            stem,
            cell_count: session.tree().map(|t| t.mesh.len()),
            mesh_revision: revision,
        });
        let frames = &self.manifest.frames;
        if self.has("vtk") {
            let set = |f: &Frame| {
                let file = escape(&format!("{}.{}", f.stem, self.suffix));
                format!("<DataSet timestep=\"{:?}\" group=\"\" part=\"0\" file=\"{file}\"/>\n", f.time)
            };
            let sets: String = frames.iter().map(set).collect();
            let text = format!(
                "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n\
                 <VTKFile type=\"Collection\" version=\"1.0\" byte_order=\"LittleEndian\">\n\
                 <Collection>\n{sets}</Collection>\n</VTKFile>\n"
            );
            write_text(&with_suffix(&self.prefix, ".pvd"), &text)?;
        }
        if self.has("xdmf") {
            let grid = |f: &Frame| {
                xdmf_grid(&session.config, &format!("{}.h5", f.stem), Some(f.time), &f.fields, f.cell_count)
            };
            let grids: String = frames.iter().map(grid).collect();
            let collection = format!(
                "<Grid Name=\"TORCH\" GridType=\"Collection\" CollectionType=\"Temporal\">\n{grids}</Grid>\n"
            );
            write_text(&with_suffix(&self.prefix, ".xdmf"), &xdmf(&collection))?;
        }
        write_text(&with_suffix(&self.prefix, MANIFEST), &serde_json::to_string(&self.manifest)?)
    }
}
