//! Portable HDF5 checkpoints; see `spec/checkpoint.md`.

use crate::chemistry::Chemistry;
use crate::config::{Boundary, Config, Face};
use crate::error::{Error, Result, invalid};
use crate::exec::Exec;
use crate::geometry::Metrics;
use crate::mesh::{Key, LeafMesh};
use crate::output::{atomic, cells_and_points, fields};
use crate::session::{Grid, Simulation, Tree, check_fractions};
use crate::transport::State;
use hdf5_pure::{File, FileBuilder, GroupBuilder, NumericKind};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::path::Path;

const FORMAT: &str = "TORCH checkpoint";
const FAMILY: &str = "3.0";
const UNIFORM_LAYOUT: &str = "x-fastest";
const LEAF_LAYOUT: &str = "leaf-level-z-y-x";
const MAX_METADATA: usize = 1_000_000;
const CHUNK: usize = 1 << 17;

/// Metadata without the configuration, which old files store differently.
#[derive(Serialize, Deserialize)]
struct Metadata {
    format: String,
    schema_version: u32,
    solver_version: String,
    geometry: String,
    units: String,
    layout: String,
    config: Value,
    run_id: String,
    time: f64,
    steps: u64,
    initial_integral: Vec<f64>,
    boundary_integral: Vec<f64>,
    source_integral: Vec<f64>,
    current_integral: Vec<f64>,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    tree: Option<TreeMetadata>,
}

#[derive(Serialize, Deserialize)]
struct TreeMetadata {
    cell_count: usize,
    regrids: u64,
    mesh_revision: u64,
    budget_limited: bool,
}

fn hdf<E: std::fmt::Display>(error: E) -> Error {
    Error::Invalid(format!("Invalid or incomplete TORCH checkpoint: {error}"))
}

/// Write `data` with a checksum, as every implementation does.
fn put(group: &mut GroupBuilder, name: &str, data: &[f64]) {
    let n = data.len() as u64;
    let chunk = data.len().min(CHUNK) as u64;
    group.create_dataset(name).with_data(data).with_shape(&[n]).with_chunks(&[chunk]).with_fletcher32();
}

fn put_integers(group: &mut GroupBuilder, name: &str, data: &[i64]) {
    let n = data.len() as u64;
    let chunk = data.len().min(CHUNK) as u64;
    group.create_dataset(name).with_data(data).with_shape(&[n]).with_chunks(&[chunk]).with_fletcher32();
}

/// Names of the stored state vectors.
fn state_names(c: &Config) -> Vec<String> {
    let species = ["lambda", "beta"].iter().take(c.fractions()).map(|s| s.to_string());
    c.component_names().into_iter().chain(species).collect()
}

/// Replace a checkpoint atomically. `visualization` adds the mesh and the
/// fields that XDMF refers to.
pub fn write(path: &Path, session: &Simulation, visualization: bool) -> Result<()> {
    let c = &session.config;
    if !session.state.physical() {
        return invalid("Cannot save a nonphysical state");
    }
    let tree = session.tree();
    let metadata = Metadata {
        format: FORMAT.into(),
        schema_version: if tree.is_some() { 3 } else { 2 },
        solver_version: FAMILY.into(),
        geometry: c.geometry.to_string(),
        units: "SI".into(),
        layout: if tree.is_some() { LEAF_LAYOUT } else { UNIFORM_LAYOUT }.into(),
        config: serde_json::to_value(c)?,
        run_id: session.run_id.clone(),
        time: session.time,
        steps: session.steps,
        initial_integral: session.initial_integral.clone(),
        boundary_integral: session.boundary_integral.clone(),
        source_integral: session.source_integral.clone(),
        current_integral: session.integral(),
        tree: tree.map(|t| TreeMetadata {
            cell_count: t.mesh.len(),
            regrids: t.regrids,
            mesh_revision: t.revision,
            budget_limited: t.budget_limited,
        }),
    };
    let text = serde_json::to_vec(&metadata)?;
    let mut file = FileBuilder::new();
    file.create_dataset("metadata").with_data(text.as_slice()).with_shape(&[text.len() as u64]);
    let mut group = file.create_group("state");
    for (name, data) in state_names(c).iter().zip(session.state.u.iter().chain(&session.state.q)) {
        put(&mut group, name, data);
    }
    file.add_group(group.finish());
    if tree.is_some() || visualization {
        let mut group = file.create_group("mesh");
        if let Some(t) = tree {
            let levels: Vec<i64> = t.mesh.keys.iter().map(|k| k.level as i64).collect();
            let indices: Vec<i64> =
                t.mesh.keys.iter().flat_map(|k| k.index[..c.dimension].iter().copied()).collect();
            put_integers(&mut group, "levels", &levels);
            put_integers(&mut group, "indices", &indices);
        }
        if visualization {
            let (cells, nodes, points) = cells_and_points(session);
            let points: Vec<f64> = points.concat();
            group.create_dataset("points").with_data(&points).with_shape(&[points.len() as u64 / 3, 3]);
            let shape = [(cells.len() / nodes) as u64, nodes as u64];
            group.create_dataset("cells").with_data(&cells).with_shape(&shape);
        }
        file.add_group(group.finish());
    }
    if visualization {
        let mut group = file.create_group("fields");
        for (name, data) in fields(session) {
            group.create_dataset(&name).with_data(&data).with_shape(&[data.len() as u64]);
        }
        file.add_group(group.finish());
    }
    atomic(path, |temporary| file.write(temporary).map_err(|e| Error::Io(e.to_string())))
}

/// Convert a configuration of any earlier version to the current one.
///
/// Old Cartesian files without face conditions used a removed HLLC
/// kernel and continue with HLLC; all others used Rusanov and keep it.
pub fn upgrade_config(config: &Value, adaptive: bool) -> Result<Config> {
    let Value::Object(mut c) = config.clone() else {
        return invalid("Checkpoint configuration must be an object");
    };
    let dimension = c.get("dimension").and_then(Value::as_u64).unwrap_or(0) as usize;
    for key in ["counts_xyz", "lengths_xyz", "origins_xyz", "boundaries_xyz"] {
        if let Some(value) = c.get_mut(key)
            && !value.is_array()
        {
            *value = json!([value.take()]);
        }
    }
    let curved = c.get("geometry").is_some_and(|g| g != "cartesian");
    let flux = if adaptive || curved || c.contains_key("face_boundaries") { "rusanov" } else { "hllc" };
    c.entry("flux").or_insert(flux.into());
    if !c.contains_key("face_boundaries")
        && let Some(Value::Array(names)) = c.get("boundaries_xyz")
    {
        let faces = names.iter().map(|name| legacy_faces(name, &c)).collect::<Result<Vec<_>>>()?;
        c.insert("face_boundaries".into(), serde_json::to_value(faces.concat())?);
    }
    c.entry("geometry").or_insert("cartesian".into());
    c.entry("origins_xyz").or_insert(json!(vec![0.0; dimension]));
    for key in ["boundaries_xyz", "inlet_primitive", "controller", "variant", "wavespeed"] {
        c.remove(key);
    }
    let mut config: Config = serde_json::from_value(Value::Object(c)).map_err(hdf)?;
    if config.reactive && config.chemistry.is_none() {
        config.chemistry = Some(Chemistry::legacy());
    }
    config.validate()?;
    Ok(config)
}

fn legacy_faces(name: &Value, c: &Map<String, Value>) -> Result<[Face; 2]> {
    let kind = match name.as_str().unwrap_or_default() {
        "Open" => Boundary::Outflow,
        "Reflective" => Boundary::Wall,
        "Periodic" => Boundary::Periodic,
        "Inflow" => Boundary::Inflow,
        other => other.parse().map_err(hdf)?,
    };
    let mut low = Face::new(kind);
    if kind != Boundary::Inflow {
        return Ok([low.clone(), low]);
    }
    low.primitive = match c.get("inlet_primitive") {
        Some(p) => Some(serde_json::from_value(p.clone())?),
        None => Some(vec![1.0, 0.0, 100.0, 101325.0]),
    };
    Ok([low, Face::new(Boundary::Outflow)])
}

/// Read and check a checkpoint of any readable version.
pub fn read(path: &Path) -> Result<Simulation> {
    let file = File::open(path).map_err(hdf)?;
    let raw = file.dataset("metadata").map_err(hdf)?;
    let size: u64 = raw.shape().map_err(hdf)?.iter().product();
    if raw.datatype().map_err(hdf)?.numeric_kind() != Some(NumericKind::U8) || size as usize > MAX_METADATA {
        return invalid("Invalid checkpoint metadata encoding");
    }
    let meta: Metadata = serde_json::from_slice(&raw.read::<u8>().map_err(hdf)?).map_err(hdf)?;
    let adaptive = meta.schema_version == 3;
    let readable: &[(u32, &str)] = if adaptive {
        &[(3, "2.0"), (3, FAMILY)]
    } else {
        &[(1, "1.1"), (2, "1.2"), (2, "1.4"), (2, FAMILY)]
    };
    if meta.format != FORMAT
        || meta.units != "SI"
        || meta.layout != if adaptive { LEAF_LAYOUT } else { UNIFORM_LAYOUT }
        || !readable.contains(&(meta.schema_version, meta.solver_version.as_str()))
    {
        return invalid("Unsupported checkpoint schema, solver version, layout or units");
    }
    let modern = ["geometry", "origins_xyz", "face_boundaries"];
    if meta.schema_version == 1 && modern.iter().any(|k| meta.config.get(k).is_some()) {
        return invalid("Schema 1 only supports legacy Cartesian configurations");
    }
    let config = upgrade_config(&meta.config, adaptive)?;
    if config.reactive && meta.config.get("chemistry").is_none() {
        eprintln!(
            "torch-rs: warning: this file predates v3.0. It keeps its original chemistry, whose heat \
             release is about ten times too high"
        );
    }
    let d = config.dimension;
    if meta.geometry != config.geometry.to_string() || adaptive != config.amr.is_some() {
        return invalid("Checkpoint geometry/configuration mismatch");
    }
    let n = match &meta.tree {
        Some(tree) if adaptive => tree.cell_count,
        None if adaptive => return invalid("Incomplete adaptive checkpoint metadata"),
        _ => config.cells(),
    };

    let dataset = |name: &str, kind: NumericKind, length: usize| {
        let data = file.dataset(name).map_err(hdf)?;
        if data.datatype().map_err(hdf)?.numeric_kind() != Some(kind)
            || data.shape().map_err(hdf)? != [length as u64]
        {
            return invalid("Checkpoint dataset has incompatible shape or precision");
        }
        Ok(data)
    };
    let mut found = file.group("state").and_then(|g| g.datasets()).map_err(hdf)?;
    let names = state_names(&config);
    let mut expected = names.clone();
    found.sort();
    expected.sort();
    if found != expected {
        return invalid("Unexpected or missing state datasets");
    }
    let load =
        |name: &String| dataset(&format!("state/{name}"), NumericKind::F64, n)?.read::<f64>().map_err(hdf);
    let mut u = names.iter().map(load).collect::<Result<Vec<_>>>()?;
    let q = u.split_off(d + 2);
    check_fractions(&config, &q, n)?;
    let state = State { u, q };

    let grid = match meta.tree {
        Some(tree) if adaptive => {
            let integers = |name: &str, length: usize| {
                dataset(name, NumericKind::I64, length)?.read::<i64>().map_err(hdf)
            };
            let (levels, indices) = (integers("mesh/levels", n)?, integers("mesh/indices", n * d)?);
            let min_level = config.amr.as_ref().unwrap().min_level as i64;
            let key = |(level, index): (&i64, &[i64])| Key {
                level: *level as u32,
                index: std::array::from_fn(|k| index.get(k).copied().unwrap_or(0)),
            };
            if levels.iter().any(|l| !(min_level..=8).contains(l)) {
                return invalid("Invalid adaptive leaf levels");
            }
            let keys: Vec<Key> = levels.iter().zip(indices.chunks(d)).map(key).collect();
            let mesh = LeafMesh::new(&config, keys.clone())?;
            if mesh.keys != keys || tree.mesh_revision > tree.regrids {
                return invalid("Noncanonical adaptive leaves or counters");
            }
            let TreeMetadata { regrids, mesh_revision: revision, budget_limited, .. } = tree;
            Grid::Adaptive(Tree { mesh, regrids, revision, budget_limited })
        }
        _ => Grid::Uniform(Metrics::new(&config)),
    };
    if meta.run_id.is_empty() || !(0.0..=config.t_end).contains(&meta.time) || meta.steps > config.max_steps {
        return invalid("Invalid checkpoint run identity, time or step counter");
    }
    let integrals =
        [&meta.initial_integral, &meta.boundary_integral, &meta.source_integral, &meta.current_integral];
    if integrals.iter().any(|v| v.len() != d + 2 || v.iter().any(|x| !x.is_finite())) {
        return invalid("Invalid integrated diagnostics");
    }
    if !state.physical() || meta.initial_integral[0] <= 0.0 {
        return invalid("Nonphysical checkpoint state");
    }
    let session = Simulation {
        config,
        grid,
        state,
        time: meta.time,
        steps: meta.steps,
        run_id: meta.run_id,
        initial_integral: meta.initial_integral,
        boundary_integral: meta.boundary_integral,
        source_integral: meta.source_integral,
        exec: Exec::default(),
    };
    let close = |(a, b): (&f64, &f64)| (a - b).abs() <= 1e-12 + 1e-12 * b.abs();
    if !meta.current_integral.iter().zip(&session.integral()).all(close) {
        return invalid("Checkpoint state/integral mismatch");
    }
    Ok(session)
}
