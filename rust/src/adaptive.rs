//! Finite volumes and regridding on adaptive leaf meshes.

use crate::boundary::ghost;
use crate::config::{Boundary, Config};
use crate::error::Result;
use crate::exec::Exec;
use crate::flux::{hllc, rusanov};
use crate::geometry::{Corner, metric_source, volume};
use crate::mesh::{Key, LeafMesh, child_offsets, dot};
use crate::physics::{Flux, Mix, Point, conservative, mixture_gamma, physical, primitive};
use crate::transport::{Rates, State};
use std::collections::BTreeMap;

/// Both sides of a face.
struct Sides {
    p: [Point; 2],
    gamma: [f64; 2],
    mix: [Mix; 2],
}

fn gamma(c: &Config, mix: &Mix) -> f64 {
    if c.reactive { mixture_gamma(mix[0]) } else { c.gamma }
}

/// Limited slopes of one leaf, `[direction][component]`.
type Gradient = [Point; 3];

struct Operator<'a> {
    mesh: &'a LeafMesh,
    c: &'a Config,
    exec: &'a Exec,
    cells: Vec<Point>,
}

impl<'a> Operator<'a> {
    fn new(mesh: &'a LeafMesh, state: &State, c: &'a Config, exec: &'a Exec) -> Self {
        let cells = exec.collect(mesh.len(), |i| primitive(&state.point(i), gamma(c, &state.mix(i))));
        Self { mesh, c, exec, cells }
    }

    fn direction(&self, face: usize) -> usize {
        self.mesh.ranges.iter().position(|r| r.contains(&face)).unwrap()
    }

    /// Constant states on both sides of every face.
    fn sides(&self, state: &State) -> Result<Vec<Sides>> {
        let side = |f: usize| {
            let face = &self.mesh.faces[f];
            let load = |i: usize| (self.cells[i], gamma(self.c, &state.mix(i)), state.mix(i));
            let (left, right) = match face.outside() {
                None => (load(face.left), load(face.right)),
                Some(high) => {
                    let inner = load(face.inner());
                    let outer = ghost(self.c, self.direction(f), high, &inner.0, inner.1, inner.2)?;
                    if high { (inner, outer) } else { (outer, inner) }
                }
            };
            Ok(Sides { p: [left.0, right.0], gamma: [left.1, right.1], mix: [left.2, right.2] })
        };
        self.exec.collect(self.mesh.faces.len(), side).into_iter().collect()
    }

    /// Least-squares slopes with a cellwise extrema limiter.
    fn gradients(
        &self,
        values: impl Fn(usize) -> Point + Sync + Send,
        faces: impl Fn(usize) -> [Point; 2] + Sync + Send,
    ) -> Vec<Gradient> {
        let mesh = self.mesh;
        self.exec.collect(mesh.len(), |leaf| {
            let value = values(leaf);
            let (mut low, mut high) = (value, value);
            let mut vector = [[0.0; 5]; 3];
            for &(f, on_right) in mesh.faces_of(leaf) {
                let [left, right] = faces(f);
                let other = if on_right { &left } else { &right };
                let delta = &mesh.faces[f].displacement;
                let scale = 1.0 / dot(delta, delta);
                for v in 0..5 {
                    low[v] = low[v].min(other[v]);
                    high[v] = high[v].max(other[v]);
                    for k in 0..3 {
                        vector[k][v] += delta[k] * scale * (right[v] - left[v]);
                    }
                }
            }
            let inverse = &mesh.inverse[leaf];
            let mut gradient = [[0.0; 5]; 3];
            for v in 0..5 {
                for i in 0..3 {
                    gradient[i][v] = (0..3).map(|j| inverse[i][j] * vector[j][v]).sum();
                }
                let mut theta = 1.0f64;
                for &(f, on_right) in mesh.faces_of(leaf) {
                    let offset = &mesh.faces[f].offset[on_right as usize];
                    let change: f64 = (0..3).map(|k| offset[k] * gradient[k][v]).sum();
                    if change.abs() > 1e-14 {
                        let allowed = if change >= 0.0 { high[v] - value[v] } else { low[v] - value[v] };
                        theta = theta.min(allowed / change);
                    }
                }
                gradient.iter_mut().for_each(|g| g[v] *= theta);
            }
            gradient
        })
    }

    /// States on both sides of every face after reconstruction.
    fn reconstruct(&self, sides: &mut Vec<Sides>) {
        let gradients = self.gradients(|i| self.cells[i], |f| sides[f].p);
        *sides = self.exec.collect(sides.len(), |f| {
            let face = &self.mesh.faces[f];
            let Sides { mut p, gamma, mix } = Sides { ..copy(&sides[f]) };
            let increase = |p: &mut Point, leaf: usize, offset: &Corner| {
                for (v, x) in p.iter_mut().enumerate() {
                    *x += (0..3).map(|k| offset[k] * gradients[leaf][k][v]).sum::<f64>();
                }
            };
            if face.outside() != Some(false) {
                increase(&mut p[0], face.left, &face.offset[0]);
            }
            if face.outside() != Some(true) {
                increase(&mut p[1], face.right, &face.offset[1]);
            }
            // A wall reflects the reconstructed interior state.
            if let Some(high) = face.outside() {
                let k = self.direction(f);
                if self.c.face_boundaries[2 * k + high as usize].kind == Boundary::Wall {
                    let (inner, outer) = (!high as usize, high as usize);
                    p[outer] = p[inner];
                    p[outer][k + 1] *= -1.0;
                }
            }
            Sides { p, gamma, mix }
        });
    }

    fn states(&self, state: &State, first_order: bool) -> Result<Vec<Sides>> {
        let mut sides = self.sides(state)?;
        if !first_order && self.c.amr.as_ref().unwrap().order == 2 {
            self.reconstruct(&mut sides);
        }
        Ok(sides)
    }
}

fn copy(s: &Sides) -> Sides {
    Sides { p: s.p, gamma: s.gamma, mix: s.mix }
}

fn normal_flux<const N: usize>(kind: Flux, s: &Sides) -> Point {
    match kind {
        Flux::Hllc => hllc::<5, N>(s.p[0], s.p[1], s.gamma[0], s.gamma[1]),
        Flux::Rusanov => rusanov::<5, N>(s.p[0], s.p[1], s.gamma[0], s.gamma[1]),
    }
}

/// Spatial operator on leaves; see [`crate::uniform::rates`].
pub fn rates(mesh: &LeafMesh, state: &State, c: &Config, first_order: bool, exec: &Exec) -> Result<Rates> {
    let operator = Operator::new(mesh, state, c, exec);
    let sides = operator.states(state, first_order)?;
    let (n, d, nq) = (mesh.len(), c.dimension, state.q.len());
    let fluxes: Vec<(Point, Mix)> = exec.collect(mesh.faces.len(), |f| {
        let s = &sides[f];
        let flux = match operator.direction(f) {
            0 => normal_flux::<1>(c.flux, s),
            1 => normal_flux::<2>(c.flux, s),
            _ => normal_flux::<3>(c.flux, s),
        };
        let flux = flux.map(|v| v * mesh.faces[f].area);
        let upwind = &s.mix[(flux[0] < 0.0) as usize];
        (flux, upwind.map(|q| q * flux[0]))
    });
    let mut out = Rates::zero(d + 2, nq, n);
    let slot = |v: usize| if v <= d { v } else { 4 };
    for (face, (flux, _)) in mesh.faces.iter().zip(&fluxes) {
        if let Some(high) = face.outside() {
            let sign = if high { 1.0 } else { -1.0 };
            out.boundary.iter_mut().enumerate().for_each(|(v, b)| *b += sign * flux[slot(v)]);
        }
    }
    let change: Vec<(Point, Mix, Corner)> = exec.collect(n, |leaf| {
        let (mut u, mut q) = ([0.0; 5], [0.0; 2]);
        for &(f, on_right) in mesh.faces_of(leaf) {
            let sign = if on_right { 1.0 } else { -1.0 };
            u.iter_mut().zip(fluxes[f].0).for_each(|(u, v)| *u += sign * v);
            q.iter_mut().zip(fluxes[f].1).for_each(|(q, v)| *q += sign * v);
        }
        let inverse = 1.0 / mesh.volumes[leaf];
        let source = if c.geometry == crate::config::Geometry::Cartesian {
            [0.0; 3]
        } else {
            metric_source(c, &operator.cells[leaf], &mesh.divergence[leaf])
        };
        let mut u = u.map(|v| v * inverse);
        (0..3).for_each(|k| u[k + 1] += source[k]);
        (u, q.map(|v| v * inverse), source)
    });
    for (leaf, (u, q, source)) in change.iter().enumerate() {
        out.u.iter_mut().enumerate().for_each(|(v, o)| o[leaf] = u[slot(v)]);
        out.q.iter_mut().zip(q).for_each(|(o, q)| o[leaf] = *q);
        (0..d).for_each(|k| out.source[k + 1] += source[k] * mesh.volumes[leaf]);
    }
    Ok(out)
}

/// Largest stable global step from the reconstructed face speeds.
pub fn stable_step(mesh: &LeafMesh, state: &State, c: &Config, exec: &Exec) -> Result<f64> {
    let operator = Operator::new(mesh, state, c, exec);
    let sides = operator.states(state, false)?;
    let speeds: Vec<f64> = exec.collect(sides.len(), |f| {
        let (s, normal) = (&sides[f], operator.direction(f) + 1);
        let speed = |k: usize| s.p[k][normal].abs() + (s.gamma[k] * s.p[k][4] / s.p[k][0]).sqrt();
        speed(0).max(speed(1)) * mesh.faces[f].area
    });
    let rate = |leaf: usize| {
        let total: f64 = mesh.faces_of(leaf).iter().map(|&(f, _)| speeds[f]).sum();
        0.5 * total / mesh.volumes[leaf]
    };
    Ok(c.cfl / (0..mesh.len()).map(rate).fold(0.0, f64::max))
}

/// Outcome of a regrid; `changed` is `None` when the mesh stays.
pub struct Remeshed {
    pub changed: Option<(LeafMesh, State)>,
    pub budget_limited: bool,
}

/// Sibling coarsening and face-balanced refinement as one transaction.
///
/// Leaves are tagged by the largest normalized jump of density or pressure
/// across their faces, or by an explicit mask.
pub fn remesh(
    mesh: &LeafMesh,
    state: &State,
    c: &Config,
    refine: Option<&[bool]>,
    coarsen: bool,
    exec: &Exec,
) -> Result<Remeshed> {
    let amr = c.amr.as_ref().unwrap();
    let operator = Operator::new(mesh, state, c, exec);
    let sides = operator.sides(state)?;
    let jump = |f: usize| {
        let [a, b] = &sides[f].p;
        [0, 4]
            .map(|v| (a[v] - b[v]).abs() / (a[v].abs() + b[v].abs()).max(1e-14))
            .into_iter()
            .fold(0.0, f64::max)
    };
    let jumps = exec.collect(sides.len(), jump);
    let indicator: Vec<f64> = (0..mesh.len())
        .map(|leaf| mesh.faces_of(leaf).iter().map(|&(f, _)| jumps[f]).fold(0.0, f64::max))
        .collect();
    if refine.is_some_and(|mask| mask.len() != mesh.len()) {
        return crate::error::invalid("Refinement mask must match leaves");
    }
    let level = |leaf: usize| mesh.keys[leaf].level;
    let wanted = |leaf: usize| refine.map_or(indicator[leaf] > amr.refine_threshold, |mask| mask[leaf]);
    let mut tag: Vec<bool> = (0..mesh.len())
        .map(|i| (wanted(i) || level(i) < amr.min_level) && level(i) < amr.max_level)
        .collect();
    let interior: Vec<(usize, usize)> =
        mesh.faces.iter().filter(|f| f.outside().is_none()).map(|f| (f.left, f.right)).collect();
    // Refinement spreads to neighbors that would become two levels coarser.
    loop {
        let new = |i: usize, tag: &[bool]| level(i) + tag[i] as u32;
        let mut low = vec![];
        for &(i, j) in &interior {
            let (a, b) = (new(i, &tag), new(j, &tag));
            if a > b + 1 {
                low.push(j);
            } else if b > a + 1 {
                low.push(i);
            }
        }
        if low.is_empty() {
            break;
        }
        low.iter().for_each(|&i| tag[i] = true);
    }

    // Complete sibling groups whose removal keeps the 2:1 balance.
    let eligible =
        |i: usize| coarsen && level(i) > amr.min_level && !tag[i] && indicator[i] < amr.coarsen_threshold;
    let order = |k: &Key| (k.level, k.index[2], k.index[1], k.index[0]);
    let mut groups: BTreeMap<_, (Key, Vec<usize>)> = BTreeMap::new();
    for i in (0..mesh.len()).filter(|&i| eligible(i)) {
        let parent = mesh.keys[i].parent();
        groups.entry(order(&parent)).or_insert((parent, vec![])).1.push(i);
    }
    let children = 1usize << mesh.dimension;
    let mut group = vec![None; mesh.len()];
    for (key, (_, members)) in &groups {
        members.iter().for_each(|&i| group[i] = Some(*key));
    }
    groups.retain(|_, (_, members)| members.len() == children);
    for &(i, j) in &interior {
        for (a, b) in [(i, j), (j, i)] {
            if let Some(key) = group[a]
                && group[a] != group[b]
                && level(b) + tag[b] as u32 > level(a)
            {
                groups.remove(&key);
            }
        }
    }
    let refined = tag.iter().filter(|t| **t).count();
    let count = mesh.len() + refined * (children - 1) - groups.len() * (children - 1);
    let budget_limited = count > amr.max_cells;
    if budget_limited {
        // Coarsening stays valid when refinements are deferred; capacity
        // never causes a partial or unbalanced mesh.
        tag.fill(false);
    }
    if groups.is_empty() && !tag.contains(&true) {
        return Ok(Remeshed { changed: None, budget_limited });
    }

    let mut leaves: Vec<(Key, Point, Mix)> = (0..mesh.len())
        .filter(|&i| !tag[i] && !group[i].is_some_and(|g| groups.contains_key(&g)))
        .map(|i| (mesh.keys[i], state.point(i), state.mix(i)))
        .collect();
    for (key, members) in groups.values() {
        let (mut u, mut q, mut total) = ([0.0; 5], [0.0; 2], 0.0);
        for &i in members {
            let (v, point, mix) = (mesh.volumes[i], state.point(i), state.mix(i));
            total += v;
            u.iter_mut().zip(point).for_each(|(u, p)| *u += p * v);
            q.iter_mut().zip(mix).for_each(|(q, m)| *q += point[0] * m * v);
        }
        leaves.push((*key, u.map(|v| v / total), q.map(|v| (v / u[0]).clamp(0.0, 1.0))));
    }
    if tag.contains(&true) {
        let gradients = (amr.order == 2).then(|| {
            let faces = |f: usize| [0, 1].map(|s| conservative(&sides[f].p[s], sides[f].gamma[s]));
            operator.gradients(|i| state.point(i), faces)
        });
        let offsets = child_offsets(mesh.dimension);
        for i in (0..mesh.len()).filter(|&i| tag[i]) {
            let keys: Vec<Key> = offsets.iter().map(|o| mesh.keys[i].child(o)).collect();
            let u = state.point(i);
            let values = match &gradients {
                Some(g) => prolong(mesh, c, i, &keys, &u, &g[i]),
                None => vec![u; children],
            };
            leaves.extend(keys.into_iter().zip(values).map(|(k, v)| (k, v, state.mix(i))));
        }
    }
    leaves.sort_unstable_by_key(|l| order(&l.0));
    let d = mesh.dimension;
    let component = |v: usize| leaves.iter().map(|l| l.1[if v <= d { v } else { 4 }]).collect();
    let fraction = |k: usize| leaves.iter().map(|l| l.2[k]).collect();
    let new = State { u: (0..d + 2).map(component).collect(), q: (0..state.q.len()).map(fraction).collect() };
    let mesh = LeafMesh::new(c, leaves.iter().map(|l| l.0).collect())?;
    Ok(Remeshed { changed: Some((mesh, new)), budget_limited })
}

/// Conservative linear states of the children of one leaf.
fn prolong(
    mesh: &LeafMesh,
    c: &Config,
    leaf: usize,
    keys: &[Key],
    u: &Point,
    gradient: &Gradient,
) -> Vec<Point> {
    let center = mesh.center(leaf);
    let (mut changes, mut weights) = (vec![], vec![]);
    for key in keys {
        let (mut low, mut high) = ([0.0; 3], [0.0; 3]);
        for k in 0..mesh.dimension {
            let width = c.lengths_xyz[k] / c.counts_xyz[k] as f64 / f64::from(1u32 << key.level);
            low[k] = c.origins_xyz[k] + key.index[k] as f64 * width;
            high[k] = low[k] + width;
        }
        let offset: Corner = std::array::from_fn(|k| 0.5 * (low[k] + high[k]) - center[k]);
        let change: Point = std::array::from_fn(|v| (0..3).map(|k| offset[k] * gradient[k][v]).sum());
        changes.push(change);
        weights.push(volume(c, &low, &high));
    }
    // Correct the volume-weighted mean on curved cells.
    let total: f64 = weights.iter().sum();
    let mean: Point =
        std::array::from_fn(|v| changes.iter().zip(&weights).map(|(c, w)| c[v] * w).sum::<f64>() / total);
    let trial: Vec<Point> =
        changes.iter().map(|change| std::array::from_fn(|v| u[v] + change[v] - mean[v])).collect();
    if trial.iter().all(physical) { trial } else { vec![*u; keys.len()] }
}
