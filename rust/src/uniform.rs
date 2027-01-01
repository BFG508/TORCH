//! Canonical MUSCL finite volumes on uniform logical grids.
//!
//! Every direction is swept in bundles of adjacent pencils. A bundle is
//! copied to contiguous scratch arrays in which the neighbor along the
//! sweep is a fixed distance away, so the same loops serve all directions.

use crate::boundary::ghost;
use crate::config::{Boundary, Config};
use crate::error::Result;
use crate::exec::{Exec, Shared};
use crate::flux::{hllc, rusanov};
use crate::geometry::{Measure, Metrics, metric_source};
use crate::physics::{Flux, Limiter, Point, conservative, mixture_gamma, primitive};
use crate::transport::{Rates, State};

/// Cells of one parallel task.
const TASK_CELLS: usize = 8192;
/// Target cells of a bundle, which keeps its scratch arrays in cache.
const BUNDLE_CELLS: usize = 4096;

/// How the grid splits into bundles along one direction.
struct Sweep {
    direction: usize,
    cells: usize,
    /// Distance between neighbors along the sweep.
    stride: usize,
    width: usize,
    bundles_per_plane: usize,
    bundles: usize,
    bundles_per_task: usize,
}

impl Sweep {
    fn new(counts: &[usize], direction: usize) -> Self {
        let cells = counts[direction];
        let stride: usize = counts[..direction].iter().product();
        let slow: usize = counts[direction + 1..].iter().product();
        let width = (BUNDLE_CELLS / (cells + 2)).max(8).next_multiple_of(8).min(stride);
        let bundles_per_plane = stride.div_ceil(width);
        Self {
            direction,
            cells,
            stride,
            width,
            bundles_per_plane,
            bundles: bundles_per_plane * slow,
            bundles_per_task: (TASK_CELLS / (cells * width)).max(1),
        }
    }

    fn tasks(&self) -> usize {
        self.bundles.div_ceil(self.bundles_per_task)
    }

    fn task(&self, k: usize) -> std::ops::Range<usize> {
        let start = k * self.bundles_per_task;
        start..(start + self.bundles_per_task).min(self.bundles)
    }

    /// First cell, first face and width of a bundle.
    fn bundle(&self, b: usize) -> (usize, usize, usize) {
        let (plane, offset) = (b / self.bundles_per_plane, b % self.bundles_per_plane * self.width);
        let width = self.width.min(self.stride - offset);
        let start = |n: usize| plane * self.stride * n + offset;
        (start(self.cells), start(self.cells + 1), width)
    }

    fn scratch(&self, config: &Config) -> Scratch {
        let size = (self.cells + 2) * self.width;
        let arrays = || vec![vec![0.0; size]; config.dimension + 2];
        Scratch {
            p: arrays(),
            slope: arrays(),
            flux: arrays(),
            gamma: vec![config.gamma; size],
            mix: vec![vec![0.0; size]; config.fractions()],
            area: vec![0.0; size],
            inverse: vec![0.0; size],
        }
    }
}

/// Work arrays of one bundle, `[cells along the sweep + 2][width]`.
struct Scratch {
    p: Vec<Vec<f64>>,
    slope: Vec<Vec<f64>>,
    flux: Vec<Vec<f64>>,
    gamma: Vec<f64>,
    mix: Vec<Vec<f64>>,
    area: Vec<f64>,
    inverse: Vec<f64>,
}

impl Scratch {
    fn point(&self, i: usize) -> Point {
        let d = self.p.len() - 2;
        let mut p = [0.0; 5];
        for v in 0..=d {
            p[v] = self.p[v][i];
        }
        p[4] = self.p[d + 1][i];
        p
    }

    fn set_point(&mut self, i: usize, p: &Point) {
        let d = self.p.len() - 2;
        for v in 0..=d {
            self.p[v][i] = p[v];
        }
        self.p[d + 1][i] = p[4];
    }

    /// Copy a bundle and fill the exterior layer on both ends.
    fn load(&mut self, c: &Config, sweep: &Sweep, fields: &Fields, start: usize, w: usize) -> Result<()> {
        let n = sweep.cells;
        let gather = |target: &mut [f64], source: &[f64]| {
            for (j, line) in target[w..(n + 1) * w].chunks_exact_mut(w).enumerate() {
                let from = start + j * sweep.stride;
                line.copy_from_slice(&source[from..from + w]);
            }
        };
        for (target, source) in self.p.iter_mut().zip(&fields.p) {
            gather(target, source);
        }
        if c.reactive {
            gather(&mut self.gamma, &fields.gamma);
            for (target, source) in self.mix.iter_mut().zip(fields.q) {
                gather(target, source);
            }
        }
        for high in [false, true] {
            let (to, near, far) = if high { ((n + 1) * w, n * w, w) } else { (0, w, n * w) };
            if c.face_boundaries[2 * sweep.direction + high as usize].kind == Boundary::Periodic {
                let copy = |a: &mut Vec<f64>| a.copy_within(far..far + w, to);
                self.p.iter_mut().for_each(copy);
                self.mix.iter_mut().for_each(copy);
                copy(&mut self.gamma);
                continue;
            }
            for i in 0..w {
                let mut mix = [0.0; 2];
                for (m, q) in mix.iter_mut().zip(&self.mix) {
                    *m = q[near + i];
                }
                let (p, g, mix) =
                    ghost(c, sweep.direction, high, &self.point(near + i), self.gamma[near + i], mix)?;
                self.set_point(to + i, &p);
                self.gamma[to + i] = g;
                for (m, q) in mix.iter().zip(&mut self.mix) {
                    q[to + i] = *m;
                }
            }
        }
        Ok(())
    }

    /// Half the limited slope of every component and cell.
    fn slopes(&mut self, c: &Config, w: usize, n: usize, periodic: bool) {
        let cells = n * w;
        for (p, s) in self.p.iter().zip(&mut self.slope) {
            let (low, mid, high) = (&p[..cells], &p[w..w + cells], &p[2 * w..2 * w + cells]);
            let out = &mut s[w..w + cells];
            limit(c.limiter, low, mid, high, out);
        }
        // Faces next to a near vacuum fall back to constant states.
        let last = self.p.len() - 1;
        let margin = |v: usize, i: usize| self.p[v][i] - self.slope[v][i].abs();
        let lowest = |v: usize| {
            let (p, s) = (&self.p[v][w..w + cells], &self.slope[v][w..w + cells]);
            p.iter().zip(s).fold(f64::INFINITY, |m, (p, s)| m.min(p - s.abs()))
        };
        if lowest(0).min(lowest(last)) <= 1e-12 {
            let bad: Vec<usize> =
                (w..w + cells).filter(|&i| !(margin(0, i) > 1e-12 && margin(last, i) > 1e-12)).collect();
            for s in &mut self.slope {
                bad.iter().for_each(|&i| s[i] = 0.0);
            }
        }
        for s in &mut self.slope {
            if periodic {
                s.copy_within(cells..cells + w, 0);
                s.copy_within(w..2 * w, cells + w);
            } else {
                s[..w].fill(0.0);
                s[cells + w..cells + 2 * w].fill(0.0);
            }
        }
    }
}

fn limit(limiter: Limiter, low: &[f64], mid: &[f64], high: &[f64], out: &mut [f64]) {
    #[inline(always)]
    fn apply(low: &[f64], mid: &[f64], high: &[f64], out: &mut [f64], f: impl Fn(f64, f64) -> f64) {
        for (((o, l), m), h) in out.iter_mut().zip(low).zip(mid).zip(high) {
            *o = 0.5 * f(m - l, h - m);
        }
    }
    // One-sided limiters vanish at extrema and keep the sign of the slope.
    #[inline(always)]
    fn signed(size: f64, a: f64, b: f64) -> f64 {
        if a * b > 0.0 { size.copysign(b) } else { 0.0 }
    }
    #[inline(always)]
    fn min(a: f64, b: f64) -> f64 {
        if a < b { a } else { b }
    }
    #[inline(always)]
    fn max(a: f64, b: f64) -> f64 {
        if a > b { a } else { b }
    }
    match limiter {
        Limiter::VanLeer => apply(low, mid, high, out, |a, b| 2.0 * max(a * b, 0.0) / (a + b + 1e-300)),
        Limiter::Albada => {
            apply(low, mid, high, out, |a, b| max(a * b, 0.0) * (a + b) / (a * a + b * b + 1e-300))
        }
        Limiter::Minbee => apply(low, mid, high, out, |a, b| signed(min(a.abs(), b.abs()), a, b)),
        Limiter::Superbee => apply(low, mid, high, out, |a, b| {
            let (x, y) = (a.abs(), b.abs());
            signed(max(min(2.0 * x, y), min(x, 2.0 * y)), a, b)
        }),
        Limiter::Unos => apply(low, mid, high, out, |a, b| {
            let (x, y) = (a.abs(), b.abs());
            signed(min(2.0 * min(x, y), min((2.0 * y + x) / 3.0, (y + 2.0 * x) / 3.0)), a, b)
        }),
    }
}

/// Faces solved together from local copies, which lets the compiler use
/// vector instructions.
const LANES: usize = 8;

/// Fluxes of all faces of a bundle, without areas.
#[inline(always)]
fn face_fluxes<const NV: usize, const N: usize>(
    s: &mut Scratch,
    solve: impl Fn([f64; NV], [f64; NV], f64, f64) -> [f64; NV],
    w: usize,
    faces: usize,
    walls: [bool; 2],
) {
    let p: [&[f64]; NV] = std::array::from_fn(|v| &s.p[v][..faces + w]);
    let d: [&[f64]; NV] = std::array::from_fn(|v| &s.slope[v][..faces + w]);
    let g = &s.gamma[..faces + w];
    let mut components = s.flux.iter_mut();
    let out: [&mut [f64]; NV] = std::array::from_fn(|_| &mut components.next().unwrap()[..faces]);
    for start in (0..faces).step_by(LANES) {
        let m = LANES.min(faces - start);
        let (mut left, mut right) = ([[1.0; LANES]; NV], [[1.0; LANES]; NV]);
        let (mut gl, mut gr) = ([1.4; LANES], [1.4; LANES]);
        for v in 0..NV {
            let (pl, dl) = (&p[v][start..start + m], &d[v][start..start + m]);
            let (pr, dr) = (&p[v][start + w..start + w + m], &d[v][start + w..start + w + m]);
            for i in 0..m {
                left[v][i] = pl[i] + dl[i];
                right[v][i] = pr[i] - dr[i];
            }
        }
        gl[..m].copy_from_slice(&g[start..start + m]);
        gr[..m].copy_from_slice(&g[start + w..start + w + m]);
        let mut value = [[0.0; LANES]; NV];
        for i in 0..LANES {
            let f = solve(
                std::array::from_fn(|v| left[v][i]),
                std::array::from_fn(|v| right[v][i]),
                gl[i],
                gr[i],
            );
            for v in 0..NV {
                value[v][i] = f[v];
            }
        }
        for v in 0..NV {
            out[v][start..start + m].copy_from_slice(&value[v][..m]);
        }
    }
    // A wall reflects the reconstructed interior state, so mass, energy
    // and species fluxes vanish.
    for (high, wall) in walls.into_iter().enumerate() {
        if !wall {
            continue;
        }
        for i in 0..w {
            let f = if high == 1 { faces - w + i } else { i };
            let (inner, gamma): ([f64; NV], f64) = if high == 1 {
                (std::array::from_fn(|v| p[v][f] + d[v][f]), g[f])
            } else {
                (std::array::from_fn(|v| p[v][f + w] - d[v][f + w]), g[f + w])
            };
            let mut outer = inner;
            outer[N] = -outer[N];
            let (l, r) = if high == 1 { (inner, outer) } else { (outer, inner) };
            let value = solve(l, r, gamma, gamma);
            for v in 0..NV {
                out[v][f] = if v == N { value[v] } else { 0.0 };
            }
        }
    }
}

#[inline(always)]
fn dispatch_fluxes(s: &mut Scratch, flux: Flux, direction: usize, w: usize, faces: usize, walls: [bool; 2]) {
    macro_rules! solve {
        ($nv:literal, $n:literal) => {
            match flux {
                Flux::Hllc => face_fluxes::<$nv, $n>(s, hllc::<$nv, $n>, w, faces, walls),
                Flux::Rusanov => face_fluxes::<$nv, $n>(s, rusanov::<$nv, $n>, w, faces, walls),
            }
        };
    }
    match (s.p.len(), direction) {
        (3, _) => solve!(3, 1),
        (4, 0) => solve!(4, 1),
        (4, _) => solve!(4, 2),
        (_, 0) => solve!(5, 1),
        (_, 1) => solve!(5, 2),
        _ => solve!(5, 3),
    }
}

/// Primitive fields of the whole grid.
struct Fields<'a> {
    p: Vec<Vec<f64>>,
    gamma: Vec<f64>,
    q: &'a [Vec<f64>],
}

impl<'a> Fields<'a> {
    fn new(state: &'a State, c: &Config, exec: &Exec) -> Self {
        let n = state.cells();
        let nv = state.u.len();
        let gamma = if c.reactive { state.q[0].iter().map(|&q| mixture_gamma(q)).collect() } else { vec![] };
        let mut p = vec![vec![0.0; n]; nv];
        let shared = Shared::new(&mut p);
        exec.tasks(
            n.div_ceil(TASK_CELLS),
            || (),
            |_, k| {
                let start = k * TASK_CELLS;
                let len = TASK_CELLS.min(n - start);
                let u = |v: usize| &state.u[v][start..start + len];
                // SAFETY: tasks cover disjoint cells and components differ.
                let out = |v: usize| unsafe { shared.slice(v, start, len) };
                let rho = u(0);
                out(0).copy_from_slice(rho);
                let pressure = out(nv - 1);
                pressure.fill(0.0);
                for v in 1..nv - 1 {
                    for (((o, e), m), r) in out(v).iter_mut().zip(&mut *pressure).zip(u(v)).zip(rho) {
                        *o = m / r;
                        *e += m * m;
                    }
                }
                for (((e, total), r), i) in pressure.iter_mut().zip(u(nv - 1)).zip(rho).zip(start..) {
                    let g = if c.reactive { gamma[i] } else { c.gamma };
                    *e = (g - 1.0) * (total - 0.5 * *e / r);
                }
            },
        );
        Self { p, gamma, q: &state.q }
    }

    fn point(&self, i: usize) -> Point {
        let d = self.p.len() - 2;
        let mut p = [0.0; 5];
        for v in 0..=d {
            p[v] = self.p[v][i];
        }
        p[4] = self.p[d + 1][i];
        p
    }
}

/// Run a bundle kernel with the widest vectors the processor offers.
/// The operations and their order are the same in every version.
macro_rules! vectorized {
    ($(#[$doc:meta])* fn $name:ident($($arg:ident: $type:ty),* $(,)?) -> $out:ty $body:block) => {
        $(#[$doc])*
        fn $name($($arg: $type),*) -> $out {
            #[inline(always)]
            fn body($($arg: $type),*) -> $out $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                fn wide($($arg: $type),*) -> $out { body($($arg),*) }
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: the processor supports AVX2.
                    return unsafe { wide($($arg),*) };
                }
            }
            body($($arg),*)
        }
    };
}

vectorized!(
    /// Reconstruction, fluxes and areas of one loaded bundle.
    fn solve_bundle(
        s: &mut Scratch,
        c: &Config,
        direction: usize,
        w: usize,
        n: usize,
        first_order: bool,
    ) -> () {
        let kind = |high: usize| c.face_boundaries[2 * direction + high].kind;
        if first_order {
            s.slope.iter_mut().for_each(|a| a.fill(0.0));
        } else {
            s.slopes(c, w, n, kind(0) == Boundary::Periodic);
        }
        let faces = (n + 1) * w;
        let walls = [0, 1].map(|high| kind(high) == Boundary::Wall);
        dispatch_fluxes(s, c.flux, direction, w, faces, walls);
        for f in &mut s.flux {
            f[..faces].iter_mut().zip(&s.area[..faces]).for_each(|(f, a)| *f *= a);
        }
    }
);

vectorized!(
    /// Add flux differences to the rates of a line of cells.
    fn accumulate(out: &mut [f64], low: &[f64], high: &[f64], inverse: &[f64]) -> () {
        for (((o, a), b), v) in out.iter_mut().zip(low).zip(high).zip(inverse) {
            *o += (a - b) * v;
        }
    }
);

/// Rates of the conservative state and of `rho*q`, the outward boundary
/// flux and the volume-integrated metric source.
pub fn rates(state: &State, c: &Config, m: &Metrics, first_order: bool, exec: &Exec) -> Result<Rates> {
    let (n, nv, nq) = (state.cells(), state.u.len(), state.q.len());
    let fields = Fields::new(state, c, exec);
    let mut out = Rates::zero(nv, nq, n);
    if !m.divergence.is_empty() {
        for i in 0..n {
            let source = metric_source(c, &fields.point(i), &m.divergence[i]);
            for k in 0..c.dimension {
                out.u[k + 1][i] = source[k];
                out.source[k + 1] += source[k] * m.volumes.get(i);
            }
        }
    }
    let (change, species) = (Shared::new(&mut out.u), Shared::new(&mut out.q));
    let mut boundary = vec![0.0; nv];
    for direction in 0..c.dimension {
        let sweep = Sweep::new(&c.counts_xyz, direction);
        let (cells, stride) = (sweep.cells, sweep.stride);
        let init = || {
            let mut s = sweep.scratch(c);
            if let Measure::Constant(a) = m.areas[direction] {
                s.area.fill(a);
            }
            if let Measure::Constant(v) = m.volumes {
                s.inverse.fill(1.0 / v);
            }
            s
        };
        let results = exec.tasks(sweep.tasks(), init, |s, task| -> Result<Point> {
            let mut outward = [0.0; 5];
            for b in sweep.task(task) {
                let (start, face, w) = sweep.bundle(b);
                s.load(c, &sweep, &fields, start, w)?;
                for (measure, target, from, lines) in [
                    (&m.areas[direction], &mut s.area, face, cells + 1),
                    (&m.volumes, &mut s.inverse, start, cells),
                ] {
                    if let Measure::Each(values) = measure {
                        for (j, line) in target[..lines * w].chunks_exact_mut(w).enumerate() {
                            let from = from + j * stride;
                            line.copy_from_slice(&values[from..from + w]);
                        }
                        if lines == cells {
                            target[..lines * w].iter_mut().for_each(|v| *v = 1.0 / *v);
                        }
                    }
                }
                solve_bundle(s, c, direction, w, cells, first_order);
                // The mass flux carries the upwind fractions.
                let mass = &s.flux[0];
                for (v, q) in s.mix.iter().enumerate() {
                    let carried = |f: usize| mass[f] * if mass[f] >= 0.0 { q[f] } else { q[f + w] };
                    for j in 0..cells {
                        // SAFETY: bundles cover disjoint cells.
                        let line = unsafe { species.slice(v, start + j * stride, w) };
                        for (i, o) in line.iter_mut().enumerate() {
                            let f = j * w + i;
                            *o += (carried(f) - carried(f + w)) * s.inverse[f];
                        }
                    }
                }
                for (v, f) in s.flux.iter().enumerate() {
                    if stride == 1 {
                        // SAFETY: bundles cover disjoint cells.
                        let line = unsafe { change.slice(v, start, cells) };
                        accumulate(line, &f[..cells], &f[1..=cells], &s.inverse[..cells]);
                    } else {
                        for j in 0..cells {
                            let at = j * w;
                            // SAFETY: bundles cover disjoint cells.
                            let line = unsafe { change.slice(v, start + j * stride, w) };
                            accumulate(line, &f[at..at + w], &f[at + w..at + 2 * w], &s.inverse[at..at + w]);
                        }
                    }
                    let end = cells * w;
                    outward[v] += f[end..end + w].iter().sum::<f64>() - f[..w].iter().sum::<f64>();
                }
            }
            Ok(outward)
        });
        for result in results {
            let outward = result?;
            boundary.iter_mut().zip(outward).for_each(|(b, o)| *b += o);
        }
    }
    out.boundary = boundary;
    Ok(out)
}

/// Largest stable step from the acoustic speeds at every face, including
/// prescribed exterior states.
pub fn stable_step(state: &State, c: &Config, m: &Metrics, exec: &Exec) -> Result<f64> {
    let n = state.cells();
    let d = c.dimension;
    let fields = Fields::new(state, c, exec);
    let gamma = |i: usize| if c.reactive { fields.gamma[i] } else { c.gamma };
    let max = |a: f64, b: f64| if a > b { a } else { b };
    let mut work = vec![vec![0.0; n]];
    for direction in 0..d {
        let sweep = Sweep::new(&c.counts_xyz, direction);
        let (cells, stride) = (sweep.cells, sweep.stride);
        let rate = Shared::new(&mut work);
        let speed = |p: &Point, g: f64| p[direction + 1].abs() + (g * p[4] / p[0]).sqrt();
        let results = exec.tasks(
            sweep.tasks(),
            || vec![0.0; (cells + 2) * sweep.width],
            |s, task| -> Result<()> {
                for b in sweep.task(task) {
                    let (start, face, w) = sweep.bundle(b);
                    let (rho, normal, pressure) = (&fields.p[0], &fields.p[direction + 1], &fields.p[d + 1]);
                    for j in 0..cells {
                        let from = start + j * stride;
                        let line = &mut s[(j + 1) * w..(j + 2) * w];
                        for (((o, r), u), (p, i)) in line
                            .iter_mut()
                            .zip(&rho[from..from + w])
                            .zip(&normal[from..from + w])
                            .zip(pressure[from..from + w].iter().zip(from..))
                        {
                            *o = u.abs() + (gamma(i) * p / r).sqrt();
                        }
                    }
                    for high in [false, true] {
                        let (to, near) =
                            if high { ((cells + 1) * w, start + (cells - 1) * stride) } else { (0, start) };
                        if c.face_boundaries[2 * direction].kind == Boundary::Periodic {
                            let from = if high { w } else { cells * w };
                            s.copy_within(from..from + w, to);
                            continue;
                        }
                        for i in 0..w {
                            let (p, g, _) = ghost(
                                c,
                                direction,
                                high,
                                &fields.point(near + i),
                                gamma(near + i),
                                [1.0; 2],
                            )?;
                            s[to + i] = speed(&p, g);
                        }
                    }
                    let area = &m.areas[direction];
                    for j in 0..cells {
                        // SAFETY: bundles cover disjoint cells.
                        let line = unsafe { rate.slice(0, start + j * stride, w) };
                        for (i, o) in line.iter_mut().enumerate() {
                            let (k, f) = (j * w + i, face + j * stride + i);
                            *o += max(
                                max(s[k], s[k + w]) * area.get(f),
                                max(s[k + w], s[k + 2 * w]) * area.get(f + stride),
                            );
                        }
                    }
                }
                Ok(())
            },
        );
        results.into_iter().collect::<Result<()>>()?;
    }
    let largest = work[0].iter().enumerate().fold(0.0, |a, (i, r)| max(a, r / m.volumes.get(i)));
    Ok(c.cfl / largest)
}

/// Conservative state of primitive fields.
pub fn conservative_state(c: &Config, p: &[Vec<f64>], q: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let d = c.dimension;
    let mut u = p.to_vec();
    for i in 0..p[0].len() {
        let mut point = [0.0; 5];
        for v in 0..=d {
            point[v] = p[v][i];
        }
        point[4] = p[d + 1][i];
        let gamma = if c.reactive { mixture_gamma(q[0][i]) } else { c.gamma };
        let value = conservative(&point, gamma);
        for v in 0..=d {
            u[v][i] = value[v];
        }
        u[d + 1][i] = value[4];
    }
    u
}

/// Primitive fields `[rho, u_1 .. u_d, p]` of a conservative state.
pub fn primitive_fields(c: &Config, state: &State) -> Vec<Vec<f64>> {
    let d = c.dimension;
    let mut out = state.u.clone();
    for i in 0..state.cells() {
        let gamma = if c.reactive { mixture_gamma(state.q[0][i]) } else { c.gamma };
        let p = primitive(&state.point(i), gamma);
        for v in 0..=d {
            out[v][i] = p[v];
        }
        out[d + 1][i] = p[4];
    }
    out
}
