//! Normal Euler fluxes of reconstructed primitive face states.
//!
//! States hold `[rho, u_1 .. u_d, p]` with `NV = d + 2` and `N` is the
//! index of the normal velocity. Both are compile-time constants so that
//! loops over faces vectorize.

#[inline(always)]
fn conservative<const NV: usize>(p: &[f64; NV], gamma: f64) -> [f64; NV] {
    let mut u = *p;
    let mut square = 0.0;
    for v in 1..NV - 1 {
        u[v] *= p[0];
        square += p[v] * p[v];
    }
    u[NV - 1] = p[NV - 1] / (gamma - 1.0) + 0.5 * p[0] * square;
    u
}

#[inline(always)]
fn physical_flux<const NV: usize, const N: usize>(p: &[f64; NV], u: &[f64; NV]) -> [f64; NV] {
    let mut f = u.map(|v| v * p[N]);
    f[N] += p[NV - 1];
    f[NV - 1] += p[N] * p[NV - 1];
    f
}

#[inline(always)]
fn pick(test: bool, a: f64, b: f64) -> f64 {
    if test { a } else { b }
}

/// Local Lax-Friedrichs (Rusanov) flux.
#[inline(always)]
pub fn rusanov<const NV: usize, const N: usize>(l: [f64; NV], r: [f64; NV], gl: f64, gr: f64) -> [f64; NV] {
    let (ul, ur) = (conservative(&l, gl), conservative(&r, gr));
    let cl = (gl * l[NV - 1] / l[0]).sqrt();
    let cr = (gr * r[NV - 1] / r[0]).sqrt();
    let (a, b) = (l[N].abs() + cl, r[N].abs() + cr);
    let speed = pick(a > b, a, b);
    let (fl, fr) = (physical_flux::<NV, N>(&l, &ul), physical_flux::<NV, N>(&r, &ur));
    let mut f = fl;
    for v in 0..NV {
        f[v] = 0.5 * (fl[v] + fr[v] - speed * (ur[v] - ul[v]));
    }
    f
}

/// HLLC flux (Toro) with Davis wave-speed bounds.
///
/// The contact speed lies strictly between the bounds, so its sign selects
/// the only side that contributes to a face.
#[inline(always)]
pub fn hllc<const NV: usize, const N: usize>(l: [f64; NV], r: [f64; NV], gl: f64, gr: f64) -> [f64; NV] {
    let cl = (gl * l[NV - 1] / l[0]).sqrt();
    let cr = (gr * r[NV - 1] / r[0]).sqrt();
    let (a, b) = (l[N] - cl, r[N] - cr);
    let sl = pick(a < b, a, b);
    let (a, b) = (l[N] + cl, r[N] + cr);
    let sr = pick(a > b, a, b);
    let ml = l[0] * (sl - l[N]);
    let mr = r[0] * (sr - r[N]);
    let star = (r[NV - 1] - l[NV - 1] + l[N] * ml - r[N] * mr) / (ml - mr);
    let left = star >= 0.0;
    let mut p = l;
    for v in 0..NV {
        p[v] = pick(left, l[v], r[v]);
    }
    let gamma = pick(left, gl, gr);
    let s = pick(left, sl, sr);
    let m = pick(left, ml, mr);
    let u = conservative(&p, gamma);
    let mut f = physical_flux::<NV, N>(&p, &u);
    let factor = m / (s - star);
    // A supersonic face keeps the plain upwind flux.
    let s = pick(left, pick(sl < 0.0, sl, 0.0), pick(sr > 0.0, sr, 0.0));
    let energy = u[NV - 1] / p[0] + (star - p[N]) * (star + p[NV - 1] / m);
    p[0] = 1.0;
    p[N] = star;
    p[NV - 1] = energy;
    for v in 0..NV {
        f[v] += s * (factor * p[v] - u[v]);
    }
    f
}
