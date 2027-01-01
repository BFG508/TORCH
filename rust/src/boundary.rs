//! Exterior states of the face conditions.

use crate::config::{Boundary, Config, Face};
use crate::error::{Result, invalid};
use crate::physics::{Mix, Point};

/// Exterior state of a face from the adjacent interior state. Periodic
/// faces are wrapped by the caller.
pub fn ghost(
    c: &Config,
    direction: usize,
    high: bool,
    p: &Point,
    gamma: f64,
    mix: Mix,
) -> Result<(Point, f64, Mix)> {
    let face = &c.face_boundaries[2 * direction + high as usize];
    let normal = direction + 1;
    let side = if high { 1.0 } else { -1.0 };
    let incoming = || (c.gas_gamma(face.mix()[0]), face.mix());
    let mut out = *p;
    match face.kind {
        Boundary::Outflow | Boundary::Periodic => {}
        Boundary::Wall => out[normal] = -p[normal],
        Boundary::Inflow => {
            let (g, q) = incoming();
            return Ok((c.point(face.primitive.as_ref().unwrap()), g, q));
        }
        Boundary::StagnationInlet => {
            let (g, q) = incoming();
            if face.one_way {
                if p[4] >= face.total_pressure.unwrap() {
                    out[normal] = -p[normal];
                    return Ok((out, gamma, mix));
                }
                return Ok((one_way(face, p, g, normal, side), g, q));
            }
            return Ok((reservoir(face, p, gamma, g, normal, side)?, g, q));
        }
        Boundary::PressureOutlet => {
            let target = face.pressure.unwrap();
            let sound = (gamma * p[4] / p[0]).sqrt();
            let speed = side * p[normal];
            if speed < sound {
                let rho = p[0] * (target / p[4]).powf(1.0 / gamma);
                let velocity = speed + 2.0 * (sound - (gamma * target / rho).sqrt()) / (gamma - 1.0);
                if velocity < 0.0 || speed < 0.0 {
                    let Some(state) = &face.backflow else {
                        return invalid(
                            "Pressure outlet backflow requires an explicit backflow primitive state",
                        );
                    };
                    let (g, q) = incoming();
                    return Ok((c.point(state), g, q));
                }
                out[0] = rho;
                out[4] = target;
                out[normal] = side * velocity;
            }
        }
    }
    Ok((out, gamma, mix))
}

/// Isentropic expansion of a reservoir to the interior pressure, at most
/// choked.
fn one_way(face: &Face, p: &Point, g: f64, normal: usize, side: f64) -> Point {
    let total = face.total_pressure.unwrap();
    let power = g / (g - 1.0);
    let throat = p[4].max(total * (2.0 / (g + 1.0)).powf(power)).min(total);
    let heat = face.gas_constant.unwrap() * face.total_temperature.unwrap();
    let ratio = (throat / total).powf(1.0 / power);
    let mut out = [throat / (heat * ratio), 0.0, 0.0, 0.0, throat];
    out[normal] = -side * (2.0 * power * heat * (1.0 - ratio)).sqrt();
    out
}

/// Inflow from a reservoir along the interior characteristic, choked at
/// Mach one.
fn reservoir(face: &Face, p: &Point, gamma: f64, g: f64, normal: usize, side: f64) -> Result<Point> {
    let sound = (gamma * p[4] / p[0]).sqrt();
    let invariant = -side * p[normal] - 2.0 * sound / (gamma - 1.0);
    let total = g * face.gas_constant.unwrap() * face.total_temperature.unwrap();
    let coefficient = (g + 1.0) / (g - 1.0);
    let square = invariant * invariant;
    let discriminant = square - coefficient * (0.5 * (g - 1.0) * square - total);
    if discriminant < 0.0 {
        return invalid("No subsonic reservoir-inlet solution");
    }
    let mut a = (-invariant + discriminant.sqrt()) / coefficient;
    let mut speed = invariant + 2.0 * a / (g - 1.0);
    if speed >= a {
        a = (2.0 * total / (g + 1.0)).sqrt();
        speed = a;
    }
    if speed < 0.0 || a <= 0.0 {
        return invalid("Reservoir cannot supply inflow against the interior pressure");
    }
    let pressure = face.total_pressure.unwrap() * (a * a / total).powf(g / (g - 1.0));
    let mut out = [g * pressure / (a * a), 0.0, 0.0, 0.0, pressure];
    out[normal] = -side * speed;
    Ok(out)
}
