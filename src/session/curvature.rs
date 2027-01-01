//! The test of an unstable direction of the Hessian against the gradient.
//!
//! A Hessian from finite differences turns a free turn of a molecule into a
//! slightly unstable direction, and the Hessian of another potential can
//! claim any direction. The change of the slope of the objective from one
//! side of the point to the other, along the curve the session would follow,
//! says which of them are real.

use ndarray::{Array1, Array2};

use super::saddle::{NOT_FINITE, unverified};
use crate::error::Result;
use crate::hvp::sym_eig_jacobi;
use crate::report::UnresolvedCurvature;
use crate::vecops::{dot, nrm2};
use eindir_core::DifferentiableObjective;

/// A curve through the point, by its parameter. `None` where the session
/// cannot go.
type Curve<'a> = dyn Fn(f64) -> Option<Array1<f64>> + 'a;
/// The part of a gradient that acts on the curve at a point.
type Cut<'a> = dyn Fn(&Array1<f64>, Array1<f64>) -> Result<Array1<f64>> + 'a;

/// The curve along one direction, and how far the session can follow it.
pub(super) struct Probe<'a> {
    pub at: Box<Curve<'a>>,
    pub cut: Box<Cut<'a>>,
    /// Velocity at the point, and everywhere when the curve is `straight`.
    pub velocity: &'a Array1<f64>,
    pub straight: bool,
    /// Parameter that moves an atom by the length of a kick.
    pub long: f64,
    /// How far each side is open, at most `long`: ahead and behind.
    pub reach: [f64; 2],
}

pub(super) enum Verdict {
    /// The objective curves down.
    Saddle,
    /// It does not.
    Stable,
    Unresolved(UnresolvedCurvature),
}

/// The change of the slope over `width` of the parameter.
struct Change {
    slope: f64,
    width: f64,
    /// Bound on the error of `slope`.
    error: f64,
}

impl Change {
    fn curvature(&self) -> f64 {
        self.slope / self.width
    }
}

impl Probe<'_> {
    /// Close each side whose end the session cannot reach.
    pub(super) fn close_blocked_ends(&mut self) {
        for (k, sign) in [(0, 1.0), (1, -1.0)] {
            if self.reach[k] > 0.0 && (self.at)(sign * self.reach[k]).is_none() {
                self.reach[k] = 0.0;
            }
        }
    }

    /// The two sides of an interval of length `width`, as even as the reach
    /// allows.
    fn sides(&self, width: f64) -> [f64; 2] {
        let behind = self.reach[1].min(0.5 * width);
        let ahead = self.reach[0].min(width - behind);
        [ahead, self.reach[1].min(width - ahead)]
    }

    fn velocity_at(&self, t: f64) -> Option<Array1<f64>> {
        if self.straight {
            return Some(self.velocity.clone());
        }
        let dt = self.long * rgsafemath_core::cbrt_certified(f64::EPSILON);
        match ((self.at)(t + dt), (self.at)(t - dt)) {
            (Some(a), Some(b)) => Some((a - b) / (2.0 * dt)),
            (Some(a), None) => Some((a - (self.at)(t)?) / dt),
            (None, Some(b)) => Some(((self.at)(t)? - b) / dt),
            (None, None) => None,
        }
    }

    /// Slope along the curve and gradient at `t`, or `None` where the
    /// objective is not finite.
    fn slope<O>(&self, obj: &O, t: f64) -> Result<Option<(f64, Array1<f64>)>>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        let (Some(x), Some(velocity)) = ((self.at)(t), self.velocity_at(t)) else {
            return Ok(None);
        };
        let (value, grad) = obj.value_and_gradient(x.view());
        if !crate::step::finite(value, grad.view()) {
            return Ok(None);
        }
        let grad = (self.cut)(&x, grad)?;
        Ok(Some((dot(grad.view(), velocity.view()), grad)))
    }

    /// The error comes from the two calls: what the mean of the two
    /// gradients differs from the gradient `here` holds the noise of the
    /// gradient and the terms of even order. A gradient is known to `tol`,
    /// so the error is never more than that of two of them.
    fn change<O>(&self, obj: &O, here: &Array1<f64>, width: f64, tol: f64) -> Result<Option<Change>>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        let [ahead, behind] = self.sides(width);
        let at_point = || (dot(here.view(), self.velocity.view()), here.clone());
        let mut ends = [at_point(), at_point()];
        for (end, t) in ends.iter_mut().zip([ahead, -behind]) {
            if t != 0.0 {
                let Some(found) = self.slope(obj, t)? else {
                    return Ok(None);
                };
                *end = found;
            }
        }
        let [(up, g_up), (down, g_down)] = ends;
        let speed = nrm2(self.velocity.view());
        let mut error = 2.0 * tol * speed;
        if ahead == behind {
            let even = &g_up + &g_down - &(here * 2.0);
            let rounding = f64::EPSILON * (nrm2(g_up.view()) + nrm2(g_down.view()));
            error = error.min((nrm2(even.view()) + rounding) * speed);
        }
        Ok(Some(Change {
            slope: up - down,
            width: ahead + behind,
            error,
        }))
    }

    /// Whether the objective curves down along the path, as the Hessian
    /// says with the curvature `claimed < -tol`. `here` is the gradient at
    /// the point.
    ///
    /// The long interval is the most sensitive one. It can reach over the
    /// well beside a shallow saddle, so unless it finds the saddle, a
    /// shorter one decides whether the claim holds at the point. With the
    /// claim and the long interval the slope is `claimed t + c t^3`, lowest
    /// at the length that is taken, or at a shorter one where the claim
    /// already is twice the error that `tol` allows.
    pub(super) fn judge<O>(
        &self,
        obj: &O,
        here: &Array1<f64>,
        claimed: f64,
        tol: f64,
    ) -> Result<Verdict>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        let full = self.reach[0] + self.reach[1];
        if full <= 0.0 {
            return Ok(Verdict::Saddle);
        }
        let depth = claimed.abs();
        let unresolved = |c: &Change| {
            Ok(Verdict::Unresolved(UnresolvedCurvature {
                hessian: claimed,
                measured: c.curvature(),
                error: c.error / c.width,
            }))
        };
        let long = self.change(obj, here, full, tol)?;
        let mut width = full.min(4.0 * tol * nrm2(self.velocity.view()) / depth);
        let mut cubic = 0.0;
        if let Some(long) = &long {
            if long.slope < -long.error && long.curvature() < -tol {
                return Ok(Verdict::Saddle);
            }
            let rise = long.curvature() + depth;
            if 3.0 * rise <= depth {
                return unresolved(long);
            }
            width = width.min(full * (depth / (3.0 * rise)).sqrt());
            cubic = rise / (full * full);
        }
        let Some(short) = self.change(obj, here, width, tol)? else {
            return Err(unverified(NOT_FINITE));
        };
        let width = short.width;
        // The curvature at the point, without the fourth-order term.
        let at_point = long.as_ref().map_or(short.curvature(), |long| {
            let (a, b) = (long.width * long.width, width * width);
            (short.curvature() * a - long.curvature() * b) / (a - b)
        });
        if short.slope < -short.error && at_point < -tol {
            return Ok(Verdict::Saddle);
        }
        let Some(long) = long else {
            return unresolved(&short);
        };
        let expected = width * (cubic * width * width - depth);
        let refuted = short.slope - short.error > expected;
        let level = long.slope - long.error >= -tol * long.width;
        if refuted && level {
            Ok(Verdict::Stable)
        } else {
            unresolved(if refuted { &long } else { &short })
        }
    }
}

/// The motion with the velocity `v` at `x` that turns and shifts the atoms
/// as a rigid body as far as `v` does, and moves them straight for the rest.
///
/// A turn along a straight line stretches every bond, and that hides how the
/// energy changes with the turn. The turn of the coordinates around a fixed
/// atom that is not one of them is such a motion too. `None` when `v` turns
/// nothing. Atoms with a coordinate in `held` stay out of the body.
pub(super) fn turning<'a>(
    x: &'a Array1<f64>,
    v: &'a Array1<f64>,
    held: &[bool],
) -> Option<impl Fn(f64) -> Array1<f64> + 'a> {
    if x.is_empty() || !x.len().is_multiple_of(3) {
        return None;
    }
    let atoms: Vec<usize> = (0..x.len() / 3)
        .filter(|&a| !held[3 * a..3 * a + 3].contains(&true))
        .collect();
    let triple = |from: &Array1<f64>, a: usize| [from[3 * a], from[3 * a + 1], from[3 * a + 2]];
    let mean = |from: &Array1<f64>| {
        let mut sum = [0.0; 3];
        for &a in &atoms {
            sum = add(sum, triple(from, a));
        }
        scale(sum, 1.0 / atoms.len() as f64)
    };
    if atoms.len() < 2 {
        return None;
    }
    let (centre, shift) = (mean(x), mean(v));
    let mut inertia = Array2::<f64>::zeros((3, 3));
    let mut moment = [0.0; 3];
    for &a in &atoms {
        let r = add(triple(x, a), scale(centre, -1.0));
        moment = add(moment, cross(r, triple(v, a)));
        let square: f64 = r.iter().map(|c| c * c).sum();
        for i in 0..3 {
            inertia[(i, i)] += square;
            for j in 0..3 {
                inertia[(i, j)] -= r[i] * r[j];
            }
        }
    }
    let size = inertia.diag().sum();
    let (values, axes) = sym_eig_jacobi(inertia);
    let mut spin = [0.0; 3];
    for (k, &value) in values.iter().enumerate() {
        // Atoms on a line do not turn about it.
        if value > 1.0e-10 * size {
            let axis = [axes[(0, k)], axes[(1, k)], axes[(2, k)]];
            let along: f64 = (0..3).map(|c| axis[c] * moment[c]).sum();
            spin = add(spin, scale(axis, along / value));
        }
    }
    if !spin.iter().all(|c| c.is_finite()) || spin == [0.0; 3] {
        return None;
    }
    Some(move |t: f64| {
        let angle = scale(spin, t);
        let phi = angle.iter().map(|c| c * c).sum::<f64>().sqrt();
        let (a, b, c) = if phi < 1.0e-2 {
            let p = phi * phi;
            (1.0 - p / 6.0, 0.5 - p / 24.0, 1.0 / 6.0 - p / 120.0)
        } else {
            let half = crate::portable::sin(0.5 * phi) / (0.5 * phi);
            let sine = crate::portable::sin(phi);
            (
                sine / phi,
                0.5 * half * half,
                (phi - sine) / phi.powi(3),
            )
        };
        // `w + p [angle] w + q [angle]^2 w`.
        let series = |w: [f64; 3], p: f64, q: f64| {
            let once = cross(angle, w);
            add(w, add(scale(once, p), scale(cross(angle, once), q)))
        };
        let mut moved = x + &(v * t);
        for &atom in &atoms {
            let r = add(triple(x, atom), scale(centre, -1.0));
            let rest = add(triple(v, atom), scale(add(shift, cross(spin, r)), -1.0));
            let body = series(add(r, scale(rest, t)), a, b);
            let y = add(centre, add(body, series(scale(shift, t), b, c)));
            for k in 0..3 {
                moved[3 * atom + k] = y[k];
            }
        }
        moved
    })
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    a.map(|v| v * s)
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// The velocity of a turn about a fixed point that is not in the list.
    #[test]
    fn a_turn_keeps_every_distance_to_its_fixed_point() {
        let x = array![1.0, 0.2, 0.0, 0.1, 1.3, 0.4, -0.5, 0.3, 1.1];
        let (pin, w) = ([0.3, -0.2, 0.1], [0.4, -0.7, 0.5]);
        let arm = |y: &Array1<f64>, a: usize| {
            [
                y[3 * a] - pin[0],
                y[3 * a + 1] - pin[1],
                y[3 * a + 2] - pin[2],
            ]
        };
        let v: Array1<f64> = (0..3).flat_map(|a| cross(w, arm(&x, a))).collect();
        let curve = turning(&x, &v, &[false; 9]).expect("a turn");
        for t in [1e-3, 0.5, -2.0] {
            let y = curve(t);
            for a in 0..3 {
                let far = |y: &Array1<f64>| arm(y, a).iter().map(|c| c * c).sum::<f64>();
                assert!((far(&y) - far(&x)).abs() < 1e-12, "atom {a} at {t}");
            }
        }
        let dt = 1e-5;
        let speed = (curve(dt) - curve(-dt)) / (2.0 * dt);
        assert!((speed - &v).iter().all(|d| d.abs() < 1e-9));
    }

    #[test]
    fn a_stretch_goes_along_a_straight_line() {
        let x = array![0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let v = array![-0.5, 0.0, 0.0, 0.5, 0.0, 0.0];
        assert!(turning(&x, &v, &[false; 6]).is_none());
        let atom = array![0.3, 0.1, 0.2];
        assert!(turning(&atom, &array![1.0, 0.0, 0.0], &[false; 3]).is_none());
    }
}
