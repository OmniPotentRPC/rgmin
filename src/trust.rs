//! Powell dogleg trust-region step on a dense host Hessian.
//!
//! Nocedal and Wright, *Numerical Optimization*, algorithm 4.1,
//! <https://doi.org/10.1007/978-0-387-40065-5>.
//! Dennis and Schnabel, *Numerical Methods for Unconstrained
//! Optimization and Nonlinear Equations*,
//! <https://doi.org/10.1137/1.9781611971200>.

use crate::vecops::Dot2;
use ndarray::{Array1, Array2};

use crate::newton::shifted_newton;
use crate::step::l2;

pub use crate::restricted_trust::{RestrictedStep, TrustRegion};

const RHO_BAD: f64 = 0.25;
const RHO_GOOD: f64 = 0.75;
const BOUNDARY: f64 = 0.8;

/// Positive root `t` of `dd t^2 + 2 ed t = gap`: how far a step `d` goes from
/// a point `e` in the ball to the sphere, with `gap = radius^2 - e.e >= 0`,
/// `ed = e.d` and `dd = d.d > 0`.
pub(crate) fn sphere_crossing(gap: f64, ed: f64, dd: f64) -> f64 {
    let disc = ed.mul_add(ed, dd * gap).max(0.0);
    let sd = disc.sqrt();
    // Kahan Citardauq positive root: avoids -ed + sqrt(disc) cancellation when ed >= 0
    if ed >= 0.0 {
        let denom = ed + sd;
        if denom > 0.0 { gap / denom } else { 0.0 }
    } else {
        (-ed + sd) / dd
    }
}

/// Cauchy / Newton dogleg point inside radius `delta`.
pub fn dogleg_direction(hess: &Array2<f64>, grad: &Array1<f64>, delta: f64) -> Array1<f64> {
    let radius = delta.max(1e-16);
    let p_b = shifted_newton(hess, grad);
    let nb = l2(&p_b);
    if nb <= radius {
        return p_b;
    }
    let hg = hess.dot2(grad);
    let ghg = grad.dot2(&hg);
    let gg = grad.dot2(grad);
    if gg <= 0.0 {
        return Array1::zeros(grad.len());
    }
    let p_u = if ghg > 1e-16 {
        grad.mapv(|v| -(gg / ghg) * v)
    } else {
        let ng = gg.sqrt();
        return grad.mapv(|v| -radius * v / ng);
    };
    let nu = l2(&p_u);
    if nu >= radius {
        return p_u.mapv(|v| v * (radius / nu));
    }
    let diff = &p_b - &p_u;
    let a = diff.dot2(&diff);
    if a <= 1e-32 {
        return p_u;
    }
    let b = 2.0 * p_u.dot2(&diff);
    let c = p_u.dot2(&p_u) - radius * radius;
    // Kahan Citardauq positive root: avoids -b + sqrt(disc) cancellation when b >= 0 and |4ac| << b^2
    let disc = b.mul_add(b, -4.0 * a * c).max(0.0);
    let sd = disc.sqrt();
    let tau_raw = if b >= 0.0 {
        let denom = b + sd;
        if denom > 0.0 { -2.0 * c / denom } else { 0.0 }
    } else {
        (-b + sd) / (2.0 * a)
    };
    let tau = tau_raw.clamp(0.0, 1.0);
    &p_u + &(&diff * tau)
}

/// Cauchy point inside the Euclidean ball of radius `delta`.
///
/// Nocedal and Wright, equations 4.11–4.12. `τ = 1` when `gᵀ B g ≤ 0`
/// (the quadratic model is unbounded below along `-g`); otherwise
/// `τ = min(1, ||g||³ / (Δ gᵀ B g))`. The step is `-τ Δ g / ||g||`.
pub fn cauchy_point(hess: &Array2<f64>, grad: &Array1<f64>, delta: f64) -> Array1<f64> {
    let radius = delta.max(0.0);
    let gg = grad.dot2(grad);
    if !(gg.is_finite() && gg > 0.0 && radius.is_finite() && radius > 0.0) {
        return Array1::zeros(grad.len());
    }
    let ng = gg.sqrt();
    let ghg = grad.dot2(&hess.dot2(grad));
    let tau = if !ghg.is_finite() || ghg <= 0.0 {
        1.0
    } else {
        (gg * ng / (radius * ghg)).min(1.0)
    };
    grad.mapv(|v| -tau * radius * v / ng)
}

/// Predicted reduction `-g·p - 1/2 p·H p`.
pub fn predicted_reduction(hess: &Array2<f64>, grad: &Array1<f64>, p: &Array1<f64>) -> f64 {
    let hp = hess.dot2(p);
    -grad.dot2(p) - 0.5 * p.dot2(&hp)
}

/// Trust-region ratio `ared / pred`.
pub fn reduction_ratio(ared: f64, pred: f64) -> f64 {
    if pred.abs() <= 1e-16 {
        if ared >= 0.0 { 1.0 } else { -1.0 }
    } else {
        ared / pred
    }
}

/// Burdakov, Gong, Zikrin, and Yuan, Math. Program. Comput. 9, 101-134
/// (2017), <https://doi.org/10.1007/s12532-016-0109-7>, Algorithm 1 with
/// the Section 9 constants: `tau2 = 0.25`, `tau3 = 0.75`, `eta1 = 0.25`,
/// `eta2 = 0.5`, `eta3 = 0.8`, `eta4 = 2`. `snorm` is the step taken or
/// refused. This is the ray-truncation radius, not
/// [`crate::Solver::set_lbfgs_trust`].
pub(crate) fn burdakov_radius(radius: f64, rho: f64, snorm: f64) -> f64 {
    if rho < RHO_BAD {
        (0.25 * radius).min(0.5 * snorm)
    } else if rho >= RHO_GOOD && snorm >= BOUNDARY * radius {
        2.0 * radius
    } else {
        radius
    }
}

/// Nocedal-Wright radius update. Returns the new radius.
pub fn update_radius(radius: f64, rho: f64, pnorm: f64, rmax: f64) -> f64 {
    let r = radius.max(1e-16);
    if rho < RHO_BAD {
        (0.25 * r).max(1e-16)
    } else if rho > RHO_GOOD && pnorm >= BOUNDARY * r {
        (2.0 * r).min(rmax.max(r))
    } else {
        r
    }
}

/// True when the trial point is accepted (`ρ > 0`).
pub fn accept_ratio(rho: f64) -> bool {
    rho > 0.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn burdakov_shrinks_a_poor_ratio_and_grows_a_full_step() {
        assert!((burdakov_radius(1.0, 0.0, 0.4) - 0.2).abs() < 1e-15);
        assert!((burdakov_radius(1.0, 0.9, 0.9) - 2.0).abs() < 1e-15);
        assert!((burdakov_radius(1.0, 0.5, 1.0) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn dogleg_takes_the_newton_point_inside_a_large_radius() {
        let h = Array2::<f64>::eye(2) * 2.0;
        let g = array![2.0, 0.0];
        let p = dogleg_direction(&h, &g, 10.0);
        assert!((p[0] + 1.0).abs() < 1e-10);
        assert!(p[1].abs() < 1e-10);
    }

    #[test]
    fn dogleg_stays_on_the_trust_sphere() {
        let h = Array2::<f64>::eye(2) * 2.0;
        let g = array![2.0, 0.0];
        let p = dogleg_direction(&h, &g, 0.1);
        let n = l2(&p);
        assert!((n - 0.1).abs() < 1e-12);
        assert!(p[0] < 0.0);
    }

    #[test]
    fn cauchy_point_runs_to_the_boundary_on_negative_curvature() {
        let h = array![[1.0, 0.0], [0.0, -4.0]];
        let g = array![0.0, 1.0];
        let p = cauchy_point(&h, &g, 0.5);
        assert!((p[1] + 0.5).abs() < 1e-12);
        assert!(p[0].abs() < 1e-12);
        assert!(g.dot(&p) < 0.0);
    }
}
