//! Dense BFGS, L-BFGS, SR1, and Powell symmetric Broyden (SR2).

use crate::vecops::Dot2;
use eindir_core::{DifferentiableObjective, Objective};
use ndarray::{Array1, Array2};

use crate::control::Control;
use crate::error::{Error, Result};
use crate::linesearch::LineSearch;
use crate::observer::{IterationObserver, IterationView, ObserverSignal};
use crate::report::Report;
use crate::step::{
    apply_caps, energy_noise_report, implicit_atom_cap, l2, next_istep, one_shot_report, qn_istep,
    stop_if_unmoved, take_step,
};
use crate::stop::{Counted, StopRules, counted, stop_after};
use crate::trust::{
    accept_ratio, cauchy_point, dogleg_direction, predicted_reduction, reduction_ratio,
    update_radius,
};

const CURVATURE: f64 = 1e-12;

/// Relative factor on an SR1 denominator.
///
/// The direct update refuses when `|d . s|` is at most
/// [`crate::qn_irc::HESSIAN_CURVATURE_FLOOR`], and when `|d . s|` is
/// below this factor times [`crate::vecops::nrm2`] of `d` times
/// [`crate::vecops::nrm2`] of `s`. `d` is `y - B s`. The product
/// `d . s` is the one `sr1_hessian_update` forms. The absolute
/// comparison is tested first.
///
/// The inverse update refuses when `|u . y|` is below this factor
/// times [`crate::vecops::nrm2`] of `u` times [`crate::vecops::nrm2`]
/// of `y`, or when `|u . y|` is at most the local `CURVATURE`
/// constant. `u` is `s - H y`. The product `u . y` is the one
/// `sr1_inverse_update` forms. The relative comparison is tested
/// first. The C constant is `RGMIN_SR1_DENOMINATOR_SKIP`.
pub const SR1_DENOMINATOR_SKIP: f64 = 1e-8;

/// Inverse-BFGS (Nocedal-Wright 6.17).
///
/// Broyden, *The Convergence of a Class of Double-rank Minimization
/// Algorithms 1. General Considerations*,
/// <https://doi.org/10.1093/imamat/6.1.76>.
/// Fletcher, *A new approach to variable metric algorithms*,
/// <https://doi.org/10.1093/comjnl/13.3.317>.
/// Shanno, *Conditioning of quasi-Newton methods for function
/// minimization*, <https://doi.org/10.1090/s0025-5718-1970-0274029-x>.
/// Nocedal and Wright, *Numerical Optimization*,
/// <https://doi.org/10.1007/978-0-387-40065-5>.
pub fn minimize_bfgs<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    linesearch: LineSearch,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    minimize_bfgs_observed(obj, init, control, linesearch, None)
}

/// BFGS with an optional per-iteration observer callback.
pub fn minimize_bfgs_observed<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    linesearch: LineSearch,
    observer: Option<&mut dyn IterationObserver>,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    counted(obj, control, |obj| {
        bfgs_counted(obj, init, control, linesearch, observer)
    })
}

fn bfgs_counted<O>(
    obj: &Counted<'_, O>,
    init: impl Into<Array1<f64>>,
    control: &Control,
    linesearch: LineSearch,
    mut observer: Option<&mut dyn IterationObserver>,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let mut pos = start(obj, init)?;
    let n = pos.len();
    let (mut value, mut grad) = obj.value_and_gradient(pos.view());
    crate::step::refuse_non_finite(value, &grad)?;
    let mut h = Array2::<f64>::eye(n);
    let mut istep = control.istep;
    let mut stops = StopRules::from_start(value);

    for step in 0..control.maxiter {
        let gnorm = l2(&grad);
        if control.halt(gnorm, grad.len()).is_some() {
            return control.deliver(done(value, pos, step, gnorm, grad.len(), control, false));
        }
        let dir = -h.dot2(&grad);
        let old = pos.clone();
        let gold = grad.clone();
        // The Wolfe search is the step control. A per-atom default
        // would cut alpha_max and refuse the longer accepted steps.
        // A positive Euclidean maxmove still bounds the trial.
        let t = take_step(
            obj,
            &pos,
            value,
            &grad,
            dir.view(),
            istep,
            linesearch,
            control,
            None,
        );
        if t.energy_noise {
            return control.deliver(energy_noise_report(value, pos, step + 1, gnorm));
        }
        if let Some(stop) = stop_if_unmoved(control, !t.moved, value, pos.clone(), step + 1, gnorm)
        {
            return stop;
        }
        let moved = t.moved;
        let step_length = if moved && observer.is_some() {
            crate::observer::separation(t.x.view(), old.view())
        } else {
            0.0
        };
        pos = t.x;
        value = t.f;
        grad = t.g;
        if moved
            && let Some(obs) = observer.as_deref_mut()
            && obs.observe(IterationView {
                iteration: step,
                x: pos.view(),
                value,
                grad_norm: l2(&grad),
                step_length,
            }) == ObserverSignal::Stop
        {
            return control.deliver(
                one_shot_report(
                    value,
                    pos,
                    step + 1,
                    l2(&grad),
                    crate::report::Status::ObserverStop,
                )
                .with_stop_reason(crate::StopReason::ObserverRequested),
            );
        }
        if moved {
            let s = &pos - &old;
            let y = &grad - &gold;
            bfgs_inverse_update(&mut h, &s, &y);
        }
        istep = qn_istep(control);
        if let Some(status) = stop_after(&mut stops, control, obj, value, moved, &grad) {
            return control.deliver(one_shot_report(value, pos, step + 1, l2(&grad), status));
        }
    }
    control.deliver(done(
        value,
        pos,
        control.maxiter,
        l2(&grad),
        grad.len(),
        control,
        true,
    ))
}

/// L-BFGS two-loop recursion (Nocedal-Wright 7.4), scaling 7.20.
///
/// Delegates the pair history and two-loop map to [`crate::Lbfgs`].
/// Nocedal, *Updating quasi-Newton matrices with limited storage*,
/// <https://doi.org/10.1090/s0025-5718-1980-0572855-7>.
/// Liu and Nocedal, *On the limited memory BFGS method for large scale
/// optimization*, <https://doi.org/10.1007/BF01589116>.
/// Nocedal and Wright, *Numerical Optimization*,
/// <https://doi.org/10.1007/978-0-387-40065-5>.
pub fn minimize_lbfgs<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    linesearch: LineSearch,
    memory: usize,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let mut solver = crate::lbfgs::Lbfgs::with_capacity(memory);
    solver.norm = crate::lbfgs::GradNorm::Euclidean;
    solver.gtol = control.gtol;
    solver.minimize_objective_observed(obj, init, control, linesearch, None)
}

/// L-BFGS with an optional per-iteration observer callback.
pub fn minimize_lbfgs_observed<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    linesearch: LineSearch,
    memory: usize,
    observer: Option<&mut dyn IterationObserver>,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let mut solver = crate::lbfgs::Lbfgs::with_capacity(memory);
    solver.norm = crate::lbfgs::GradNorm::Euclidean;
    solver.gtol = control.gtol;
    solver.minimize_objective_observed(obj, init, control, linesearch, observer)
}

/// SR1 in a trust region (Nocedal-Wright 6.24 and algorithm 4.1).
///
/// The model Hessian starts at `I` and updates
/// `B+ = B + δδᵀ / (δᵀ s)`, `δ = y - Bs`, skipping
/// `|δᵀ s| < 1e-8 ||δ|| ||s||` (Nocedal-Wright 6.26). A positive-definite
/// model takes a dogleg step; an indefinite model takes the Cauchy point,
/// which stays downhill for the model when `-B^{-1} g` does not. `linesearch`
/// is accepted and ignored: a line search on the inverse SR1 Hessian is the
/// defect this replaces.
///
/// Nocedal and Wright, *Numerical Optimization*,
/// <https://doi.org/10.1007/978-0-387-40065-5>.
pub fn minimize_sr1<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    linesearch: LineSearch,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    minimize_sr1_observed(obj, init, control, linesearch, None)
}

/// SR1 trust-region solver with an optional per-iteration observer callback.
pub fn minimize_sr1_observed<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    linesearch: LineSearch,
    observer: Option<&mut dyn IterationObserver>,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let _ = linesearch;
    minimize_sr_trust(
        obj,
        init,
        control,
        |hessian, step, gradient_change| {
            let _ = sr1_hessian_update(hessian, step, gradient_change);
        },
        observer,
    )
}

/// Powell symmetric Broyden in the same trust region as SR1.
///
/// `B+ = B + (δ sᵀ + s δᵀ) / (sᵀ s) - (δᵀ s) s sᵀ / (sᵀ s)²`
/// with `δ = y - Bs`. This is the symmetric rank-2 least-change update:
/// `B+` is symmetric when `B` is, and `B+ s = y`. The historical
/// `sr2.hpp` map `B += δ (y + Bs)ᵀ / (δᵀ s)` is neither symmetric nor
/// secant. `linesearch` is ignored for the same reason as [`minimize_sr1`].
///
/// Powell, *A new algorithm for unconstrained optimization*, in
/// *Nonlinear Programming*, Academic Press, 1970.
pub fn minimize_sr2<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    linesearch: LineSearch,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    minimize_sr2_observed(obj, init, control, linesearch, None)
}

/// SR2 trust-region solver with an optional per-iteration observer callback.
pub fn minimize_sr2_observed<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    linesearch: LineSearch,
    observer: Option<&mut dyn IterationObserver>,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let _ = linesearch;
    minimize_sr_trust(obj, init, control, sr2_hessian_update, observer)
}

fn minimize_sr_trust<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    update: fn(&mut Array2<f64>, &Array1<f64>, &Array1<f64>),
    observer: Option<&mut dyn IterationObserver>,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    counted(obj, control, |obj| {
        sr_trust_counted(obj, init, control, update, observer)
    })
}

fn sr_trust_counted<O>(
    obj: &Counted<'_, O>,
    init: impl Into<Array1<f64>>,
    control: &Control,
    update: fn(&mut Array2<f64>, &Array1<f64>, &Array1<f64>),
    mut observer: Option<&mut dyn IterationObserver>,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let mut pos = start(obj, init)?;
    let n = pos.len();
    let (mut value, mut grad) = obj.value_and_gradient(pos.view());
    crate::step::refuse_non_finite(value, &grad)?;
    let mut stops = StopRules::from_start(value);
    let mut b = Array2::<f64>::eye(n);
    let atom_cap = implicit_atom_cap(control);
    let (mut radius, rmax) = sr_trust_limits(control.istep, n, atom_cap, control.maxmove_cap());

    for step in 0..control.maxiter {
        let gnorm = l2(&grad);
        if control.halt(gnorm, grad.len()).is_some() {
            return control.deliver(done(value, pos, step, gnorm, grad.len(), control, false));
        }
        let dir = sr_trust_direction(&b, &grad, radius);
        let mut trial = &pos + &dir;
        apply_caps(&pos, &mut trial, atom_cap, control.maxmove_cap());
        trial = obj.bounds().clip(trial.view());
        let mut moved = false;
        let mut step_length = 0.0;
        'attempt: {
            let p = &trial - &pos;
            let pnorm = l2(&p);
            if !(pnorm.is_finite() && pnorm > 1e-16) {
                let shrunk = update_radius(radius, -1.0, 0.0, rmax);
                let fixed = pnorm.is_finite() && shrunk == radius;
                if let Some(stop) =
                    stop_if_unmoved(control, fixed, value, pos.clone(), step + 1, gnorm)
                {
                    return stop;
                }
                radius = shrunk;
                break 'attempt;
            }
            let (ft, gt) = obj.value_and_gradient(trial.view());
            if !ft.is_finite() || gt.iter().any(|v| !v.is_finite()) {
                radius = update_radius(radius, -1.0, pnorm, rmax);
                break 'attempt;
            }
            let pred = predicted_reduction(&b, &grad, &p);
            let rho = reduction_ratio(value - ft, pred);
            radius = update_radius(radius, rho, pnorm, rmax);
            if accept_ratio(rho) {
                let s = &trial - &pos;
                let y = &gt - &grad;
                update(&mut b, &s, &y);
                step_length = l2(&s);
                pos = trial;
                value = ft;
                grad = gt;
                moved = true;
            }
        }
        if moved
            && let Some(obs) = observer.as_deref_mut()
            && obs.observe(IterationView {
                iteration: step,
                x: pos.view(),
                value,
                grad_norm: l2(&grad),
                step_length,
            }) == ObserverSignal::Stop
        {
            return control.deliver(
                one_shot_report(
                    value,
                    pos,
                    step + 1,
                    l2(&grad),
                    crate::report::Status::ObserverStop,
                )
                .with_stop_reason(crate::StopReason::ObserverRequested),
            );
        }
        if let Some(status) = stop_after(&mut stops, control, obj, value, moved, &grad) {
            return control.deliver(one_shot_report(value, pos, step + 1, l2(&grad), status));
        }
    }
    control.deliver(done(
        value,
        pos,
        control.maxiter,
        l2(&grad),
        grad.len(),
        control,
        true,
    ))
}

/// Steepest descent: `d = -g` every iteration.
///
/// Nocedal and Wright, *Numerical Optimization*,
/// <https://doi.org/10.1007/978-0-387-40065-5>.
pub fn minimize_sd<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    linesearch: LineSearch,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    minimize_sd_observed(obj, init, control, linesearch, None)
}

/// Steepest descent with an optional per-iteration observer callback.
pub fn minimize_sd_observed<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    linesearch: LineSearch,
    observer: Option<&mut dyn IterationObserver>,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    counted(obj, control, |obj| {
        sd_counted(obj, init, control, linesearch, observer)
    })
}

fn sd_counted<O>(
    obj: &Counted<'_, O>,
    init: impl Into<Array1<f64>>,
    control: &Control,
    linesearch: LineSearch,
    mut observer: Option<&mut dyn IterationObserver>,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let mut pos = start(obj, init)?;
    let (mut value, mut grad) = obj.value_and_gradient(pos.view());
    crate::step::refuse_non_finite(value, &grad)?;
    let mut istep = control.istep;
    let mut stops = StopRules::from_start(value);
    for step in 0..control.maxiter {
        let gnorm = l2(&grad);
        if control.halt(gnorm, grad.len()).is_some() {
            return control.deliver(done(value, pos, step, gnorm, grad.len(), control, false));
        }
        let dir = grad.mapv(|g| -g);
        let t = take_step(
            obj,
            &pos,
            value,
            &grad,
            dir.view(),
            istep,
            linesearch,
            control,
            implicit_atom_cap(control),
        );
        if t.energy_noise {
            return control.deliver(energy_noise_report(value, pos, step + 1, gnorm));
        }
        let next = next_istep(t.alpha, control);
        let moved = t.moved;
        let step_length = if moved && observer.is_some() {
            crate::observer::separation(t.x.view(), pos.view())
        } else {
            0.0
        };
        let fixed = !moved && next == istep;
        if let Some(stop) = stop_if_unmoved(control, fixed, value, pos.clone(), step + 1, gnorm) {
            return stop;
        }
        pos = t.x;
        value = t.f;
        grad = t.g;
        istep = next;
        if moved
            && let Some(obs) = observer.as_deref_mut()
            && obs.observe(IterationView {
                iteration: step,
                x: pos.view(),
                value,
                grad_norm: l2(&grad),
                step_length,
            }) == ObserverSignal::Stop
        {
            return control.deliver(
                one_shot_report(
                    value,
                    pos,
                    step + 1,
                    l2(&grad),
                    crate::report::Status::ObserverStop,
                )
                .with_stop_reason(crate::StopReason::ObserverRequested),
            );
        }
        if let Some(status) = stop_after(&mut stops, control, obj, value, moved, &grad) {
            return control.deliver(one_shot_report(value, pos, step + 1, l2(&grad), status));
        }
    }
    control.deliver(done(
        value,
        pos,
        control.maxiter,
        l2(&grad),
        grad.len(),
        control,
        true,
    ))
}

fn start<O>(obj: &O, init: impl Into<Array1<f64>>) -> Result<Array1<f64>>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let pos = init.into();
    if pos.len() != Objective::dim(obj) {
        return Err(Error::Dim {
            got: pos.len(),
            dim: Objective::dim(obj),
        });
    }
    Ok(obj.bounds().clip(pos.view()))
}

fn done(
    value: f64,
    coords: Array1<f64>,
    steps: usize,
    grad_norm: f64,
    n_free: usize,
    control: &Control,
    exhausted: bool,
) -> Report {
    one_shot_report(
        value,
        coords,
        steps,
        grad_norm,
        control.finish_status(grad_norm, n_free, exhausted),
    )
}

/// Nocedal-Wright 6.20: `s·y / y·y`, the inverse-Hessian scale of a
/// pair. `None` when the curvature is not safely positive.
pub(crate) fn secant_scale(s: &Array1<f64>, y: &Array1<f64>) -> Option<f64> {
    let sy = s.dot2(y);
    let yy = y.dot2(y);
    (sy > CURVATURE && yy > 0.0).then_some(sy / yy)
}

/// Whether the BFGS update accepts the pair. A rejected pair leaves `H` as it was.
pub(crate) fn bfgs_accepts_pair(s: &Array1<f64>, y: &Array1<f64>) -> bool {
    y.dot2(s) > CURVATURE
}

/// Inverse BFGS, Nocedal-Wright 6.17:
/// `H+ = (I - ρ s y^T) H (I - ρ y s^T) + ρ s s^T`, `ρ = 1/(y·s)`.
pub(crate) fn bfgs_inverse_update(h: &mut Array2<f64>, s: &Array1<f64>, y: &Array1<f64>) {
    if !bfgs_accepts_pair(s, y) {
        return;
    }
    let ys = y.dot2(s);
    let rho = 1.0 / ys;
    let hy = h.dot2(y);
    let yhy = y.dot2(&hy);
    let n = s.len();
    let mut hp = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            let mut acc = crate::vecops::Acc::from_value(h[(i, j)]);
            acc.sub_prod(rho * s[i], hy[j]);
            acc.sub_prod(rho * hy[i], s[j]);
            acc.add_prod(rho * rho * yhy * s[i], s[j]);
            acc.add_prod(rho * s[i], s[j]);
            hp[(i, j)] = acc.value();
        }
    }
    *h = hp;
}

/// Powell symmetric Broyden: `B+ s = y` and `B+` stays symmetric.
pub(crate) fn sr2_hessian_update(b: &mut Array2<f64>, s: &Array1<f64>, y: &Array1<f64>) {
    if s.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite()) {
        return;
    }
    let ss = s.dot2(s);
    if !(ss.is_finite() && ss > CURVATURE) {
        return;
    }
    let delta = y - &b.dot2(s);
    let ds = delta.dot2(s);
    if !ds.is_finite() {
        return;
    }
    let n = s.len();
    let inv_ss = 1.0 / ss;
    let inv_ss2 = inv_ss * inv_ss;
    for i in 0..n {
        for j in 0..n {
            b[(i, j)] += (delta[i] * s[j] + s[i] * delta[j]) * inv_ss - ds * s[i] * s[j] * inv_ss2;
        }
    }
}

/// Initial trust radius and its cap.
///
/// An atom cap builds a Euclidean ball that can realize one capped
/// per-atom step (`cap * sqrt(n_atoms)`). Without one, the radius opens
/// at `max(istep, 1)` and may grow by a factor of eight.
pub(crate) fn sr_trust_limits(
    istep: f64,
    dim: usize,
    atom_maxmove: Option<f64>,
    maxmove: Option<f64>,
) -> (f64, f64) {
    let step = if istep.is_finite() && istep > 0.0 {
        istep
    } else {
        1e-8
    };
    if let Some(cap) = atom_maxmove.filter(|c| c.is_finite() && *c > 0.0) {
        let n_atoms = (dim / 3).max(1) as f64;
        let ball = (cap * n_atoms.sqrt()).max(step);
        return (ball, ball);
    }
    let radius = step.max(1.0);
    let rmax = maxmove
        .filter(|c| c.is_finite() && *c > 0.0)
        .map(|c| c.max(radius))
        .unwrap_or_else(|| (8.0 * radius).max(radius));
    (radius, rmax)
}

/// Dogleg when `B` is positive definite, otherwise the Cauchy point.
pub(crate) fn sr_trust_direction(b: &Array2<f64>, grad: &Array1<f64>, radius: f64) -> Array1<f64> {
    let rhs = grad.mapv(|g| -g);
    if solve_spd(b, &rhs).is_some() {
        dogleg_direction(b, grad, radius)
    } else {
        cauchy_point(b, grad, radius)
    }
}

/// Cholesky solve of `A x = rhs` for a symmetric positive-definite `A`.
///
/// `None` when `A` is not square of the right size, not symmetric to
/// `1e-10` relative, or a pivot `l_kk^2` is not above `1e-14` times the
/// largest diagonal entry: the factorisation is the SPD test, so a
/// matrix that would make `-A^{-1} g` an ascent direction never yields
/// one.
pub(crate) fn solve_spd(a: &Array2<f64>, rhs: &Array1<f64>) -> Option<Array1<f64>> {
    let n = rhs.len();
    if a.nrows() != n || a.ncols() != n {
        return None;
    }
    let scale = (0..n).map(|i| a[(i, i)].abs()).fold(0.0_f64, f64::max);
    if !(scale.is_finite() && scale > 0.0) {
        return None;
    }
    for i in 0..n {
        for j in 0..i {
            if (a[(i, j)] - a[(j, i)]).abs() > 1e-10 * scale {
                return None;
            }
        }
    }
    let mut l = Array2::<f64>::zeros((n, n));
    for j in 0..n {
        let mut d = crate::vecops::Acc::from_value(a[(j, j)]);
        for k in 0..j {
            d.sub_prod(l[(j, k)], l[(j, k)]);
        }
        if d.value().is_nan() || d.value() <= 1e-14 * scale {
            return None;
        }
        let ljj = d.value().sqrt();
        l[(j, j)] = ljj;
        for i in (j + 1)..n {
            let mut v = crate::vecops::Acc::from_value(a[(i, j)]);
            for k in 0..j {
                v.sub_prod(l[(i, k)], l[(j, k)]);
            }
            l[(i, j)] = v.value() / ljj;
        }
    }
    let mut y = rhs.clone();
    for i in 0..n {
        for k in 0..i {
            y[i] -= l[(i, k)] * y[k];
        }
        y[i] /= l[(i, i)];
    }
    for i in (0..n).rev() {
        for k in (i + 1)..n {
            y[i] -= l[(k, i)] * y[k];
        }
        y[i] /= l[(i, i)];
    }
    y.iter().all(|v| v.is_finite()).then_some(y)
}

/// Gaussian elimination with partial pivoting for `A x = rhs`.
pub(crate) fn solve_dense(a: &Array2<f64>, rhs: &Array1<f64>) -> Option<Array1<f64>> {
    let n = rhs.len();
    let mut m = a.clone();
    let mut x = rhs.clone();
    for k in 0..n {
        let mut piv = k;
        let mut best = m[(k, k)].abs();
        for i in (k + 1)..n {
            let v = m[(i, k)].abs();
            if v > best {
                best = v;
                piv = i;
            }
        }
        if best <= CURVATURE {
            return None;
        }
        if piv != k {
            for j in 0..n {
                let tmp = m[(k, j)];
                m[(k, j)] = m[(piv, j)];
                m[(piv, j)] = tmp;
            }
            let tmp = x[k];
            x[k] = x[piv];
            x[piv] = tmp;
        }
        let akk = m[(k, k)];
        for i in (k + 1)..n {
            let f = m[(i, k)] / akk;
            m[(i, k)] = 0.0;
            for j in (k + 1)..n {
                m[(i, j)] -= f * m[(k, j)];
            }
            x[i] -= f * x[k];
        }
    }
    for i in (0..n).rev() {
        let mut acc = crate::vecops::Acc::from_value(x[i]);
        for j in (i + 1)..n {
            acc.sub_prod(m[(i, j)], x[j]);
        }
        let di = m[(i, i)];
        if di.abs() <= CURVATURE {
            return None;
        }
        x[i] = acc.value() / di;
    }
    Some(x)
}

/// Why [`sr1_hessian_update`] left the matrix as it was, or wrote it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Sr1HessianOutcome {
    /// A stored bit changed.
    Updated,
    /// The correction stored the same bits.
    Unchanged,
    /// `s`, `y`, or `d . s` is not finite. The matrix is unchanged.
    NonFinite,
    /// `|d . s|` is at most [`crate::qn_irc::HESSIAN_CURVATURE_FLOOR`].
    RefusedAbsolute,
    /// `|d . s|` is below [`SR1_DENOMINATOR_SKIP`] times the lengths.
    RefusedRelative,
}

/// Direct SR1: `B += δ δᵀ / (δᵀ s)`, `δ = y - Bs` (Nocedal-Wright 6.24).
///
/// Leaves `b` unchanged when `s` or `y` is not finite, when `δᵀ s` is
/// not finite, when `|δᵀ s|` is at most
/// [`crate::qn_irc::HESSIAN_CURVATURE_FLOOR`], when `|δᵀ s|` is below
/// [`SR1_DENOMINATOR_SKIP`] times the lengths, or when the correction
/// stores the same bits. The lengths are [`crate::vecops::nrm2`]. The
/// product `δᵀ s` is the one this function forms. The absolute
/// comparison is tested before the relative one.
pub(crate) fn sr1_hessian_update(
    b: &mut Array2<f64>,
    s: &Array1<f64>,
    y: &Array1<f64>,
) -> Sr1HessianOutcome {
    if s.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite()) {
        return Sr1HessianOutcome::NonFinite;
    }
    let delta = y - &b.dot2(s);
    let ds = delta.dot2(s);
    let dn = l2(&delta);
    let sn = l2(s);
    if !ds.is_finite() {
        return Sr1HessianOutcome::NonFinite;
    }
    if ds.abs() <= crate::qn_irc::HESSIAN_CURVATURE_FLOOR {
        return Sr1HessianOutcome::RefusedAbsolute;
    }
    if ds.abs() < SR1_DENOMINATOR_SKIP * dn * sn {
        return Sr1HessianOutcome::RefusedRelative;
    }
    let saved: Vec<u64> = b.iter().map(|value| value.to_bits()).collect();
    let n = s.len();
    for i in 0..n {
        for j in 0..n {
            b[(i, j)] += delta[i] * delta[j] / ds;
        }
    }
    if b.iter()
        .zip(saved.iter())
        .any(|(value, bits)| value.to_bits() != *bits)
    {
        Sr1HessianOutcome::Updated
    } else {
        Sr1HessianOutcome::Unchanged
    }
}

/// Inverse SR1: `H += u u^T / (u·y)`, `u = s - Hy` (Nocedal-Wright 6.25).
pub(crate) fn sr1_inverse_update(h: &mut Array2<f64>, s: &Array1<f64>, y: &Array1<f64>) {
    let hy = h.dot2(y);
    let u = s - &hy;
    let uy = u.dot2(y);
    let un = l2(&u);
    let yn = l2(y);
    if uy.abs() < SR1_DENOMINATOR_SKIP * un * yn || uy.abs() <= CURVATURE {
        return;
    }
    let n = s.len();
    for i in 0..n {
        for j in 0..n {
            h[(i, j)] += u[i] * u[j] / uy;
        }
    }
}

#[cfg(test)]
mod update_tests {
    use super::*;
    use ndarray::array;

    /// Powell's symmetric Broyden update satisfies `B+ s = y` and stays
    /// symmetric. The historical `sr2.hpp` rank-1 map does neither.
    #[test]
    fn sr2_update_meets_the_secant_condition_and_stays_symmetric() {
        let mut b = Array2::<f64>::eye(2);
        let s = array![1.0, 0.5];
        let y = array![2.0, -0.25];
        sr2_hessian_update(&mut b, &s, &y);
        let bs = b.dot(&s);
        assert!(
            (bs[0] - y[0]).abs() < 1e-10 && (bs[1] - y[1]).abs() < 1e-10,
            "secant failed: Bs = {bs:?}, y = {y:?}, B = {b:?}"
        );
        assert!(
            (b[(0, 1)] - b[(1, 0)]).abs() < 1e-12,
            "symmetry failed: B = {b:?}"
        );
    }

    #[test]
    fn sr1_update_meets_the_secant_condition() {
        let mut b = Array2::<f64>::eye(2);
        let s = array![1.0, 0.5];
        let y = array![2.0, -0.25];
        sr1_hessian_update(&mut b, &s, &y);
        let bs = b.dot(&s);
        assert!(
            (bs[0] - y[0]).abs() < 1e-10 && (bs[1] - y[1]).abs() < 1e-10,
            "secant failed: Bs = {bs:?}"
        );
        assert!((b[(0, 1)] - b[(1, 0)]).abs() < 1e-12);
    }

    /// `B + d dᵀ / (d·s)` on a 3 by 3 identity, `d = y - Bs`.
    /// The stored bits match that hand product. `|d·s|` at the 1e-12
    /// floor, and `|d·s|` below `1e-8 |d| |s|`, each leave the matrix
    /// bit-identical. One ulp above the absolute floor is written.
    #[test]
    fn sr1_update_matches_the_hand_rank_one_and_skips_both_floors() {
        let start = Array2::<f64>::eye(3);
        let s = array![1.0, 0.0, 0.0];
        let y = array![2.0, 1.0, 0.5];
        let d = [1.0, 1.0, 0.5];
        let ds = 1.0;
        let mut expect = start.clone();
        for i in 0..3 {
            for j in 0..3 {
                expect[(i, j)] += d[i] * d[j] / ds;
            }
        }
        assert_eq!(expect[(0, 0)].to_bits(), 2.0f64.to_bits());
        assert_eq!(expect[(0, 1)].to_bits(), 1.0f64.to_bits());
        assert_eq!(expect[(0, 2)].to_bits(), 0.5f64.to_bits());
        assert_eq!(expect[(1, 1)].to_bits(), 2.0f64.to_bits());
        assert_eq!(expect[(1, 2)].to_bits(), 0.5f64.to_bits());
        assert_eq!(expect[(2, 2)].to_bits(), 1.25f64.to_bits());
        let mut got = start.clone();
        sr1_hessian_update(&mut got, &s, &y);
        assert_eq!(bits_of(&got), bits_of(&expect));

        let axis = array![1.0, 0.0];
        let mut absolute = array![[0.0, 0.0], [0.0, 7.5]];
        let floor_y = array![1e-12, 0.0];
        let delta = &floor_y - &absolute.dot(&axis);
        let prod = delta.dot(&axis);
        let rel = 1e-8 * l2(&delta) * l2(&axis);
        assert!(prod.abs() <= 1e-12);
        assert!(prod.abs() >= rel);
        let saved = bits_of(&absolute);
        sr1_hessian_update(&mut absolute, &axis, &floor_y);
        assert_eq!(bits_of(&absolute), saved);

        let mut relative = array![[0.0, 0.0], [0.0, 7.5]];
        let off = array![1e-10, 1.0];
        let delta = &off - &relative.dot(&axis);
        let prod = delta.dot(&axis);
        let rel = 1e-8 * l2(&delta) * l2(&axis);
        assert!(prod.abs() > 1e-12);
        assert!(prod.abs() < rel);
        let saved = bits_of(&relative);
        sr1_hessian_update(&mut relative, &axis, &off);
        assert_eq!(bits_of(&relative), saved);

        let above = f64::from_bits(1e-12_f64.to_bits() + 1);
        let mut lifted = array![[0.0, 0.0], [0.0, 7.5]];
        let y_above = array![above, 0.0];
        let delta = &y_above - &lifted.dot(&axis);
        let prod = delta.dot(&axis);
        let rel = 1e-8 * l2(&delta) * l2(&axis);
        assert!(prod.abs() > 1e-12);
        assert!(prod.abs() >= rel);
        let mut expect = lifted.clone();
        expect[(0, 0)] += delta[0] * delta[0] / prod;
        sr1_hessian_update(&mut lifted, &axis, &y_above);
        assert_eq!(bits_of(&lifted), bits_of(&expect));
        assert_ne!(lifted[(0, 0)].to_bits(), 0.0f64.to_bits());
    }

    fn bits_of(m: &Array2<f64>) -> Vec<u64> {
        m.iter().map(|v| v.to_bits()).collect()
    }

    /// A repeat of a pair the update already meets has a zero curvature
    /// increment, so the matrix is left as it was.
    #[test]
    fn sr1_update_skips_a_vanishing_increment() {
        let mut b = Array2::<f64>::eye(2);
        let s = array![1.0, 0.0];
        let y = array![4.0, 0.0];
        sr1_hessian_update(&mut b, &s, &y);
        let bs = b.dot(&s);
        assert!((bs[0] - y[0]).abs() < f64::EPSILON.sqrt());
        assert!((bs[1] - y[1]).abs() < f64::EPSILON.sqrt());
        let frozen = b.clone();
        sr1_hessian_update(&mut b, &s, &y);
        assert_eq!(b, frozen);
    }

    /// The absolute floor, the relative floor, a correction that
    /// stores the same bits, and a rank-one write are four outcomes.
    #[test]
    fn sr1_update_splits_a_floor_refusal_from_unchanged_bits() {
        let axis = array![1.0, 0.0];
        let mut absolute = array![[0.0, 0.0], [0.0, 7.5]];
        let saved = absolute.clone();
        assert_eq!(
            sr1_hessian_update(&mut absolute, &axis, &array![1e-12, 0.0]),
            Sr1HessianOutcome::RefusedAbsolute
        );
        assert_eq!(bits_of(&absolute), bits_of(&saved));

        let mut relative = array![[0.0, 0.0], [0.0, 7.5]];
        assert_eq!(
            sr1_hessian_update(&mut relative, &axis, &array![1e-10, 1.0]),
            Sr1HessianOutcome::RefusedRelative
        );
        assert_eq!(bits_of(&relative), bits_of(&saved));

        let mut same = array![[0.0, 0.0], [0.0, 5.0]];
        let s = array![1e154, 0.0];
        let y = array![1e-165, 0.0];
        let delta = &y - &same.dot(&s);
        let ds = delta.dot(&s);
        let rel = SR1_DENOMINATOR_SKIP * l2(&delta) * l2(&s);
        assert!(ds.is_finite() && ds.abs() > crate::qn_irc::HESSIAN_CURVATURE_FLOOR);
        assert!(ds.abs() >= rel);
        let frozen = same.clone();
        assert_eq!(
            sr1_hessian_update(&mut same, &s, &y),
            Sr1HessianOutcome::Unchanged
        );
        assert_eq!(bits_of(&same), bits_of(&frozen));

        let mut wrote = Array2::<f64>::eye(2);
        let step = array![1.0, 0.0];
        let grad = array![4.0, 0.0];
        assert_eq!(
            sr1_hessian_update(&mut wrote, &step, &grad),
            Sr1HessianOutcome::Updated
        );
        assert_eq!(wrote[(0, 0)].to_bits(), 4.0f64.to_bits());
    }

    /// `d = [1e-13, 1]` and `s = [1, 0]` meet both floors. The outcome
    /// names the absolute comparison, which is tested first.
    #[test]
    fn sr1_update_names_the_absolute_floor_when_both_hold() {
        let mut b = array![[0.0, 0.0], [0.0, 0.0]];
        let s = array![1.0, 0.0];
        let y = array![1e-13, 1.0];
        let delta = &y - &b.dot(&s);
        let ds = delta.dot(&s);
        let rel = SR1_DENOMINATOR_SKIP * l2(&delta) * l2(&s);
        assert_eq!(delta[0].to_bits(), 1e-13f64.to_bits());
        assert_eq!(delta[1].to_bits(), 1.0f64.to_bits());
        assert_eq!(s[0].to_bits(), 1.0f64.to_bits());
        assert_eq!(s[1].to_bits(), 0.0f64.to_bits());
        assert!(ds.abs() <= crate::qn_irc::HESSIAN_CURVATURE_FLOOR);
        assert!(ds.abs() < rel);
        let saved = bits_of(&b);
        assert_eq!(
            sr1_hessian_update(&mut b, &s, &y),
            Sr1HessianOutcome::RefusedAbsolute
        );
        assert_eq!(bits_of(&b), saved);
    }

    /// `-B^{-1} g` is uphill when the curvature along `g` is negative.
    /// The Cauchy point of that model is downhill.
    #[test]
    fn indefinite_model_steps_downhill() {
        let b = ndarray::array![[1.0, 0.0], [0.0, -4.0]];
        let g = array![0.0, 1.0];
        let p = sr_trust_direction(&b, &g, 0.5);
        assert!(g.dot(&p) < -1e-12, "g·p = {}, p = {p:?}", g.dot(&p));
        assert!((l2(&p) - 0.5).abs() < 1e-12);
    }
}
