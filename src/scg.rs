//! Møller scaled conjugate gradient: a damped-model step length for CG.
//!
//! Port of the gpr_optim SCG hyperparameter optimizer
//! (`gpr/ml/SCG.inl`), originally written by Maxim Masterov (SURF,
//! 2020) for Gaussian-process regression fits and hardened there
//! against non-finite objectives (interior-point barrier walls,
//! non-positive-definite covariances). The conjugacy coefficient and
//! restart policy come from [`crate::nlcg`]; this module contributes
//! only what makes SCG itself: the one-sided curvature probe and the
//! Levenberg-Marquardt damped model step that replaces a line search.

use eindir_core::{DifferentiableObjective, Objective};
use ndarray::Array1;

use crate::control::Control;
use crate::error::{Error, Result};
use crate::nlcg::{Conjugacy, ConjugacyContext, Restart};
use crate::observer::IterationObserver;
use crate::report::{Report, StopReason};
use crate::step::one_shot_report;
use crate::stop::{Counted, StopRules, counted, stop_after};
use crate::vecops::dot_ordered;
use ndarray::ArrayView1;

/// Sequential Euclidean norm. SCG reproduces the reference C++ trajectory
/// of gpridge to its parity tolerance, so its reductions keep the plain
/// left-to-right order of that code instead of the fused SIMD kernels.
fn l2_ordered(g: &Array1<f64>) -> f64 {
    dot_ordered(g.view(), g.view()).sqrt()
}

/// Exact directional curvature `d . grad^2 f(x) . d` for SCG's step
/// pricing. gpr_optim supplies this from its analytic marginal-likelihood
/// Hessian-vector product (`ScgCurvatureMode::EXACT`); whenever it
/// returns `None` the finite-difference probe prices the step instead,
/// so partial implementations degrade gracefully.
pub trait DirectionalCurvature: DifferentiableObjective<f64> {
    /// `d . grad^2 f(x) . d`, or `None` to fall back to the probe.
    fn directional_curvature(&self, x: ArrayView1<f64>, d: ArrayView1<f64>) -> Option<f64>;
}

/// Damping schedule and convergence tolerances for [`minimize_scg`].
///
/// Defaults follow Netlab `scg.m` and the gpr_optim production values.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ScgParams {
    /// Base finite-difference curvature probe step (Møller `sigma_0`).
    pub sigma0: f64,
    /// Initial Levenberg-Marquardt damping `lambda`.
    pub lambda: f64,
    /// Stop with [`Error::ScgStalled`] when `lambda` reaches this
    /// limit: the quadratic model never matches the objective, which
    /// in practice means the supplied gradient disagrees with the
    /// value.
    pub lambda_limit: f64,
    /// Solution tolerance: converged when `||alpha d||_inf` falls
    /// below this while the objective change also converges.
    pub tol_sol: f64,
    /// Relative objective-change tolerance, scaled by one plus the range
    /// of accepted values, independently of an additive objective constant.
    pub tol_func: f64,
}

with_setters!(ScgParams {
    with_sigma0 => sigma0: val f64,
    with_lambda => lambda: val f64,
    with_lambda_limit => lambda_limit: val f64,
    with_tol_sol => tol_sol: val f64,
    with_tol_func => tol_func: val f64,
});

impl Default for ScgParams {
    fn default() -> Self {
        Self {
            sigma0: 1e-4,
            lambda: 1.0,
            lambda_limit: 1e60,
            tol_sol: 1e-6,
            tol_func: 1e-8,
        }
    }
}

/// Norm and scaling used by the accepted-step convergence test.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScgStepTolerance {
    /// `||alpha d||_inf < tol_sol`.
    #[default]
    AbsoluteInfinity,
    /// `||alpha d||_2 < tol_sol * (1 + ||accepted x||_2)`.
    RelativeEuclidean,
}

/// Optional SCG policies. The default preserves [`minimize_scg`] semantics.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default)]
pub struct ScgOptions {
    /// Accepted-step convergence rule, combined with the objective-change test.
    pub step_tolerance: ScgStepTolerance,
}

with_setters!(ScgOptions {
    with_step_tolerance => step_tolerance: val ScgStepTolerance,
});

const LAMBDA_MIN: f64 = 1.0e-15;
const LAMBDA_MAX: f64 = 1.0e100;
/// A trial that stays non-finite through this many damping increases
/// is hopeless: the objective is non-finite along every step the
/// model can propose.
const MAX_NONFINITE_RETRIES: usize = 100;
/// Doubling the probe step from `sigma0/sqrt(kappa)` this many times
/// overshoots `f64::MAX`, so the cap is unreachable while any finite
/// probe exists.
const MAX_PROBE_RETRIES: usize = 2000;

/// Møller's scaled conjugate gradient (Møller, *Neural Networks* 6
/// (1993) 525, <https://doi.org/10.1016/S0893-6080(05)80056-5>).
///
/// A conjugate-gradient method whose step length comes from a
/// one-sided finite-difference curvature probe along the search
/// direction, stabilised by Levenberg-Marquardt damping that grows
/// when the quadratic model disagrees with the measured objective
/// change (Møller's comparison ratio) and shrinks when it agrees. No
/// line search: one extra gradient per iteration prices the step.
///
/// `conjugacy` supplies β (Netlab's choice is
/// [`Conjugacy::PolakRibiere`]); `restart` adds a caller policy on
/// top of Møller's intrinsic reset to steepest descent after `n`
/// consecutive successful steps (his step 9).
///
/// Non-finite objective values are first-class, as the gpr_optim
/// origin required: the curvature probe doubles its step until the
/// objective is finite, and a non-finite trial raises the damping and
/// retries, both within fixed budgets. An objective wrapped with
/// interior-point barriers therefore composes with no optimizer hook.
/// A zero `control.maxiter` leaves termination to convergence and the
/// numerical failure checks. Such a fit also stops, with
/// [`crate::Status::StepTolerance`] while `||g||` is at or above `gtol`,
/// after `max(n, 2)` consecutive accepted steps whose objective change
/// passes `tol_func` and whose gradient norm never falls below its value at
/// the first of them. Each flat step quadruples the damping, so for large
/// `n` the default `lambda_limit` can end the run first. A positive
/// `maxiter` leaves the trajectory unchanged.
///
/// A positive finite `control.maxmove` bounds the Euclidean length of
/// every trial step, retries included, as [`Control::maxmove`] states.
/// Zero, negative, infinite and NaN values leave the step unbounded
/// and leave Møller's 1993 comparison ratio unchanged.
///
/// A trial that the comparison ratio rejects still ends the run when its
/// gradient passes the stationarity exit `||g||^2 < f64::EPSILON` and its
/// value is within eight machine epsilons of the current value, relative
/// to the larger magnitude. That rise is rounding in `f`. Without this
/// stop, each rejection raises the damping and the next trial is a
/// different nearby point. The loop keeps rejecting stationary in-window
/// trials. The search wanders across many nearby points. An accepted
/// step happens to stop the run. Without the new arm the jitter -2 test
/// reports 19 steps instead of 1. The report carries the trial point
/// and its value.
pub fn minimize_scg<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    params: &ScgParams,
    conjugacy: Conjugacy,
    restart: Restart,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    minimize_scg_with_options(
        obj,
        init,
        control,
        params,
        conjugacy,
        restart,
        &ScgOptions::default(),
    )
}

/// [`minimize_scg`] with an explicit accepted-step convergence rule.
pub fn minimize_scg_with_options<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    params: &ScgParams,
    conjugacy: Conjugacy,
    restart: Restart,
    options: &ScgOptions,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    minimize_scg_with_options_observed(
        obj, init, control, params, conjugacy, restart, options, None,
    )
}

/// [`minimize_scg_with_options`] with an optional per-iteration observer.
pub fn minimize_scg_with_options_observed<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    params: &ScgParams,
    conjugacy: Conjugacy,
    restart: Restart,
    options: &ScgOptions,
    observer: Option<&mut dyn IterationObserver>,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    run_scg(
        obj,
        init.into(),
        control,
        params,
        conjugacy,
        restart,
        options,
        |_, _| None,
        observer,
    )
}

/// [`minimize_scg`] with exact curvature: the probe (and its extra
/// gradient per iteration) is replaced by the objective's
/// Hessian-vector product wherever one is available, the same
/// Newton-Krylov-style pricing PETSc/TAO's `nls` obtains from
/// user HVP callbacks.
pub fn minimize_scg_exact<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    params: &ScgParams,
    conjugacy: Conjugacy,
    restart: Restart,
) -> Result<Report>
where
    O: DirectionalCurvature + ?Sized,
{
    minimize_scg_exact_with_options(
        obj,
        init,
        control,
        params,
        conjugacy,
        restart,
        &ScgOptions::default(),
    )
}

/// [`minimize_scg_exact`] with an explicit accepted-step convergence rule.
pub fn minimize_scg_exact_with_options<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    params: &ScgParams,
    conjugacy: Conjugacy,
    restart: Restart,
    options: &ScgOptions,
) -> Result<Report>
where
    O: DirectionalCurvature + ?Sized,
{
    minimize_scg_exact_with_options_observed(
        obj, init, control, params, conjugacy, restart, options, None,
    )
}

/// [`minimize_scg_exact_with_options`] with an optional per-iteration observer.
pub fn minimize_scg_exact_with_options_observed<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    params: &ScgParams,
    conjugacy: Conjugacy,
    restart: Restart,
    options: &ScgOptions,
    observer: Option<&mut dyn IterationObserver>,
) -> Result<Report>
where
    O: DirectionalCurvature + ?Sized,
{
    run_scg(
        obj,
        init.into(),
        control,
        params,
        conjugacy,
        restart,
        options,
        |x, d| obj.directional_curvature(x, d),
        observer,
    )
}

/// `alpha` shortened so that `||alpha d||_2` is at most a positive finite
/// `control.maxmove`, with `kappa = d . d`, and whether it was shortened.
fn bound_step(alpha: f64, kappa: f64, control: &Control) -> (f64, bool) {
    let Some(cap) = control.maxmove_cap() else {
        return (alpha, false);
    };
    let length = alpha.abs() * kappa.sqrt();
    if length > cap {
        (alpha * (cap / length), true)
    } else {
        (alpha, false)
    }
}

/// Measured over predicted objective change for the damped model
/// `alpha mu + alpha^2 delta / 2`.
///
/// At the model minimizer `alpha = -mu / delta` the prediction is
/// `alpha mu / 2`, which gives the 1993 form
/// `2 (f_new - f_old) / (alpha mu)`.
/// A step shortened to `t` times that length predicts
/// `alpha mu (1 - t / 2)`, and the 1993 form would overstate the
/// agreement by the factor `2 - t`.
fn comparison_ratio(change: f64, alpha: f64, mu: f64, delta: f64, bounded: bool) -> f64 {
    if bounded {
        change / (alpha * mu + 0.5 * alpha * alpha * delta)
    } else {
        2.0 * change / (alpha * mu)
    }
}

fn run_scg<O>(
    obj: &O,
    init: Array1<f64>,
    control: &Control,
    params: &ScgParams,
    conjugacy: Conjugacy,
    restart: Restart,
    options: &ScgOptions,
    curvature: impl Fn(ArrayView1<f64>, ArrayView1<f64>) -> Option<f64>,
    observer: Option<&mut dyn IterationObserver>,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    counted(obj, control, |obj| {
        scg_counted(
            obj, init, control, params, conjugacy, restart, options, curvature, observer,
        )
    })
}

fn scg_counted<O>(
    obj: &Counted<'_, O>,
    init: Array1<f64>,
    control: &Control,
    params: &ScgParams,
    conjugacy: Conjugacy,
    restart: Restart,
    options: &ScgOptions,
    curvature: impl Fn(ArrayView1<f64>, ArrayView1<f64>) -> Option<f64>,
    mut observer: Option<&mut dyn IterationObserver>,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let mut w = init;
    if w.len() != Objective::dim(obj) {
        return Err(Error::Dim {
            got: w.len(),
            dim: Objective::dim(obj),
        });
    }
    w = obj.bounds().clip(w.view());
    let nparams = w.len();
    let mut lambda = params.lambda;

    let (mut f_old, mut grad) = obj.value_and_gradient(w.view());
    if !f_old.is_finite() {
        return Err(Error::ScgStalled {
            what: "start point has a non-finite objective",
        });
    }
    let mut stops = StopRules::from_start(f_old);
    let mut objective_min = f_old;
    let mut objective_max = f_old;
    let mut grad_old = grad.clone();
    let mut dir = -grad.clone();

    let mut success = true;
    let mut nsuccess: usize = 0;
    let mut mu = 0.0;
    let mut kappa = 0.0;
    let mut gamma = 0.0;

    let mut step = 0;
    let mut flat_steps: usize = 0;
    let mut flat_grad = 0.0;
    while control.maxiter == 0 || step < control.maxiter {
        let gnorm = l2_ordered(&grad);
        if let Some(status) = control.halt(gnorm, grad.len()) {
            return control.deliver(one_shot_report(f_old, w, step, gnorm, status));
        }

        if success {
            mu = crate::vecops::dot_ordered(dir.view(), grad.view());
            if mu >= 0.0 {
                // Descent safeguard (Møller step 2): a non-descent
                // direction resets to steepest descent.
                dir = -grad.clone();
                mu = crate::vecops::dot_ordered(dir.view(), grad.view());
            }
            kappa = crate::vecops::dot_ordered(dir.view(), dir.view());
            if kappa < f64::EPSILON {
                if crate::vecops::dot_ordered(grad.view(), grad.view()) < f64::EPSILON {
                    return control.deliver(one_shot_report(
                        f_old,
                        w,
                        step,
                        gnorm,
                        scg_stop(control, gnorm, grad.len()),
                    ));
                }
                // Conjugacy can cancel the direction while the gradient
                // remains nonstationary. Price a steepest-descent step.
                dir = -grad.clone();
                mu = crate::vecops::dot_ordered(dir.view(), grad.view());
                kappa = crate::vecops::dot_ordered(dir.view(), dir.view());
                nsuccess = 0;
            }

            // Exact Hessian-vector curvature when the objective
            // offers one; the one-sided probe otherwise.
            if let Some(exact) = curvature(w.view(), dir.view()).filter(|c| c.is_finite()) {
                gamma = exact;
            } else {
                let mut sigma = params.sigma0 / kappa.sqrt();
                let mut probed = obj.value_and_gradient((&w + &(sigma * &dir)).view());
                let mut probe_retries = 0;
                while !(probed.0.is_finite() && probed.1.iter().all(|g| g.is_finite()))
                    && sigma.is_finite()
                    && probe_retries < MAX_PROBE_RETRIES
                {
                    sigma *= 2.0;
                    probed = obj.value_and_gradient((&w + &(sigma * &dir)).view());
                    probe_retries += 1;
                }
                if !(probed.0.is_finite() && probed.1.iter().all(|g| g.is_finite())) {
                    return Err(Error::ScgStalled {
                        what: "no finite curvature probe along the search direction",
                    });
                }
                let dg = &probed.1 - &grad;
                gamma = crate::vecops::dot_ordered(dg.view(), dir.view()) / sigma;
            }
        }

        let mut delta = gamma + lambda * kappa;
        if delta <= 0.0 {
            delta = lambda * kappa;
            lambda -= gamma / kappa;
        }
        let (mut alpha, mut bounded) = bound_step(-mu / delta, kappa, control);

        let mut trial = &w + &(alpha * &dir);
        let (mut f_new, mut grad_new) = obj.value_and_gradient(trial.view());
        let mut fails = 0;
        while !f_new.is_finite() {
            lambda = (4.0 * lambda).min(LAMBDA_MAX);
            delta = gamma + lambda * kappa;
            if delta <= 0.0 {
                delta = lambda * kappa;
                lambda -= gamma / kappa;
            }
            (alpha, bounded) = bound_step(-mu / delta, kappa, control);
            trial = &w + &(alpha * &dir);
            let ev = obj.value_and_gradient(trial.view());
            f_new = ev.0;
            grad_new = ev.1;
            fails += 1;
            if fails > MAX_NONFINITE_RETRIES {
                return Err(Error::ScgStalled {
                    what: "objective stayed non-finite through the damping budget",
                });
            }
        }

        // Møller's comparison ratio between the measured and the
        // model-predicted objective change.
        let ratio = comparison_ratio(f_new - f_old, alpha, mu, delta, bounded);

        success = ratio >= 0.0;
        if success {
            nsuccess += 1;
            objective_min = objective_min.min(f_new);
            objective_max = objective_max.max(f_new);
            let solution_converged = match options.step_tolerance {
                ScgStepTolerance::AbsoluteInfinity => {
                    alpha.abs() * crate::vecops::nrminf(dir.view()) < params.tol_sol
                }
                ScgStepTolerance::RelativeEuclidean => {
                    alpha.abs() * l2_ordered(&dir) < params.tol_sol * (1.0 + l2_ordered(&trial))
                }
            };
            let objective_converged =
                (f_new - f_old).abs() < params.tol_func * (1.0 + (objective_max - objective_min));
            w = trial;
            if observer.is_some() {
                let step_length = alpha.abs() * l2_ordered(&dir);
                if crate::observer::request_stop(
                    &mut observer,
                    step,
                    w.view(),
                    f_new,
                    l2_ordered(&grad_new),
                    step_length,
                ) {
                    let grad_norm = l2_ordered(&grad_new);
                    return control.deliver(
                        one_shot_report(
                            f_new,
                            w,
                            step + 1,
                            grad_norm,
                            crate::report::Status::ObserverStop,
                        )
                        .with_stop_reason(StopReason::ObserverRequested),
                    );
                }
            }
            if solution_converged && objective_converged {
                let grad_norm = l2_ordered(&grad_new);
                return control.deliver(one_shot_report(
                    f_new,
                    w,
                    step + 1,
                    grad_norm,
                    scg_stop(control, grad_norm, grad.len()),
                ));
            }
            // With no iteration budget a plateau otherwise ends only on the
            // damping limit, as a gradient error, and never when
            // `lambda_limit` is at or above `LAMBDA_MAX`, where the damping
            // saturates. One flat step whose gradient does not fall can be an
            // overshoot that the next step corrects, so the plateau is a run
            // of one Møller period (at least two accepted steps) inside the
            // objective tolerance whose gradient never drops below its norm
            // at the start of the run. The `sqrt(eps)` band absorbs probe
            // rounding.
            if control.maxiter == 0 && objective_converged {
                if flat_steps == 0 {
                    flat_grad = l2_ordered(&grad);
                }
                let grad_norm = l2_ordered(&grad_new);
                if grad_norm + flat_grad * f64::EPSILON.sqrt() >= flat_grad {
                    flat_steps += 1;
                    if flat_steps >= nparams.max(2) {
                        return control.deliver(one_shot_report(
                            f_new,
                            w,
                            step + 1,
                            grad_norm,
                            scg_stop(control, grad_norm, grad_new.len()),
                        ));
                    }
                } else {
                    flat_steps = 0;
                }
            } else {
                flat_steps = 0;
            }
            f_old = f_new;
            grad_old = std::mem::replace(&mut grad, grad_new);
            if crate::vecops::dot_ordered(grad.view(), grad.view()) < f64::EPSILON {
                let grad_norm = l2_ordered(&grad);
                return control.deliver(one_shot_report(
                    f_old,
                    w,
                    step + 1,
                    grad_norm,
                    scg_stop(control, grad_norm, grad.len()),
                ));
            }
        } else if dot_ordered(grad_new.view(), grad_new.view()) < f64::EPSILON
            && crate::linesearch::value_rounding_blocked(f_new, f_old)
        {
            // The branch tests a rejected trial. The trial gradient is
            // below the stationarity test and the rise is inside
            // value_rounding_blocked.
            let grad_norm = l2_ordered(&grad_new);
            return control.deliver(one_shot_report(
                f_new,
                trial,
                step + 1,
                grad_norm,
                scg_stop(control, grad_norm, grad_new.len()),
            ));
        }

        if ratio < 0.25 {
            lambda = (4.0 * lambda).min(LAMBDA_MAX);
        }
        if ratio > 0.75 {
            lambda = (0.5 * lambda).max(LAMBDA_MIN);
        }
        if lambda >= params.lambda_limit {
            return Err(Error::ScgStalled {
                what: "damping reached its limit; check the analytic gradient",
            });
        }

        if success {
            let ctx = ConjugacyContext {
                current_gradient: grad.view(),
                previous_gradient: grad_old.view(),
                previous_direction: dir.view(),
            };
            // Møller's intrinsic period reset after n successes, plus
            // whatever policy the caller chose.
            if nsuccess == nparams || restart.should_restart(&ctx) {
                dir = -grad.clone();
                nsuccess = 0;
            } else {
                let beta = conjugacy.beta(&ctx);
                dir = beta * &dir - &grad;
            }
        }
        if let Some(status) = stop_after(&mut stops, control, obj, f_old, success, &grad) {
            return control.deliver(one_shot_report(
                f_old,
                w,
                step + 1,
                l2_ordered(&grad),
                status,
            ));
        }
        step += 1;
    }

    let grad_norm = l2_ordered(&grad);
    control.deliver(one_shot_report(
        f_old,
        w,
        control.maxiter,
        grad_norm,
        control.finish_status(grad_norm, grad.len(), true),
    ))
}

/// SCG's step and objective tests are [`crate::Status::StepTolerance`]
/// when `||g||` is still at or above `gtol`. A gradient below `gtol` stays
/// [`crate::Status::Tolerance`]. The noise floor still wins when the
/// measure is above `gtol` and below `c * sqrt(n_free) * eps_g`.
fn scg_stop(control: &Control, grad: f64, n_free: usize) -> crate::report::Status {
    match control.classify(grad, n_free) {
        crate::report::Status::NoiseFloor => crate::report::Status::NoiseFloor,
        crate::report::Status::Tolerance => crate::report::Status::Tolerance,
        _ => crate::report::Status::StepTolerance,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn capped(maxmove: Option<f64>) -> Control {
        Control {
            maxmove,
            ..Control::default()
        }
    }

    #[test]
    fn bounded_step_is_compared_with_its_own_model_decrease() {
        // mu = -4, delta = 2 and d . d = 1 put the model minimizer at
        // alpha = 2; the cap 0.5 keeps t = 1/4 of it.
        let (mu, delta) = (-4.0, 2.0);
        let (alpha, bounded) = bound_step(-mu / delta, 1.0, &capped(Some(0.5)));
        assert_eq!((alpha, bounded), (0.5, true));
        let model_change = alpha * mu + 0.5 * alpha * alpha * delta;
        assert_eq!(model_change, -1.75);
        assert_eq!(comparison_ratio(model_change, alpha, mu, delta, true), 1.0);
        assert_eq!(2.0 * model_change / (alpha * mu), 2.0 - 0.25);
    }

    #[test]
    fn unbounded_step_keeps_the_1993_ratio() {
        let (mu, delta) = (-4.0, 2.0);
        for maxmove in [
            None,
            Some(5.0),
            Some(0.0),
            Some(-1.0),
            Some(f64::INFINITY),
            Some(f64::NAN),
        ] {
            let (alpha, bounded) = bound_step(-mu / delta, 1.0, &capped(maxmove));
            assert_eq!((alpha, bounded), (2.0, false), "maxmove {maxmove:?}");
        }
        let change = -3.3;
        let ratio = comparison_ratio(change, 2.0, mu, delta, false);
        assert_eq!(ratio.to_bits(), (2.0 * change / (2.0 * mu)).to_bits());
    }

    /// `offset + x^2 / 2` whose value moves by `jitter_ulps` units in the
    /// last place wherever `x` is inside `zone`, standing in for an
    /// objective whose evaluation rounds differently near a point.
    struct RoundingFloorQuad {
        bounds: eindir_core::Bounds<f64>,
        offset: f64,
        zone: (f64, f64),
        jitter_ulps: i64,
    }

    impl RoundingFloorQuad {
        fn new(offset: f64, zone: (f64, f64), jitter_ulps: i64) -> Self {
            Self {
                bounds: eindir_core::Bounds::new(
                    Array1::from_vec(vec![-1.0]),
                    Array1::from_vec(vec![1.0]),
                    0.0,
                ),
                offset,
                zone,
                jitter_ulps,
            }
        }
    }

    impl Objective<f64> for RoundingFloorQuad {
        fn dim(&self) -> usize {
            1
        }
        fn bounds(&self) -> &eindir_core::Bounds<f64> {
            &self.bounds
        }
        fn eval(&self, x: ArrayView1<f64>) -> f64 {
            let raw = self.offset + 0.5 * x[0] * x[0];
            if x[0] > self.zone.0 && x[0] < self.zone.1 {
                f64::from_bits(raw.to_bits().wrapping_add_signed(self.jitter_ulps))
            } else {
                raw
            }
        }
    }

    impl eindir_core::Gradient<f64> for RoundingFloorQuad {
        fn dim(&self) -> usize {
            1
        }
        fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
            Array1::from_vec(vec![x[0]])
        }
    }

    impl DifferentiableObjective<f64> for RoundingFloorQuad {}

    #[test]
    fn stationary_trial_within_objective_rounding_floor_exits_without_spinning() {
        // From x = 1e-7 the true decrease 5e-15 is below one unit in the
        // last place of 43.5 (7.1e-15), so f(1e-7) rounds to -43.5 + 1 ulp.
        // The first trial lands near x = 1e-17, where ||g||^2 < eps. On
        // a negative value a bit pattern 2 lower is 2 ulp toward zero, so
        // jitter -2 makes f_new - f_old = +1 ulp and the ratio rejects the
        // trial; the other jitters give a change of 0 or less and accept
        // it. Without the floor, the -2 case keeps raising lambda until a
        // trial leaves the jitter zone, which takes more than one step.
        let ctrl = Control {
            maxiter: 100,
            gtol: 0.0,
            ..Control::default()
        };
        let params = ScgParams::default()
            .with_lambda(1e-10)
            .with_tol_sol(1e-8)
            .with_tol_func(1e-8);
        for jitter_ulps in [1_i64, 0, -1, -2] {
            let obj = RoundingFloorQuad::new(-43.5, (-1e-8, 1e-8), jitter_ulps);
            let report = minimize_scg(
                &obj,
                Array1::from_vec(vec![1e-7]),
                &ctrl,
                &params,
                Conjugacy::LiuStorey,
                Restart::powell(),
            )
            .expect("stationary trial within rounding floor should converge");
            assert_eq!(report.steps, 1, "jitter_ulps={jitter_ulps}");
            assert!(report.coords[0].abs() < 1e-8, "jitter_ulps={jitter_ulps}");
            assert!(
                report.grad_norm * report.grad_norm < f64::EPSILON,
                "jitter_ulps={jitter_ulps}"
            );
        }
    }

    #[test]
    fn nonstationary_trial_within_objective_rounding_floor_is_still_rejected() {
        // At offset 1e10 one ulp is 1.9e-6, so f(1e-3) rounds to 1e10 and
        // the capped trial x = 9e-4 reads 1e10 + 1 ulp: a rise inside the
        // rounding floor. Its gradient 9e-4 gives ||g||^2 = 8.1e-7, far
        // above eps, so the trial must be rejected and the one-iteration
        // run must report its start point.
        let ctrl = Control {
            maxiter: 1,
            gtol: 0.0,
            maxmove: Some(1e-4),
            ..Control::default()
        };
        let params = ScgParams::default();
        let obj = RoundingFloorQuad::new(1e10, (0.0, 9.5e-4), 1);
        let start = 1e-3;
        let f_start = Objective::eval(&obj, Array1::from_vec(vec![start]).view());
        let trial = Objective::eval(&obj, Array1::from_vec(vec![9e-4]).view());
        assert!(trial > f_start);
        assert!(crate::linesearch::value_rounding_blocked(trial, f_start));
        let report = minimize_scg(
            &obj,
            Array1::from_vec(vec![start]),
            &ctrl,
            &params,
            Conjugacy::LiuStorey,
            Restart::powell(),
        )
        .expect("one iteration finishes");
        assert_eq!(report.coords[0].to_bits(), start.to_bits());
        assert_eq!(report.value.to_bits(), f_start.to_bits());
        assert_eq!(report.steps, 1);
    }
}
