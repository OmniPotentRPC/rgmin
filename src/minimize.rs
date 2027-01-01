//! Dispatch Nocedal-Wright local methods on an eindir objective.

use eindir_core::{DifferentiableObjective, Objective};
use ndarray::Array1;

use crate::adam::minimize_adam_observed;
use crate::control::Control;
use crate::error::{Error, Result};
use crate::gromacs::GromacsLbfgsConfig;
use crate::hvp::HessianVector;
use crate::linesearch::LineSearch;
use crate::method::Method;
use crate::newton::{HessianObjective, minimize_newton_observed};
use crate::nlcg::{Conjugacy, ConjugacyContext, Restart};
use crate::observer::IterationObserver;
use crate::pso::minimize_pso_observed;
use crate::qn::{
    minimize_bfgs_observed, minimize_lbfgs_observed, minimize_sd_observed, minimize_sr1_observed,
    minimize_sr2_observed,
};
use crate::report::{Report, Status, StopReason};
use crate::session::Solver;
use crate::step::{implicit_atom_cap, l2, next_istep, one_shot_report, stop_if_unmoved, take_step};
use crate::stop::{Counted, StopRules, counted, stop_after};

/// Minimize `obj` from `init` with the chosen conjugacy, restart, and line search.
pub fn minimize<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    conjugacy: Conjugacy,
    restart: Restart,
    linesearch: LineSearch,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    minimize_method(
        obj,
        init,
        control,
        Method::Nlcg { conjugacy, restart },
        linesearch,
    )
}

/// Minimize with any [`Method`].
pub fn minimize_method<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    method: Method,
    linesearch: LineSearch,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    minimize_method_observed(obj, init, control, method, linesearch, None)
}

/// [`minimize_method`] with an optional per-iteration observer.
pub fn minimize_method_observed<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    method: Method,
    linesearch: LineSearch,
    observer: Option<&mut dyn IterationObserver>,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    match method {
        Method::Nlcg { conjugacy, restart } => {
            minimize_nlcg(obj, init, control, conjugacy, restart, linesearch, observer)
        }
        Method::Bfgs => minimize_bfgs_observed(obj, init, control, linesearch, observer),
        Method::Lbfgs { memory } => {
            minimize_lbfgs_observed(obj, init, control, linesearch, memory, observer)
        }
        Method::Sr1 => minimize_sr1_observed(obj, init, control, linesearch, observer),
        Method::Sr2 => minimize_sr2_observed(obj, init, control, linesearch, observer),
        Method::Adam { beta1, beta2, eps } => {
            minimize_adam_observed(obj, init, control, linesearch, beta1, beta2, eps, observer)
        }
        Method::Steepest => minimize_sd_observed(obj, init, control, linesearch, observer),
        Method::Pso {
            n_particles,
            inertia,
            c1,
            c2,
        } => minimize_pso_observed(obj, init, control, n_particles, inertia, c1, c2, observer),
        Method::Newton { kind: _ } | Method::Dogleg => Err(Error::NeedHessian),
        Method::Fire { .. }
        | Method::Bb
        | Method::QuickMin
        | Method::Ode12r
        | Method::MdMin
        | Method::Diis { .. }
        | Method::GromacsSteep
        | Method::GromacsLbfgs
        | Method::GpMin
        | Method::NewtonCg
        | Method::NewtonPcg
        | Method::Rcg { .. } => run_session(obj, init, control, method, observer),
        Method::GromacsCg => {
            run_session_linesearch(obj, init, control, method, linesearch, observer)
        }
    }
}

/// Minimize with GROMACS `integrator = l-bfgs`.
///
/// `config.nbfgscorr` is the correction-pair capacity. The default is
/// [`crate::GROMACS_LBFGS_NCORR_DEFAULT`]. `control.istep` is `emstep`,
/// `control.gtol` is `emtol`, and `control.maxiter` is the exact outer
/// step budget shared with the other GROMACS front ends.
pub fn minimize_gromacs_lbfgs<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    config: GromacsLbfgsConfig,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let mut pos = init.into();
    let mut solver = Solver::new(Method::GromacsLbfgs, control.clone(), pos.len());
    solver.set_gromacs_lbfgs_config(config)?;
    if control.maxiter == 0 {
        let report = solver.assess(obj, &mut pos)?;
        return control.deliver(report);
    }
    let mut last = None;
    for _ in 0..control.maxiter {
        let mut report = solver.step(obj, &mut pos)?;
        if let Some(status) = control.halt(report.grad_norm, solver.free_len(obj.bounds())) {
            report.status = status;
        }
        let stopped = report.status != Status::Iterating;
        last = Some(report);
        if stopped {
            break;
        }
    }
    let Some(mut last) = last else {
        unreachable!("a positive budget takes a step or returns its error");
    };
    if last.status == Status::Iterating {
        last.status = Status::Budget;
    }
    control.deliver(last)
}

fn run_session<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    method: Method,
    observer: Option<&mut dyn IterationObserver>,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    drive_session(
        obj,
        init,
        control,
        method,
        None,
        observer,
        |solver, obj, pos| solver.step(obj, pos),
    )
}

fn run_session_linesearch<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    method: Method,
    linesearch: LineSearch,
    observer: Option<&mut dyn IterationObserver>,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    drive_session(
        obj,
        init,
        control,
        method,
        Some(linesearch),
        observer,
        |solver, obj, pos| solver.step(obj, pos),
    )
}

/// Step a fresh session to a stop or the end of `control.maxiter`.
///
/// A zero budget takes no step and judges the evaluated start. The first
/// step whose status is not [`Status::Iterating`], or whose gradient meets
/// [`Control::halt`], ends the run with that status; a spent budget is
/// [`Status::Budget`].
fn drive_session<O, S>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    method: Method,
    linesearch: Option<LineSearch>,
    observer: Option<&mut dyn IterationObserver>,
    step: S,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
    S: FnMut(&mut Solver, &O, &mut Array1<f64>) -> Result<Report>,
{
    let pos = init.into();
    let mut solver = Solver::new(method, control.clone(), pos.len());
    if let Some(ls) = linesearch {
        solver.set_linesearch(ls);
    }
    drive_solver(
        obj,
        pos,
        control,
        &mut solver,
        observer,
        Solver::assess,
        step,
    )
}

fn drive_solver<O, A, S>(
    obj: &O,
    mut pos: Array1<f64>,
    control: &Control,
    solver: &mut Solver,
    mut observer: Option<&mut dyn IterationObserver>,
    assess: A,
    mut step: S,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
    A: FnOnce(&mut Solver, &O, &mut Array1<f64>) -> Result<Report>,
    S: FnMut(&mut Solver, &O, &mut Array1<f64>) -> Result<Report>,
{
    if control.maxiter == 0 {
        let report = assess(solver, obj, &mut pos)?;
        return control.deliver(report);
    }
    let mut last = None;
    // `control.maxiter` counts the exact number of trial steps taken (`nsteps`),
    // matching GROMACS `do_steep` (`count == nsteps`) rather than `do_cg`'s
    // `step <= number_steps` (`nsteps + 1`); `-1` in MDP/Python maps to
    // unlimited steps (`sys.maxsize`).
    for it in 0..control.maxiter {
        let saved = observer.is_some().then(|| pos.clone());
        let mut report = step(solver, obj, &mut pos)?;
        if let Some(status) = control.halt(report.grad_norm, solver.free_len(obj.bounds())) {
            report.status = status;
        }
        if let Some(before) = saved.as_ref().filter(|before| **before != report.coords) {
            let step_length = crate::observer::separation(report.coords.view(), before.view());
            if crate::observer::request_stop(
                &mut observer,
                it,
                report.coords.view(),
                report.value,
                report.grad_norm,
                step_length,
            ) {
                report = report.with_stop_reason(StopReason::ObserverRequested);
            }
        }
        let stopped = report.status != Status::Iterating;
        last = Some(report);
        if stopped {
            break;
        }
    }
    let Some(mut last) = last else {
        unreachable!("a positive budget takes a step or returns its error");
    };
    if last.status == Status::Iterating {
        last.status = Status::Budget;
    }
    control.deliver(last)
}

/// Minimize with any [`Method`], including Newton / RFO.
pub fn minimize_method_hess<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    method: Method,
    linesearch: LineSearch,
) -> Result<Report>
where
    O: HessianObjective + ?Sized,
{
    minimize_method_hess_observed(obj, init, control, method, linesearch, None)
}

/// [`minimize_method_hess`] with an optional per-iteration observer.
pub fn minimize_method_hess_observed<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    method: Method,
    linesearch: LineSearch,
    observer: Option<&mut dyn IterationObserver>,
) -> Result<Report>
where
    O: HessianObjective + ?Sized,
{
    if matches!(method, Method::Newton { .. }) {
        return match method {
            Method::Newton { kind } => minimize_newton_observed(obj, init, control, kind, observer),
            _ => unreachable!("matched Newton above"),
        };
    }
    let quiet = without_polish(control);
    if matches!(method, Method::Dogleg) {
        let pos = init.into();
        let mut solver = Solver::new(method, quiet.clone(), pos.len());
        let report = drive_solver(
            obj,
            pos,
            &quiet,
            &mut solver,
            observer,
            Solver::assess_hess,
            |solver, obj, pos| solver.step_hess(obj, pos),
        )?;
        return polish_after_hess(obj, control, report, Some(&mut solver));
    }
    let report = minimize_method_observed(obj, init, &quiet, method, linesearch, observer)?;
    polish_after_hess(obj, control, report, None)
}

fn without_polish(control: &Control) -> Control {
    if control.backward_polish {
        control
            .clone()
            .with_backward_polish(false)
            .with_error_on_unmet(false)
            .with_require_convergence(false)
    } else {
        control.clone()
    }
}

/// With `saddles`, the session that searched, a polish that ends on a saddle
/// goes on from it. Without one the method makes no such check.
fn polish_after_hess<O>(
    obj: &O,
    control: &Control,
    report: Report,
    saddles: Option<&mut Solver>,
) -> Result<Report>
where
    O: HessianObjective + ?Sized,
{
    if !control.backward_polish {
        return control.deliver(report);
    }
    let steps = report.steps;
    let evals = report.evals;
    let coords = report.coords;
    counted(obj, control, |obj| {
        let kind = crate::NewtonKind::Shifted;
        match saddles {
            Some(session) => crate::newton::polish_to_minimum(obj, coords, control, kind, session),
            None => crate::newton::polish_inner(obj, coords, control, kind),
        }
    })
    .and_then(|polished| control.deliver(carry_polish(steps, evals, polished)))
}

/// Minimize with any [`Method`]. Newton-CG and Newton-PCG use analytic
/// Hessian-vector products and never form a dense Hessian. Every other
/// method is [`minimize_method`].
pub fn minimize_method_hvp<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    method: Method,
    linesearch: LineSearch,
) -> Result<Report>
where
    O: HessianVector + ?Sized,
{
    minimize_method_hvp_observed(obj, init, control, method, linesearch, None)
}

/// [`minimize_method_hvp`] with an optional per-iteration observer.
pub fn minimize_method_hvp_observed<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    method: Method,
    linesearch: LineSearch,
    observer: Option<&mut dyn IterationObserver>,
) -> Result<Report>
where
    O: HessianVector + ?Sized,
{
    let quiet = without_polish(control);
    let report = match method {
        Method::NewtonCg | Method::NewtonPcg => {
            run_session_hvp(obj, init, &quiet, method, observer)?
        }
        other => minimize_method_observed(obj, init, &quiet, other, linesearch, observer)?,
    };
    if !control.backward_polish {
        return control.deliver(report);
    }
    let steps = report.steps;
    let evals = report.evals;
    let coords = report.coords;
    counted(obj, control, |obj| {
        crate::hvp::polish_hvp_inner(obj, coords, control)
    })
    .and_then(|polished| control.deliver(carry_polish(steps, evals, polished)))
}

/// The search that ran before the polish already counted its steps and
/// evaluations. The polish report replaces that report, so both totals
/// have to be carried across or the caller sees only the polish.
fn carry_polish(prior_steps: usize, prior_evals: usize, polished: Report) -> Report {
    let steps = prior_steps + polished.steps;
    let evals = prior_evals + polished.evals;
    polished.with_steps(steps).with_evals(evals)
}

fn run_session_hvp<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    method: Method,
    observer: Option<&mut dyn IterationObserver>,
) -> Result<Report>
where
    O: HessianVector + ?Sized,
{
    drive_session(
        obj,
        init,
        control,
        method,
        None,
        observer,
        |solver, obj, pos| solver.step_hvp(obj, pos),
    )
}

fn minimize_nlcg<O>(
    obj: &O,
    init: impl Into<Array1<f64>>,
    control: &Control,
    conjugacy: Conjugacy,
    restart: Restart,
    linesearch: LineSearch,
    observer: Option<&mut dyn IterationObserver>,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    counted(obj, control, |obj| {
        nlcg_counted(obj, init, control, conjugacy, restart, linesearch, observer)
    })
}

fn nlcg_counted<O>(
    obj: &Counted<'_, O>,
    init: impl Into<Array1<f64>>,
    control: &Control,
    conjugacy: Conjugacy,
    restart: Restart,
    linesearch: LineSearch,
    mut observer: Option<&mut dyn IterationObserver>,
) -> Result<Report>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let mut pos = init.into();
    if pos.len() != Objective::dim(obj) {
        return Err(Error::Dim {
            got: pos.len(),
            dim: Objective::dim(obj),
        });
    }
    pos = obj.bounds().clip(pos.view());
    let (mut value, mut grad) = obj.value_and_gradient(pos.view());
    crate::step::refuse_non_finite(value, &grad)?;
    let mut dir = grad.mapv(|g| -g);
    let mut g_old = grad.clone();
    let mut d_old = dir.clone();
    let mut istep = control.istep;
    let mut stops = StopRules::from_start(value);

    for step in 0..control.maxiter {
        let gnorm = l2(&grad);
        if let Some(status) = control.halt(gnorm, grad.len()) {
            return control.deliver(one_shot_report(value, pos, step, gnorm, status));
        }
        let slope = if control.cg_slope_opening {
            Some(crate::vecops::dot(grad.view(), dir.view()))
        } else {
            None
        };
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
            return control.deliver(one_shot_report(
                value,
                pos,
                step + 1,
                gnorm,
                Status::NoiseFloor,
            ));
        }
        let lsstep = t.alpha;
        let moved = t.moved;
        let unmoved = !moved;
        let step_length = if moved && observer.is_some() {
            crate::observer::separation(t.x.view(), pos.view())
        } else {
            0.0
        };
        pos = t.x;
        value = t.f;
        grad = t.g;
        if moved
            && crate::observer::request_stop(
                &mut observer,
                step,
                pos.view(),
                value,
                l2(&grad),
                step_length,
            )
        {
            return control.deliver(
                one_shot_report(value, pos, step + 1, l2(&grad), Status::ObserverStop)
                    .with_stop_reason(StopReason::ObserverRequested),
            );
        }
        if let Some(status) = stop_after(&mut stops, control, obj, value, moved, &grad) {
            return control.deliver(one_shot_report(value, pos, step + 1, l2(&grad), status));
        }
        let next_dir = if !moved {
            grad.mapv(|g| -g)
        } else {
            let ctx = ConjugacyContext {
                current_gradient: grad.view(),
                previous_gradient: g_old.view(),
                previous_direction: d_old.view(),
            };
            let mut beta = conjugacy.beta(&ctx);
            if restart.should_restart(&ctx) {
                beta = 0.0;
            }
            let mut next_dir =
                Array1::from_iter(grad.iter().zip(d_old.iter()).map(|(g, d)| -g + beta * d));
            let gd = crate::vecops::dot(grad.view(), next_dir.view());
            if gd.partial_cmp(&0.0) != Some(std::cmp::Ordering::Less) {
                next_dir = grad.mapv(|g| -g);
            }
            next_dir
        };
        let next = if let Some(slope) = slope {
            if moved {
                let next_slope = crate::vecops::dot(grad.view(), next_dir.view());
                let cap =
                    crate::step::cap_alpha(next_dir.view(), control, implicit_atom_cap(control));
                crate::step::nlcg_opening_alpha(lsstep, slope, next_slope, cap, control.istep)
            } else {
                control.istep
            }
        } else {
            next_istep(lsstep, control)
        };
        let fixed = unmoved && next_dir == dir && next == istep;
        if let Some(stop) = stop_if_unmoved(control, fixed, value, pos.clone(), step + 1, gnorm) {
            return stop;
        }
        dir = next_dir;
        g_old.assign(&grad);
        d_old.assign(&dir);
        istep = next;
    }
    let gnorm = l2(&grad);
    control.deliver(one_shot_report(
        value,
        pos,
        control.maxiter,
        gnorm,
        control.finish_status(gnorm, grad.len(), true),
    ))
}
