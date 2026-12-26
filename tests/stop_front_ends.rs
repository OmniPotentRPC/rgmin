//! One L-BFGS run, one stop, whichever front end drives it.
//!
//! The objective reports a gradient that points uphill, so no trial
//! accepts a step and the iterate never moves. The one-shot driver, the
//! session driver, the gauged session driver and the C one-shots must all
//! name that run `LineSearchFailed`, not a generic spent budget.

#![cfg(feature = "capi")]

use std::os::raw::c_void;
use std::sync::OnceLock;

use dlpk::sys::DLManagedTensorVersioned;
use eindir_core::{Bounds, DifferentiableObjective, Gradient, Objective};
use ndarray::{Array1, ArrayView1, array};
use rgmin::ffi::{
    rgmin_control_t, rgmin_method_t, rgmin_minimize, rgmin_minimize_opts, rgmin_report_t,
    rgmin_status_t, rgmin_stop_t, rgmin_tensor_borrow_cpu_f64, rgmin_tensor_free,
};
use rgmin::{
    Accept, Control, Error, LbfgsStep, LineSearch, Method, Solver, StopReason, minimize_method,
};

const BUDGET: usize = 3;
const START: f64 = 1.0;

struct BoundedUphill;

impl Objective<f64> for BoundedUphill {
    fn dim(&self) -> usize {
        1
    }

    fn bounds(&self) -> &Bounds<f64> {
        static BOUNDS: OnceLock<Bounds<f64>> = OnceLock::new();
        BOUNDS.get_or_init(|| Bounds::new(array![-1.0], array![1.0], 0.0))
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        0.5 * x[0] * x[0]
    }
}
impl Gradient<f64> for BoundedUphill {
    fn dim(&self) -> usize {
        1
    }

    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        array![-x[0]]
    }
}

impl DifferentiableObjective<f64> for BoundedUphill {
    fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        (self.eval(x), self.grad(x))
    }
}

fn uphill() -> impl DifferentiableObjective<f64> {
    rgmin::Oracle::unbounded(1, |x: ArrayView1<f64>| (0.5 * x[0] * x[0], array![-x[0]]))
}

fn control() -> Control {
    Control::default().with_maxiter(BUDGET).with_gtol(1e-8)
}

/// The session the C waist creates, searching the strong Wolfe line like
/// the one-shot driver does. The default capped step takes no search.
fn session() -> Solver {
    let mut solver = Solver::new(Method::lbfgs(), control(), 1);
    solver.set_accept(Accept::Energy);
    solver.set_lbfgs_step(LbfgsStep::Wolfe).unwrap();
    solver.set_geometry_step(false);
    solver
}

unsafe fn point(t: *const DLManagedTensorVersioned) -> *mut f64 {
    let dl = unsafe { &(*t).dl_tensor };
    unsafe { (dl.data as *mut u8).add(dl.byte_offset as usize) as *mut f64 }
}

unsafe extern "C" fn uphill_eval(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    let v = unsafe { *point(x) };
    unsafe { *value_out = 0.5 * v * v };
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn uphill_grad(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let v = unsafe { *point(x) };
    unsafe { *point(g) = -v };
    rgmin_status_t::RGMIN_SUCCESS
}

fn c_control() -> rgmin_control_t {
    rgmin_control_t {
        maxiter: BUDGET,
        gtol: 1e-8,
        istep: 1.0,
        memory: 10,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    }
}

fn c_run(error_on_unmet: i32) -> (rgmin_status_t, rgmin_report_t, f64) {
    let mut x = [START];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 1) };
    assert!(!xt.is_null());
    let ctrl = c_control();
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let status = unsafe {
        if error_on_unmet == 0 {
            rgmin_minimize(
                Some(uphill_eval),
                Some(uphill_grad),
                std::ptr::null_mut(),
                xt,
                &ctrl,
                rgmin_method_t::RGMIN_LBFGS,
                &mut out,
            )
        } else {
            rgmin_minimize_opts(
                Some(uphill_eval),
                Some(uphill_grad),
                std::ptr::null_mut(),
                xt,
                &ctrl,
                rgmin_method_t::RGMIN_LBFGS,
                error_on_unmet,
                0,
                &mut out,
            )
        }
    };
    unsafe { rgmin_tensor_free(xt) };
    (status, out, x[0])
}

#[test]
fn every_front_end_names_a_no_move_lbfgs_run_the_same_way() {
    let one_shot = minimize_method(
        &uphill(),
        array![START],
        &control(),
        Method::lbfgs(),
        LineSearch::default(),
    )
    .unwrap();

    let mut x: Array1<f64> = array![START];
    let stepped = session().run(&uphill(), &mut x).unwrap();
    assert_eq!(x[0], START);

    let mut xg: Array1<f64> = array![START];
    let gauged = session().run_gauged(&uphill(), &mut xg, |_| {}).unwrap();
    assert_eq!(xg[0], START);

    for (front_end, report) in [
        ("minimize_method", &one_shot),
        ("Solver::run", &stepped),
        ("Solver::run_gauged", &gauged),
    ] {
        assert_eq!(
            report.stop_reason(),
            StopReason::LineSearchFailed,
            "{front_end}"
        );
        assert!(!report.converged(), "{front_end}");
    }

    let (status, out, moved) = c_run(0);
    assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS);
    assert_eq!(out.stop, rgmin_stop_t::RGMIN_STOP_LINE_SEARCH);
    assert_eq!(moved, START);

    let (status, out, moved) = c_run(1);
    assert_eq!(status, rgmin_status_t::RGMIN_UNMET_STOP);
    assert_eq!(out.stop, rgmin_stop_t::RGMIN_STOP_LINE_SEARCH);
    assert_eq!(moved, START);
}

/// A run that moves is a spent budget on every front end, so the rule
/// names only the runs that never moved.
#[test]
fn a_moving_run_that_spends_its_budget_stays_maxiter_everywhere() {
    let rose = rgmin::Oracle::unbounded(2, |x: ArrayView1<f64>| {
        let (a, b) = (x[0], x[1]);
        (
            (1.0 - a).powi(2) + 100.0 * (b - a * a).powi(2),
            array![
                -2.0 * (1.0 - a) - 400.0 * a * (b - a * a),
                200.0 * (b - a * a)
            ],
        )
    });
    let control = Control::default().with_maxiter(4).with_gtol(1e-12);
    let one_shot = minimize_method(
        &rose,
        array![-1.2, 1.0],
        &control,
        Method::lbfgs(),
        LineSearch::default(),
    )
    .unwrap();
    let mut x: Array1<f64> = array![-1.2, 1.0];
    let session = Solver::new(Method::lbfgs(), control, 2)
        .run(&rose, &mut x)
        .unwrap();
    assert_eq!(one_shot.stop_reason(), StopReason::MaxIter);
    assert_eq!(session.stop_reason(), StopReason::MaxIter);
}

#[test]
fn out_of_bounds_starts_have_identical_session_and_one_shot_results() {
    for method in [Method::lbfgs(), Method::Bfgs] {
        let control = if matches!(method, Method::Bfgs) {
            control().with_etol(1e-6)
        } else {
            control()
        };
        let one_shot = minimize_method(
            &BoundedUphill,
            array![2.0],
            &control,
            method.clone(),
            LineSearch::default(),
        )
        .unwrap();

        let session = || {
            let mut solver = Solver::new(method.clone(), control.clone(), 1);
            solver.set_accept(Accept::Energy);
            solver.set_geometry_step(false);
            if matches!(method, Method::Lbfgs { .. }) {
                solver.set_lbfgs_step(LbfgsStep::Wolfe).unwrap();
            }
            solver
        };
        let mut x = array![2.0];
        let stepped = session().run(&BoundedUphill, &mut x).unwrap();
        let mut xg = array![2.0];
        let gauged = session()
            .run_gauged(&BoundedUphill, &mut xg, |_| {})
            .unwrap();

        assert_eq!(stepped.stop_reason(), one_shot.stop_reason(), "{method:?}");
        assert_eq!(gauged.stop_reason(), one_shot.stop_reason(), "{method:?}");
        assert_eq!(stepped.steps, one_shot.steps, "{method:?}");
        assert_eq!(gauged.steps, one_shot.steps, "{method:?}");
        assert_eq!(x, one_shot.coords, "{method:?}");
        assert_eq!(xg, one_shot.coords, "{method:?}");
    }
}

/// An L-BFGS run whose accepted steps move away and return to (or near)
/// the start did move during the run, so its spent budget stays `MaxIter`
/// rather than `LineSearchFailed`.
#[test]
fn returning_to_the_start_after_moving_stays_maxiter() {
    let exact_return = rgmin::Oracle::unbounded(1, |x: ArrayView1<f64>| {
        if x[0] < 0.25 {
            (-x[0], array![-1.0])
        } else {
            (x[0] - 0.5, array![1.0])
        }
    });
    let near_return = rgmin::Oracle::unbounded(1, |x: ArrayView1<f64>| {
        if x[0] < 0.25 {
            (-x[0], array![-1.0])
        } else if (x[0] - 0.5).abs() < 0.1 {
            (1.01 * (x[0] - 0.5), array![1.01])
        } else {
            (x[0] - 0.5, array![1.0])
        }
    });
    let control = Control::default()
        .with_maxiter(3)
        .with_gtol(1e-12)
        .with_istep(1.0)
        .with_maxmove(None);
    let make_solver = || {
        let mut solver = Solver::new(Method::lbfgs(), control.clone(), 1);
        solver.set_accept(Accept::Step);
        solver.set_atom_maxmove(0.0);
        solver.set_geometry_step(false);
        solver
    };

    for (label, obj, expect_exact) in [
        (
            "exact",
            &exact_return as &dyn DifferentiableObjective<f64>,
            true,
        ),
        (
            "near",
            &near_return as &dyn DifferentiableObjective<f64>,
            false,
        ),
    ] {
        let mut x = array![0.0];
        let run = make_solver().run(obj, &mut x).unwrap();
        assert_eq!(run.stop_reason(), StopReason::MaxIter, "{label}");
        if expect_exact {
            assert_eq!(x[0], 0.0);
        } else {
            assert!(x[0].abs() < 0.01 && x[0] != 0.0, "x={x:?}");
        }

        let mut xg = array![0.0];
        let gauged = make_solver().run_gauged(obj, &mut xg, |_| {}).unwrap();
        assert_eq!(gauged.stop_reason(), StopReason::MaxIter, "{label}");
        if expect_exact {
            assert_eq!(xg[0], 0.0);
        } else {
            assert!(xg[0].abs() < 0.01 && xg[0] != 0.0, "xg={xg:?}");
        }
    }
}

#[test]
fn session_runs_reject_mismatched_dimensions_before_clipping() {
    let wide = rgmin::Oracle::unbounded(2, |x: ArrayView1<f64>| {
        (x.dot(&x), array![2.0 * x[0], 2.0 * x[1]])
    });
    for gauged in [false, true] {
        let mut point = array![1.0];
        let err = if gauged {
            session().run_gauged(&wide, &mut point, |_| {}).unwrap_err()
        } else {
            session().run(&wide, &mut point).unwrap_err()
        };
        assert!(matches!(err, Error::Dim { got: 2, dim: 1 }));

        let mut point = array![1.0, 2.0];
        let err = if gauged {
            session()
                .run_gauged(&uphill(), &mut point, |_| {})
                .unwrap_err()
        } else {
            session().run(&uphill(), &mut point).unwrap_err()
        };
        assert!(matches!(err, Error::Dim { got: 2, dim: 1 }));
    }
}
