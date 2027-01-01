//! What a Newton or dogleg session reports when it cannot tell a minimum from
//! a saddle.

use ndarray::{Array1, Array2, ArrayView1};
use rgmin::{
    Control, DistanceConstraints, Error, HessianOracle, Method, NewtonKind, Report, Solver,
};

const METHODS: [Method; 3] = [
    Method::Dogleg,
    Method::newton(NewtonKind::Shifted),
    Method::newton(NewtonKind::Rfo),
];

fn control() -> Control {
    Control::default().with_gtol(1e-8).with_istep(0.2)
}

/// One step from the stationary point zero of the quadratic form of `form`,
/// with `reported` as the Hessian that the oracle returns.
fn step(
    method: &Method,
    form: &Array2<f64>,
    reported: &Array2<f64>,
) -> (rgmin::Result<Report>, Array1<f64>) {
    let n = form.nrows();
    let (form, reported) = (form.clone(), reported.clone());
    let obj = HessianOracle::unbounded(
        n,
        move |x: ArrayView1<f64>| {
            let g = form.dot(&x);
            (0.5 * x.dot(&g), g)
        },
        move |_: ArrayView1<f64>| reported.clone(),
    );
    let mut x = Array1::zeros(n);
    let outcome = Solver::new(method.clone(), control(), n).step_hess(&obj, &mut x);
    (outcome, x)
}

/// A chain of springs of very different stiffness, each site held by a weak
/// spring of its own. The site in the middle is pushed out by `push`.
fn chain(n: usize, push: f64) -> Array2<f64> {
    let mut h = Array2::zeros((n, n));
    for i in 0..n - 1 {
        let stiffness = 1.0 + 40.0 * (((i * 7919) % 101) as f64 / 101.0);
        h[(i, i)] += stiffness;
        h[(i + 1, i + 1)] += stiffness;
        h[(i, i + 1)] -= stiffness;
        h[(i + 1, i)] -= stiffness;
    }
    for i in 0..n {
        h[(i, i)] += 0.05;
    }
    h[(n / 2, n / 2)] -= push;
    h
}

#[test]
fn a_hessian_that_is_not_finite_is_no_minimum() {
    for n in [3, 200] {
        let form = Array2::eye(n);
        for bad in [f64::NAN, f64::INFINITY] {
            let mut reported = form.clone();
            reported[(1, 1)] = bad;
            for method in &METHODS {
                let (outcome, x) = step(method, &form, &reported);
                assert!(
                    matches!(outcome, Err(Error::MinimumUnverified { .. })),
                    "{method:?} with {n} coordinates: {outcome:?}"
                );
                assert!(x.iter().all(|v| *v == 0.0));
            }
        }
    }
}

#[test]
fn a_finite_hessian_without_a_finite_spectrum_is_no_minimum() {
    for n in [3, 200] {
        let form = Array2::eye(n);
        let reported = Array2::from_elem((n, n), -1e300);
        let (outcome, _) = step(&Method::Dogleg, &form, &reported);
        assert!(
            matches!(outcome, Err(Error::MinimumUnverified { .. })),
            "{n} coordinates: {outcome:?}"
        );
    }
}

#[test]
fn a_large_session_leaves_a_saddle_that_lanczos_overlooks() {
    let h = chain(300, 1.8);
    for method in &METHODS {
        let (outcome, _) = step(method, &h, &h);
        let report = outcome.expect("a step");
        assert!(
            report.value < 0.0 && !report.converged(),
            "{method:?}: {report:?}"
        );
    }
}

#[test]
fn a_large_session_still_converges_on_a_minimum() {
    for push in [0.0, 1.0] {
        let h = chain(300, push);
        for method in &METHODS {
            let (outcome, x) = step(method, &h, &h);
            assert!(outcome.expect("a step").converged(), "{method:?}");
            assert!(x.iter().all(|v| *v == 0.0));
        }
    }
}

#[test]
fn a_saddle_that_the_session_cannot_leave_is_no_minimum() {
    let saddle = HessianOracle::unbounded(
        2,
        |x: ArrayView1<f64>| {
            let value = if x[1] == 0.0 {
                0.5 * x[0] * x[0]
            } else {
                f64::NAN
            };
            (value, ndarray::array![x[0], -x[1]])
        },
        |_: ArrayView1<f64>| Array2::from_diag(&ndarray::array![1.0, -1.0]),
    );
    for method in &METHODS {
        let mut x = Array1::zeros(2);
        let outcome = Solver::new(method.clone(), control(), 2).step_hess(&saddle, &mut x);
        assert!(
            matches!(outcome, Err(Error::MinimumUnverified { .. })),
            "{method:?}: {outcome:?}"
        );
        assert!(x.iter().all(|v| *v == 0.0));
    }
}

/// Two atoms held one apart, on a surface that is flat but for a bend across
/// the pair, with an energy that is not a number once the pair has turned.
#[test]
fn a_constrained_session_reports_a_failed_check() {
    let x = ndarray::array![0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let set = DistanceConstraints::at(vec![(0, 1)], x.view()).expect("one pair");
    let mut bend = Array2::zeros((6, 6));
    bend[(4, 4)] = -1.0;
    let mut broken = bend.clone();
    broken[(4, 4)] = f64::NAN;
    for hess in [bend, broken] {
        let obj = HessianOracle::unbounded(
            6,
            |p: ArrayView1<f64>| {
                let mut g = Array1::zeros(6);
                g[4] = -p[4];
                let value = if p[4] == 0.0 { 0.0 } else { f64::NAN };
                (value, g)
            },
            move |_: ArrayView1<f64>| hess.clone(),
        );
        for method in &METHODS {
            let mut at = x.clone();
            let mut solver = Solver::new(method.clone(), control(), 6);
            solver
                .set_distance_constraints(set.clone())
                .expect("the set fits");
            let outcome = solver.step_hess(&obj, &mut at);
            assert!(
                matches!(outcome, Err(Error::MinimumUnverified { .. })),
                "{method:?}: {outcome:?}"
            );
            assert_eq!(at, x);
        }
    }
}
