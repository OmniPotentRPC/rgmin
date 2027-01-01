//! What the one-shot Newton minimizer reports on a saddle point.

use ndarray::{Array2, ArrayView1, array};
use rgmin::{Control, Error, HessianOracle, NewtonKind, minimize_newton};

fn double_well(curvature: f64) -> impl rgmin::HessianObjective {
    HessianOracle::unbounded(
        2,
        |x: ArrayView1<f64>| {
            let (a, b) = (x[0], x[1]);
            let value = 0.25 * a.powi(4) - 0.5 * a * a + b * b;
            (value, array![a.powi(3) - a, 2.0 * b])
        },
        move |x: ArrayView1<f64>| Array2::from_diag(&array![3.0 * x[0] * x[0] - 1.0, curvature]),
    )
}

fn control() -> Control {
    Control::default()
        .with_gtol(1e-8)
        .with_istep(0.2)
        .with_maxiter(500)
}

#[test]
fn one_shot_newton_leaves_a_saddle() {
    for kind in [NewtonKind::Shifted, NewtonKind::Rfo] {
        for start in [array![0.0, 0.0], array![0.0, 0.5]] {
            let report = minimize_newton(&double_well(2.0), start.clone(), &control(), kind)
                .expect("a report");
            assert!(report.converged(), "{kind:?} from {start}: {report:?}");
            assert!(
                (report.value + 0.25).abs() < 1e-12,
                "{kind:?} from {start}: {report:?}"
            );
        }
    }
}

#[test]
fn one_shot_newton_on_its_last_step_checks_too() {
    let one = control().with_maxiter(1);
    let quadratic = HessianOracle::unbounded(
        2,
        |x: ArrayView1<f64>| {
            let value = x[1] * x[1] - 0.5 * x[0] * x[0];
            (value, array![-x[0], 2.0 * x[1]])
        },
        |_: ArrayView1<f64>| Array2::from_diag(&array![-1.0, 2.0]),
    );
    let report = minimize_newton(&quadratic, array![0.0, 1e-9], &one, NewtonKind::Shifted)
        .expect("a report");
    assert!(!report.converged(), "{report:?}");
}

#[test]
fn one_shot_newton_reports_a_failed_check() {
    let outcome = minimize_newton(
        &double_well(f64::NAN),
        array![1.0, 0.0],
        &control(),
        NewtonKind::Shifted,
    );
    assert!(
        matches!(outcome, Err(Error::MinimumUnverified { .. })),
        "{outcome:?}"
    );
}
