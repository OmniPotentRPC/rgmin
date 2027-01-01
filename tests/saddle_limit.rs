//! Every end of a Newton or dogleg run is checked for a saddle.

use eindir_core::{Bounds, DifferentiableObjective, Gradient, Objective};
use ndarray::{Array1, Array2, ArrayView1, array};
use rgmin::{
    Control, DistanceConstraints, Error, HessianObjective, HessianOracle, LineSearch, ManifoldKind,
    Method, NewtonKind, Report, Solver, StopReason, minimize_method_hess, minimize_newton,
};

const METHODS: [Method; 3] = [
    Method::Dogleg,
    Method::newton(NewtonKind::Shifted),
    Method::newton(NewtonKind::Rfo),
];

/// The methods that keep a coordinate without a force where it is, so that a
/// run goes from one saddle to the next. An RFO step leaves several at once.
const ONE_BY_ONE: [Method; 2] = [Method::Dogleg, Method::newton(NewtonKind::Shifted)];

fn control() -> Control {
    Control::default()
        .with_gtol(1e-8)
        .with_istep(0.2)
        .with_maxiter(2000)
}

/// `wells` double wells side by side, on the last of `n` coordinates; the
/// others are held by a spring. Zero is a saddle, and a run that leaves it
/// comes to one with one unstable direction less, down to the minimum.
fn wells(n: usize, wells: usize) -> impl HessianObjective {
    let stiffness = move |k: usize| (k + wells >= n).then_some(1.0 + 0.1 * k as f64);
    HessianOracle::unbounded(
        n,
        move |x: ArrayView1<f64>| {
            let mut value = 0.0;
            let mut grad = Array1::zeros(n);
            for (k, &a) in x.iter().enumerate() {
                if let Some(s) = stiffness(k) {
                    value += s * (0.25 * a.powi(4) - 0.5 * a * a);
                    grad[k] = s * (a.powi(3) - a);
                } else {
                    value += 0.5 * a * a;
                    grad[k] = a;
                }
            }
            (value, grad)
        },
        move |x: ArrayView1<f64>| {
            Array2::from_diag(
                &x.iter()
                    .enumerate()
                    .map(|(k, a)| stiffness(k).map_or(1.0, |s| s * (3.0 * a * a - 1.0)))
                    .collect::<Array1<f64>>(),
            )
        },
    )
}

fn walk(
    solver: &mut Solver,
    obj: &impl HessianObjective,
    x: &mut Array1<f64>,
) -> rgmin::Result<Report> {
    let mut last = solver.step_hess(obj, x)?;
    for _ in 0..2000 {
        if last.stop_reason() != StopReason::Iterating {
            break;
        }
        last = solver.step_hess(obj, x)?;
    }
    Ok(last)
}

fn left(x: &Array1<f64>, wells: usize) -> usize {
    x.iter().rev().take(wells).filter(|v| v.abs() > 0.5).count()
}

fn assert_limit(outcome: &rgmin::Result<Report>, what: &str) {
    let Err(err @ Error::MinimumUnverified { .. }) = outcome else {
        panic!("{what}: {outcome:?}");
    };
    assert!(err.to_string().contains("its limit"), "{what}: {err}");
}

#[test]
fn a_fifth_saddle_is_not_reported_as_converged() {
    for method in ONE_BY_ONE {
        let what = format!("{method:?}");
        let one_shot = minimize_method_hess(
            &wells(5, 5),
            Array1::zeros(5),
            &control(),
            method.clone(),
            LineSearch::default(),
        );
        assert_limit(&one_shot, &what);

        let mut x = Array1::zeros(5);
        let mut solver = Solver::new(method, control(), 5);
        assert_limit(&walk(&mut solver, &wells(5, 5), &mut x), &what);
        assert_eq!(left(&x, 5), 4, "{what}: {x}");
        assert_limit(&solver.step_hess(&wells(5, 5), &mut x), &what);

        solver.forget();
        let report = walk(&mut solver, &wells(5, 5), &mut x).expect("a new solve");
        assert!(report.converged(), "{what}: {report:?}");
        assert_eq!(left(&x, 5), 5, "{what}: {x}");
    }
}

#[test]
fn the_minimum_after_the_fourth_saddle_is_converged() {
    for method in METHODS {
        let report = minimize_method_hess(
            &wells(4, 4),
            Array1::zeros(4),
            &control(),
            method.clone(),
            LineSearch::default(),
        )
        .expect("a report");
        assert!(report.converged(), "{method:?}: {report:?}");
        assert_eq!(left(&report.coords, 4), 4, "{method:?}: {report:?}");
    }
}

#[test]
fn a_constrained_session_counts_its_saddles_too() {
    let mut pair = Array1::zeros(12);
    pair[3] = 1.0;
    let set = DistanceConstraints::at(vec![(0, 1)], pair.view()).expect("one pair");
    for method in ONE_BY_ONE {
        for (count, limited) in [(4, false), (5, true)] {
            let shifted = {
                let inner = wells(12, count);
                let origin = pair.clone();
                HessianOracle::unbounded(
                    12,
                    move |x: ArrayView1<f64>| inner.value_and_gradient((&x - &origin).view()),
                    {
                        let inner = wells(12, count);
                        let origin = pair.clone();
                        move |x: ArrayView1<f64>| inner.hessian((&x - &origin).view())
                    },
                )
            };
            let mut x = pair.clone();
            let mut solver = Solver::new(method.clone(), control(), 12);
            solver
                .set_distance_constraints(set.clone())
                .expect("the set fits");
            let outcome = walk(&mut solver, &shifted, &mut x);
            let what = format!("{method:?} with {count} wells");
            if limited {
                assert_limit(&outcome, &what);
            } else {
                assert!(outcome.expect("a report").converged(), "{what}");
            }
            assert_eq!(left(&x, count), 4, "{what}: {x}");
        }
    }
}

#[test]
fn a_zero_budget_names_a_saddle_and_takes_no_step() {
    let none = control().with_maxiter(0);
    for method in METHODS {
        for polish in [false, true] {
            let none = none.clone().with_backward_polish(polish);
            let run = |start: Array1<f64>| {
                minimize_method_hess(
                    &wells(2, 1),
                    start,
                    &none,
                    method.clone(),
                    LineSearch::default(),
                )
            };
            let saddle = run(array![0.0, 0.0]);
            assert!(
                matches!(saddle, Err(Error::MinimumUnverified { .. })),
                "{method:?}: {saddle:?}"
            );
            let minimum = run(array![0.0, 1.0]).expect("a report");
            assert!(minimum.converged(), "{method:?}: {minimum:?}");
            assert_eq!(minimum.steps, 0);
        }
        let mut x = array![0.0, 0.0];
        let first_order = Solver::new(method.clone(), none.clone(), 2).run(&wells(2, 1), &mut x);
        assert!(
            matches!(first_order, Err(Error::NeedHessian)),
            "{method:?}: {first_order:?}"
        );
    }
}

/// The gradient stop is out of reach, so only the polish can accept a point.
#[test]
fn a_backward_polish_does_not_accept_a_saddle() {
    let strict = control().with_gtol(1e-300).with_backward_polish(true);
    for method in METHODS {
        let run = |count: usize| {
            minimize_method_hess(
                &wells(6, count),
                Array1::from_elem(6, 1e-160),
                &strict.clone().with_maxiter(60),
                method.clone(),
                LineSearch::default(),
            )
        };
        let report = run(2).expect("a report");
        if report.converged() {
            assert_eq!(left(&report.coords, 2), 2, "{method:?}: {report:?}");
        }
    }
    let run = |count: usize| {
        minimize_newton(
            &wells(6, count),
            Array1::zeros(6),
            &strict,
            NewtonKind::Shifted,
        )
    };
    let report = run(1).expect("a report");
    assert!(report.converged(), "{report:?}");
    assert_eq!(left(&report.coords, 1), 1, "{report:?}");
    assert_limit(&run(5), "five wells");
}

/// The energy settles near the saddle before the gradient meets `gtol`.
#[test]
fn an_energy_stop_does_not_end_a_run_near_a_saddle() {
    let control = control().with_etol(1e-3);
    for method in METHODS {
        let start = array![0.9, 0.0];
        let report = minimize_method_hess(
            &wells(2, 1),
            start.clone(),
            &control,
            method.clone(),
            LineSearch::default(),
        )
        .expect("a report");
        assert_eq!(left(&report.coords, 1), 1, "{method:?}: {report:?}");

        let mut x = start;
        let mut solver = Solver::new(method.clone(), control.clone(), 2);
        walk(&mut solver, &wells(2, 1), &mut x).expect("a report");
        assert_eq!(left(&x, 1), 1, "{method:?}: {x}");
    }
}

/// `x^T A x / 2` on the unit sphere: each axis is stationary, and only the
/// first is a minimum, though the ambient Hessian is negative there.
#[test]
fn a_session_on_a_sphere_reads_the_curvature_of_the_sphere() {
    for spectrum in [array![-2.0, 1.0, 3.0], array![1.0, 2.0, 3.0]] {
        let diagonal = spectrum.clone();
        let rayleigh = HessianOracle::unbounded(
            3,
            move |x: ArrayView1<f64>| {
                let g = &spectrum * &x;
                (0.5 * x.dot(&g), g)
            },
            move |_: ArrayView1<f64>| Array2::from_diag(&diagonal),
        );
        for method in METHODS {
            for axis in 0..3 {
                // An RFO step reads the ambient Hessian and stalls between
                // the axes, so it is only asked about the minimum.
                if axis > 0 && method == Method::newton(NewtonKind::Rfo) {
                    continue;
                }
                let mut x = Array1::zeros(3);
                x[axis] = 1.0;
                let mut solver = Solver::new(method.clone(), control(), 3);
                solver.set_manifold(ManifoldKind::Sphere);
                let report = walk(&mut solver, &rayleigh, &mut x).expect("a report");
                assert!(report.converged(), "{method:?} from {axis}: {report:?}");
                assert!(x[0].abs() > 1.0 - 1e-6, "{method:?} from {axis}: {x}");
                if axis == 0 {
                    assert_eq!(report.steps, 0, "{method:?} left its minimum");
                }
            }
        }
    }
}

struct Boxed {
    bounds: Bounds<f64>,
    curvature: Array1<f64>,
}

impl Objective<f64> for Boxed {
    fn dim(&self) -> usize {
        self.curvature.len()
    }
    fn bounds(&self) -> &Bounds<f64> {
        &self.bounds
    }
    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        self.value_and_gradient(x).0
    }
}

impl Gradient<f64> for Boxed {
    fn dim(&self) -> usize {
        self.curvature.len()
    }
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        &self.curvature * &x
    }
}

impl DifferentiableObjective<f64> for Boxed {
    fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        let g = self.grad(x);
        (0.5 * x.dot(&g), g)
    }
}

impl HessianObjective for Boxed {
    fn hessian(&self, _x: ArrayView1<f64>) -> Array2<f64> {
        Array2::from_diag(&self.curvature)
    }
}

#[test]
fn a_bound_takes_only_its_own_moves_away() {
    let curvature = array![1.0, -1.0];
    let boxed = |low: f64, high: f64| Boxed {
        bounds: Bounds::new(array![-9.0, low], array![9.0, high], 0.0),
        curvature: curvature.clone(),
    };
    for method in METHODS {
        for (low, high) in [(0.0, 9.0), (-9.0, 0.0)] {
            let mut x = array![0.0, 0.0];
            let report = Solver::new(method.clone(), control(), 2)
                .step_hess(&boxed(low, high), &mut x)
                .expect("a step");
            assert!(!report.converged() && x[1].abs() > 0.1, "{method:?}: {x}");
        }
        let mut x = array![0.0, 0.0];
        let report = Solver::new(method.clone(), control(), 2)
            .step_hess(&boxed(0.0, 0.0), &mut x)
            .expect("a step");
        assert!(
            report.converged(),
            "{method:?} on a pinned coordinate: {report:?}"
        );
    }
}

#[cfg(feature = "highs")]
mod highs {
    use super::*;

    fn session(method: &Method) -> Solver {
        let mut solver = Solver::new(method.clone(), control(), 2);
        solver.set_highs(true);
        solver
    }

    /// `x^2 / 2 - y^2 / 2` in a box on `y`.
    fn ridge() -> impl HessianObjective {
        HessianOracle::unbounded(
            2,
            |x: ArrayView1<f64>| (0.5 * (x[0] * x[0] - x[1] * x[1]), array![x[0], -x[1]]),
            |_: ArrayView1<f64>| Array2::from_diag(&array![1.0, -1.0]),
        )
    }

    #[test]
    fn a_minimum_on_a_bound_is_converged_and_a_saddle_is_not() {
        for method in METHODS {
            for start in [0.0, 2.0] {
                let mut solver = session(&method);
                assert!(solver.set_box(Some(vec![-9.0, -2.0]), Some(vec![9.0, 2.0])));
                let mut x = array![0.0, start];
                let report = walk(&mut solver, &ridge(), &mut x).expect("a report");
                assert!(report.converged(), "{method:?} from {start}: {report:?}");
                assert_eq!(x[1].abs(), 2.0, "{method:?} from {start}: {x}");
            }
        }
    }

    #[test]
    fn an_equality_takes_its_direction_away() {
        for method in METHODS {
            for (row, held) in [(vec![(1, 1.0)], true), (vec![(0, 1.0)], false)] {
                let mut solver = session(&method);
                assert!(solver.add_equality(row, 0.0));
                let mut x = array![0.0, 0.0];
                let report = solver.step_hess(&ridge(), &mut x).expect("a step");
                assert_eq!(report.converged(), held, "{method:?}: {report:?}");
            }
        }
    }
}
