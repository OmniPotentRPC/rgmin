//! A step that would keep a non-finite value or gradient returns one error
//! and leaves the last finite point in place.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use ndarray::{Array1, Array2, ArrayView1, array};
use rgmin::{Control, Error, HessianOracle, Method, Solver};

const START: [f64; 2] = [1.0, -0.4];

fn control() -> Control {
    Control::default()
        .with_maxiter(8)
        .with_gtol(1e-12)
        .with_istep(0.5)
}

fn methods() -> Vec<&'static str> {
    vec![
        "lbfgs",
        "bfgs",
        "sr1",
        "sr2",
        "adam",
        "sd",
        "gromacs-steep",
        "gpmin",
        "gromacs-cg",
        "gromacs-lbfgs",
        "cg",
        "pr-plus",
        "eon-cg",
        "fletcher-reeves",
        "hestenes-stiefel",
        "dai-yuan",
        "conjugate-descent",
        "hager-zhang",
        "liu-storey",
        "fr-pr",
        "newton",
        "rfo",
        "pso",
        "fire",
        "fire2",
        "bb",
        "dogleg",
        "quickmin",
        "ode12r",
        "diis",
        "newton-cg",
        "newton-pcg",
        "rcg",
    ]
}

/// Quadratic at the start. Every later answer is `bad`.
fn step_after_start(bad: impl Fn(ArrayView1<f64>) -> (f64, Array1<f64>) + Sync) -> Vec<String> {
    let mut failures = Vec::new();
    for name in methods() {
        let calls = AtomicUsize::new(0);
        let objective = HessianOracle::unbounded(
            2,
            |x: ArrayView1<f64>| {
                let n = calls.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    let grad = x.to_owned();
                    return (0.5 * grad.dot(&grad), grad);
                }
                bad(x)
            },
            |x: ArrayView1<f64>| Array2::eye(x.len()),
        );
        let mut x = array![START[0], START[1]];
        let mut solver = Solver::new(Method::from_name(name).unwrap(), control(), 2);
        let out = solver.step_hess(&objective, &mut x);
        let seen = calls.load(Ordering::SeqCst);
        let moved = x.iter().zip(START).any(|(a, b)| a.to_bits() != b.to_bits());
        match out {
            Err(Error::Oracle { what }) if what == "non-finite value or gradient" && !moved => {}
            other => failures.push(format!(
                "{name}: calls={seen} moved={moved} x={x:?} out={other:?}"
            )),
        }
    }
    failures
}

#[test]
fn a_non_finite_answer_after_the_start_is_one_error() {
    let cases = [
        (
            "nan value and gradient",
            step_after_start(|x| (f64::NAN, Array1::from_elem(x.len(), f64::NAN))),
        ),
        (
            "infinite value",
            step_after_start(|x| (f64::INFINITY, x.to_owned())),
        ),
        (
            "nan gradient",
            step_after_start(|x| (0.0, Array1::from_elem(x.len(), f64::NAN))),
        ),
    ];
    let mut failures = Vec::new();
    for (label, found) in cases {
        for line in found {
            failures.push(format!("{label}: {line}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The oracle answers near the start and far from it, and nowhere between.
/// A Barzilai-Borwein step into the gap is refused, because a shorter one
/// has an answer. The points asked about on the way stay inside the step
/// cap.
#[test]
fn a_refused_spectral_step_asks_only_inside_the_cap() {
    const CAP: f64 = 0.2;
    let start = array![1.0, 0.0];
    let asked = Mutex::new(Vec::new());
    let objective = HessianOracle::unbounded(
        2,
        |x: ArrayView1<f64>| {
            let off = &x - &array![1.0, 0.0];
            let distance = off.dot(&off).sqrt();
            asked.lock().unwrap().push(distance);
            let grad = 100.0 * &x;
            if (0.03..5.0).contains(&distance) {
                (f64::NAN, grad)
            } else {
                (50.0 * x.dot(&x), grad)
            }
        },
        |x: ArrayView1<f64>| 100.0 * Array2::<f64>::eye(x.len()),
    );
    let mut x = start.clone();
    let mut solver = Solver::new(Method::from_name("bb").unwrap(), control(), 2);
    solver.set_maxmove(CAP);
    let report = solver.step(&objective, &mut x).unwrap();
    assert_eq!(x, start);
    assert_eq!(report.value, 50.0);

    let asked = asked.into_inner().unwrap();
    // The start, the capped step and its halves down to an answer.
    let expected = [0.0, 0.2, 0.1, 0.05, 0.025];
    assert_eq!(asked.len(), expected.len(), "{asked:?}");
    for (distance, expected) in asked.iter().zip(expected) {
        assert!((distance - expected).abs() <= 1e-15, "{asked:?}");
    }
    assert_eq!(report.evals, expected.len());
}
