//! The unit of length decides nothing in a first-order method.
//!
//! The surface is `f = sum_i c_i x_i^2 / 2`. When the start, the tolerance
//! and the first displacement are multiplied by one power of two, every
//! coordinate and gradient of the run is multiplied by it and every energy
//! by its square, without rounding. A method that compares products only
//! with products of the same unit then repeats its path digit for digit.

use std::sync::atomic::{AtomicUsize, Ordering};

use ndarray::{Array1, ArrayView1, array};
use rgmin::manifold::Euclidean;
use rgmin::{
    Conjugacy, ConjugacyContext, Control, LineSearch, Method, Oracle, RcgBeta, RcgOptions,
    bb1_length, minimize_method, minimize_rcg,
};

const DIM: usize = 12;

/// Gradients of the small run start at 1e-6 and end at 1e-15.
const UNIT: f64 = 1.0 / (1_u64 << 30) as f64;

fn formulas() -> [Conjugacy; 9] {
    [
        Conjugacy::FletcherReeves,
        Conjugacy::PolakRibiere,
        Conjugacy::PolakRibierePlus,
        Conjugacy::HestenesStiefel,
        Conjugacy::DaiYuan,
        Conjugacy::ConjugateDescent,
        Conjugacy::HagerZhang,
        Conjugacy::LiuStorey,
        Conjugacy::FrPr,
    ]
}

/// Curvatures from 1 to `condition`, evenly spaced in the logarithm.
fn bowl(condition: f64) -> impl Fn(ArrayView1<f64>) -> (f64, Array1<f64>) + Clone {
    let curvature = Array1::from_shape_fn(DIM, |i| condition.powf(i as f64 / (DIM - 1) as f64));
    move |x| {
        let gradient = &curvature * &x;
        (0.5 * x.dot(&gradient), gradient)
    }
}

fn start(unit: f64) -> Array1<f64> {
    Array1::from_shape_fn(DIM, |i| unit * if i % 2 == 0 { 1.0 } else { -0.75 })
}

/// Evaluations and end point, in units of `unit`, of a run of `method`.
fn run(method: &Method, condition: f64, unit: f64) -> (usize, Vec<f64>) {
    let calls = AtomicUsize::new(0);
    let surface = bowl(condition);
    let oracle = Oracle::unbounded(DIM, |x: ArrayView1<f64>| {
        calls.fetch_add(1, Ordering::Relaxed);
        surface(x)
    });
    let control = Control::default()
        .with_maxiter(20_000)
        .with_gtol(1e-6 * unit)
        .with_istep(1.0 / condition)
        .with_maxmove(Some(-1.0));
    let report = minimize_method(
        &oracle,
        start(unit),
        &control,
        method.clone(),
        LineSearch::wolfe(1e-4, 0.1, 20),
    )
    .unwrap();
    assert!(
        report.converged,
        "{method:?} in units of {unit:e}: {report:?}"
    );
    let end = report.coords.iter().map(|v| v / unit).collect();
    (calls.load(Ordering::Relaxed), end)
}

#[test]
fn conjugate_gradients_take_the_same_path_in_any_unit() {
    for formula in formulas() {
        let method = Method::nlcg(formula);
        assert_eq!(
            run(&method, 1e3, UNIT),
            run(&method, 1e3, 1.0),
            "{method:?}"
        );
    }
}

#[test]
fn barzilai_borwein_takes_the_same_path_in_any_unit() {
    assert_eq!(run(&Method::Bb, 1e2, UNIT), run(&Method::Bb, 1e2, 1.0));
}

#[test]
fn riemannian_conjugate_gradients_take_the_same_path_in_any_unit() {
    let run = |beta: RcgBeta, unit: f64| {
        let out = minimize_rcg(
            &Euclidean,
            start(unit),
            bowl(1e3),
            &RcgOptions::default()
                .with_beta(beta)
                .with_grad_tol(1e-6 * unit)
                .with_max_iter(20_000)
                .with_initial_step(unit),
        )
        .unwrap();
        assert!(out.grad_norm <= 1e-6 * unit, "{beta:?}: {out:?}");
        let end: Vec<f64> = out.x.iter().map(|v| v / unit).collect();
        (out.evals, out.iterations, out.restarts, end)
    };
    for beta in [
        RcgBeta::FletcherReeves,
        RcgBeta::PrpPlus,
        RcgBeta::HagerZhang,
    ] {
        assert_eq!(run(beta, UNIT), run(beta, 1.0), "{beta:?}");
    }
}

#[test]
fn every_coefficient_has_the_same_bits_in_any_unit() {
    let current = array![0.3, -0.2, 0.05];
    let previous = array![0.5, 0.1, -0.4];
    let direction = array![-0.7, 0.2, 0.3];
    // Another symmetric positive map for the metric form.
    let raised = |g: &Array1<f64>| g * &array![0.5, 2.0, 3.0];
    let coefficients = |unit: f64, map: f64| -> Vec<u64> {
        let (current, previous) = (&current * unit, &previous * unit);
        let direction = &direction * unit;
        let (z, z_old) = (raised(&current) * map, raised(&previous) * map);
        let metric_direction = &direction * map;
        let mut bits = Vec::new();
        for formula in formulas() {
            let context = ConjugacyContext {
                current_gradient: current.view(),
                previous_gradient: previous.view(),
                previous_direction: direction.view(),
            };
            let plain = formula.beta(&context);
            let context = ConjugacyContext {
                previous_direction: metric_direction.view(),
                ..context
            };
            let metric = formula.beta_metric(&context, z.view(), z_old.view());
            for value in [plain, metric] {
                assert!(value.is_finite(), "{formula:?}");
                bits.push(value.to_bits());
            }
        }
        bits
    };
    let one = coefficients(1.0, 1.0);
    assert!(one.iter().all(|b| f64::from_bits(*b) != 0.0), "{one:?}");
    for exponent in [-200, -45, -30, 30, 45, 200] {
        let unit = 2.0_f64.powi(exponent);
        assert_eq!(coefficients(unit, 1.0), one, "unit 2^{exponent}");
        assert_eq!(coefficients(1.0, unit), one, "map 2^{exponent}");
    }
}

/// `y . d = 1 - 1 + 2^-60` is what the rounding of the vectors left over.
#[test]
fn a_curvature_within_the_rounding_of_its_terms_restarts() {
    let rest = 2.0_f64.powi(-60);
    for exponent in [-40, 0, 40] {
        let unit = 2.0_f64.powi(exponent);
        let ones = array![1.0, 1.0, 1.0] * unit;
        let current = array![1.0, 0.0, rest] * unit;
        let previous = array![0.0, 1.0, 0.0] * unit;
        let context = ConjugacyContext {
            current_gradient: current.view(),
            previous_gradient: previous.view(),
            previous_direction: ones.view(),
        };
        for formula in [
            Conjugacy::HestenesStiefel,
            Conjugacy::DaiYuan,
            Conjugacy::HagerZhang,
        ] {
            assert_eq!(formula.beta(&context), 0.0, "{formula:?} at 2^{exponent}");
        }
        let previous = array![1.0, -1.0, rest] * unit;
        let context = ConjugacyContext {
            previous_gradient: previous.view(),
            ..context
        };
        for formula in [Conjugacy::ConjugateDescent, Conjugacy::LiuStorey] {
            assert_eq!(formula.beta(&context), 0.0, "{formula:?} at 2^{exponent}");
        }
        let pair = array![1.0, -1.0, rest] * unit;
        assert_eq!(bb1_length(ones.view(), pair.view()), None);
    }
}

#[test]
fn the_spectral_length_is_the_inverse_curvature_along_the_move() {
    for exponent in [-200, -45, 0, 45, 200] {
        let unit = 2.0_f64.powi(exponent);
        // H = diag(2, 8): s . s / (s . H s) = 2 / 10.
        let (s, y) = (array![1.0, 1.0] * unit, array![2.0, 8.0] * unit);
        assert_eq!(bb1_length(s.view(), y.view()), Some(0.2), "2^{exponent}");
        assert_eq!(bb1_length(s.view(), (-&y).view()), None, "2^{exponent}");
    }
    let (zero, one) = (array![0.0, 0.0], array![1.0, 1.0]);
    assert_eq!(bb1_length(zero.view(), one.view()), None);
    assert_eq!(bb1_length(one.view(), zero.view()), None);
    let bad = array![f64::NAN, 1.0];
    assert_eq!(bb1_length(one.view(), bad.view()), None);
    assert_eq!(bb1_length(bad.view(), one.view()), None);
    let huge = array![1e300, 0.0];
    assert_eq!(bb1_length(huge.view(), one.view()), None);
}
