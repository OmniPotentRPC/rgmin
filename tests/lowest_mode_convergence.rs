//! What a search for the lowest mode says about its own result, and what it
//! does with a start vector that it cannot use.

use ndarray::{Array1, Array2, ArrayView1, array};
use rgmin::{
    EigenParams, EigensolverKind, Error, HvpOracle, LowestMode, lowest_eigenpair, lowest_mode,
    lowest_mode_with,
};

const BUILT_IN: [EigensolverKind; 5] = [
    EigensolverKind::Lanczos,
    EigensolverKind::RayleighRitz,
    EigensolverKind::JacobiDavidson,
    EigensolverKind::Lobpcg,
    EigensolverKind::Dimer,
];

fn params(kind: EigensolverKind) -> EigenParams {
    EigenParams::default().with_kind(kind)
}

/// A chain of equal springs with fixed ends. Its lowest eigenvalue is
/// `2 - 2 cos(pi / (n + 1))`.
fn chain(n: usize) -> Array2<f64> {
    Array2::from_shape_fn((n, n), |(i, j)| match i.abs_diff(j) {
        0 => 2.0,
        1 => -1.0,
        _ => 0.0,
    })
}

fn search(h: &Array2<f64>, seed: &Array1<f64>, params: &EigenParams) -> rgmin::Result<LowestMode> {
    let n = seed.len();
    let product = h.clone();
    let oracle = HvpOracle::unbounded(
        n,
        |_: ArrayView1<f64>| (0.0, Array1::zeros(0)),
        move |_: ArrayView1<f64>, v: ArrayView1<f64>| product.dot(&v),
    );
    lowest_mode(&oracle, Array1::zeros(n).view(), seed.view(), params)
}

fn uneven(n: usize) -> Array1<f64> {
    Array1::from_shape_fn(n, |i| 1.0 + ((i * 31) % 17) as f64)
}

fn defect(h: &Array2<f64>, mode: &LowestMode) -> f64 {
    let d = h.dot(&mode.vector) - mode.value * &mode.vector;
    d.dot(&d).sqrt()
}

#[test]
fn a_start_vector_without_a_direction_is_an_error() {
    let h = chain(6);
    for kind in [
        EigensolverKind::Lanczos,
        EigensolverKind::Lobpcg,
        EigensolverKind::Dimer,
    ] {
        for size in [0.0, 1e-20] {
            let outcome = search(&h, &Array1::from_elem(6, size), &params(kind));
            assert!(
                matches!(outcome, Err(Error::EigenInput { .. })),
                "{kind:?} from {size}: {outcome:?}"
            );
        }
    }
    let oracle = HvpOracle::unbounded(
        6,
        |_: ArrayView1<f64>| (0.0, Array1::zeros(0)),
        |_: ArrayView1<f64>, v: ArrayView1<f64>| v.to_owned(),
    );
    let zero = Array1::zeros(6);
    let outcome = lowest_eigenpair(&oracle, zero.view(), zero.view(), 0);
    assert!(
        matches!(outcome, Err(Error::EigenInput { .. })),
        "{outcome:?}"
    );
}

#[test]
fn a_start_vector_that_is_not_finite_is_an_error() {
    let h = chain(6);
    for kind in BUILT_IN {
        for bad in [f64::NAN, f64::INFINITY] {
            let mut seed = uneven(6);
            seed[2] = bad;
            let outcome = search(&h, &seed, &params(kind));
            assert!(
                matches!(outcome, Err(Error::EigenInput { .. })),
                "{kind:?} from {bad}: {outcome:?}"
            );
        }
    }
}

#[test]
fn solvers_with_a_start_of_their_own_still_take_a_zero_vector() {
    let h = chain(6);
    let lowest = 2.0 - 2.0 * (std::f64::consts::PI / 7.0).cos();
    for kind in [
        EigensolverKind::RayleighRitz,
        EigensolverKind::JacobiDavidson,
    ] {
        let mode = search(&h, &Array1::zeros(6), &params(kind)).expect("a pair");
        assert!(mode.converged, "{kind:?}: {mode:?}");
        assert!((mode.value - lowest).abs() < 1e-10, "{kind:?}: {mode:?}");
    }
}

#[test]
fn a_finished_search_has_converged() {
    let h = Array2::from_diag(&array![-2.0, 1.0, 3.0, 4.0, 6.0, 9.0]);
    for kind in BUILT_IN {
        let mode = search(&h, &uneven(6), &params(kind).with_max_iter(200)).expect("a pair");
        assert!(mode.converged, "{kind:?}: {mode:?}");
        assert!((mode.value + 2.0).abs() < 1e-10, "{kind:?}: {mode:?}");
    }
}

#[test]
fn a_search_that_ends_at_its_limit_has_not_converged() {
    let h = chain(200);
    for kind in BUILT_IN {
        let short = params(kind).with_krylov(6).with_max_iter(3);
        let mode = search(&h, &uneven(200), &short).expect("a pair");
        assert!(!mode.converged, "{kind:?}: {mode:?}");
        let (told, found) = (mode.residual.expect("a residual"), defect(&h, &mode));
        assert!(
            (told - found).abs() < 1e-10,
            "{kind:?}: {told} is not {found}"
        );
    }
}

#[test]
fn the_tolerance_decides_what_lanczos_calls_converged() {
    let h = chain(200);
    let at = |tol| {
        search(
            &h,
            &uneven(200),
            &EigenParams::default().with_krylov(40).with_tol(tol),
        )
        .expect("a pair")
    };
    let (loose, tight) = (at(0.5), at(1e-12));
    assert!(loose.converged && !tight.converged);
    assert_eq!(loose.value, tight.value);
    assert_eq!((loose.actions, tight.actions), (40, 40));
}

#[test]
fn a_projected_search_measures_its_residual_in_the_projected_space() {
    let n = 40;
    let h = chain(n);
    let oracle = HvpOracle::unbounded(
        n,
        |_: ArrayView1<f64>| (0.0, Array1::zeros(0)),
        move |_: ArrayView1<f64>, v: ArrayView1<f64>| h.dot(&v),
    );
    let mut hold = |v: &mut Array1<f64>| v[0] = 0.0;
    for kind in BUILT_IN {
        let long = params(kind).with_krylov(n).with_max_iter(2000);
        let mode = lowest_mode_with(
            &oracle,
            Array1::zeros(n).view(),
            uneven(n).view(),
            &long,
            &mut hold,
        )
        .expect("a pair");
        let lowest = 2.0 - 2.0 * (std::f64::consts::PI / n as f64).cos();
        assert!(mode.converged, "{kind:?}: {:?}", mode.residual);
        assert!((mode.value - lowest).abs() < 1e-8, "{kind:?}: {mode:?}");
    }
}

#[test]
fn a_product_that_is_not_finite_has_not_converged() {
    let h = Array2::from_elem((4, 4), f64::NAN);
    for kind in BUILT_IN {
        if let Ok(mode) = search(&h, &uneven(4), &params(kind)) {
            assert!(!mode.converged, "{kind:?}: {mode:?}");
        }
    }
}
