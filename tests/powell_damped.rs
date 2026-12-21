//! Powell damping is opt-in. The default minimizer is the undamped cap.

use ndarray::{Array1, ArrayView1, array};
use rgmin::secant::{
    POWELL_CURVATURE_FRACTION, SecantError, powell_damped_change, powell_initial_product,
};
use rgmin::{Lbfgs, LbfgsH0, LbfgsPairs};

fn rosenbrock(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let mut f = 0.0;
    let mut g = Array1::zeros(x.len());
    for i in 0..x.len() - 1 {
        let a = 1.0 - x[i];
        let b = x[i + 1] - x[i] * x[i];
        f += a * a + 100.0 * b * b;
        g[i] += -2.0 * a - 400.0 * x[i] * b;
        g[i + 1] += 200.0 * b;
    }
    (f, g)
}

#[test]
fn the_fraction_is_the_complement_of_mu() {
    assert_eq!(
        (1.0 - POWELL_CURVATURE_FRACTION).to_bits(),
        0.8_f64.to_bits()
    );
}

#[test]
fn enough_curvature_copies_y_bit_for_bit() {
    let y = [2.0, -3.0];
    let r = powell_damped_change(&[1.0, 0.5], &y, &[0.2, 0.1], POWELL_CURVATURE_FRACTION).unwrap();
    assert_eq!(r[0].to_bits(), y[0].to_bits());
    assert_eq!(r[1].to_bits(), y[1].to_bits());
}

#[test]
fn a_negative_pair_matches_the_damped_replacement() {
    let r = powell_damped_change(
        &[1.0, 0.0],
        &[-1.0, 0.0],
        &[1.0, 0.0],
        POWELL_CURVATURE_FRACTION,
    )
    .unwrap();
    let y = -1.0;
    let b_s = 1.0;
    let theta = (0.8_f64 * b_s / (b_s - y)).clamp(0.0, 1.0);
    let expect = theta * y + (1.0 - theta) * b_s;
    assert_eq!(r[0].to_bits(), expect.to_bits());
    assert_eq!(r[1].to_bits(), 0.0_f64.to_bits());
    assert!((r[0] - POWELL_CURVATURE_FRACTION).abs() <= 1e-9);
    assert!(r[0] > 0.0);
}

#[test]
fn the_initial_product_is_the_step_divided_by_the_scale() {
    let b = powell_initial_product(&[2.0, -4.0], 0.5).unwrap();
    assert_eq!(b[0].to_bits(), (2.0_f64 / 0.5).to_bits());
    assert_eq!(b[1].to_bits(), (-4.0_f64 / 0.5).to_bits());
    assert!(matches!(
        powell_initial_product(&[1.0], 0.0),
        Err(SecantError::Scale(_))
    ));
    assert!(matches!(
        powell_initial_product(&[1.0], -1.0),
        Err(SecantError::Scale(_))
    ));
    assert!(matches!(
        powell_initial_product(&[], 1.0),
        Err(SecantError::Dim { .. })
    ));
}

#[test]
fn refused_inputs_name_the_cause() {
    assert!(matches!(
        powell_damped_change(&[1.0], &[1.0], &[1.0], 0.0),
        Err(SecantError::Fraction(_))
    ));
    assert!(matches!(
        powell_damped_change(&[1.0], &[1.0], &[1.0], 1.0),
        Err(SecantError::Fraction(_))
    ));
    assert!(matches!(
        powell_damped_change(&[1.0], &[1.0], &[1.0], f64::NAN),
        Err(SecantError::Fraction(_))
    ));
    assert!(matches!(
        powell_damped_change(&[1.0], &[1.0, 0.0], &[1.0], POWELL_CURVATURE_FRACTION),
        Err(SecantError::Dim { .. })
    ));
    assert!(matches!(
        powell_damped_change(&[f64::NAN], &[1.0], &[1.0], POWELL_CURVATURE_FRACTION),
        Err(SecantError::NonFinite)
    ));
    assert!(matches!(
        powell_damped_change(&[1.0], &[-1.0], &[-1.0], POWELL_CURVATURE_FRACTION),
        Err(SecantError::NotPositive)
    ));
}

#[test]
fn a_refused_plain_pair_is_stored_once_it_is_damped() {
    let s = array![1.0, 0.0];
    let y = array![-1.0, 0.0];
    let mut plain = LbfgsPairs::new(2, 4).unwrap();
    assert!(!plain.push(s.view(), y.view()).unwrap());
    assert!(plain.is_empty());
    let mut damped = LbfgsPairs::new(2, 4).unwrap();
    assert!(
        damped
            .push_damped_initial(s.view(), y.view(), POWELL_CURVATURE_FRACTION, 1.0)
            .unwrap()
    );
    assert_eq!(damped.len(), 1);
    let g = array![1.0, -0.3];
    let step = damped.direction(g.view(), LbfgsH0::Scale(1.0)).unwrap();
    let slope: f64 = step.iter().zip(g.iter()).map(|(a, b)| a * b).sum();
    assert!(slope < 0.0, "{slope}");
}

#[test]
fn the_scalar_scale_and_the_product_store_the_same_pair() {
    let s = array![2.0, -4.0];
    let y = array![-1.0, 0.5];
    let h0 = 0.5;
    let b = powell_initial_product(&[2.0, -4.0], h0).unwrap();
    let mut via_h0 = LbfgsPairs::new(2, 4).unwrap();
    let mut via_b = LbfgsPairs::new(2, 4).unwrap();
    assert!(
        via_h0
            .push_damped_initial(s.view(), y.view(), POWELL_CURVATURE_FRACTION, h0)
            .unwrap()
    );
    assert!(
        via_b
            .push_damped(
                s.view(),
                y.view(),
                ArrayView1::from(&b),
                POWELL_CURVATURE_FRACTION
            )
            .unwrap()
    );
    let g = array![0.2, -0.7];
    assert_eq!(
        via_h0.direction(g.view(), LbfgsH0::Scale(1.0)).unwrap(),
        via_b.direction(g.view(), LbfgsH0::Scale(1.0)).unwrap()
    );
}

#[test]
fn enough_curvature_matches_an_undamped_push() {
    let s = array![1.0, 0.0];
    let y = array![2.0, 0.5];
    let mut plain = LbfgsPairs::new(2, 4).unwrap();
    let mut damped = LbfgsPairs::new(2, 4).unwrap();
    assert!(plain.push(s.view(), y.view()).unwrap());
    assert!(
        damped
            .push_damped_initial(s.view(), y.view(), POWELL_CURVATURE_FRACTION, 1.0)
            .unwrap()
    );
    let g = array![0.3, -0.2];
    assert_eq!(
        plain.direction(g.view(), LbfgsH0::Scale(0.5)).unwrap(),
        damped.direction(g.view(), LbfgsH0::Scale(0.5)).unwrap()
    );
}

#[test]
fn a_supplied_product_is_not_the_initial_scale() {
    let s = array![1.0, 0.0];
    let y = array![-1.0, 0.0];
    let mut initial = LbfgsPairs::new(2, 4).unwrap();
    let mut product = LbfgsPairs::new(2, 4).unwrap();
    assert!(
        initial
            .push_damped_initial(s.view(), y.view(), POWELL_CURVATURE_FRACTION, 1.0)
            .unwrap()
    );
    assert!(
        product
            .push_damped(
                s.view(),
                y.view(),
                array![4.0, 0.0].view(),
                POWELL_CURVATURE_FRACTION
            )
            .unwrap()
    );
    let g = array![1.0, 0.0];
    assert_ne!(
        initial.direction(g.view(), LbfgsH0::Scale(1.0)).unwrap(),
        product.direction(g.view(), LbfgsH0::Scale(1.0)).unwrap()
    );
}

#[test]
fn errors_leave_the_memory_unchanged() {
    let mut pairs = LbfgsPairs::new(2, 4).unwrap();
    assert!(
        pairs
            .push(array![1.0, 0.0].view(), array![1.0, 0.0].view())
            .unwrap()
    );
    assert!(
        pairs
            .push_damped_initial(array![1.0, 0.0].view(), array![-1.0, 0.0].view(), 0.0, 1.0)
            .is_err()
    );
    assert!(
        pairs
            .push_damped_initial(array![1.0].view(), array![-1.0].view(), 0.2, 1.0)
            .is_err()
    );
    assert!(
        pairs
            .push_damped_initial(array![0.0, 1.0].view(), array![0.0, -1.0].view(), 0.2, 0.0)
            .is_err()
    );
    assert!(
        pairs
            .push_damped(
                array![1.0, 0.0].view(),
                array![f64::NAN, 0.0].view(),
                array![1.0, 0.0].view(),
                0.2
            )
            .is_err()
    );
    assert_eq!(pairs.len(), 1);
    let mut empty = LbfgsPairs::new(2, 4).unwrap();
    assert!(
        !empty
            .push_damped_initial(
                array![0.0, 0.0].view(),
                array![1.0, 0.0].view(),
                POWELL_CURVATURE_FRACTION,
                1.0
            )
            .unwrap()
    );
    assert!(empty.is_empty());
}

#[test]
fn default_minimize_matches_the_undamped_result() {
    let f_bits = 0x3b86660073100000_u64;
    let x0_bits = 0x3feffffffffd413a_u64;
    let x1_bits = 0x3feffffffffab373_u64;
    let x0 = array![-1.2, 1.0];
    let mut opt = Lbfgs::default();
    let (f, x, evals) = opt.minimize(x0.view(), 100_000, |v| Some(rosenbrock(v)));
    assert_eq!(f.to_bits(), f_bits);
    assert_eq!(x[0].to_bits(), x0_bits);
    assert_eq!(x[1].to_bits(), x1_bits);
    assert!((f - f64::from_bits(f_bits)).abs() <= 1e-9);
    assert!((x[0] - f64::from_bits(x0_bits)).abs() <= 1e-9);
    assert!((x[1] - f64::from_bits(x1_bits)).abs() <= 1e-9);
    assert_eq!(evals, 67);
}

#[test]
fn the_weight_builds_the_change() {
    let s = [1.0, -2.0];
    let y = [-0.5, 0.25];
    let b_s = [0.4, 0.1];
    let fraction = POWELL_CURVATURE_FRACTION;
    let c = s[0] * b_s[0] + s[1] * b_s[1];
    let sy = s[0] * y[0] + s[1] * y[1];
    assert!(c > 0.0 && sy < fraction * c);
    let mu = 1.0 - fraction;
    let theta = mu / (1.0 - sy / c);
    assert!(theta > 0.0 && theta <= 1.0, "{theta}");
    let r = powell_damped_change(&s, &y, &b_s, fraction).unwrap();
    for i in 0..s.len() {
        let expect = theta * y[i] + (1.0 - theta) * b_s[i];
        assert_eq!(r[i].to_bits(), expect.to_bits());
    }
    let curv = s[0] * r[0] + s[1] * r[1];
    let rel = (curv - fraction * c).abs() / (fraction * c).abs();
    assert!(rel <= 1e-12, "{rel}");
}

#[test]
fn the_boundary_share_keeps_the_pair() {
    let fraction = POWELL_CURVATURE_FRACTION;
    let s = array![2.0, 0.0];
    let y = array![0.1, 4.0];
    let b_s = array![0.5, 0.0];
    let c: f64 = s.iter().zip(b_s.iter()).map(|(a, b)| a * b).sum();
    let sy: f64 = s.iter().zip(y.iter()).map(|(a, b)| a * b).sum();
    assert_eq!(sy.to_bits(), (fraction * c).to_bits());
    let r = powell_damped_change(
        s.as_slice().unwrap(),
        y.as_slice().unwrap(),
        b_s.as_slice().unwrap(),
        fraction,
    )
    .unwrap();
    assert_eq!(r[0].to_bits(), y[0].to_bits());
    assert_eq!(r[1].to_bits(), y[1].to_bits());
    let mut pairs = LbfgsPairs::new(2, 4).unwrap();
    assert!(
        pairs
            .push_damped(s.view(), y.view(), b_s.view(), fraction)
            .unwrap()
    );
    assert_eq!(pairs.len(), 1);
}

#[test]
fn fractions_other_than_the_default_meet_their_share() {
    let s = [1.0, 0.0];
    let y = [-1.0, 2.0];
    let b_s = [1.0, -3.0];
    let c = s[0] * b_s[0] + s[1] * b_s[1];
    for fraction in [0.1_f64, 0.5] {
        let r = powell_damped_change(&s, &y, &b_s, fraction).unwrap();
        let curv = s[0] * r[0] + s[1] * r[1];
        let want = fraction * c;
        let rel = (curv - want).abs() / want.abs();
        assert!(rel <= 1e-12, "{fraction} {rel}");
        assert_ne!(r[0].to_bits(), y[0].to_bits());
    }
}

#[test]
fn an_empty_slice_is_a_dimension_error() {
    assert!(matches!(
        powell_damped_change(&[], &[], &[], POWELL_CURVATURE_FRACTION),
        Err(SecantError::Dim { step: 0, .. })
    ));
}

#[test]
fn a_damped_pair_can_still_fail_the_curvature_gate() {
    // Undamped, s · y clears the relative-curvature gate. Damping pulls
    // the orthogonal part of B s into r, and that norm fails the gate.
    // Skipping the replacement would store the pair.
    let s = array![1.0, 0.0];
    let y = array![0.05, 0.0];
    let b_s = array![1.0, 1.0e9];
    let mut plain = LbfgsPairs::new(2, 4).unwrap();
    assert!(plain.push(s.view(), y.view()).unwrap());
    assert_eq!(plain.len(), 1);
    let mut pairs = LbfgsPairs::new(2, 4).unwrap();
    assert!(
        !pairs
            .push_damped(s.view(), y.view(), b_s.view(), POWELL_CURVATURE_FRACTION)
            .unwrap()
    );
    assert!(pairs.is_empty());
}

#[test]
fn an_overflowing_product_gap_keeps_the_fraction() {
    let big = f64::MAX;
    let s = [1.0];
    let y = [-big];
    let b_s = [big];
    let sbs = s[0] * b_s[0];
    let sy = s[0] * y[0];
    assert!(sbs.is_finite() && sy.is_finite() && y[0].is_finite() && b_s[0].is_finite());
    assert!(!(sbs - sy).is_finite());
    let fraction = POWELL_CURVATURE_FRACTION;
    let theta = (1.0 - fraction) / (1.0 - (sy / sbs));
    assert_eq!(theta.to_bits(), 0.4_f64.to_bits());
    let expect = theta * y[0] + (1.0 - theta) * b_s[0];
    let r = powell_damped_change(&s, &y, &b_s, fraction).unwrap();
    assert_eq!(r[0].to_bits(), expect.to_bits());
    let curv = s[0] * r[0];
    let want = fraction * sbs;
    let rel = (curv - want).abs() / want.abs();
    assert!(rel <= 1e-12, "{rel} curv {curv} want {want}");
}

#[test]
fn a_non_positive_product_above_the_share_copies_y() {
    let y = [0.0];
    let r = powell_damped_change(&[1.0], &y, &[-1.0], POWELL_CURVATURE_FRACTION).unwrap();
    assert_eq!(r[0].to_bits(), y[0].to_bits());
}

#[test]
fn a_tiny_product_against_a_huge_change_meets_the_share() {
    let fraction = 0.2;
    for b in [1e-16_f64, 1e-20] {
        let s = [1.0];
        let y = [-f64::MAX];
        let b_s = [b];
        let r = powell_damped_change(&s, &y, &b_s, fraction).unwrap();
        let got = s[0] * r[0];
        let want = fraction * b_s[0];
        let rel = (got - want).abs() / want.abs();
        assert!(rel <= 1e-12, "b {b} rel {rel} got {got} want {want}");
    }
}

#[test]
fn a_non_finite_scale_names_both_failures() {
    for scale in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let err = powell_initial_product(&[1.0], scale).unwrap_err();
        assert!(matches!(err, SecantError::Scale(_)));
        let text = err.to_string();
        assert!(text.contains("not finite and positive"), "{text}");
    }
}
