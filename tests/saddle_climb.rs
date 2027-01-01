//! `SaddleClimb`: which mode of a cluster a saddle search climbs.

mod common;

use common::*;
use ndarray::{Array1, Array2, ArrayView2, array};
use rgmin::{
    Error, RigidMode, RigidRequest, RigidWorkspace, SaddleClimb, StopNorm, symmetric_eigh,
};

const BOX: [f64; 3] = [1e6; 3];

/// Atoms on a small lattice, each moved by up to 0.5 Å along each axis.
fn start(atoms: usize, seed: u64) -> Array1<f64> {
    let mut state = seed * 7919 + 13;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as f64 / (1u64 << 31) as f64 - 0.5
    };
    Array1::from_shape_fn(3 * atoms, |k| {
        let site = [k / 3 % 2, k / 6 % 2, k / 12];
        2.9 * site[k % 3] as f64 + next()
    })
}

fn flags(atoms: usize, held: usize) -> Vec<u8> {
    (0..3 * atoms).map(|k| u8::from(k < 3 * held)).collect()
}

fn request<'a>(x: &'a Array1<f64>, frozen: &'a [u8]) -> RigidRequest<'a> {
    RigidRequest {
        frozen: Some(frozen),
        ..RigidRequest::cartesian(x.as_slice().unwrap(), RigidMode::Auto)
    }
}

/// Part of the climbed mode in the turns and shifts at `x`.
fn rigid_part(climbed: ArrayView2<f64>, request: &RigidRequest<'_>) -> f64 {
    let mut inner = climbed.column(0).to_vec();
    RigidWorkspace::new().project(&mut inner, request).unwrap();
    1.0 - inner.iter().map(|v| v * v).sum::<f64>()
}

/// Steps to the end, and the negative curvatures there apart from turns and
/// shifts.
fn search(atoms: usize, held: usize, seed: u64) -> Option<(usize, usize)> {
    let mut x = start(atoms, seed);
    let origin = x.clone();
    let frozen = flags(atoms, held);
    let mut climb = SaddleClimb::new(1);
    for steps in 0..300 {
        let (_, mut gradient) = morse_value_grad(x.view(), BOX);
        gradient
            .iter_mut()
            .take(3 * held)
            .for_each(|force| *force = 0.0);
        let hessian = morse_hessian(x.view(), BOX);
        let request = request(&x, &frozen);
        if StopNorm::MaxAtom.of(gradient.view()) < 1e-5 {
            let mut inner: Vec<f64> = hessian.iter().copied().collect();
            for (k, value) in inner.iter_mut().enumerate() {
                if k / (3 * atoms) < 3 * held || k % (3 * atoms) < 3 * held {
                    *value = 0.0;
                }
            }
            RigidWorkspace::new()
                .project_hessian(&mut inner, &request)
                .unwrap();
            let values = symmetric_eigh(&inner, 3 * atoms).unwrap().values;
            let negative = values.iter().filter(|&&value| value < -1e-8).count();
            return Some((steps, negative));
        }
        let step = climb.step(&hessian, &gradient, 0.2, &request).unwrap();
        let part = rigid_part(climb.climbed().unwrap(), &request);
        assert!(part < 0.9, "step {steps} climbs a turn or a shift: {part}");
        x += &step;
        for k in 0..3 * held {
            assert_eq!(x[k], origin[k], "a held atom moved");
        }
    }
    None
}

#[test]
fn clusters_reach_a_first_order_saddle() {
    for (atoms, held, seeds) in [
        // On these a turn is the lowest mode on the way.
        (4, 0, vec![0, 29, 35, 39]),
        (7, 0, vec![3, 12, 24]),
        // On these two negative curvatures take turns as the lowest.
        (5, 0, vec![1, 2, 3]),
        (6, 3, vec![201]),
        (7, 3, vec![207]),
        // One held atom leaves three turns, two leave one.
        (5, 1, vec![203, 204]),
        (6, 2, vec![201, 202]),
    ] {
        for seed in seeds {
            let end = search(atoms, held, seed);
            assert!(
                matches!(end, Some((_, 1))),
                "{atoms} atoms, {held} held, seed {seed}: {end:?}"
            );
        }
    }
}

/// Two curvatures swap places between two steps, and the same one is climbed.
#[test]
fn the_climbed_mode_is_kept() {
    let point = [0.0; 3];
    let request = RigidRequest::cartesian(&point, RigidMode::Off);
    let gradient = array![0.1, 0.1, 0.1];
    let mut climb = SaddleClimb::new(1);
    for (values, mode) in [
        (array![-0.5, -0.4, 2.0], 0),
        (array![-0.3, -0.6, 2.0], 0),
        // Only the second is negative now, so it is the one to climb.
        (array![0.2, -0.6, 2.0], 1),
        (array![-0.9, -0.6, 2.0], 1),
    ] {
        let hessian = Array2::from_diag(&values);
        let step = climb.step(&hessian, &gradient, 0.2, &request).unwrap();
        for (k, move_by) in step.iter().enumerate() {
            assert_eq!(*move_by > 0.0, k == mode, "{values}: {step}");
        }
        assert_eq!(climb.climbed().unwrap()[(mode, 0)].abs(), 1.0);
    }
    climb.reset();
    assert!(climb.climbed().is_none());
    let hessian = Array2::from_diag(&array![-0.9, -0.6, 2.0]);
    climb.step(&hessian, &gradient, 0.2, &request).unwrap();
    assert_eq!(climb.climbed().unwrap()[(0, 0)].abs(), 1.0);
}

#[test]
fn a_saddle_of_second_order_climbs_two_modes() {
    let point = [0.0; 3];
    let request = RigidRequest::cartesian(&point, RigidMode::Off);
    let hessian = Array2::from_diag(&array![-0.5, 2.0, -0.4]);
    let mut climb = SaddleClimb::new(2);
    for _ in 0..2 {
        let step = climb
            .step(&hessian, &array![0.1, 0.1, 0.1], 0.2, &request)
            .unwrap();
        assert!(step[0] > 0.0 && step[1] < 0.0 && step[2] > 0.0, "{step}");
    }
    assert_eq!(climb.climbed().unwrap().dim(), (3, 2));
}

/// A held coordinate has no part, whatever its force and curvature are.
#[test]
fn a_held_coordinate_is_not_read() {
    let point = [0.0, 0.0, 0.0];
    let frozen = [1, 0, 0];
    let request = RigidRequest {
        frozen: Some(&frozen),
        ..RigidRequest::cartesian(&point, RigidMode::Off)
    };
    let mut hessian = Array2::from_diag(&array![f64::NAN, -1.0, 2.0]);
    hessian[(0, 2)] = f64::NAN;
    let step = SaddleClimb::new(1)
        .step(&hessian, &array![f64::NAN, 0.1, 0.1], 0.2, &request)
        .unwrap();
    assert_eq!(step[0], 0.0);
    assert!(step[1] > 0.0 && step[2] < 0.0, "{step}");
}

#[test]
fn sizes_that_differ_are_refused() {
    let point = [0.0; 6];
    let short = [0u8; 3];
    let all = RigidRequest::cartesian(&point, RigidMode::Auto);
    let flags = RigidRequest {
        frozen: Some(&short),
        ..all
    };
    let (h, g) = (Array2::eye(6), Array1::ones(6));
    let mut climb = SaddleClimb::new(1);
    climb.step(&h, &g, 0.1, &all).unwrap();
    let before = climb.climbed().unwrap().to_owned();
    for (h, g, request) in [
        (&Array2::eye(3), &g, &all),
        (&h, &Array1::ones(3), &all),
        (&h, &g, &flags),
    ] {
        let error = climb.step(h, g, 0.1, request).unwrap_err();
        assert!(matches!(error, Error::Dim { .. }), "{error}");
    }
    assert_eq!(climb.climbed().unwrap(), before);
}
