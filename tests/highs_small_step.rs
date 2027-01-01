//! HiGHS returns a step of any size, also one below its own limits.
//!
//! HiGHS drops what is at most `1e-4` from the answer of a program with
//! bounds alone.

#![cfg(feature = "highs")]

use ndarray::{Array1, Array2, array};
use rgmin::lbfgs_qp::{highs_feasible_step, highs_projected_step};
use rgmin::{HighsOptions, HighsStep};

const SIZES: [f64; 8] = [1e2, 1.0, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12];

fn near(got: &Array1<f64>, want: &Array1<f64>, what: &str) {
    let largest = |v: &Array1<f64>| v.iter().fold(0.0_f64, |top, v| top.max(v.abs()));
    let far = largest(&(got - want)) / largest(want);
    assert!(far < 1e-5, "{what}: {got}, not {want}");
}

fn hessian() -> Array2<f64> {
    array![[4.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 5.0]]
}

#[test]
fn a_step_inside_its_box_keeps_its_size() {
    for size in SIZES {
        let gradient = array![-5.0, -4.0, 10.0] * size;
        let step = highs_feasible_step(None, Some(&hessian()), &gradient, None, Some(500.0), None);
        near(
            &step.unwrap(),
            &(array![1.0, 1.0, -2.0] * size),
            &format!("{size:e}"),
        );
    }
}

#[test]
fn a_step_that_its_box_stops_keeps_its_size() {
    for size in SIZES {
        for force in [1.0, 1e4] {
            let gradient = array![-50.0, -40.0, 50.0] * size * force;
            let step =
                highs_feasible_step(None, Some(&hessian()), &gradient, Some(size), None, None);
            near(
                &step.unwrap(),
                &(array![1.0, 1.0, -1.0] * size),
                &format!("{size:e}, {force}"),
            );
        }
    }
}

#[test]
fn a_centered_step_keeps_its_size() {
    let hessian = Array2::from_diag(&array![1.0, 2.0, 2.0]);
    for size in SIZES {
        let gradient = array![-3.0, 2.0, 1.0] * size;
        let step = highs_feasible_step(
            None,
            Some(&hessian),
            &gradient,
            None,
            Some(500.0),
            Some((3, 1)),
        );
        near(
            &step.unwrap(),
            &(array![2.25, -1.375, -0.875] * size),
            &format!("{size:e}"),
        );
    }
}

#[test]
fn a_projected_direction_keeps_its_size() {
    let options = HighsOptions::default();
    let sum = |rhs: f64| vec![((0..3).map(|k| (k, 1.0)).collect::<Vec<_>>(), rhs)];
    let origin = Array1::zeros(3);
    for size in SIZES {
        let direction = array![3.0, 1.0, -1.0] * size;
        let project = |constraints: HighsStep| {
            highs_projected_step(&direction, origin.view(), &constraints, &options).unwrap()
        };
        let free = HighsStep::default().with_trust(500.0);
        near(&project(free.clone()), &direction, "box");
        near(
            &project(free.clone().with_hi(0.0)),
            &(array![0.0, 0.0, -1.0] * size),
            "wall",
        );
        near(
            &project(free.clone().with_equalities(sum(0.0))),
            &(array![2.0, 0.0, -2.0] * size),
            "sum",
        );
        near(
            &project(free.with_equalities(sum(6.0 * size))),
            &(array![4.0, 2.0, 0.0] * size),
            "shifted sum",
        );
    }
}

/// The equality alone asks for a step: there is no force.
#[test]
fn an_equality_without_a_force_keeps_its_size() {
    for size in SIZES {
        let constraints =
            HighsStep::default().with_equalities(vec![(vec![(0, 1.0), (1, 3.0)], 10.0 * size)]);
        let step = highs_projected_step(
            &Array1::zeros(2),
            Array1::zeros(2).view(),
            &constraints,
            &HighsOptions::default(),
        );
        near(
            &step.unwrap(),
            &(array![1.0, 3.0] * size),
            &format!("{size:e}"),
        );
    }
}

/// A point outside its box comes back to it, whatever the direction is.
#[test]
fn a_point_outside_its_box_comes_back() {
    for size in SIZES {
        let step = highs_projected_step(
            &(array![1e-9, 1.0] * size),
            array![-size, 0.0].view(),
            &HighsStep::default().with_lo(0.0),
            &HighsOptions::default(),
        );
        near(
            &step.unwrap(),
            &(array![1.0, 1.0] * size),
            &format!("{size:e}"),
        );
        let step = highs_projected_step(
            &(array![1e-9, 1e-9] * size),
            array![-size, 0.0].view(),
            &HighsStep::default().with_lo(0.0),
            &HighsOptions::default(),
        );
        near(
            &step.unwrap(),
            &(array![1.0, 0.0] * size),
            &format!("{size:e}, no direction"),
        );
    }
}
