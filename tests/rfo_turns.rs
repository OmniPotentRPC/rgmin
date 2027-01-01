//! The rational function optimization (RFO) step beside a turn of a cluster.
//!
//! Away from the minimum a turn of a free cluster has a small curvature with
//! the size of the force, and it can be negative. The gradient has no part
//! along it. A step that follows the lowest mode then turns the cluster as far
//! as it may, which costs all that the step before has won.

mod common;

use common::*;
use ndarray::{Array1, Array2, ArrayView1, array, s};
use rgmin::{
    Control, DistanceConstraints, HessianObjective, HessianOracle, Method, NewtonKind, QnStep,
    Report, Solver, minimize_newton, prfo_restricted, rfo_get_s, rfo_restricted,
};

const BOX: [f64; 3] = [1e6; 3];

fn morse_hessian(pos: ArrayView1<f64>) -> Array2<f64> {
    let n = pos.len();
    let mut hessian = Array2::zeros((n, n));
    for (i, j, diff, r2) in morse_pairs(pos, BOX) {
        let r = r2.sqrt();
        let x = (-MORSE_ALPHA * (r - MORSE_R0)).exp();
        let slope = 2.0 * MORSE_D0 * MORSE_ALPHA * x * (1.0 - x) / r;
        let curvature = 2.0 * MORSE_D0 * MORSE_ALPHA * MORSE_ALPHA * x * (2.0 * x - 1.0);
        for a in 0..3 {
            for b in 0..3 {
                let mut block = (curvature - slope) / r2 * diff[a] * diff[b];
                if a == b {
                    block += slope;
                }
                hessian[(3 * i + a, 3 * i + b)] += block;
                hessian[(3 * j + a, 3 * j + b)] += block;
                hessian[(3 * i + a, 3 * j + b)] -= block;
                hessian[(3 * j + a, 3 * i + b)] -= block;
            }
        }
    }
    hessian
}

/// Four atoms near a tetrahedron, as in the run that showed the fault.
const PT4: [f64; 12] = [
    13.544164365885,
    13.505489103227,
    13.621368230287,
    13.541039850293,
    11.394344761305,
    11.528934425516,
    11.670295174049,
    13.667366977190,
    11.369134881908,
    11.284881946623,
    11.381203997899,
    13.531503729623,
];

/// The cluster with its first `held` atoms fixed, in the other coordinates.
fn cluster(held: usize) -> (impl HessianObjective, Array1<f64>) {
    let all = move |x: ArrayView1<f64>| {
        let mut all = Array1::from(PT4.to_vec());
        all.slice_mut(s![3 * held..]).assign(&x);
        all
    };
    let objective = HessianOracle::unbounded(
        12 - 3 * held,
        move |x: ArrayView1<f64>| {
            let (value, grad) = morse_value_grad(all(x).view(), BOX);
            (value, grad.slice(s![3 * held..]).to_owned())
        },
        move |x: ArrayView1<f64>| {
            morse_hessian(all(x).view())
                .slice(s![3 * held.., 3 * held..])
                .to_owned()
        },
    );
    (objective, Array1::from(PT4[3 * held..].to_vec()))
}

fn run(
    solver: &mut Solver,
    objective: &impl HessianObjective,
    start: &Array1<f64>,
    steps: usize,
) -> Report {
    let mut x = start.clone();
    for _ in 1..steps {
        let report = solver.step_hess(objective, &mut x).unwrap();
        if report.converged() {
            return report;
        }
    }
    solver.step_hess(objective, &mut x).unwrap()
}

fn control() -> Control {
    Control::default().with_maxiter(1000).with_gtol(1e-6)
}

#[test]
fn a_cluster_converges_with_the_rfo_step() {
    for held in 0..4 {
        let (objective, start) = cluster(held);
        let n = start.len();
        let mut newton = Solver::new(Method::newton(NewtonKind::Shifted), control(), n);
        newton.set_atom_maxmove(0.2);
        let minimum = run(&mut newton, &objective, &start, 20);
        assert!(minimum.converged());

        let mut lbfgs = Solver::new(Method::lbfgs(), control(), n);
        lbfgs.set_qn_step(QnStep::Rfo);
        let rfo = Solver::new(Method::newton(NewtonKind::Rfo), control(), n);
        for mut solver in [lbfgs, rfo] {
            solver.set_atom_maxmove(0.2);
            let report = run(&mut solver, &objective, &start, 20);
            assert!(
                report.converged() && (report.value - minimum.value).abs() < 1e-9,
                "{held} held atoms: {report:?}, not {}",
                minimum.value
            );
        }
        let control = control().with_maxiter(20).with_maxmove(0.2);
        let report = minimize_newton(&objective, start, &control, NewtonKind::Rfo).unwrap();
        assert!(
            report.converged() && (report.value - minimum.value).abs() < 1e-9,
            "one call, {held} held atoms: {report:?}"
        );
    }
}

#[cfg(feature = "highs")]
#[test]
fn a_cluster_converges_with_the_rfo_step_and_highs() {
    let (objective, start) = cluster(0);
    let n = start.len();
    for kind in [NewtonKind::Rfo, NewtonKind::Shifted] {
        for boxed in [true, false] {
            let mut solver = Solver::new(Method::newton(kind), control().with_gtol(5e-3), n);
            solver.set_highs(true);
            if boxed {
                let (low, high) = (start.mapv(|v| v - 1.0), start.mapv(|v| v + 1.0));
                assert!(solver.set_box(Some(low.to_vec()), Some(high.to_vec())));
                assert!(solver.set_trust(0.2));
            }
            let report = run(&mut solver, &objective, &start, 20);
            assert!(report.converged(), "{kind:?}, box {boxed}: {report:?}");
        }
    }
}

#[test]
fn a_cluster_with_a_held_bond_converges_with_the_rfo_step() {
    let (objective, start) = cluster(0);
    let mut solver = Solver::new(Method::newton(NewtonKind::Rfo), control(), start.len());
    let bond = DistanceConstraints::at(vec![(0, 1)], start.view()).unwrap();
    solver.set_distance_constraints(bond).unwrap();
    solver.set_atom_maxmove(0.2);
    let report = run(&mut solver, &objective, &start, 30);
    assert!(report.converged(), "{report:?}");
}

#[test]
fn a_convex_hessian_keeps_the_step_of_the_augmented_matrix() {
    let h = array![[2.0, 0.3, 0.0], [0.3, 1.0, -0.2], [0.0, -0.2, 0.5]];
    for size in [1e-6, 1e-2, 1.0, 100.0] {
        let g = array![0.3, -0.7, 0.2] * size;
        let want = rfo_get_s(&h, &g, 0, 1.0);
        let gap = &rfo_restricted(&h, &g, 0, 1e9) - &want;
        let far = gap.iter().fold(0.0_f64, |top, v| top.max(v.abs()));
        let length = want.iter().fold(0.0_f64, |top, v| top.max(v.abs()));
        assert!(far <= 1e-10 * length, "gradient {size:e}: {gap}");
    }
}

#[test]
fn a_restricted_minimization_does_not_run_along_a_mode_without_force() {
    let h = Array2::from_diag(&array![-0.02, 2.0, 3.0]);
    let step = rfo_restricted(&h, &array![1e-5, 0.1, 0.1], 0, 0.2);
    assert!(step[0] < 0.0 && step[0].abs() < 1e-3, "{step}");
}

/// A saddle search needs the negative curvature, so its step keeps every sign.
#[test]
fn the_saddle_step_keeps_the_sign_of_each_curvature() {
    let values = array![-1.0, -0.02, 2.0, 3.0];
    let g = array![0.1, 1e-5, 0.1, 0.1];
    let step = prfo_restricted(&values, &Array2::eye(4), &g, 1, 0.2);
    let want = array![
        0.08873907648510374,
        -0.171104190443348,
        -0.044364080636102685,
        -0.02967424247745513
    ];
    for (got, want) in step.iter().zip(&want) {
        assert!((got - want).abs() < 1e-9, "{step}");
    }
}
