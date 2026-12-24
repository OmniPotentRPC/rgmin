//! Mass-table, spectral-pair and L-BFGS transport defects of the session.

use ndarray::{Array1, ArrayView1};

use crate::manifold::ManifoldKind;
use crate::method::Method;
use crate::oracle::Oracle;
use crate::report::Status;
use crate::{Control, Report, Solver};

use super::Inner;

fn tight(maxiter: usize, istep: f64) -> Control {
    Control {
        maxiter,
        gtol: 1e-10,
        istep,
        ..Control::default()
    }
}

/// `f = x^T A x` with `A = diag(1, ..., n)` on each column of a column-major frame.
fn rayleigh(n: usize) -> impl Fn(ArrayView1<f64>) -> (f64, Array1<f64>) + Send + Sync {
    move |x: ArrayView1<f64>| {
        let mut value = 0.0;
        let mut grad = Array1::zeros(x.len());
        for (k, &v) in x.iter().enumerate() {
            let weight = ((k % n) as f64) + 1.0;
            value += weight * v * v;
            grad[k] = 2.0 * weight * v;
        }
        (value, grad)
    }
}

fn unit_rayleigh(n: usize) -> Array1<f64> {
    let mut x = Array1::from_iter((0..n).map(|i| (i + 1) as f64));
    let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
    x.mapv_inplace(|v| v / norm);
    x
}

fn gram_schmidt(n: usize, p: usize, seed: u64) -> Array1<f64> {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 52) as f64
    };
    let mut cols = vec![vec![0.0; n]; p];
    for col in &mut cols {
        for entry in col.iter_mut() {
            *entry = next() - 0.5;
        }
    }
    for j in 0..p {
        for i in 0..j {
            let dot: f64 = (0..n).map(|k| cols[j][k] * cols[i][k]).sum();
            for k in 0..n {
                cols[j][k] -= dot * cols[i][k];
            }
        }
        let norm = (0..n).map(|k| cols[j][k] * cols[j][k]).sum::<f64>().sqrt();
        for k in 0..n {
            cols[j][k] /= norm;
        }
    }
    let mut packed = Array1::zeros(n * p);
    for j in 0..p {
        for i in 0..n {
            packed[i + j * n] = cols[j][i];
        }
    }
    packed
}

fn residual(solver: &mut Solver, x: &Array1<f64>, v: &Array1<f64>) -> f64 {
    let projected = solver.project_vec(x, v);
    let mut err = 0.0;
    let mut scale = 0.0;
    for (a, b) in v.iter().zip(projected.iter()) {
        let d = a - b;
        err += d * d;
        scale += a * a;
    }
    err.sqrt() / scale.sqrt().max(1.0)
}

fn assert_horizontal(solver: &mut Solver, x: &Array1<f64>, v: &Array1<f64>, what: &str) {
    let err = residual(solver, x, v);
    assert!(err <= 1e-8, "{what} leaves the tangent space by {err}");
}

fn lbfgs_pairs(solver: &Solver) -> Vec<(Array1<f64>, Array1<f64>)> {
    match &solver.inner {
        Inner::Lbfgs(inner) => inner.pairs().map(|(s, y)| (s.clone(), y.clone())).collect(),
        _ => Vec::new(),
    }
}

fn assert_stored_pairs_tangent(solver: &mut Solver, x: &Array1<f64>) {
    let pairs = lbfgs_pairs(solver);
    assert!(!pairs.is_empty(), "the step stored no pair");
    for (i, (s, y)) in pairs.iter().enumerate() {
        assert_horizontal(solver, x, s, &format!("pair {i} s"));
        assert_horizontal(solver, x, y, &format!("pair {i} y"));
    }
}

fn assert_memory_tangent(solver: &mut Solver, x: &Array1<f64>) {
    let spectral = match &solver.inner {
        Inner::Bb { prev_s, prev_y } => Some((prev_s.clone(), prev_y.clone())),
        _ => None,
    };
    if let Some((Some(s), Some(y))) = spectral {
        assert_horizontal(solver, x, &s, "spectral s");
        assert_horizontal(solver, x, &y, "spectral y");
        return;
    }
    let pairs = lbfgs_pairs(solver);
    for (i, (s, y)) in pairs.iter().enumerate() {
        assert_horizontal(solver, x, s, &format!("pair {i} s"));
        assert_horizontal(solver, x, y, &format!("pair {i} y"));
    }
}

fn run_to_stop(solver: &mut Solver, row: usize, x: &mut Array1<f64>) -> Report {
    let oracle = Oracle::unbounded(x.len(), rayleigh(row));
    let budget = solver.control.maxiter.max(1);
    let mut report = solver.step(&oracle, x).expect("step");
    assert_memory_tangent(solver, x);
    for _ in 1..budget {
        if report.status != Status::Iterating {
            break;
        }
        report = solver.step(&oracle, x).expect("step");
        assert_memory_tangent(solver, x);
    }
    eprintln!(
        "rayleigh steps={} status={:?} grad={}",
        report.steps, report.status, report.grad_norm
    );
    report
}

fn assert_tolerance(report: &Report) {
    assert!(
        report.status == Status::Tolerance && report.grad_norm <= 1e-10,
        "steps={} status={:?} grad={}",
        report.steps,
        report.status,
        report.grad_norm
    );
}

#[test]
fn a_short_mass_table_does_not_replace_the_stored_masses() {
    let x = array_atoms();
    let v = Array1::from(vec![0.4, -0.2, 0.1, -0.3, 0.5, 0.2, 0.1, -0.4, 0.3]);
    let mut solver = Solver::new(Method::Steepest, Control::default(), 9);
    solver.set_manifold(ManifoldKind::MwRigid);
    solver
        .set_masses(Array1::from(vec![12.0, 1.0, 1.0]))
        .unwrap();
    let kept = solver.project_vec(&x, &v);
    let err = solver
        .set_masses(Array1::from(vec![12.0, 1.0]))
        .unwrap_err();
    assert!(matches!(err, crate::Error::MassCount { got: 2, dim: 9 }));
    let after = solver.project_vec(&x, &v);
    let drift = (&after - &kept)
        .iter()
        .map(|d| d.abs())
        .fold(0.0_f64, f64::max);
    assert!(
        drift <= 1e-12,
        "a short table replaced the stored masses, drift {drift}"
    );
    solver.set_masses(Array1::zeros(0)).unwrap();
    let cleared = solver.project_vec(&x, &v);
    let mut unit = Solver::new(Method::Steepest, Control::default(), 9);
    unit.set_manifold(ManifoldKind::MwRigid);
    let bare = unit.project_vec(&x, &v);
    let gap = (&cleared - &bare)
        .iter()
        .map(|d| d.abs())
        .fold(0.0_f64, f64::max);
    assert!(gap <= 1e-12, "an empty table did not restore unit mass");
}

#[test]
fn a_product_refuses_a_table_that_matches_only_some_blocks() {
    use crate::manifold::ProductFactor;
    let factors = [
        ProductFactor::new(ManifoldKind::MwRigid, 9),
        ProductFactor::new(ManifoldKind::MwRigid, 9),
        ProductFactor::new(ManifoldKind::Euclidean, 2),
    ];
    let mut solver = Solver::new(Method::Steepest, Control::default(), 20);
    solver.set_product(factors).unwrap();
    solver
        .set_masses(Array1::from(vec![2.0, 1.0, 4.0]))
        .unwrap();
    solver
        .set_masses(Array1::from(vec![2.0, 1.0, 4.0, 3.0, 1.0, 5.0]))
        .unwrap();
    let err = solver
        .set_masses(Array1::from(vec![2.0, 1.0, 4.0, 9.0]))
        .unwrap_err();
    assert!(matches!(err, crate::Error::MassCount { got: 4, dim: 20 }));
}

#[test]
fn a_table_that_fits_no_longer_stops_the_step() {
    use crate::manifold::ProductFactor;
    let oracle = Oracle::unbounded(12, |x: ArrayView1<f64>| (x.dot(&x), x.mapv(|v| 2.0 * v)));
    let mut x = Array1::from_iter((0..12).map(|i| ((i * 5) % 7) as f64));
    let before = x.clone();
    let mut solver = Solver::new(Method::Steepest, Control::default(), 12);
    solver
        .set_masses(Array1::from(vec![1.0, 2.0, 3.0, 4.0]))
        .unwrap();
    solver
        .set_product([
            ProductFactor::new(ManifoldKind::MwRigid, 6),
            ProductFactor::new(ManifoldKind::Euclidean, 6),
        ])
        .unwrap();
    let err = solver.step(&oracle, &mut x).unwrap_err();
    assert!(matches!(err, crate::Error::MassCount { got: 4, dim: 12 }));
    assert_eq!(x, before, "the refused step moved the iterate");
    solver.set_masses(Array1::from(vec![1.0, 2.0])).unwrap();
    solver.step(&oracle, &mut x).unwrap();
    assert_ne!(x, before, "the step with a fitting table did not move");
}

fn array_atoms() -> Array1<f64> {
    Array1::from(vec![0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.2, 1.1, 0.0])
}

#[test]
fn bb_spectral_pair_is_tangent_on_the_sphere() {
    let n = 50;
    let mut solver = Solver::new(Method::Bb, tight(4, 0.2), n);
    solver.set_manifold(ManifoldKind::Sphere);
    let mut x = unit_rayleigh(n);
    let before = x.clone();
    let oracle = Oracle::unbounded(n, rayleigh(n));
    solver.step(&oracle, &mut x).expect("step");
    let moved = x
        .iter()
        .zip(before.iter())
        .any(|(a, b)| (a - b).abs() > 1e-8);
    assert!(moved, "the spectral step did not move");
    let (s, y) = match &solver.inner {
        Inner::Bb { prev_s, prev_y } => (
            prev_s.clone().expect("displacement"),
            prev_y.clone().expect("gradient difference"),
        ),
        _ => panic!("expected the spectral method"),
    };
    let ambient = &x - &before;
    let gap = residual_between(&s, &ambient);
    assert!(
        gap > 1e-6,
        "the spectral pair is the ambient chord, gap {gap}"
    );
    assert_horizontal(&mut solver, &x, &s, "spectral s");
    assert_horizontal(&mut solver, &x, &y, "spectral y");
}

fn residual_between(a: &Array1<f64>, b: &Array1<f64>) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(u, v)| {
            let d = u - v;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

#[test]
fn lbfgs_pairs_stay_tangent_on_the_sphere() {
    let n = 50;
    let mut solver = Solver::new(Method::lbfgs(), tight(4, 1.0), n);
    solver.set_manifold(ManifoldKind::Sphere);
    let mut x = unit_rayleigh(n);
    let seed = solver.project_vec(
        &x,
        &Array1::from_iter((0..n).map(|i| ((i % 5) as f64) - 2.0)),
    );
    assert!(
        solver.push_pair(seed.view(), seed.view()),
        "the seed pair was refused"
    );
    let before = x.clone();
    let oracle = Oracle::unbounded(n, rayleigh(n));
    solver.step(&oracle, &mut x).expect("step");
    assert!(
        x.iter()
            .zip(before.iter())
            .any(|(a, b)| (a - b).abs() > 1e-8),
        "the limited-memory step did not move"
    );
    assert_stored_pairs_tangent(&mut solver, &x);
}

#[test]
fn lbfgs_pairs_stay_tangent_on_grassmann() {
    let (n, p) = (50, 3);
    let mut solver = Solver::new(Method::lbfgs(), tight(4, 1.0), n * p);
    solver.set_grassmann(n, p);
    let mut x = gram_schmidt(n, p, 7);
    let ambient = Array1::from_iter((0..n * p).map(|k| ((k * 3) % 11) as f64 - 5.0));
    let seed = solver.project_vec(&x, &ambient);
    assert!(
        solver.push_pair(seed.view(), seed.view()),
        "the seed pair was refused"
    );
    let before = x.clone();
    let oracle = Oracle::unbounded(x.len(), rayleigh(n));
    solver.step(&oracle, &mut x).expect("step");
    assert!(
        x.iter()
            .zip(before.iter())
            .any(|(a, b)| (a - b).abs() > 1e-8),
        "the Grassmann step did not move"
    );
    assert_stored_pairs_tangent(&mut solver, &x);
}

#[test]
fn rayleigh_sphere_bb_reaches_1e_10() {
    let n = 50;
    let mut solver = Solver::new(Method::Bb, tight(4000, 0.02), n);
    solver.set_manifold(ManifoldKind::Sphere);
    let mut x = unit_rayleigh(n);
    let report = run_to_stop(&mut solver, n, &mut x);
    assert_tolerance(&report);
    let (s, y) = match &solver.inner {
        Inner::Bb { prev_s, prev_y } => (
            prev_s.clone().expect("displacement"),
            prev_y.clone().expect("gradient difference"),
        ),
        _ => panic!("expected the spectral method"),
    };
    assert_horizontal(&mut solver, &x, &s, "final spectral s");
    assert_horizontal(&mut solver, &x, &y, "final spectral y");
}

#[test]
fn rayleigh_sphere_lbfgs_reaches_1e_10() {
    let n = 50;
    let mut solver = Solver::new(Method::lbfgs(), tight(400, 1.0), n);
    solver.set_manifold(ManifoldKind::Sphere);
    let mut x = unit_rayleigh(n);
    let report = run_to_stop(&mut solver, n, &mut x);
    assert_stored_pairs_tangent(&mut solver, &x);
    assert_tolerance(&report);
}

#[test]
fn rayleigh_grassmann_lbfgs_reaches_1e_10() {
    let (n, p) = (50, 3);
    let mut solver = Solver::new(Method::lbfgs(), tight(400, 1.0), n * p);
    solver.set_grassmann(n, p);
    let mut x = gram_schmidt(n, p, 11);
    let report = run_to_stop(&mut solver, n, &mut x);
    assert_stored_pairs_tangent(&mut solver, &x);
    assert_tolerance(&report);
}

#[test]
fn a_flat_spectral_pair_stays_the_ambient_difference() {
    let mut solver = Solver::new(Method::Bb, tight(4, 0.2), 4);
    let oracle = Oracle::unbounded(4, |x: ArrayView1<f64>| (x.dot(&x), x.mapv(|v| 2.0 * v)));
    let mut x = Array1::from(vec![0.4, -0.2, 0.7, 0.1]);
    let before = x.clone();
    solver.step(&oracle, &mut x).expect("step");
    let Inner::Bb {
        prev_s: Some(s),
        prev_y: Some(y),
    } = &solver.inner
    else {
        panic!("the flat step stored no spectral pair");
    };
    let ambient = &x - &before;
    for (a, b) in s.iter().zip(ambient.iter()) {
        assert_eq!(*a, *b);
    }
    let grad_gap = &x * 2.0 - &before * 2.0;
    for (a, b) in y.iter().zip(grad_gap.iter()) {
        assert!((a - b).abs() <= 1e-12);
    }
}

fn spin_about(pos: &[f64], axis: [f64; 3]) -> Array1<f64> {
    let nat = pos.len() / 3;
    let mut com = [0.0; 3];
    for i in 0..nat {
        for d in 0..3 {
            com[d] += pos[3 * i + d] / nat as f64;
        }
    }
    let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let w = [axis[0] / n, axis[1] / n, axis[2] / n];
    let mut g = Array1::zeros(pos.len());
    for i in 0..nat {
        let r = [
            pos[3 * i] - com[0],
            pos[3 * i + 1] - com[1],
            pos[3 * i + 2] - com[2],
        ];
        g[3 * i] = r[1] * w[2] - r[2] * w[1];
        g[3 * i + 1] = r[2] * w[0] - r[0] * w[2];
        g[3 * i + 2] = r[0] * w[1] - r[1] * w[0];
    }
    g
}

fn nrm(v: &Array1<f64>) -> f64 {
    v.iter().map(|a| a * a).sum::<f64>().sqrt()
}

#[test]
fn a_wire_along_the_body_diagonal_keeps_that_rotation() {
    let pos = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.2, 0.8, 0.1];
    let x = Array1::from(pos.to_vec());
    let along = spin_about(&pos, [1.0, 1.0, 1.0]);
    let perp = spin_about(&pos, [1.0, -1.0, 0.0]);
    let mut solver = Solver::new(Method::lbfgs(), Control::default(), pos.len());
    solver.set_pbc_axes(true, true, true);
    let mut open = along.clone();
    solver.remove_rigid(&mut open, &x);
    assert_eq!(
        nrm(&open),
        nrm(&along),
        "a periodic cell drops every rotation"
    );
    solver.set_rigid_rotation_axis(1.0, 1.0, 1.0);
    let mut closed = along.clone();
    solver.remove_rigid(&mut closed, &x);
    // The spin about the named axis is a rigid motion, so nothing but the
    // rounding of the projection is left of it.
    assert!(
        nrm(&closed) <= 1e-12 * nrm(&along),
        "the named axis stayed at {}",
        nrm(&closed)
    );
    let mut side = perp.clone();
    solver.remove_rigid(&mut side, &x);
    // The perpendicular spin shares a component with the wire, so its
    // norm falls, and it is not the motion that was removed.
    let axial_drop = nrm(&along) - nrm(&closed);
    let side_drop = nrm(&perp) - nrm(&side);
    assert!(
        side_drop < axial_drop,
        "a perpendicular rotation is not the rigid motion: drop {side_drop} against {axial_drop}"
    );
}
