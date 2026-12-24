//! A session removes from a step only the rigid motions that are symmetries.
//!
//! A frozen coordinate, a periodic axis, an external field and masses each
//! change which motions those are. The four steps that remove them on their
//! own are the capped L-BFGS step, the L-BFGS step under a trust radius,
//! the SR trust step and the Newton-CG step. Every surface here has one
//! minimum in closed form.

use ndarray::{Array1, ArrayView1, arr1, array, s};
use rgmin::{Control, Method, Oracle, Report, Solver};

const GTOL: f64 = 1e-9;

/// Eight roundings of a coordinate near one in each of the 400 steps that
/// a session may take.
const DRIFT: f64 = 400.0 * 8.0 * f64::EPSILON;

fn session(method: Method, dimension: usize) -> Solver {
    let control = Control::default()
        .with_maxiter(400)
        .with_gtol(GTOL)
        .with_maxmove(Some(0.3));
    Solver::new(method, control, dimension)
}

fn capped_lbfgs(dimension: usize) -> Solver {
    session(Method::lbfgs(), dimension)
}

fn lbfgs_in_a_trust_radius(dimension: usize) -> Solver {
    let mut solver = session(Method::lbfgs(), dimension);
    solver.set_lbfgs_trust_radius(0.5);
    solver
}

fn sr1(dimension: usize) -> Solver {
    session(Method::Sr1, dimension)
}

fn sr2(dimension: usize) -> Solver {
    session(Method::Sr2, dimension)
}

fn newton_cg(dimension: usize) -> Solver {
    session(Method::NewtonCg, dimension)
}

fn run(
    solver: &mut Solver,
    x: &mut Array1<f64>,
    surface: fn(ArrayView1<f64>) -> (f64, Array1<f64>),
) -> Report {
    let report = solver.run(&Oracle::unbounded(x.len(), surface), x).unwrap();
    assert!(report.converged(), "{:?} at {x}", report.stop_reason());
    report
}

/// The last of four atoms in a well of its own. The other three have no
/// force, and no rotation leaves them where they are.
fn held_atoms(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let mut gradient = Array1::zeros(12);
    let mut energy = 0.0;
    for (k, (stiffness, centre)) in [(1.0, 0.3), (2.0, -0.2), (3.0, 1.1)].iter().enumerate() {
        let shift = x[9 + k] - centre;
        energy += 0.5 * stiffness * shift * shift;
        gradient[9 + k] = stiffness * shift;
    }
    (energy, gradient)
}

fn a_mask_holds_its_atoms(mut solver: Solver) {
    let start = array![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.9, 0.8, 1.6];
    let mut mask = [1_u8; 12];
    mask[9..].fill(0);
    solver.set_frozen(&mask);
    let mut x = start.clone();
    run(&mut solver, &mut x, held_atoms);
    assert_eq!(x.slice(s![..9]), start.slice(s![..9]));
    // The softest curvature is one.
    for (found, centre) in x.slice(s![9..]).iter().zip([0.3, -0.2, 1.1]) {
        assert!((found - centre).abs() <= GTOL, "{x}");
    }
}

/// Two atoms whose separation has a preferred orientation, as in a cell:
/// a translation costs nothing and a rotation does.
fn oriented_pair(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let mut gradient = Array1::zeros(6);
    let mut energy = 0.0;
    for (k, (stiffness, length)) in [(1.0, 0.3), (2.0, 1.1), (3.0, -0.4)].iter().enumerate() {
        let stretch = x[3 + k] - x[k] - length;
        energy += 0.5 * stiffness * stretch * stretch;
        gradient[k] = -stiffness * stretch;
        gradient[3 + k] = stiffness * stretch;
    }
    (energy, gradient)
}

fn a_cell_keeps_its_rotation(mut solver: Solver) {
    solver.set_pbc_axes(true, true, false);
    let mut x = array![0.0, 0.0, 0.0, 1.0, 0.2, 0.1];
    let middle = |x: &Array1<f64>| [0, 1, 2].map(|k| x[k] + x[3 + k]);
    let start = middle(&x);
    run(&mut solver, &mut x, oriented_pair);
    for (k, length) in [0.3, 1.1, -0.4].iter().enumerate() {
        assert!((x[3 + k] - x[k] - length).abs() <= GTOL, "{x}");
    }
    for (before, after) in start.iter().zip(middle(&x)) {
        assert!((before - after).abs() <= DRIFT, "the cell moved: {x}");
    }
}

/// A bond of length one in a field that pulls both atoms to `z = 0`.
fn pair_in_a_field(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let bond = [0, 1, 2].map(|k| x[3 + k] - x[k]);
    let length = bond.iter().map(|d| d * d).sum::<f64>().sqrt();
    let mut energy = 0.5 * (length - 1.0) * (length - 1.0);
    let mut gradient = Array1::zeros(6);
    for k in 0..3 {
        let pull = (length - 1.0) * bond[k] / length;
        gradient[k] = -pull;
        gradient[3 + k] = pull;
    }
    for z in [2, 5] {
        energy += 0.5 * x[z] * x[z];
        gradient[z] += x[z];
    }
    (energy, gradient)
}

fn a_field_moves_the_whole_pair(mut solver: Solver) {
    solver.set_broken_axes(false, false, true, true, true, false);
    let mut x = array![0.0, 0.0, 0.7, 0.9, 0.3, 0.9];
    let report = run(&mut solver, &mut x, pair_in_a_field);
    assert!(x[2].abs() <= 2.0 * GTOL && x[5].abs() <= 2.0 * GTOL, "{x}");
    assert!(report.value <= GTOL * GTOL, "{}", report.value);
}

/// Masses of the bonded pair in mass-weighted coordinates.
const MASSES: [f64; 2] = [1.0, 16.0];

/// `oriented_pair` in the coordinates `sqrt(m) x`.
fn weighted_pair(q: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let root = |k: usize| MASSES[k / 3].sqrt();
    let x = Array1::from_shape_fn(6, |k| q[k] / root(k));
    let (energy, mut gradient) = oriented_pair(x.view());
    for (k, g) in gradient.iter_mut().enumerate() {
        *g /= root(k);
    }
    (energy, gradient)
}

fn a_weighted_pair_keeps_its_centre_of_mass(mut solver: Solver) {
    solver.set_masses(arr1(&MASSES)).unwrap();
    solver.set_rigid_mass_weighted(true);
    solver.set_pbc_axes(true, true, true);
    let mut q = array![0.0, 0.0, 0.0, 4.0, 0.8, 0.4];
    let moment = |q: &Array1<f64>| [0, 1, 2].map(|k| q[k] + 4.0 * q[3 + k]);
    let start = moment(&q);
    run(&mut solver, &mut q, weighted_pair);
    for (before, after) in start.iter().zip(moment(&q)) {
        assert!(
            (before - after).abs() <= 16.0 * DRIFT,
            "the centre moved: {q}"
        );
    }
}

/// The four checks for each step that removes rigid motions on its own.
macro_rules! steps {
    ($($step:ident => $solver:path;)*) => {$(
        mod $step {
            use super::*;

            #[test]
            fn holds_the_atoms_of_a_mask() {
                a_mask_holds_its_atoms($solver(12));
            }

            #[test]
            fn keeps_the_rotation_of_a_cell() {
                a_cell_keeps_its_rotation($solver(6));
            }

            #[test]
            fn moves_a_pair_in_a_field() {
                a_field_moves_the_whole_pair($solver(6));
            }

            #[test]
            fn keeps_the_centre_of_mass_of_a_cell() {
                a_weighted_pair_keeps_its_centre_of_mass($solver(6));
            }
        }
    )*};
}

steps! {
    the_capped_lbfgs_step => super::capped_lbfgs;
    the_lbfgs_trust_step => super::lbfgs_in_a_trust_radius;
    the_sr1_step => super::sr1;
    the_sr2_step => super::sr2;
    the_newton_cg_step => super::newton_cg;
}
