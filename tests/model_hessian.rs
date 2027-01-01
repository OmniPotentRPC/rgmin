//! The model Hessian of the Lindh and of the bonded metric: what the
//! numbering of the atoms, the choice of the cell, the orientation and the
//! frozen atoms must do to the matrix.

use eindir_core::{Bounds, DifferentiableObjective, Gradient, Objective};
use ndarray::{Array1, Array2, ArrayView1, s};
use rgmin::lindh::apply_inverse;
use rgmin::{
    AngleTerm, BondTerm, Control, DihedralTerm, Ff, FfParams, FfTerms, Ghost, Lindh, LindhParams,
    Method, Solver, bonded_terms_in_cell,
};

type Atom = (i32, [f64; 3]);

/// A six-membered ring with a hydroxyl group and a hydrogen atom. Atoms up to
/// 2.8 Å apart are bonded in the Lindh model, so there are three-membered
/// rings, and one angle lies within 4 degrees of straight.
const RING: [Atom; 9] = [
    (6, [0.0, 0.0, 0.0]),
    (6, [1.4, 0.1, -0.1]),
    (6, [2.1, 1.3, 0.2]),
    (6, [1.3, 2.5, 0.1]),
    (6, [-0.1, 2.4, -0.2]),
    (6, [-0.7, 1.2, 0.1]),
    (8, [3.4, 1.5, 0.5]),
    (1, [3.7, 2.4, 0.3]),
    (1, [-0.5, -0.97, -0.1]),
];

/// A cell without right angles that is narrower than the bonds reach.
const CELL: [[f64; 3]; 3] = [[2.6, 0.2, 0.0], [0.5, 3.0, 0.1], [-0.4, 0.3, 3.4]];
const CONTENT: [Atom; 4] = [
    (6, [0.1, 0.2, 0.1]),
    (8, [1.2, 0.5, 0.7]),
    (1, [0.4, 1.6, 2.0]),
    (1, [1.9, 2.1, 1.5]),
];

fn flat(atoms: &[Atom]) -> (Vec<i32>, Array1<f64>) {
    let numbers = atoms.iter().map(|atom| atom.0).collect();
    let positions = atoms.iter().flat_map(|atom| atom.1).collect();
    (numbers, positions)
}

fn lindh(atoms: &[Atom], params: &LindhParams) -> Array2<f64> {
    let (z, x) = flat(atoms);
    Lindh::hessian(x.view(), &z, &[], params).expect("model")
}

/// Largest difference between two matrices.
fn apart(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    assert_eq!(a.dim(), b.dim());
    let mut most = 0.0_f64;
    for difference in &(a - b) {
        assert!(difference.is_finite());
        most = most.max(difference.abs());
    }
    most
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn sum(a: [f64; 3], s: f64, b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| a[k] + s * b[k])
}

fn unit(a: [f64; 3]) -> [f64; 3] {
    let length = dot(a, a).sqrt();
    a.map(|v| v / length)
}

#[test]
fn the_numbering_only_permutes_the_matrix() {
    let order = [4, 8, 1, 6, 0, 7, 3, 5, 2];
    let mixed = order.map(|atom| RING[atom]);
    let (plain, other) = (
        lindh(&RING, &LindhParams::default()),
        lindh(&mixed, &LindhParams::default()),
    );
    let expect = Array2::from_shape_fn(plain.dim(), |(r, c)| {
        plain[(3 * order[r / 3] + r % 3, 3 * order[c / 3] + c % 3)]
    });
    assert!(apart(&expect, &other) < 1e-11);
}

#[test]
fn a_supercell_folds_back_to_the_matrix_of_its_cell() {
    let single = lindh(&CONTENT, &LindhParams::default().with_cell(CELL));
    let n = single.nrows();
    for axis in 0..3 {
        let mut atoms = CONTENT.to_vec();
        atoms.extend(CONTENT.map(|(z, at)| (z, sum(at, 1.0, CELL[axis]))));
        let mut cell = CELL;
        cell[axis] = cell[axis].map(|v| 2.0 * v);
        let double = lindh(&atoms, &LindhParams::default().with_cell(cell));
        let folded = Array2::from_shape_fn((n, n), |(r, c)| double[(r, c)] + double[(r, c + n)]);
        assert!(apart(&single, &folded) < 1e-10, "axis {axis}");
    }
}

#[test]
fn frozen_atoms_leave_the_free_block_of_the_matrix() {
    let cases = [
        (&RING[..], LindhParams::default()),
        (&CONTENT[..], LindhParams::default().with_cell(CELL)),
    ];
    for (atoms, params) in cases {
        let all = lindh(atoms, &params);
        for free in 1..atoms.len() {
            let (z, x) = flat(&atoms[..free]);
            let ghosts: Vec<Ghost> = atoms[free..]
                .iter()
                .map(|(z, position)| Ghost {
                    z: *z,
                    position: *position,
                })
                .collect();
            let part = Lindh::hessian(x.view(), &z, &ghosts, &params).expect("model");
            assert_eq!(part, all.slice(s![..3 * free, ..3 * free]), "{free} free");
        }
    }
}

#[test]
fn the_choice_of_the_lattice_vectors_does_not_matter() {
    let lengths = [3.1, 3.3, 3.6];
    let square = [[3.1, 0.0, 0.0], [0.0, 3.3, 0.0], [0.0, 0.0, 3.6]];
    let sheared = [[3.1, 0.0, 0.0], [3.1, 3.3, 0.0], [-6.2, 3.3, 3.6]];
    let expect = lindh(&CONTENT, &LindhParams::default().with_lengths(lengths));
    assert_eq!(
        expect,
        lindh(&CONTENT, &LindhParams::default().with_cell(square))
    );
    let other = lindh(&CONTENT, &LindhParams::default().with_cell(sheared));
    assert!(apart(&expect, &other) < 1e-10);
    // An atom that leaves the cell on one side enters it on the other.
    let mut moved = CONTENT;
    moved[2].1 = sum(sum(moved[2].1, 1.0, square[0]), -2.0, square[2]);
    let other = lindh(&moved, &LindhParams::default().with_cell(square));
    assert!(apart(&expect, &other) < 1e-10);
}

#[test]
fn the_matrix_turns_with_the_molecule() {
    let axis = unit([0.3, -0.8, 0.5]);
    let (sin, cos) = 1.1_f64.sin_cos();
    let turn = |v: [f64; 3]| -> [f64; 3] {
        let along = (1.0 - cos) * dot(axis, v);
        let across = cross(axis, v);
        std::array::from_fn(|k| cos * v[k] + sin * across[k] + along * axis[k])
    };
    let columns = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(turn);
    let n = 3 * RING.len();
    let rotation = Array2::from_shape_fn((n, n), |(r, c)| {
        if r / 3 == c / 3 {
            columns[c % 3][r % 3]
        } else {
            0.0
        }
    });
    let expect = rotation
        .dot(&lindh(&RING, &LindhParams::default()))
        .dot(&rotation.t());
    let turned = RING.map(|(z, at)| (z, turn(at)));
    assert!(apart(&expect, &lindh(&turned, &LindhParams::default())) < 1e-10);
}

#[test]
fn a_straight_chain_resists_bending_and_turns_freely() {
    // Propyne with its chain along a direction that is no axis of the frame.
    let axis = unit([0.2, 0.9, -0.4]);
    let side = unit(cross(axis, [1.0, 0.0, 0.0]));
    let other = cross(axis, side);
    let around = |angle: f64| sum(side.map(|v| angle.cos() * v), angle.sin(), other);
    let on_axis = |along: f64| axis.map(|v| along * v);
    let mut atoms = vec![
        (6, on_axis(0.0)),
        (6, on_axis(1.46)),
        (6, on_axis(2.67)),
        (1, on_axis(3.73)),
    ];
    for hydrogen in 0..3 {
        let angle = f64::from(hydrogen) * 120.0_f64.to_radians();
        atoms.push((1, sum(on_axis(-0.36), 1.03, around(angle))));
    }
    let h = lindh(&atoms, &LindhParams::default());
    for k in 0..3 {
        let mut along = [0.0; 3];
        along[k] = 1.0;
        let shift: Array1<f64> = atoms.iter().flat_map(|_| along).collect();
        let turn: Array1<f64> = atoms.iter().flat_map(|a| cross(along, a.1)).collect();
        for motion in [shift, turn] {
            let force = h.dot(&motion);
            assert!(force.iter().all(|f| f.abs() < 1e-11), "{force}");
        }
    }
    // The third carbon atom has no bond that leaves the axis.
    let stiffness = |direction: [f64; 3]| {
        let mut v = Array1::zeros(h.nrows());
        v.slice_mut(s![6..9]).assign(&ArrayView1::from(&direction));
        v.dot(&h.dot(&v))
    };
    let first = stiffness(side);
    assert!(first > 10.0, "{first}");
    for step in 1..8 {
        let found = stiffness(around(f64::from(step) * 0.8));
        assert!((found - first).abs() < 1e-10, "{found} and {first}");
    }
}

#[test]
fn the_matrix_follows_an_angle_through_a_straight_line() {
    let at = |step: i32| {
        let angle = (150.0 + 0.02 * f64::from(step)).to_radians();
        let atoms = [
            (1, [-0.4, 0.3, 0.9]),
            (6, [0.0, 0.0, 0.0]),
            (6, [1.5, 0.0, 0.0]),
            (1, [1.5 - 1.09 * angle.cos(), 1.09 * angle.sin(), 0.0]),
        ];
        lindh(&atoms, &LindhParams::default())
    };
    let mut most = 0.0_f64;
    let mut last = at(0);
    for step in 1..=3000 {
        let next = at(step);
        most = most.max(apart(&last, &next));
        last = next;
    }
    // The bend is worth about 12 eV/Å² here, and a term that sets in at once
    // would show up as a step of that size.
    assert!(most < 0.1, "{most}");
}

fn angle(a: [f64; 3], vertex: [f64; 3], b: [f64; 3]) -> f64 {
    let (u, v) = (sum(a, -1.0, vertex), sum(b, -1.0, vertex));
    let normal = cross(u, v);
    dot(normal, normal).sqrt().atan2(dot(u, v))
}

fn torsion(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    let (one, axis, two) = (sum(b, -1.0, a), sum(c, -1.0, b), sum(d, -1.0, c));
    let (m, n) = (cross(one, axis), cross(axis, two));
    dot(cross(m, n), unit(axis)).atan2(dot(m, n))
}

/// Adds `k (∂q/∂x)(∂q/∂x)^T` with a numerical derivative.
fn add_term(h: &mut Array2<f64>, x: &Array1<f64>, k: f64, q: impl Fn(&[[f64; 3]]) -> f64) {
    let value = |x: &Array1<f64>| {
        let (at, _) = x.as_slice().expect("contiguous").as_chunks::<3>();
        q(at)
    };
    let step = 1e-5;
    let row = Array1::from_shape_fn(x.len(), |i| {
        let mut moved = x.clone();
        moved[i] = x[i] + step;
        let ahead = value(&moved);
        moved[i] = x[i] - step;
        (ahead - value(&moved)) / (2.0 * step)
    });
    for r in 0..x.len() {
        for c in 0..x.len() {
            h[(r, c)] += k * row[r] * row[c];
        }
    }
}

#[test]
fn the_bonded_hessian_is_the_curvature_of_terms_at_their_minimum() {
    let (_, x) = flat(&RING);
    let bonds = [(0, 1, 3.0), (6, 2, 2.0), (6, 7, -4.0)].map(|(i, j, k)| BondTerm { i, j, k });
    let angles = [(0, 1, 2, 1.5), (2, 6, 7, 0.7)].map(|(i, vertex, k, k_theta)| AngleTerm {
        i,
        vertex,
        k,
        k_theta,
    });
    let dihedrals = [(1, 2, 6, 7, 0.3), (8, 0, 1, 2, 0.2)]
        .map(|(i, j, k, l, k_phi)| DihedralTerm { i, j, k, l, k_phi });
    let terms = FfTerms {
        bonds: &bonds,
        angles: &angles,
        dihedrals: &dihedrals,
        ..FfTerms::default()
    };
    let found = Ff::hessian(x.view(), terms, &FfParams::default()).expect("model");
    let mut expect = Array2::zeros(found.dim());
    for b in &bonds {
        add_term(&mut expect, &x, b.k.abs(), |at| {
            let d = sum(at[b.i], -1.0, at[b.j]);
            dot(d, d).sqrt()
        });
    }
    for a in &angles {
        add_term(&mut expect, &x, a.k_theta, |at| {
            angle(at[a.i], at[a.vertex], at[a.k])
        });
    }
    for d in &dihedrals {
        add_term(&mut expect, &x, d.k_phi, |at| {
            torsion(at[d.i], at[d.j], at[d.k], at[d.l])
        });
    }
    assert!(apart(&expect, &found) < 1e-8);
}

/// Bonds and angles of `CONTENT` in a cell in which a pair has one image
/// within the cutoff.
fn bonded(atoms: &[Atom], cell: [[f64; 3]; 3]) -> Array2<f64> {
    let (_, x) = flat(atoms);
    let (bonds, angles) = bonded_terms_in_cell(x.view(), 2.4, 5.0, 0.8, cell).expect("terms");
    assert!(bonds.len() >= 4 && angles.len() >= 4);
    let terms = FfTerms {
        bonds: &bonds,
        angles: &angles,
        ..FfTerms::default()
    };
    Ff::hessian(x.view(), terms, &FfParams::default().with_cell(cell)).expect("model")
}

const WIDE: [[f64; 3]; 3] = [[5.0, 0.3, 0.0], [0.9, 5.2, 0.2], [0.0; 3]];

#[test]
fn the_bonded_metric_takes_the_nearest_image_in_any_cell() {
    let mut atoms = CONTENT;
    // A bond across two faces of the cell.
    atoms[3].1 = [5.4, 5.2, 0.9];
    let expect = bonded(&atoms, WIDE);
    let sheared = [WIDE[0], sum(WIDE[1], -2.0, WIDE[0]), WIDE[2]];
    assert!(apart(&expect, &bonded(&atoms, sheared)) < 1e-11);
    atoms[1].1 = sum(sum(atoms[1].1, -1.0, WIDE[0]), 3.0, WIDE[1]);
    assert!(apart(&expect, &bonded(&atoms, WIDE)) < 1e-11);
}

struct Quadratic {
    h: Array2<f64>,
    bounds: Bounds<f64>,
}

impl Quadratic {
    fn new(h: Array2<f64>) -> Self {
        let n = h.nrows();
        let edge = |v: f64| Array1::from_elem(n, v);
        Self {
            h,
            bounds: Bounds::new(edge(-1e6), edge(1e6), 0.0),
        }
    }
}

impl Objective<f64> for Quadratic {
    fn dim(&self) -> usize {
        self.h.nrows()
    }
    fn bounds(&self) -> &Bounds<f64> {
        &self.bounds
    }
    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        0.5 * x.dot(&self.h.dot(&x))
    }
}

impl Gradient<f64> for Quadratic {
    fn dim(&self) -> usize {
        self.h.nrows()
    }
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        self.h.dot(&x)
    }
}

impl DifferentiableObjective<f64> for Quadratic {
    fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        (self.eval(x), self.grad(x))
    }
}

#[test]
fn a_session_steps_in_the_metric_of_its_cell() {
    let (z, x) = flat(&CONTENT);
    let params = LindhParams::default().with_cell(CELL);
    let metric = Lindh::assemble(x.view(), &z, &[], &params).expect("model");
    let objective = Quadratic::new(2.5 * metric.to_dense());
    let control = Control::default()
        .with_maxiter(1)
        .with_gtol(1e-10)
        .with_istep(1.0)
        .with_maxmove(None);
    let mut solver = Solver::new(Method::lbfgs_with_memory(4), control, x.len());
    solver
        .set_lindh(x.view(), &z, &[], &params)
        .expect("metric");
    let mut at = x.clone();
    solver.step(&objective, &mut at).expect("step");
    let scale = solver.precon_scale().expect("scale");
    assert!((scale - 2.5).abs() < 1e-4, "{scale}");
}

#[test]
fn an_input_without_a_matrix_is_refused() {
    let (z, x) = flat(&CONTENT);
    let made = |x: &Array1<f64>, z: &[i32], params: &LindhParams| {
        Lindh::hessian(x.view(), z, &[], params).is_ok()
    };
    assert!(made(&x, &z, &LindhParams::default()));
    assert!(!made(&x, &z[1..], &LindhParams::default()));
    assert!(!made(
        &x.slice(s![..11]).to_owned(),
        &z,
        &LindhParams::default()
    ));
    let both = LindhParams::default()
        .with_cell(CELL)
        .with_lengths([3.0; 3]);
    assert!(!made(&x, &z, &both));
    let flat_cell = [CELL[0], CELL[1], sum(CELL[0], 2.0, CELL[1])];
    assert!(!made(&x, &z, &LindhParams::default().with_cell(flat_cell)));
    for wrong in [f64::NAN, f64::INFINITY] {
        let mut broken = x.clone();
        broken[4] = wrong;
        assert!(!made(&broken, &z, &LindhParams::default()));
        let bonds = [BondTerm { i: 0, j: 1, k: 1.0 }];
        let terms = FfTerms {
            bonds: &bonds,
            ..FfTerms::default()
        };
        assert!(Ff::hessian(broken.view(), terms, &FfParams::default()).is_err());
    }
}

/// FNV-1a over the bits of the values.
fn hash<'a>(values: impl IntoIterator<Item = &'a f64>) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in values.into_iter().flat_map(|v| v.to_bits().to_le_bytes()) {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[test]
fn the_matrix_has_the_same_bits_on_every_host() {
    let open = hash(&lindh(&RING, &LindhParams::default()));
    let narrow = hash(&lindh(&CONTENT, &LindhParams::default().with_cell(CELL)));
    let field = hash(&bonded(&CONTENT, WIDE));
    assert_eq!(
        [open, narrow, field],
        [
            0xcc9f_4e39_528c_87f3,
            0xb777_2fa9_4068_e8cc,
            0xa82e_4592_6400_bfcb
        ],
        "{open:#x} {narrow:#x} {field:#x}"
    );
}

/// Check the returned step against the dense Hessian, independently of
/// the block product that controls convergence in the solver.
fn check_step(h: &Array2<f64>, shift: f64, rhs: &Array1<f64>, step: &Array1<f64>) {
    let residual = h.dot(step) + shift * step - rhs;
    let limit = rgmin::DEFAULT_PRECON_RTOL;
    assert!(residual.dot(&residual) <= limit * limit * rhs.dot(rhs));
}

#[test]
fn the_solutions_have_the_same_bits_on_every_host() {
    let load = |n: usize| Array1::from_shape_fn(n, |i| ((17 * i) % 11) as f64 - 5.0);
    let (z, x) = flat(&RING);
    let params = LindhParams::default();
    let metric = Lindh::assemble(x.view(), &z, &[], &params).expect("metric");
    let rhs = load(x.len());
    let step = metric.solve(rhs.view()).expect("solution");
    check_step(&lindh(&RING, &params), params.c_stab, &rhs, &step);
    let open = hash(&step);

    let params = params.with_cell(CELL);
    let (numbers, pos) = flat(&CONTENT);
    let metric = Lindh::assemble(pos.view(), &numbers, &[], &params).expect("cell");
    let rhs = load(pos.len());
    let step = metric.solve(rhs.view()).expect("periodic solution");
    check_step(&lindh(&CONTENT, &params), params.c_stab, &rhs, &step);

    let (_, y) = flat(&CONTENT);
    let (bonds, angles) = bonded_terms_in_cell(y.view(), 2.4, 5.0, 0.8, WIDE).expect("terms");
    let terms = FfTerms {
        bonds: &bonds,
        angles: &angles,
        ..FfTerms::default()
    };
    let params = FfParams::default().with_cell(WIDE);
    let metric = Ff::assemble(y.view(), terms, &params).expect("metric");
    let rhs = load(y.len());
    let step = metric.solve(rhs.view()).expect("solution");
    check_step(&bonded(&CONTENT, WIDE), params.c_stab, &rhs, &step);
    let field = hash(&step);

    // The start matrix of `Solver::set_lindh_model`, solved loosely.
    let species: Vec<u8> = RING.iter().map(|atom| atom.0 as u8).collect();
    let mut start = load(x.len()).to_vec();
    let solved = apply_inverse(&x.to_vec(), &species, 0.1, [0.0; 3], 1.0, &mut start);
    assert!(solved && start != load(x.len()).to_vec());
    let start = hash(&start);
    assert_eq!(
        [open, field, start],
        [
            0x90f9_bb2d_5a02_b38c,
            0x91f2_f62d_9a7e_c33d,
            0xacc1_dd3a_86f0_e3b4
        ],
        "{open:#x} {field:#x} {start:#x}"
    );
}
