//! SQNM steps against the dense reference of `sqnm_reference.py`, and the
//! properties a host relies on.

mod common;

use std::collections::BTreeMap;

use common::lj_value_grad;
use ndarray::{Array1, ArrayView1, array};
use rgmin::{Error, Sqnm, SqnmConfig, SqnmPlane, SqnmStep};

/// Relative error the reference steps are held to. A kept direction has an
/// overlap eigenvalue above 1e-4 of the largest one, so the rounding of the
/// overlaps enters its curvature with a factor of up to 1e4. The step
/// divides by curvatures that spread over a factor of 30, and the model
/// holds four moves.
const TOLERANCE: f64 = 4.0 * 30.0 * 1e4 * f64::EPSILON;

/// `case.call.name` to its values.
struct Reference(BTreeMap<String, Array1<f64>>);

impl Reference {
    fn read() -> Self {
        let rows = include_str!("data/sqnm_reference.txt").lines().map(|line| {
            let (key, values) = line.split_once(' ').unwrap();
            let values = values.split(' ').map(|v| v.parse().unwrap()).collect();
            (key.to_owned(), values)
        });
        Self(rows.collect())
    }

    fn row(&self, case: &str, call: usize, name: &str) -> &Array1<f64> {
        &self.0[&format!("{case}.{call:02}.{name}")]
    }

    fn calls(&self, case: &str) -> std::ops::Range<usize> {
        let is_point = |key: &&String| key.starts_with(case) && key.ends_with(".x");
        0..self.0.keys().filter(is_point).count()
    }

    /// The optimizer of `case` when its lengths and energies are given in
    /// `length` and `energy` units.
    fn optimizer(&self, case: &str, length: f64, energy: f64) -> Sqnm {
        let settings = &self.0[&format!("{case}.settings")];
        let config = SqnmConfig::new(settings[0] * length * length / energy)
            .with_history(settings[1] as usize)
            .with_max_rise(settings[2] * energy)
            .with_max_move(settings[3] * length);
        Sqnm::new(self.row(case, 0, "x").len(), config).unwrap()
    }
}

/// The units of the reference, then angstrom and electronvolt in atomic and
/// in SI units. A threshold with a hidden unit shows in the last one.
const UNITS: [(f64, f64); 3] = [
    (1.0, 1.0),
    (1.889_726_125, 0.036_749_322),
    (1e-10, 1.602_176_634e-19),
];

fn error(got: &Array1<f64>, expected: &Array1<f64>) -> f64 {
    common::euclid(&(got - expected)) / common::euclid(expected)
}

fn plane(normal: &Array1<f64>, offset: f64) -> SqnmPlane<'_> {
    SqnmPlane::new(normal.view(), offset)
}

/// `(I - 2 v v^T / v^T v) x`.
fn reflect(v: &Array1<f64>, x: &Array1<f64>) -> Array1<f64> {
    x - &(v * (2.0 * v.dot(x) / v.dot(v)))
}

/// A quadratic surface whose modes are the coordinates, reflected.
struct Quadratic {
    curvatures: Array1<f64>,
    mirror: Array1<f64>,
}

impl Quadratic {
    fn new(curvatures: Array1<f64>) -> Self {
        let mirror = array![1.0, 2.0, -1.0, 3.0];
        Self { curvatures, mirror }
    }

    fn gradient(&self, x: &Array1<f64>) -> Array1<f64> {
        reflect(
            &self.mirror,
            &(&self.curvatures * &reflect(&self.mirror, x)),
        )
    }

    /// An optimizer that has moved along every coordinate, and its point.
    fn measured(&self) -> (Sqnm, Array1<f64>) {
        let mut sqnm = Sqnm::new(4, SqnmConfig::new(0.05)).unwrap();
        let mut x = array![0.3, -0.2, 0.5, 0.1];
        for k in 0..4 {
            sqnm.step_constrained(x.view(), self.gradient(&x).view(), &[], None)
                .unwrap();
            x[k] += 0.1;
        }
        (sqnm, x)
    }
}

#[test]
fn free_steps_match_the_dense_reference_in_every_unit_system() {
    let reference = Reference::read();
    for (length, energy) in UNITS {
        let mut sqnm = reference.optimizer("free", length, energy);
        for call in reference.calls("free") {
            let row = |name: &str| reference.row("free", call, name);
            let x = row("x") * length;
            let gradient = row("gradient") * (energy / length);
            let step = sqnm
                .step(x.view(), row("energy")[0] * energy, gradient.view())
                .unwrap();
            for (name, got) in [("origin", &step.origin), ("step", &step.step)] {
                let error = error(got, &(row(name) * length));
                assert!(error < TOLERANCE, "{name} of call {call}: {error:e}");
            }
            assert!(step.response.is_none());
        }
    }
}

#[test]
fn constrained_steps_match_the_dense_reference_in_every_unit_system() {
    let reference = Reference::read();
    for (length, energy) in UNITS {
        let mut sqnm = reference.optimizer("constrained", length, energy);
        for call in reference.calls("constrained") {
            let row = |name: &str| reference.row("constrained", call, name);
            let x = row("x") * length;
            let gradient = row("gradient") * (energy / length);
            let normals = row("planes");
            let planes: Vec<_> = row("offsets")
                .iter()
                .zip(normals.as_slice().unwrap().chunks(x.len()))
                .map(|(offset, normal)| SqnmPlane::new(normal.into(), offset * length))
                .collect();
            let step = sqnm
                .step_constrained(
                    x.view(),
                    gradient.view(),
                    &planes,
                    Some(row("normal").into()),
                )
                .unwrap();
            let response = step.response.as_ref().unwrap();
            for (name, got, unit) in [
                ("origin", &step.origin, length),
                ("step", &step.step, length),
                ("response", response, length * length / energy),
            ] {
                let error = error(got, &(row(name) * unit));
                assert!(error < TOLERANCE, "{name} of call {call}: {error:e}");
            }
        }
    }
}

/// COMPASS keeps the point on `z = 0` and across `y`. The first step is
/// `-alpha0 g`, the next ones are Newton steps that the cap cuts to 0.05.
#[test]
fn a_step_across_a_normal_follows_the_plane() {
    let config = SqnmConfig::new(0.001)
        .with_max_rise(f64::INFINITY)
        .with_max_move(0.05);
    let mut sqnm = Sqnm::new(3, config).unwrap();
    let (y, z) = (array![0.0, 2.0, 0.0], array![0.0, 0.0, 0.5]);
    let mut x = array![1.0, 0.4, 0.0];
    for expected in [0.998, 0.948, 0.898, 0.848, 0.798, 0.748] {
        let gradient = array![2.0 * x[0], 0.5 * x[1], 0.0];
        let step = sqnm
            .step_constrained(x.view(), gradient.view(), &[plane(&z, 0.0)], Some(y.view()))
            .unwrap();
        x = step.point();
        assert!((x[0] - expected).abs() < 1e-15, "{x}, not {expected}");
        assert_eq!((x[1], x[2]), (0.4, 0.0));
    }
}

/// The cosine of an angle between two vectors.
fn cosine(a: &Array1<f64>, b: &Array1<f64>) -> f64 {
    a.dot(b) / (common::euclid(a) * common::euclid(b))
}

#[test]
fn a_history_that_spans_the_space_gives_the_newton_step() {
    // A mode that curves down is followed downhill, as far as its
    // stationary point is uphill.
    let surface = Quadratic::new(array![2.0, -3.0, 7.0, 11.0]);
    let (mut sqnm, x) = surface.measured();
    let step = sqnm
        .step_constrained(x.view(), surface.gradient(&x).view(), &[], None)
        .unwrap();
    let signs = surface.curvatures.mapv(f64::signum);
    let newton = -reflect(&surface.mirror, &(signs * &reflect(&surface.mirror, &x)));
    let error = error(&step.step, &newton);
    assert!(error < 1e-13, "{error:e}");
}

#[test]
fn the_response_moves_along_the_normal_at_the_lowest_energy() {
    let surface = Quadratic::new(array![2.0, 3.0, 7.0, 11.0]);
    let (mut sqnm, x) = surface.measured();
    let normal = array![0.4, -1.0, 0.3, 0.2];
    let step = sqnm
        .step_constrained(
            x.view(),
            surface.gradient(&x).view(),
            &[],
            Some(normal.view()),
        )
        .unwrap();
    // The step ends at the minimum across the normal, where the gradient
    // points along it. The response keeps it there.
    assert!(cosine(&step.step, &normal).abs() < 1e-13);
    let at_minimum = surface.gradient(&step.point());
    assert!(1.0 - cosine(&at_minimum, &normal).abs() < 1e-13);
    let response = step.response.unwrap();
    let unit = &normal / common::euclid(&normal);
    let error = error(&surface.gradient(&response), &unit);
    assert!(error < 1e-13, "{error:e}");
}

/// Noise that leaves no curvature along the move shows as a change of the
/// gradient across it.
#[test]
fn a_change_across_the_move_shortens_the_step() {
    let mut sqnm = Sqnm::new(2, SqnmConfig::new(0.1)).unwrap();
    let mut step = |x: Array1<f64>, g: Array1<f64>| {
        sqnm.step_constrained(x.view(), g.view(), &[], None)
            .unwrap()
            .step
    };
    assert_eq!(step(array![0.0, 0.0], array![1.0, 0.0]), array![-0.1, 0.0]);
    let second = step(array![1.0, 0.0], array![1.0, 3.0]);
    let expected = array![-1.0 / 3.0, -1.05 * 0.1 * 3.0];
    assert!(error(&second, &expected) < 1e-15, "{second}");
}

/// On a linear surface nothing but `alpha` sets the step.
struct Slope {
    sqnm: Sqnm,
    x: Array1<f64>,
    gradient: Array1<f64>,
}

impl Slope {
    fn new() -> Self {
        Self {
            sqnm: Sqnm::new(3, SqnmConfig::new(0.5)).unwrap(),
            x: array![1.0, -2.0, 0.5],
            gradient: array![0.25, 1.0, -0.5],
        }
    }

    /// The step with the energy `rise` above the surface, and its length
    /// in units of the first one.
    fn step(&mut self, rise: f64) -> (SqnmStep, f64) {
        let energy = self.gradient.dot(&self.x) + rise;
        let step = self
            .sqnm
            .step(self.x.view(), energy, self.gradient.view())
            .unwrap();
        self.x = step.point();
        let units = -step.step.dot(&self.gradient) / self.gradient.dot(&self.gradient) / 0.5;
        assert!(error(&step.step, &(&self.gradient * (-0.5 * units))) < 1e-14);
        (step, units)
    }
}

#[test]
fn a_linear_surface_lengthens_the_step_up_to_its_limit() {
    let mut slope = Slope::new();
    for call in 0..200 {
        let expected = 1.05_f64.powi(call).min(1e3);
        let (_, units) = slope.step(0.0);
        assert!((units / expected - 1.0).abs() < 1e-13, "{units} {expected}");
    }
}

#[test]
fn a_rise_goes_back_once() {
    let mut slope = Slope::new();
    // A first step cannot be taken back: the next one would repeat it.
    slope.step(0.0);
    let expected = slope.x.clone();
    assert_eq!(slope.step(1e3).0.origin, expected);
    for _ in 2..21 {
        slope.step(0.0);
    }
    let kept = &slope.x + &(&slope.gradient * (0.5 * 1.05_f64.powi(20)));
    let refused = slope.x.clone();
    let (step, units) = slope.step(1e4);
    assert!(error(&step.origin, &kept) < 1e-14);
    assert_ne!(step.origin, refused);
    assert!((units - 0.5 * 1.05_f64.powi(20)).abs() < 1e-13);
    // The point that follows is kept, and the model starts from it.
    let expected = slope.x.clone();
    assert_eq!(slope.step(1e5).0.origin, expected);
}

#[test]
fn a_rise_is_measured_from_the_point_before() {
    let mut slope = Slope::new();
    slope.step(0.0);
    slope.step(0.0);
    // A constrained step takes no energy, so the next one has none to
    // compare with.
    let (x, gradient) = (slope.x.view(), slope.gradient.view());
    let step = slope.sqnm.step_constrained(x, gradient, &[], None);
    slope.x = step.unwrap().point();
    let x = slope.x.clone();
    assert_eq!(slope.step(1e3).0.origin, x);
}

#[test]
fn a_rise_within_the_noise_is_kept() {
    let mut slope = Slope::new();
    slope.sqnm = Sqnm::new(3, SqnmConfig::new(0.5).with_max_rise(1e3)).unwrap();
    for rise in [0.0, 0.0, 9e2, 0.0] {
        let x = slope.x.clone();
        assert_eq!(slope.step(rise).0.origin, x);
    }
}

#[test]
fn the_longest_atom_moves_the_cap() {
    let x = Array1::zeros(7);
    let gradient = array![3.0, 0.0, 4.0, 0.0, 1.0, 0.0, -2.0];
    let step = |max_move: Option<f64>| {
        let config = SqnmConfig::new(1.0).with_max_move(max_move);
        Sqnm::new(7, config)
            .unwrap()
            .step(x.view(), 0.0, gradient.view())
            .unwrap()
    };
    let capped = step(Some(0.5));
    assert!(capped.capped);
    assert!(error(&capped.step, &(&gradient * -0.1)) < 1e-15);
    for off in [None, Some(5.0), Some(0.0), Some(f64::INFINITY)] {
        let free = step(off);
        assert!(!free.capped);
        assert_eq!(free.step, -&gradient);
    }
}

#[test]
fn a_point_far_from_the_planes_starts_a_new_history() {
    let config = SqnmConfig::new(0.1).with_max_move(0.25);
    let mut sqnm = Sqnm::new(3, config).unwrap();
    let normal = array![0.0, 0.0, 2.0];
    let gradient = |x: &Array1<f64>| array![x[0], 4.0 * x[1], 1.0];
    let mut x = array![1.0, 0.5, 0.0];
    for _ in 0..4 {
        let g = gradient(&x);
        x = sqnm
            .step_constrained(x.view(), g.view(), &[plane(&normal, 0.0)], None)
            .unwrap()
            .point();
    }
    // The planes move away: the point follows by the cap.
    let step = sqnm
        .step_constrained(x.view(), gradient(&x).view(), &[plane(&normal, 2.0)], None)
        .unwrap();
    assert_eq!(step.origin, array![x[0], x[1], 0.25]);
    let expected = array![-0.1 * x[0], -0.1 * 4.0 * x[1], 0.0];
    assert!(error(&step.step, &expected) < 1e-15);
}

#[test]
fn reset_gives_a_new_optimizer() {
    let mut used = Slope::new();
    for _ in 0..5 {
        used.step(0.0);
    }
    used.sqnm.reset();
    used.x = Slope::new().x;
    let mut fresh = Slope::new();
    for rise in [0.0, 1e3, 0.0] {
        assert_eq!(used.step(rise).0, fresh.step(rise).0);
    }
}

#[test]
fn a_refused_argument_leaves_the_state_as_it_was() {
    let mut slope = Slope::new();
    for _ in 0..5 {
        slope.step(0.0);
    }
    let mut untouched = slope.sqnm.clone();
    let (x, g) = (slope.x.clone(), slope.gradient.clone());
    let sqnm = &mut slope.sqnm;

    let short = array![1.0, 2.0];
    let nan = array![1.0, f64::NAN, 2.0];
    for (x, g) in [(&short, &g), (&x, &short)] {
        let result = sqnm.step(x.view(), 0.0, g.view());
        assert!(matches!(result, Err(Error::Dim { got: 2, dim: 3 })));
    }
    for (x, energy, g) in [(&nan, 0.0, &g), (&x, 0.0, &nan), (&x, f64::INFINITY, &g)] {
        let result = sqnm.step(x.view(), energy, g.view());
        assert!(matches!(result, Err(Error::Oracle { .. })));
    }

    let (a, b) = (array![1.0, 1.0, 0.0], array![0.0, 1.0, 1.0]);
    let inside = &a - &(&b * 3.0);
    let zero = Array1::zeros(3);
    type Constraint<'a> = (Vec<SqnmPlane<'a>>, Option<ArrayView1<'a, f64>>);
    let refused: [Constraint; 7] = [
        (vec![plane(&zero, 0.0)], None),
        (vec![plane(&nan, 0.0)], None),
        (vec![plane(&a, f64::NAN)], None),
        (vec![plane(&a, 0.0), plane(&a, 0.0)], None),
        (
            vec![plane(&a, 0.0), plane(&b, 0.0), plane(&inside, 0.0)],
            None,
        ),
        (vec![], Some(zero.view())),
        (vec![plane(&a, 0.0), plane(&b, 0.0)], Some(inside.view())),
    ];
    for (planes, normal) in &refused {
        let result = sqnm.step_constrained(x.view(), g.view(), planes, *normal);
        assert!(matches!(result, Err(Error::Sqnm { .. })), "{result:?}");
    }
    for (planes, normal) in [
        (vec![plane(&short, 0.0)], None),
        (vec![], Some(short.view())),
    ] {
        let result = sqnm.step_constrained(x.view(), g.view(), &planes, normal);
        assert!(matches!(result, Err(Error::Dim { got: 2, dim: 3 })));
    }

    let step = |sqnm: &mut Sqnm| sqnm.step(x.view(), g.dot(&x), g.view()).unwrap();
    assert_eq!(step(sqnm), step(&mut untouched));
}

#[test]
fn settings_without_a_meaning_are_refused() {
    let good = SqnmConfig::new(0.1);
    for bad in [
        SqnmConfig::new(0.0),
        SqnmConfig::new(-1.0),
        SqnmConfig::new(f64::NAN),
        SqnmConfig::new(f64::INFINITY),
        good.with_history(0),
        good.with_max_rise(-1e-3),
        good.with_max_rise(f64::NAN),
    ] {
        let refused = Sqnm::new(3, bad);
        assert!(matches!(refused, Err(Error::Sqnm { .. })), "{bad:?}");
    }
}

/// Thirteen Lennard-Jones atoms from a distorted icosahedron. The energy is
/// that of the Cambridge Cluster Database.
#[test]
fn a_cluster_relaxes_to_its_tabulated_energy() {
    let golden = 0.5 * (1.0 + 5.0_f64.sqrt());
    let edge = 2.0_f64.powf(1.0 / 6.0) / 2.0;
    let mut x = vec![0.0; 3];
    for axis in 0..3 {
        for (a, b) in [
            (1.0, golden),
            (1.0, -golden),
            (-1.0, golden),
            (-1.0, -golden),
        ] {
            let mut atom = [0.0; 3];
            atom[(axis + 1) % 3] = edge * a;
            atom[(axis + 2) % 3] = edge * b;
            x.extend(atom);
        }
    }
    let mut x: Array1<f64> = x.into();
    for (k, v) in x.iter_mut().enumerate() {
        *v += 0.1 * (1.7 * k as f64 + 0.4).sin();
    }
    let config = SqnmConfig::new(1e-3).with_max_move(0.1);
    let mut sqnm = Sqnm::new(x.len(), config).unwrap();
    for _ in 0..200 {
        let (energy, gradient) = lj_value_grad(x.view());
        if common::euclid(&gradient) < 1e-6 {
            assert!((energy + 44.326_801).abs() < 1e-6, "{energy}");
            return;
        }
        x = sqnm
            .step(x.view(), energy, gradient.view())
            .unwrap()
            .point();
    }
    panic!("the cluster did not relax");
}
