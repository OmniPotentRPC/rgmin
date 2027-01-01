//! The gradient decides whether an unstable direction of the Hessian is real.

use std::sync::atomic::{AtomicUsize, Ordering};

use eindir_core::{Bounds, DifferentiableObjective, Gradient, Objective};
use ndarray::{Array1, Array2, ArrayView1, array};
use rgmin::{
    Control, DistanceConstraints, HessianObjective, ManifoldKind, Method, NewtonKind, Report,
    Solver, StopReason, minimize_method_hess,
};

const METHODS: [Method; 3] = [
    Method::Dogleg,
    Method::newton(NewtonKind::Shifted),
    Method::newton(NewtonKind::Rfo),
];

fn control(gtol: f64) -> Control {
    Control::default()
        .with_gtol(gtol)
        .with_istep(0.2)
        .with_maxiter(2000)
}

type Value = Box<dyn Fn(&Array1<f64>) -> f64 + Send + Sync>;
type Slope = Box<dyn Fn(&Array1<f64>) -> Array1<f64> + Send + Sync>;

/// An objective whose Hessian can be wrong, with a count of its gradients.
struct Surface {
    bounds: Bounds<f64>,
    value: Value,
    slope: Slope,
    /// What is added to the finite-difference Hessian of the gradient.
    wrong: Array2<f64>,
    /// Size of the noise in the gradient.
    noise: f64,
    gradients: AtomicUsize,
}

impl Surface {
    fn new(
        n: usize,
        value: impl Fn(&Array1<f64>) -> f64 + Send + Sync + 'static,
        slope: impl Fn(&Array1<f64>) -> Array1<f64> + Send + Sync + 'static,
    ) -> Self {
        Self {
            bounds: Bounds::new(
                Array1::from_elem(n, f64::NEG_INFINITY),
                Array1::from_elem(n, f64::INFINITY),
                0.0,
            ),
            value: Box::new(value),
            slope: Box::new(slope),
            wrong: Array2::zeros((n, n)),
            noise: 0.0,
            gradients: AtomicUsize::new(0),
        }
    }

    fn with_noise(mut self, noise: f64) -> Self {
        self.noise = noise;
        self
    }

    fn with_wrong(mut self, wrong: Array2<f64>) -> Self {
        self.wrong = wrong;
        self
    }
}

impl Objective<f64> for Surface {
    fn dim(&self) -> usize {
        self.bounds.low.len()
    }
    fn bounds(&self) -> &Bounds<f64> {
        &self.bounds
    }
    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        (self.value)(&x.to_owned())
    }
}

impl Gradient<f64> for Surface {
    fn dim(&self) -> usize {
        self.bounds.low.len()
    }
    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        self.gradients.fetch_add(1, Ordering::Relaxed);
        let mut g = (self.slope)(&x.to_owned());
        // A fixed function of the point that changes sign within an ulp.
        let seed = x.iter().fold(7_u64, |h, v| {
            (h ^ v.to_bits())
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .rotate_left(29)
        });
        for (k, g) in g.iter_mut().enumerate() {
            *g += self.noise * wave(seed.wrapping_add(k as u64));
        }
        g
    }
}

impl DifferentiableObjective<f64> for Surface {
    fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        (self.eval(x), self.grad(x))
    }
}

impl HessianObjective for Surface {
    fn hessian(&self, x: ArrayView1<f64>) -> Array2<f64> {
        let (x, h, n) = (x.to_owned(), 1e-4, x.len());
        let mut hess = self.wrong.clone();
        for j in 0..n {
            let (mut a, mut b) = (x.clone(), x.clone());
            a[j] += h;
            b[j] -= h;
            let column = ((self.slope)(&a) - (self.slope)(&b)) / (2.0 * h);
            for i in 0..n {
                hess[(i, j)] += 0.5 * column[i];
                hess[(j, i)] += 0.5 * column[i];
            }
        }
        hess
    }
}

/// A number in `-1..1` for each `seed`.
fn wave(seed: u64) -> f64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
}

fn symmetric(n: usize, size: f64, seed: u64) -> Array2<f64> {
    Array2::from_shape_fn((n, n), |(i, j)| {
        size * wave(seed * 1000 + (i.min(j) * n + i.max(j)) as u64)
    })
}

/// Steps of one session until it stops, and the last report.
fn walk(
    solver: &mut Solver,
    obj: &impl HessianObjective,
    x: &mut Array1<f64>,
) -> rgmin::Result<Report> {
    let mut last = solver.step_hess(obj, x)?;
    for _ in 0..2000 {
        if last.stop_reason() != StopReason::Iterating {
            break;
        }
        last = solver.step_hess(obj, x)?;
    }
    Ok(last)
}

/// Both ways to run `method` from `start`.
fn both(method: &Method, obj: &Surface, control: &Control, start: &Array1<f64>) -> [Report; 2] {
    let one_shot = minimize_method_hess(
        obj,
        start.clone(),
        control,
        method.clone(),
        rgmin::LineSearch::default(),
    );
    let mut x = start.clone();
    let mut solver = Solver::new(method.clone(), control.clone(), start.len());
    let session = walk(&mut solver, obj, &mut x);
    [one_shot, session].map(|r| r.unwrap_or_else(|e| panic!("{method:?}: {e}")))
}

/// Springs between the atoms of `x`, and to `pin` when there is one.
fn springs(pin: Option<[f64; 3]>) -> (Value, Slope) {
    fn pairs(x: &Array1<f64>, pin: Option<[f64; 3]>) -> Vec<(usize, Option<usize>, [f64; 3])> {
        let atoms = x.len() / 3;
        let at = |a: usize| [x[3 * a], x[3 * a + 1], x[3 * a + 2]];
        let less = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let mut out = Vec::new();
        for i in 0..atoms {
            for j in i + 1..atoms {
                out.push((i, Some(j), less(at(i), at(j))));
            }
            if let Some(p) = pin {
                out.push((i, None, less(at(i), p)));
            }
        }
        out
    }
    let long = |d: [f64; 3]| d.iter().map(|c| c * c).sum::<f64>().sqrt();
    let value = move |x: &Array1<f64>| {
        let stretch = |d| long(d) - 1.0;
        pairs(x, pin)
            .iter()
            .map(|p| 20.0 * stretch(p.2).powi(2))
            .sum()
    };
    let slope = move |x: &Array1<f64>| {
        let mut g = Array1::zeros(x.len());
        for (i, j, d) in pairs(x, pin) {
            let f = 40.0 * (1.0 - 1.0 / long(d));
            for c in 0..3 {
                g[3 * i + c] += f * d[c];
                if let Some(j) = j {
                    g[3 * j + c] -= f * d[c];
                }
            }
        }
        g
    };
    (Box::new(value), Box::new(slope))
}

/// A free molecule, and one that is bound to an atom that the coordinates do
/// not name: turns and shifts have no energy, and the noise of the Hessian
/// makes half of them unstable.
#[test]
fn free_turns_and_shifts_are_no_saddles() {
    let triangle = array![0.02, 0.0, 0.0, 1.0, 0.03, 0.0, 0.5, 0.9, 0.0];
    let pair = array![1.0, 0.03, 0.0, 0.5, 0.9, 0.02];
    for (start, pin) in [(triangle, None), (pair, Some([0.0; 3]))] {
        let n = start.len();
        // An RFO step has no length along a free turn.
        for method in [Method::Dogleg, Method::newton(NewtonKind::Shifted)] {
            for gtol in [1e-2, 1e-3, 1e-4] {
                for seed in 0..10 {
                    let (value, slope) = springs(pin);
                    let obj = Surface::new(n, value, slope)
                        .with_noise(1e-6)
                        .with_wrong(symmetric(n, 5e-3, seed));
                    for report in both(&method, &obj, &control(gtol), &start) {
                        let what = format!("{method:?} {gtol} {seed}: {report:?}");
                        assert!(report.converged(), "{what}");
                        assert!(report.value < 1e-4, "{what}");
                    }
                }
            }
        }
    }
}

fn double_well(depth: f64, half: f64) -> Surface {
    let c = depth / (half * half);
    Surface::new(
        2,
        move |x| 0.5 * x[0] * x[0] - 0.5 * depth * x[1] * x[1] + 0.25 * c * x[1].powi(4),
        move |x| array![x[0], -depth * x[1] + c * x[1].powi(3)],
    )
}

/// The wells lie within a quarter of the long step, where the energy curves
/// up already.
#[test]
fn a_shallow_double_well_is_still_a_saddle() {
    for method in METHODS {
        for depth in [1.0, 1e-2, 1e-3] {
            let obj = double_well(depth, 0.05);
            let start = array![0.0, 0.0];
            for report in both(&method, &obj, &control(1e-7), &start) {
                assert!(report.converged(), "{method:?} {depth}: {report:?}");
                let y = report.coords[1].abs();
                assert!((y - 0.05).abs() < 1e-2, "{method:?} {depth}: {report:?}");
                assert_eq!(report.unresolved_curvature, None, "{method:?} {depth}");
            }
        }
    }
}

/// The slope inside the wells is smaller than the noise of the gradient.
#[test]
fn a_well_within_the_noise_is_converged_with_a_doubt() {
    for method in METHODS {
        let obj = double_well(1e-2, 1e-3).with_noise(1e-4);
        let start = array![0.0, 0.0];
        for report in both(&method, &obj, &control(1e-3), &start) {
            assert!(report.converged(), "{method:?}: {report:?}");
            let doubt = report.unresolved_curvature.expect("a doubt");
            assert!((doubt.hessian + 1e-2).abs() < 1e-4, "{method:?}: {doubt:?}");
            assert!(doubt.measured - doubt.error < 0.0, "{method:?}: {doubt:?}");
        }
    }
}

/// An atom on top of a hill of a fixed surface. Each of its moves is a pure
/// shift of the coordinates.
#[test]
fn an_adatom_on_a_hill_is_a_saddle() {
    for method in METHODS {
        for (height, gtol) in [(0.5, 1e-3), (0.01, 1e-4)] {
            let obj = Surface::new(
                3,
                move |x| height * (x[0].cos() + x[1].cos()) + 5.0 * (x[2] - 1.0).powi(2),
                move |x| {
                    array![
                        -height * x[0].sin(),
                        -height * x[1].sin(),
                        10.0 * (x[2] - 1.0)
                    ]
                },
            )
            .with_noise(1e-6)
            .with_wrong(symmetric(3, 1e-3, 3));
            for report in both(&method, &obj, &control(gtol), &array![0.0, 0.0, 1.0]) {
                let what = format!("{method:?} {height}: {report:?}");
                assert!(report.converged(), "{what}");
                assert!(report.value < -1.9 * height, "{what}");
            }
        }
    }
}

/// A stiff rod that stands across a weak field. A step along a straight line
/// stretches it, and that costs more than the field gives back.
#[test]
fn a_rod_across_a_field_is_a_saddle() {
    for method in METHODS {
        let (bond, pull) = springs(None);
        let obj = Surface::new(
            6,
            move |x| bond(x) - 0.001 * (x[4] - x[1]).powi(2),
            move |x| {
                let mut g = pull(x);
                let f = 0.002 * (x[4] - x[1]);
                g[1] += f;
                g[4] -= f;
                g
            },
        )
        .with_noise(2e-5);
        let mut x = array![-0.5, 0.0, 0.0, 0.5, 0.0, 0.0];
        let mut solver = Solver::new(method.clone(), control(1e-4), 6);
        let report = solver.step_hess(&obj, &mut x).expect("a step");
        assert!(!report.converged(), "{method:?}: {report:?}");
        assert!((x[4] - x[1]).abs() > 0.1, "{method:?}: {x}");
        if method == Method::Dogleg {
            let report = walk(&mut solver, &obj, &mut x).expect("a minimum");
            assert!((x[4] - x[1]).abs() > 0.99, "{report:?}");
        }
    }
}

/// The Hessian belongs to another potential: all its directions but one are
/// unstable. The run converges, and a step at the same point asks no more.
#[test]
fn a_hessian_of_another_potential_is_refuted_once() {
    let n = 9;
    for method in METHODS {
        let (value, slope) = springs(None);
        let mut wrong = Array2::from_diag(&Array1::from_elem(n, -400.0));
        wrong[(0, 0)] = 500.0;
        let obj = Surface::new(n, value, slope).with_wrong(wrong);
        let h = 3.0_f64.sqrt() / 2.0;
        let mut x = array![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, h, 0.0];
        let mut solver = Solver::new(method.clone(), control(1e-3), n);
        let first = solver.step_hess(&obj, &mut x).expect("a step");
        assert!(first.converged(), "{method:?}: {first:?}");
        let tested = obj.gradients.load(Ordering::Relaxed);
        assert!(tested <= 1 + 4 * n, "{method:?}: {tested} gradients");
        // A step evaluates the point it starts from.
        for step in 1..=5 {
            let again = solver.step_hess(&obj, &mut x).expect("a step");
            assert!(again.converged(), "{method:?}: {again:?}");
            let now = obj.gradients.load(Ordering::Relaxed);
            assert_eq!(now, tested + step, "{method:?}");
        }
    }
}

/// The lowest direction of the Hessian is wrong, and another one is real. Of
/// a large Hessian the run first looks at one direction only.
#[test]
fn a_wrong_direction_does_not_hide_a_real_one() {
    for n in [2, 200] {
        for method in METHODS {
            let mut wrong = Array2::eye(n);
            wrong[(0, 0)] = -9.0;
            wrong[(n - 1, n - 1)] = 0.0;
            let obj = Surface::new(
                n,
                move |x| 0.5 * x.dot(x) - x[n - 1].powi(2) + 0.25 * x[n - 1].powi(4),
                move |x| {
                    let mut g = x.clone();
                    g[n - 1] = x[n - 1].powi(3) - x[n - 1];
                    g
                },
            )
            .with_wrong(wrong);
            let mut x = Array1::zeros(n);
            let mut solver = Solver::new(method.clone(), control(1e-6), n);
            let report = solver.step_hess(&obj, &mut x).expect("a step");
            assert!(!report.converged(), "{method:?}: {report:?}");
            assert!(x[n - 1].abs() > 0.1, "{method:?}: {x}");
        }
    }
}

/// The curve of a move on the unit sphere bends, and that decides.
#[test]
fn a_wrong_hessian_on_a_sphere_is_refuted() {
    let spectrum = array![1.0, 2.0, 3.0];
    let value = spectrum.clone();
    let obj = Surface::new(
        3,
        move |x| 0.5 * x.dot(&(&value * x)),
        move |x| &spectrum * x,
    )
    .with_wrong(Array2::from_diag(&array![0.0, -5.0, -5.0]));
    for method in [Method::Dogleg, Method::newton(NewtonKind::Shifted)] {
        for (axis, minimum) in [(0, true), (1, false)] {
            let mut x = Array1::zeros(3);
            x[axis] = 1.0;
            let mut solver = Solver::new(method.clone(), control(1e-6), 3);
            solver.set_manifold(ManifoldKind::Sphere);
            let report = solver.step_hess(&obj, &mut x).expect("a step");
            assert_eq!(report.converged(), minimum, "{method:?}: {report:?}");
            assert_eq!(report.unresolved_curvature, None, "{method:?}");
        }
    }
}

/// A molecule with one fixed distance turns and shifts freely too.
#[test]
fn a_noisy_hessian_on_a_constraint_set_is_refuted() {
    let h = 3.0_f64.sqrt() / 2.0;
    let start = array![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, h, 0.0];
    for method in [Method::Dogleg, Method::newton(NewtonKind::Shifted)] {
        for seed in 0..10 {
            let (value, slope) = springs(None);
            let obj = Surface::new(9, value, slope)
                .with_noise(1e-6)
                .with_wrong(symmetric(9, 5e-3, seed));
            let set = DistanceConstraints::at(vec![(0, 1)], start.view()).expect("one pair");
            let mut solver = Solver::new(method.clone(), control(1e-4), 9);
            solver.set_distance_constraints(set).expect("the set fits");
            let mut x = start.clone();
            let report = walk(&mut solver, &obj, &mut x);
            let report = report.unwrap_or_else(|e| panic!("{method:?} {seed}: {e}"));
            assert!(report.converged(), "{method:?} {seed}: {report:?}");
        }
    }
}
