//! Secant line step for session nonlinear CG.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

use ndarray::{Array1, ArrayView1, array};
use rgmin::{Accept, Conjugacy, ConjugacyContext, Control, ManifoldKind, Method, Oracle, Solver};

const DIAG: [f64; 4] = [1.0, 2.0, 3.0, 4.0];

fn quadratic(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let g = Array1::from_iter(x.iter().zip(DIAG).map(|(v, d)| d * v));
    (0.5 * x.dot(&g), g)
}

fn rosenbrock(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let n = x.len();
    let mut value = 0.0;
    let mut grad = Array1::zeros(n);
    for i in 0..n - 1 {
        let gap = 1.0 - x[i];
        let curve = x[i + 1] - x[i] * x[i];
        value += gap * gap + 100.0 * curve * curve;
        grad[i] += -2.0 * gap - 400.0 * x[i] * curve;
        grad[i + 1] += 200.0 * curve;
    }
    (value, grad)
}

fn control() -> Control {
    Control::default()
        .with_maxiter(50)
        .with_gtol(1e-9)
        .with_istep(0.2)
}

fn counted(calls: &Arc<AtomicUsize>) -> impl Fn(ArrayView1<f64>) -> (f64, Array1<f64>) {
    let seen = Arc::clone(calls);
    move |x| {
        seen.fetch_add(1, Ordering::Relaxed);
        quadratic(x)
    }
}

fn clear_caps(solver: &mut Solver) {
    solver.set_atom_maxmove(0.0);
    solver.set_maxmove(-1.0);
}

fn cosine(a: &Array1<f64>, b: &Array1<f64>) -> f64 {
    a.dot(b) / (a.dot(a) * b.dot(b)).sqrt()
}

fn diag_grad(x: ArrayView1<f64>, diag: &[f64]) -> Array1<f64> {
    Array1::from_iter(x.iter().zip(diag).map(|(v, d)| d * v))
}

/// Exact step along `-g` for `f = 0.5 x diag x`.
fn newton_along_steepest(x: &Array1<f64>, diag: &[f64]) -> Array1<f64> {
    let g = diag_grad(x.view(), diag);
    let ag = Array1::from_iter(g.iter().zip(diag).map(|(v, d)| d * v));
    x - &(g.dot(&g) / g.dot(&ag) * &g)
}

#[test]
fn the_secant_step_is_linear_cg_on_a_quadratic() {
    let calls = Arc::new(AtomicUsize::new(0));
    let obj = Oracle::unbounded(4, counted(&calls));
    let mut solver = Solver::new(Method::polak_ribiere(), control(), 4);
    clear_caps(&mut solver);
    assert!(solver.set_cg_probe(0.01));
    let mut x = array![1.0, -1.0, 0.5, 2.0];
    let mut steps = 0;
    loop {
        steps += 1;
        if solver.step(&obj, &mut x).unwrap().grad_norm < 1e-9 {
            break;
        }
        assert!(steps < 5, "no finite termination: x={x}");
    }
    assert!(steps <= 4, "four distinct eigenvalues took {steps} steps");
    assert!(x.iter().all(|v| v.abs() < 1e-9), "x={x}");
    assert_eq!(calls.load(Ordering::Relaxed), 2 * steps + 1);
}

#[test]
fn a_zero_probe_length_keeps_the_line_search() {
    let mut runs = Vec::new();
    for clear in [false, true] {
        let calls = Arc::new(AtomicUsize::new(0));
        let obj = Oracle::unbounded(4, counted(&calls));
        let mut solver = Solver::new(Method::polak_ribiere(), control(), 4);
        if clear {
            assert!(solver.set_cg_probe(0.01));
            assert!(solver.set_cg_probe(0.0));
        }
        let mut x = array![1.0, -1.0, 0.5, 2.0];
        for _ in 0..3 {
            solver.step(&obj, &mut x).unwrap();
        }
        runs.push((x, calls.load(Ordering::Relaxed)));
    }
    assert_eq!(runs[0], runs[1]);
}

#[test]
fn a_negative_or_non_finite_probe_length_is_rejected() {
    for length in [-0.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut runs = Vec::new();
        for reject in [false, true] {
            let calls = Arc::new(AtomicUsize::new(0));
            let obj = Oracle::unbounded(4, counted(&calls));
            let mut solver = Solver::new(Method::polak_ribiere(), control(), 4);
            assert!(solver.set_cg_probe(0.01));
            if reject {
                assert!(!solver.set_cg_probe(length), "{length}");
            }
            let mut x = array![1.0, -1.0, 0.5, 2.0];
            for _ in 0..3 {
                solver.step(&obj, &mut x).unwrap();
            }
            runs.push((x, calls.load(Ordering::Relaxed)));
        }
        assert_eq!(runs[0], runs[1], "length {length} cleared the probe");
    }
}

fn well(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let r2 = x.dot(&x);
    (-0.5 * r2 + 0.25 * r2 * r2, x.mapv(|v| v * (r2 - 1.0)))
}

fn one_well_step(probe: bool) -> (Array1<f64>, usize) {
    let calls = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&calls);
    let obj = Oracle::unbounded(3, move |x: ArrayView1<f64>| {
        seen.fetch_add(1, Ordering::Relaxed);
        well(x)
    });
    let mut solver = Solver::new(Method::polak_ribiere(), control(), 3);
    // Not the default 0.2, so a landing at 0.25 is this cap.
    solver.set_atom_maxmove(0.15);
    if probe {
        assert!(solver.set_cg_probe(0.01));
    }
    let mut x = array![0.1, 0.0, 0.0];
    solver.step(&obj, &mut x).unwrap();
    (x, calls.load(Ordering::Relaxed))
}

#[test]
fn negative_curvature_takes_the_atom_cap() {
    let (probed, probed_calls) = one_well_step(true);
    let (_plain, plain_calls) = one_well_step(false);
    assert!((probed[0] - 0.25).abs() < 1e-12, "x={probed}");
    assert!((probed[0] - 0.3).abs() > 1e-3, "landed on the default cap");
    assert_eq!((probed[1], probed[2]), (0.0, 0.0));
    assert_ne!(
        probed_calls, plain_calls,
        "the atom-cap point is also where the line search stops"
    );
}

#[test]
fn an_uphill_direction_restarts_from_steepest_descent() {
    let obj = Oracle::unbounded(4, quadratic);
    let mut solver = Solver::new(Method::polak_ribiere(), control(), 4);
    clear_caps(&mut solver);
    assert!(solver.set_cg_probe(0.01));
    let mut x = array![1.0, -1.0, 0.5, 2.0];
    solver.step(&obj, &mut x).unwrap();
    // g(-x) = -g(x) on this diagonal quadratic, so the retained
    // direction points uphill at the reflected point.
    x.mapv_inplace(|v| -v);
    let start = x.clone();
    let (_, g) = quadratic(start.view());
    let ag = Array1::from_iter(g.iter().zip(DIAG).map(|(v, d)| d * v));
    let expected = &start - &(g.dot(&g) / g.dot(&ag) * &g);
    solver.step(&obj, &mut x).unwrap();
    let err = (&x - &expected).mapv(f64::abs).sum();
    assert!(err < 1e-10, "x={x} expected={expected}");
}

#[test]
fn the_probe_direction_does_not_depend_on_istep() {
    // Fletcher-Reeves does not read the previous direction, so a
    // direction stored as `-istep * g` splits the two runs and the
    // probe of the second step. Hager-Zhang absorbs that scale, and
    // comparing its positions cannot see an unscaled direction.
    let start = array![1.0, -1.0, 0.5, 2.0];
    let mut runs = Vec::new();
    let mut second_probe = None;
    let mut at_second = None;
    for istep in [0.2, 1.0] {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        let obj = Oracle::unbounded(4, move |point: ArrayView1<f64>| {
            log.lock().unwrap().push(point.to_owned());
            quadratic(point)
        });
        let control = control().with_istep(istep);
        let mut solver = Solver::new(Method::from_name("fletcher_reeves").unwrap(), control, 4);
        clear_caps(&mut solver);
        assert!(solver.set_cg_probe(0.01));
        let mut x = start.clone();
        solver.step(&obj, &mut x).unwrap();
        seen.lock().unwrap().clear();
        let arrived = x.clone();
        solver.step(&obj, &mut x).unwrap();
        if istep == 0.2 {
            let calls = seen.lock().unwrap();
            assert!(!calls.is_empty(), "the second step did not probe");
            second_probe = Some(calls[0].clone());
            at_second = Some(arrived);
        }
        solver.step(&obj, &mut x).unwrap();
        runs.push(x);
    }
    assert_eq!(runs[0], runs[1]);
    let x1 = at_second.unwrap();
    let g0 = diag_grad(start.view(), &DIAG);
    let g1 = diag_grad(x1.view(), &DIAG);
    let d0 = -&g0;
    let beta = Conjugacy::FletcherReeves.beta(&ConjugacyContext {
        current_gradient: g1.view(),
        previous_gradient: g0.view(),
        previous_direction: d0.view(),
    });
    let unscaled = &(-&g1) + &(beta * &d0);
    let scaled = &(-&g1) + &(beta * 0.2 * &d0);
    let probe = &second_probe.unwrap() - &x1;
    let cos_unscaled = cosine(&probe, &unscaled);
    let cos_scaled = cosine(&probe, &scaled);
    assert!(
        (cos_unscaled - 1.0).abs() < 1e-8,
        "probe cosine {cos_unscaled} with the unscaled direction"
    );
    assert!(
        cos_scaled < 0.999,
        "istep-scaled direction is the same ray, cosine {cos_scaled}"
    );
}

#[test]
fn a_refused_trial_restarts_from_steepest_descent() {
    let session = || {
        let mut solver = Solver::new(Method::polak_ribiere(), control(), 4);
        clear_caps(&mut solver);
        assert!(solver.set_cg_probe(0.01));
        solver.set_accept(Accept::Energy);
        solver
    };
    let mut x1 = array![1.0, -1.0, 0.5, 2.0];
    session()
        .step(&Oracle::unbounded(4, quadratic), &mut x1)
        .unwrap();
    // A deep value at the first iterate makes every later trial a rise.
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let pit = x1.clone();
    let obj = Oracle::unbounded(4, move |x: ArrayView1<f64>| {
        log.lock().unwrap().push(x.to_owned());
        let (f, g) = quadratic(x);
        (if x == pit { f - 10.0 } else { f }, g)
    });
    let mut solver = session();
    let mut x = array![1.0, -1.0, 0.5, 2.0];
    solver.step(&obj, &mut x).unwrap();
    assert_eq!(x, x1);
    solver.step(&obj, &mut x).unwrap();
    assert_eq!(x, x1, "the second step is refused");
    let before = seen.lock().unwrap().len();
    solver.step(&obj, &mut x).unwrap();
    let probe = &seen.lock().unwrap()[before] - &x1;
    let (_, g) = quadratic(x1.view());
    let cos = -probe.dot(&g) / (probe.dot(&probe) * g.dot(&g)).sqrt();
    assert!(
        (cos - 1.0).abs() < 1e-12,
        "probe {probe} is not along -g {g}"
    );
}

fn rosenbrock_run(probe: bool) -> (Array1<f64>, usize, usize) {
    let calls = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&calls);
    let obj = Oracle::unbounded(2, move |x: ArrayView1<f64>| {
        seen.fetch_add(1, Ordering::Relaxed);
        rosenbrock(x)
    });
    let control = Control::default()
        .with_maxiter(10_000)
        .with_gtol(1e-6)
        .with_istep(0.2);
    let mut solver = Solver::new(Method::from_name("hager_zhang").unwrap(), control, 2);
    clear_caps(&mut solver);
    if probe {
        assert!(solver.set_cg_probe(0.01));
    }
    solver.set_accept(Accept::Energy);
    let mut x = array![-1.2, 1.0];
    for step in 1..=500 {
        let report = solver.step(&obj, &mut x).unwrap();
        if report.grad_norm < 1e-6 {
            return (x, step, calls.load(Ordering::Relaxed));
        }
    }
    panic!("stalled at x={x}");
}

#[test]
fn hager_zhang_with_the_probe_does_not_freeze_on_rosenbrock() {
    let (x, steps, calls) = rosenbrock_run(true);
    let (_plain, plain_steps, plain_calls) = rosenbrock_run(false);
    assert!(
        (&x - &array![1.0, 1.0]).mapv(f64::abs).sum() < 1e-5,
        "x={x}"
    );
    assert!(
        steps != plain_steps || calls != plain_calls,
        "unset probe matches the probed run: steps {steps} calls {calls}"
    );
}

#[test]
fn an_accepted_steepest_fallback_restarts_at_the_new_gradient() {
    const DIAG2: [f64; 2] = [1.0, 4.0];
    let quad = |x: ArrayView1<f64>| {
        let g = diag_grad(x, &DIAG2);
        (0.5 * x.dot(&g), g)
    };
    let start = array![1.0, -0.7];
    let g0 = diag_grad(start.view(), &DIAG2);
    let d0 = -&g0;
    let mut solver = Solver::new(Method::from_name("hager_zhang").unwrap(), control(), 2);
    clear_caps(&mut solver);
    assert!(solver.set_cg_probe(0.01));
    solver.set_accept(Accept::Energy);
    let mut x = start.clone();
    solver.step(&Oracle::unbounded(2, quad), &mut x).unwrap();
    let g1 = diag_grad(x.view(), &DIAG2);
    let beta1 = Conjugacy::HagerZhang.beta(&ConjugacyContext {
        current_gradient: g1.view(),
        previous_gradient: g0.view(),
        previous_direction: d0.view(),
    });
    let d1 = &(-&g1) + &(beta1 * &d0);
    assert!(
        g1.dot(&d1) < 0.0,
        "the conjugate direction was replaced before the fallback"
    );
    let g_new = array![0.0, 1.0];
    let beta_bug = Conjugacy::HagerZhang.beta(&ConjugacyContext {
        current_gradient: g_new.view(),
        previous_gradient: g1.view(),
        previous_direction: d1.view(),
    });
    let steep = -&g_new;
    let buggy = &steep + &(beta_bug * &d1);
    let bug_cos = cosine(&buggy, &steep);
    assert!(
        bug_cos < 0.999,
        "refused-direction update coincides with steepest: {bug_cos}"
    );
    let anchor = x.clone();
    let (f_anchor, _) = quad(anchor.view());
    let fallback = &anchor - &(0.1 * &g1);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let mark = fallback.clone();
    let g_keep = g1.clone();
    let obj = Oracle::unbounded(2, move |point: ArrayView1<f64>| {
        log.lock().unwrap().push(point.to_owned());
        let miss: f64 = point
            .iter()
            .zip(mark.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        if miss < 1e-8 {
            (f_anchor - 1.0, g_new.clone())
        } else {
            (f_anchor + 1.0, g_keep.clone())
        }
    });
    solver.step(&obj, &mut x).unwrap();
    let landed = (&x - &fallback).mapv(f64::abs).sum();
    assert!(landed < 1e-8, "x={x} fallback={fallback}");
    seen.lock().unwrap().clear();
    let at = x.clone();
    solver.step(&obj, &mut x).unwrap();
    let calls = seen.lock().unwrap();
    assert!(!calls.is_empty(), "the next step did not probe");
    let probe = &calls[0] - &at;
    let plen = probe.dot(&probe).sqrt();
    assert!((plen - 0.01).abs() < 1e-8, "length {plen} is not the probe");
    let cos = cosine(&probe, &steep);
    assert!(
        (cos - 1.0).abs() < 1e-8,
        "probe {probe} cosine {cos} with -g; refused update cosine {bug_cos}"
    );
}

#[test]
fn an_uphill_replacement_restarts_from_the_gradient_at_the_new_point() {
    let start = array![1.0, -1.0, 0.5, 2.0];
    let g0 = diag_grad(start.view(), &DIAG);
    let d0 = -&g0;
    let mut solver = Solver::new(Method::polak_ribiere(), control(), 4);
    clear_caps(&mut solver);
    assert!(solver.set_cg_probe(0.01));
    let mut x = start.clone();
    solver
        .step(&Oracle::unbounded(4, quadratic), &mut x)
        .unwrap();
    let g1 = diag_grad(x.view(), &DIAG);
    let beta1 = Conjugacy::PolakRibiere.beta(&ConjugacyContext {
        current_gradient: g1.view(),
        previous_gradient: g0.view(),
        previous_direction: d0.view(),
    });
    let d1 = &(-&g1) + &(beta1 * &d0);
    // The retained direction is parallel to the gradient here, so it is
    // uphill, and that gradient is not the one stored from the previous
    // point. Reflecting x makes those two steepest directions the same
    // vector, which cannot tell a restarted step from the old coefficient.
    let moved = Array1::from_iter(d1.iter().zip(DIAG).map(|(v, a)| v / a));
    let g_moved = diag_grad(moved.view(), &DIAG);
    assert!(
        g_moved.dot(&d1) > 0.0,
        "direction is downhill at the new point"
    );
    x.assign(&moved);
    let expected = newton_along_steepest(&x, &DIAG);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let obj = Oracle::unbounded(4, move |point: ArrayView1<f64>| {
        log.lock().unwrap().push(point.to_owned());
        quadratic(point)
    });
    solver.step(&obj, &mut x).unwrap();
    let err = (&x - &expected).mapv(f64::abs).sum();
    assert!(err < 1e-8, "x={x} expected={expected}");
    let g_arrival = diag_grad(x.view(), &DIAG);
    let steep = -&g_arrival;
    // The coefficient the refused direction would have produced, and the
    // one from the gradient at the restart point. Neither is steepest.
    let beta_premove = Conjugacy::PolakRibiere.beta(&ConjugacyContext {
        current_gradient: g_arrival.view(),
        previous_gradient: g1.view(),
        previous_direction: d1.view(),
    });
    let d_restart = -&g_moved;
    let beta_local = Conjugacy::PolakRibiere.beta(&ConjugacyContext {
        current_gradient: g_arrival.view(),
        previous_gradient: g_moved.view(),
        previous_direction: d_restart.view(),
    });
    let from_premove = &steep + &(beta_premove * &d1);
    let from_local = &steep + &(beta_local * &d_restart);
    assert!(
        cosine(&from_premove, &steep) < 0.999,
        "pre-move coefficient coincides with steepest"
    );
    assert!(
        cosine(&from_local, &steep) < 0.999,
        "coefficient at the restart point coincides with steepest"
    );
    seen.lock().unwrap().clear();
    let at = x.clone();
    solver.step(&obj, &mut x).unwrap();
    let calls = seen.lock().unwrap();
    assert!(!calls.is_empty(), "the next step did not probe");
    let probe = &calls[0] - &at;
    let plen = probe.dot(&probe).sqrt();
    assert!((plen - 0.01).abs() < 1e-8, "length {plen} is not the probe");
    let cos = cosine(&probe, &steep);
    assert!(
        (cos - 1.0).abs() < 1e-8,
        "probe {probe} cosine {cos} with -g"
    );
}

#[test]
fn the_sphere_probe_takes_the_finite_difference_newton_length() {
    use rgmin::{Manifold, ManifoldKind};
    let kind = ManifoldKind::Sphere;
    let start = array![0.6, -0.8];
    let grad = array![0.0, 1.0];
    let rgrad = kind.egrad2rgrad(&start, &grad);
    let norm = kind.norm(&start, &rgrad);
    let unit = -&rgrad / norm;
    let probe = 0.01;
    let phi = |t: f64| kind.retract(&start, &(&unit * t))[1];
    // Derivatives of the pullback, not a value second difference. A
    // window of 8e-3 around that second difference also fits the slope
    // that pairs the probe gradient with the unit direction.
    let h = 1e-6;
    let slope_at = |t: f64| (phi(t + h) - phi(t - h)) / (2.0 * h);
    let slope0 = -slope_at(0.0);
    let newton = slope0 / ((slope0 + slope_at(probe)) / probe);
    let expected = kind.retract(&start, &(&unit * newton));
    let probed_at = kind.retract(&start, &(&unit * probe));
    let probed = kind.egrad2rgrad(&probed_at, &grad);
    let speed_unit = kind.inner(&probed_at, &probed, &unit);
    let newton_unit = slope0 / ((slope0 + speed_unit) / probe);
    let old = kind.retract(&start, &(&unit * newton_unit));
    let old_gap = (&old - &expected).mapv(|v| v * v).sum().sqrt();
    assert!(
        old_gap > 1e-3,
        "unit slope is not separated from the retraction velocity, gap {old_gap}"
    );
    // istep is 1 and both caps are clear, so a discarded curvature
    // steps by the direction norm.
    let fallback = kind.retract(&start, &(&unit * norm));
    let obj = Oracle::unbounded(2, |x: ArrayView1<f64>| (x[1], array![0.0, 1.0]));
    let mut solver = Solver::new(Method::polak_ribiere(), control().with_istep(1.0), 2);
    solver.set_manifold(kind.clone());
    clear_caps(&mut solver);
    assert!(solver.set_cg_probe(probe));
    let mut x = start;
    solver.step(&obj, &mut x).unwrap();
    let err = (&x - &expected).mapv(|v| v * v).sum().sqrt();
    let fell = (&x - &fallback).mapv(|v| v * v).sum().sqrt();
    assert!(
        err < 1e-4,
        "x={x} retraction-velocity point={expected} err={err}"
    );
    assert!(fell > 5e-2, "took the direction-norm fallback x={x}");
    assert!(
        (x.dot(&x).sqrt() - 1.0).abs() < 1e-12,
        "left the sphere {x}"
    );
}

/// `f = (ln y)^2` on the positive orthant. The retraction is
/// `y exp(t u / y)`, so along the steepest direction the pullback is
/// quadratic in the retraction parameter and one Newton step lands on 1.
#[test]
fn positive_secant_matches_the_retraction_newton_point() {
    let kind = ManifoldKind::Positive { n: 1 };
    let start = array![2.0];
    let obj = Oracle::unbounded(1, |x: ArrayView1<f64>| {
        let y = x[0];
        let ln = y.ln();
        (ln * ln, array![2.0 * ln / y])
    });
    let mut solver = Solver::new(Method::polak_ribiere(), control().with_istep(1.0), 1);
    solver.set_manifold(kind);
    clear_caps(&mut solver);
    assert!(solver.set_cg_probe(1e-4));
    let mut x = start;
    solver.step(&obj, &mut x).unwrap();
    assert!(
        (x[0] - 1.0).abs() < 1e-6,
        "positive retraction Newton landed at {x}"
    );
}

/// One-by-one SPD, second-order retraction
/// `y = a + t u + t^2 u^2 / (2 a)`. With `u = -1` the inverse
/// `t(y) = a - sqrt(2 a y - a^2)` makes `f = (t - t*)^2 / 2` quadratic
/// in the retraction parameter, so the Newton step is `t*`.
#[test]
fn spd_secant_matches_the_retraction_newton_point() {
    let a = 2.0;
    let t_star = 0.4;
    let kind = ManifoldKind::Spd;
    let obj = Oracle::unbounded(1, move |x: ArrayView1<f64>| {
        let y = x[0];
        let disc = (2.0 * a * y - a * a).max(0.0).sqrt();
        let t = a - disc;
        let dt_dy = if disc > 0.0 { -a / disc } else { 0.0 };
        let f = 0.5 * (t - t_star) * (t - t_star);
        (f, array![(t - t_star) * dt_dy])
    });
    let mut solver = Solver::new(Method::polak_ribiere(), control().with_istep(1.0), 1);
    solver.set_manifold(kind);
    clear_caps(&mut solver);
    assert!(solver.set_cg_probe(1e-4));
    let mut x = array![a];
    solver.step(&obj, &mut x).unwrap();
    let expect = a - t_star + 0.5 * t_star * t_star / a;
    assert!(
        (x[0] - expect).abs() < 1e-6,
        "spd retraction Newton landed at {x}, want {expect}"
    );
}

#[test]
fn other_methods_ignore_the_probe() {
    let obj = Oracle::unbounded(4, quadratic);
    let mut plain = Solver::new(Method::Steepest, control(), 4);
    let mut probed = Solver::new(Method::Steepest, control(), 4);
    assert!(probed.set_cg_probe(0.01));
    let mut a = array![1.0, -1.0, 0.5, 2.0];
    let mut b = a.clone();
    plain.step(&obj, &mut a).unwrap();
    probed.step(&obj, &mut b).unwrap();
    assert_eq!(a, b);
}

/// `f = x^2 / 2` at `x = 1`. The Newton length is 1. The default
/// per-atom cap of 0.2 leaves 0.8. Clearing both caps leaves 0.
#[test]
fn positive_curvature_is_still_clipped_by_the_atom_cap() {
    let quad = |x: ArrayView1<f64>| (0.5 * x[0] * x[0], array![x[0]]);
    let mut capped = Solver::new(Method::polak_ribiere(), control().with_istep(1.0), 1);
    assert!(capped.set_cg_probe(1e-6));
    let mut x = array![1.0];
    capped.step(&Oracle::unbounded(1, quad), &mut x).unwrap();
    assert!((x[0] - 0.8).abs() < 1e-12, "default cap left {x}");
    let mut open = Solver::new(Method::polak_ribiere(), control().with_istep(1.0), 1);
    clear_caps(&mut open);
    assert!(open.set_cg_probe(1e-6));
    let mut y = array![1.0];
    open.step(&Oracle::unbounded(1, quad), &mut y).unwrap();
    assert!(y[0].abs() < 1e-8, "cleared caps left {y}");
}

fn well_with(atom: f64, maxmove: f64, istep: f64) -> Array1<f64> {
    let mut solver = Solver::new(Method::polak_ribiere(), control().with_istep(istep), 3);
    // A negative Euclidean cap clears a per-atom cap requested before it.
    solver.set_maxmove(maxmove);
    solver.set_atom_maxmove(atom);
    assert!(solver.set_cg_probe(0.01));
    let mut x = array![0.1, 0.0, 0.0];
    solver.step(&Oracle::unbounded(3, well), &mut x).unwrap();
    x
}

#[test]
fn negative_curvature_walks_the_fallback_ladder() {
    let g = well(array![0.1, 0.0, 0.0].view()).1;
    // Per-atom cap, not the default 0.2.
    let atom = well_with(0.15, -1.0, 1.0);
    assert!((atom[0] - 0.25).abs() < 1e-12, "atom cap left {atom}");
    // No per-atom cap: the Euclidean cap is the coefficient.
    let euclid = well_with(0.0, 0.12, 1.0);
    assert!(
        (euclid[0] - 0.22).abs() < 1e-12,
        "euclidean cap left {euclid}"
    );
    // Neither cap: istep times the Euclidean length of the direction.
    // The direction is -g, so the displacement is -istep * g.
    let scaled = well_with(0.0, -1.0, 2.0);
    let expect_scaled = 0.1 - 2.0 * g[0];
    assert!(
        (scaled[0] - expect_scaled).abs() < 1e-12,
        "istep length left {scaled}, want {expect_scaled}"
    );
    // A non-positive istep leaves the direction norm.
    let bare = well_with(0.0, -1.0, 0.0);
    let expect_bare = 0.1 - g[0];
    assert!(
        (bare[0] - expect_bare).abs() < 1e-12,
        "direction norm left {bare}, want {expect_bare}"
    );
    assert!(
        (scaled[0] - bare[0]).abs() > 1e-3,
        "istep and the direction norm landed together"
    );
}

/// `f = (ln x)^2 / 2` at `x = e`. The metric Newton step lands on 1.
/// An ambient slope, or a metric slope that does not follow the
/// retraction, lands on `sqrt(e)` and stays there as the probe shrinks.
#[test]
fn positive_metric_newton_lands_on_one_not_sqrt_e() {
    let obj = Oracle::unbounded(1, |x: ArrayView1<f64>| {
        let y = x[0];
        let ln = y.ln();
        (0.5 * ln * ln, array![ln / y])
    });
    for probe in [1.0e-4, 1.0e-6] {
        let mut solver = Solver::new(Method::polak_ribiere(), control().with_istep(1.0), 1);
        solver.set_manifold(ManifoldKind::Positive { n: 1 });
        clear_caps(&mut solver);
        assert!(solver.set_cg_probe(probe));
        let mut x = array![std::f64::consts::E];
        solver.step(&obj, &mut x).unwrap();
        let err = (x[0] - 1.0).abs();
        assert!(
            err < 1.0e-4,
            "probe {probe} landed at {x}, err {err}; sqrt(e) is {}",
            std::f64::consts::E.sqrt()
        );
        assert!(
            (x[0] - std::f64::consts::E.sqrt()).abs() > 0.5,
            "probe {probe} stayed at sqrt(e): {x}"
        );
    }
}

fn ellipsoid(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let weights = [1.0, 4.0, 9.0];
    let g = Array1::from_iter(x.iter().zip(weights).map(|(v, a)| a * v));
    (0.5 * x.dot(&g), g)
}

/// Derivative secant of `f` along the tangent of `dir`, at `probe`.
fn sphere_pullback_newton(
    kind: &ManifoldKind,
    x: &Array1<f64>,
    dir: &Array1<f64>,
    probe: f64,
) -> Array1<f64> {
    use rgmin::Manifold;
    let tangent = kind.to_tangent(x, dir);
    let norm = kind.norm(x, &tangent);
    let unit = &tangent / norm;
    let phi = |t: f64| ellipsoid(kind.retract(x, &(&unit * t)).view()).0;
    let eps = 1.0e-6;
    let slope = |t: f64| (phi(t + eps) - phi(t - eps)) / (2.0 * eps);
    let slope0 = slope(0.0);
    let curvature = (slope(probe) - slope0) / probe;
    let newton = -slope0 / curvature;
    kind.retract(x, &(&unit * newton))
}

#[test]
fn the_sphere_keeps_a_tangent_riemannian_direction() {
    use rgmin::Manifold;
    let kind = ManifoldKind::Sphere;
    let start = array![0.3, 0.4, 0.75_f64.sqrt()];
    assert!((start.dot(&start) - 1.0).abs() < 1e-14, "start {start}");
    let probe = 0.01;
    let g0 = kind.egrad2rgrad(&start, &ellipsoid(start.view()).1);
    let d0 = -&g0;
    // The pullback along -grad has negative curvature here, so the first
    // step is the cleared-cap fallback: one metric length of that direction.
    let mut solver = Solver::new(Method::polak_ribiere(), control().with_istep(1.0), 3);
    solver.set_manifold(kind.clone());
    clear_caps(&mut solver);
    assert!(solver.set_cg_probe(probe));
    let mut x = start.clone();
    solver
        .step(&Oracle::unbounded(3, ellipsoid), &mut x)
        .unwrap();
    let fallback = kind.retract(&start, &d0);
    let err1 = (&x - &fallback).mapv(|v| v * v).sum().sqrt();
    assert!(
        err1 < 1e-8,
        "first step x={x} fallback={fallback} err={err1}"
    );
    assert!((x.dot(&x) - 1.0).abs() < 1e-12, "left the sphere {x}");

    let g1 = kind.egrad2rgrad(&x, &ellipsoid(x.view()).1);
    let beta = Conjugacy::PolakRibiere.beta_metric(
        &ConjugacyContext {
            current_gradient: g1.view(),
            previous_gradient: g0.view(),
            previous_direction: d0.view(),
        },
        g1.view(),
        g0.view(),
    );
    let d1 = &(-&g1) + &(beta * &d0);
    // d0 was tangent at the start, so it is not tangent here until projected.
    let carried = d1.dot(&x).abs() / d1.dot(&d1).sqrt();
    assert!(
        carried > 0.5,
        "unprojected conjugate direction was already tangent, fraction {carried}"
    );
    let g1_amb = ellipsoid(x.view()).1;
    let beta_amb = Conjugacy::PolakRibiere.beta_metric(
        &ConjugacyContext {
            current_gradient: g1_amb.view(),
            previous_gradient: g0.view(),
            previous_direction: d0.view(),
        },
        g1_amb.view(),
        g0.view(),
    );
    let d_amb = &(-&g1_amb) + &(beta_amb * &d0);
    let amb_normal = d_amb.dot(&x).abs() / d_amb.dot(&d_amb).sqrt();
    assert!(
        amb_normal > 0.5,
        "ambient direction was already tangent, fraction {amb_normal}"
    );

    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let at = x.clone();
    let obj = Oracle::unbounded(3, move |point: ArrayView1<f64>| {
        log.lock().unwrap().push(point.to_owned());
        ellipsoid(point)
    });
    let want2 = sphere_pullback_newton(&kind, &at, &d1, probe);
    let tangent = kind.to_tangent(&at, &d1);
    let unit = &tangent / kind.norm(&at, &tangent);
    let expected_probe = kind.retract(&at, &(probe * &unit));
    let amb_tangent = kind.to_tangent(&at, &d_amb);
    let amb_unit = &amb_tangent / kind.norm(&at, &amb_tangent);
    let ambient_probe = kind.retract(&at, &(probe * &amb_unit));
    assert!(
        (&expected_probe - &ambient_probe)
            .mapv(|v| v * v)
            .sum()
            .sqrt()
            > 1e-3,
        "Riemannian and ambient probes coincide"
    );
    solver.step(&obj, &mut x).unwrap();
    let calls = seen.lock().unwrap();
    assert!(!calls.is_empty(), "the second step did not probe");
    let probe_err = (&calls[0] - &expected_probe).mapv(|v| v * v).sum().sqrt();
    let amb_probe_err = (&calls[0] - &ambient_probe).mapv(|v| v * v).sum().sqrt();
    assert!(
        probe_err < 1e-6,
        "probe {} err {probe_err} from the tangent Riemannian direction",
        calls[0]
    );
    assert!(
        amb_probe_err > 1e-3,
        "probe followed the ambient direction, distance {amb_probe_err}"
    );
    let err2 = (&x - &want2).mapv(|v| v * v).sum().sqrt();
    assert!(err2 < 1e-4, "second step x={x} want={want2} err={err2}");
    assert!((x.dot(&x) - 1.0).abs() < 1e-12, "left the sphere {x}");
    let f = ellipsoid(x.view()).0;
    let f_amb = ellipsoid(sphere_pullback_newton(&kind, &at, &d_amb, probe).view()).0;
    assert!(
        (f - ellipsoid(want2.view()).0).abs() < 1e-3,
        "f = {f}, ambient tangent Newton is {f_amb}"
    );
}

fn tangent_gap(kind: &ManifoldKind, x: &Array1<f64>, v: &Array1<f64>) -> f64 {
    use rgmin::Manifold;
    let tangent = kind.to_tangent(x, v);
    let projected = kind.project(x, &tangent);
    (&projected - &tangent).mapv(|c| c * c).sum().sqrt()
}

/// `project` of a tangent vector is the identity except where `project`
/// is the metric identification rather than the tangent projection.
/// The Poincare ball divides by lambda squared. A product does the same
/// on a Poincare factor. The other sampled kinds do not.
#[test]
fn project_is_the_identity_on_tangent_vectors_except_poincare() {
    let sphere = ManifoldKind::Sphere;
    let stiefel = ManifoldKind::stiefel(3, 2);
    let oblique = ManifoldKind::oblique(2, 2);
    let product = ManifoldKind::product([
        rgmin::manifold::ProductFactor::new(ManifoldKind::PoincareBall, 1),
        rgmin::manifold::ProductFactor::new(ManifoldKind::Euclidean, 1),
    ])
    .unwrap();
    let samples: Vec<(&str, ManifoldKind, Array1<f64>, Array1<f64>)> = vec![
        (
            "sphere",
            sphere,
            array![0.0, 0.0, 1.0],
            array![0.2, -0.4, 0.1],
        ),
        (
            "stiefel",
            stiefel,
            array![1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            array![0.0, 0.2, 0.1, -0.3, 0.0, 0.4],
        ),
        (
            "oblique",
            oblique,
            array![1.0, 0.0, 0.0, 1.0],
            array![0.0, 0.3, -0.2, 0.1],
        ),
        (
            "spd",
            ManifoldKind::Spd,
            array![2.0, 0.1, 0.1, 3.0],
            array![0.2, 0.4, -0.1, 0.3],
        ),
        (
            "hyperbolic",
            ManifoldKind::Hyperbolic,
            array![2.0_f64.cosh(), 2.0_f64.sinh()],
            array![0.4, -0.2],
        ),
        (
            "positive",
            ManifoldKind::Positive { n: 2 },
            array![1.5, 2.0],
            array![0.2, -0.1],
        ),
        (
            "multinomial",
            ManifoldKind::Multinomial,
            array![0.2, 0.3, 0.5],
            array![0.1, -0.4, 0.2],
        ),
        (
            "grassmann",
            ManifoldKind::Grassmann,
            array![0.0, 0.0, 1.0],
            array![0.2, -0.4, 0.1],
        ),
        (
            "so3",
            ManifoldKind::So3,
            array![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            array![0.0, 0.2, -0.1, -0.2, 0.0, 0.3, 0.1, -0.3, 0.0],
        ),
        (
            "poincare",
            ManifoldKind::PoincareBall,
            array![0.3, -0.2],
            array![0.1, 0.4],
        ),
        (
            "poincare-euclidean",
            product,
            array![0.3, 0.4],
            array![0.2, -0.5],
        ),
    ];
    let mut moves = Vec::new();
    for (name, kind, x, v) in &samples {
        let gap = tangent_gap(kind, x, v);
        if gap > 1e-8 {
            moves.push((*name, gap));
        }
    }
    let names: Vec<&str> = moves.iter().map(|(name, _)| *name).collect();
    assert_eq!(
        names,
        ["poincare", "poincare-euclidean"],
        "project moved a tangent vector on {moves:?}"
    );
}

fn poincare_well(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let y = x[0];
    let a = y.atanh();
    let grad = a / (1.0 - y * y);
    (0.5 * a * a, array![grad])
}

/// `f = (artanh x)^2 / 2` at `x = 0.3`. One metric Newton step lands on
/// the minimizer. `project` would divide the tangent step by lambda
/// squared and leave the point near 0.24.
#[test]
fn poincare_pullback_newton_lands_on_the_minimizer() {
    let mut solver = Solver::new(Method::polak_ribiere(), control().with_istep(1.0), 1);
    solver.set_manifold(ManifoldKind::PoincareBall);
    clear_caps(&mut solver);
    assert!(solver.set_cg_probe(1e-6));
    let mut x = array![0.3];
    solver
        .step(&Oracle::unbounded(1, poincare_well), &mut x)
        .unwrap();
    assert!(
        x[0].abs() < 1e-4,
        "poincare probe landed at {x}, want the minimizer"
    );
}

/// Same cost on a product whose first factor is the Poincare ball and
/// whose Euclidean factor starts at its minimizer. The ball coordinate
/// has to take the unscaled tangent step.
#[test]
fn a_product_with_a_poincare_factor_lands_on_the_minimizer() {
    let kind = ManifoldKind::product([
        rgmin::manifold::ProductFactor::new(ManifoldKind::PoincareBall, 1),
        rgmin::manifold::ProductFactor::new(ManifoldKind::Euclidean, 1),
    ])
    .unwrap();
    let obj = Oracle::unbounded(2, |x: ArrayView1<f64>| {
        let (f, g) = poincare_well(x.slice(ndarray::s![0..1]));
        let y = x[1];
        (f + 0.5 * y * y, array![g[0], y])
    });
    let mut solver = Solver::new(Method::polak_ribiere(), control().with_istep(1.0), 2);
    solver.set_manifold(kind);
    clear_caps(&mut solver);
    assert!(solver.set_cg_probe(1e-6));
    let mut x = array![0.3, 0.0];
    solver.step(&obj, &mut x).unwrap();
    assert!(
        x[0].abs() < 1e-4,
        "product poincare coordinate landed at {}",
        x[0]
    );
    assert!(x[1].abs() < 1e-12, "euclidean factor moved to {}", x[1]);
}

/// `f = (ln x)^2 / 2` at `x = 1e4`. The retraction parameter is the
/// metric length, so both probes land on 1. An embedding-scaled
/// difference leaves the linear regime and does not.
#[test]
fn positive_far_from_the_origin_lands_on_one() {
    let obj = Oracle::unbounded(1, |x: ArrayView1<f64>| {
        let y = x[0];
        let ln = y.ln();
        (0.5 * ln * ln, array![ln / y])
    });
    for probe in [1.0e-4, 1.0e-6] {
        let mut solver = Solver::new(Method::polak_ribiere(), control().with_istep(1.0), 1);
        solver.set_manifold(ManifoldKind::Positive { n: 1 });
        clear_caps(&mut solver);
        assert!(solver.set_cg_probe(probe));
        let mut x = array![1.0e4];
        solver.step(&obj, &mut x).unwrap();
        let err = (x[0] - 1.0).abs();
        assert!(err < 1.0e-3, "probe {probe} landed at {x}, err {err}");
    }
}

/// `f = x0` on the hyperboloid at geodesic distance 12. The pullback
/// Newton length is `tanh(12)`, and the landing time coordinate is
/// `cosh(12 - tanh(12))`, which is 29937.07.
#[test]
fn hyperboloid_far_from_the_origin_takes_the_pullback_newton_step() {
    let rho: f64 = 12.0;
    let target = (rho - rho.tanh()).cosh();
    assert!(
        (target - 29937.07).abs() < 0.01,
        "pullback Newton time coordinate is {target}"
    );
    let obj = Oracle::unbounded(2, |x: ArrayView1<f64>| (x[0], array![1.0, 0.0]));

    // Small probes match the infinitesimal pullback Newton step across all
    // SIMD paths now that the hyperboloid secant evaluates the ambient
    // differential instead of amplifying rounding by O(e^{3 rho}).
    for probe in [1.0e-4, 1.0e-6] {
        let mut solver = Solver::new(Method::polak_ribiere(), control().with_istep(1.0), 2);
        solver.set_manifold(ManifoldKind::Hyperbolic);
        clear_caps(&mut solver);
        assert!(solver.set_cg_probe(probe));
        let mut x = array![rho.cosh(), rho.sinh()];
        solver.step(&obj, &mut x).unwrap();
        assert!(
            (x[0] - target).abs() < 2.0,
            "probe {probe}: hyperboloid landed at {x}, want x0={target}"
        );
        assert!(
            (x[0] - rho.cosh()).abs() > 1000.0,
            "probe {probe}: hyperboloid barely moved, x0={}",
            x[0]
        );
        let sheet = -x[0] * x[0] + x[1] * x[1];
        assert!(
            (sheet + 1.0).abs() < 1e-6,
            "probe {probe}: left the hyperboloid, minkowski {sheet}"
        );
    }

    // At probe = 1e-3 the forward secant has O(probe) truncation bias: on
    // the unit sheet it lands on x0 = 29922.10 instead of 29937.07. Verify
    // that it hits the forward-secant point rather than jumping by +/-47 on
    // 0.125-quantized Minkowski noise.
    //
    // `cosh(12)` and `sinh(12)` are rounded, and C libraries differ in the
    // last digit of the second. The start therefore has the level
    // `q = x0^2 - x1^2` with `|q - 1|` up to 5e-6, and the exact secant
    // point of such a start moves by up to 0.3. The reference is the secant
    // point of the start that is handed over, whose unit descent direction
    // has the time component `-sqrt(x0^2 / q - 1)`.
    let h = 1.0e-3_f64;
    let (start, tail) = (rho.cosh(), rho.sinh());
    let level = (start - tail) * (start + tail);
    let descent = (start * start / level - 1.0).sqrt();
    let secant_len = h * descent / (start * h.sinh() - descent * (h.cosh() - 1.0));
    let secant_target = start * secant_len.cosh() - descent * secant_len.sinh();
    // One rounding of a tangent component, which has the size `x0^2`, moves
    // the unit direction by `x0^2 eps / 2` and the landing point by this
    // much. The step rounds the two components in two projections and one
    // division, six times in all.
    let rounding = 0.5
        * f64::EPSILON
        * start
        * start
        * (start * secant_len.sinh() + (rho - secant_len).sinh());
    let tolerance = 6.0 * rounding;
    assert!(
        tolerance < 0.05 * (target - secant_target).abs(),
        "the bound {tolerance} does not resolve the truncation bias"
    );
    let mut solver = Solver::new(Method::polak_ribiere(), control().with_istep(1.0), 2);
    solver.set_manifold(ManifoldKind::Hyperbolic);
    clear_caps(&mut solver);
    assert!(solver.set_cg_probe(h));
    let mut x = array![rho.cosh(), rho.sinh()];
    solver.step(&obj, &mut x).unwrap();
    assert!(
        (x[0] - secant_target).abs() < tolerance,
        "probe {h}: hyperboloid landed at {x}, want forward-secant x0={secant_target} within {tolerance}"
    );
    // A second step reuses cached ambient gradient cleanly on the sheet.
    let x1 = x[0];
    solver.step(&obj, &mut x).unwrap();
    assert!(
        x[0] < x1 * 0.5,
        "second step did not advance: {x1} -> {}",
        x[0]
    );
    let sheet = -x[0] * x[0] + x[1] * x[1];
    assert!(
        (sheet + 1.0).abs() < 1e-6,
        "second step left the hyperboloid, minkowski {sheet}"
    );
}
