//! LAMMPS quadratic, backtrack, and forcezero searches.
//!
//! The locked coefficients and evaluation counts come from an f64 replica
//! of the three searches. Agreement with the base solvers is 1e-9.

use ndarray::{Array1, ArrayView1, array};
use rgmin::nlcg::lammps_line::{self, DMAX, MAX_PROBES, SteepestStop, Stop, Style};
use rgmin::{Control, Lbfgs, LbfgsStep, LineSearch, Method, Oracle, minimize_method};

const TOL: f64 = 1e-9;

fn near(got: f64, want: f64) {
    assert!((got - want).abs() <= TOL, "{got} vs {want}");
}

fn parabola(root: f64) -> impl Fn(f64) -> (f64, f64) {
    move |x| {
        let z = x - root;
        (z * z, 2.0 * z)
    }
}

fn along(
    start: f64,
    direction: f64,
    function: impl Fn(f64) -> (f64, f64),
) -> impl FnMut(f64) -> (f64, f64) {
    move |alpha| {
        let x = start + alpha * direction;
        let (value, grad) = function(x);
        (value, grad * direction)
    }
}

fn rosenbrock(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let a = 1.0 - x[0];
    let b = x[1] - x[0] * x[0];
    (
        a * a + 100.0 * b * b,
        array![-2.0 * a - 400.0 * x[0] * b, 200.0 * b],
    )
}

#[test]
fn opening_cap_splits_forcezero_from_the_other_two_styles() {
    let function = parabola(1.0);
    let (value0, grad0) = function(0.0);
    let slope0 = grad0;
    let quadratic = lammps_line::search(
        Style::Quadratic,
        &[1.0],
        value0,
        slope0,
        DMAX,
        along(0.0, 1.0, &function),
    );
    let backtrack = lammps_line::search(
        Style::Backtrack,
        &[1.0],
        value0,
        slope0,
        DMAX,
        along(0.0, 1.0, &function),
    );
    let forcezero = lammps_line::search(
        Style::ForceZero,
        &[1.0],
        value0,
        slope0,
        DMAX,
        along(0.0, 1.0, &function),
    );
    assert_eq!(quadratic.stop, Stop::Success);
    assert_eq!(backtrack.stop, Stop::Success);
    assert_eq!(forcezero.stop, Stop::Success);
    assert_eq!(quadratic.evaluations, 1);
    assert_eq!(backtrack.evaluations, 1);
    assert_eq!(forcezero.evaluations, 1);
    near(quadratic.alpha, 0.1);
    near(backtrack.alpha, 0.1);
    near(forcezero.alpha, 0.05);
    near(quadratic.value, 0.81);
    near(forcezero.value, 0.9025);
    assert!((quadratic.alpha - forcezero.alpha).abs() > 1e-6);
}

#[test]
fn quadratic_projects_onto_the_root_and_forcezero_needs_one_more_probe() {
    let function = parabola(0.4);
    let (value0, grad0) = function(0.0);
    let quadratic = lammps_line::search(
        Style::Quadratic,
        &[1.0],
        value0,
        grad0,
        10.0,
        along(0.0, 1.0, &function),
    );
    let forcezero = lammps_line::search(
        Style::ForceZero,
        &[1.0],
        value0,
        grad0,
        10.0,
        along(0.0, 1.0, &function),
    );
    let backtrack = lammps_line::search(
        Style::Backtrack,
        &[1.0],
        value0,
        grad0,
        10.0,
        along(0.0, 1.0, &function),
    );
    assert_eq!(quadratic.stop, Stop::Success);
    assert_eq!(quadratic.evaluations, 2);
    near(quadratic.alpha, 0.4);
    near(quadratic.value, 0.0);
    assert_eq!(forcezero.stop, Stop::Success);
    assert_eq!(forcezero.evaluations, 3);
    near(forcezero.alpha, 0.4);
    near(forcezero.value, 0.0);
    assert_eq!(backtrack.stop, Stop::Success);
    assert_eq!(backtrack.evaluations, 3);
    near(backtrack.alpha, 0.25);
}

#[test]
fn a_zero_directional_derivative_resets_the_quadratic_search() {
    let function = parabola(1.0);
    let (value0, grad0) = function(0.0);
    let out = lammps_line::search(
        Style::Quadratic,
        &[1.0],
        value0,
        grad0,
        10.0,
        along(0.0, 1.0, &function),
    );
    assert_eq!(out.stop, Stop::ZeroQuadratic);
    assert_eq!(out.evaluations, 2);
    assert_eq!(out.alpha, 0.0);
    near(out.value, 1.0);
}

#[test]
fn a_zero_dmax_accepts_backtrack_and_resets_quadratic() {
    let function = parabola(1.0);
    let (value0, grad0) = function(0.0);
    let backtrack = lammps_line::search(
        Style::Backtrack,
        &[1.0],
        value0,
        grad0,
        0.0,
        along(0.0, 1.0, &function),
    );
    let quadratic = lammps_line::search(
        Style::Quadratic,
        &[1.0],
        value0,
        grad0,
        0.0,
        along(0.0, 1.0, &function),
    );
    assert_eq!(backtrack.stop, Stop::Success);
    assert_eq!(backtrack.evaluations, 1);
    assert_eq!(backtrack.alpha, 0.0);
    near(backtrack.value, 1.0);
    assert_eq!(quadratic.stop, Stop::ZeroQuadratic);
    assert_eq!(quadratic.evaluations, 2);
    assert_eq!(quadratic.alpha, 0.0);
}

#[test]
fn forcezero_with_a_zero_dmax_stops_at_the_probe_budget() {
    let function = parabola(0.4);
    let (value0, grad0) = function(0.0);
    let out = lammps_line::search(
        Style::ForceZero,
        &[1.0],
        value0,
        grad0,
        0.0,
        along(0.0, 1.0, &function),
    );
    assert_eq!(out.stop, Stop::Invalid);
    assert_eq!(out.evaluations, MAX_PROBES);
    assert_eq!(out.alpha, 0.0);
    near(out.value, value0);
}

#[test]
fn refused_inputs_do_not_evaluate() {
    let mut probes = 0usize;
    let mut probe = |alpha: f64| {
        probes += 1;
        (alpha, 0.0)
    };
    let uphill = lammps_line::search(Style::Backtrack, &[1.0], 1.0, 0.0, DMAX, &mut probe);
    assert_eq!(uphill.stop, Stop::NotDownhill);
    assert_eq!(uphill.evaluations, 0);
    let zero = lammps_line::search(Style::Quadratic, &[], 1.0, -1.0, DMAX, &mut probe);
    assert_eq!(zero.stop, Stop::ZeroDirection);
    assert_eq!(zero.evaluations, 0);
    let missing = lammps_line::search(Style::Quadratic, &[1.0], f64::NAN, -1.0, DMAX, &mut probe);
    assert_eq!(missing.stop, Stop::Invalid);
    assert_eq!(missing.evaluations, 0);
    let negative = lammps_line::search(Style::Backtrack, &[1.0], 1.0, -1.0, -DMAX, &mut probe);
    assert_eq!(negative.stop, Stop::Invalid);
    assert_eq!(negative.evaluations, 0);
    assert_eq!(probes, 0);
}

#[test]
fn an_energy_that_always_rises_returns_zero_alpha() {
    let out = lammps_line::search(Style::Backtrack, &[1.0], 0.0, -1.0, 10.0, |alpha| {
        (alpha, 1.0)
    });
    assert_eq!(out.stop, Stop::ZeroAlpha);
    assert_eq!(out.alpha, 0.0);
    assert_eq!(out.evaluations, 28);
    near(out.value, 0.0);
}

#[test]
fn a_tiny_decrease_against_a_huge_slope_is_the_energy_tolerance() {
    let out = lammps_line::search(Style::Backtrack, &[1.0], 0.0, -1.0e6, 10.0, |alpha| {
        (-1e-10 * alpha, 0.0)
    });
    assert_eq!(out.stop, Stop::EnergyTolerance);
    assert_eq!(out.alpha, 0.0);
    assert_eq!(out.evaluations, 48);
    near(out.value, 0.0);
}

#[test]
fn a_refused_projection_keeps_the_projected_energy_for_the_next_trial() {
    // Trial alpha 1 projects and is refused. The next trial is 0.5.
    // Armijo accepts it. Saving the trial energy instead of the projected
    // energy would project that second trial and leave this point.
    let out = lammps_line::search(Style::Quadratic, &[1.0], 1.0, -1.0, 10.0, |alpha| {
        if alpha == 1.0 {
            (0.6, 0.2)
        } else if alpha == 0.5 {
            (0.6, -0.2)
        } else {
            (100.0, 0.0)
        }
    });
    assert_eq!(out.stop, Stop::Success);
    assert_eq!(out.evaluations, 3);
    near(out.alpha, 0.5);
    near(out.value, 0.6);
}

#[test]
fn steepest_quadratic_reaches_a_one_dimensional_root() {
    let mut x = [0.0];
    let report = lammps_line::steepest(Style::Quadratic, &mut x, 10.0, 1e-8, 20, |point| {
        let (value, grad) = parabola(0.4)(point[0]);
        (value, vec![grad])
    });
    assert_eq!(report.stop, SteepestStop::Gradient);
    assert!(report.gradient_inf < 1e-8);
    assert!(report.value <= TOL);
    assert!(report.steps >= 1);
    assert!(report.evaluations > report.steps);
    near(x[0], 0.4);
}

#[test]
fn a_strictly_positive_slope_is_not_downhill() {
    let mut probes = 0usize;
    let out = lammps_line::search(Style::Backtrack, &[1.0], 1.0, 4.0, DMAX, |alpha| {
        probes += 1;
        (alpha, 0.0)
    });
    assert_eq!(out.stop, Stop::NotDownhill);
    assert_eq!(out.evaluations, 0);
    assert_eq!(out.alpha, 0.0);
    assert_eq!(probes, 0);
}

#[test]
fn a_non_finite_direction_component_does_not_probe() {
    let mut probes = 0usize;
    let mut probe = |alpha: f64| {
        probes += 1;
        (alpha, 0.0)
    };
    let nan = lammps_line::search(Style::Quadratic, &[f64::NAN], 1.0, -1.0, DMAX, &mut probe);
    assert_eq!(nan.stop, Stop::Invalid);
    assert_eq!(nan.evaluations, 0);
    let infinite = lammps_line::search(
        Style::Backtrack,
        &[f64::INFINITY],
        1.0,
        -1.0,
        DMAX,
        &mut probe,
    );
    assert_eq!(infinite.stop, Stop::Invalid);
    assert_eq!(infinite.evaluations, 0);
    assert_eq!(probes, 0);
}

#[test]
fn a_nan_probe_is_invalid_without_a_probe_at_zero() {
    let mut alphas = Vec::new();
    let out = lammps_line::search(Style::Backtrack, &[1.0], 1.0, -1.0, DMAX, |alpha| {
        alphas.push(alpha);
        (f64::NAN, 0.0)
    });
    assert_eq!(out.stop, Stop::Invalid);
    assert_eq!(out.evaluations, 1);
    assert_eq!(out.alpha, 0.0);
    near(out.value, 1.0);
    assert_eq!(alphas.len(), 1);
    near(alphas[0], DMAX);
    assert!(alphas.iter().all(|alpha| *alpha != 0.0));
}

#[test]
fn a_flat_energy_is_zero_alpha_on_the_backtrack_fork() {
    let mut alphas = Vec::new();
    let out = lammps_line::search(Style::Backtrack, &[1.0], 0.0, -1.0, 10.0, |alpha| {
        alphas.push(alpha);
        (0.0, 0.0)
    });
    assert_eq!(out.stop, Stop::ZeroAlpha);
    assert_eq!(out.alpha, 0.0);
    assert_eq!(out.evaluations, 28);
    near(out.value, 0.0);
    assert!(alphas.contains(&0.0));
}

#[test]
fn forcezero_minimum_increment_returns_zero_alpha() {
    let mut alphas = Vec::new();
    let out = lammps_line::search(Style::ForceZero, &[1.0], 0.0, -1.0, 1.0, |alpha| {
        alphas.push(alpha);
        (0.0, 1.0)
    });
    assert_eq!(out.stop, Stop::ZeroAlpha);
    assert_eq!(out.alpha, 0.0);
    assert_eq!(out.evaluations, 2);
    near(out.value, 0.0);
    assert!(alphas.contains(&0.0));
    assert!(alphas.iter().any(|alpha| *alpha != 0.0));
}

#[test]
fn quadratic_emach_exit_keeps_zero_alpha_when_the_last_trial_descended() {
    let sample = |alpha: f64| (-1.0e-6 * alpha, -1.0 + 0.1 * alpha);
    let mut quadratic_calls = Vec::new();
    let quadratic = lammps_line::search(Style::Quadratic, &[1.0], 0.0, -1.0, 10.0, |alpha| {
        let pair = sample(alpha);
        quadratic_calls.push((alpha, pair.0));
        pair
    });
    let mut backtrack_calls = Vec::new();
    let backtrack = lammps_line::search(Style::Backtrack, &[1.0], 0.0, -1.0, 10.0, |alpha| {
        let pair = sample(alpha);
        backtrack_calls.push((alpha, pair.0));
        pair
    });
    assert_eq!(quadratic.stop, Stop::ZeroAlpha);
    assert_eq!(backtrack.stop, Stop::EnergyTolerance);
    assert_eq!(quadratic.alpha, 0.0);
    assert_eq!(backtrack.alpha, 0.0);
    assert_eq!(quadratic.evaluations, 28);
    assert_eq!(backtrack.evaluations, 28);
    let (_, quadratic_trial) = quadratic_calls
        .iter()
        .rev()
        .find(|(alpha, _)| *alpha != 0.0)
        .copied()
        .expect("quadratic trial");
    let (_, backtrack_trial) = backtrack_calls
        .iter()
        .rev()
        .find(|(alpha, _)| *alpha != 0.0)
        .copied()
        .expect("backtrack trial");
    assert!(quadratic_trial < 0.0);
    assert!(backtrack_trial < 0.0);
    assert!(quadratic_calls.iter().any(|(alpha, _)| *alpha == 0.0));
    assert!(backtrack_calls.iter().any(|(alpha, _)| *alpha == 0.0));
}

#[test]
fn quadratic_tol_accepts_a_small_positive_residual() {
    // The first trial has relative residual 0.05. The published tolerance
    // projects it. A zero tolerance does not, and this coefficient is then
    // refused by the sufficient-decrease test.
    let out = lammps_line::search(Style::Quadratic, &[1.0], 1.0, -1.0, 10.0, |alpha| {
        if (alpha - 1.0).abs() <= 1e-12 {
            (0.80, 0.5)
        } else {
            (0.1, 0.0)
        }
    });
    assert_eq!(out.stop, Stop::Success);
    assert_eq!(out.evaluations, 2);
    near(out.alpha, 2.0 / 3.0);
    near(out.value, 0.1);
}

#[test]
fn backtrack_slope_accepts_a_decrease_inside_its_factor() {
    // The drop 0.45 sits between 0.4 and 0.5 times alpha times the initial
    // force projection, so only the published factor accepts alpha 1.
    let out = lammps_line::search(Style::Backtrack, &[1.0], 0.0, -1.0, 10.0, |_alpha| {
        (-0.45, 0.0)
    });
    assert_eq!(out.stop, Stop::Success);
    assert_eq!(out.evaluations, 1);
    near(out.alpha, 1.0);
}

#[test]
fn forcezero_backs_up_a_rise_above_its_energy_floor() {
    // The rise 1e-9 is above the published floor and below 1e-8, so a
    // larger floor keeps stepping instead of returning zero alpha.
    let mut alphas = Vec::new();
    let out = lammps_line::search(Style::ForceZero, &[1.0], 0.0, -1.0, 1.0, |alpha| {
        alphas.push(alpha);
        if alpha == 0.0 {
            (0.0, -1.0)
        } else {
            (1.0e-9, -1.0)
        }
    });
    assert_eq!(out.stop, Stop::ZeroAlpha);
    assert_eq!(out.alpha, 0.0);
    assert_eq!(out.evaluations, 2);
    near(out.value, 0.0);
    assert!(alphas.contains(&0.0));
    assert!(alphas.iter().any(|alpha| *alpha != 0.0));
}

#[test]
fn steepest_leaves_coordinates_untouched_after_a_failed_search() {
    let start = [1.5, -2.0];
    let mut x = start;
    let report = lammps_line::steepest(Style::Backtrack, &mut x, DMAX, 1e-8, 4, |point| {
        if point == start {
            (1.0, vec![3.0, -4.0])
        } else {
            (f64::NAN, vec![f64::NAN, f64::NAN])
        }
    });
    assert_eq!(report.stop, SteepestStop::Search(Stop::Invalid));
    assert_eq!(report.steps, 0);
    assert_eq!(x, start);
}

#[test]
fn default_lbfgs_matches_the_base_run_within_1e_9() {
    let x0 = array![-1.2, 1.0];
    let mut opt = Lbfgs::default();
    let (value, x, evals) = opt.minimize(x0.view(), 200, |v| Some(rosenbrock(v)));
    assert_eq!(evals, 67);
    near(value, 5.928_509_659_342_992e-22);
    near(x[0], 9.999_999_999_800_26e-1);
    near(x[1], 9.999_999_999_614_444e-1);

    let mut wolfe = Lbfgs::default();
    wolfe.step = LbfgsStep::Wolfe;
    wolfe.ftol = 0.0;
    let (value, _x, evals) = wolfe.minimize(x0.view(), 100_000, |v| Some(rosenbrock(v)));
    assert_eq!(evals, 49);
    near(value, 8.815_116_270_916_182_5e-16);

    let obj = Oracle::unbounded(2, rosenbrock);
    let control = Control::default().with_maxiter(200).with_gtol(1e-6);
    let report = minimize_method(&obj, x0, &control, Method::Steepest, LineSearch::default())
        .expect("steepest");
    assert_eq!(report.evals, 927);
    assert_eq!(report.steps, 44);
    near(report.value, 1.601_015_887_358_658_7e-13);
    near(report.grad_norm, 3.448_256_107_291_222_6e-7);
    assert!(report.converged);
}
