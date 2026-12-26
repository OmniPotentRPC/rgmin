//! A frozen coordinate keeps the bits it had when the step began.
//!
//! A nonzero byte from `set_frozen` is not a degree of freedom. A search
//! direction drops it, a trial that would move it is put back, and a
//! convergence report scores the free coordinates only. The force on a
//! frozen coordinate can be nonzero. The same rule covers eigenmode
//! following when the negative curvature sits on a frozen coordinate.

use std::sync::Mutex;

use eindir_core::{Bounds, DifferentiableObjective, Gradient, Objective};
use ndarray::{Array1, Array2, ArrayView1, array};
use rgmin::manifold::ProductFactor;
use rgmin::{
    Control, Error, ExpParams, HessianOracle, ManifoldKind, Method, Neighbours, Report, Solver,
    Status, StopNorm,
};

const GTOL: f64 = 1e-10;
const STEPS: usize = 8;
const ISTEP: f64 = 0.5;

fn control() -> Control {
    Control::default()
        .with_maxiter(STEPS)
        .with_gtol(GTOL)
        .with_istep(ISTEP)
}

fn methods() -> Vec<(&'static str, Method)> {
    [
        "lbfgs",
        "bfgs",
        "sr1",
        "sr2",
        "adam",
        "sd",
        "gromacs-steep",
        "gpmin",
        "gromacs-cg",
        "gromacs-lbfgs",
        "cg",
        "pr-plus",
        "eon-cg",
        "fletcher-reeves",
        "hestenes-stiefel",
        "dai-yuan",
        "conjugate-descent",
        "hager-zhang",
        "liu-storey",
        "fr-pr",
        "newton",
        "rfo",
        "pso",
        "fire",
        "fire2",
        "bb",
        "dogleg",
        "quickmin",
        "ode12r",
        "diis",
        "newton-cg",
        "newton-pcg",
        "rcg",
    ]
    .into_iter()
    .map(|name| (name, Method::from_name(name).unwrap()))
    .collect()
}

fn clear(mask: &[u8], grad: &mut Array1<f64>) {
    for (component, &byte) in grad.iter_mut().zip(mask) {
        if byte != 0 {
            *component = 0.0;
        }
    }
}

fn bits_held(mask: &[u8], start: &Array1<f64>, now: &Array1<f64>) -> bool {
    mask.iter()
        .zip(start.iter().zip(now.iter()))
        .all(|(&byte, (&before, &after))| byte == 0 || before.to_bits() == after.to_bits())
}

fn moved_frozen(mask: &[u8], start: &Array1<f64>, now: &Array1<f64>) -> String {
    let mut out = String::new();
    for (index, &byte) in mask.iter().enumerate() {
        if byte == 0 || start[index].to_bits() == now[index].to_bits() {
            continue;
        }
        if !out.is_empty() {
            out.push(',');
        }
        out.push_str(&format!("{index}:{}->{}", start[index], now[index]));
    }
    out
}

/// Notes the first evaluation at a point with a moved frozen coordinate.
struct Watch<'a> {
    mask: &'a [u8],
    start: &'a Array1<f64>,
    moved: Mutex<String>,
}

impl<'a> Watch<'a> {
    fn new(mask: &'a [u8], start: &'a Array1<f64>) -> Self {
        Self {
            mask,
            start,
            moved: Mutex::default(),
        }
    }

    fn see(&self, x: ArrayView1<f64>) {
        let mut moved = self.moved.lock().unwrap();
        if moved.is_empty() {
            *moved = moved_frozen(self.mask, self.start, &x.to_owned());
        }
    }

    /// What was noted since the last call.
    fn take(&self) -> Option<String> {
        Some(std::mem::take(&mut *self.moved.lock().unwrap())).filter(|moved| !moved.is_empty())
    }
}

/// One session step. Newton, RFO and dogleg read the dense Hessian.
fn one_step<F, H>(
    solver: &mut Solver,
    objective: &HessianOracle<F, H>,
    x: &mut Array1<f64>,
) -> Result<Report, Error>
where
    F: Fn(ArrayView1<f64>) -> (f64, Array1<f64>) + Send + Sync,
    H: Fn(ArrayView1<f64>) -> Array2<f64> + Send + Sync,
{
    solver.step_hess(objective, x)
}

struct Outcome {
    report: Result<Report, String>,
    x: Array1<f64>,
}

fn drive<F, H>(
    method: Method,
    dim: usize,
    mut prepare: impl FnMut(&mut Solver, &Array1<f64>),
    x0: &Array1<f64>,
    mask: &[u8],
    objective: &HessianOracle<F, H>,
) -> Outcome
where
    F: Fn(ArrayView1<f64>) -> (f64, Array1<f64>) + Send + Sync,
    H: Fn(ArrayView1<f64>) -> Array2<f64> + Send + Sync,
{
    let mut solver = Solver::new(method, control(), dim);
    solver.set_frozen(mask);
    prepare(&mut solver, x0);
    let mut x = x0.clone();
    let mut last = None;
    for _ in 0..STEPS {
        match one_step(&mut solver, objective, &mut x) {
            Ok(report) => {
                if !bits_held(mask, x0, &x) {
                    last = Some(Ok(report));
                    break;
                }
                let stop = report.status != Status::Iterating;
                last = Some(Ok(report));
                if stop {
                    break;
                }
            }
            Err(err) => {
                last = Some(Err(err.to_string()));
                break;
            }
        }
    }
    Outcome {
        report: last.unwrap_or_else(|| Err("no step".to_string())),
        x,
    }
}

fn judge(
    label: &str,
    mask: &[u8],
    start: &Array1<f64>,
    outcome: &Outcome,
    at: impl Fn(ArrayView1<f64>) -> (f64, Array1<f64>),
) -> Option<String> {
    if !bits_held(mask, start, &outcome.x) {
        return Some(format!(
            "{label}: frozen moved {}",
            moved_frozen(mask, start, &outcome.x)
        ));
    }
    let Ok(report) = &outcome.report else {
        return None;
    };
    let mut free = at(outcome.x.view()).1;
    clear(mask, &mut free);
    let free_norm = StopNorm::Two.of(free.view());
    let mut notes = Vec::new();
    if free_norm < GTOL && report.grad_norm >= GTOL {
        notes.push(format!(
            "free norm {free_norm} still scores {}",
            report.grad_norm
        ));
    }
    if free_norm < GTOL && !report.converged() {
        notes.push(format!("free norm {free_norm} status {:?}", report.status));
    }
    if let Some(grad) = &report.grad {
        let mut scored = grad.clone();
        clear(mask, &mut scored);
        let scored_norm = report.stop_norm.of(scored.view());
        // A GROMACS session scales the three components of an atom before
        // it squares them. Each form of the norm is good to 4 epsilon.
        let rounding = 8.0 * f64::EPSILON * report.grad_norm;
        if (scored_norm - report.grad_norm).abs() > rounding {
            notes.push(format!(
                "grad_norm {} scores the frozen coordinates (free part {scored_norm})",
                report.grad_norm
            ));
        }
    }
    if notes.is_empty() {
        None
    } else {
        Some(format!("{label}: {}", notes.join("; ")))
    }
}

fn pair_energy(x: ArrayView1<f64>, pull_frozen: bool) -> (f64, Array1<f64>) {
    let mut value = 0.5 * (x[3] - 2.0) * (x[3] - 2.0) + 0.5 * (x[4] * x[4] + x[5] * x[5]);
    let mut grad = Array1::zeros(x.len());
    grad[3] = x[3] - 2.0;
    grad[4] = x[4];
    grad[5] = x[5];
    if pull_frozen {
        let shift = x[0] - 3.0;
        value += 0.5 * shift * shift;
        grad[0] = shift;
    }
    (value, grad)
}

fn pair_hessian(x: ArrayView1<f64>, pull_frozen: bool) -> Array2<f64> {
    let mut hess = Array2::zeros((x.len(), x.len()));
    hess[[3, 3]] = 1.0;
    hess[[4, 4]] = 1.0;
    hess[[5, 5]] = 1.0;
    if pull_frozen {
        hess[[0, 0]] = 1.0;
    }
    hess
}

fn sphere_energy(x: ArrayView1<f64>, second_well: bool) -> (f64, Array1<f64>) {
    let mut grad = Array1::zeros(x.len());
    let first = x[0] - 0.9;
    let mut value = 0.5 * first * first;
    grad[0] = first;
    if second_well {
        let second = x[0] - 0.3;
        value += 0.5 * second * second;
        grad[0] += second;
    }
    (value, grad)
}

fn sphere_hessian(x: ArrayView1<f64>, second_well: bool) -> Array2<f64> {
    let mut hess = Array2::zeros((x.len(), x.len()));
    hess[[0, 0]] = if second_well { 2.0 } else { 1.0 };
    hess
}

/// Negative curvature on the frozen coordinate, and the review well on the free atom.
fn eigen_energy(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let (mut value, mut grad) = pair_energy(x, false);
    value += -0.5 * x[0] * x[0];
    grad[0] = -x[0];
    (value, grad)
}

fn eigen_hessian(x: ArrayView1<f64>) -> Array2<f64> {
    let mut hess = pair_hessian(x, false);
    hess[[0, 0]] = -1.0;
    hess
}

fn collect(failures: &mut Vec<String>, item: Option<String>) {
    if let Some(item) = item {
        failures.push(item);
    }
}

#[test]
fn a_frozen_coordinate_keeps_its_bits_for_every_session_method() {
    let mask = [1_u8, 1, 1, 0, 0, 0];
    let start = array![0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let mut failures = Vec::new();
    for pull in [false, true] {
        let objective = HessianOracle::unbounded(
            6,
            move |x| pair_energy(x, pull),
            move |x| pair_hessian(x, pull),
        );
        for (name, method) in methods() {
            let outcome = drive(method, 6, |_, _| {}, &start, &mask, &objective);
            let label = format!("{name} force={pull}");
            if let Err(err) = &outcome.report {
                failures.push(format!("{label}: {err}"));
                continue;
            }
            collect(
                &mut failures,
                judge(&label, &mask, &start, &outcome, |x| pair_energy(x, pull)),
            );
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn cg_with_the_exponential_preconditioner_holds_a_frozen_atom() {
    let mask = [1_u8, 1, 1, 0, 0, 0];
    let start = array![0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let objective =
        HessianOracle::unbounded(6, |x| pair_energy(x, false), |x| pair_hessian(x, false));
    let mut neighbours = Neighbours::default();
    neighbours.i.push(0);
    neighbours.j.push(1);
    neighbours.r.push(1.0);
    let params = ExpParams::default();
    let outcome = drive(
        Method::from_name("cg").unwrap(),
        6,
        |solver, x| {
            solver.set_exp(x.view(), &neighbours, &params).unwrap();
        },
        &start,
        &mask,
        &objective,
    );
    let mut failures = Vec::new();
    if let Err(err) = &outcome.report {
        failures.push(format!("cg exp: {err}"));
    }
    collect(
        &mut failures,
        judge("cg exp", &mask, &start, &outcome, |x| pair_energy(x, false)),
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn fire2_metric_kick_with_the_exponential_preconditioner_holds_a_frozen_atom() {
    let mask = [1_u8, 1, 1, 0, 0, 0];
    let start = array![0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let mut neighbours = Neighbours::default();
    neighbours.i.push(0);
    neighbours.j.push(1);
    neighbours.r.push(1.0);
    let params = ExpParams::default();
    let mut failures = Vec::new();
    for pull in [false, true] {
        let objective = HessianOracle::unbounded(
            6,
            move |x| pair_energy(x, pull),
            move |x| pair_hessian(x, pull),
        );
        let outcome = drive(
            Method::from_name("fire2").unwrap(),
            6,
            |solver, x| {
                solver.set_exp(x.view(), &neighbours, &params).unwrap();
                solver.set_fire_metric_kick(true).unwrap();
            },
            &start,
            &mask,
            &objective,
        );
        let label = format!("fire2 exp kick force={pull}");
        if let Err(err) = &outcome.report {
            failures.push(format!("{label}: {err}"));
            continue;
        }
        collect(
            &mut failures,
            judge(&label, &mask, &start, &outcome, |x| pair_energy(x, pull)),
        );
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn a_frozen_coordinate_on_the_sphere_keeps_its_bits() {
    let mask = [1_u8, 0, 0, 0];
    let start = array![0.5, 0.5, 0.5, 0.5];
    let mut failures = Vec::new();
    for second in [false, true] {
        let objective = HessianOracle::unbounded(
            4,
            move |x| sphere_energy(x, second),
            move |x| sphere_hessian(x, second),
        );
        for (name, method) in methods() {
            let outcome = drive(
                method,
                4,
                |solver, _| solver.set_manifold(ManifoldKind::Sphere),
                &start,
                &mask,
                &objective,
            );
            let label = format!("{name} sphere second={second}");
            if !bits_held(&mask, &start, &outcome.x) {
                failures.push(format!(
                    "{label}: frozen moved {}",
                    moved_frozen(&mask, &start, &outcome.x)
                ));
                continue;
            }
            if outcome.report.is_err() {
                continue;
            }
            collect(
                &mut failures,
                judge(&label, &mask, &start, &outcome, |x| {
                    sphere_energy(x, second)
                }),
            );
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn eigenmode_following_leaves_negative_curvature_on_a_frozen_coordinate() {
    let mask = [1_u8, 1, 1, 0, 0, 0];
    // The free atom starts on its well, so a converged gradient lets a
    // saddle kick follow the negative curvature on the frozen coordinate.
    // The other start still has a free gradient, which RFO can mix with that mode.
    let starts = [
        array![0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
        array![0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    ];
    let objective = HessianOracle::unbounded(6, eigen_energy, eigen_hessian);
    let mut failures = Vec::new();
    for (which, start) in starts.iter().enumerate() {
        for name in ["newton", "rfo", "dogleg", "newton-cg", "newton-pcg"] {
            let outcome = drive(
                Method::from_name(name).unwrap(),
                6,
                |_, _| {},
                start,
                &mask,
                &objective,
            );
            let label = format!("{name} start={which}");
            if !bits_held(&mask, start, &outcome.x) {
                failures.push(format!(
                    "{label}: frozen moved {}",
                    moved_frozen(&mask, start, &outcome.x)
                ));
                continue;
            }
            if let Err(err) = &outcome.report {
                failures.push(format!("{label}: {err}"));
                continue;
            }
            collect(
                &mut failures,
                judge(&label, &mask, start, &outcome, eigen_energy),
            );
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A weighted product steps in rescaled coordinates `sqrt(w) x`. The way
/// there and back rounds, and the frozen coordinate still has the bits of
/// the start, at every evaluation and in the report.
#[test]
fn a_frozen_coordinate_of_a_weighted_product_keeps_its_bits() {
    let mask = [1_u8, 0, 0, 0, 0, 0];
    let root = 3.0_f64.sqrt();
    let held = (1..100)
        .map(|k| 0.1 * f64::from(k))
        .find(|x| x * root / root != *x)
        .expect("a start that the rescaling rounds");
    let start = array![held, 0.0, 0.0, 1.0, 0.0, 0.0];
    let watch = Watch::new(&mask, &start);
    let objective = HessianOracle::unbounded(
        6,
        |x: ArrayView1<f64>| {
            watch.see(x);
            pair_energy(x, true)
        },
        |x: ArrayView1<f64>| {
            watch.see(x);
            pair_hessian(x, true)
        },
    );
    let mut failures = Vec::new();
    for (name, method) in methods() {
        let outcome = drive(
            method,
            6,
            |solver, _| {
                solver
                    .set_product([
                        ProductFactor::new(ManifoldKind::Euclidean, 3).with_weight(3.0),
                        ProductFactor::new(ManifoldKind::Euclidean, 3).with_weight(0.5),
                    ])
                    .unwrap();
                // Rigid projection of the whole vector has no meaning in
                // rescaled coordinates, and a step refuses it there.
                solver.set_project_rigid(false);
            },
            &start,
            &mask,
            &objective,
        );
        if let Some(moved) = watch.take() {
            failures.push(format!("{name}: evaluated with {moved}"));
        }
        let report = match &outcome.report {
            Ok(report) => report,
            Err(err) => {
                failures.push(format!("{name}: {err}"));
                continue;
            }
        };
        if !bits_held(&mask, &start, &outcome.x) {
            failures.push(format!(
                "{name}: frozen moved {}",
                moved_frozen(&mask, &start, &outcome.x)
            ));
        }
        if report.coords.len() == start.len() && !bits_held(&mask, &start, &report.coords) {
            failures.push(format!(
                "{name}: the report moved it {}",
                moved_frozen(&mask, &start, &report.coords)
            ));
        }
        // Eight rounds of a swarm in the wide box of an unbounded objective
        // find no point better than the start.
        if name != "pso" && outcome.x[3] == start[3] {
            failures.push(format!("{name}: the free atom stayed"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Springs of unequal length between four atoms.
fn springs(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let (mut value, mut grad) = (0.0, Array1::zeros(x.len()));
    for (i, j, rest) in [
        (0, 1, 1.0),
        (0, 2, 1.3),
        (0, 3, 1.1),
        (1, 2, 1.2),
        (1, 3, 0.9),
        (2, 3, 1.4),
    ] {
        let apart: [f64; 3] = std::array::from_fn(|c| x[3 * i + c] - x[3 * j + c]);
        let r = apart.iter().map(|d| d * d).sum::<f64>().sqrt();
        value += 5.0 * (r - rest).powi(2);
        for (c, d) in apart.iter().enumerate() {
            grad[3 * i + c] += 10.0 * (r - rest) * d / r;
            grad[3 * j + c] -= 10.0 * (r - rest) * d / r;
        }
    }
    (value, grad)
}

/// Hessian of [`springs`] by central differences.
fn springs_hessian(x: ArrayView1<f64>) -> Array2<f64> {
    let (n, h) = (x.len(), 1e-4);
    let mut hess = Array2::zeros((n, n));
    for k in 0..n {
        let at = |shift: f64| {
            let mut x = x.to_owned();
            x[k] += shift;
            springs(x.view()).1
        };
        hess.column_mut(k).assign(&((at(h) - at(-h)) / (2.0 * h)));
    }
    (&hess + &hess.t()) * 0.5
}

/// A step evaluates only points with the frozen values, so its value and its
/// gradient belong to the point it keeps. The force on a frozen coordinate
/// changes no step.
#[test]
fn no_evaluation_of_a_session_method_moves_a_frozen_coordinate() {
    let start: Array1<f64> = array![0.0, 0.1, -0.1, 1.3, 0.0, 0.2, 0.2, 1.4, 0.1, 0.4, 0.5, 1.2];
    // One atom and a single coordinate of another one.
    let mask = [0_u8, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0];
    let watch = Watch::new(&mask, &start);
    let mut failures = Vec::new();
    for (name, method) in methods() {
        // The fit of GPMin gains thirteen rows with every evaluation.
        let most = if name == "gpmin" { 8 } else { 40 };
        for (rigid, dense) in [(true, true), (true, false), (false, true), (false, false)] {
            let label = format!("{name} rigid={rigid} dense={dense}");
            let mut walk = |pull: f64| {
                let objective = HessianOracle::unbounded(
                    12,
                    |x: ArrayView1<f64>| {
                        watch.see(x);
                        let (mut value, mut grad) = springs(x);
                        for k in (0..12).filter(|&k| mask[k] != 0) {
                            value += pull * (x[k] - start[k]);
                            grad[k] += pull;
                        }
                        (value, grad)
                    },
                    springs_hessian,
                );
                let mut solver = Solver::new(method.clone(), control().with_maxiter(40), 12);
                solver.set_frozen(&mask);
                solver.set_project_rigid(rigid);
                let mut x = start.clone();
                let mut walk = Vec::new();
                for _ in 0..most {
                    let step = if dense {
                        solver.step_hess(&objective, &mut x)
                    } else {
                        solver.step(&objective, &mut x)
                    };
                    match step {
                        Ok(report) => {
                            walk.push((x.clone(), report.value, report.grad_norm, report.evals));
                            if report.status != Status::Iterating {
                                break;
                            }
                        }
                        // A step without the Hessian that the method needs.
                        Err(Error::NeedHessian) if !dense => break,
                        Err(err) => {
                            failures.push(format!("{label} pull={pull}: {err}"));
                            break;
                        }
                    }
                }
                if let Some(moved) = watch.take() {
                    failures.push(format!("{label} pull={pull}: evaluated with {moved}"));
                }
                walk
            };
            let (free, pulled) = (walk(0.0), walk(100.0));
            let steps = free.len().max(pulled.len());
            if let Some(k) = (0..steps).find(|&k| free.get(k) != pulled.get(k)) {
                failures.push(format!("{label}: the force changes step {k}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Bowl in a box with its minimum at `(3, 0, 0)`. It notes the first
/// coordinate of every point it is asked about.
struct NotedBowl {
    bounds: Bounds<f64>,
    first: Mutex<Vec<f64>>,
}

impl NotedBowl {
    fn new() -> Self {
        Self {
            bounds: Bounds::new(Array1::from_elem(3, -4.0), Array1::from_elem(3, 4.0), 0.0),
            first: Mutex::new(Vec::new()),
        }
    }

    /// First coordinates of the points since the last call.
    fn take(&self) -> Vec<f64> {
        std::mem::take(&mut self.first.lock().unwrap())
    }
}

impl Objective<f64> for NotedBowl {
    fn dim(&self) -> usize {
        3
    }

    fn bounds(&self) -> &Bounds<f64> {
        &self.bounds
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        self.value_and_gradient(x).0
    }
}

impl Gradient<f64> for NotedBowl {
    fn dim(&self) -> usize {
        3
    }

    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        self.value_and_gradient(x).1
    }
}

impl DifferentiableObjective<f64> for NotedBowl {
    fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        self.first.lock().unwrap().push(x[0]);
        let shift = array![x[0] - 3.0, x[1], x[2]];
        (0.5 * shift.dot(&shift), shift)
    }
}

/// Every particle has the frozen value, so the best value of the swarm
/// belongs to the point the step reports.
#[test]
fn a_swarm_searches_only_points_with_the_frozen_value() {
    let bowl = NotedBowl::new();
    let mut solver = Solver::new(Method::pso(), control(), 3);
    solver.set_frozen(&[1, 0, 0]);
    let mut x = array![0.25, 1.5, -1.0];

    // The second value is another start: the caller moved the coordinate,
    // and what the swarm remembers belongs to the first one.
    for held in [0.25_f64, 1.0] {
        x[0] = held;
        let mut lowest = f64::INFINITY;
        for step in 0..20 {
            let report = solver.step(&bowl, &mut x).unwrap();
            let first = bowl.take();
            assert!(
                !first.is_empty() && first.iter().all(|c| c.to_bits() == held.to_bits()),
                "step {step} with {held} frozen asked about {first:?}"
            );
            assert_eq!(x[0].to_bits(), held.to_bits());
            assert!(
                report.value <= lowest,
                "step {step} with {held} frozen went from {lowest} to {}",
                report.value
            );
            lowest = report.value;
        }
    }

    solver.set_frozen(&[]);
    solver.step(&bowl, &mut x).unwrap();
    let first = bowl.take();
    assert!(
        first.iter().any(|c| *c != 1.0),
        "a freed coordinate is searched again: {first:?}"
    );
}
