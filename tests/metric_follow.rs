//! What an installed metric does while a session walks. An L-BFGS session
//! builds it at the points it visits and takes the energy scale from its own
//! steps. Every session leaves the frozen atoms out of it, and a session that
//! cannot use it refuses it.

use std::sync::Mutex;

use ndarray::{Array1, ArrayView1, s};
use rgmin::manifold::ProductFactor;
use rgmin::{
    Conjugacy, Control, DistanceConstraints, Error, ExpParams, FfParams, FfTerms, FireKind,
    LbfgsStep, Lindh, LindhParams, LindhSpec, ManifoldKind, Method, Neighbours, Oracle, Solver,
    bonded_terms,
};

/// Edge of the cubic cell in Å. The images of the cluster are far away.
const CELL: f64 = 30.0;
const MOLECULES: usize = 8;
const COORDINATES: usize = 9 * MOLECULES;

/// Flexible water in kcal/mol times `unit`: springs inside a molecule, charges
/// and a Lennard-Jones term between two oxygen atoms outside it.
fn water(unit: f64) -> impl Fn(ArrayView1<f64>) -> (f64, Array1<f64>) + Send + Sync + Copy {
    const CHARGES: [f64; 3] = [-0.834, 0.417, 0.417];
    move |x| {
        let (mut energy, mut gradient) = (0.0, Array1::zeros(x.len()));
        for i in 0..x.len() / 3 {
            for j in 0..i {
                let apart: [f64; 3] = std::array::from_fn(|c| {
                    let d = x[3 * i + c] - x[3 * j + c];
                    d - CELL * (d / CELL).round()
                });
                let r = apart.iter().map(|d| d * d).sum::<f64>().sqrt();
                let oxygens = usize::from(i % 3 == 0) + usize::from(j % 3 == 0);
                let (value, slope) = if i / 3 == j / 3 {
                    let (k, rest) = if oxygens == 1 {
                        (450.0, 0.9572)
                    } else {
                        (80.0, 1.5139)
                    };
                    (k * (r - rest).powi(2), 2.0 * k * (r - rest))
                } else {
                    let charges = 332.06371 * CHARGES[i % 3] * CHARGES[j % 3] / r;
                    let s6 = if oxygens == 2 {
                        (3.1507 / r).powi(6)
                    } else {
                        0.0
                    };
                    (
                        charges + 0.6084 * (s6 * s6 - s6),
                        (0.6084 * (6.0 * s6 - 12.0 * s6 * s6) - charges) / r,
                    )
                };
                energy += unit * value;
                for (c, d) in apart.iter().enumerate() {
                    gradient[3 * i + c] += unit * slope * d / r;
                    gradient[3 * j + c] -= unit * slope * d / r;
                }
            }
        }
        (energy, gradient)
    }
}

/// Numbers in `[0, 1)` that depend on `seed` alone.
struct Random(u64);

impl Random {
    fn number(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn vector(&mut self, size: f64) -> Array1<f64> {
        (0..COORDINATES)
            .map(|_| size * (2.0 * self.number() - 1.0))
            .collect()
    }
}

/// The molecules on a cube, turned at random, every coordinate displaced by up
/// to 0.05 Å.
fn cluster(seed: u64) -> Array1<f64> {
    let mut random = Random(seed);
    let mut atoms = Vec::new();
    for m in 0..MOLECULES {
        let oxygen = [m & 1, (m >> 1) & 1, m >> 2].map(|k| 2.9 * k as f64);
        let (sin, cos) = (std::f64::consts::TAU * random.number()).sin_cos();
        let height = 2.0 * random.number() - 1.0;
        let radius = (1.0 - height * height).sqrt();
        // Half the angle at the oxygen atom is 52.26 degrees.
        let axis = [radius * cos, radius * sin, height];
        let side = [-sin, cos, 0.0];
        atoms.extend(oxygen);
        for sign in [1.0, -1.0] {
            for c in 0..3 {
                atoms.push(oxygen[c] + 0.9572 * (0.6121 * axis[c] + sign * 0.7908 * side[c]));
            }
        }
    }
    Array1::from(atoms) + random.vector(0.05)
}

fn numbers() -> Vec<i32> {
    [8, 1, 1].repeat(MOLECULES)
}

fn control(unit: f64) -> Control {
    Control::default().with_maxiter(3000).with_gtol(0.01 * unit)
}

fn lbfgs(unit: f64) -> Solver {
    Solver::new(Method::lbfgs(), control(unit), COORDINATES)
}

fn install_lindh(solver: &mut Solver, x: &Array1<f64>, params: &LindhParams) {
    solver
        .set_lindh(x.view(), &numbers(), &[], params)
        .expect("metric");
}

/// Springs between the atoms of every molecule. The shift stands for the terms
/// between the molecules.
fn install_ff(solver: &mut Solver, x: &Array1<f64>) {
    let (bonds, _) = bonded_terms(x.view(), 1.9, 300.0, 0.0, None).expect("terms");
    let terms = FfTerms {
        bonds: &bonds,
        ..FfTerms::default()
    };
    let params = FfParams::default().with_c_stab(15.0);
    solver.set_ff(x.view(), terms, &params).expect("metric");
}

/// Evaluations of a relaxation that has to converge.
fn relax(mut solver: Solver, unit: f64, mut x: Array1<f64>) -> usize {
    let report = solver
        .run(&Oracle::unbounded(x.len(), water(unit)), &mut x)
        .expect("run");
    assert!(
        report.grad_norm < 0.01 * unit,
        "{:?} after {} evaluations with a gradient of {}",
        report.status,
        report.evals,
        report.grad_norm / unit
    );
    report.evals
}

fn largest(x: &Array1<f64>) -> f64 {
    x.iter().fold(0.0, |most, v| v.abs().max(most))
}

#[test]
fn a_metric_relaxes_molecules_in_a_fraction_of_the_evaluations() {
    let (mut plain, mut lindh, mut springs) = (0, 0, 0);
    for seed in 0..6 {
        let x = cluster(seed);
        plain += relax(lbfgs(1.0), 1.0, x.clone());
        let mut solver = lbfgs(1.0);
        install_lindh(&mut solver, &x, &LindhParams::default());
        lindh += relax(solver, 1.0, x.clone());
        let mut solver = lbfgs(1.0);
        install_ff(&mut solver, &x);
        springs += relax(solver, 1.0, x);
    }
    assert!(3 * lindh < plain, "{lindh} evaluations against {plain}");
    assert!(2 * springs < plain, "{springs} evaluations against {plain}");
}

#[test]
fn every_lbfgs_step_rule_gains_from_a_metric() {
    for (name, method, choose) in step_rules() {
        if method != Method::lbfgs() {
            continue;
        }
        let [lindh, plain] = [true, false].map(|metric| {
            (0..4)
                .map(|seed| {
                    let x = cluster(seed);
                    let mut solver = lbfgs(1.0);
                    choose(&mut solver);
                    if metric {
                        install_lindh(&mut solver, &x, &LindhParams::default());
                    }
                    relax(solver, 1.0, x)
                })
                .sum::<usize>()
        });
        assert!(2 * lindh < plain, "{name}: {lindh} against {plain}");
    }
}

/// The matrix is in eV. The scale brings it to the unit of the energy.
#[test]
fn the_unit_of_the_energy_hardly_matters() {
    // eV, kcal/mol, kJ/mol and hartree.
    let counts = [1.0 / 23.0605, 1.0, 4.184, 1.0 / 627.5095].map(|unit| {
        (0..4)
            .map(|seed| {
                let x = cluster(seed);
                let mut solver = lbfgs(unit);
                install_lindh(&mut solver, &x, &LindhParams::default());
                relax(solver, unit, x)
            })
            .sum::<usize>()
    });
    let (least, most) = (counts.iter().min().unwrap(), counts.iter().max().unwrap());
    assert!(4 * most < 5 * least, "{counts:?}");
}

/// A host that evaluates elsewhere between two steps asks the session to
/// forget its evaluation. The step still has the scale of the last one.
#[test]
fn a_forgotten_evaluation_changes_no_step() {
    let start = cluster(3);
    let walk = |forget: bool| {
        let objective = Oracle::unbounded(COORDINATES, water(1.0));
        let mut solver = lbfgs(1.0);
        install_lindh(&mut solver, &start, &LindhParams::default());
        let mut x = start.clone();
        let mut points = Vec::new();
        for _ in 0..25 {
            solver.step(&objective, &mut x).expect("step");
            points.push((x.clone(), solver.precon_scale().map(f64::to_bits)));
            if forget {
                solver.forget_evaluation();
            }
        }
        points
    };
    assert_eq!(walk(true), walk(false));
}

/// Installs a metric.
type Install<'a> = &'a dyn Fn(&mut Solver);

/// A host wraps atoms into the cell between two steps. The step the session has
/// made stays the one that sets the scale, and the next step is the same.
#[test]
fn a_wrapped_atom_changes_neither_the_next_step_nor_the_scale() {
    let start = cluster(4);
    let lindh = |solver: &mut Solver| {
        let params = LindhParams::default()
            .with_lengths([CELL; 3])
            .with_rtol(1e-12);
        install_lindh(solver, &start, &params);
    };
    // The list has no distances, so every assembly measures its pairs.
    let exponential = |solver: &mut Solver| {
        let mut pairs = Neighbours::default();
        for i in 0..COORDINATES / 3 {
            for j in i + 1..COORDINATES / 3 {
                pairs.i.push(i);
                pairs.j.push(j);
            }
        }
        let params = ExpParams::default()
            .with_r_cut(4.0)
            .with_lengths([CELL; 3])
            .with_rtol(1e-12);
        let installed = solver.set_exp(start.view(), &pairs, &params);
        installed.expect("metric");
    };
    let next = |taken: usize, wrapped: usize, install: Install| {
        let objective = Oracle::unbounded(COORDINATES, water(1.0));
        let mut solver = lbfgs(1.0);
        install(&mut solver);
        let mut x = start.clone();
        for _ in 0..taken {
            solver.step(&objective, &mut x).expect("step");
        }
        for atom in 0..wrapped {
            x[3 * atom] += CELL;
        }
        solver.forget_evaluation();
        solver.step(&objective, &mut x).expect("step");
        x.mapv_inplace(|v| v - CELL * (v / CELL).round());
        (x, solver.precon_scale().expect("scale"))
    };
    // The loose solve behind the scale leaves up to a few units of 1e-3 of it
    // open where stiff bonds stand beside soft contacts.
    let metrics: [(&str, Install, f64); 2] =
        [("Lindh", &lindh, 1e-2), ("Exp", &exponential, 1e-10)];
    for (name, install, near) in metrics {
        for taken in [1, 2, 5, 10, 20] {
            let ((x, scale), (y, other)) = (next(taken, 0, install), next(taken, 4, install));
            let moved = largest(&(&y - &x));
            assert!(moved < near, "{name} after {taken} steps: {moved}");
            let rescaled = (other / scale - 1.0).abs();
            assert!(rescaled < near, "{name} after {taken} steps: {rescaled}");
        }
    }
}

fn fill_water(x: ArrayView1<f64>, gradient: &mut Array1<f64>) -> f64 {
    let (energy, force) = water(1.0)(x);
    gradient.assign(&force);
    energy
}

#[test]
fn the_fill_loop_walks_like_the_session() {
    let start = cluster(5);
    let walk = |fill: bool| {
        let mut solver = lbfgs(1.0);
        install_lindh(&mut solver, &start, &LindhParams::default());
        let mut x = start.clone();
        let report = if fill {
            solver.run_fill(&mut x, fill_water)
        } else {
            solver.run(&Oracle::unbounded(COORDINATES, water(1.0)), &mut x)
        }
        .expect("run");
        assert!(report.grad_norm < 0.01, "{:?}", report.status);
        (report.evals, report.steps, x)
    };
    let (session, filled) = (walk(false), walk(true));
    assert_eq!(session.0, filled.0);
    assert_eq!(session.1, filled.1);
    assert!(largest(&(&session.2 - &filled.2)) < 1e-9);
}

#[test]
fn the_fill_loop_leaves_frozen_atoms_in_place() {
    let start = cluster(6);
    let mut frozen = vec![0_u8; COORDINATES];
    frozen[..9].fill(1);
    for setting in ["identity", "metric", "start matrix"] {
        let mut solver = lbfgs(1.0);
        solver.set_frozen(&frozen);
        solver.set_project_rigid(false);
        match setting {
            "metric" => install_lindh(&mut solver, &start, &LindhParams::default()),
            "start matrix" => {
                let z = numbers().iter().map(|&z| z as u8).collect();
                let spec = LindhSpec::new(z, 0.1, [0.0; 3]);
                solver.set_lindh_model(Some(spec)).expect("model");
            }
            _ => {}
        }
        let mut x = start.clone();
        let report = solver.run_fill(&mut x, fill_water).expect("run");
        assert!(
            report.grad_norm < 0.01,
            "{setting}: {:?} at {}",
            report.status,
            report.grad_norm
        );
        assert_eq!(x.slice(s![..9]), start.slice(s![..9]), "{setting}");
        assert!(largest(&(&x - &start)) > 0.05, "{setting}");
    }
}

/// Name, method and settings of a step rule.
type StepRule = (&'static str, Method, fn(&mut Solver));

/// Every step rule that uses an installed metric.
fn step_rules() -> [StepRule; 9] {
    [
        ("capped", Method::lbfgs(), |_| ()),
        ("scaled", Method::lbfgs(), |solver| {
            solver
                .set_lbfgs_step(LbfgsStep::scaled(0.2))
                .expect("step rule");
        }),
        ("line search", Method::lbfgs(), |solver| {
            solver.set_lbfgs_step(LbfgsStep::Wolfe).expect("step rule");
        }),
        ("geometry", Method::lbfgs(), |solver| {
            solver.set_atom_maxmove(0.2);
            solver.set_geometry_step(true);
        }),
        ("trust radius", Method::lbfgs(), |solver| {
            solver.set_lbfgs_trust_radius(0.2);
        }),
        (
            "conjugate gradients",
            Method::nlcg(Conjugacy::PolakRibiere),
            |_| (),
        ),
        ("FIRE", Method::fire(FireKind::V2), |solver| {
            solver.set_fire_metric_kick(true).expect("kick");
        }),
        ("steepest descent", Method::Steepest, |_| ()),
        ("ODE12r", Method::Ode12r, |_| ()),
    ]
}

/// The metric couples a frozen atom to the ones around it. No evaluation of any
/// step rule sees it moved, and the force on it changes no step.
#[test]
fn a_frozen_atom_stays_at_every_evaluation() {
    let start = cluster(7);
    let mut frozen = vec![0_u8; COORDINATES];
    frozen[..3].fill(1);
    frozen[13] = 1;
    let still = [0, 1, 2, 13];
    for (name, method, choose) in step_rules() {
        for before in [false, true] {
            let walk = |force: f64| {
                let origin = start.clone();
                let objective = Oracle::unbounded(COORDINATES, move |x: ArrayView1<f64>| {
                    let (mut energy, mut gradient) = water(1.0)(x);
                    for k in still {
                        assert_eq!(x[k], origin[k], "{name} moved coordinate {k}");
                        energy += force * (x[k] - origin[k]);
                        gradient[k] += force;
                    }
                    (energy, gradient)
                });
                // FIRE takes the first step as its time step.
                let istep = if name == "FIRE" { 0.1 } else { 1.0 };
                let control = control(1.0).with_istep(istep);
                let mut solver = Solver::new(method.clone(), control, COORDINATES);
                choose(&mut solver);
                if before {
                    solver.set_frozen(&frozen);
                }
                install_lindh(&mut solver, &start, &LindhParams::default());
                if !before {
                    solver.set_frozen(&frozen);
                }
                solver.set_project_rigid(false);
                let mut x = start.clone();
                let mut last = f64::INFINITY;
                for _ in 0..12 {
                    let report = solver.step(&objective, &mut x).expect(name);
                    last = report.value;
                }
                (x, last, solver.precon_scale().map(f64::to_bits))
            };
            let free = walk(0.0);
            let change = free.1 - water(1.0)(start.view()).0;
            assert!(change < -1.0, "{name}: energy change {change}");
            assert_eq!(free, walk(1e4), "{name}");
        }
    }
}

/// The direction for a caller with an own loop leaves the frozen atoms alone.
#[test]
fn a_direction_for_the_caller_is_zero_on_a_frozen_atom() {
    let start = cluster(7);
    let mut frozen = vec![0_u8; COORDINATES];
    frozen[..9].fill(1);
    let mut solver = lbfgs(1.0);
    install_lindh(&mut solver, &start, &LindhParams::default());
    solver.set_frozen(&frozen);
    solver.set_project_rigid(false);
    let mut x = start.clone();
    let objective = Oracle::unbounded(COORDINATES, water(1.0));
    for _ in 0..3 {
        solver.step(&objective, &mut x).expect("step");
    }
    let (_, gradient) = water(1.0)(x.view());
    let direction = solver.search_direction(gradient.view()).expect("direction");
    assert!(direction.slice(s![..9]).iter().all(|d| *d == 0.0));
    assert!(direction.slice(s![9..]).dot(&gradient.slice(s![9..])) < 0.0);
}

/// The first step with a metric needs neither a probe of the scale nor a finite
/// difference. After the start the session asks only for points along the step.
#[test]
fn an_lbfgs_session_does_not_probe_the_scale() {
    let start = cluster(8);
    for (name, method, choose) in step_rules() {
        if method != Method::lbfgs() {
            continue;
        }
        let asked = Mutex::new(Vec::new());
        let objective = Oracle::unbounded(COORDINATES, |x: ArrayView1<f64>| {
            asked.lock().unwrap().push(&x - &start);
            water(1.0)(x)
        });
        let mut solver = lbfgs(1.0);
        choose(&mut solver);
        install_lindh(&mut solver, &start, &LindhParams::default());
        let mut x = start.clone();
        solver.step(&objective, &mut x).expect(name);
        let step = &x - &start;
        let asked = asked.lock().unwrap();
        assert!(asked.len() >= 2, "{name}");
        for moved in asked.iter() {
            let lengths = (moved.dot(moved) * step.dot(&step)).sqrt();
            assert!(moved.dot(&step) >= (1.0 - 1e-9) * lengths, "{name}");
        }
    }
}

/// A caller that keeps its own loop hands the session a pair and asks for a
/// direction. The pair alone brings the matrix to the scale of the energy.
#[test]
fn a_pair_of_the_caller_scales_the_metric() {
    let x = cluster(9);
    let params = LindhParams::default();
    let mut hessian = Lindh::hessian(x.view(), &numbers(), &[], &params).expect("model");
    for k in 0..COORDINATES {
        hessian[[k, k]] += params.c_stab;
    }
    hessian *= 2.5;
    let mut solver = lbfgs(1.0);
    install_lindh(&mut solver, &x, &params);
    assert_eq!(solver.precon_scale(), None);
    let mut random = Random(10);
    let (step, gradient) = (random.vector(0.1), random.vector(1.0));
    assert!(solver.push_pair(step.view(), hessian.dot(&step).view()));
    let scale = solver.precon_scale().expect("scale");
    assert!((scale / 2.5 - 1.0).abs() < 1e-12, "scale {scale}");
    let direction = solver.search_direction(gradient.view()).expect("direction");
    let rest = largest(&(hessian.dot(&direction) + &gradient));
    assert!(rest < 1e-2, "{rest}");
}

#[test]
fn a_supplied_scale_stays() {
    let start = cluster(11);
    let mut solver = lbfgs(1.0);
    install_lindh(&mut solver, &start, &LindhParams::default().with_mu(30.0));
    let mut x = start.clone();
    for _ in 0..10 {
        solver
            .step(&Oracle::unbounded(COORDINATES, water(1.0)), &mut x)
            .expect("step");
        assert_eq!(solver.precon_scale(), Some(30.0));
    }
}

#[test]
fn a_session_that_cannot_use_a_metric_refuses_it() {
    let start = cluster(12);
    let objective = Oracle::unbounded(COORDINATES, water(1.0));
    let lindh: fn(&mut Solver, &Array1<f64>) =
        |solver, x| install_lindh(solver, x, &LindhParams::default());
    for install in [lindh, install_ff] {
        let constraints = DistanceConstraints::at(vec![(0, 1), (0, 2)], start.view()).unwrap();
        let mut before = lbfgs(1.0);
        install(&mut before, &start);
        assert!(matches!(
            before.set_distance_constraints(constraints.clone()),
            Err(Error::Constraint(_))
        ));
        let refused = |mut solver: Solver, metric: &str| {
            let mut x = start.clone();
            let error = solver.step(&objective, &mut x).expect_err(metric);
            assert_eq!(x, start);
            error
        };
        let mut after = lbfgs(1.0);
        after.set_distance_constraints(constraints).unwrap();
        install(&mut after, &start);
        let error = refused(after, "constraints");
        assert!(matches!(error, Error::Constraint(_)), "{error}");

        let mut chart = lbfgs(1.0);
        chart
            .set_product([
                ProductFactor::new(ManifoldKind::Euclidean, 9).with_weight(2.0),
                ProductFactor::new(ManifoldKind::Euclidean, COORDINATES - 9),
            ])
            .unwrap();
        install(&mut chart, &start);
        let error = refused(chart, "chart");
        assert!(matches!(error, Error::ProductChart { .. }), "{error}");

        let mut fire = Solver::new(Method::fire(FireKind::V2), control(1.0), COORDINATES);
        install(&mut fire, &start);
        assert!(fire.run_fill(&mut start.clone(), fill_water).is_err());
    }
}

#[test]
fn the_fill_loop_refuses_constraints() {
    let start = cluster(13);
    let mut solver = lbfgs(1.0);
    solver
        .set_distance_constraints(DistanceConstraints::at(vec![(0, 1)], start.view()).unwrap())
        .unwrap();
    assert!(solver.run_fill(&mut start.clone(), fill_water).is_err());
}
