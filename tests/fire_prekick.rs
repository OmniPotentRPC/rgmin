//! FIRE 2.0 mix norm from the velocity before the Euler kick.
use std::sync::atomic::{AtomicUsize, Ordering};

use ndarray::{Array1, ArrayView1};
use rgmin::{Control, FireKind, FirePreset, Method, Oracle, Solver};

fn lj_cluster(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let n = x.len() / 3;
    let mut e = 0.0;
    let mut g = Array1::zeros(x.len());
    for i in 0..n {
        for j in (i + 1)..n {
            let d: [f64; 3] = std::array::from_fn(|a| x[3 * i + a] - x[3 * j + a]);
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            let s6 = r2.powi(-3);
            e += 4.0 * (s6 * s6 - s6);
            let du_over_r = 24.0 * (s6 - 2.0 * s6 * s6) / r2;
            for a in 0..3 {
                g[3 * i + a] += du_over_r * d[a];
                g[3 * j + a] -= du_over_r * d[a];
            }
        }
    }
    (e, g)
}

/// Seven atoms on a perturbed grid. Same start as `tests/fire_vdfmax.rs`.
fn lj7_start() -> Array1<f64> {
    let mut x = Vec::with_capacity(21);
    for k in 0..7 {
        let p = [(k % 2) as f64, ((k / 2) % 2) as f64, (k / 4) as f64];
        for (a, v) in p.iter().enumerate() {
            x.push(1.1 * v + 0.03 * ((3 * k + a) as f64).sin());
        }
    }
    Array1::from(x)
}

/// `None` leaves the mix flag unset. `Some` calls the setter.
fn lj7(pre_kick: Option<bool>) -> (usize, Array1<f64>, f64) {
    let calls = AtomicUsize::new(0);
    let obj = Oracle::unbounded(21, |x: ArrayView1<f64>| {
        calls.fetch_add(1, Ordering::Relaxed);
        lj_cluster(x)
    });
    let gtol = 1.0 / 1_000_000.0;
    let control = Control::default()
        .with_maxiter(1_000)
        .with_gtol(gtol)
        .with_istep(0.005);
    let mut solver = Solver::new(Method::fire(FireKind::V2), control, 21);
    solver.set_fire_preset(FirePreset::Guenole2020).unwrap();
    solver.set_atom_maxmove(0.1);
    if let Some(on) = pre_kick {
        solver.set_fire_mix_pre_kick(on).unwrap();
    }
    let mut x = lj7_start();
    let mut grad = f64::MAX;
    for _ in 0..1_000 {
        let rep = solver.step(&obj, &mut x).unwrap();
        grad = rep.grad_norm;
        if grad < gtol {
            break;
        }
    }
    (calls.load(Ordering::Relaxed), x, grad)
}

#[test]
fn lj7_pre_kick_mix_changes_the_call_count() {
    let (unset_calls, unset_x, unset_g) = lj7(None);
    let (off_calls, off_x, off_g) = lj7(Some(false));
    let (on_calls, on_x, on_g) = lj7(Some(true));
    assert!(unset_g < 1e-6 && off_g < 1e-6 && on_g < 1e-6);
    assert_eq!(unset_calls, off_calls);
    assert_eq!(unset_x, off_x);
    assert_ne!(on_calls, off_calls);
    assert_ne!(on_x, off_x);
}

#[test]
fn mix_pre_kick_requires_fire2() {
    let mut solver = Solver::new(Method::fire(FireKind::V1), Control::default(), 2);
    assert!(solver.set_fire_mix_pre_kick(true).is_err());
}
