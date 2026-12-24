//! A cleared per-atom cap is no cap, and a step that leaves the objective
//! box is refused.

use ndarray::{Array1, ArrayView1, array};
use rgmin::{Control, EON_MAX_MOVE, FireKind, Method, Oracle, Solver};

fn displacement(before: &Array1<f64>, after: &Array1<f64>) -> f64 {
    before
        .iter()
        .zip(after.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max)
}

fn bowl(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    (0.5 * x[0] * x[0], array![x[0]])
}

#[test]
fn a_cleared_atom_cap_lets_lbfgs_pass_the_default() {
    let obj = Oracle::unbounded(1, bowl);
    let control = Control::default().with_gtol(1e-14);
    let start = array![100.0];
    let mut worst_default = 0.0_f64;
    let mut x = start.clone();
    let mut held = Solver::new(Method::lbfgs(), control.clone(), 1);
    for _ in 0..4 {
        let before = x.clone();
        held.step(&obj, &mut x).unwrap();
        worst_default = worst_default.max(displacement(&before, &x));
    }
    // The cap binds. Rounding puts the taken step a few ulps over the
    // stored limit; a step of a different size does not.
    assert!(
        worst_default - EON_MAX_MOVE <= 1e-12,
        "default session moved {worst_default}"
    );

    let mut x = start;
    let mut free = Solver::new(Method::lbfgs(), control, 1);
    free.set_atom_maxmove(0.0);
    let mut worst_cleared = 0.0_f64;
    for _ in 0..4 {
        let before = x.clone();
        free.step(&obj, &mut x).unwrap();
        worst_cleared = worst_cleared.max(displacement(&before, &x));
    }
    assert!(
        worst_cleared > EON_MAX_MOVE * 2.0,
        "cleared cap moved {worst_cleared}"
    );
}

fn stiff(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let s = 1.0e12;
    let d = x[0] - 2.0;
    (0.5 * s * d * d, array![s * d])
}

/// A step that would leave the objective box must be refused, and the
/// coordinate must stay at the start. `clear` drops the default per-atom
/// cap, which otherwise keeps FIRE 1.0 and quick-min inside the box.
fn expect_refusal(method: Method, clear: bool) -> Result<(), String> {
    let obj = Oracle::unbounded(1, stiff);
    let control = Control::default().with_istep(1.0).with_gtol(1e-8);
    let mut solver = Solver::new(method, control, 1);
    if clear {
        solver.set_atom_maxmove(0.0);
    }
    let mut x = array![0.0];
    match solver.step(&obj, &mut x) {
        Ok(_) => Err(format!("accepted {x:?}")),
        Err(err) => {
            let text = err.to_string();
            if x[0].to_bits() != 0.0_f64.to_bits() {
                return Err(format!("moved to {x:?} with {text}"));
            }
            if !text.contains("cross") || !text.contains("box") {
                return Err(text);
            }
            Ok(())
        }
    }
}

#[test]
fn a_step_that_crosses_the_oracle_box_is_refused() {
    let crossing = [
        (Method::fire(FireKind::V1), true),
        (Method::fire(FireKind::V2), false),
        (Method::fire(FireKind::V2), true),
        (Method::QuickMin, true),
    ];
    let mut failures = Vec::new();
    for (method, clear) in crossing {
        if let Err(text) = expect_refusal(method.clone(), clear) {
            failures.push(format!("{method:?} clear={clear}: {text}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
