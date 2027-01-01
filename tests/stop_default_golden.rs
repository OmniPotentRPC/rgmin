//! With no energy or evaluation stop, the step count, status, energy,
//! gradient norm and coordinates identify each trajectory. The Morse
//! potential and the bulk Newton tests use the same pair functions.

mod common;

use std::sync::OnceLock;

use eindir_core::{Bounds, DifferentiableObjective, Gradient, Objective};
use ndarray::{Array1, ArrayView1, array};
use rgmin::{
    Conjugacy, Control, FireKind, LineSearch, Method, Report, Restart, ScgParams, minimize_method,
    minimize_pso, minimize_scg,
};

use common::{MORSE_R0, morse_value_grad};

struct MorseTrimer;

impl Objective<f64> for MorseTrimer {
    fn dim(&self) -> usize {
        9
    }

    fn bounds(&self) -> &Bounds<f64> {
        static BOX: OnceLock<Bounds<f64>> = OnceLock::new();
        BOX.get_or_init(|| Bounds::new(Array1::from_elem(9, -1e3), Array1::from_elem(9, 1e3), 0.0))
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        self.value_and_gradient(x).0
    }
}

impl Gradient<f64> for MorseTrimer {
    fn dim(&self) -> usize {
        9
    }

    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        self.value_and_gradient(x).1
    }
}

impl DifferentiableObjective<f64> for MorseTrimer {
    fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        morse_value_grad(x, [100.0; 3])
    }
}

/// Rosenbrock's valley in plain arithmetic. The last digits of the one in
/// eindir-core depend on its version.
struct Valley;

impl Objective<f64> for Valley {
    fn dim(&self) -> usize {
        2
    }

    fn bounds(&self) -> &Bounds<f64> {
        static BOX: OnceLock<Bounds<f64>> = OnceLock::new();
        BOX.get_or_init(|| {
            let half = 2.048;
            Bounds::new(
                Array1::from_elem(2, -half),
                Array1::from_elem(2, half),
                1e-9,
            )
        })
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        100.0 * (x[1] - x[0].powi(2)).powi(2) + (1.0 - x[0]).powi(2)
    }
}

impl Gradient<f64> for Valley {
    fn dim(&self) -> usize {
        2
    }

    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        let t = x[1] - x[0].powi(2);
        array![-400.0 * x[0] * t + 2.0 * (x[0] - 1.0), 200.0 * t]
    }
}

impl DifferentiableObjective<f64> for Valley {}

fn morse_start() -> Array1<f64> {
    let r = MORSE_R0 * 1.12;
    array![
        0.0,
        0.0,
        0.0,
        r,
        0.0,
        0.0,
        0.5 * r + 0.2,
        0.866 * r - 0.1,
        0.05
    ]
}

#[test]
fn morse_curvature_and_periodic_derivatives_match_the_energy() {
    use common::{MORSE_ALPHA, MORSE_D0, morse_hessian};
    let cell = [20.0; 3];
    let pair = array![0.0, 0.0, 0.0, MORSE_R0, 0.0, 0.0];
    let h = morse_hessian(pair.view(), cell);
    let curvature = 2.0 * MORSE_D0 * MORSE_ALPHA * MORSE_ALPHA;
    assert!((h[(0, 0)] - curvature).abs() < 1e-14);
    assert!((h[(0, 3)] + curvature).abs() < 1e-14);

    // One atom lies across the boundary. Differentiate the energy in
    // each Cartesian coordinate independently of the pair derivatives.
    let mut x = morse_start();
    x[3] -= cell[0];
    let (_, grad) = morse_value_grad(x.view(), cell);
    let hessian = morse_hessian(x.view(), cell);
    let step = 1e-5;
    for j in 0..x.len() {
        let mut plus = x.clone();
        let mut minus = x.clone();
        plus[j] += step;
        minus[j] -= step;
        let width = plus[j] - minus[j];
        let (ep, gp) = morse_value_grad(plus.view(), cell);
        let (em, gm) = morse_value_grad(minus.view(), cell);
        assert!(((ep - em) / width - grad[j]).abs() < 1e-9, "gradient {j}");
        for i in 0..x.len() {
            let delta = (gp[i] - gm[i]) / width;
            assert!((delta - hessian[(i, j)]).abs() < 1e-8, "H[{i},{j}]");
        }
    }
}

fn control() -> Control {
    Control::default()
        .with_maxiter(300)
        .with_gtol(1e-8)
        .with_istep(0.05)
}

fn fingerprint(name: &str, report: &Report) -> String {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for c in report.coords.iter() {
        for byte in c.to_bits().to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    format!(
        "{name} steps={} status={:?} value={:016x} grad={:016x} coords={hash:016x}",
        report.steps,
        report.status,
        report.value.to_bits(),
        report.grad_norm.to_bits(),
    )
}

fn observed() -> Vec<String> {
    let methods = [
        ("lbfgs", Method::lbfgs()),
        ("pr", Method::polak_ribiere()),
        ("sd", Method::Steepest),
        ("bfgs", Method::Bfgs),
        ("sr1", Method::Sr1),
        ("sr2", Method::Sr2),
        ("adam", Method::adam()),
        ("fire", Method::fire(FireKind::V1)),
        ("bb", Method::Bb),
        ("quickmin", Method::QuickMin),
        ("ode12r", Method::Ode12r),
        ("diis", Method::diis()),
        ("newton-cg", Method::NewtonCg),
    ];
    let mut rows = Vec::new();
    for (name, method) in methods {
        let report = minimize_method(
            &MorseTrimer,
            morse_start(),
            &control(),
            method.clone(),
            LineSearch::default(),
        )
        .unwrap();
        rows.push(fingerprint(&format!("morse/{name}"), &report));
        let report = minimize_method(
            &Valley,
            array![-1.2, 1.0],
            &control().with_maxiter(120),
            method,
            LineSearch::default(),
        )
        .unwrap();
        rows.push(fingerprint(&format!("rosenbrock/{name}"), &report));
    }
    let report = minimize_pso(
        &Valley,
        array![-1.2, 1.0],
        &control().with_maxiter(60),
        10,
        0.7,
        1.5,
        1.5,
    )
    .unwrap();
    rows.push(fingerprint("rosenbrock/pso", &report));
    let report = minimize_scg(
        &MorseTrimer,
        morse_start(),
        &control(),
        &ScgParams::default(),
        Conjugacy::PolakRibiere,
        Restart::Never,
    )
    .unwrap();
    rows.push(fingerprint("morse/scg", &report));
    rows
}

const GOLDEN: &[&str] = &[
    "morse/lbfgs steps=7 status=Tolerance value=c000ff6a3210c7a6 grad=3dfa6d2860a7019b coords=89fd9d7bd61751b3",
    "rosenbrock/lbfgs steps=27 status=Tolerance value=3b2313d13a000000 grad=3de00551cfca779b coords=faee2356d21a8679",
    "morse/pr steps=300 status=Budget value=c000ff6a3210c7a6 grad=3e5f92112cfa4276 coords=5c0bb31e634e520c",
    "rosenbrock/pr steps=35 status=Tolerance value=3a917d6d00000000 grad=3d80338b8ad4f705 coords=bbcf59b7b1a272eb",
    "morse/sd steps=300 status=Budget value=c000ff6a3210c7a4 grad=3e80d201a421f996 coords=90a83bff311ae942",
    "rosenbrock/sd steps=48 status=Tolerance value=3c57b7f363b33040 grad=3e216912c1ceb763 coords=51110f6529c71418",
    "morse/bfgs steps=300 status=Budget value=c000ff6a3210c7a6 grad=3e683f88bb7a90a5 coords=d5a3436a8c962832",
    "rosenbrock/bfgs steps=22 status=Tolerance value=3bd7a4a30f450000 grad=3e03ca4e4d812342 coords=8a72b1adc3718769",
    "morse/sr1 steps=23 status=Tolerance value=c000ff6a3210c7a6 grad=3e2febbbdd396568 coords=6bc9416e3fe4db02",
    "rosenbrock/sr1 steps=86 status=Tolerance value=3bca3f45a3ae8000 grad=3e3230854353b118 coords=fad9604ec70b3eb3",
    "morse/sr2 steps=15 status=Tolerance value=c000ff6a3210c7a6 grad=3e2c915b2dcea56e coords=e4b601835739a61f",
    "rosenbrock/sr2 steps=36 status=Tolerance value=3be065f1b0788000 grad=3e3b928c19b4fdf6 coords=656e2e11db4e0c71",
    "morse/adam steps=300 status=Budget value=c000ff6a3210c783 grad=3e9bb66f81e81188 coords=a2e9d6323c3d2c75",
    "rosenbrock/adam steps=120 status=Budget value=3e47a3c34cb49cef grad=3f2644249c01837f coords=b4e1be80a0591f0c",
    "morse/fire steps=152 status=Tolerance value=c000ff6a3210c7a6 grad=3e3e79358e8e3ab3 coords=322759b427d0f963",
    "rosenbrock/fire steps=120 status=Budget value=3fc3a3e83acee374 grad=3fe1061c66a06a64 coords=139f7e3cc489b210",
    "morse/bb steps=11 status=Tolerance value=c000ff6a3210c7a6 grad=3e3dca7cfd9b7516 coords=0e34b74dac400373",
    // The spectral length holds down to the shortest moves, so this run
    // ends at its tolerance.
    "rosenbrock/bb steps=103 status=Tolerance value=3bb3a2a763194000 grad=3dd0327f4ae093c3 coords=5b527b68c2cd276b",
    "morse/quickmin steps=90 status=Tolerance value=c000ff6a3210c7a6 grad=3e0cf61379800331 coords=9d18415cdf7ea8b3",
    "rosenbrock/quickmin steps=120 status=Budget value=40068b124c5f37f4 grad=3fffe25abcb6dad3 coords=4b4a184bda861de8",
    "morse/ode12r steps=10 status=Tolerance value=c000ff6a3210c7a6 grad=3e2fbace9f36eacf coords=1e7bc9a81c6e9fc1",
    "rosenbrock/ode12r steps=120 status=Budget value=3fac023a621a4625 grad=3fd791ab2b7b2af2 coords=c2d35da03f9e585c",
    "morse/diis steps=21 status=Tolerance value=c000ff6a3210c7a6 grad=3e41d00067965eed coords=864475cec83c32b9",
    "rosenbrock/diis steps=120 status=Budget value=3ed4d63044c3ad81 grad=3f620ae70557563e coords=a806eec26f3e9780",
    // Steihaug's boundary root uses the Citardauq form when the
    // metric derivative is nonnegative. Step counts stay put and both
    // gradient norms are smaller.
    "morse/newton-cg steps=8 status=Tolerance value=c000ff6a3210c7a6 grad=3ceca68adc67d59f coords=ceb425ba71b75812",
    "rosenbrock/newton-cg steps=35 status=Tolerance value=3a823d3a00000000 grad=3d90c10248f006cb coords=19b3ab943cc56127",
    "rosenbrock/pso steps=60 status=Budget value=3f5ce58875dd0e04 grad=3fb08df6f2c33386 coords=bb9028d813d76aeb",
    "morse/scg steps=10 status=StepTolerance value=c000ff6a3210c6e3 grad=3eb2e6ec4a59ae25 coords=16bef0664fc4308d",
];

#[test]
fn unset_stops_reproduce_the_recorded_runs() {
    let rows = observed();
    if std::env::var_os("RGMIN_PRINT_GOLDEN").is_some() {
        for row in &rows {
            println!("{row}");
        }
    }
    assert_eq!(rows.len(), GOLDEN.len(), "regenerate GOLDEN");
    for (got, want) in rows.iter().zip(GOLDEN) {
        assert_eq!(got, want);
    }
}
