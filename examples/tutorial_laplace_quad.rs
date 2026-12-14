//! Multidimensional Laplace, Split-Laplace / INLA CCD, PSIS-Laplace, and
//! Neal doubling slice MCMC + Meng–Wong optimal bridge sampling.
//!
//! Run with:
//! `cargo run --release --example tutorial_laplace_quad`

use core::f64::consts::PI;
use rgmin::laplace_quad::{LaplaceQuadOptions, integrate_laplace_1d, integrate_laplace_nd};

fn main() {
    let opts = LaplaceQuadOptions::default();

    // 1. 1D skewed Gamma(4, 1) density: Z = Γ(4) = 6
    let gamma_exact = 6.0_f64.ln();
    let gamma = integrate_laplace_1d(
        |x| {
            if x > 0.0 {
                3.0 * x.ln() - x
            } else {
                f64::NEG_INFINITY
            }
        },
        0.0,
        40.0,
        3.0,
        &opts,
    )
    .expect("1D Gamma integral");

    // 2. 1D truncated half-Gaussian on [0, ∞): Z = √(π / 2)
    let half_exact = 0.5 * (PI / 2.0).ln();
    let half = integrate_laplace_1d(|x| -0.5 * x * x, 0.0, 20.0, 0.5, &opts)
        .expect("1D half-Gaussian integral");

    // 3. 2D curved Rosenbrock banana: exact Z = 2π σ_y regardless of curvature b
    let b = 0.4;
    let sy = 0.5;
    let banana_exact = (2.0 * PI * sy).ln();
    let banana = integrate_laplace_nd(
        |x| {
            let r = (x[1] - b * (x[0] * x[0] - 1.0)) / sy;
            -0.5 * x[0] * x[0] - 0.5 * r * r
        },
        &[-12.0, -12.0],
        &[12.0, 12.0],
        &[0.1, -0.3],
        &LaplaceQuadOptions::default().with_sample_counts(512, 512, 2048),
    )
    .expect("2D Rosenbrock banana integral");

    // 4. 3D correlated multivariate Gaussian: det(H) = 19.75
    let mu = [0.5, -0.8, 1.2];
    let h = [4.0, 1.0, 0.5, 1.0, 3.0, -0.5, 0.5, -0.5, 2.0];
    let gauss3_exact = 1.5 * (2.0 * PI).ln() - 0.5 * 19.75_f64.ln();
    let gauss3 = integrate_laplace_nd(
        |x| {
            let dx = [x[0] - mu[0], x[1] - mu[1], x[2] - mu[2]];
            let mut q = 0.0;
            for i in 0..3 {
                for j in 0..3 {
                    q += dx[i] * h[i * 3 + j] * dx[j];
                }
            }
            -0.5 * q
        },
        &[-15.0, -15.0, -15.0],
        &[15.0, 15.0, 15.0],
        &[0.0, 0.0, 0.0],
        &opts,
    )
    .expect("3D correlated Gaussian integral");

    println!(
        "target\tdim\tlnZ_exact\tlnZ_lap\tlnZ_det\tlnZ_psis\tlnZ_bridge\tlnZ_dyn\tk_hat\tess\trrmse\ttier"
    );
    for (name, exact, est) in [
        ("gamma_4_1", gamma_exact, &gamma),
        ("half_gaussian", half_exact, &half),
        ("banana_2d", banana_exact, &banana),
        ("corr_gauss_3d", gauss3_exact, &gauss3),
    ] {
        println!(
            "{}\t{}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.8}\t{:.4}\t{:.1}\t{:.5}\t{}",
            name,
            est.dim,
            exact,
            est.log_z_laplace,
            est.log_z_laplace + est.log_c_deterministic,
            est.log_z_laplace + est.log_c_psis,
            est.log_z_laplace + est.log_c_bridge,
            est.log_z_dynamic,
            est.psis_k_hat,
            est.psis_ess,
            est.bridge_rrmse,
            est.tier.as_str()
        );
    }

    assert!((gamma.log_z_dynamic - gamma_exact).abs() < 1.0e-8);
    assert!((half.log_z_dynamic - half_exact).abs() < 1.0e-8);
    assert!((banana.log_z_dynamic - banana_exact).abs() < 0.08);
    assert!((gauss3.log_z_dynamic - gauss3_exact).abs() < 0.03);
}
