//! Paired A/B SOTA benchmark for `rgmin` backed by `rgweave`.
//!
//! Benchmark 1 (GPMin Hyperparameter Covariance Sweep):
//!   64 real `SquaredExponentialKernel` energy+gradient covariance matrices (`m = 40`:
//!   8 atomic observations x (1 energy + 4 gradients)), mixing 60 well-conditioned
//!   hyperparameter settings with 4 stiff small-noise / large-length-scale settings.
//!   Compares always-high-precision Cholesky vs `rgweave` Stage A/B adaptive Cholesky.
//!
//! Benchmark 2 (Krylov / Arnoldi Orthogonalization Inner Products):
//!   256 dot products (`n = 512`), 240 equilibrium + 16 severely cancelling pairs
//!   (`cond ~ 1e16`). Compares always-`ReproAcc` / always-`Dot2` vs `rgweave` adaptive dot.

use std::hint::black_box;
use std::time::Instant;

use ndarray::Array1;
use rgmin::{WeaveSolverBatcher, default_krylov_dot_budget, topology_par_chunk_len};
use rgsafemath_core::{ErrorBudget, FLAG_ALLOW_EMULATION, PrecisionTier, repro_dot, sin_certified};

fn median_ms(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn main() {
    println!(
        "=== rgmin + rgweave Paired A/B Benchmark (topology_par_chunk_len={}) ===",
        topology_par_chunk_len()
    );

    let batcher = WeaveSolverBatcher::default();

    // ---- Benchmark 1: GPMin Hyperparameter Sweep (64 candidates, 4 stiff) ----
    let dim = 4usize;
    let xs: Vec<Array1<f64>> = (0..8usize)
        .map(|i| {
            let t = (i as f64) * 0.25;
            // Make observations 6 and 7 very close to induce stiffness at large length scale.
            if i == 7 {
                Array1::from_vec(vec![1.501, 0.301, -0.199, 0.401])
            } else {
                Array1::from_vec(vec![t, 0.05 * t, -0.03 * t, 0.07 * t])
            }
        })
        .collect();
    let m = xs.len() * (dim + 1);
    let y: Vec<f64> = (0..m)
        .map(|i| sin_certified((i as f64) * 0.17) + 0.1 * ((i + 1) as f64))
        .collect();

    let bad_gp = [6usize, 22, 41, 59];
    let candidates: Vec<(f64, f64, f64)> = (0..64usize)
        .map(|i| {
            if bad_gp.contains(&i) {
                (2.0, 2.2, 5e-6)
            } else {
                let s = 0.25 + 0.01 * ((i % 15) as f64);
                let n = 5e-2 + 2e-3 * ((i % 10) as f64);
                (1.0 + 0.05 * ((i % 5) as f64), s, n)
            }
        })
        .collect();

    let budget_always_b128 = ErrorBudget {
        max_rel_err: 1e-8,
        max_abs_err: f64::NAN,
        max_ulp: f64::NAN,
        min_tier: PrecisionTier::Binary128,
        max_tier: PrecisionTier::Binary128,
        max_rungs: 1,
        flags: FLAG_ALLOW_EMULATION,
    };
    let budget_adaptive_gp = ErrorBudget {
        max_rel_err: 1e-6,
        max_abs_err: f64::NAN,
        max_ulp: f64::NAN,
        min_tier: PrecisionTier::F32,
        max_tier: PrecisionTier::Binary128,
        max_rungs: 5,
        flags: FLAG_ALLOW_EMULATION,
    };

    let mut b128_times = Vec::new();
    let mut oracle_alphas = Vec::new();
    for iter in 0..7 {
        let t0 = Instant::now();
        let res = batcher
            .evaluate_gp_hyperparam_grid(&xs, &y, &candidates, &budget_always_b128)
            .expect("oracle GP grid");
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        black_box(&res.data_fits);
        if iter >= 2 {
            b128_times.push(ms);
        }
        if iter == 0 {
            oracle_alphas = res.alphas;
        }
    }
    let b128_ms = median_ms(b128_times);

    let mut adapt_times = Vec::new();
    let mut escalated_gp = 0usize;
    let mut max_rel_gp = 0.0_f64;
    for iter in 0..9 {
        let t0 = Instant::now();
        let res = batcher
            .evaluate_gp_hyperparam_grid(&xs, &y, &candidates, &budget_adaptive_gp)
            .expect("adaptive GP grid");
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        black_box(&res.data_fits);
        if iter >= 2 {
            adapt_times.push(ms);
        }
        if iter == 8 {
            escalated_gp = res.receipt.escalated_item_count();
            for (got, oracle) in res.alphas.iter().zip(&oracle_alphas) {
                let mut diff_sq = 0.0_f64;
                let mut ref_sq = 0.0_f64;
                for (&g, &o) in got.iter().zip(oracle) {
                    diff_sq += (g - o) * (g - o);
                    ref_sq += o * o;
                }
                let rel = diff_sq.sqrt() / ref_sq.sqrt().max(1.0);
                if rel > max_rel_gp {
                    max_rel_gp = rel;
                }
            }
        }
    }
    let adapt_ms = median_ms(adapt_times);
    println!(
        "[Bench 1: GPMin Hyperparam Grid (B=64, m={m}, stiff={})] always-Binary128={b128_ms:.3} ms | rgweave={adapt_ms:.3} ms | speedup={:.2}x | escalated={escalated_gp}/64 | max_rel_alpha_err={max_rel_gp:.2e}",
        bad_gp.len(),
        b128_ms / adapt_ms.max(1e-9),
    );

    // ---- Benchmark 2: Krylov / Arnoldi Dot Batch (B=256, n=512, 16 cancelling) ----
    let n_dots = 256usize;
    let n_len = 512usize;
    let mut a_vecs = Vec::with_capacity(n_dots);
    let mut b_vecs = Vec::with_capacity(n_dots);
    for i in 0..n_dots {
        let mut a = vec![0.0_f64; n_len];
        let mut b = vec![1.0_f64; n_len];
        if i % 16 == 3 {
            // 16 severely cancelling Arnoldi pairs: exact dot = 1.0, cond ~ 1e16.
            for (j, (av, bv)) in a.iter_mut().zip(&mut b).enumerate() {
                if j == 0 {
                    *av = 1.0e16;
                } else if j == 1 {
                    *av = 1.0;
                } else if j == 2 {
                    *av = -1.0e16;
                } else {
                    *av = if j % 2 == 0 { 1.0e8 } else { -1.0e8 };
                }
                *bv = 1.0;
            }
            if (n_len - 3) % 2 == 1 {
                a[n_len - 1] = 0.0;
            }
        } else {
            for (j, (av, bv)) in a.iter_mut().zip(&mut b).enumerate() {
                *av = 1.0 + 0.001 * (((i + j) % 97) as f64);
                *bv = 1.0 + 0.002 * (((i * 3 + j) % 89) as f64);
            }
        }
        a_vecs.push(a);
        b_vecs.push(b);
    }
    let a_refs: Vec<&[f64]> = a_vecs.iter().map(Vec::as_slice).collect();
    let b_refs: Vec<&[f64]> = b_vecs.iter().map(Vec::as_slice).collect();

    let mut repro_times = Vec::new();
    let mut oracle_dots = Vec::new();
    for iter in 0..11 {
        let t0 = Instant::now();
        let mut cur = Vec::with_capacity(n_dots);
        for (&ar, &br) in a_refs.iter().zip(&b_refs) {
            cur.push(repro_dot(ar, br));
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        black_box(&cur);
        if iter >= 3 {
            repro_times.push(ms);
        }
        if iter == 0 {
            oracle_dots = cur;
        }
    }
    let repro_ms = median_ms(repro_times);

    let dot_budget = default_krylov_dot_budget();
    let mut dot_weave_times = Vec::new();
    let mut dot_escalated = 0usize;
    let mut dot_max_rel = 0.0_f64;
    for iter in 0..11 {
        let t0 = Instant::now();
        let out = batcher
            .batched_dot_adaptive(&a_refs, &b_refs, &dot_budget)
            .expect("adaptive dot batch");
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        black_box(&out.values);
        if iter >= 3 {
            dot_weave_times.push(ms);
        }
        if iter == 10 {
            dot_escalated = out.receipt.escalated_item_count();
            for (&got, &oracle) in out.values.iter().zip(&oracle_dots) {
                let rel = (got - oracle).abs() / oracle.abs().max(1.0);
                if rel > dot_max_rel {
                    dot_max_rel = rel;
                }
            }
        }
    }
    let dot_weave_ms = median_ms(dot_weave_times);
    println!(
        "[Bench 2: Krylov/Arnoldi Dots (B={n_dots}, n={n_len}, cancelling=16)] always-ReproAcc={repro_ms:.3} ms | rgweave={dot_weave_ms:.3} ms | speedup={:.2}x | escalated={dot_escalated}/{n_dots} | max_rel_err={dot_max_rel:.2e}",
        repro_ms / dot_weave_ms.max(1e-9),
    );
}
