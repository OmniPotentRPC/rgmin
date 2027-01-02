//! Hardware-aware adaptive precision batching for optimization, GP surrogates, and
//! Krylov/Arnoldi inner products backed by `rgweave` (`rgweave-ir`, `rgweave-plan`, `rgweave-rt`).
//!
//! Replaces fixed chunk-size and uniform-precision heuristics with:
//! - Live CPU/GPU topology probing ([`topology_par_chunk_len`]);
//! - Stage A contextual-bandit precision lowering paired with Stage B sparse per-item
//!   escalation (`F32/F64 -> EftSum2Dot2 -> ReproAcc / Binary128`) across batches of
//!   Gaussian-process covariance solves and Krylov orthogonalization dot products.

use std::sync::OnceLock;

use ndarray::Array1;
use rgsafemath_core::{ErrorBudget, FLAG_ALLOW_EMULATION, PrecisionTier};
use rgweave_plan::{PrecisionReceipt, TopologyProbe};
use rgweave_rt::{BatchExecutionOutput, Executor, ExecutorConfig};

use crate::error::{Error, Result};
use crate::gpmin::SquaredExponentialKernel;

static SHARED_EXECUTOR: OnceLock<Executor> = OnceLock::new();

/// Process-wide shared `rgweave` executor initialized once from live topology probing.
#[must_use]
pub fn shared_executor() -> &'static Executor {
    SHARED_EXECUTOR.get_or_init(Executor::default)
}

/// Derive a cache- and SIMD-aligned parallel vector chunk length (multiple of 8) from the
/// live `rgweave` CPU topology probe (`L2` cache capacity and vector lane width).
#[must_use]
pub fn topology_par_chunk_len() -> usize {
    let topo = TopologyProbe::detect();
    let Some(rank) = topo.ranks.first() else {
        return 4096;
    };
    let l2 = rank.host_cpu.l2_bytes.max(64 * 1024);
    // Keep two `f64` input slices (16 B/elem) inside one quarter of a core's L2 cache.
    let elems = (l2 / 4) / 16;
    let lanes = rank.host_cpu.f64_lanes.max(8);
    let aligned = (elems / lanes) * lanes;
    aligned.clamp(1024, 16_384)
}

/// Default adaptive precision budget for Krylov/Arnoldi inner products (`F64` fast pass,
/// sparse escalation up to `ReproAcc` for near-cancelling orthogonalization pairs).
#[must_use]
pub const fn default_krylov_dot_budget() -> ErrorBudget {
    ErrorBudget {
        max_rel_err: 1e-12,
        max_abs_err: f64::NAN,
        max_ulp: f64::NAN,
        min_tier: PrecisionTier::F64,
        max_tier: PrecisionTier::ReproAcc,
        max_rungs: 4,
        flags: FLAG_ALLOW_EMULATION,
    }
}

/// Default adaptive precision budget for GP covariance Cholesky solves (`F32` or `F64` fast pass
/// with sparse escalation up to `Binary128` for near-singular hyperparameter combinations).
#[must_use]
pub const fn default_gp_cholesky_budget() -> ErrorBudget {
    ErrorBudget {
        max_rel_err: 1e-8,
        max_abs_err: f64::NAN,
        max_ulp: f64::NAN,
        min_tier: PrecisionTier::F64,
        max_tier: PrecisionTier::Binary128,
        max_rungs: 4,
        flags: FLAG_ALLOW_EMULATION,
    }
}

/// Result of evaluating a batch of `(weight, scale, noise)` GP hyperparameter candidates.
#[derive(Clone, Debug)]
pub struct GpHyperparamGridResult {
    /// Solved weight vectors `alpha_b = K_b^{-1} y` for each candidate `(weight, scale, noise)`.
    pub alphas: Vec<Vec<f64>>,
    /// Data-fit quadratic forms `y^T alpha_b` computed with compensated reductions.
    pub data_fits: Vec<f64>,
    /// Full `rgweave` precision receipt recording any escalated ill-conditioned candidates.
    pub receipt: PrecisionReceipt,
}

/// Stateful `rgweave` solver batcher retaining bandit timing posteriors across optimization steps.
pub struct WeaveSolverBatcher {
    executor: Executor,
}

impl Default for WeaveSolverBatcher {
    fn default() -> Self {
        Self::new(ExecutorConfig::default())
    }
}

impl WeaveSolverBatcher {
    /// Construct a solver batcher with explicit [`ExecutorConfig`].
    #[must_use]
    pub fn new(config: ExecutorConfig) -> Self {
        Self {
            executor: Executor::new(config),
        }
    }

    /// Borrow the underlying [`Executor`].
    #[must_use]
    pub const fn executor(&self) -> &Executor {
        &self.executor
    }

    /// Execute a batch of inner products (e.g. Arnoldi orthogonalization or block-LOBPCG Ritz
    /// projections) with Stage A lowering and Stage B sparse escalation on cancelling pairs.
    pub fn batched_dot_adaptive(
        &self,
        a_rows: &[&[f64]],
        b_rows: &[&[f64]],
        budget: &ErrorBudget,
    ) -> Result<BatchExecutionOutput<Vec<f64>>> {
        self.executor
            .execute_batched_dot(a_rows, b_rows, budget)
            .map_err(|_| Error::GpMin {
                what: "rgweave batched dot execution failed",
            })
    }

    /// Solve a batch of symmetric positive-definite linear systems `A_b x_b = b_b` of order `dim`
    /// with Stage A lowering and Stage B sparse escalation only on ill-conditioned matrices.
    pub fn batched_spd_solve_adaptive(
        &self,
        a_batch: &[&[f64]],
        b_batch: &[&[f64]],
        dim: usize,
        budget: &ErrorBudget,
    ) -> Result<BatchExecutionOutput<Vec<Vec<f64>>>> {
        self.executor
            .execute_batched_cholesky(a_batch, b_batch, dim, budget)
            .map_err(|_| Error::GpMin {
                what: "rgweave batched Cholesky solve failed",
            })
    }

    /// Assemble and solve GP covariance systems `K(weight, scale, noise) alpha = y` across a
    /// grid of `(weight, scale, noise)` hyperparameter candidates in a single adaptive pass.
    pub fn evaluate_gp_hyperparam_grid(
        &self,
        xs: &[Array1<f64>],
        y: &[f64],
        candidates: &[(f64, f64, f64)],
        budget: &ErrorBudget,
    ) -> Result<GpHyperparamGridResult> {
        if xs.is_empty() {
            return Err(Error::GpMin {
                what: "GP hyperparameter grid requires at least one observation",
            });
        }
        let dim = xs[0].len();
        let m = xs.len() * (dim + 1);
        if y.len() != m {
            return Err(Error::GpMin {
                what: "GP observation vector y length mismatch",
            });
        }
        if candidates.is_empty() {
            let empty = self.batched_spd_solve_adaptive(&[], &[], m, budget)?;
            return Ok(GpHyperparamGridResult {
                alphas: Vec::new(),
                data_fits: Vec::new(),
                receipt: empty.receipt,
            });
        }

        let mut cov_storage: Vec<Vec<f64>> = Vec::with_capacity(candidates.len());
        for &(weight, scale, noise) in candidates {
            if !(weight.is_finite()
                && weight > 0.0
                && scale.is_finite()
                && scale > 0.0
                && noise.is_finite()
                && noise > 0.0)
            {
                return Err(Error::GpMin {
                    what: "GP hyperparameter candidates must be finite and positive",
                });
            }
            let kernel = SquaredExponentialKernel::new(weight, scale)?;
            cov_storage.push(kernel.assemble_regularized_flat(xs, dim, noise));
        }

        let a_slices: Vec<&[f64]> = cov_storage.iter().map(Vec::as_slice).collect();
        let b_slices: Vec<&[f64]> = vec![y; candidates.len()];
        let solved = self.batched_spd_solve_adaptive(&a_slices, &b_slices, m, budget)?;

        let data_fits: Vec<f64> = solved
            .values
            .iter()
            .map(|alpha| crate::vecops::dot_slice(y, alpha))
            .collect();

        Ok(GpHyperparamGridResult {
            alphas: solved.values,
            data_fits,
            receipt: solved.receipt,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topology_chunk_len_is_valid_multiple_of_8() {
        let chunk = topology_par_chunk_len();
        assert!(chunk >= 1024 && chunk <= 16_384);
        assert_eq!(chunk % 8, 0);
    }

    #[test]
    fn krylov_dot_batch_escalates_only_cancelling_vectors() {
        let batcher = WeaveSolverBatcher::default();
        let bad_indices = [4usize, 18, 43, 61];
        let mut a_vecs = Vec::with_capacity(64);
        let mut b_vecs = Vec::with_capacity(64);
        for i in 0..64usize {
            if bad_indices.contains(&i) {
                a_vecs.push(vec![1e16, 1.0, -1e16, 0.25, -0.25]);
                b_vecs.push(vec![1.0, 1.0, 1.0, 4.0, 4.0]);
            } else {
                a_vecs.push(vec![1.0, 2.0, 3.0, 4.0, (i as f64) * 0.1 + 1.0]);
                b_vecs.push(vec![1.0, 1.0, 1.0, 1.0, 1.0]);
            }
        }
        let a_refs: Vec<&[f64]> = a_vecs.iter().map(Vec::as_slice).collect();
        let b_refs: Vec<&[f64]> = b_vecs.iter().map(Vec::as_slice).collect();

        let out = batcher
            .batched_dot_adaptive(&a_refs, &b_refs, &default_krylov_dot_budget())
            .expect("adaptive dot batch should succeed");
        assert!(out.receipt.all_certified());
        assert_eq!(out.receipt.escalated_item_count(), bad_indices.len());
        for &idx in &bad_indices {
            assert!((out.values[idx] - 1.0).abs() < 1e-12);
            assert!(out.receipt.items[idx].final_tier > PrecisionTier::F64);
        }
    }

    #[test]
    fn gp_hyperparam_grid_solves_stiff_and_regular_candidates() {
        let batcher = WeaveSolverBatcher::default();
        let xs = vec![
            Array1::from_vec(vec![0.0, 0.0, 0.0]),
            Array1::from_vec(vec![0.2, 0.1, -0.05]),
            Array1::from_vec(vec![0.45, -0.1, 0.15]),
            Array1::from_vec(vec![0.451, -0.099, 0.151]),
        ];
        let m = xs.len() * 4;
        let y: Vec<f64> = (0..m).map(|i| ((i + 1) as f64) * 0.1 - 0.5).collect();
        let candidates = vec![
            (1.0, 0.4, 1e-2),
            (1.5, 0.5, 5e-3),
            (2.0, 1.8, 1e-6), // near-singular closely-spaced points + tiny noise
            (1.0, 0.3, 1e-2),
        ];
        let budget = ErrorBudget {
            max_rel_err: 1e-6,
            max_abs_err: f64::NAN,
            max_ulp: f64::NAN,
            min_tier: PrecisionTier::F32,
            max_tier: PrecisionTier::Binary128,
            max_rungs: 5,
            flags: FLAG_ALLOW_EMULATION,
        };
        let res = batcher
            .evaluate_gp_hyperparam_grid(&xs, &y, &candidates, &budget)
            .expect("GP hyperparameter grid should succeed");
        assert!(res.receipt.all_certified());
        assert_eq!(res.alphas.len(), candidates.len());
        assert!(res.data_fits.iter().all(|v| v.is_finite()));
    }
}
