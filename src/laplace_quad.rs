//! General `d`-dimensional Laplace-anchored numerical integration combining
//! adaptive Split-Laplace / Rue INLA CCD quadrature, Pareto-Smoothed Importance
//! Sampling (PSIS, Vehtari et al. 2024), and Neal (2003) random-direction
//! doubling slice MCMC with Meng & Wong (1996) optimal bridge sampling.
//!
//! For any unnormalized smooth log-density `ℓ: ℝ^d → ℝ` supported on a box
//! `Ω = ∏_{i=1}^d [a_i, b_i]`, the target normalizing integral is
//!
//! ```text
//! Z = ∫_Ω exp(ℓ(x)) dx = Z_Lap · C_dyn,
//! ```
//!
//! where `Z_Lap = (2π)^{d/2} (det H_MAP)^{-1/2} exp(ℓ(x_MAP))` is the local
//! Laplace baseline at the mode `x_MAP` with observed information
//! `H_MAP = -∇²ℓ(x_MAP)`, and `C_dyn = Z / Z_Lap` is the non-Gaussian integral
//! correction evaluated through a self-diagnosing three-tier hierarchy:
//!
//! 1. **Tier 1 (Deterministic Laplace Quadrature)**:
//!    - For `d = 1`: Split-Laplace core (`±c σ` with `c = √(-2 ln tol)` linear
//!      Gauss–Legendre via [`crate::quadrature::gauss_legendre`] with adaptive
//!      order doubling and optional interior seams) paired with arctan far tails.
//!    - For `d ≥ 2`: Rue et al. (2009, §6.5) INLA Central Composite Design
//!      (CCD / axial) quadrature in standardized eigen-coordinates
//!      `x = x_MAP + U Λ^{-1/2} z`.
//! 2. **Tier 2 (`d`-dimensional PSIS-Laplace)**: heavy-tailed multivariate
//!    Student-`t_ν` proposal around `(x_MAP, s² H_MAP^{-1})` with Zhang &
//!    Stephens (2009) / Vehtari et al. (2024) Generalized Pareto upper-tail
//!    shape `k̂`, PSIS tail smoothing, and Kish effective sample size (`ESS`).
//! 3. **Tier 3 (`d`-dimensional Slice MCMC + Meng–Wong Bridge Sampling)**:
//!    random-direction Neal (2003) Algorithm 4 doubling slice sampler paired
//!    with Meng & Wong (1996) iterative optimal bridge sampling (centered on
//!    the MCMC empirical mean and covariance per Gronau et al. 2020) plus
//!    Frühwirth–Schnatter (2004) relative RMSE and posterior moments.

use core::f64::consts::PI;
use thiserror::Error;

use rgsafemath_core::{
    SpdFactor, StorageOrder, atan_certified, cbrt_certified, cos_certified, exp_certified,
    expm1_certified, ln_certified, ln_gamma_certified, ln1p_certified, pow_certified,
    tan_certified,
};

use crate::quadrature::{CentralComposite, QuadratureError, gauss_legendre};

// ---------------------------------------------------------------------------
// Machine-precision and published algorithm constants (zero bare magic literals)
// ---------------------------------------------------------------------------

/// Machine-precision floor for positive denominators and clamping.
const EPS: f64 = f64::EPSILON;
/// Tight numerical equality tolerance (`64 ε_mach ≈ 1.4e-14`).
const EPS_TIGHT: f64 = 64.0 * EPS;
/// Optimal relative step for 2nd-order central first differences (`ε_mach^{1/3}`).
fn fd_grad_step(scale: f64) -> f64 {
    cbrt_certified(EPS) * scale
}
/// Optimal relative step for 2nd-order central second differences (`ε_mach^{1/4}`).
fn fd_hess_step(scale: f64) -> f64 {
    pow_certified(EPS, 0.25) * scale
}
/// Minimum safe positive number to guard divisions and logarithms against underflow.
const TINY: f64 = 1.0e-30;
/// Initial Cholesky jitter relative to matrix scale (`ε_mach^{3/4}`).
fn cholesky_init_jitter(scale: f64) -> f64 {
    pow_certified(EPS, 0.75) * scale
}
/// Maximum Cholesky jitter relative to matrix scale (`ε_mach^{1/4}`).
fn cholesky_max_jitter(scale: f64) -> f64 {
    pow_certified(EPS, 0.25) * scale
}

/// Zhang & Stephens (2009, Technometrics 51(3), eq. 4) empirical-Bayes GPD prior scale.
const ZHANG_STEPHENS_PRIOR: f64 = 3.0;
/// Zhang & Stephens (2009) base quadrature grid size `m = 30 + floor(√n)`.
const ZHANG_STEPHENS_BASE_GRID: usize = 30;
/// Vehtari et al. (2024, JMLR 25(72), §3.2) GPD shrinkage prior weight `n_prior = 10`.
const VEHTARI_GPD_PRIOR_STRENGTH: f64 = 10.0;
/// Vehtari et al. (2024, §3.2) weakly informative GPD prior shape `k_prior = 0.5`.
const VEHTARI_GPD_PRIOR_K: f64 = 0.5;
/// Vehtari et al. (2024, §3.1) tail fraction `min(n / 5, 3 √n)`.
const VEHTARI_TAIL_FRACTION_DENOM: usize = 5;
const VEHTARI_TAIL_SQRT_MULT: f64 = 3.0;
const VEHTARI_MIN_TAIL_SAMPLES: usize = 8;

/// Nocedal & Wright (eq. 3.6a) Armijo sufficient-increase constant `c_1 = 1e-4`.
const ARMIJO_C1: f64 = 1.0e-4;
/// Maximum damped BFGS ascent iterations for mode location.
const BFGS_MAX_ITERS: usize = 80;
/// Maximum Armijo backtracking halvings (`2^{-24} < ε_mach^{1/2}`).
const ARMIJO_MAX_BACKTRACKS: usize = 24;
/// Coarse bracket-scan resolution for 1D mode initialization.
const SCAN_1D_INTERVALS: usize = 48;

/// Neal (2003, Ann. Stat. 31(3), §4) whitened initial slice bracket width (in `σ` units).
const NEAL_SLICE_WIDTH_SIGMA: f64 = 2.5;
/// Maximum Neal Algorithm 4 doubling steps (`2^{12} = 4096 σ` bracket expansion).
const NEAL_SLICE_MAX_DOUBLINGS: usize = 12;
/// Maximum Neal slice shrinkage iterations (`2^{-53} < ε_mach`).
const NEAL_SLICE_MAX_SHRINK: usize = 56;
/// Maximum Meng & Wong (1996) fixed-point bridge iterations.
const MENG_WONG_MAX_ITERS: usize = 100;
/// Maximum lag-1 MCMC autocorrelation cap in Frühwirth–Schnatter (2004) variance inflation.
const BRIDGE_ACF1_CAP: f64 = 0.9;
/// Highest dimension for `2^d` factorial corners in Rue (2009) INLA CCD (`2^5 = 32`).
const INLA_CCD_MAX_CORNER_DIM: usize = 5;

/// Errors returned by [`integrate_laplace_nd`], [`integrate_laplace_nd_at_mode`],
/// and [`integrate_laplace_1d`].
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum LaplaceQuadError {
    /// Dimension must be at least one.
    #[error("dimension must be at least one")]
    EmptyDimension,
    /// Input slices disagreed in length or contained non-finite / inverted bounds.
    #[error("invalid bounds or mismatched slice lengths: {0}")]
    InvalidBounds(&'static str),
    /// A configuration parameter lay outside its valid domain.
    #[error("invalid Laplace quadrature option: {0}")]
    InvalidOption(&'static str),
    /// The log-target returned non-finite values across the search region.
    #[error("log-target was non-finite across the search region")]
    NonFiniteTarget,
    /// Observed information matrix could not be Cholesky-factored even after jitter.
    #[error("observed information matrix was not positive definite even after jittering")]
    SingularHessian,
    /// Underlying Gauss–Legendre rule construction failed.
    #[error("quadrature rule error: {0}")]
    Quadrature(#[from] QuadratureError),
}

/// Execution tier chosen by the adaptive Laplace-to-MCMC gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DynamicTier {
    /// 1D Split-Laplace core + arctan tail Gauss–Legendre quadrature.
    SplitLaplace,
    /// Multidimensional Rue (2009) INLA CCD / axial quadrature.
    InlaCcd,
    /// Multivariate Student-`t` PSIS-Laplace importance sampling (`k̂ ≤ threshold`).
    PsisLaplace,
    /// Neal (2003) random-direction doubling slice MCMC + Meng–Wong bridge sampling.
    SliceBridgeMcmc,
}

impl DynamicTier {
    /// Short stable ASCII identifier for tables, logs, and serialized reports.
    pub fn as_str(self) -> &'static str {
        match self {
            DynamicTier::SplitLaplace => "split-laplace",
            DynamicTier::InlaCcd => "inla-ccd",
            DynamicTier::PsisLaplace => "psis-laplace",
            DynamicTier::SliceBridgeMcmc => "slice-bridge",
        }
    }
}

/// Configuration for [`integrate_laplace_nd`], [`integrate_laplace_nd_at_mode`],
/// and [`integrate_laplace_1d`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct LaplaceQuadOptions {
    /// Degrees of freedom `ν ≥ 2` of the multivariate Student-`t` proposal.
    pub student_t_df: usize,
    /// Scale inflation factor `s > 0` applied to `H_MAP^{-1/2}` for proposals.
    pub proposal_scale: f64,
    /// Number of importance draws for Tier 2 PSIS-Laplace.
    pub psis_samples: usize,
    /// Number of burn-in iterations for Tier 3 Neal doubling slice MCMC.
    pub slice_burnin: usize,
    /// Number of retained posterior draws for Tier 3 slice MCMC.
    pub slice_samples: usize,
    /// Number of proposal draws for Meng–Wong optimal bridge sampling.
    pub bridge_proposal_samples: usize,
    /// Vehtari et al. (2024) PSIS Pareto shape reliability cutoff (default `0.7`).
    pub k_hat_threshold: f64,
    /// Refinement gap threshold `|ln C_fine - ln C_coarse|` for Tier 1 acceptance.
    pub quad_refinement_tol: f64,
    /// Initial Gauss–Legendre order per 1D Split-Laplace sub-interval (doubled adaptively).
    pub gl_initial_order: usize,
    /// Maximum Gauss–Legendre order per 1D Split-Laplace sub-interval.
    pub gl_max_order: usize,
    /// Number of bridge-RRMSE standard deviations required for `d ≥ 2` Tier 1 agreement.
    pub bridge_agreement_sigmas: f64,
    /// Deterministic PRNG seed for PSIS, slice MCMC, and bridge sampling.
    pub seed: u64,
    /// Optional 1D interior seam points (e.g. a barrier top `0.0`) respected by Split-Laplace.
    pub breakpoints_1d: Vec<f64>,
    /// Include `2^d` factorial corners in INLA CCD when `2 ≤ d ≤ 5`.
    pub include_ccd_corners: bool,
}

impl Default for LaplaceQuadOptions {
    fn default() -> Self {
        Self {
            student_t_df: 5,
            proposal_scale: 1.15,
            psis_samples: 256,
            slice_burnin: 256,
            slice_samples: 1024,
            bridge_proposal_samples: 1024,
            k_hat_threshold: 0.7,
            quad_refinement_tol: 1.0e-6,
            gl_initial_order: 12,
            gl_max_order: 48,
            bridge_agreement_sigmas: 3.0,
            seed: 0x51a7_2026,
            breakpoints_1d: Vec::new(),
            include_ccd_corners: true,
        }
    }
}

impl LaplaceQuadOptions {
    /// Set optional 1D domain seam breakpoints (e.g., `[0.0]` for piecewise barrier continuations).
    pub fn with_breakpoints_1d(mut self, breaks: Vec<f64>) -> Self {
        self.breakpoints_1d = breaks;
        self
    }

    /// Set the deterministic PRNG seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set the sample budgets for PSIS, slice MCMC, and bridge sampling.
    pub fn with_sample_counts(mut self, psis: usize, slice_burnin: usize, slice: usize) -> Self {
        self.psis_samples = psis;
        self.slice_burnin = slice_burnin;
        self.slice_samples = slice;
        self.bridge_proposal_samples = slice;
        self
    }

    /// Set the 1D Split-Laplace Gauss–Legendre refinement tolerance.
    pub fn with_quad_refinement_tol(mut self, tol: f64) -> Self {
        self.quad_refinement_tol = tol;
        self
    }

    fn validate(&self) -> Result<(), LaplaceQuadError> {
        if self.student_t_df < 2 {
            return Err(LaplaceQuadError::InvalidOption("student_t_df must be >= 2"));
        }
        if !(self.proposal_scale > 0.0 && self.proposal_scale.is_finite()) {
            return Err(LaplaceQuadError::InvalidOption(
                "proposal_scale must be positive finite",
            ));
        }
        if self.psis_samples < 16 || self.slice_samples < 32 || self.bridge_proposal_samples < 32 {
            return Err(LaplaceQuadError::InvalidOption(
                "psis_samples >= 16 and slice/bridge samples >= 32 required",
            ));
        }
        if !(self.k_hat_threshold > 0.0 && self.k_hat_threshold.is_finite()) {
            return Err(LaplaceQuadError::InvalidOption(
                "k_hat_threshold must be positive finite",
            ));
        }
        if !(self.quad_refinement_tol > 0.0 && self.quad_refinement_tol.is_finite()) {
            return Err(LaplaceQuadError::InvalidOption(
                "quad_refinement_tol must be positive finite",
            ));
        }
        if self.gl_initial_order < 4 || self.gl_max_order < self.gl_initial_order {
            return Err(LaplaceQuadError::InvalidOption(
                "gl_initial_order >= 4 and gl_max_order >= gl_initial_order required",
            ));
        }
        if !(self.bridge_agreement_sigmas > 0.0 && self.bridge_agreement_sigmas.is_finite()) {
            return Err(LaplaceQuadError::InvalidOption(
                "bridge_agreement_sigmas must be positive finite",
            ));
        }
        Ok(())
    }
}

/// Complete output and diagnostics of a `d`-dimensional Laplace/PSIS/Slice-Bridge integration.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct LaplaceQuadEstimate {
    /// Target dimension `d`.
    pub dim: usize,
    /// Located or supplied Laplace mode `x_MAP ∈ ℝ^d`.
    pub mode: Vec<f64>,
    /// Unnormalized log-density at the mode `ℓ(x_MAP)`.
    pub log_target_at_mode: f64,
    /// Log determinant of the observed information matrix `ln det H_MAP`.
    pub log_det_hessian: f64,
    /// Nonsingular Laplace baseline `ln Z_Lap = (d/2) ln(2π) - ½ ln det H_MAP + ℓ(x_MAP)`.
    pub log_z_laplace: f64,
    /// Tier 1 deterministic `ln(Z / Z_Lap)` (1D Split-Laplace or `d`-dim INLA CCD).
    pub log_c_deterministic: f64,
    /// Tier 1 refinement / axial-vs-CCD discrepancy.
    pub deterministic_gap: f64,
    /// Tier 2 `d`-dim Student-`t` PSIS-Laplace `ln(Z_PSIS / Z_Lap)`.
    pub log_c_psis: f64,
    /// Monte Carlo standard error estimate on `ln C_PSIS`.
    pub psis_mc_se: f64,
    /// Vehtari et al. (2024) Generalized Pareto tail shape `k̂`.
    pub psis_k_hat: f64,
    /// Kish effective sample size of the PSIS importance weights.
    pub psis_ess: f64,
    /// Tier 3 Meng–Wong optimal bridge sampling `ln(Z_Bridge / Z_Lap)` from slice MCMC draws.
    pub log_c_bridge: f64,
    /// Frühwirth–Schnatter (2004) approximate relative RMSE of `C_Bridge`.
    pub bridge_rrmse: f64,
    /// Empirical posterior mean vector `E_π[x] ∈ ℝ^d` from slice MCMC draws.
    pub posterior_mean: Vec<f64>,
    /// Empirical per-coordinate posterior standard deviations `√Var_π[x_i]`.
    pub posterior_std: Vec<f64>,
    /// Empirical per-coordinate skewness `γ_1(x_i)`.
    pub posterior_skewness: Vec<f64>,
    /// Empirical per-coordinate excess kurtosis `γ_2(x_i)`.
    pub posterior_excess_kurtosis: Vec<f64>,
    /// Selected dynamic log correction `ln C_dyn`.
    pub log_c_dynamic: f64,
    /// Final dynamic log normalizing constant `ln Z_dyn = ln Z_Lap + ln C_dyn`.
    pub log_z_dynamic: f64,
    /// Tier selected by the adaptive gate.
    pub tier: DynamicTier,
}

/// Deterministic xoshiro256** PRNG (bit-identical across platforms and MPI ranks).
#[derive(Debug, Clone)]
struct Xoshiro256 {
    s: [u64; 4],
}

impl Xoshiro256 {
    fn from_seed(mut seed: u64) -> Self {
        let mut s = [0u64; 4];
        for slot in &mut s {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            *slot = z ^ (z >> 31);
        }
        Self { s }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    fn uniform(&mut self) -> f64 {
        let v = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        v.clamp(EPS, 1.0 - EPS)
    }

    #[inline]
    fn normal(&mut self) -> f64 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        (-2.0 * ln_certified(u1)).sqrt() * cos_certified(2.0 * PI * u2)
    }

    fn mv_student_t(&mut self, loc: &[f64], cov_chol: &[f64], nu: usize) -> Vec<f64> {
        let d = loc.len();
        let mut chi2 = 0.0;
        for _ in 0..nu {
            let g = self.normal();
            chi2 += g * g;
        }
        let scale = (nu as f64 / chi2.max(TINY)).sqrt();
        let z: Vec<f64> = (0..d).map(|_| self.normal() * scale).collect();
        let mut out = loc.to_vec();
        for i in 0..d {
            let mut acc = 0.0;
            for j in 0..=i {
                acc += cov_chol[i * d + j] * z[j];
            }
            out[i] += acc;
        }
        out
    }

    fn random_unit_direction(&mut self, d: usize) -> Vec<f64> {
        if d == 1 {
            return vec![1.0];
        }
        let min_norm = EPS.sqrt();
        loop {
            let mut v: Vec<f64> = (0..d).map(|_| self.normal()).collect();
            let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if nrm > min_norm {
                for x in &mut v {
                    *x /= nrm;
                }
                return v;
            }
        }
    }
}

fn log_sum_exp(xs: &[f64]) -> f64 {
    rgsafemath_core::log_sum_exp_certified(xs)
}

/// Shifts tried, in order, when a covariance or a Hessian is not positive definite.
///
/// The first shift is zero. The rest start at [`cholesky_init_jitter`] and grow
/// by ten until [`cholesky_max_jitter`]. The scale is at least one, so the
/// shifts of a small matrix are absolute.
fn jitter_shifts(a: &[f64]) -> Vec<f64> {
    let scale = a.iter().copied().map(f64::abs).fold(1.0_f64, f64::max);
    let mut shifts = vec![0.0];
    let mut jitter = cholesky_init_jitter(scale);
    let max_jitter = cholesky_max_jitter(scale);
    while jitter.is_finite() && jitter <= max_jitter {
        shifts.push(jitter);
        jitter *= 10.0;
    }
    shifts
}

/// Factor of `A`, shifted by the first entry of [`jitter_shifts`] that makes it
/// positive definite. [`SpdFactor::shift`] is that entry.
fn factor_with_jitter(a: &[f64], d: usize) -> Option<SpdFactor> {
    let shifts = jitter_shifts(a);
    SpdFactor::factor_with_shifts(a, d, StorageOrder::RowMajor, &shifts).ok()
}

/// Solve `L y = b` for lower-triangular `L` (`d × d` row-major).
fn solve_lower(l: &[f64], b: &[f64], d: usize) -> Vec<f64> {
    let mut y = vec![0.0; d];
    for i in 0..d {
        let mut acc = crate::vecops::Acc::from_value(b[i]);
        for j in 0..i {
            acc.sub_prod(l[i * d + j], y[j]);
        }
        y[i] = acc.value() / l[i * d + i];
    }
    y
}

/// Lower triangle of the Cholesky factor of `H^{-1}`.
///
/// The inverse is factored on the same jitter ladder as `H`. Where every shift
/// fails, the diagonal holds `sqrt(max(H^{-1}_{ii}, eps^{3/4}))`, so a sampler
/// still has a scale. An inverse that overflows is an error.
fn covariance_lower(h: &SpdFactor) -> Result<Vec<f64>, LaplaceQuadError> {
    let d = h.dimension();
    let sigma = h.inverse().map_err(|_| LaplaceQuadError::SingularHessian)?;
    if let Some(factor) = factor_with_jitter(&sigma, d) {
        return Ok(factor.lower(StorageOrder::RowMajor));
    }
    let floor = pow_certified(EPS, 0.75);
    let mut diag = vec![0.0; d * d];
    for i in 0..d {
        diag[i * d + i] = sigma[i * d + i].max(floor).sqrt();
    }
    Ok(diag)
}

/// Log density of the `d`-dimensional multivariate Student-`t(df = nu, loc, Sigma)`
/// distribution at `x`, given the lower-triangular Cholesky factor `cov_chol` of `Sigma`.
pub fn log_mv_student_t_density(x: &[f64], loc: &[f64], cov_chol: &[f64], nu: f64) -> f64 {
    let d = x.len();
    if d == 0
        || loc.len() != d
        || d.checked_mul(d) != Some(cov_chol.len())
        || !(nu > 0.0 && nu.is_finite())
    {
        return f64::NEG_INFINITY;
    }
    let delta: Vec<f64> = x.iter().zip(loc).map(|(&xi, &mi)| xi - mi).collect();
    if (0..d).any(|i| !(cov_chol[i * d + i] > 0.0 && cov_chol[i * d + i].is_finite())) {
        return f64::NEG_INFINITY;
    }
    let y = solve_lower(cov_chol, &delta, d);
    let quad: f64 = y.iter().map(|v| v * v).sum();
    let log_det_half: f64 = (0..d).map(|i| ln_certified(cov_chol[i * d + i])).sum();
    let df = d as f64;
    ln_gamma_certified(0.5 * (nu + df))
        - ln_gamma_certified(0.5 * nu)
        - 0.5 * df * ln_certified(nu * PI)
        - log_det_half
        - 0.5 * (nu + df) * ln1p_certified(quad / nu)
}

/// Zhang & Stephens (2009) empirical-Bayes / profile-likelihood GPD tail-shape
/// estimator `(k̂, σ̂)` on ascending positive tail exceedances `x_0 ≤ ... ≤ x_{m-1}`
/// (Vehtari et al. 2024, JMLR 25, Section 3.2).
pub fn fit_gpd_zhang_stephens(exceedances_asc: &[f64]) -> (f64, f64) {
    let n = exceedances_asc.len();
    if n < 5 {
        return (f64::INFINITY, f64::NAN);
    }
    if exceedances_asc
        .windows(2)
        .any(|w| !(w[0].is_finite() && w[0] <= w[1]))
    {
        return (f64::INFINITY, f64::NAN);
    }
    let x_max = exceedances_asc[n - 1];
    let x_q25 = exceedances_asc[n / 4].max(TINY);
    if !x_max.is_finite() {
        return (f64::INFINITY, f64::NAN);
    }
    if x_max <= 0.0 {
        return (0.0, 1.0);
    }
    let m_grid: usize = ZHANG_STEPHENS_BASE_GRID + (n as f64).sqrt().floor() as usize;
    let mut b_vals = Vec::with_capacity(m_grid);
    let mut l_vals = Vec::with_capacity(m_grid);
    for j in 1..=m_grid {
        let theta = 1.0 / x_max
            + (1.0 - (m_grid as f64 / (j as f64 - 0.5)).sqrt()) / (ZHANG_STEPHENS_PRIOR * x_q25);
        let mut k_sum = 0.0;
        let mut valid = true;
        for &x in exceedances_asc {
            let arg = 1.0 - theta * x;
            if !(arg > EPS && arg.is_finite()) {
                valid = false;
                break;
            }
            k_sum += ln_certified(arg);
        }
        if !valid {
            continue;
        }
        let k_hat = k_sum / n as f64;
        if k_hat.abs() < pow_certified(EPS, 0.75) || theta.abs() < TINY {
            continue;
        }
        let sigma = -k_hat / theta;
        if !(sigma > 0.0 && sigma.is_finite()) {
            continue;
        }
        let ll = -(n as f64) * (ln_certified(sigma) + k_hat + 1.0);
        if ll.is_finite() {
            b_vals.push(theta);
            l_vals.push(ll);
        }
    }
    if b_vals.is_empty() {
        return (f64::INFINITY, f64::NAN);
    }
    let l_max = l_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut w_sum = 0.0;
    let mut theta_est = 0.0;
    for (&th, &ll) in b_vals.iter().zip(&l_vals) {
        let w = exp_certified(ll - l_max);
        w_sum += w;
        theta_est += w * th;
    }
    theta_est /= w_sum.max(TINY);
    let k_raw = exceedances_asc
        .iter()
        .map(|&x| ln_certified((1.0 - theta_est * x).max(EPS)))
        .sum::<f64>()
        / n as f64;
    let k_hat = (n as f64 * k_raw + VEHTARI_GPD_PRIOR_STRENGTH * VEHTARI_GPD_PRIOR_K)
        / (n as f64 + VEHTARI_GPD_PRIOR_STRENGTH);
    let sigma = if theta_est.abs() > TINY {
        (-k_raw / theta_est).abs().max(TINY)
    } else {
        x_max * 0.5
    };
    (k_hat, sigma)
}

fn kish_ess_from_log_w(log_w: &[f64]) -> f64 {
    let lse = log_sum_exp(log_w);
    if !lse.is_finite() {
        return 0.0;
    }
    let sum_sq: f64 = log_w
        .iter()
        .filter(|v| v.is_finite())
        .map(|&v| exp_certified(2.0 * (v - lse)))
        .sum();
    if sum_sq > 0.0 { 1.0 / sum_sq } else { 0.0 }
}

/// Apply Vehtari et al. (2024) PSIS upper-tail smoothing to raw log-importance
/// weights. Returns `(smoothed_log_weights, k_hat, ess)`.
pub fn psis_smooth_log_weights(raw_log_w: &[f64]) -> (Vec<f64>, f64, f64) {
    let n = raw_log_w.len();
    if n == 0 {
        return (Vec::new(), 0.0, 0.0);
    }
    let max_lw = raw_log_w
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    if !max_lw.is_finite() {
        return (vec![f64::NEG_INFINITY; n], f64::INFINITY, 0.0);
    }
    let mut order: Vec<usize> = (0..n).filter(|&i| raw_log_w[i].is_finite()).collect();
    order.sort_by(|&a, &b| raw_log_w[a].total_cmp(&raw_log_w[b]));
    let n_fin = order.len();
    if n_fin < VEHTARI_MIN_TAIL_SAMPLES + 2 {
        let mut out = raw_log_w.to_vec();
        for v in &mut out {
            if !v.is_finite() {
                *v = f64::NEG_INFINITY;
            }
        }
        let ess = kish_ess_from_log_w(&out);
        return (out, 0.0, ess);
    }
    let m_tail = ((n_fin / VEHTARI_TAIL_FRACTION_DENOM)
        .min((VEHTARI_TAIL_SQRT_MULT * (n_fin as f64).sqrt()).floor() as usize))
    .max(VEHTARI_MIN_TAIL_SAMPLES)
    .min(n_fin - 2);
    let cut_idx = n_fin - m_tail;
    let lw_cut = raw_log_w[order[cut_idx - 1]];
    let exceed: Vec<f64> = order[cut_idx..]
        .iter()
        .map(|&i| expm1_certified(raw_log_w[i] - lw_cut))
        .collect();
    let (k_hat, sigma) = fit_gpd_zhang_stephens(&exceed);
    let mut smoothed = raw_log_w.to_vec();
    for v in &mut smoothed {
        if !v.is_finite() {
            *v = f64::NEG_INFINITY;
        }
    }
    let k_small_tol = cbrt_certified(EPS);
    if sigma > 0.0 && sigma.is_finite() && k_hat.is_finite() {
        for (rank, &orig_idx) in order[cut_idx..].iter().enumerate() {
            let p = (rank as f64 + 0.5) / m_tail as f64;
            let neg_log1mp = -ln1p_certified(-p);
            let q = if k_hat.abs() < k_small_tol {
                sigma * neg_log1mp
            } else {
                sigma * expm1_certified(k_hat * neg_log1mp) / k_hat
            };
            let lw_new = (lw_cut + ln_certified(1.0 + q.max(0.0))).min(max_lw);
            if lw_new.is_finite() {
                smoothed[orig_idx] = lw_new;
            }
        }
    }
    let ess = kish_ess_from_log_w(&smoothed);
    (smoothed, k_hat, ess)
}

/// Meng & Wong (1996, Statistica Sinica 6:831) optimal iterative bridge sampling
/// estimator `(ln Z, relative_rmse)` given unnormalized log-target and proposal
/// log-density values on posterior draws and proposal draws.
pub fn bridge_sampling_log_z(
    post_log_p: &[f64],
    post_log_q: &[f64],
    prop_log_p: &[f64],
    prop_log_q: &[f64],
    init_log_z: f64,
) -> (f64, f64) {
    let n1 = post_log_p.len();
    let n2 = prop_log_p.len();
    if n1 == 0 || n2 == 0 || post_log_q.len() != n1 || prop_log_q.len() != n2 {
        return (init_log_z, f64::INFINITY);
    }
    let s1 = n1 as f64 / (n1 + n2) as f64;
    let s2 = n2 as f64 / (n1 + n2) as f64;
    let ls1 = ln_certified(s1);
    let ls2 = ln_certified(s2);

    let l1: Vec<f64> = post_log_p
        .iter()
        .zip(post_log_q)
        .map(|(&lp, &lq)| lp - lq)
        .collect();
    let l2: Vec<f64> = prop_log_p
        .iter()
        .zip(prop_log_q)
        .map(|(&lp, &lq)| lp - lq)
        .collect();

    let conv_tol = pow_certified(EPS, 0.75);
    let shift = init_log_z;
    let mut r = 0.0_f64;
    let mut converged = false;
    for _ in 0..MENG_WONG_MAX_ITERS {
        let num_terms: Vec<f64> = l2
            .iter()
            .filter(|v| v.is_finite())
            .map(|&lv| (lv - shift) - log_sum_exp(&[ls1 + (lv - shift), ls2 + r]))
            .collect();
        let den_terms: Vec<f64> = l1
            .iter()
            .filter(|v| v.is_finite())
            .map(|&lv| -log_sum_exp(&[ls1 + (lv - shift), ls2 + r]))
            .collect();
        if num_terms.is_empty() || den_terms.is_empty() {
            return (init_log_z, f64::INFINITY);
        }
        let log_num = log_sum_exp(&num_terms) - ln_certified(n2 as f64);
        let log_den = log_sum_exp(&den_terms) - ln_certified(n1 as f64);
        let r_new = log_num - log_den;
        if !r_new.is_finite() {
            return (init_log_z, f64::INFINITY);
        }
        let diff = (r_new - r).abs();
        r = r_new;
        if diff < conv_tol {
            converged = true;
            break;
        }
    }
    let log_z = shift + r;
    if !converged || !log_z.is_finite() {
        return (
            if log_z.is_finite() { log_z } else { init_log_z },
            f64::INFINITY,
        );
    }

    // Frühwirth–Schnatter (2004) relative RMSE with lag-1 MCMC autocorrelation factor
    let f1: Vec<f64> = l2
        .iter()
        .map(|&lv| {
            if lv.is_finite() {
                exp_certified((lv - log_z) - log_sum_exp(&[ls1 + (lv - log_z), ls2]))
            } else {
                0.0
            }
        })
        .collect();
    let f2: Vec<f64> = l1
        .iter()
        .map(|&lv| {
            if lv.is_finite() {
                exp_certified(-log_sum_exp(&[ls1 + (lv - log_z), ls2]))
            } else {
                0.0
            }
        })
        .collect();
    let mean_f1 = f1.iter().sum::<f64>() / n2 as f64;
    let var_f1 = f1.iter().map(|&v| (v - mean_f1).powi(2)).sum::<f64>() / n2.max(2) as f64;
    let mean_f2 = f2.iter().sum::<f64>() / n1 as f64;
    let var_f2 = f2.iter().map(|&v| (v - mean_f2).powi(2)).sum::<f64>() / n1.max(2) as f64;
    let mut acf1 = 0.0;
    if var_f2 > 0.0 && n1 > 4 {
        let cov1: f64 = f2
            .windows(2)
            .map(|w| (w[0] - mean_f2) * (w[1] - mean_f2))
            .sum::<f64>()
            / (n1 - 1) as f64;
        acf1 = (cov1 / var_f2).clamp(-BRIDGE_ACF1_CAP, BRIDGE_ACF1_CAP);
    }
    let tau_int = (1.0 + acf1) / (1.0 - acf1);
    let re2 = var_f1 / (mean_f1 * mean_f1 * n2 as f64).max(TINY)
        + tau_int * var_f2 / (mean_f2 * mean_f2 * n1 as f64).max(TINY);
    (log_z, re2.max(0.0).sqrt())
}

/// Eigenvalues and row-major eigenvectors of a small symmetric Hessian.
/// Column `j` belongs to eigenvalue `j`.
fn jacobi_eigh(a: &[f64], d: usize) -> Result<(Vec<f64>, Vec<f64>), LaplaceQuadError> {
    let (values, vectors) = crate::small_eigen::jacobi_spectrum(a, d);
    if values.iter().any(|value| value.is_nan()) {
        return Err(LaplaceQuadError::NonFiniteTarget);
    }
    Ok((values, vectors))
}

fn in_box(x: &[f64], lower: &[f64], upper: &[f64]) -> bool {
    x.iter()
        .zip(lower)
        .zip(upper)
        .all(|((&xi, &lo), &hi)| xi > lo && xi < hi)
}

/// Golden-section (1D) / damped finite-difference BFGS (`d ≥ 2`) mode finder on `Ω = ∏ [a_i, b_i]`.
fn find_mode_and_hessian<F>(
    log_target: &F,
    lower: &[f64],
    upper: &[f64],
    seed: &[f64],
) -> Result<(Vec<f64>, f64, Vec<f64>), LaplaceQuadError>
where
    F: Fn(&[f64]) -> f64,
{
    let d = lower.len();
    let interior_margin = pow_certified(EPS, 0.75);
    let mut x: Vec<f64> = seed
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let span = upper[i] - lower[i];
            s.clamp(
                lower[i] + interior_margin * span,
                upper[i] - interior_margin * span,
            )
        })
        .collect();

    if d == 1 {
        let e_lo = lower[0];
        let e_hi = upper[0];
        let mut best_e = x[0];
        let mut best_l = log_target(&[best_e]);
        for i in 0..=SCAN_1D_INTERVALS {
            let e = e_lo + (e_hi - e_lo) * (i as f64 / SCAN_1D_INTERVALS as f64);
            let l = log_target(&[e]);
            if l.is_finite() && (!best_l.is_finite() || l > best_l) {
                best_l = l;
                best_e = e;
            }
        }
        if !best_l.is_finite() {
            return Err(LaplaceQuadError::NonFiniteTarget);
        }
        let step = (e_hi - e_lo) / SCAN_1D_INTERVALS as f64;
        let mut a = (best_e - 2.0 * step).max(e_lo);
        let mut b = (best_e + 2.0 * step).min(e_hi);
        let phi = 0.5 * (1.0 + 5.0_f64.sqrt());
        let inv_phi = 1.0 / phi;
        let golden_iters = (-ln_certified(EPS) / ln_certified(phi)).ceil() as usize;
        let golden_tol = pow_certified(EPS, 0.75);
        let mut c = b - inv_phi * (b - a);
        let mut d_pt = a + inv_phi * (b - a);
        let mut fc = log_target(&[c]);
        let mut fd = log_target(&[d_pt]);
        for _ in 0..golden_iters {
            if (b - a) <= golden_tol * (1.0 + best_e.abs()) {
                break;
            }
            if fc > fd {
                b = d_pt;
                d_pt = c;
                fd = fc;
                c = b - inv_phi * (b - a);
                fc = log_target(&[c]);
            } else {
                a = c;
                c = d_pt;
                fc = fd;
                d_pt = a + inv_phi * (b - a);
                fd = log_target(&[d_pt]);
            }
        }
        let e_map = 0.5 * (a + b);
        let l_map = log_target(&[e_map]);
        let span = e_hi - e_lo;
        let dist_edge = (e_map - e_lo).min(e_hi - e_map);
        let mut h = fd_hess_step(1.0 + e_map.abs()).min(0.25 * dist_edge);
        let h_map = if h.partial_cmp(&(interior_margin * span)) != Some(std::cmp::Ordering::Greater)
        {
            let h_in = fd_hess_step(span).max(EPS.sqrt());
            let dir = if e_map - e_lo < e_hi - e_map {
                1.0
            } else {
                -1.0
            };
            let l1 = log_target(&[e_map + dir * h_in]);
            let l2 = log_target(&[e_map + 2.0 * dir * h_in]);
            let curv = -((l2 - 2.0 * l1 + l_map) / (h_in * h_in));
            if curv.is_finite() && curv > interior_margin {
                curv
            } else {
                let slope = ((l1 - l_map) / h_in).abs().max(1.0 / span);
                slope * slope
            }
        } else {
            let h_floor = EPS.sqrt() * span;
            let drop_hi = pow_certified(EPS, 0.125);
            let drop_lo = EPS.sqrt();
            for _ in 0..8 {
                let lp = log_target(&[e_map + h]);
                let lm = log_target(&[e_map - h]);
                let drop = (l_map - 0.5 * (lp + lm)).abs();
                if drop > drop_hi && h > h_floor {
                    h *= 0.25;
                } else if drop < drop_lo && 4.0 * h < dist_edge {
                    h *= 4.0;
                } else {
                    break;
                }
            }
            let lp = log_target(&[e_map + h]);
            let lm = log_target(&[e_map - h]);
            let curv = -((lp - 2.0 * l_map + lm) / (h * h));
            if curv.is_finite() && curv > EPS_TIGHT {
                curv
            } else {
                1.0 / (0.1 * span * 0.1 * span)
            }
        };
        return Ok((vec![e_map], l_map, vec![h_map]));
    }

    // General d >= 2: damped inverse-Hessian BFGS ascent on ℓ(x) with Armijo backtracking
    let mut lx = log_target(&x);
    if !lx.is_finite() {
        let mid: Vec<f64> = (0..d).map(|i| 0.5 * (lower[i] + upper[i])).collect();
        let lm = log_target(&mid);
        if !lm.is_finite() {
            return Err(LaplaceQuadError::NonFiniteTarget);
        }
        x = mid;
        lx = lm;
    }

    let grad_fd = |pt: &[f64]| -> Vec<f64> {
        let mut g = vec![0.0; d];
        let mut work = pt.to_vec();
        for i in 0..d {
            let dist_lo = (pt[i] - lower[i]).max(0.0);
            let dist_hi = (upper[i] - pt[i]).max(0.0);
            let h_opt = fd_grad_step(1.0 + pt[i].abs());
            let h_cent = h_opt.min(0.25 * dist_lo.min(dist_hi));
            let floor = EPS * (1.0 + pt[i].abs());
            if h_cent > floor {
                work[i] = pt[i] + h_cent;
                let fp = log_target(&work);
                work[i] = pt[i] - h_cent;
                let fm = log_target(&work);
                work[i] = pt[i];
                if fp.is_finite() && fm.is_finite() {
                    g[i] = (fp - fm) / (2.0 * h_cent);
                }
            } else {
                let (dir, room) = if dist_hi >= dist_lo {
                    (1.0, dist_hi)
                } else {
                    (-1.0, dist_lo)
                };
                let h = h_opt.min(0.25 * room);
                if h > floor {
                    let s = dir * h;
                    work[i] = pt[i] + s;
                    let f1 = log_target(&work);
                    work[i] = pt[i] + 2.0 * s;
                    let f2 = log_target(&work);
                    work[i] = pt[i];
                    if f1.is_finite() && f2.is_finite() {
                        let f0 = log_target(&work);
                        if f0.is_finite() {
                            g[i] = (-1.5 * f0 + 2.0 * f1 - 0.5 * f2) / s;
                        }
                    }
                }
            }
        }
        g
    };

    let mut inv_h = vec![0.0; d * d];
    for i in 0..d {
        inv_h[i * d + i] = 1.0;
    }
    let mut g = grad_fd(&x);
    let grad_tol = EPS.sqrt();
    let clamp_margin = pow_certified(EPS, 0.75);
    for _iter in 0..BFGS_MAX_ITERS {
        let gnorm = g.iter().map(|v| v * v).sum::<f64>().sqrt();
        if gnorm < grad_tol {
            break;
        }
        let mut dir = vec![0.0; d];
        for i in 0..d {
            for j in 0..d {
                dir[i] += inv_h[i * d + j] * g[j];
            }
        }
        let mut dg: f64 = dir.iter().zip(&g).map(|(a, b)| a * b).sum();
        if !(dg > 0.0 && dg.is_finite()) {
            dir = g.clone();
            dg = gnorm * gnorm;
        }
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        let mut x_new = x.clone();
        let mut l_new = lx;
        for _ls in 0..ARMIJO_MAX_BACKTRACKS {
            for i in 0..d {
                let span = upper[i] - lower[i];
                x_new[i] = (x[i] + alpha * dir[i]).clamp(
                    lower[i] + clamp_margin * span,
                    upper[i] - clamp_margin * span,
                );
            }
            l_new = log_target(&x_new);
            if l_new.is_finite() && l_new >= lx + ARMIJO_C1 * alpha * dg {
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
        let g_new = grad_fd(&x_new);
        let s: Vec<f64> = x_new.iter().zip(&x).map(|(a, b)| a - b).collect();
        let y: Vec<f64> = g.iter().zip(&g_new).map(|(a, b)| a - b).collect();
        let sy: f64 = s.iter().zip(&y).map(|(a, b)| a * b).sum();
        if sy > EPS_TIGHT {
            let rho = 1.0 / sy;
            let mut hy = vec![0.0; d];
            for i in 0..d {
                for j in 0..d {
                    hy[i] += inv_h[i * d + j] * y[j];
                }
            }
            let yhy: f64 = y.iter().zip(&hy).map(|(a, b)| a * b).sum();
            for i in 0..d {
                for j in 0..d {
                    inv_h[i * d + j] +=
                        (1.0 + rho * yhy) * rho * s[i] * s[j] - rho * (hy[i] * s[j] + s[i] * hy[j]);
                }
            }
        }
        x = x_new;
        lx = l_new;
        g = g_new;
    }

    // Central finite-difference observed information. If the optimal step
    // would leave the box, slide the probe inward. The returned mode stays put.
    let out_x = x.clone();
    let out_l = lx;
    let mut hess = vec![0.0; d * d];
    let mut steps = vec![0.0; d];
    let mut slid = false;
    for i in 0..d {
        let span = upper[i] - lower[i];
        let mut h_opt = fd_hess_step(1.0 + x[i].abs());
        let mut room = (x[i] - lower[i]).min(upper[i] - x[i]).max(0.0);
        let mut wanted = h_opt.max(EPS.sqrt() * span);
        if !(room > 0.0 && wanted <= 0.2 * room) {
            let need = (5.0 * wanted).min(span / 3.0);
            let z = x[i].clamp(lower[i] + need, upper[i] - need);
            if z != x[i] {
                x[i] = z;
                slid = true;
                h_opt = fd_hess_step(1.0 + x[i].abs());
                room = (x[i] - lower[i]).min(upper[i] - x[i]).max(0.0);
                wanted = h_opt.max(EPS.sqrt() * span);
            }
        }
        let h = if room > 0.0 {
            wanted.min(0.2 * room)
        } else {
            0.0
        };
        if !(h > 0.0 && h.is_finite()) {
            return Err(LaplaceQuadError::SingularHessian);
        }
        steps[i] = h;
    }
    if slid {
        lx = log_target(&x);
        if !lx.is_finite() {
            return Err(LaplaceQuadError::SingularHessian);
        }
    }
    let mut work = x.clone();
    for i in 0..d {
        let hi = steps[i];
        work[i] = x[i] + hi;
        let fp = log_target(&work);
        work[i] = x[i] - hi;
        let fm = log_target(&work);
        work[i] = x[i];
        hess[i * d + i] = -((fp - 2.0 * lx + fm) / (hi * hi));
        for j in (i + 1)..d {
            let hj = steps[j];
            work[i] = x[i] + hi;
            work[j] = x[j] + hj;
            let fpp = log_target(&work);
            work[j] = x[j] - hj;
            let fpm = log_target(&work);
            work[i] = x[i] - hi;
            let fmm = log_target(&work);
            work[j] = x[j] + hj;
            let fmp = log_target(&work);
            work[i] = x[i];
            work[j] = x[j];
            let hij = -((fpp - fpm - fmp + fmm) / (4.0 * hi * hj));
            hess[i * d + j] = hij;
            hess[j * d + i] = hij;
        }
    }
    Ok((out_x, out_l, hess))
}

/// Neal (2003) Fig. 5 acceptance test. The current point is `t = 0`.
fn neal_doubling_accept<F: FnMut(f64) -> f64>(
    t_prop: f64,
    log_y: f64,
    mut l_hat: f64,
    mut r_hat: f64,
    w: f64,
    eval_at: &mut F,
) -> bool {
    let mut differ = false;
    while r_hat - l_hat > 1.1 * w {
        let mid = 0.5 * (l_hat + r_hat);
        if (0.0 < mid && t_prop >= mid) || (0.0 >= mid && t_prop < mid) {
            differ = true;
        }
        if t_prop < mid {
            r_hat = mid;
        } else {
            l_hat = mid;
        }
        if differ && eval_at(l_hat) <= log_y && eval_at(r_hat) <= log_y {
            return false;
        }
    }
    true
}

/// Neal (2003) Algorithm 4 random-direction doubling slice sampler on `Omega = prod [a_i, b_i]`.
#[allow(clippy::too_many_arguments)]
fn slice_sample_nd<F>(
    log_target: &F,
    x_init: &[f64],
    cov_chol: &[f64],
    lower: &[f64],
    upper: &[f64],
    n_burnin: usize,
    n_keep: usize,
    rng: &mut Xoshiro256,
) -> Vec<(Vec<f64>, f64)>
where
    F: Fn(&[f64]) -> f64,
{
    let d = x_init.len();
    let mut x = x_init.to_vec();
    let mut lx = log_target(&x);
    let mut out = Vec::with_capacity(n_keep);

    for step in 0..n_burnin.saturating_add(n_keep) {
        let u = rng.random_unit_direction(d);
        let mut dir = vec![0.0; d];
        for i in 0..d {
            for j in 0..=i {
                dir[i] += cov_chol[i * d + j] * u[j];
            }
        }
        let dir_sq: f64 = dir.iter().map(|v| v * v).sum();
        if !(dir_sq.is_finite() && dir_sq > 0.0) {
            if step >= n_burnin {
                out.push((x.clone(), lx));
            }
            continue;
        }
        // Unclamped doubling. Outside the box, eval_at is -inf (Neal's f = 0).
        let log_y = lx + ln_certified(rng.uniform());
        let w = NEAL_SLICE_WIDTH_SIGMA;
        let mut l = -w * rng.uniform();
        let mut r = l + w;
        let mut cand = vec![0.0; d];
        let mut eval_at = |t: f64| -> f64 {
            for i in 0..d {
                cand[i] = x[i] + t * dir[i];
            }
            if in_box(&cand, lower, upper) {
                log_target(&cand)
            } else {
                f64::NEG_INFINITY
            }
        };
        for _ in 0..NEAL_SLICE_MAX_DOUBLINGS {
            let l_in = eval_at(l) > log_y;
            let r_in = eval_at(r) > log_y;
            if !l_in && !r_in {
                break;
            }
            if rng.uniform() < 0.5 {
                l -= r - l;
            } else {
                r += r - l;
            }
        }
        let (l0, r0) = (l, r);
        for _ in 0..NEAL_SLICE_MAX_SHRINK {
            if !r.is_finite() || !l.is_finite() || r <= l {
                break;
            }
            let t1 = l + rng.uniform() * (r - l);
            let lt1 = eval_at(t1);
            if lt1.is_finite()
                && lt1 >= log_y
                && neal_doubling_accept(t1, log_y, l0, r0, w, &mut eval_at)
            {
                for i in 0..d {
                    x[i] += t1 * dir[i];
                }
                lx = lt1;
                break;
            }
            if t1 < 0.0 {
                l = t1;
            } else {
                r = t1;
            }
        }
        if step >= n_burnin {
            out.push((x.clone(), lx));
        }
    }
    out
}

/// Accumulate both central composite design rules in the same point order.
/// They use the same axial probes but different weights.
fn inla_corrections(
    d: usize,
    include_corners: bool,
    mut evaluate: impl FnMut(&[f64]) -> f64,
) -> Result<(f64, f64), QuadratureError> {
    let design = CentralComposite::new(d, 0.0, include_corners && d <= INLA_CCD_MAX_CORNER_DIM)?;
    let f0 = design.radius();
    let corners = design.corner_count();
    let w_ax = 1.0 / (2.0 * f0 * f0);
    let w_ax_ccd = 0.5 / (2.0 * f0 * f0);
    let mut axial = 1.0 - (d as f64) / (f0 * f0);
    let mut ccd = axial;
    // The mode evaluation already supplies the centre with relative value one.
    let first_corner = design.point_count() - corners;
    let mut z = vec![0.0; d];
    let mut probe = |index| -> Result<f64, QuadratureError> {
        for (out, value) in z.iter_mut().zip(design.point(index)?) {
            *out = value;
        }
        Ok(evaluate(&z))
    };
    for index in 1..first_corner {
        let value = probe(index)?;
        axial += w_ax * value;
        if corners > 0 {
            ccd += w_ax_ccd * value;
        }
    }
    let log_axial = ln_certified(axial.max(TINY));
    if corners == 0 {
        return Ok((log_axial, f64::INFINITY));
    }
    let weight = 0.5 * (d as f64) / (f0 * f0 * corners as f64);
    for index in first_corner..design.point_count() {
        ccd += weight * probe(index)?;
    }
    let log_ccd = ln_certified(ccd.max(TINY));
    Ok((log_ccd, (log_ccd - log_axial).abs()))
}

/// Evaluate `Z = ∫_Ω exp(ℓ(x)) dx` for a general `d`-dimensional smooth log-target
/// when `(mode, hessian)` are already known (e.g. from `rgmin::minimize_newton` or MAP).
pub fn integrate_laplace_nd_at_mode<F>(
    log_target: F,
    lower: &[f64],
    upper: &[f64],
    mode: &[f64],
    hessian_row_major: &[f64],
    opts: &LaplaceQuadOptions,
) -> Result<LaplaceQuadEstimate, LaplaceQuadError>
where
    F: Fn(&[f64]) -> f64,
{
    opts.validate()?;
    let d = mode.len();
    if d == 0 {
        return Err(LaplaceQuadError::EmptyDimension);
    }
    if lower.len() != d || upper.len() != d || hessian_row_major.len() != d * d {
        return Err(LaplaceQuadError::InvalidBounds(
            "lower, upper, mode must have length d and hessian length d*d",
        ));
    }
    for i in 0..d {
        if !(lower[i] < upper[i] && lower[i].is_finite() && upper[i].is_finite()) {
            return Err(LaplaceQuadError::InvalidBounds(
                "each bound must satisfy finite lower < upper",
            ));
        }
    }
    if mode
        .iter()
        .zip(lower)
        .zip(upper)
        .any(|((&m, &lo), &hi)| !(m.is_finite() && m >= lo && m <= hi))
    {
        return Err(LaplaceQuadError::InvalidBounds(
            "mode must be finite and inside the closed box",
        ));
    }
    if hessian_row_major.iter().any(|v| !v.is_finite()) {
        return Err(LaplaceQuadError::SingularHessian);
    }

    let l_map = log_target(mode);
    if !l_map.is_finite() {
        return Err(LaplaceQuadError::NonFiniteTarget);
    }
    let mut h_sym = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            h_sym[i * d + j] = 0.5 * (hessian_row_major[i * d + j] + hessian_row_major[j * d + i]);
        }
    }
    let h_factor = factor_with_jitter(&h_sym, d).ok_or(LaplaceQuadError::SingularHessian)?;
    let h_jitter = h_factor.shift();
    if h_jitter > 0.0 {
        for i in 0..d {
            h_sym[i * d + i] += h_jitter;
        }
    }
    let log_det_hessian = h_factor.log_det();
    let log_z_laplace = 0.5 * (d as f64) * ln_certified(2.0 * PI) - 0.5 * log_det_hessian + l_map;
    let cov_chol = covariance_lower(&h_factor)?;

    // Tier 1: Deterministic Laplace quadrature
    let (tier1_kind, log_c_deterministic, deterministic_gap) = if d == 1 {
        let e_min = lower[0];
        let e_max = upper[0];
        let e_map = mode[0];
        let sigma = cov_chol[0];
        // Gaussian tail radius c such that exp(-c²/2) <= quad_refinement_tol (at least 4σ)
        let core_sigma = (-2.0 * ln_certified(opts.quad_refinement_tol.min(1.0e-4)))
            .sqrt()
            .max(4.0);
        let dedup_tol = pow_certified(EPS, 0.75) * (1.0 + sigma);
        let eval_split = |m_per_seg: usize| -> Result<f64, LaplaceQuadError> {
            let gl = gauss_legendre(m_per_seg)?;
            let core_lo = (e_map - core_sigma * sigma).max(e_min);
            let core_hi = (e_map + core_sigma * sigma).min(e_max);
            let mut breaks = vec![e_min, core_lo, e_map, core_hi, e_max];
            for &bp in &opts.breakpoints_1d {
                if bp > e_min && bp < e_max {
                    breaks.push(bp);
                }
            }
            breaks.sort_by(|a, b| a.total_cmp(b));
            breaks.dedup_by(|a, b| (*a - *b).abs() <= dedup_tol);
            let mut terms = Vec::with_capacity(breaks.len() * m_per_seg);
            for seg in breaks.windows(2) {
                let ea = seg[0];
                let eb = seg[1];
                if eb.partial_cmp(&ea) != Some(std::cmp::Ordering::Greater) {
                    continue;
                }
                let in_core = ea >= core_lo - dedup_tol && eb <= core_hi + dedup_tol;
                if in_core {
                    let half_w = 0.5 * (eb - ea);
                    let mid = 0.5 * (ea + eb);
                    for (&xi, &w) in gl.nodes.iter().zip(&gl.weights) {
                        let e = mid + half_w * xi;
                        let lv = log_target(&[e]);
                        if lv.is_finite() {
                            terms.push(ln_certified(w * half_w) + lv);
                        }
                    }
                } else {
                    let ua = atan_certified((ea - e_map) / sigma);
                    let ub = atan_certified((eb - e_map) / sigma);
                    let half_u = 0.5 * (ub - ua);
                    let mid_u = 0.5 * (ua + ub);
                    if half_u.partial_cmp(&EPS) != Some(std::cmp::Ordering::Greater) {
                        continue;
                    }
                    for (&xi, &w) in gl.nodes.iter().zip(&gl.weights) {
                        let u = mid_u + half_u * xi;
                        let cu = cos_certified(u);
                        let e = e_map + sigma * tan_certified(u);
                        if e <= e_min || e >= e_max {
                            continue;
                        }
                        let lv = log_target(&[e]);
                        if lv.is_finite() {
                            let log_jac = ln_certified(sigma) - 2.0 * ln_certified(cu.abs());
                            terms.push(ln_certified(w * half_u) + log_jac + lv);
                        }
                    }
                }
            }
            if terms.is_empty() {
                Ok(f64::NEG_INFINITY)
            } else {
                Ok(log_sum_exp(&terms) - log_z_laplace)
            }
        };
        // Adaptive Gauss–Legendre order doubling until gap < quad_refinement_tol or gl_max_order
        let mut order = opts.gl_initial_order;
        let mut prev = eval_split(order)?;
        let mut fine = prev;
        let mut gap = f64::INFINITY;
        while order < opts.gl_max_order {
            let next_order = order.saturating_mul(2).min(opts.gl_max_order);
            if next_order <= order {
                break;
            }
            fine = eval_split(next_order)?;
            gap = (fine - prev).abs();
            prev = fine;
            order = next_order;
            if gap < opts.quad_refinement_tol {
                break;
            }
        }
        (DynamicTier::SplitLaplace, fine, gap)
    } else {
        // Rue et al. (2009) §6.5 INLA CCD / axial quadrature in eigen-coordinates z
        let (evals, evecs) = jacobi_eigh(&h_sym, d)?;
        let ev_floor = pow_certified(EPS, 0.75);
        let inv_sqrt_lam: Vec<f64> = evals
            .iter()
            .map(|&ev| 1.0 / ev.max(ev_floor).sqrt())
            .collect();
        let mut x = vec![0.0; d];
        let eval_z = |z: &[f64]| -> f64 {
            for i in 0..d {
                let mut acc = 0.0;
                for j in 0..d {
                    acc += evecs[i * d + j] * inv_sqrt_lam[j] * z[j];
                }
                x[i] = mode[i] + acc;
            }
            if !in_box(&x, lower, upper) {
                return 0.0;
            }
            let lv = log_target(&x);
            if !lv.is_finite() {
                return 0.0;
            }
            let z2: f64 = z.iter().map(|v| v * v).sum();
            exp_certified(lv - l_map + 0.5 * z2)
        };
        let (log_c, gap) = inla_corrections(d, opts.include_ccd_corners, eval_z)?;
        (DynamicTier::InlaCcd, log_c, gap)
    };

    // Tier 2: d-dimensional Student-t PSIS-Laplace
    let mut rng = Xoshiro256::from_seed(opts.seed);
    let prop_chol: Vec<f64> = cov_chol.iter().map(|&v| v * opts.proposal_scale).collect();
    let nu_f = opts.student_t_df as f64;
    let k_psis = opts.psis_samples;
    let mut raw_log_w = Vec::with_capacity(k_psis);
    for _ in 0..k_psis {
        let xk = rng.mv_student_t(mode, &prop_chol, opts.student_t_df);
        let lq = log_mv_student_t_density(&xk, mode, &prop_chol, nu_f);
        let lp = if in_box(&xk, lower, upper) {
            log_target(&xk)
        } else {
            f64::NEG_INFINITY
        };
        raw_log_w.push(if lp.is_finite() {
            lp - lq
        } else {
            f64::NEG_INFINITY
        });
    }
    let (smoothed_lw, psis_k_hat, psis_ess) = psis_smooth_log_weights(&raw_log_w);
    let log_z_psis = log_sum_exp(&smoothed_lw) - ln_certified(k_psis as f64);
    let log_c_psis = log_z_psis - log_z_laplace;
    let r_vals: Vec<f64> = smoothed_lw
        .iter()
        .map(|&lw| {
            if lw.is_finite() {
                exp_certified(lw - log_z_psis)
            } else {
                0.0
            }
        })
        .collect();
    let r_mean = r_vals.iter().sum::<f64>() / k_psis as f64;
    let r_var = r_vals.iter().map(|&v| (v - r_mean).powi(2)).sum::<f64>() / k_psis as f64;
    let psis_mc_se = (r_var / (k_psis as f64 * r_mean * r_mean).max(TINY)).sqrt();

    // Tier 3: d-dimensional Neal doubling slice MCMC + posterior-centered Meng–Wong bridge sampling
    let slice_draws = slice_sample_nd(
        &log_target,
        mode,
        &cov_chol,
        lower,
        upper,
        opts.slice_burnin,
        opts.slice_samples,
        &mut rng,
    );
    let n_s = slice_draws.len() as f64;
    let mut posterior_mean = vec![0.0; d];
    for (pt, _) in &slice_draws {
        for i in 0..d {
            posterior_mean[i] += pt[i];
        }
    }
    for v in &mut posterior_mean {
        *v /= n_s;
    }
    let mut emp_cov = vec![0.0; d * d];
    for (pt, _) in &slice_draws {
        for i in 0..d {
            let di = pt[i] - posterior_mean[i];
            for j in 0..=i {
                let dj = pt[j] - posterior_mean[j];
                emp_cov[i * d + j] += di * dj;
            }
        }
    }
    for i in 0..d {
        for j in 0..=i {
            emp_cov[i * d + j] /= n_s.max(2.0);
            emp_cov[j * d + i] = emp_cov[i * d + j];
        }
    }
    let posterior_std: Vec<f64> = (0..d).map(|i| emp_cov[i * d + i].max(0.0).sqrt()).collect();
    let mut posterior_skewness = vec![0.0; d];
    let mut posterior_excess_kurtosis = vec![0.0; d];
    for i in 0..d {
        if posterior_std[i] > EPS {
            let (mut m3, mut m4) = (0.0, 0.0);
            for (pt, _) in &slice_draws {
                let z = (pt[i] - posterior_mean[i]) / posterior_std[i];
                let z2 = z * z;
                m3 += z2 * z;
                m4 += z2 * z2;
            }
            posterior_skewness[i] = m3 / n_s;
            posterior_excess_kurtosis[i] = m4 / n_s - 3.0;
        }
    }

    // Center Bridge proposal at empirical MCMC moments (Gronau et al. 2020)
    let br_loc = &posterior_mean;
    let br_chol_base = factor_with_jitter(&emp_cov, d)
        .map(|factor| factor.lower(StorageOrder::RowMajor))
        .unwrap_or_else(|| cov_chol.clone());
    let br_chol: Vec<f64> = br_chol_base
        .iter()
        .map(|&v| v * opts.proposal_scale)
        .collect();
    let n_br = opts.bridge_proposal_samples;
    let mut br_prop_lp = Vec::with_capacity(n_br);
    let mut br_prop_lq = Vec::with_capacity(n_br);
    for _ in 0..n_br {
        let xk = rng.mv_student_t(br_loc, &br_chol, opts.student_t_df);
        let lq = log_mv_student_t_density(&xk, br_loc, &br_chol, nu_f);
        let lp = if in_box(&xk, lower, upper) {
            log_target(&xk)
        } else {
            f64::NEG_INFINITY
        };
        br_prop_lp.push(lp);
        br_prop_lq.push(lq);
    }
    let post_lp: Vec<f64> = slice_draws.iter().map(|&(_, lp)| lp).collect();
    let post_lq: Vec<f64> = slice_draws
        .iter()
        .map(|(pt, _)| log_mv_student_t_density(pt, br_loc, &br_chol, nu_f))
        .collect();
    let init_lz = if log_c_deterministic.is_finite() {
        log_z_laplace + log_c_deterministic
    } else {
        log_z_laplace
    };
    let (log_z_bridge, bridge_rrmse) =
        bridge_sampling_log_z(&post_lp, &post_lq, &br_prop_lp, &br_prop_lq, init_lz);
    let log_c_bridge = log_z_bridge - log_z_laplace;

    // Adaptive tier gate. Both dimension rules return the deterministic
    // correction: d = 1 on the quadrature gap alone, d > 1 only when the
    // PSIS tail and the bridge also agree.
    let det_finite = log_c_deterministic.is_finite();
    let gap_small = deterministic_gap.is_finite() && deterministic_gap < opts.quad_refinement_tol;
    let bridge_ok = bridge_rrmse.is_finite()
        && (log_c_deterministic - log_c_bridge).abs()
            <= opts.bridge_agreement_sigmas * bridge_rrmse.max(opts.quad_refinement_tol);
    let psis_ok = psis_k_hat.is_finite()
        && psis_k_hat <= opts.k_hat_threshold
        && psis_mc_se.is_finite()
        && log_c_psis.is_finite();
    let accept_deterministic = if d == 1 {
        det_finite && gap_small
    } else if d > 1 {
        det_finite && psis_ok && bridge_ok && (!deterministic_gap.is_finite() || gap_small)
    } else {
        false
    };
    let (tier, log_c_dynamic) = if accept_deterministic {
        (tier1_kind, log_c_deterministic)
    } else if psis_ok && psis_mc_se < bridge_rrmse {
        (DynamicTier::PsisLaplace, log_c_psis)
    } else {
        (DynamicTier::SliceBridgeMcmc, log_c_bridge)
    };

    Ok(LaplaceQuadEstimate {
        dim: d,
        mode: mode.to_vec(),
        log_target_at_mode: l_map,
        log_det_hessian,
        log_z_laplace,
        log_c_deterministic,
        deterministic_gap,
        log_c_psis,
        psis_mc_se,
        psis_k_hat,
        psis_ess,
        log_c_bridge,
        bridge_rrmse,
        posterior_mean,
        posterior_std,
        posterior_skewness,
        posterior_excess_kurtosis,
        log_c_dynamic,
        log_z_dynamic: log_z_laplace + log_c_dynamic,
        tier,
    })
}

/// Evaluate `Z = ∫_Ω exp(ℓ(x)) dx` for an arbitrary `d`-dimensional smooth log-target
/// on `Ω = ∏ [lower[i], upper[i]]`, discovering `(x_MAP, H_MAP)` automatically.
pub fn integrate_laplace_nd<F>(
    log_target: F,
    lower: &[f64],
    upper: &[f64],
    seed_point: &[f64],
    opts: &LaplaceQuadOptions,
) -> Result<LaplaceQuadEstimate, LaplaceQuadError>
where
    F: Fn(&[f64]) -> f64,
{
    opts.validate()?;
    let d = lower.len();
    if d == 0 {
        return Err(LaplaceQuadError::EmptyDimension);
    }
    if upper.len() != d || seed_point.len() != d {
        return Err(LaplaceQuadError::InvalidBounds(
            "lower, upper, and seed_point lengths must match",
        ));
    }
    for i in 0..d {
        if !(lower[i] < upper[i] && lower[i].is_finite() && upper[i].is_finite()) {
            return Err(LaplaceQuadError::InvalidBounds(
                "each bound must satisfy finite lower < upper",
            ));
        }
    }
    let (mode, _, hess) = find_mode_and_hessian(&log_target, lower, upper, seed_point)?;
    integrate_laplace_nd_at_mode(log_target, lower, upper, &mode, &hess, opts)
}

/// Convenience 1D wrapper over [`integrate_laplace_nd`].
pub fn integrate_laplace_1d<F>(
    log_target: F,
    x_min: f64,
    x_max: f64,
    x_seed: f64,
    opts: &LaplaceQuadOptions,
) -> Result<LaplaceQuadEstimate, LaplaceQuadError>
where
    F: Fn(f64) -> f64,
{
    integrate_laplace_nd(|p| log_target(p[0]), &[x_min], &[x_max], &[x_seed], opts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axial_and_corner_rules_share_each_axis_probe() {
        let mut points = Vec::new();
        let (full, gap) = inla_corrections(2, true, |z| {
            points.push([z[0], z[1]]);
            if z.contains(&0.0) { 2.0 } else { 4.0 }
        })
        .unwrap();
        let r = 2.0 / 2.0_f64.sqrt();
        assert_eq!(
            points,
            [
                [2.0, 0.0],
                [-2.0, 0.0],
                [0.0, 2.0],
                [0.0, -2.0],
                [-r, -r],
                [r, -r],
                [-r, r],
                [r, r],
            ]
        );
        assert_eq!(full.to_bits(), 2.0_f64.ln().to_bits());
        assert_eq!(gap.to_bits(), (2.0_f64.ln() - 1.5_f64.ln()).to_bits());
        for (dim, include) in [(2, false), (6, true)] {
            let mut calls = 0;
            let (_, gap) = inla_corrections(dim, include, |z| {
                calls += 1;
                assert_eq!(z.iter().filter(|&&v| v != 0.0).count(), 1);
                1.0
            })
            .unwrap();
            assert_eq!(calls, 2 * dim);
            assert_eq!(gap, f64::INFINITY);
        }
    }

    #[test]
    fn a_small_negative_pivot_takes_the_first_positive_shift() {
        let a = vec![1.0, 0.0, 0.0, -1.0e-18];
        assert!(SpdFactor::factor(&a, 2, StorageOrder::RowMajor).is_err());
        let factor = factor_with_jitter(&a, 2).expect("first jitter");
        assert_eq!(factor.shift(), cholesky_init_jitter(1.0));
    }

    #[test]
    fn the_jitter_ladder_ends_for_every_scale() {
        for scale in [0.0, 1.0, 1.0e300, f64::MAX, f64::INFINITY] {
            let shifts = jitter_shifts(&[scale]);
            assert_eq!(shifts[0], 0.0, "scale {scale:e}");
            assert!(
                shifts.windows(2).all(|pair| pair[0] < pair[1]),
                "scale {scale:e}: {shifts:?}"
            );
        }
    }

    #[test]
    fn the_density_solves_with_the_given_triangle() {
        // `L L^T` rounds to a singular matrix, the triangle itself is exact.
        let factor = [1.0, 0.0, 1.0, 1.0e-12];
        let nu = 3.0;
        let at = |x: [f64; 2]| log_mv_student_t_density(&x, &[0.0, 0.0], &factor, nu);
        let exact = |quad: f64| {
            ln_gamma_certified(0.5 * (nu + 2.0))
                - ln_gamma_certified(0.5 * nu)
                - (nu * PI).ln()
                - 1.0e-12_f64.ln()
                - 0.5 * (nu + 2.0) * (quad / nu).ln_1p()
        };
        for (x, quad) in [([0.0, 0.0], 0.0), ([2.0, 2.0], 4.0), ([0.0, 3.0e-12], 9.0)] {
            assert!((at(x) - exact(quad)).abs() < 1.0e-13, "{x:?}");
        }
    }

    #[test]
    fn exact_1d_gaussian_yields_unit_correction() {
        let mu = -1.25;
        let sigma = 0.4;
        let exact = 0.5 * (2.0 * PI * sigma * sigma).ln();
        let est = integrate_laplace_1d(
            |e| -0.5 * ((e - mu) / sigma).powi(2),
            -20.0,
            20.0,
            0.0,
            &LaplaceQuadOptions::default(),
        )
        .expect("1D gaussian");
        assert!((est.mode[0] - mu).abs() < 1.0e-7);
        assert!((est.log_z_dynamic - exact).abs() < 1.0e-10);
        assert_eq!(est.tier, DynamicTier::SplitLaplace);
        assert!(est.psis_k_hat < 0.5);
    }

    #[test]
    fn skewed_gamma_and_half_gaussian_match_exact() {
        let exact_gamma = ln_gamma_certified(4.0);
        let est_g = integrate_laplace_1d(
            |e| {
                if e > 0.0 {
                    3.0 * e.ln() - e
                } else {
                    f64::NEG_INFINITY
                }
            },
            0.0,
            40.0,
            3.0,
            &LaplaceQuadOptions::default(),
        )
        .expect("gamma");
        assert!((est_g.log_z_dynamic - exact_gamma).abs() < 1.0e-9);
        assert!(est_g.posterior_skewness[0] > 0.3);

        let exact_half = 0.5 * (PI / 2.0).ln();
        let est_h = integrate_laplace_1d(
            |e| -0.5 * e * e,
            0.0,
            20.0,
            0.5,
            &LaplaceQuadOptions::default(),
        )
        .expect("half gaussian");
        assert!((est_h.log_z_dynamic - exact_half).abs() < 1.0e-9);
        assert!((est_h.log_z_laplace + est_h.log_c_bridge - exact_half).abs() < 0.04);
    }

    #[test]
    fn correlated_3d_gaussian_matches_exact_log_normalizing_constant() {
        let mu = [0.5, -0.8, 1.2];
        let h = [4.0, 1.0, 0.5, 1.0, 3.0, -0.5, 0.5, -0.5, 2.0];
        let exact = 1.5 * (2.0 * PI).ln() - 0.5 * 19.75_f64.ln();
        let log_p = |x: &[f64]| -> f64 {
            let dx = [x[0] - mu[0], x[1] - mu[1], x[2] - mu[2]];
            let mut q = 0.0;
            for i in 0..3 {
                for j in 0..3 {
                    q += dx[i] * h[i * 3 + j] * dx[j];
                }
            }
            -0.5 * q
        };
        let est = integrate_laplace_nd(
            log_p,
            &[-15.0, -15.0, -15.0],
            &[15.0, 15.0, 15.0],
            &[0.0, 0.0, 0.0],
            &LaplaceQuadOptions::default(),
        )
        .expect("3D correlated gaussian");
        for i in 0..3 {
            assert!(
                (est.mode[i] - mu[i]).abs() < 1.0e-5,
                "mode[{i}]={}",
                est.mode[i]
            );
        }
        assert!(
            (est.log_z_dynamic - exact).abs() < 0.03,
            "3D got {} exact {} tier={:?}",
            est.log_z_dynamic,
            exact,
            est.tier
        );
        assert!((est.log_z_laplace + est.log_c_bridge - exact).abs() < 0.04);
    }

    #[test]
    fn non_gaussian_2d_rosenbrock_banana_matches_exact_normalizing_constant() {
        let b = 0.4;
        let sy = 0.5;
        let exact = (2.0 * PI * sy).ln();
        let log_p = |x: &[f64]| -> f64 {
            let r = (x[1] - b * (x[0] * x[0] - 1.0)) / sy;
            -0.5 * x[0] * x[0] - 0.5 * r * r
        };
        let est = integrate_laplace_nd(
            log_p,
            &[-12.0, -12.0],
            &[12.0, 12.0],
            &[0.1, -0.3],
            &LaplaceQuadOptions::default().with_sample_counts(512, 512, 2048),
        )
        .expect("2D banana");
        let err_bridge = (est.log_z_laplace + est.log_c_bridge - exact).abs();
        assert!(
            err_bridge < 0.08,
            "2D banana bridge got {} exact {} (err={err_bridge})",
            est.log_z_laplace + est.log_c_bridge,
            exact
        );
        assert!(
            (est.log_z_dynamic - exact).abs() < 0.08,
            "2D banana dynamic got {} exact {} tier={:?}",
            est.log_z_dynamic,
            exact,
            est.tier
        );
    }

    #[test]
    fn gpd_zhang_stephens_separates_heavy_from_bounded_tails() {
        let n = 80usize;
        let heavy: Vec<f64> = (1..=n)
            .map(|i| {
                let u = (i as f64 - 0.5) / n as f64;
                ((1.0 - u).powf(-0.8) - 1.0) / 0.8
            })
            .collect();
        let (k_heavy, _) = fit_gpd_zhang_stephens(&heavy);
        assert!(k_heavy > 0.55 && k_heavy < 1.1, "k_heavy={k_heavy}");

        let light: Vec<f64> = (1..=n).map(|i| (i as f64 - 0.5) / n as f64).collect();
        let (k_light, _) = fit_gpd_zhang_stephens(&light);
        assert!(k_light < 0.25, "k_light={k_light}");
    }
}
