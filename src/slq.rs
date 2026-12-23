//! Matrix-free Krylov primitives for symmetric log-determinants and linear systems.
//!
//! Provides:
//! - [`tridiag_eigh`] and [`sym_eigh`]: pure-Rust implicit-QL (Wilkinson-shift)
//!   symmetric tridiagonal and dense eigensolvers.
//! - [`gauss_radau_tridiag`] and [`lanczos_quadrature_log`]: Golub-Welsch Gauss
//!   Lanczos quadrature for `v^T ln(A) v`, with optional left Gauss-Radau
//!   two-sided brackets (`GR_m(a) <= v^T ln(A) v <= G_m`) when the caller
//!   supplies a valid positive lower bound `0 < a <= lambda_min(A)`, or
//!   adaptive Gauss convergence estimation when `lower_bound` is `None`.
//! - [`lanczos_quadrature_fn`]: adaptive Lanczos quadrature for general smooth
//!   scalar functions `v^T f(A) v`.
//! - [`pcg_solve`]: preconditioned conjugate gradient on an optional orthogonal
//!   complement, with true-residual verification and indefiniteness refusal.
//! - [`lanczos_extreme_pairs`]: deflated thick-restart Lanczos with full two-pass
//!   reorthogonalization to locate negative and extreme positive eigenpairs and
//!   estimate the bottom of the positive spectrum.
//! - [`student_t_quantile`]: exact two-sided Student-t quantiles via the
//!   regularized incomplete beta function.
//! - [`slq_logdet_deflated`], [`slq_logdet_deflated_with_cv`], and
//!   [`slq_logdet_hutchpp`]: deflated stochastic Lanczos quadrature (Hutchinson
//!   Rademacher or strided-color probing, optional control variate, polynomial
//!   moment subtraction, and Hutch++ range sketching) for `ln |det'(A)|` with
//!   fixed-sample or sequentially valid Bonferroni alpha-spending confidence
//!   intervals. Stochastic error estimates are probabilistic, not deterministic
//!   enclosures.

use crate::error::{Error, Result};
use crate::vecops::Acc;

fn slq_err(what: &'static str) -> Error {
    Error::Slq { what }
}

fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    crate::vecops::dot_slice(&a[..n], &b[..n])
}

/// Scaled Euclidean norm, NaN on any non-finite entry.
fn norm2_slice(a: &[f64]) -> f64 {
    if a.iter().any(|x| !x.is_finite()) {
        return f64::NAN;
    }
    crate::vecops::nrm2_scaled(a)
}

fn all_finite(a: &[f64]) -> bool {
    a.iter().all(|v| v.is_finite())
}

/// Roundoff floor for a Lanczos subdiagonal at operator scale `scale`.
///
/// `scale` is `||A q||_2` before the three-term projection. The floor is
/// `sqrt(n) * eps * scale`. An additive `1` would freeze that floor at unit
/// scale and report an invariant breakdown when every entry of `A` lies far
/// below one.
fn lanczos_breakdown_tol(n: usize, scale: f64) -> f64 {
    (n as f64).sqrt() * f64::EPSILON * scale
}

/// Unit direction of `vector` in the orthogonal complement of `basis`.
///
/// A direction already in `basis` is a repeated deflation vector: counting
/// its logarithm again would double `logabs_det` while the projector keeps
/// the direction once.
fn independent_pair_direction(basis: &[Vec<f64>], vector: &[f64], dim: usize) -> Result<Vec<f64>> {
    if vector.len() != dim {
        return Err(slq_err("deflated pair vector dimension mismatch"));
    }
    if !all_finite(vector) {
        return Err(slq_err("deflated pair vector contains non-finite entries"));
    }
    let orig = norm2_slice(vector);
    if !orig.is_finite() || orig == 0.0 {
        return Err(slq_err("deflated pair vector must be finite and nonzero"));
    }
    let mut q: Vec<f64> = vector.iter().map(|&slot| slot / orig).collect();
    project_out_basis(&mut q, basis);
    let nrm = norm2_slice(&q);
    if !nrm.is_finite() {
        return Err(slq_err(
            "non-finite norm while screening deflated pair vector",
        ));
    }
    if nrm <= 1e-8 {
        return Err(slq_err(
            "duplicate deflated pair would double-count logabs_det",
        ));
    }
    for slot in &mut q {
        *slot /= nrm;
    }
    Ok(q)
}

/// Refuse a non-finite residual and any pair direction repeated in `kernel`,
/// `negative_pairs`, or `positive_deflation`.
fn screen_deflated_pairs(
    dim: usize,
    kernel: &[Vec<f64>],
    negative_pairs: &[DeflatedPair],
    positive_deflation: &[DeflatedPair],
) -> Result<Vec<Vec<f64>>> {
    let mut basis = orthonormalize_vectors(kernel, dim)?;
    for pair in negative_pairs.iter().chain(positive_deflation.iter()) {
        if !(pair.residual >= 0.0 && pair.residual.is_finite()) {
            return Err(slq_err(
                "deflated pair residual must be finite and non-negative",
            ));
        }
        let q = independent_pair_direction(&basis, &pair.vector, dim)?;
        basis.push(q);
    }
    Ok(basis)
}

fn project_out_basis(v: &mut [f64], basis: &[Vec<f64>]) {
    for _ in 0..2 {
        for q in basis {
            let c = dot_slice(q, v);
            for (slot, &qi) in v.iter_mut().zip(q.iter()) {
                *slot -= c * qi;
            }
        }
    }
}

fn orthonormalize_vectors(vectors: &[Vec<f64>], dim: usize) -> Result<Vec<Vec<f64>>> {
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(vectors.len().min(dim));
    for v in vectors {
        if v.len() != dim {
            return Err(slq_err("deflation vector dimension mismatch"));
        }
        if !all_finite(v) {
            return Err(slq_err("deflation vector contains non-finite entries"));
        }
        let orig = norm2_slice(v);
        if !orig.is_finite() {
            return Err(slq_err("non-finite norm in deflation basis"));
        }
        if orig == 0.0 {
            continue;
        }
        if basis.len() == dim {
            continue;
        }
        let mut q: Vec<f64> = v.iter().map(|&slot| slot / orig).collect();
        project_out_basis(&mut q, &basis);
        let relative_nrm = norm2_slice(&q);
        if !relative_nrm.is_finite() {
            return Err(slq_err(
                "non-finite norm while orthonormalizing deflation basis",
            ));
        }
        if relative_nrm > 1e-12 {
            for slot in &mut q {
                *slot /= relative_nrm;
            }
            basis.push(q);
        }
    }
    Ok(basis)
}

/// Deterministic SplitMix64 generator for reproducible Rademacher probes.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_rademacher(&mut self) -> f64 {
        if (self.next_u64() & 1) == 0 {
            1.0
        } else {
            -1.0
        }
    }

    fn next_unit_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        let u = (bits as f64) * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }
}

const HUTCHPP_SKETCH_DOMAIN: u64 = 0x8f71_4498_5b62_37a1;
const HUTCHPP_PROBE_DOMAIN: u64 = 0xd1b5_4a32_d192_ed03;

/// Relative cutoff for a Hutch++ sketch vector, as a fraction of the larger of
/// `||A s||` and `||M_cv s||`. A residual below it is roundoff from the
/// control-variate subtraction, whatever the scale of the operator.
const HUTCHPP_SKETCH_REL_TOL: f64 = 1e-12;

fn domain_separated_seed(seed: u64, domain: u64) -> u64 {
    let mut mixer = SplitMix64::new(seed ^ domain);
    mixer.next_u64()
}

/// Symmetric eigendecomposition output: ascending eigenvalues and row-major
/// eigenvector columns (`vectors[row * m + col]`).
///
/// The struct is non-exhaustive, so a field added later is not a breaking
/// change. [`tridiag_eigh`] and [`sym_eigh`] build it.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct TridiagEigh {
    /// Eigenvalues sorted in ascending order.
    pub values: Vec<f64>,
    /// Row-major `m x m` orthogonal eigenvector matrix; column `j` corresponds
    /// to `values[j]`.
    pub vectors: Vec<f64>,
}

/// Implicit-QL (Wilkinson-shift) eigendecomposition of a real symmetric
/// tridiagonal matrix with diagonal `diag` (`m`) and subdiagonal `offdiag`
/// (`m - 1`).
///
/// Refuses mismatched lengths, non-finite entries, or non-convergence.
pub fn tridiag_eigh(diag: &[f64], offdiag: &[f64]) -> Result<TridiagEigh> {
    let m = diag.len();
    if m == 0 {
        if !offdiag.is_empty() {
            return Err(slq_err("offdiag must be empty when diag is empty"));
        }
        return Ok(TridiagEigh {
            values: Vec::new(),
            vectors: Vec::new(),
        });
    }
    if offdiag.len() + 1 != m {
        return Err(slq_err("offdiag length must equal diag.len() - 1"));
    }
    if !all_finite(diag) || !all_finite(offdiag) {
        return Err(slq_err("tridiagonal matrix contains non-finite entries"));
    }
    let mut d = diag.to_vec();
    let mut e = vec![0.0; m];
    e[..m - 1].copy_from_slice(offdiag);

    // Column-major accumulation for cache-friendly Givens rotations; transposed
    // to row-major at return.
    let mut z = vec![0.0; m * m];
    for i in 0..m {
        z[i * m + i] = 1.0;
    }

    if m > 1 {
        let max_iter = 60usize;
        for l in 0..m {
            let mut iter = 0usize;
            loop {
                // Find smallest index mm >= l with negligible e[mm].
                let mut mm = l;
                while mm + 1 < m {
                    let dd = d[mm].abs() + d[mm + 1].abs();
                    if e[mm].abs() <= f64::EPSILON * dd {
                        break;
                    }
                    mm += 1;
                }
                if mm == l {
                    break;
                }
                if iter >= max_iter {
                    return Err(slq_err("tridiagonal QL did not converge"));
                }
                iter += 1;

                // Wilkinson shift from leading 2x2 block at (l, l+1).
                let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                let r = g.hypot(1.0);
                let signed_r = if g >= 0.0 { r } else { -r };
                g = d[mm] - d[l] + e[l] / (g + signed_r);

                let mut s = 1.0;
                let mut c = 1.0;
                let mut p = 0.0;
                let mut broke_underflow = false;

                for i in (l..mm).rev() {
                    let f = s * e[i];
                    let b = c * e[i];
                    let r = f.hypot(g);
                    e[i + 1] = r;
                    if r == 0.0 {
                        d[i + 1] -= p;
                        e[mm] = 0.0;
                        broke_underflow = true;
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    g = d[i + 1] - p;
                    let t = (d[i] - g) * s + 2.0 * c * b;
                    p = s * t;
                    d[i + 1] = g + p;
                    g = c * t - b;

                    let col_i = i * m;
                    let col_next = (i + 1) * m;
                    for k in 0..m {
                        let zi = z[col_i + k];
                        let zn = z[col_next + k];
                        z[col_next + k] = s * zi + c * zn;
                        z[col_i + k] = c * zi - s * zn;
                    }
                }
                if !broke_underflow {
                    d[l] -= p;
                    e[l] = g;
                    e[mm] = 0.0;
                }
            }
        }
    }

    if !all_finite(&d) || !all_finite(&z) {
        return Err(slq_err("tridiagonal QL produced non-finite output"));
    }

    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| d[a].total_cmp(&d[b]));

    let mut values = Vec::with_capacity(m);
    let mut vectors = vec![0.0; m * m];
    for (new_col, &old_col) in order.iter().enumerate() {
        values.push(d[old_col]);
        let src = old_col * m;
        for row in 0..m {
            vectors[row * m + new_col] = z[src + row];
        }
    }
    Ok(TridiagEigh { values, vectors })
}

/// Dense symmetric eigendecomposition via Householder tridiagonalization and
/// [`tridiag_eigh`]. `a` is row-major `m x m` (symmetrized internally).
///
/// Intended for small Krylov projected matrices (`m <= 256`).
pub fn sym_eigh(a: &[f64], m: usize) -> Result<TridiagEigh> {
    if m == 0 {
        if !a.is_empty() {
            return Err(slq_err("matrix must be empty when m == 0"));
        }
        return Ok(TridiagEigh {
            values: Vec::new(),
            vectors: Vec::new(),
        });
    }
    let Some(cells) = m.checked_mul(m) else {
        return Err(slq_err("dense eigensolver dimension overflowed"));
    };
    if a.len() != cells {
        return Err(slq_err("dense matrix length must equal m * m"));
    }
    if !all_finite(a) {
        return Err(slq_err(
            "dense symmetric matrix contains non-finite entries",
        ));
    }
    if m == 1 {
        return Ok(TridiagEigh {
            values: vec![a[0]],
            vectors: vec![1.0],
        });
    }

    // Symmetrize into a working copy (row-major).
    let mut q = vec![0.0; cells];
    for i in 0..m {
        q[i * m + i] = a[i * m + i];
        for j in (i + 1)..m {
            let s = 0.5 * (a[i * m + j] + a[j * m + i]);
            q[i * m + j] = s;
            q[j * m + i] = s;
        }
    }

    // Householder reduction to tridiagonal form (tred2).
    let mut diag = vec![0.0; m];
    let mut off = vec![0.0; m];
    for i in (1..m).rev() {
        let l = i - 1;
        let mut h = 0.0;
        if l > 0 {
            let scale = crate::vecops::sum_iter((0..=l).map(|k| q[i * m + k].abs()));
            if scale == 0.0 {
                off[i] = q[i * m + l];
            } else {
                let mut h_acc = Acc::new();
                for k in 0..=l {
                    let v = q[i * m + k] / scale;
                    q[i * m + k] = v;
                    h_acc.add_prod(v, v);
                }
                h = h_acc.value();
                let f = q[i * m + l];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                off[i] = scale * g;
                h -= f * g;
                q[i * m + l] = f - g;
                let mut f_acc = Acc::new();
                for j in 0..=l {
                    q[j * m + i] = q[i * m + j] / h;
                    let mut g_acc = Acc::new();
                    for k in 0..=j {
                        g_acc.add_prod(q[j * m + k], q[i * m + k]);
                    }
                    for k in (j + 1)..=l {
                        g_acc.add_prod(q[k * m + j], q[i * m + k]);
                    }
                    off[j] = g_acc.value() / h;
                    f_acc.add_prod(off[j], q[i * m + j]);
                }
                let hh = f_acc.value() / (h + h);
                for j in 0..=l {
                    let f_j = q[i * m + j];
                    let g_j = off[j] - hh * f_j;
                    off[j] = g_j;
                    for k in 0..=j {
                        q[j * m + k] -= f_j * off[k] + g_j * q[i * m + k];
                    }
                }
            }
        } else {
            off[i] = q[i * m + l];
        }
        diag[i] = h;
    }
    diag[0] = 0.0;
    off[0] = 0.0;

    // Accumulate Householder transformations into Q.
    for i in 0..m {
        if diag[i] != 0.0 {
            for j in 0..i {
                let mut g = Acc::new();
                for k in 0..i {
                    g.add_prod(q[i * m + k], q[k * m + j]);
                }
                let g = g.value();
                for k in 0..i {
                    q[k * m + j] -= g * q[k * m + i];
                }
            }
        }
        diag[i] = q[i * m + i];
        q[i * m + i] = 1.0;
        for j in 0..i {
            q[j * m + i] = 0.0;
            q[i * m + j] = 0.0;
        }
    }

    let tri = tridiag_eigh(&diag, &off[1..m])?;
    let mut vectors = vec![0.0; cells];
    for row in 0..m {
        for col in 0..m {
            let mut sum = Acc::new();
            for k in 0..m {
                sum.add_prod(q[row * m + k], tri.vectors[k * m + col]);
            }
            vectors[row * m + col] = sum.value();
        }
    }
    Ok(TridiagEigh {
        values: tri.values,
        vectors,
    })
}

/// Extend a Lanczos tridiagonal `(diag, offdiag)` of size `m` with last
/// residual `beta_last` to the `(m + 1) x (m + 1)` Gauss-Radau tridiagonal
/// having `fixed_node` as an exact eigenvalue (Golub & Meurant, Theorem 6.2).
///
/// When `fixed_node < lambda_min(T_m)`, Sylvester's law of inertia certifies
/// `T_m - fixed_node * I > 0` during the `O(m)` pivot sweep. Refuses any
/// `fixed_node` that does not lie strictly outside the spectrum of `T_m` on the
/// requested side.
pub fn gauss_radau_tridiag(
    diag: &[f64],
    offdiag: &[f64],
    beta_last: f64,
    fixed_node: f64,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let m = diag.len();
    if m == 0 || offdiag.len() + 1 != m {
        return Err(slq_err("invalid tridiagonal dimensions for Gauss-Radau"));
    }
    if !all_finite(diag)
        || !all_finite(offdiag)
        || !beta_last.is_finite()
        || beta_last < 0.0
        || !fixed_node.is_finite()
    {
        return Err(slq_err("non-finite or negative beta in Gauss-Radau"));
    }
    // LDL^T pivot sweep for T_m - fixed_node * I.
    let mut pivot = diag[0] - fixed_node;
    if !pivot.is_finite() || pivot == 0.0 {
        return Err(slq_err("Gauss-Radau node hits leading diagonal entry"));
    }
    let sign_positive = pivot > 0.0;
    for i in 1..m {
        let b = offdiag[i - 1];
        pivot = (diag[i] - fixed_node) - (b * b) / pivot;
        if !pivot.is_finite() || pivot == 0.0 || (pivot > 0.0) != sign_positive {
            return Err(slq_err(
                "Gauss-Radau node is not strictly outside the tridiagonal spectrum",
            ));
        }
    }
    let alpha_ext = fixed_node + (beta_last * beta_last) / pivot;
    if !alpha_ext.is_finite() {
        return Err(slq_err("Gauss-Radau diagonal extension overflowed"));
    }
    let mut ext_diag = Vec::with_capacity(m + 1);
    ext_diag.extend_from_slice(diag);
    ext_diag.push(alpha_ext);
    let mut ext_off = Vec::with_capacity(m);
    ext_off.extend_from_slice(offdiag);
    ext_off.push(beta_last);
    Ok((ext_diag, ext_off))
}

/// Output of one Lanczos quadrature evaluation of `v^T f(A) v`.
///
/// The struct is non-exhaustive, so a field added later is not a breaking
/// change. [`lanczos_quadrature_log`] and [`lanczos_quadrature_fn`] build it.
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub struct QuadratureEstimate {
    /// Point estimate (midpoint of Gauss and Gauss-Radau when bracketed, or
    /// the Gauss quadrature value otherwise).
    pub value: f64,
    /// Lower endpoint (left Gauss-Radau when `bracketed` is true; estimated
    /// lower endpoint otherwise).
    pub lower: f64,
    /// Upper endpoint (Gauss quadrature value for `ln`; estimated upper
    /// endpoint for general functions).
    pub upper: f64,
    /// Non-negative quadrature error estimate (`0.5 * (upper - lower)` when
    /// bracketed; successive-step Gauss difference otherwise). The latter is
    /// a convergence heuristic and can understate the true quadrature error.
    pub error_estimate: f64,
    /// True if a caller-supplied `lower_bound` produced a Gauss / left
    /// Gauss-Radau bracket (which is a true two-sided enclosure in exact
    /// arithmetic only if `0 < lower_bound <= lambda_min(A)`).
    pub bracketed: bool,
    /// Exact first moment `v^T A v` (`||v||^2 * alpha_0`) captured on step 0.
    pub first_moment: f64,
    /// Exact second moment `v^T A^2 v` (`||v||^2 * (alpha_0^2 + beta_0^2)`) captured on step 0.
    pub second_moment: f64,
    /// Number of Lanczos steps taken.
    pub steps: usize,
    /// Number of operator applications performed.
    pub matvecs: usize,
    /// True if Lanczos terminated at an invariant subspace (`beta_j == 0`).
    pub invariant_breakdown: bool,
}

fn eval_gauss_ln(diag: &[f64], offdiag: &[f64], norm_sq: f64) -> Result<(f64, f64)> {
    let eig = tridiag_eigh(diag, offdiag)?;
    let m = diag.len();
    let mut sum = Acc::new();
    for j in 0..m {
        let lam = eig.values[j];
        if !(lam > 0.0 && lam.is_finite()) {
            return Err(slq_err(
                "Lanczos tridiagonal produced a non-positive Ritz value for ln",
            ));
        }
        let w = eig.vectors[j];
        sum.add_prod(w * w, lam.ln());
    }
    let val = norm_sq * sum.value();
    if !val.is_finite() {
        return Err(slq_err("Gauss quadrature for ln was not finite"));
    }
    Ok((val, eig.values[0]))
}

/// Adaptive Lanczos quadrature for `v^T ln(A) v` on a symmetric positive
/// definite operator `A`.
///
/// - When `lower_bound` is `Some(a)`, computes Golub-Welsch Gauss (upper) and
///   left Gauss-Radau at `a` (lower). Because every even derivative of `ln(x)`
///   is strictly negative and every odd derivative is strictly positive on
///   `(0, inf)`, `GR_m(a) <= v^T ln(A) v <= G_m` holds in exact arithmetic
///   whenever `0 < a <= lambda_min(A)`. Returns a typed error if `a` is not
///   strictly below the smallest Ritz value.
/// - When `lower_bound` is `None`, computes adaptive Golub-Welsch Gauss
///   quadrature `G_m` (still refusing any non-positive Ritz value) and
///   estimates convergence from successive monotone Gauss differences
///   `|G_m - G_{m_prev}|`. This heuristic can understate the true quadrature
///   error because it is not a two-sided enclosure.
///
/// Uses full two-pass modified Gram-Schmidt reorthogonalization so finite
/// precision does not introduce ghost Ritz values.
pub fn lanczos_quadrature_log<F>(
    v: &[f64],
    op: &mut F,
    lower_bound: Option<f64>,
    max_steps: usize,
    quad_tol: f64,
    check_every: usize,
) -> Result<QuadratureEstimate>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<()>,
{
    lanczos_quadrature_log_inner(
        v,
        op,
        lower_bound,
        max_steps,
        quad_tol,
        check_every,
        v.len(),
    )
}

fn lanczos_quadrature_log_inner<F>(
    v: &[f64],
    op: &mut F,
    lower_bound: Option<f64>,
    max_steps: usize,
    quad_tol: f64,
    check_every: usize,
    effective_dim: usize,
) -> Result<QuadratureEstimate>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<()>,
{
    let n = v.len();
    if n == 0 {
        return Err(slq_err("empty probe vector"));
    }
    let eff_dim = effective_dim.min(n).max(1);
    if !all_finite(v) {
        return Err(slq_err("probe vector contains non-finite entries"));
    }
    if let Some(lb) = lower_bound
        && !(lb > 0.0 && lb.is_finite())
    {
        return Err(slq_err(
            "lower_bound for ln quadrature must be finite and positive",
        ));
    }
    if !(quad_tol >= 0.0 && quad_tol.is_finite()) {
        return Err(slq_err("quad_tol must be finite and non-negative"));
    }
    let norm = norm2_slice(v);
    if !norm.is_finite() {
        return Err(slq_err("probe norm is not finite"));
    }
    if norm == 0.0 {
        return Ok(QuadratureEstimate {
            value: 0.0,
            lower: 0.0,
            upper: 0.0,
            error_estimate: 0.0,
            bracketed: lower_bound.is_some(),
            first_moment: 0.0,
            second_moment: 0.0,
            steps: 0,
            matvecs: 0,
            invariant_breakdown: true,
        });
    }
    let steps_cap = max_steps.min(eff_dim).max(1);
    let check_stride = check_every.max(1);
    let norm_sq = norm * norm;

    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(steps_cap);
    let q0: Vec<f64> = v.iter().map(|&x| x / norm).collect();
    basis.push(q0);

    let mut alpha = Vec::with_capacity(steps_cap);
    let mut beta = Vec::with_capacity(steps_cap);
    let mut w = vec![0.0; n];
    let mut first_moment = 0.0;
    let mut second_moment = 0.0;

    let mut prev_gauss: Option<f64> = None;
    let mut last_est: Option<QuadratureEstimate> = None;

    for j in 0..steps_cap {
        w.fill(0.0);
        op(&basis[j], &mut w)?;
        let matvecs = j + 1;
        if !all_finite(&w) {
            return Err(slq_err(
                "operator produced non-finite output in Lanczos quadrature",
            ));
        }
        let action_scale = norm2_slice(&w);
        if !action_scale.is_finite() {
            return Err(slq_err("non-finite Lanczos operator scale"));
        }
        let a_j = dot_slice(&basis[j], &w);
        if !a_j.is_finite() {
            return Err(slq_err("non-finite Lanczos alpha"));
        }
        alpha.push(a_j);

        for (slot, &qj) in w.iter_mut().zip(basis[j].iter()) {
            *slot -= a_j * qj;
        }
        if j > 0 {
            let b_prev = beta[j - 1];
            for (slot, &qprev) in w.iter_mut().zip(basis[j - 1].iter()) {
                *slot -= b_prev * qprev;
            }
        }
        project_out_basis(&mut w, &basis);
        let b_j = norm2_slice(&w);
        if !b_j.is_finite() {
            return Err(slq_err("non-finite Lanczos beta"));
        }
        if j == 0 {
            first_moment = norm_sq * a_j;
            second_moment = norm_sq * (a_j * a_j + b_j * b_j);
        }

        let m = j + 1;
        let breakdown_tol = lanczos_breakdown_tol(n, action_scale);
        let invariant = b_j <= breakdown_tol || m == eff_dim;

        if invariant {
            let (gauss, _) = eval_gauss_ln(&alpha, &beta[..m - 1], norm_sq)?;
            return Ok(QuadratureEstimate {
                value: gauss,
                lower: gauss,
                upper: gauss,
                error_estimate: 0.0,
                bracketed: lower_bound.is_some(),
                first_moment,
                second_moment,
                steps: m,
                matvecs,
                invariant_breakdown: true,
            });
        }

        let is_last = m == steps_cap;
        let should_check = is_last || (m >= 2 && m % check_stride == 0);
        if should_check {
            let (gauss, ritz_min) = eval_gauss_ln(&alpha, &beta[..m - 1], norm_sq)?;
            if let Some(lb) = lower_bound {
                if !ritz_min.is_finite() || lb >= ritz_min {
                    return Err(slq_err("lower_bound is not strictly below Ritz minimum"));
                }
                let (gr_d, gr_e) = gauss_radau_tridiag(&alpha, &beta[..m - 1], b_j, lb)?;
                let (radau, _) = eval_gauss_ln(&gr_d, &gr_e, norm_sq)?;
                if !radau.is_finite() || !gauss.is_finite() {
                    return Err(slq_err("non-finite Gauss or Gauss-Radau quadrature value"));
                }
                let (lower, upper) = if radau <= gauss {
                    (radau, gauss)
                } else if radau - gauss <= 1e-11 * (1.0 + gauss.abs()) {
                    (gauss, radau)
                } else {
                    return Err(slq_err(
                        "Gauss-Radau lower bound exceeded Gauss upper bound",
                    ));
                };
                let value = 0.5 * (lower + upper);
                let error_estimate = 0.5 * (upper - lower);
                let est = QuadratureEstimate {
                    value,
                    lower,
                    upper,
                    error_estimate,
                    bracketed: true,
                    first_moment,
                    second_moment,
                    steps: m,
                    matvecs,
                    invariant_breakdown: false,
                };
                if error_estimate <= quad_tol || is_last {
                    return Ok(est);
                }
                last_est = Some(est);
            } else {
                if let Some(prev) = prev_gauss {
                    let diff = (prev - gauss).abs();
                    let est = QuadratureEstimate {
                        value: gauss,
                        lower: gauss - diff,
                        upper: gauss,
                        error_estimate: diff,
                        bracketed: false,
                        first_moment,
                        second_moment,
                        steps: m,
                        matvecs,
                        invariant_breakdown: false,
                    };
                    if diff <= quad_tol || is_last {
                        return Ok(est);
                    }
                    last_est = Some(est);
                } else if is_last {
                    return Ok(QuadratureEstimate {
                        value: gauss,
                        lower: gauss,
                        upper: gauss,
                        error_estimate: f64::INFINITY,
                        bracketed: false,
                        first_moment,
                        second_moment,
                        steps: m,
                        matvecs,
                        invariant_breakdown: false,
                    });
                }
                prev_gauss = Some(gauss);
            }
        }

        beta.push(b_j);
        let q_next: Vec<f64> = w.iter().map(|&x| x / b_j).collect();
        basis.push(q_next);
    }

    last_est.ok_or_else(|| slq_err("Lanczos quadrature completed with no estimate"))
}

/// Adaptive Lanczos quadrature for `v^T f(A) v` on a symmetric operator `A` and
/// arbitrary scalar function `f` (e.g. Matsubara `sinh_tail`).
///
/// Estimates convergence from successive Lanczos Gauss quadratures or exact
/// invariant-subspace breakdown.
pub fn lanczos_quadrature_fn<F, G>(
    v: &[f64],
    op: &mut F,
    mut func: G,
    max_steps: usize,
    quad_tol: f64,
) -> Result<QuadratureEstimate>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<()>,
    G: FnMut(f64) -> Result<f64>,
{
    let n = v.len();
    if n == 0 {
        return Err(slq_err("empty probe vector"));
    }
    if !all_finite(v) {
        return Err(slq_err("probe vector contains non-finite entries"));
    }
    if !(quad_tol >= 0.0 && quad_tol.is_finite()) {
        return Err(slq_err("quad_tol must be finite and non-negative"));
    }
    let norm = norm2_slice(v);
    if !norm.is_finite() {
        return Err(slq_err("probe norm is not finite"));
    }
    if norm == 0.0 {
        return Ok(QuadratureEstimate {
            value: 0.0,
            lower: 0.0,
            upper: 0.0,
            error_estimate: 0.0,
            bracketed: false,
            first_moment: 0.0,
            second_moment: 0.0,
            steps: 0,
            matvecs: 0,
            invariant_breakdown: true,
        });
    }
    let steps_cap = max_steps.min(n).max(1);
    let norm_sq = norm * norm;

    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(steps_cap);
    basis.push(v.iter().map(|&x| x / norm).collect());
    let mut alpha = Vec::with_capacity(steps_cap);
    let mut beta = Vec::with_capacity(steps_cap);
    let mut w = vec![0.0; n];
    let mut prev_val: Option<f64> = None;
    let mut first_moment = 0.0;
    let mut second_moment = 0.0;

    for j in 0..steps_cap {
        w.fill(0.0);
        op(&basis[j], &mut w)?;
        let matvecs = j + 1;
        if !all_finite(&w) {
            return Err(slq_err(
                "operator produced non-finite output in Lanczos quadrature",
            ));
        }
        let action_scale = norm2_slice(&w);
        if !action_scale.is_finite() {
            return Err(slq_err("non-finite Lanczos operator scale"));
        }
        let a_j = dot_slice(&basis[j], &w);
        if !a_j.is_finite() {
            return Err(slq_err("non-finite Lanczos alpha"));
        }
        alpha.push(a_j);
        for (slot, &qj) in w.iter_mut().zip(basis[j].iter()) {
            *slot -= a_j * qj;
        }
        if j > 0 {
            let b_prev = beta[j - 1];
            for (slot, &qprev) in w.iter_mut().zip(basis[j - 1].iter()) {
                *slot -= b_prev * qprev;
            }
        }
        project_out_basis(&mut w, &basis);
        let b_j = norm2_slice(&w);
        if !b_j.is_finite() {
            return Err(slq_err("non-finite Lanczos beta"));
        }
        if j == 0 {
            first_moment = norm_sq * a_j;
            second_moment = norm_sq * (a_j * a_j + b_j * b_j);
        }
        let m = j + 1;
        let breakdown_tol = lanczos_breakdown_tol(n, action_scale);
        let invariant = b_j <= breakdown_tol || m == n;

        let eig = tridiag_eigh(&alpha, &beta[..m - 1])?;
        let mut sum = Acc::new();
        for col in 0..m {
            let fv = func(eig.values[col])?;
            if !fv.is_finite() {
                return Err(slq_err("scalar function returned non-finite value"));
            }
            let wt = eig.vectors[col];
            sum.add_prod(wt * wt, fv);
        }
        let val = norm_sq * sum.value();
        if !val.is_finite() {
            return Err(slq_err("Lanczos quadrature sum was not finite"));
        }

        if invariant {
            return Ok(QuadratureEstimate {
                value: val,
                lower: val,
                upper: val,
                error_estimate: 0.0,
                bracketed: false,
                first_moment,
                second_moment,
                steps: m,
                matvecs,
                invariant_breakdown: true,
            });
        }

        if let Some(prev) = prev_val {
            let diff = (val - prev).abs();
            if diff <= quad_tol || m == steps_cap {
                return Ok(QuadratureEstimate {
                    value: val,
                    lower: val - diff,
                    upper: val + diff,
                    error_estimate: diff,
                    bracketed: false,
                    first_moment,
                    second_moment,
                    steps: m,
                    matvecs,
                    invariant_breakdown: false,
                });
            }
        } else if m == steps_cap {
            return Ok(QuadratureEstimate {
                value: val,
                lower: val,
                upper: val,
                error_estimate: f64::INFINITY,
                bracketed: false,
                first_moment,
                second_moment,
                steps: m,
                matvecs,
                invariant_breakdown: false,
            });
        }
        prev_val = Some(val);
        beta.push(b_j);
        basis.push(w.iter().map(|&x| x / b_j).collect());
    }

    Err(slq_err(
        "Lanczos quadrature exhausted without producing an estimate",
    ))
}

/// Configuration for [`pcg_solve`].
///
/// The struct is non_exhaustive: build it from [`Default`] and the `with_*` setters.
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub struct PcgConfig {
    /// Target relative true residual `||b - A x||_2 / ||b||_2`.
    pub rel_tol: f64,
    /// Maximum CG iterations.
    pub max_iter: usize,
    /// Apply the operator once more at the solution and require the true
    /// residual to meet `rel_tol`. Without it the recurrence residual decides
    /// and [`PcgResult::rel_residual`] reports that one. Default `true`.
    pub certify: bool,
    /// Return the iterate reached, with [`PcgStatus::NonPositiveCurvature`]
    /// or [`PcgStatus::IterationLimit`], where the solver would otherwise
    /// refuse. Default `false`.
    pub partial: bool,
}

with_setters!(PcgConfig {
    with_rel_tol => rel_tol: val f64,
    with_max_iter => max_iter: val usize,
    with_certify => certify: val bool,
    with_partial => partial: val bool,
});

impl Default for PcgConfig {
    fn default() -> Self {
        Self {
            rel_tol: 1e-8,
            max_iter: 1000,
            certify: true,
            partial: false,
        }
    }
}

/// How [`pcg_solve`] ended.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PcgStatus {
    /// The residual met `rel_tol`.
    Converged,
    /// The iteration budget ended first. Only with [`PcgConfig::partial`].
    IterationLimit,
    /// A search direction had curvature `p^T A p` that is not positive and
    /// finite, before the step along it. Only with [`PcgConfig::partial`].
    NonPositiveCurvature,
}

/// Outcome of [`pcg_solve`].
///
/// The struct is non-exhaustive, so a field added later is not a breaking
/// change.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct PcgResult {
    /// Converged solution vector `x`.
    pub solution: Vec<f64>,
    /// Number of CG iterations performed.
    pub iterations: usize,
    /// Total operator applications (including final true-residual certification).
    pub matvecs: usize,
    /// Relative residual `||b - A x||_2 / ||b||_2`: the certified true
    /// residual, or the recurrence residual of the last iterate when
    /// [`PcgConfig::certify`] is off or the solve did not converge.
    pub rel_residual: f64,
    /// How the solve ended. Always [`PcgStatus::Converged`] unless
    /// [`PcgConfig::partial`] is set.
    pub status: PcgStatus,
}

/// Preconditioned Conjugate Gradient for symmetric positive definite `A x = b`
/// on the orthogonal complement of `deflate`.
///
/// `deflate` is orthonormalized before the projection. A vector whose length
/// is not `rhs.len()`, or whose entries are not finite, is refused. Dependent
/// vectors contribute one direction.
///
/// Refuses non-positive curvature (`p^T A p <= 0`), non-positive preconditioner
/// inner products (`r^T z <= 0`), non-finite outputs, or failure to meet the
/// certified true residual `rel_tol` within `max_iter` steps.
/// [`PcgConfig::partial`] turns the first and the last of these into a
/// returned iterate with its [`PcgStatus`], and [`PcgConfig::certify`] set to
/// `false` accepts the recurrence residual without the extra operator
/// application.
pub fn pcg_solve<F, P>(
    rhs: &[f64],
    op: &mut F,
    precond: &mut P,
    deflate: &[Vec<f64>],
    config: PcgConfig,
) -> Result<PcgResult>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<()>,
    P: FnMut(&[f64], &mut [f64]) -> Result<()>,
{
    let n = rhs.len();
    if n == 0 {
        return Err(slq_err("PCG right-hand side is empty"));
    }
    if !all_finite(rhs) {
        return Err(slq_err("PCG right-hand side is not finite"));
    }
    if !(config.rel_tol > 0.0 && config.rel_tol.is_finite()) || config.max_iter == 0 {
        return Err(slq_err("invalid PCG tolerance or iteration budget"));
    }
    let deflate_basis = orthonormalize_vectors(deflate, n)?;

    let rhs_norm = norm2_slice(rhs);
    if !rhs_norm.is_finite() {
        return Err(slq_err("PCG right-hand side norm is not finite"));
    }
    let mut b = rhs.to_vec();
    if !deflate_basis.is_empty() {
        project_out_basis(&mut b, &deflate_basis);
    }
    let b_norm = norm2_slice(&b);
    if !b_norm.is_finite() {
        return Err(slq_err("PCG projected RHS norm is not finite"));
    }
    if b_norm <= 1e-12 * rhs_norm {
        return Ok(PcgResult {
            solution: vec![0.0; n],
            iterations: 0,
            matvecs: 0,
            rel_residual: 0.0,
            status: PcgStatus::Converged,
        });
    }

    let mut x = vec![0.0; n];
    let mut r = b.clone();
    let mut z = vec![0.0; n];
    precond(&r, &mut z)?;
    if !all_finite(&z) {
        return Err(slq_err("PCG preconditioner produced non-finite output"));
    }
    if !deflate_basis.is_empty() {
        project_out_basis(&mut z, &deflate_basis);
    }
    let mut p = z.clone();
    let mut rz = dot_slice(&r, &z);
    if !(rz > 0.0 && rz.is_finite()) {
        return Err(slq_err(
            "PCG preconditioner is not positive definite on residual",
        ));
    }

    let mut ap = vec![0.0; n];
    let mut matvecs = 0usize;
    let mut r_norm = b_norm;

    for iter in 1..=config.max_iter {
        ap.fill(0.0);
        op(&p, &mut ap)?;
        matvecs += 1;
        if !all_finite(&ap) {
            return Err(slq_err("PCG operator produced non-finite output"));
        }
        if !deflate_basis.is_empty() {
            project_out_basis(&mut ap, &deflate_basis);
        }
        let pap = dot_slice(&p, &ap);
        if !(pap > 0.0 && pap.is_finite()) {
            if config.partial {
                return Ok(PcgResult {
                    solution: x,
                    iterations: iter - 1,
                    matvecs,
                    rel_residual: r_norm / b_norm,
                    status: PcgStatus::NonPositiveCurvature,
                });
            }
            return Err(slq_err("PCG encountered non-positive operator curvature"));
        }
        let alpha = rz / pap;
        if !alpha.is_finite() {
            return Err(slq_err("PCG step length overflowed"));
        }
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        if !deflate_basis.is_empty() {
            project_out_basis(&mut r, &deflate_basis);
        }
        r_norm = norm2_slice(&r);
        if !r_norm.is_finite() {
            return Err(slq_err("PCG residual became non-finite"));
        }
        if r_norm <= config.rel_tol * b_norm {
            if !config.certify {
                return Ok(PcgResult {
                    solution: x,
                    iterations: iter,
                    matvecs,
                    rel_residual: r_norm / b_norm,
                    status: PcgStatus::Converged,
                });
            }
            // Certify true residual explicitly.
            ap.fill(0.0);
            op(&x, &mut ap)?;
            matvecs += 1;
            if !all_finite(&ap) {
                return Err(slq_err("PCG true-residual matvec was not finite"));
            }
            if !deflate_basis.is_empty() {
                project_out_basis(&mut ap, &deflate_basis);
            }
            let mut true_r = vec![0.0; n];
            for i in 0..n {
                true_r[i] = b[i] - ap[i];
            }
            let true_norm = norm2_slice(&true_r);
            let rel = true_norm / b_norm;
            if rel.is_finite() && rel <= config.rel_tol {
                return Ok(PcgResult {
                    solution: x,
                    iterations: iter,
                    matvecs,
                    rel_residual: rel,
                    status: PcgStatus::Converged,
                });
            }
            // Replace drifted recurrence residual and continue.
            r_norm = true_norm;
            r = true_r;
        }

        z.fill(0.0);
        precond(&r, &mut z)?;
        if !all_finite(&z) {
            return Err(slq_err("PCG preconditioner produced non-finite output"));
        }
        if !deflate_basis.is_empty() {
            project_out_basis(&mut z, &deflate_basis);
        }
        let rz_new = dot_slice(&r, &z);
        if !(rz_new >= 0.0 && rz_new.is_finite()) {
            return Err(slq_err("PCG preconditioner lost positive definiteness"));
        }
        let beta = if rz > 0.0 { rz_new / rz } else { 0.0 };
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }

    if config.partial {
        return Ok(PcgResult {
            solution: x,
            iterations: config.max_iter,
            matvecs,
            rel_residual: r_norm / b_norm,
            status: PcgStatus::IterationLimit,
        });
    }
    Err(slq_err(
        "PCG exhausted iteration budget before meeting rel_tol",
    ))
}

/// One deflated approximate eigenpair `(eigenvalue, vector)` with verified
/// residual norm `||A v - eigenvalue * v||_2`.
///
/// The struct is non-exhaustive, so a field added later is not a breaking
/// change. [`lanczos_extreme_pairs`] returns converged pairs. A caller that
/// supplies its own pairs to [`SlqDeflation`] starts from [`Self::new`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct DeflatedPair {
    /// Ritz eigenvalue.
    pub eigenvalue: f64,
    /// Nonzero eigenvector direction. Screening normalizes it and removes
    /// components in the kernel and previously accepted pair directions.
    pub vector: Vec<f64>,
    /// Verified residual norm for the normalized vector direction
    /// `v_hat`: `||P_kernel A v_hat - eigenvalue * v_hat||_2`.
    pub residual: f64,
}

impl DeflatedPair {
    /// Eigenvalue, direction, and residual norm of one supplied pair.
    ///
    /// ```
    /// use rgmin::DeflatedPair;
    ///
    /// let pair = DeflatedPair::new(1.5, vec![0.0, 1.0], 1e-8);
    /// assert_eq!(pair.eigenvalue, 1.5);
    /// assert_eq!(pair.vector, vec![0.0, 1.0]);
    /// assert_eq!(pair.residual, 1e-8);
    /// ```
    #[must_use]
    pub fn new(eigenvalue: f64, vector: Vec<f64>, residual: f64) -> Self {
        Self {
            eigenvalue,
            vector,
            residual,
        }
    }
}

/// Configuration for [`lanczos_extreme_pairs`].
///
/// The struct is non_exhaustive: build it from [`Default`] and the `with_*` setters.
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub struct ExtremePairsConfig {
    /// Eigenvalues strictly below this threshold are classified as negative
    /// (default `0.0`).
    pub neg_threshold: f64,
    /// Maximum absolute residual for negative eigenvalues.
    pub neg_abs_tol: f64,
    /// Target relative error on `ln |lambda|` for negative eigenvalues; requires
    /// `residual^2 / (|lambda| * gap) <= neg_log_tol`.
    pub neg_log_tol: f64,
    /// Number of lowest positive eigenpairs to keep and converge (at least 1 so
    /// a positive lower bound can be certified).
    pub num_low_positive: usize,
    /// Number of highest positive eigenpairs to keep and converge for deflation.
    pub num_high_positive: usize,
    /// Target residual for converged positive deflation pairs.
    pub pos_residual_tol: f64,
    /// Krylov subspace size before thick restart (`subspace_dim > kept`).
    pub subspace_dim: usize,
    /// Maximum number of thick-restart cycles.
    pub max_restarts: usize,
    /// Deterministic seed for initial and restart vectors.
    pub seed: u64,
}

with_setters!(ExtremePairsConfig {
    with_neg_threshold => neg_threshold: val f64,
    with_neg_abs_tol => neg_abs_tol: val f64,
    with_neg_log_tol => neg_log_tol: val f64,
    with_num_low_positive => num_low_positive: val usize,
    with_num_high_positive => num_high_positive: val usize,
    with_pos_residual_tol => pos_residual_tol: val f64,
    with_subspace_dim => subspace_dim: val usize,
    with_max_restarts => max_restarts: val usize,
    with_seed => seed: val u64,
});

impl Default for ExtremePairsConfig {
    fn default() -> Self {
        Self {
            neg_threshold: 0.0,
            neg_abs_tol: 1e-8,
            neg_log_tol: 1e-8,
            num_low_positive: 1,
            num_high_positive: 0,
            pos_residual_tol: 1e-8,
            subspace_dim: 16,
            max_restarts: 20,
            seed: 0,
        }
    }
}

/// Output of [`lanczos_extreme_pairs`].
///
/// The struct is non-exhaustive, so a field added later is not a breaking
/// change.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct ExtremePairsReport {
    /// Converged negative eigenpairs (`eigenvalue < neg_threshold`), sorted ascending.
    pub negative: Vec<DeflatedPair>,
    /// Converged positive eigenpairs for optional SLQ variance deflation.
    pub positive_deflation: Vec<DeflatedPair>,
    /// Heuristic Ritz-minus-residual estimate (`min_positive_ritz - residual`)
    /// of the smallest positive eigenvalue on `kernel^perp`. This is a
    /// spectral scale estimate, not a guaranteed lower bound on `lambda_min`
    /// unless `span_exhausted` is true.
    pub positive_lower_estimate: f64,
    /// Smallest positive Ritz value observed.
    pub min_positive_ritz: f64,
    /// Largest positive Ritz value observed.
    pub max_positive_ritz: f64,
    /// True if Lanczos spanned the entire `dim - kernel.len()` subspace.
    pub span_exhausted: bool,
    /// Total operator applications used.
    pub matvecs: usize,
    /// True if negative modes, lowest-positive residual ratio, and target
    /// positive deflation residuals all converged within `max_restarts`.
    pub converged: bool,
}

fn fresh_orthogonal_unit(
    n: usize,
    rng: &mut SplitMix64,
    kernel: &[Vec<f64>],
    basis: &[Vec<f64>],
) -> Option<Vec<f64>> {
    for _ in 0..16 {
        let mut v: Vec<f64> = (0..n).map(|_| rng.next_unit_f64()).collect();
        if !kernel.is_empty() {
            project_out_basis(&mut v, kernel);
        }
        if !basis.is_empty() {
            project_out_basis(&mut v, basis);
        }
        let nrm = norm2_slice(&v);
        if nrm.is_finite() && nrm > 1e-12 {
            for slot in &mut v {
                *slot /= nrm;
            }
            return Some(v);
        }
    }
    // Deterministic fallback sweep over coordinate axes.
    for axis in 0..n {
        let mut v = vec![0.0; n];
        v[axis] = 1.0;
        if !kernel.is_empty() {
            project_out_basis(&mut v, kernel);
        }
        if !basis.is_empty() {
            project_out_basis(&mut v, basis);
        }
        let nrm = norm2_slice(&v);
        if nrm.is_finite() && nrm > (n as f64) * f64::EPSILON {
            for slot in &mut v {
                *slot /= nrm;
            }
            return Some(v);
        }
    }
    None
}

fn validate_extreme_pairs_config(config: ExtremePairsConfig) -> Result<()> {
    if !config.neg_threshold.is_finite() {
        return Err(slq_err("ExtremePairsConfig neg_threshold must be finite"));
    }
    if !(config.neg_abs_tol >= 0.0 && config.neg_abs_tol.is_finite()) {
        return Err(slq_err(
            "ExtremePairsConfig neg_abs_tol must be finite and non-negative",
        ));
    }
    if !(config.neg_log_tol >= 0.0 && config.neg_log_tol.is_finite()) {
        return Err(slq_err(
            "ExtremePairsConfig neg_log_tol must be finite and non-negative",
        ));
    }
    if config.num_low_positive == 0 {
        return Err(slq_err(
            "ExtremePairsConfig num_low_positive must be positive",
        ));
    }
    if !(config.pos_residual_tol >= 0.0 && config.pos_residual_tol.is_finite()) {
        return Err(slq_err(
            "ExtremePairsConfig pos_residual_tol must be finite and non-negative",
        ));
    }
    if config.subspace_dim == 0 {
        return Err(slq_err("ExtremePairsConfig subspace_dim must be positive"));
    }
    Ok(())
}

/// Deflated thick-restart Lanczos on the orthogonal complement of `kernel`.
///
/// `kernel` is orthonormalized before the iteration, so a redundant or
/// non-unit basis does not shrink the complement or leak into the Ritz
/// values. A non-finite [`ExtremePairsConfig`] field is refused.
///
/// Finds negative eigenvalues (with residual checks on `ln |lambda|`),
/// estimates the bottom of the positive spectrum, and collects converged
/// extreme positive eigenpairs for SLQ variance deflation.
pub fn lanczos_extreme_pairs<F>(
    dim: usize,
    op: &mut F,
    kernel: &[Vec<f64>],
    config: ExtremePairsConfig,
) -> Result<ExtremePairsReport>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<()>,
{
    if dim == 0 {
        return Err(slq_err("operator dimension must be positive"));
    }
    validate_extreme_pairs_config(config)?;
    let kernel_basis = orthonormalize_vectors(kernel, dim)?;
    let effective_dim = dim - kernel_basis.len();
    if effective_dim == 0 {
        return Ok(ExtremePairsReport {
            negative: Vec::new(),
            positive_deflation: Vec::new(),
            positive_lower_estimate: 1.0,
            min_positive_ritz: 1.0,
            max_positive_ritz: 1.0,
            span_exhausted: true,
            matvecs: 0,
            converged: true,
        });
    }

    let mut rng = SplitMix64::new(config.seed);
    let m_max = config.subspace_dim.max(6).min(effective_dim);
    let want_low = config.num_low_positive.max(1);
    let want_high = config.num_high_positive;

    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(m_max + 1);
    let start = fresh_orthogonal_unit(dim, &mut rng, &kernel_basis, &[])
        .ok_or_else(|| slq_err("failed to construct start vector orthogonal to kernel"))?;
    basis.push(start);

    let mut kept = 0usize;
    let mut kept_theta: Vec<f64> = Vec::new();
    let mut kept_sigma: Vec<f64> = Vec::new();
    let mut matvecs = 0usize;
    let mut w = vec![0.0; dim];

    let mut last_values: Vec<f64> = Vec::new();
    let mut last_vecs: Vec<Vec<f64>> = Vec::new();
    let mut last_res: Vec<f64> = Vec::new();
    let mut final_neg_ok = false;
    let mut final_low_bound_ok = false;
    let mut final_target_pos_ok = false;
    let mut final_span_exhausted = false;

    for cycle in 0..=config.max_restarts {
        // Build projected matrix B of size m x m via thick-restart Lanczos.
        let mut alphas = Vec::with_capacity(m_max);
        let mut betas = Vec::with_capacity(m_max);
        let mut restart_couplings = Vec::with_capacity(kept);
        let mut final_beta = 0.0;
        let mut next_q: Option<Vec<f64>> = None;

        for j in kept..m_max {
            w.fill(0.0);
            op(&basis[j], &mut w)?;
            matvecs += 1;
            if !all_finite(&w) {
                return Err(slq_err(
                    "operator produced non-finite output in thick-restart Lanczos",
                ));
            }
            if !kernel_basis.is_empty() {
                project_out_basis(&mut w, &kernel_basis);
            }
            let action_scale = norm2_slice(&w);
            if !action_scale.is_finite() {
                return Err(slq_err("non-finite Lanczos operator scale"));
            }

            if j == kept && kept > 0 {
                restart_couplings.clear();
                for i in 0..kept {
                    let s = dot_slice(&basis[i], &w);
                    restart_couplings.push(s);
                    for (slot, &qi) in w.iter_mut().zip(basis[i].iter()) {
                        *slot -= s * qi;
                    }
                }
            }

            let a_j = dot_slice(&basis[j], &w);
            if !a_j.is_finite() {
                return Err(slq_err("non-finite Lanczos diagonal entry"));
            }
            alphas.push(a_j);
            for (slot, &qj) in w.iter_mut().zip(basis[j].iter()) {
                *slot -= a_j * qj;
            }
            if j > kept {
                let b_prev = betas[j - kept - 1];
                for (slot, &qprev) in w.iter_mut().zip(basis[j - 1].iter()) {
                    *slot -= b_prev * qprev;
                }
            }
            if !kernel_basis.is_empty() {
                project_out_basis(&mut w, &kernel_basis);
            }
            project_out_basis(&mut w, &basis);
            let b_j = norm2_slice(&w);
            if !b_j.is_finite() {
                return Err(slq_err("non-finite Lanczos subdiagonal entry"));
            }

            let built = j + 1;
            let breakdown_tol = lanczos_breakdown_tol(dim, action_scale);
            if built == m_max || built == effective_dim {
                if b_j > breakdown_tol && built < effective_dim {
                    final_beta = b_j;
                    next_q = Some(w.iter().map(|&x| x / b_j).collect());
                } else {
                    final_beta = 0.0;
                    next_q = None;
                }
                break;
            }

            if b_j <= breakdown_tol {
                betas.push(0.0);
                if let Some(fresh) = fresh_orthogonal_unit(dim, &mut rng, &kernel_basis, &basis) {
                    basis.push(fresh);
                } else {
                    final_beta = 0.0;
                    next_q = None;
                    break;
                }
            } else {
                betas.push(b_j);
                basis.push(w.iter().map(|&x| x / b_j).collect());
            }
        }

        let m = basis.len();
        let mut b_mat = vec![0.0; m * m];
        for i in 0..kept {
            b_mat[i * m + i] = kept_theta[i];
            if kept < m {
                let sig = if i < restart_couplings.len() {
                    0.5 * (kept_sigma[i] + restart_couplings[i])
                } else {
                    kept_sigma[i]
                };
                b_mat[i * m + kept] = sig;
                b_mat[kept * m + i] = sig;
            }
        }
        for (idx, &a_val) in alphas.iter().enumerate() {
            let row = kept + idx;
            b_mat[row * m + row] = a_val;
            if idx < betas.len() && row + 1 < m {
                let b_val = betas[idx];
                b_mat[row * m + (row + 1)] = b_val;
                b_mat[(row + 1) * m + row] = b_val;
            }
        }

        let eig = sym_eigh(&b_mat, m)?;
        let mut ritz_vecs = Vec::with_capacity(m);
        let mut ritz_res = Vec::with_capacity(m);
        for col in 0..m {
            let mut rv = vec![0.0; dim];
            for row in 0..m {
                let coeff = eig.vectors[row * m + col];
                if coeff == 0.0 {
                    continue;
                }
                for d_idx in 0..dim {
                    rv[d_idx] += coeff * basis[row][d_idx];
                }
            }
            let r_est = final_beta * eig.vectors[(m - 1) * m + col].abs();
            ritz_vecs.push(rv);
            ritz_res.push(r_est);
        }

        // Check convergence of all negative eigenvalues and the lowest positive eigenvalue.
        let mut neg_indices = Vec::new();
        let mut pos_indices = Vec::new();
        for idx in 0..m {
            if eig.values[idx] < config.neg_threshold {
                neg_indices.push(idx);
            } else {
                pos_indices.push(idx);
            }
        }

        let min_pos_val = pos_indices.first().map(|&i| eig.values[i]).unwrap_or(1.0);
        let min_pos_res = pos_indices.first().map(|&i| ritz_res[i]).unwrap_or(0.0);

        let mut neg_ok = true;
        for &idx in &neg_indices {
            let lam = eig.values[idx];
            let res = ritz_res[idx];
            let gap = (min_pos_val - lam).abs();
            let denom = lam.abs() * gap;
            if denom <= 0.0 || !denom.is_finite() {
                neg_ok = false;
                continue;
            }
            let log_err = (res * res) / denom;
            if !(res <= config.neg_abs_tol && log_err <= config.neg_log_tol) {
                neg_ok = false;
            }
        }

        let lower_bound_cand = min_pos_val - min_pos_res;
        let low_bound_ok = lower_bound_cand > 0.0 && min_pos_res <= 0.25 * min_pos_val;

        // Check whether desired positive deflation pairs converged.
        let mut target_pos_ok = true;
        let check_low = want_low.min(pos_indices.len());
        for &idx in pos_indices.iter().take(check_low) {
            if ritz_res[idx] > config.pos_residual_tol {
                target_pos_ok = false;
            }
        }
        let check_high = want_high.min(pos_indices.len().saturating_sub(check_low));
        for &idx in pos_indices.iter().rev().take(check_high) {
            if ritz_res[idx] > config.pos_residual_tol {
                target_pos_ok = false;
            }
        }

        last_values = eig.values;
        last_vecs = ritz_vecs;
        last_res = ritz_res;

        let span_exhausted = m == effective_dim || next_q.is_none();
        final_neg_ok = neg_ok;
        final_low_bound_ok = low_bound_ok;
        final_target_pos_ok = target_pos_ok;
        final_span_exhausted = span_exhausted;
        if (neg_ok && low_bound_ok && target_pos_ok)
            || span_exhausted
            || cycle == config.max_restarts
        {
            break;
        }

        // Select Ritz pairs to retain across the thick restart:
        // all negative modes + lowest positive + highest positive, capped strictly below m_max - 2.
        let max_keep = m_max.saturating_sub(4).max(1).min(m - 1);
        let mut selected: Vec<usize> = Vec::new();
        for &idx in &neg_indices {
            if selected.len() < max_keep {
                selected.push(idx);
            }
        }
        let low_keep = (want_low + 4).min(pos_indices.len());
        for &idx in pos_indices.iter().take(low_keep) {
            if selected.len() < max_keep && !selected.contains(&idx) {
                selected.push(idx);
            }
        }
        let high_keep = (want_high + 2).min(pos_indices.len());
        for &idx in pos_indices.iter().rev().take(high_keep) {
            if selected.len() < max_keep && !selected.contains(&idx) {
                selected.push(idx);
            }
        }
        selected.sort_unstable();

        kept = selected.len();
        kept_theta = selected.iter().map(|&idx| last_values[idx]).collect();
        kept_sigma = selected
            .iter()
            .map(|&idx| final_beta * eig.vectors[(m - 1) * m + idx])
            .collect();

        let mut new_basis = Vec::with_capacity(m_max + 1);
        for &idx in &selected {
            let mut v = last_vecs[idx].clone();
            if !kernel_basis.is_empty() {
                project_out_basis(&mut v, &kernel_basis);
            }
            project_out_basis(&mut v, &new_basis);
            let nrm = norm2_slice(&v);
            if nrm > 0.0 && nrm.is_finite() {
                for slot in &mut v {
                    *slot /= nrm;
                }
            }
            new_basis.push(v);
        }
        let mut q_restart = match next_q {
            Some(q) => q,
            None => break,
        };
        if !kernel_basis.is_empty() {
            project_out_basis(&mut q_restart, &kernel_basis);
        }
        project_out_basis(&mut q_restart, &new_basis);
        let qn = norm2_slice(&q_restart);
        if !(qn > 1e-12 && qn.is_finite()) {
            break;
        }
        for slot in &mut q_restart {
            *slot /= qn;
        }
        new_basis.push(q_restart);
        basis = new_basis;
    }

    // Build final report from last_values / last_vecs / last_res.
    let mut negative = Vec::new();
    let mut pos_candidates = Vec::new();
    for idx in 0..last_values.len() {
        let pair = DeflatedPair {
            eigenvalue: last_values[idx],
            vector: last_vecs[idx].clone(),
            residual: last_res[idx],
        };
        if pair.eigenvalue < config.neg_threshold {
            negative.push(pair);
        } else {
            pos_candidates.push(pair);
        }
    }

    let min_positive_ritz = pos_candidates.first().map(|p| p.eigenvalue).unwrap_or(1.0);
    let min_positive_res = pos_candidates.first().map(|p| p.residual).unwrap_or(0.0);
    let max_positive_ritz = pos_candidates.last().map(|p| p.eigenvalue).unwrap_or(1.0);

    let positive_lower_estimate = if pos_candidates.is_empty() {
        1.0
    } else {
        min_positive_ritz - min_positive_res
    };

    // Honor all convergence criteria including the restart limit.
    let mut converged = positive_lower_estimate > 0.0
        && positive_lower_estimate.is_finite()
        && final_neg_ok
        && final_low_bound_ok
        && final_target_pos_ok;
    for pair in &negative {
        let gap = (min_positive_ritz - pair.eigenvalue).abs();
        let denom = pair.eigenvalue.abs() * gap;
        if denom <= 0.0 || !denom.is_finite() {
            converged = false;
            continue;
        }
        let log_err = (pair.residual * pair.residual) / denom;
        if !(pair.residual <= config.neg_abs_tol && log_err <= config.neg_log_tol) {
            converged = false;
        }
    }

    // Keep positive Ritz pairs that are converged well enough for variance deflation
    // (those furthest from 1.0 in |ln(lambda)|).
    let mut positive_deflation = Vec::new();
    if positive_lower_estimate > 0.0 {
        let mut eligible: Vec<DeflatedPair> = pos_candidates
            .into_iter()
            .filter(|p| {
                p.eigenvalue > 0.0
                    && p.residual <= config.pos_residual_tol
                    && (p.residual * p.residual)
                        / (2.0 * positive_lower_estimate * positive_lower_estimate)
                        <= config.neg_log_tol
            })
            .collect();
        eligible.sort_by(|a, b| b.eigenvalue.ln().abs().total_cmp(&a.eigenvalue.ln().abs()));
        let cap = want_low.saturating_add(want_high);
        eligible.truncate(cap);
        positive_deflation = eligible;
    }

    Ok(ExtremePairsReport {
        negative,
        positive_deflation,
        positive_lower_estimate,
        min_positive_ritz,
        max_positive_ritz,
        span_exhausted: final_span_exhausted,
        matvecs,
        converged,
    })
}

/// Probe distribution for [`slq_logdet_deflated`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeStrategy {
    /// Standard i.i.d. Rademacher `{-1, +1}^n` probes projected onto the
    /// non-deflated subspace.
    Rademacher,
    /// Strided-color randomized probing: partitions indices `0..n` into
    /// `stride` disjoint color classes grouped by `block_size` (e.g. `block_size = d`
    /// for Fourier modes so modes in the same color satisfy `|k - k'| >= stride`).
    /// Each sample sums one independent Rademacher probe per color class,
    /// eliminating all couplings at distance `< stride` from the variance while
    /// remaining strictly unbiased.
    StridedColors {
        /// Number of disjoint color classes (`>= 1`).
        stride: usize,
        /// Number of contiguous coordinates per block (`>= 1`).
        block_size: usize,
    },
}

/// Stopping rule for stochastic trace sampling in [`slq_logdet_deflated`] and
/// [`slq_logdet_hutchpp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlqStoppingRule {
    /// Draw exactly `max_samples` independent samples without intermediate
    /// peeking, applying the two-sided Student-t quantile at significance level
    /// `alpha = 1 - confidence_level`.
    FixedSamples,
    /// Test stopping only at geometric checkpoints
    /// `min_samples, 2*min_samples, ..., max_samples` (`K` checkpoints total)
    /// using Bonferroni alpha-spending `alpha_k = (1 - confidence_level) / K`.
    /// Under normal sampling, this preserves nominal simultaneous coverage
    /// `>= confidence_level` across all stopping checkpoints.
    AlphaSpending,
}

/// Configuration for [`slq_logdet_deflated`] and [`slq_logdet_hutchpp`].
///
/// The struct is non_exhaustive: build it from [`Default`] and the `with_*` setters.
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub struct SlqConfig {
    /// Probe distribution.
    pub strategy: ProbeStrategy,
    /// Stopping rule controlling Student-t quantile calibration.
    pub stopping_rule: SlqStoppingRule,
    /// Minimum independent samples before the first stopping check (`>= 2`).
    /// Ignored when `stopping_rule == SlqStoppingRule::FixedSamples`.
    pub min_samples: usize,
    /// Maximum independent samples before stopping (`>= 2`; additionally
    /// `>= min_samples` under [`SlqStoppingRule::AlphaSpending`]).
    pub max_samples: usize,
    /// Maximum Lanczos steps per probe vector.
    pub max_lanczos_steps: usize,
    /// Quadrature check stride inside [`lanczos_quadrature_log`].
    pub quad_check_every: usize,
    /// Target total error estimate on `ln |det'(A)|`.
    pub target_tol: f64,
    /// Nominal two-sided confidence level in `(0.5, 1.0)` (e.g. `0.995`).
    /// Exact Student-t quantiles are computed for `df = samples - 1` (with
    /// Bonferroni alpha-spending when `stopping_rule == AlphaSpending`).
    pub confidence_level: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

with_setters!(SlqConfig {
    with_strategy => strategy: val ProbeStrategy,
    with_stopping_rule => stopping_rule: val SlqStoppingRule,
    with_min_samples => min_samples: val usize,
    with_max_samples => max_samples: val usize,
    with_max_lanczos_steps => max_lanczos_steps: val usize,
    with_quad_check_every => quad_check_every: val usize,
    with_target_tol => target_tol: val f64,
    with_confidence_level => confidence_level: val f64,
    with_seed => seed: val u64,
});

impl Default for SlqConfig {
    fn default() -> Self {
        Self {
            strategy: ProbeStrategy::Rademacher,
            stopping_rule: SlqStoppingRule::FixedSamples,
            min_samples: 8,
            max_samples: 32,
            max_lanczos_steps: 32,
            quad_check_every: 2,
            target_tol: 1e-3,
            confidence_level: 0.995,
            seed: 0,
        }
    }
}

/// Output of [`slq_logdet_deflated`] and [`slq_logdet_hutchpp`].
///
/// The error fields represent a-posteriori stochastic confidence intervals
/// combined with quadrature and first-order deflation error estimates; they
/// are probabilistic estimates, not deterministic enclosures.
///
/// The struct is non-exhaustive, so a field added later is not a breaking
/// change.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct SlqLogDetReport {
    /// Estimated `ln |det'(A)|` on `kernel^perp`.
    pub logabs_det: f64,
    /// Contribution `sum ln |lambda_j^-|` of deflated negative modes.
    pub negative_logabs: f64,
    /// Contribution `sum ln(theta_i^+)` of deflated positive modes.
    pub deflated_positive_logabs: f64,
    /// SLQ trace estimate on the non-deflated positive complement.
    pub stochastic_trace: f64,
    /// First-order deflation approximation error estimate (negative + positive
    /// Ritz residual terms).
    pub deflation_error_estimate: f64,
    /// Quadrature error estimate averaged over samples plus any deterministic
    /// Hutch++ subspace quadrature error.
    pub quadrature_error_estimate: f64,
    /// Sample standard error `s_m / sqrt(m)` across independent samples.
    pub stochastic_se: f64,
    /// Student-t confidence half-width `t_{1 - alpha_eff/2, m-1} * stochastic_se`.
    pub ci_halfwidth: f64,
    /// Combined error estimate
    /// `deflation_error_estimate + quadrature_error_estimate + ci_halfwidth`.
    pub total_error_estimate: f64,
    /// Stated nominal simultaneous confidence level in `(0.5, 1.0)`.
    pub confidence_level: f64,
    /// Stopping rule used to calibrate `ci_halfwidth`.
    pub stopping_rule: SlqStoppingRule,
    /// Number of independent probe passes completed.
    pub samples: usize,
    /// Total probe vectors evaluated (`samples * num_colors + hutchpp_basis`).
    pub probes: usize,
    /// Total operator applications used by SLQ.
    pub matvecs: usize,
    /// True if `total_error_estimate <= config.target_tol`.
    /// This is a probabilistic acceptance check, not a deterministic guarantee.
    pub accepted: bool,
}

/// Continued fraction for the regularized incomplete beta function `I_x(a, b)`
/// (modified Lentz algorithm, Numerical Recipes §6.4).
fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_IT: usize = 200;
    const FPMIN: f64 = 1e-300;
    const EPS: f64 = 3e-15;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = d.recip();
    let mut h = d;
    for m in 1..=MAX_IT {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = d.recip();
        h *= d * c;

        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = d.recip();
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= EPS {
            break;
        }
    }
    h
}

/// Regularized incomplete beta function `I_x(a, b)` for `0 <= x <= 1`, `a > 0`, `b > 0`.
fn reg_inc_beta(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_bt =
        libm::lgamma(a + b) - libm::lgamma(a) - libm::lgamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = ln_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

/// Exact two-sided Student-t tail probability `P(|T_df| >= t)` for `t >= 0`.
fn student_t_two_sided_tail(df: f64, t: f64) -> f64 {
    if t <= 0.0 {
        return 1.0;
    }
    let x = df / (df + t * t);
    reg_inc_beta(x, 0.5 * df, 0.5)
}

/// Exact two-sided Student-t critical value `t > 0` satisfying
/// `P(|T_df| >= t) = alpha` (equivalently the one-sided `1 - alpha / 2`
/// quantile of Student's t distribution with `df >= 1` degrees of freedom).
pub fn student_t_quantile(df: usize, alpha: f64) -> Result<f64> {
    if df == 0 {
        return Err(slq_err("Student-t degrees of freedom must be >= 1"));
    }
    if !(alpha > 0.0 && alpha < 1.0 && alpha.is_finite()) {
        return Err(slq_err("Student-t alpha must lie strictly in (0, 1)"));
    }
    if df == 1 {
        let q = (0.5 * std::f64::consts::PI * alpha).tan().recip();
        if !q.is_finite() || q <= 0.0 {
            return Err(slq_err("Student-t quantile overflowed for df = 1"));
        }
        return Ok(q);
    }
    if df == 2 {
        let denom = alpha * (2.0 - alpha);
        let q = (2.0 * (1.0 - alpha) * (1.0 - alpha) / denom).sqrt();
        if !q.is_finite() || q <= 0.0 {
            return Err(slq_err("Student-t quantile overflowed for df = 2"));
        }
        return Ok(q);
    }
    let df_f = df as f64;
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    while student_t_two_sided_tail(df_f, hi) > alpha {
        hi *= 2.0;
        if !hi.is_finite() || hi > 1e12 {
            return Err(slq_err("Student-t quantile bracketing failed"));
        }
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if student_t_two_sided_tail(df_f, mid) > alpha {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo <= 1e-13 * (1.0 + hi) {
            break;
        }
    }
    let q = 0.5 * (lo + hi);
    if !(q > 0.0 && q.is_finite()) {
        return Err(slq_err("Student-t quantile was not finite"));
    }
    Ok(q)
}

/// Build the predetermined checkpoint schedule for `SlqStoppingRule`.
fn build_checkpoints(min_samples: usize, max_samples: usize, rule: SlqStoppingRule) -> Vec<usize> {
    match rule {
        SlqStoppingRule::FixedSamples => vec![max_samples],
        SlqStoppingRule::AlphaSpending => {
            let mut out = Vec::new();
            let mut cur = min_samples;
            while cur < max_samples {
                out.push(cur);
                let next = cur.saturating_mul(2);
                if next <= cur {
                    break;
                }
                cur = next;
            }
            out.push(max_samples);
            out
        }
    }
}

/// Deflation subspace and spectral-scale inputs for [`slq_logdet_deflated`],
/// [`slq_logdet_deflated_with_cv`], and [`slq_logdet_hutchpp`].
///
/// The struct is non_exhaustive: build it from [`Default`] and the `with_*` setters.
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub struct SlqDeflation<'a> {
    /// Orthonormalized kernel basis vectors projected out before probing.
    pub kernel: &'a [Vec<f64>],
    /// Converged negative eigenpairs deflated analytically.
    pub negative_pairs: &'a [DeflatedPair],
    /// Converged positive eigenpairs deflated analytically.
    pub positive_deflation: &'a [DeflatedPair],
    /// Positive spectral scale estimate (`> 0`) used in first-order deflation
    /// residual estimates.
    pub deflation_lower_estimate: f64,
    /// Optional valid lower bound `0 < a <= lambda_min(A_rem)` enabling left
    /// Gauss-Radau two-sided brackets. Pass `None` to use adaptive Gauss
    /// Lanczos quadrature without a lower-bound assumption.
    pub radau_lower_bound: Option<f64>,
}

impl<'a> Default for SlqDeflation<'a> {
    fn default() -> Self {
        Self {
            kernel: &[],
            negative_pairs: &[],
            positive_deflation: &[],
            deflation_lower_estimate: 1.0,
            radau_lower_bound: None,
        }
    }
}

impl<'a> SlqDeflation<'a> {
    /// Replace [`Self::kernel`].
    ///
    /// Chain it after `default()`.
    #[must_use]
    pub fn with_kernel(mut self, kernel: &'a [Vec<f64>]) -> Self {
        self.kernel = kernel;
        self
    }

    /// Replace [`Self::negative_pairs`].
    ///
    /// Chain it after `default()`.
    #[must_use]
    pub fn with_negative_pairs(mut self, negative_pairs: &'a [DeflatedPair]) -> Self {
        self.negative_pairs = negative_pairs;
        self
    }

    /// Replace [`Self::positive_deflation`].
    ///
    /// Chain it after `default()`.
    #[must_use]
    pub fn with_positive_deflation(mut self, positive_deflation: &'a [DeflatedPair]) -> Self {
        self.positive_deflation = positive_deflation;
        self
    }

    /// Replace [`Self::deflation_lower_estimate`].
    ///
    /// Chain it after `default()`.
    #[must_use]
    pub fn with_deflation_lower_estimate(mut self, deflation_lower_estimate: f64) -> Self {
        self.deflation_lower_estimate = deflation_lower_estimate;
        self
    }

    /// Replace [`Self::radau_lower_bound`].
    ///
    /// A bare value is `Some`; `None` clears it. Chain it after `default()`.
    #[must_use]
    pub fn with_radau_lower_bound(mut self, radau_lower_bound: impl Into<Option<f64>>) -> Self {
        self.radau_lower_bound = radau_lower_bound.into();
        self
    }
}

/// Optional exact polynomial moments `tr(A_rem)` and `tr(A_rem^2)` on the
/// non-deflated subspace for zero-extra-matvec variance reduction.
///
/// The struct is non_exhaustive: build it from [`Default`] and the `with_*` setters.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default)]
pub struct SlqMoments {
    /// Exact `tr(A_rem)` on the complement of the deflated subspace.
    pub trace: Option<f64>,
    /// Exact `tr(A_rem^2)` on the complement of the deflated subspace.
    pub trace_sq: Option<f64>,
}

with_setters!(SlqMoments {
    with_trace => trace: opt f64,
    with_trace_sq => trace_sq: opt f64,
});

/// Combined Hutch++, polynomial-moment, and control-variate trace options for
/// [`slq_logdet_hutchpp`].
///
/// The struct is non_exhaustive: build it from [`Default`] and the `with_*` setters.
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub struct SlqHutchPpOptions {
    /// Exact moments `tr(A_rem)` and `tr(A_rem^2)` when available.
    pub moments: SlqMoments,
    /// Full trace `tr(L_cv)` of the symmetric control variate (`0.0` if unused).
    pub cv_full_trace: f64,
    /// Hutch++ randomized range sketch parameters (`sketch_dim = 0` disables).
    pub hutchpp: HutchPpConfig,
}

with_setters!(SlqHutchPpOptions {
    with_moments => moments: val SlqMoments,
    with_cv_full_trace => cv_full_trace: val f64,
    with_hutchpp => hutchpp: val HutchPpConfig,
});

impl Default for SlqHutchPpOptions {
    fn default() -> Self {
        Self {
            moments: SlqMoments::default(),
            cv_full_trace: 0.0,
            hutchpp: HutchPpConfig::default(),
        }
    }
}

/// Deflated Stochastic Lanczos Quadrature for `ln |det'(A)|` on `kernel^perp`.
///
/// Deflates `kernel`, `negative_pairs`, and `positive_deflation` by projecting
/// onto their orthogonal complement `P_rem = I - U_all U_all^T`, evaluates
/// `sum ln |lambda_j^-| + sum ln(theta_i^+) + tr(ln(P_rem A P_rem |_{range(P_rem)}))`,
/// and reports a-posteriori stochastic confidence intervals plus quadrature
/// and first-order deflation error estimates.
pub fn slq_logdet_deflated<F>(
    dim: usize,
    op: &mut F,
    deflation: SlqDeflation<'_>,
    config: SlqConfig,
) -> Result<SlqLogDetReport>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<()>,
{
    let mut zero_cv = |_z: &[f64]| -> Result<f64> { Ok(0.0) };
    slq_logdet_deflated_with_cv(dim, op, deflation, 0.0, &mut zero_cv, config)
}

/// Configuration for Hutch++ randomized subspace variance reduction inside
/// [`slq_logdet_hutchpp`].
///
/// The struct is non_exhaustive: build it from [`Default`] and the `with_*` setters.
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub struct HutchPpConfig {
    /// Number of independent Rademacher sketch vectors `r` used to build the
    /// deterministic trace subspace `Q` (`0` disables Hutch++).
    pub sketch_dim: usize,
    /// Number of power iterations (`>= 1`) applied to the sketch operator
    /// (`1` forms `Y = B S`, `2` forms `Y = B^2 S`, etc.).
    pub power_iters: usize,
    /// PRNG seed for the sketch matrix `S`, domain-separated from SLQ probes.
    pub sketch_seed: u64,
}

with_setters!(HutchPpConfig {
    with_sketch_dim => sketch_dim: val usize,
    with_power_iters => power_iters: val usize,
    with_sketch_seed => sketch_seed: val u64,
});

impl Default for HutchPpConfig {
    fn default() -> Self {
        Self {
            sketch_dim: 0,
            power_iters: 1,
            sketch_seed: 0x6a09_e667_f3bc_c909,
        }
    }
}

/// Deflated Stochastic Lanczos Quadrature for `ln |det'(A)|` on `kernel^perp`
/// with an optional symmetric control variate `L_cv`.
///
/// Given `cv_full_trace = tr(L_cv)` and `cv_quad(z) = z^T L_cv z`, this uses
/// the exact unbiased identity
/// `tr(ln(M_rem)) = tr(P_rem L_cv P_rem) + E_z[z^T ln(M_rem) z - z^T L_cv z]`,
/// where `tr(P_rem L_cv P_rem) = tr(L_cv) - sum_{u in U_all} u^T L_cv u`.
pub fn slq_logdet_deflated_with_cv<F, C>(
    dim: usize,
    op: &mut F,
    deflation: SlqDeflation<'_>,
    cv_full_trace: f64,
    cv_quad: &mut C,
    config: SlqConfig,
) -> Result<SlqLogDetReport>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<()>,
    C: FnMut(&[f64]) -> Result<f64>,
{
    let mut id_matvec = |x: &[f64], y: &mut [f64]| -> Result<()> {
        y.copy_from_slice(x);
        Ok(())
    };
    slq_logdet_hutchpp(
        dim,
        op,
        deflation,
        cv_quad,
        &mut id_matvec,
        SlqHutchPpOptions {
            moments: SlqMoments::default(),
            cv_full_trace,
            hutchpp: HutchPpConfig {
                sketch_dim: 0,
                power_iters: 1,
                sketch_seed: 0,
            },
        },
        config,
    )
}

/// Deflated Hutch++ Stochastic Lanczos Quadrature for `ln |det'(A)|` on
/// `kernel^perp`, combining:
/// 1. Exact deflation of `kernel`, `negative_pairs`, and `positive_deflation`;
/// 2. Optional exact polynomial moment subtraction (`moments.trace = tr(A_rem)`
///    and optional `moments.trace_sq = tr(A_rem^2)`):
///    uses `tr(ln(A_rem)) = tr(A_rem - I) - 0.5 * tr((A_rem - I)^2) + tr(R_3(A_rem))`,
///    cancelling both `O(A_rem - I)` and `O((A_rem - I)^2)` at zero extra matvecs
///    via `QuadratureEstimate::first_moment` and `second_moment`;
/// 3. An optional symmetric control variate `L_cv` (`options.cv_full_trace`, `cv_quad`);
/// 4. An optional Hutch++ randomized range sketch `Q = orth(P_rem (A - M_cv)^p S)`
///    (Meyer-Musco-Musco-Woodruff 2021) where `cv_matvec` applies `M_cv` (or
///    `I` when no control variate is used). `tr(Q^T B Q)` is evaluated
///    deterministically via `lanczos_quadrature_log` (zero extra deflation error)
///    and the orthogonal complement `P_rem - Q Q^T` is estimated by independent
///    SLQ probes under `config.stopping_rule`.
///
/// A deflated pair whose residual is not a finite non-negative number is
/// refused. A pair direction that repeats another pair, or the kernel, is
/// refused: dropping it and still adding `ln |lambda|` would double-count
/// `logabs_det`.
pub fn slq_logdet_hutchpp<F, C, M>(
    dim: usize,
    op: &mut F,
    deflation: SlqDeflation<'_>,
    cv_quad: &mut C,
    cv_matvec: &mut M,
    options: SlqHutchPpOptions,
    config: SlqConfig,
) -> Result<SlqLogDetReport>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<()>,
    C: FnMut(&[f64]) -> Result<f64>,
    M: FnMut(&[f64], &mut [f64]) -> Result<()>,
{
    let kernel = deflation.kernel;
    let negative_pairs = deflation.negative_pairs;
    let positive_deflation = deflation.positive_deflation;
    let deflation_lower_estimate = deflation.deflation_lower_estimate;
    let radau_lower_bound = deflation.radau_lower_bound;
    let exact_trace_rem = options.moments.trace;
    let exact_trace_sq_rem = options.moments.trace_sq;
    let cv_full_trace = options.cv_full_trace;
    let hutchpp = options.hutchpp;
    if dim == 0 {
        return Err(slq_err("SLQ dimension must be positive"));
    }
    if !(deflation_lower_estimate > 0.0 && deflation_lower_estimate.is_finite()) {
        return Err(slq_err(
            "SLQ deflation_lower_estimate must be finite and positive",
        ));
    }
    if let Some(lb) = radau_lower_bound
        && !(lb > 0.0 && lb.is_finite())
    {
        return Err(slq_err("SLQ radau_lower_bound must be finite and positive"));
    }
    if !cv_full_trace.is_finite() {
        return Err(slq_err("SLQ control-variate trace must be finite"));
    }
    if !(config.target_tol > 0.0 && config.target_tol.is_finite()) {
        return Err(slq_err("SLQ target_tol must be finite and positive"));
    }
    if !(config.confidence_level > 0.5
        && config.confidence_level < 1.0
        && config.confidence_level.is_finite())
    {
        return Err(slq_err(
            "SLQ confidence_level must lie strictly in (0.5, 1.0)",
        ));
    }
    if config.max_samples < 2 {
        return Err(slq_err("SLQ max_samples must be at least 2"));
    }
    let (min_samples, max_samples) = match config.stopping_rule {
        SlqStoppingRule::FixedSamples => (2, config.max_samples),
        SlqStoppingRule::AlphaSpending => {
            if config.min_samples < 2 || config.max_samples < config.min_samples {
                return Err(slq_err(
                    "SLQ AlphaSpending requires 2 <= min_samples <= max_samples",
                ));
            }
            (config.min_samples, config.max_samples)
        }
    };
    let checkpoints = build_checkpoints(min_samples, max_samples, config.stopping_rule);
    let alpha_total = 1.0 - config.confidence_level;
    let alpha_per_check = alpha_total / (checkpoints.len() as f64);

    let (stride, block_size) = match config.strategy {
        ProbeStrategy::Rademacher => (1usize, 1usize),
        ProbeStrategy::StridedColors { stride, block_size } => {
            if stride == 0 || block_size == 0 {
                return Err(slq_err(
                    "StridedColors requires stride >= 1 and block_size >= 1",
                ));
            }
            (stride, block_size)
        }
    };

    let probe_deflate = screen_deflated_pairs(dim, kernel, negative_pairs, positive_deflation)?;

    // Contribution + first-order deflation residual estimate of deflated negative modes.
    let mut negative_logabs = Acc::new();
    let mut deflation_error_estimate = Acc::new();
    for pair in negative_pairs {
        if !(pair.eigenvalue < 0.0 && pair.eigenvalue.is_finite()) {
            return Err(slq_err("negative_pairs contains a non-negative eigenvalue"));
        }
        negative_logabs.add(pair.eigenvalue.abs().ln());
        let gap = (deflation_lower_estimate - pair.eigenvalue).abs();
        let denom_eig = pair.eigenvalue.abs() * gap;
        let denom_schur = pair.eigenvalue.abs() * deflation_lower_estimate;
        if denom_eig <= 0.0
            || !denom_eig.is_finite()
            || denom_schur <= 0.0
            || !denom_schur.is_finite()
        {
            return Err(slq_err(
                "degenerate negative eigenvalue deflation denominator",
            ));
        }
        deflation_error_estimate.add((pair.residual * pair.residual) / denom_eig);
        deflation_error_estimate.add((pair.residual * pair.residual) / denom_schur);
    }
    let negative_logabs = negative_logabs.value();

    // Contribution + first-order deflation residual estimate of deflated positive modes.
    let mut deflated_positive_logabs = Acc::new();
    for pair in positive_deflation {
        if !(pair.eigenvalue > 0.0 && pair.eigenvalue.is_finite()) {
            return Err(slq_err(
                "positive_deflation contains a non-positive eigenvalue",
            ));
        }
        deflated_positive_logabs.add(pair.eigenvalue.ln());
        let denom_schur = pair.eigenvalue * deflation_lower_estimate;
        let denom_self = 2.0 * pair.eigenvalue * pair.eigenvalue;
        if denom_schur <= 0.0
            || !denom_schur.is_finite()
            || denom_self <= 0.0
            || !denom_self.is_finite()
        {
            return Err(slq_err(
                "degenerate positive eigenvalue deflation denominator",
            ));
        }
        deflation_error_estimate.add((pair.residual * pair.residual) / denom_schur);
        deflation_error_estimate.add((pair.residual * pair.residual) / denom_self);
    }
    let deflated_positive_logabs = deflated_positive_logabs.value();
    let deflation_error_estimate = deflation_error_estimate.value();

    let total_deflated = probe_deflate.len();
    if total_deflated >= dim {
        let logabs_det = negative_logabs + deflated_positive_logabs;
        let accepted = deflation_error_estimate <= config.target_tol;
        return Ok(SlqLogDetReport {
            logabs_det,
            negative_logabs,
            deflated_positive_logabs,
            stochastic_trace: 0.0,
            deflation_error_estimate,
            quadrature_error_estimate: 0.0,
            stochastic_se: 0.0,
            ci_halfwidth: 0.0,
            total_error_estimate: deflation_error_estimate,
            confidence_level: config.confidence_level,
            stopping_rule: config.stopping_rule,
            samples: 0,
            probes: 0,
            matvecs: 0,
            accepted,
        });
    }

    // Symmetric positive-definite projected operator on range(P_rem):
    // A_rem x = P_rem A P_rem x, where P_rem = I - U_all U_all^T.
    let mut tmp_in = vec![0.0; dim];
    let mut a_pos = |x: &[f64], y: &mut [f64]| -> Result<()> {
        tmp_in.copy_from_slice(x);
        if !probe_deflate.is_empty() {
            project_out_basis(&mut tmp_in, &probe_deflate);
        }
        op(&tmp_in, y)?;
        if !probe_deflate.is_empty() {
            project_out_basis(y, &probe_deflate);
        }
        Ok(())
    };

    // Exact projected trace of the symmetric control variate:
    // tr(P_rem L_cv P_rem) = tr(L_cv) - sum_{u in probe_deflate} u^T L_cv u.
    let mut cv_projected_trace = Acc::from_value(cv_full_trace);
    for u in &probe_deflate {
        let u_val = cv_quad(u)?;
        if !u_val.is_finite() {
            return Err(slq_err(
                "control variate returned non-finite value on deflation vector",
            ));
        }
        cv_projected_trace.add(-u_val);
    }
    let cv_projected_trace = cv_projected_trace.value();

    // Exact polynomial moment subtraction:
    // - linear only:    tr(A_rem - I_rem) = tr_a_rem - rem_dim
    // - linear + quad:  tr(A_rem - I_rem) - 0.5 * tr((A_rem - I_rem)^2)
    let rem_dim = dim - total_deflated;
    let rem_dim_f = rem_dim as f64;
    let (use_linear_sub, use_quad_sub, linear_offset) = match (exact_trace_rem, exact_trace_sq_rem)
    {
        (Some(tr_a), Some(tr_a2)) => {
            if !tr_a.is_finite() || !tr_a2.is_finite() {
                return Err(slq_err(
                    "exact_trace_rem and exact_trace_sq_rem must be finite",
                ));
            }
            let tr_e = tr_a - rem_dim_f;
            let tr_e2 = tr_a2 - 2.0 * tr_a + rem_dim_f;
            (true, true, tr_e - 0.5 * tr_e2)
        }
        (Some(tr_a), None) => {
            if !tr_a.is_finite() {
                return Err(slq_err("exact_trace_rem must be finite"));
            }
            (true, false, tr_a - rem_dim_f)
        }
        (None, Some(_)) => {
            return Err(slq_err("exact_trace_sq_rem requires exact_trace_rem"));
        }
        (None, None) => (false, false, 0.0),
    };

    // Optional Hutch++ randomized subspace Q inside range(P_rem).
    let sketch_r = hutchpp.sketch_dim.min(rem_dim);
    let power_iters = hutchpp.power_iters.max(1);
    let mut q_basis: Vec<Vec<f64>> = Vec::with_capacity(sketch_r);
    let mut matvecs = 0usize;
    let mut probes = 0usize;
    let mut det_q_trace = Acc::new();
    let mut det_quad_err = Acc::new();

    if sketch_r > 0 {
        let mut s_rng = SplitMix64::new(domain_separated_seed(
            hutchpp.sketch_seed,
            HUTCHPP_SKETCH_DOMAIN,
        ));
        let mut s_cur = vec![0.0; dim];
        let mut s_nxt = vec![0.0; dim];
        let mut s_cv = vec![0.0; dim];
        for _ in 0..sketch_r {
            for slot in &mut s_cur {
                *slot = s_rng.next_rademacher();
            }
            if !probe_deflate.is_empty() {
                let orig = norm2_slice(&s_cur);
                project_out_basis(&mut s_cur, &probe_deflate);
                let projected = norm2_slice(&s_cur);
                if !projected.is_finite() {
                    return Err(slq_err("non-finite projected Hutch++ sketch norm"));
                }
                if projected <= 1e-12 * orig {
                    // What is left of a kernel-aligned sketch is roundoff; the
                    // power iteration would normalise it into a basis vector.
                    s_cur.fill(0.0);
                    continue;
                }
            }
            for _ in 0..power_iters {
                s_nxt.fill(0.0);
                a_pos(&s_cur, &mut s_nxt)?;
                s_cv.fill(0.0);
                cv_matvec(&s_cur, &mut s_cv)?;
                let op_scale = norm2_slice(&s_nxt).max(norm2_slice(&s_cv));
                for (dst, &cv_v) in s_nxt.iter_mut().zip(s_cv.iter()) {
                    *dst -= cv_v;
                }
                matvecs += 1;
                if !all_finite(&s_nxt) {
                    return Err(slq_err(
                        "Hutch++ sketch operator returned non-finite output",
                    ));
                }
                if !probe_deflate.is_empty() {
                    project_out_basis(&mut s_nxt, &probe_deflate);
                }
                let nrm = norm2_slice(&s_nxt);
                if !(nrm.is_finite() && op_scale.is_finite()) {
                    return Err(slq_err("Hutch++ sketch operator scale is not finite"));
                }
                if op_scale == 0.0 || nrm <= HUTCHPP_SKETCH_REL_TOL * op_scale {
                    s_cur.fill(0.0);
                    break;
                }
                for (dst, &val) in s_cur.iter_mut().zip(s_nxt.iter()) {
                    *dst = val / nrm;
                }
            }
            if !probe_deflate.is_empty() {
                project_out_basis(&mut s_cur, &probe_deflate);
            }
            if !q_basis.is_empty() {
                project_out_basis(&mut s_cur, &q_basis);
            }
            let nrm = norm2_slice(&s_cur);
            if nrm.is_finite() && nrm > 1e-12 {
                let q_vec: Vec<f64> = s_cur.iter().map(|&v| v / nrm).collect();
                q_basis.push(q_vec);
            }
        }

        if !q_basis.is_empty() {
            let per_q_quad_tol = (0.05 * config.target_tol) / (q_basis.len() as f64);
            for q in &q_basis {
                let est = lanczos_quadrature_log_inner(
                    q,
                    &mut a_pos,
                    radau_lower_bound,
                    config.max_lanczos_steps,
                    per_q_quad_tol,
                    config.quad_check_every,
                    rem_dim,
                )?;
                let cv_val = cv_quad(q)?;
                if !cv_val.is_finite() {
                    return Err(slq_err(
                        "control variate returned non-finite value on Hutch++ basis",
                    ));
                }
                let lin_val = if use_quad_sub {
                    let z2 = dot_slice(q, q);
                    let e1 = est.first_moment - z2;
                    let e2 = est.second_moment - 2.0 * est.first_moment + z2;
                    e1 - 0.5 * e2
                } else if use_linear_sub {
                    est.first_moment - dot_slice(q, q)
                } else {
                    0.0
                };
                det_q_trace.add(est.value - lin_val - cv_val);
                det_quad_err.add(est.error_estimate);
                probes += 1;
                matvecs += est.matvecs;
            }
        }
    }
    let (det_q_trace, det_quad_err) = (det_q_trace.value(), det_quad_err.value());

    // If Q + probe_deflate spans the entire space, no stochastic trace remains.
    if total_deflated + q_basis.len() >= dim {
        let stochastic_trace = linear_offset + cv_projected_trace + det_q_trace;
        let logabs_det = negative_logabs + deflated_positive_logabs + stochastic_trace;
        let total_err = deflation_error_estimate + det_quad_err;
        return Ok(SlqLogDetReport {
            logabs_det,
            negative_logabs,
            deflated_positive_logabs,
            stochastic_trace,
            deflation_error_estimate,
            quadrature_error_estimate: det_quad_err,
            stochastic_se: 0.0,
            ci_halfwidth: 0.0,
            total_error_estimate: total_err,
            confidence_level: config.confidence_level,
            stopping_rule: config.stopping_rule,
            samples: 0,
            probes,
            matvecs,
            accepted: total_err <= config.target_tol,
        });
    }

    let mut stochastic_project: Vec<Vec<f64>> =
        Vec::with_capacity(probe_deflate.len() + q_basis.len());
    for u in &probe_deflate {
        stochastic_project.push(u.clone());
    }
    for q in &q_basis {
        stochastic_project.push(q.clone());
    }

    let per_color_quad_tol = (0.1 * config.target_tol) / (stride as f64);

    let mut rng = SplitMix64::new(domain_separated_seed(config.seed, HUTCHPP_PROBE_DOMAIN));
    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;
    let mut quad_err_sum = 0.0_f64;
    let mut samples = 0usize;
    let mut probe = vec![0.0; dim];
    let mut next_checkpoint_idx = 0usize;

    for sample_idx in 1..=max_samples {
        let mut sample_val = Acc::new();
        let mut sample_quad_err = Acc::new();
        for color in 0..stride {
            probe.fill(0.0);
            for idx in 0..dim {
                let blk = idx / block_size;
                if blk % stride == color {
                    probe[idx] = rng.next_rademacher();
                }
            }
            if !stochastic_project.is_empty() {
                let orig = norm2_slice(&probe);
                project_out_basis(&mut probe, &stochastic_project);
                let projected = norm2_slice(&probe);
                if !projected.is_finite() {
                    return Err(slq_err("non-finite projected SLQ probe norm"));
                }
                if projected <= 1e-12 * orig {
                    probe.fill(0.0);
                }
            }
            let est = lanczos_quadrature_log_inner(
                &probe,
                &mut a_pos,
                radau_lower_bound,
                config.max_lanczos_steps,
                per_color_quad_tol,
                config.quad_check_every,
                rem_dim,
            )?;
            let cv_val = cv_quad(&probe)?;
            if !cv_val.is_finite() {
                return Err(slq_err(
                    "control variate returned non-finite value on probe",
                ));
            }
            let lin_val = if use_quad_sub {
                let z2 = dot_slice(&probe, &probe);
                let e1 = est.first_moment - z2;
                let e2 = est.second_moment - 2.0 * est.first_moment + z2;
                e1 - 0.5 * e2
            } else if use_linear_sub {
                est.first_moment - dot_slice(&probe, &probe)
            } else {
                0.0
            };
            sample_val.add(est.value - lin_val - cv_val);
            sample_quad_err.add(est.error_estimate);
            probes += 1;
            matvecs += est.matvecs;
        }
        let (sample_val, sample_quad_err) = (sample_val.value(), sample_quad_err.value());
        samples = sample_idx;
        quad_err_sum += sample_quad_err;
        let delta = sample_val - mean;
        mean += delta / (samples as f64);
        let delta2 = sample_val - mean;
        m2 += delta * delta2;

        let is_checkpoint =
            next_checkpoint_idx < checkpoints.len() && samples == checkpoints[next_checkpoint_idx];
        if is_checkpoint {
            next_checkpoint_idx += 1;
            let variance = m2 / ((samples - 1) as f64);
            let se = (variance / (samples as f64)).sqrt();
            let t_mult = student_t_quantile(samples - 1, alpha_per_check)?;
            let ci_halfwidth = t_mult * se;
            let quad_err = det_quad_err + quad_err_sum / (samples as f64);
            let total_err = deflation_error_estimate + quad_err + ci_halfwidth;
            if total_err <= config.target_tol || samples == max_samples {
                let stochastic_trace = linear_offset + cv_projected_trace + det_q_trace + mean;
                let logabs_det = negative_logabs + deflated_positive_logabs + stochastic_trace;
                return Ok(SlqLogDetReport {
                    logabs_det,
                    negative_logabs,
                    deflated_positive_logabs,
                    stochastic_trace,
                    deflation_error_estimate,
                    quadrature_error_estimate: quad_err,
                    stochastic_se: se,
                    ci_halfwidth,
                    total_error_estimate: total_err,
                    confidence_level: config.confidence_level,
                    stopping_rule: config.stopping_rule,
                    samples,
                    probes,
                    matvecs,
                    accepted: total_err <= config.target_tol,
                });
            }
        }
    }

    let variance = if samples > 1 {
        m2 / ((samples - 1) as f64)
    } else {
        0.0
    };
    let se = if samples > 0 {
        (variance / (samples as f64)).sqrt()
    } else {
        f64::INFINITY
    };
    let t_mult = if samples > 1 {
        student_t_quantile(samples - 1, alpha_per_check)?
    } else {
        f64::INFINITY
    };
    let ci_halfwidth = t_mult * se;
    let quad_err = if samples > 0 {
        det_quad_err + quad_err_sum / (samples as f64)
    } else {
        det_quad_err
    };
    let total_err = deflation_error_estimate + quad_err + ci_halfwidth;
    let stochastic_trace = linear_offset + cv_projected_trace + det_q_trace + mean;
    let logabs_det = negative_logabs + deflated_positive_logabs + stochastic_trace;
    Ok(SlqLogDetReport {
        logabs_det,
        negative_logabs,
        deflated_positive_logabs,
        stochastic_trace,
        deflation_error_estimate,
        quadrature_error_estimate: quad_err,
        stochastic_se: se,
        ci_halfwidth,
        total_error_estimate: total_err,
        confidence_level: config.confidence_level,
        stopping_rule: config.stopping_rule,
        samples,
        probes,
        matvecs,
        accepted: total_err <= config.target_tol,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parity_gap(left: &[f64], right: &[f64]) -> f64 {
        let mut a = left.to_vec();
        let mut b = right.to_vec();
        a.sort_by(|x, y| x.total_cmp(y));
        b.sort_by(|x, y| x.total_cmp(y));
        a.iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    }

    #[test]
    fn parity_diff_tridiag_and_sym_eigh() {
        let diag = vec![2.0; 8];
        let off = vec![-1.0; 7];
        let old = tridiag_eigh(&diag, &off).expect("ql");
        let new = crate::tridiagonal_eig(&diag, &off, crate::TridiagVectors::All).expect("ql");
        let tri = parity_gap(&old.values, &new.values);
        assert_eq!(old.values, new.values, "tridiagonal gap {tri:?}");

        let mut dense = vec![0.0; 64];
        for i in 0..8 {
            dense[i * 8 + i] = 2.0;
            if i + 1 < 8 {
                dense[i * 8 + i + 1] = -1.0;
                dense[(i + 1) * 8 + i] = -1.0;
            }
        }
        let graded = vec![
            1.0,
            2f64.powi(-8),
            0.0,
            0.0,
            2f64.powi(-8),
            2f64.powi(-10),
            2f64.powi(-16),
            0.0,
            0.0,
            2f64.powi(-16),
            2f64.powi(-20),
            2f64.powi(-24),
            0.0,
            0.0,
            2f64.powi(-24),
            2f64.powi(-30),
        ];
        let mut worst = tri;
        for (n, matrix) in [(8usize, dense), (4usize, graded)] {
            let old = sym_eigh(&matrix, n).expect("householder");
            let new = crate::symmetric_tridiagonalized(&matrix, n).expect("householder");
            let gap = parity_gap(&old.values, &new.values);
            assert_eq!(old.values, new.values, "dense gap {gap:?}");
            worst = worst.max(gap);
        }
        eprintln!("parity-diff tridiag_sym_eigh {worst:?}");
    }

    fn dense_apply(a: &[f64], n: usize, x: &[f64], y: &mut [f64]) -> Result<()> {
        for i in 0..n {
            let mut s = 0.0;
            for j in 0..n {
                s += a[i * n + j] * x[j];
            }
            y[i] = s;
        }
        Ok(())
    }

    #[test]
    fn tridiag_eigh_matches_1d_laplacian_analytic() {
        let m = 24usize;
        let diag = vec![2.0; m];
        let off = vec![-1.0; m - 1];
        let eig = tridiag_eigh(&diag, &off).expect("tridiag_eigh");
        for k in 1..=m {
            let exact = 2.0 - 2.0 * (std::f64::consts::PI * k as f64 / (m + 1) as f64).cos();
            let gap = (eig.values[k - 1] - exact).abs();
            assert!(
                gap < 1e-13,
                "k={k} got {} exact {exact} gap {gap}",
                eig.values[k - 1]
            );
        }
        // Verify orthonormality.
        for i in 0..m {
            for j in 0..m {
                let mut dot = 0.0;
                for r in 0..m {
                    dot += eig.vectors[r * m + i] * eig.vectors[r * m + j];
                }
                let expect = if i == j { 1.0 } else { 0.0 };
                assert!((dot - expect).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn sym_eigh_matches_reconstructed_matrix() {
        let m = 12usize;
        let mut a = vec![0.0; m * m];
        for i in 0..m {
            for j in 0..=i {
                let v = ((i * 7 + j * 13 + 1) as f64).sin() * 0.4;
                a[i * m + j] = v;
                a[j * m + i] = v;
            }
            a[i * m + i] += (i + 1) as f64;
        }
        let eig = sym_eigh(&a, m).expect("sym_eigh");
        for i in 0..m {
            for j in 0..m {
                let mut recon = 0.0;
                for k in 0..m {
                    recon += eig.vectors[i * m + k] * eig.values[k] * eig.vectors[j * m + k];
                }
                assert!((recon - a[i * m + j]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn gauss_and_gauss_radau_strictly_bracket_log_quadratic_form() {
        let n = 40usize;
        let mut diag = vec![0.0; n];
        for i in 0..n {
            diag[i] = 0.1 + (i as f64) * 0.25;
        }
        let v: Vec<f64> = (0..n).map(|i| ((i + 1) as f64 * 0.7).cos()).collect();
        let exact: f64 = diag.iter().zip(&v).map(|(&d, &x)| x * x * d.ln()).sum();

        let mut op = |x: &[f64], y: &mut [f64]| -> Result<()> {
            for i in 0..n {
                y[i] = diag[i] * x[i];
            }
            Ok(())
        };
        let coarse = lanczos_quadrature_log(&v, &mut op, Some(0.05), 10, 0.0, 2).expect("coarse");
        assert!(coarse.bracketed);
        assert!(
            coarse.lower <= exact + 1e-13,
            "coarse lower {} > exact {exact}",
            coarse.lower
        );
        assert!(
            coarse.upper >= exact - 1e-13,
            "coarse upper {} < exact {exact}",
            coarse.upper
        );
        assert!(coarse.error_estimate > 0.0);

        let est = lanczos_quadrature_log(&v, &mut op, Some(0.05), 38, 1e-10, 2).expect("quad");
        assert!(est.bracketed);
        assert!(
            est.lower <= exact + 1e-13,
            "lower {} > exact {exact}",
            est.lower
        );
        assert!(
            est.upper >= exact - 1e-13,
            "upper {} < exact {exact}",
            est.upper
        );
        assert!((est.value - exact).abs() <= est.error_estimate + 1e-13);
        assert!(
            est.error_estimate <= 1e-10,
            "error_estimate {} exceeded 1e-10 (steps={})",
            est.error_estimate,
            est.steps
        );

        // Adaptive Gauss mode (lower_bound = None) also converges accurately.
        let adapt = lanczos_quadrature_log(&v, &mut op, None, 38, 1e-10, 2).expect("adapt");
        assert!(!adapt.bracketed);
        assert!(
            (adapt.value - exact).abs() < 1e-9,
            "adapt got {} exact {exact}",
            adapt.value
        );

        // Lower bound above lambda_min must return a typed refusal and never panic.
        assert!(lanczos_quadrature_log(&v, &mut op, Some(50.0), 10, 1e-8, 2).is_err());
    }

    #[test]
    fn pcg_solves_spd_with_deflation_and_refuses_indefinite() {
        let n = 20usize;
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            a[i * n + i] = 2.0 + 0.5 * (i as f64);
            if i + 1 < n {
                a[i * n + (i + 1)] = -0.3;
                a[(i + 1) * n + i] = -0.3;
            }
        }
        // Make mode 0 a deflated kernel direction.
        let mut q0 = vec![0.0; n];
        let inv = (n as f64).sqrt().recip();
        q0.fill(inv);
        let rhs: Vec<f64> = (0..n).map(|i| ((i + 1) as f64).sin()).collect();
        let mut op = |x: &[f64], y: &mut [f64]| dense_apply(&a, n, x, y);
        let mut precond = |r: &[f64], z: &mut [f64]| -> Result<()> {
            for i in 0..n {
                z[i] = r[i] / a[i * n + i];
            }
            Ok(())
        };
        let res = pcg_solve(
            &rhs,
            &mut op,
            &mut precond,
            std::slice::from_ref(&q0),
            PcgConfig {
                rel_tol: 1e-12,
                max_iter: 100,
                ..PcgConfig::default()
            },
        )
        .expect("pcg");
        assert!(res.rel_residual <= 1e-12);
        assert!(dot_slice(&res.solution, &q0).abs() < 1e-12);

        // A right-hand side entirely in the kernel is the zero vector in the
        // projected problem, even when projection leaves roundoff behind.
        let kernel = vec![vec![1.0, 1.0, 1.0]];
        let kernel_rhs = vec![1.0, 1.0, 1.0];
        let mut laplacian = |x: &[f64], y: &mut [f64]| {
            let sum = x.iter().sum::<f64>();
            for (slot, &xi) in y.iter_mut().zip(x) {
                *slot = 3.0 * xi - sum;
            }
            Ok(())
        };
        let mut kernel_precond = |r: &[f64], z: &mut [f64]| {
            z.copy_from_slice(r);
            Ok(())
        };
        let kernel_result = pcg_solve(
            &kernel_rhs,
            &mut laplacian,
            &mut kernel_precond,
            &kernel,
            PcgConfig::default(),
        )
        .expect("kernel RHS");
        assert_eq!(kernel_result.iterations, 0);
        assert_eq!(kernel_result.matvecs, 0);
        assert_eq!(kernel_result.solution, vec![0.0; 3]);

        // Indefinite operator must be refused.
        let mut indef = a.clone();
        indef[0] = -10.0;
        let mut op_indef = |x: &[f64], y: &mut [f64]| dense_apply(&indef, n, x, y);
        let mut id = |r: &[f64], z: &mut [f64]| -> Result<()> {
            z.copy_from_slice(r);
            Ok(())
        };
        assert!(
            pcg_solve(
                &rhs,
                &mut op_indef,
                &mut id,
                &[],
                PcgConfig {
                    rel_tol: 1e-10,
                    max_iter: 50,
                    ..PcgConfig::default()
                }
            )
            .is_err()
        );
    }

    #[test]
    fn projected_kernel_probes_are_counted_as_zero() {
        let kernel = vec![vec![1.0, 1.0, 1.0]];
        let seed = (0_u64..)
            .find(|&candidate| {
                let mut rng =
                    SplitMix64::new(domain_separated_seed(candidate, HUTCHPP_PROBE_DOMAIN));
                let first = rng.next_rademacher();
                (0..2).all(|_| rng.next_rademacher() == first)
            })
            .expect("a constant Rademacher probe");
        let mut laplacian = |x: &[f64], y: &mut [f64]| {
            let sum = x.iter().sum::<f64>();
            for (slot, &xi) in y.iter_mut().zip(x) {
                *slot = 3.0 * xi - sum;
            }
            Ok(())
        };
        let report = slq_logdet_deflated(
            3,
            &mut laplacian,
            SlqDeflation::default().with_kernel(&kernel),
            SlqConfig::default()
                .with_max_samples(2)
                .with_max_lanczos_steps(3)
                .with_target_tol(10.0)
                .with_seed(seed),
        )
        .expect("projected Laplacian");
        assert_eq!(report.samples, 2);
        assert!(report.logabs_det.is_finite());
    }

    #[test]
    fn deflated_slq_recovers_indefinite_logabs_det_within_error_estimate() {
        // Construct a 64x64 banded symmetric matrix with:
        // - 1 exact zero mode (constant vector projected out as kernel),
        // - 1 negative mode (-1e-4),
        // - remaining positive modes clustered near 1.0 (like preconditioned Hill).
        let n = 64usize;
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            let k = i as f64;
            a[i * n + i] = if i == 0 {
                0.0
            } else if i == 1 {
                -1e-4
            } else {
                1.0 + 0.8 / (k * k)
            };
        }
        // Add small banded off-diagonal couplings on modes >= 2.
        for i in 2..(n - 1) {
            let c = 0.08 / ((i as f64) * (i as f64));
            a[i * n + (i + 1)] = c;
            a[(i + 1) * n + i] = c;
        }
        // Dense reference log|det'| excluding mode 0.
        let eig = sym_eigh(&a, n).expect("dense ref");
        let mut exact_logdet = 0.0;
        let mut zero_dropped = false;
        for &v in &eig.values {
            if !zero_dropped && v.abs() < 1e-12 {
                zero_dropped = true;
                continue;
            }
            exact_logdet += v.abs().ln();
        }
        let mut kernel = vec![0.0; n];
        kernel[0] = 1.0;

        let mut op = |x: &[f64], y: &mut [f64]| dense_apply(&a, n, x, y);
        let extreme = lanczos_extreme_pairs(
            n,
            &mut op,
            std::slice::from_ref(&kernel),
            ExtremePairsConfig {
                neg_threshold: 0.0,
                neg_abs_tol: 1e-10,
                neg_log_tol: 1e-8,
                num_low_positive: 4,
                num_high_positive: 4,
                pos_residual_tol: 1e-8,
                subspace_dim: 28,
                max_restarts: 12,
                seed: 42,
            },
        )
        .expect("extreme");
        assert!(extreme.converged);
        assert_eq!(extreme.negative.len(), 1);
        assert!((extreme.negative[0].eigenvalue - (-1e-4)).abs() < 1e-11);

        let report = slq_logdet_deflated(
            n,
            &mut op,
            SlqDeflation {
                kernel: std::slice::from_ref(&kernel),
                negative_pairs: &extreme.negative,
                positive_deflation: &extreme.positive_deflation,
                deflation_lower_estimate: extreme.positive_lower_estimate,
                radau_lower_bound: None,
            },
            SlqConfig {
                strategy: ProbeStrategy::StridedColors {
                    stride: 4,
                    block_size: 1,
                },
                stopping_rule: SlqStoppingRule::AlphaSpending,
                min_samples: 8,
                max_samples: 32,
                max_lanczos_steps: 24,
                quad_check_every: 2,
                target_tol: 5e-4,
                confidence_level: 0.995,
                seed: 1337,
            },
        )
        .expect("slq");
        assert!(report.accepted, "report: {report:?}");
        let gap = (report.logabs_det - exact_logdet).abs();
        assert!(
            gap <= report.total_error_estimate,
            "got {} exact {exact_logdet} gap {gap:.3e} est {:.3e}",
            report.logabs_det,
            report.total_error_estimate
        );
    }

    #[test]
    fn lanczos_quadrature_fn_matches_exact_sinh_like_function() {
        let n = 24usize;
        let mut diag = vec![0.0; n];
        for i in 0..n {
            diag[i] = -0.2 + 0.15 * (i as f64);
        }
        let v: Vec<f64> = (0..n).map(|i| ((i + 1) as f64 * 0.43).sin()).collect();
        let f = |x: f64| -> Result<f64> { Ok((1.0 + 0.5 * x * x).ln()) };
        let exact: f64 = diag
            .iter()
            .zip(&v)
            .map(|(&d, &x)| x * x * (1.0 + 0.5 * d * d).ln())
            .sum();
        let mut op = |x: &[f64], y: &mut [f64]| -> Result<()> {
            for i in 0..n {
                y[i] = diag[i] * x[i];
            }
            Ok(())
        };
        let est = lanczos_quadrature_fn(&v, &mut op, f, 20, 1e-11).expect("fn quad");
        assert!((est.value - exact).abs() < 1e-10);
    }

    #[test]
    fn slq_with_control_variate_collapses_variance_on_block_diagonal_perturbation() {
        // 32x32 SPD matrix = block-diagonal 2x2 blocks + tiny off-block coupling.
        // Control variate = exact ln(block-diagonal) cancels intra-block variance.
        let n = 32usize;
        let mut base = vec![0.0; n * n];
        let mut a = vec![0.0; n * n];
        for blk in 0..(n / 2) {
            let i = 2 * blk;
            let k = (blk + 1) as f64;
            let d0 = 1.0 + 0.6 / (k * k);
            let d1 = 1.0 + 0.3 / (k * k);
            let off = 0.25 / (k * k);
            base[i * n + i] = d0;
            base[(i + 1) * n + (i + 1)] = d1;
            base[i * n + (i + 1)] = off;
            base[(i + 1) * n + i] = off;
        }
        a.copy_from_slice(&base);
        for i in 0..(n - 2) {
            let eps = 0.01 / (((i / 2) + 1) as f64).powi(2);
            a[i * n + (i + 2)] += eps;
            a[(i + 2) * n + i] += eps;
        }

        let eig_a = sym_eigh(&a, n).expect("eigh a");
        let exact: f64 = eig_a.values.iter().map(|&v| v.ln()).sum();

        // Build exact ln(base) via dense eigh for the control variate.
        let eig_b = sym_eigh(&base, n).expect("eigh base");
        let cv_trace: f64 = eig_b.values.iter().map(|&v| v.ln()).sum();
        let mut l_cv = vec![0.0; n * n];
        for r in 0..n {
            for c in 0..n {
                let mut s = 0.0;
                for k in 0..n {
                    s += eig_b.vectors[r * n + k] * eig_b.values[k].ln() * eig_b.vectors[c * n + k];
                }
                l_cv[r * n + c] = s;
            }
        }
        let mut op = |x: &[f64], y: &mut [f64]| dense_apply(&a, n, x, y);
        let mut cv_quad = |z: &[f64]| -> Result<f64> {
            let mut tmp = vec![0.0; n];
            dense_apply(&l_cv, n, z, &mut tmp)?;
            Ok(dot_slice(z, &tmp))
        };
        let cfg = SlqConfig {
            strategy: ProbeStrategy::Rademacher,
            stopping_rule: SlqStoppingRule::FixedSamples,
            min_samples: 8,
            max_samples: 8,
            max_lanczos_steps: 20,
            quad_check_every: 2,
            target_tol: 1e-3,
            confidence_level: 0.995,
            seed: 99,
        };
        let defl = SlqDeflation {
            kernel: &[],
            negative_pairs: &[],
            positive_deflation: &[],
            deflation_lower_estimate: 0.5,
            radau_lower_bound: Some(0.5),
        };
        let plain = slq_logdet_deflated(n, &mut op, defl, cfg).expect("plain");
        let with_cv = slq_logdet_deflated_with_cv(n, &mut op, defl, cv_trace, &mut cv_quad, cfg)
            .expect("with_cv");
        assert!(
            with_cv.stochastic_se < 0.1 * plain.stochastic_se,
            "expected >10x SE reduction: cv={:.3e} plain={:.3e}",
            with_cv.stochastic_se,
            plain.stochastic_se
        );
        assert!(
            (with_cv.logabs_det - exact).abs() <= with_cv.total_error_estimate,
            "got {} exact {exact} est {:.3e}",
            with_cv.logabs_det,
            with_cv.total_error_estimate
        );
    }

    #[test]
    fn hutchpp_domain_separates_default_and_matching_seeds() {
        let n = 64usize;
        let exact = (n as f64) * 2.0_f64.ln();
        let run = |probe_seed: u64, sketch_seed: u64, samples: usize| {
            let mut op = |x: &[f64], y: &mut [f64]| {
                for (slot, &xi) in y.iter_mut().zip(x) {
                    *slot = 2.0 * xi;
                }
                Ok(())
            };
            let mut zero_cv = |_z: &[f64]| Ok(0.0);
            let mut id_cv = |x: &[f64], y: &mut [f64]| {
                y.copy_from_slice(x);
                Ok(())
            };
            slq_logdet_hutchpp(
                n,
                &mut op,
                SlqDeflation::default(),
                &mut zero_cv,
                &mut id_cv,
                SlqHutchPpOptions::default().with_hutchpp(
                    HutchPpConfig::default()
                        .with_sketch_dim(8)
                        .with_sketch_seed(sketch_seed),
                ),
                SlqConfig::default()
                    .with_max_samples(samples)
                    .with_max_lanczos_steps(2)
                    .with_seed(probe_seed),
            )
            .expect("Hutch++ diagonal estimate")
        };

        let default = run(
            SlqConfig::default().seed,
            HutchPpConfig::default().sketch_seed,
            SlqConfig::default().max_samples,
        );
        assert!(
            (default.logabs_det - exact).abs() <= default.total_error_estimate,
            "default streams missed: got {}, exact {exact}, error {}",
            default.logabs_det,
            default.total_error_estimate
        );

        let covered = (0_u64..100)
            .filter(|&seed| {
                let report = run(seed, seed, 8);
                (report.logabs_det - exact).abs() <= report.total_error_estimate
            })
            .count();
        assert!(
            covered >= 95,
            "99.5% intervals covered only {covered} of 100 matching-seed runs"
        );
    }

    #[test]
    fn slq_hutchpp_collapses_low_rank_perturbation_variance() {
        // 64x64 SPD matrix = I + low-rank perturbation of rank 6 + tiny 1e-4 tail.
        let n = 64usize;
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            a[i * n + i] = 1.0 + 1e-4 / ((i + 1) as f64).powi(2);
        }
        for r in 0..6 {
            let weight = 0.8 / ((r + 1) as f64);
            let mut v = vec![0.0; n];
            for i in 0..n {
                v[i] = (((i + 1) * (r + 1)) as f64 * 0.29).sin();
            }
            let nrm = norm2_slice(&v);
            for slot in &mut v {
                *slot /= nrm;
            }
            for i in 0..n {
                for j in 0..n {
                    a[i * n + j] += weight * v[i] * v[j];
                }
            }
        }
        let eig = sym_eigh(&a, n).expect("eigh");
        let exact: f64 = eig.values.iter().map(|&v| v.ln()).sum();
        let mut op = |x: &[f64], y: &mut [f64]| dense_apply(&a, n, x, y);
        let mut zero_cv = |_z: &[f64]| Ok(0.0);
        let mut id_cv = |x: &[f64], y: &mut [f64]| {
            y.copy_from_slice(x);
            Ok(())
        };
        let cfg = SlqConfig {
            strategy: ProbeStrategy::Rademacher,
            stopping_rule: SlqStoppingRule::AlphaSpending,
            min_samples: 8,
            max_samples: 16,
            max_lanczos_steps: 24,
            quad_check_every: 2,
            target_tol: 1e-5,
            confidence_level: 0.995,
            seed: 2026,
        };
        let tr_a: f64 = (0..n).map(|i| a[i * n + i]).sum();
        let tr_a2: f64 = a.iter().map(|&v| v * v).sum();
        let rep = slq_logdet_hutchpp(
            n,
            &mut op,
            SlqDeflation {
                kernel: &[],
                negative_pairs: &[],
                positive_deflation: &[],
                deflation_lower_estimate: 0.5,
                radau_lower_bound: None,
            },
            &mut zero_cv,
            &mut id_cv,
            SlqHutchPpOptions {
                moments: SlqMoments {
                    trace: Some(tr_a),
                    trace_sq: Some(tr_a2),
                },
                cv_full_trace: 0.0,
                hutchpp: HutchPpConfig {
                    sketch_dim: 10,
                    power_iters: 2,
                    sketch_seed: 7777,
                },
            },
            cfg,
        )
        .expect("hutchpp");
        assert!(rep.accepted, "rep: {rep:?}");
        assert!(
            (rep.logabs_det - exact).abs() <= rep.total_error_estimate,
            "got {} exact {exact} est {:.3e}",
            rep.logabs_det,
            rep.total_error_estimate
        );
    }

    #[test]
    fn lanczos_quadrature_moments_are_exact() {
        let n = 12usize;
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            a[i * n + i] = 1.0 + 0.25 * (i as f64);
            if i + 1 < n {
                let off = 0.15 * ((i + 1) as f64).sin();
                a[i * n + (i + 1)] = off;
                a[(i + 1) * n + i] = off;
            }
        }
        let v: Vec<f64> = (0..n).map(|i| ((i as f64 + 1.0) * 0.7).cos()).collect();
        let mut av = vec![0.0; n];
        dense_apply(&a, n, &v, &mut av).expect("av");
        let exact_m1 = dot_slice(&v, &av);
        let exact_m2 = dot_slice(&av, &av);

        let mut op = |x: &[f64], y: &mut [f64]| dense_apply(&a, n, x, y);
        let est = lanczos_quadrature_log(&v, &mut op, Some(0.2), 12, 1e-10, 2).expect("log quad");
        assert!(
            (est.first_moment - exact_m1).abs() < 1e-12,
            "first_moment: got {} expected {exact_m1}",
            est.first_moment
        );
        assert!(
            (est.second_moment - exact_m2).abs() < 1e-12,
            "second_moment: got {} expected {exact_m2}",
            est.second_moment
        );
    }

    #[test]
    fn slq_refuses_non_positive_lower_bound() {
        let n = 8usize;
        let mut op = |x: &[f64], y: &mut [f64]| -> Result<()> {
            y.copy_from_slice(x);
            Ok(())
        };
        assert!(
            slq_logdet_deflated(
                n,
                &mut op,
                SlqDeflation {
                    kernel: &[],
                    negative_pairs: &[],
                    positive_deflation: &[],
                    deflation_lower_estimate: 0.0,
                    radau_lower_bound: None,
                },
                SlqConfig {
                    strategy: ProbeStrategy::Rademacher,
                    stopping_rule: SlqStoppingRule::FixedSamples,
                    min_samples: 8,
                    max_samples: 8,
                    max_lanczos_steps: 8,
                    quad_check_every: 2,
                    target_tol: 1e-3,
                    confidence_level: 0.995,
                    seed: 1,
                },
            )
            .is_err()
        );
    }

    #[test]
    fn student_t_quantile_matches_standard_tables() {
        // Exact reference values (two-sided tail alpha = 1 - level):
        let cases: &[(usize, f64, f64)] = &[
            // 95% two-sided (alpha = 0.05)
            (1, 0.05, 12.706_204_736_432_095),
            (2, 0.05, 4.302_652_729_911_275),
            (3, 0.05, 3.182_446_305_284_263),
            (4, 0.05, 2.776_445_105_197_798_7),
            (10, 0.05, 2.228_138_851_964_938_5),
            // 99.5% two-sided (alpha = 0.005)
            (1, 0.005, 127.321_336_468_874_83),
            (2, 0.005, 14.089_047_275_548_754),
            (3, 0.005, 7.453_318_505_150_54),
            (4, 0.005, 5.597_568_368_322_182),
            (7, 0.005, 4.029_337_177_642_779),
            (10, 0.005, 3.581_406_202_090_67),
            (20, 0.005, 3.153_400_532_846_034_4),
            (30, 0.005, 3.029_798_223_646_942_3),
            // 99.73% two-sided (alpha = 0.0027)
            (4, 0.0027, 6.620_071_562_817_905),
            (10, 0.0027, 3.956_889_989_511_066_3),
            (20, 0.0027, 3.422_118_566_423_340_4),
            (1000, 0.0027, 3.007_494_111_288_657),
        ];
        for &(df, alpha, expected) in cases {
            let got = student_t_quantile(df, alpha).expect("quantile");
            let rel = (got - expected).abs() / expected;
            assert!(
                rel < 1e-8,
                "df={df} alpha={alpha}: got {got:.12} expected {expected:.12} rel={rel:.3e}"
            );
            let tail_err = (student_t_two_sided_tail(df as f64, got) - alpha).abs();
            assert!(
                tail_err <= 1e-11 * alpha,
                "df={df} alpha={alpha}: tail residual {tail_err:.3e}"
            );
        }
        assert!(student_t_quantile(0, 0.05).is_err());
        assert!(student_t_quantile(5, 0.0).is_err());
        assert!(student_t_quantile(5, 1.0).is_err());
        assert!(student_t_quantile(5, f64::NAN).is_err());
    }

    #[test]
    fn extreme_pairs_converged_honors_restart_limit() {
        // 80x80 dense SPD matrix with clustered low eigenvalues; with subspace_dim = 8
        // and max_restarts = 0, target positive eigenpairs cannot converge to 1e-12.
        let n = 80usize;
        let mut diag = vec![0.0; n];
        for i in 0..n {
            diag[i] = 0.1 + 0.01 * (i as f64);
        }
        let mut op = |x: &[f64], y: &mut [f64]| -> Result<()> {
            for i in 0..n {
                y[i] = diag[i] * x[i];
            }
            Ok(())
        };
        let rep = lanczos_extreme_pairs(
            n,
            &mut op,
            &[],
            ExtremePairsConfig {
                neg_threshold: 0.0,
                neg_abs_tol: 1e-10,
                neg_log_tol: 1e-8,
                num_low_positive: 4,
                num_high_positive: 2,
                pos_residual_tol: 1e-12,
                subspace_dim: 8,
                max_restarts: 0,
                seed: 7,
            },
        )
        .expect("extreme");
        assert!(
            !rep.converged,
            "expected converged=false when max_restarts=0 cannot meet pos_residual_tol=1e-12"
        );
    }

    #[test]
    fn slq_stopping_rules_honor_fixed_and_alpha_spending_checkpoints() {
        let n = 32usize;
        let diag: Vec<f64> = (0..n)
            .map(|i| 1.0 + 0.2 * ((i as f64 * 0.3).sin()))
            .collect();
        let mut op = |x: &[f64], y: &mut [f64]| -> Result<()> {
            for i in 0..n {
                y[i] = diag[i] * x[i];
            }
            Ok(())
        };
        let defl = SlqDeflation {
            kernel: &[],
            negative_pairs: &[],
            positive_deflation: &[],
            deflation_lower_estimate: 0.5,
            radau_lower_bound: None,
        };
        let fixed = slq_logdet_deflated(
            n,
            &mut op,
            defl,
            SlqConfig {
                strategy: ProbeStrategy::Rademacher,
                stopping_rule: SlqStoppingRule::FixedSamples,
                min_samples: 4,
                max_samples: 12,
                max_lanczos_steps: 16,
                quad_check_every: 2,
                target_tol: 1e2, // huge tol, but FixedSamples must still draw all 12
                confidence_level: 0.995,
                seed: 11,
            },
        )
        .expect("fixed");
        assert_eq!(fixed.samples, 12);
        assert_eq!(fixed.stopping_rule, SlqStoppingRule::FixedSamples);

        let below_default_min = slq_logdet_deflated(
            n,
            &mut op,
            defl,
            SlqConfig::default()
                .with_max_samples(4)
                .with_target_tol(1e2)
                .with_seed(11),
        )
        .expect("fixed below default min");
        assert_eq!(below_default_min.samples, 4);

        let spend = slq_logdet_deflated(
            n,
            &mut op,
            defl,
            SlqConfig {
                strategy: ProbeStrategy::Rademacher,
                stopping_rule: SlqStoppingRule::AlphaSpending,
                min_samples: 8,
                max_samples: 32,
                max_lanczos_steps: 16,
                quad_check_every: 2,
                target_tol: 1e2, // stops at first geometric checkpoint (8)
                confidence_level: 0.995,
                seed: 11,
            },
        )
        .expect("spend");
        assert_eq!(spend.samples, 8);
        assert_eq!(spend.stopping_rule, SlqStoppingRule::AlphaSpending);

        let invalid_spend = SlqConfig::default()
            .with_stopping_rule(SlqStoppingRule::AlphaSpending)
            .with_min_samples(8)
            .with_max_samples(4);
        assert!(slq_logdet_deflated(n, &mut op, defl, invalid_spend).is_err());
    }

    fn slq_what<T: std::fmt::Debug>(result: Result<T>) -> &'static str {
        match result {
            Err(Error::Slq { what }) => what,
            Err(other) => panic!("unexpected error {other}"),
            Ok(value) => panic!("expected Slq error, got {value:?}"),
        }
    }

    fn diag_apply(diag: &[f64]) -> impl FnMut(&[f64], &mut [f64]) -> Result<()> + '_ {
        move |x: &[f64], y: &mut [f64]| {
            for (slot, (&d, &xi)) in y.iter_mut().zip(diag.iter().zip(x.iter())) {
                *slot = d * xi;
            }
            Ok(())
        }
    }

    fn hutchpp_rejection(deflation: SlqDeflation<'_>) -> &'static str {
        let diag = [2.0, 3.0, 4.0, 5.0];
        let mut op = diag_apply(&diag);
        let mut cv = |_z: &[f64]| Ok(0.0);
        let mut id = |x: &[f64], y: &mut [f64]| {
            y.copy_from_slice(x);
            Ok(())
        };
        slq_what(slq_logdet_hutchpp(
            diag.len(),
            &mut op,
            deflation,
            &mut cv,
            &mut id,
            SlqHutchPpOptions::default(),
            SlqConfig::default().with_max_samples(2),
        ))
    }

    #[test]
    fn lanczos_breakdown_is_relative_to_matrix_scale() {
        for &scale in &[1e-16_f64, 1.0, 1e16] {
            let n = 4usize;
            let diag: Vec<f64> = (0..n).map(|i| scale * (1.0 + i as f64)).collect();
            let v = vec![1.0; n];
            let exact_ln: f64 = diag.iter().zip(&v).map(|(&d, &x)| x * x * d.ln()).sum();
            let exact_sq: f64 = diag.iter().zip(&v).map(|(&d, &x)| x * x * d * d).sum();
            let mut op = diag_apply(&diag);
            let est = lanczos_quadrature_log(&v, &mut op, Some(0.5 * scale), n, 0.0, 1)
                .unwrap_or_else(|err| panic!("log scale {scale}: {err}"));
            assert!(
                !(est.invariant_breakdown && est.steps < n),
                "log scale {scale}: bracketed breakdown at step {} of {n}",
                est.steps
            );
            let rel = (est.value - exact_ln).abs() / (1.0 + exact_ln.abs());
            assert!(
                rel < 1e-6,
                "log scale {scale}: got {} exact {exact_ln} rel {rel}",
                est.value
            );

            let est_fn = lanczos_quadrature_fn(&v, &mut op, |x| Ok(x * x), n, 0.0)
                .unwrap_or_else(|err| panic!("fn scale {scale}: {err}"));
            assert!(
                !(est_fn.invariant_breakdown && est_fn.steps < n),
                "fn scale {scale}: breakdown at step {} of {n}",
                est_fn.steps
            );
            let rel_fn = (est_fn.value - exact_sq).abs() / (1.0 + exact_sq.abs());
            assert!(
                rel_fn < 1e-6,
                "fn scale {scale}: got {} exact {exact_sq} rel {rel_fn}",
                est_fn.value
            );

            let pairs = lanczos_extreme_pairs(
                n,
                &mut op,
                &[],
                ExtremePairsConfig {
                    neg_threshold: 0.0,
                    neg_abs_tol: scale,
                    neg_log_tol: 1e-6,
                    num_low_positive: 1,
                    num_high_positive: 0,
                    pos_residual_tol: scale,
                    subspace_dim: n,
                    max_restarts: 2,
                    seed: 3,
                },
            )
            .unwrap_or_else(|err| panic!("pairs scale {scale}: {err}"));
            let rel_min = (pairs.min_positive_ritz - scale).abs() / scale;
            assert!(
                rel_min < 1e-6,
                "pairs scale {scale}: min Ritz {} expected {scale}",
                pairs.min_positive_ritz
            );
        }
    }

    #[test]
    fn orthonormalization_is_scale_relative() {
        for scale in [1e-10_f64, 1e10] {
            let mut v1 = vec![0.0; 4];
            v1[0] = scale;
            let mut v2 = vec![0.0; 4];
            v2[1] = scale;
            let redundant = v1
                .iter()
                .zip(&v2)
                .map(|(&x, &y)| 0.7 * x + 1.3 * y)
                .collect::<Vec<_>>();
            let mut independent = vec![0.0; 4];
            independent[2] = scale;

            let basis = orthonormalize_vectors(&[v1, v2, redundant, independent, vec![0.0; 4]], 4)
                .expect("scaled basis");
            assert_eq!(
                basis.len(),
                3,
                "scale {scale}: kept a redundant direction or dropped an independent one"
            );
            assert!(
                basis[2][2].abs() > 1.0 - 1e-12,
                "scale {scale}: independent direction was not retained"
            );
            for i in 0..basis.len() {
                assert!((norm2_slice(&basis[i]) - 1.0).abs() < 1e-12);
                for j in 0..i {
                    assert!(dot_slice(&basis[i], &basis[j]).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn pcg_partial_reports_the_iterate_and_why_it_stopped() {
        let identity = |r: &[f64], z: &mut [f64]| -> Result<()> {
            z.copy_from_slice(r);
            Ok(())
        };
        // diag(1, 2, 3): three distinct eigenvalues need three iterations.
        let mut spd = |x: &[f64], y: &mut [f64]| -> Result<()> {
            for (i, (slot, &xi)) in y.iter_mut().zip(x).enumerate() {
                *slot = (i + 1) as f64 * xi;
            }
            Ok(())
        };
        let rhs = [1.0, 1.0, 1.0];
        let short = PcgConfig::default()
            .with_rel_tol(1e-12)
            .with_max_iter(1)
            .with_partial(true);
        let mut precond = identity;
        let out = pcg_solve(&rhs, &mut spd, &mut precond, &[], short).expect("partial");
        assert_eq!(out.status, PcgStatus::IterationLimit);
        assert_eq!((out.iterations, out.matvecs), (1, 1));
        // One steepest-descent step from zero: alpha = r.r / r.A r = 3 / 6.
        assert_eq!(out.solution, vec![0.5, 0.5, 0.5]);
        assert!(out.rel_residual > 1e-12);
        let refused = pcg_solve(&rhs, &mut spd, &mut precond, &[], short.with_partial(false));
        assert!(refused.is_err());

        let mut indefinite = |x: &[f64], y: &mut [f64]| -> Result<()> {
            y[0] = x[0];
            y[1] = -x[1];
            Ok(())
        };
        let out = pcg_solve(
            &[0.0, 1.0],
            &mut indefinite,
            &mut precond,
            &[],
            PcgConfig::default().with_partial(true),
        )
        .expect("partial");
        assert_eq!(out.status, PcgStatus::NonPositiveCurvature);
        assert_eq!((out.iterations, out.matvecs), (0, 1));
        assert_eq!(out.solution, vec![0.0, 0.0]);
        assert_eq!(out.rel_residual, 1.0);
    }

    #[test]
    fn pcg_without_certification_saves_one_operator_application() {
        let mut precond = |r: &[f64], z: &mut [f64]| -> Result<()> {
            z.copy_from_slice(r);
            Ok(())
        };
        let mut spd = |x: &[f64], y: &mut [f64]| -> Result<()> {
            for (i, (slot, &xi)) in y.iter_mut().zip(x).enumerate() {
                *slot = (i + 1) as f64 * xi;
            }
            Ok(())
        };
        let rhs = [1.0, -2.0, 0.5];
        let config = PcgConfig::default().with_rel_tol(1e-12);
        let certified = pcg_solve(&rhs, &mut spd, &mut precond, &[], config).expect("certified");
        let plain = pcg_solve(
            &rhs,
            &mut spd,
            &mut precond,
            &[],
            config.with_certify(false),
        )
        .expect("plain");
        assert_eq!(certified.status, PcgStatus::Converged);
        assert_eq!(plain.status, PcgStatus::Converged);
        assert_eq!(plain.iterations, certified.iterations);
        assert_eq!(plain.matvecs + 1, certified.matvecs);
        assert_eq!(plain.solution, certified.solution);
        assert!(plain.rel_residual <= 1e-12);
    }

    #[test]
    fn pcg_validates_and_orthonormalizes_deflation() {
        let n = 6usize;
        let diag: Vec<f64> = (0..n).map(|i| 2.0 + i as f64).collect();
        let mut op = diag_apply(&diag);
        let mut precond = |r: &[f64], z: &mut [f64]| {
            for i in 0..n {
                z[i] = r[i] / diag[i];
            }
            Ok(())
        };
        let rhs = vec![1.0; n];
        let cfg = PcgConfig {
            rel_tol: 1e-12,
            max_iter: 40,
            ..PcgConfig::default()
        };
        let mut nan = vec![1.0; n];
        nan[2] = f64::NAN;
        let why = slq_what(pcg_solve(&rhs, &mut op, &mut precond, &[nan], cfg));
        assert!(
            why.contains("non-finite"),
            "NaN deflation was not refused: {why}"
        );
        let why = slq_what(pcg_solve(
            &rhs,
            &mut op,
            &mut precond,
            &[vec![1.0; n - 1]],
            cfg,
        ));
        assert!(
            why.contains("dimension"),
            "short deflation was not refused: {why}"
        );

        // Same direction twice, not unit length, plus a second direction that
        // is not orthogonal to the first. The solution must miss both.
        let mut q1 = vec![0.0; n];
        q1[0] = 4.0;
        q1[1] = 4.0;
        let q1_again = q1.iter().map(|x| 2.0 * x).collect::<Vec<_>>();
        let mut q2 = vec![0.0; n];
        q2[0] = 3.0;
        let solved = pcg_solve(&rhs, &mut op, &mut precond, &[q1, q1_again, q2], cfg)
            .expect("orthonormalized deflation");
        assert!(solved.rel_residual <= 1e-12);
        assert!(solved.solution[0].abs() < 1e-8);
        assert!(solved.solution[1].abs() < 1e-8);
        assert!(solved.solution[2].abs() > 1e-3);

        let mut tiny = vec![0.0; n];
        tiny[0] = 1e-13;
        let tiny_solved =
            pcg_solve(&rhs, &mut op, &mut precond, &[tiny], cfg).expect("tiny deflation vector");
        assert!(
            tiny_solved.solution[0].abs() < 1e-8,
            "tiny deflation vector was dropped"
        );

        let mut v1 = vec![0.0; n];
        v1[0] = 1e6;
        let mut v2 = vec![0.0; n];
        v2[1] = 1e6;
        let v3 = v1
            .iter()
            .zip(&v2)
            .map(|(&x, &y)| 0.7 * x + 1.3 * y)
            .collect::<Vec<_>>();
        let reference = pcg_solve(&rhs, &mut op, &mut precond, &[v1.clone(), v2.clone()], cfg)
            .expect("two-vector basis");
        let redundant = pcg_solve(&rhs, &mut op, &mut precond, &[v1, v2, v3], cfg)
            .expect("large redundant basis");
        let delta = reference
            .solution
            .iter()
            .zip(&redundant.solution)
            .map(|(&x, &y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt();
        assert!(delta < 1e-10, "redundant basis changed PCG by {delta}");
    }

    #[test]
    fn extreme_pairs_validate_config_and_orthonormalize_kernel() {
        let n = 5usize;
        let diag: Vec<f64> = (1..=n).map(|i| i as f64).collect();
        let mut op = diag_apply(&diag);
        let mut cfg = ExtremePairsConfig {
            neg_threshold: 0.0,
            neg_abs_tol: 1e-8,
            neg_log_tol: 1e-8,
            num_low_positive: 1,
            num_high_positive: 0,
            pos_residual_tol: 1e-8,
            subspace_dim: n,
            max_restarts: 2,
            seed: 1,
        };
        cfg.neg_threshold = f64::NAN;
        let why = slq_what(lanczos_extreme_pairs(n, &mut op, &[], cfg));
        assert!(
            why.contains("neg_threshold"),
            "NaN neg_threshold was not refused: {why}"
        );
        cfg.neg_threshold = 0.0;
        cfg.neg_abs_tol = f64::NAN;
        let why = slq_what(lanczos_extreme_pairs(n, &mut op, &[], cfg));
        assert!(
            why.contains("neg_abs_tol"),
            "NaN neg_abs_tol was not refused: {why}"
        );

        cfg.neg_abs_tol = -1.0;
        assert!(slq_what(lanczos_extreme_pairs(n, &mut op, &[], cfg)).contains("neg_abs_tol"));
        cfg.neg_abs_tol = 1e-6;
        cfg.neg_log_tol = f64::NAN;
        assert!(slq_what(lanczos_extreme_pairs(n, &mut op, &[], cfg)).contains("neg_log_tol"));
        cfg.neg_log_tol = -1.0;
        assert!(slq_what(lanczos_extreme_pairs(n, &mut op, &[], cfg)).contains("neg_log_tol"));
        cfg.neg_log_tol = 1e-8;
        cfg.pos_residual_tol = f64::NAN;
        assert!(slq_what(lanczos_extreme_pairs(n, &mut op, &[], cfg)).contains("pos_residual_tol"));
        cfg.pos_residual_tol = -1.0;
        assert!(slq_what(lanczos_extreme_pairs(n, &mut op, &[], cfg)).contains("pos_residual_tol"));
        cfg.pos_residual_tol = 1e-8;
        cfg.num_low_positive = 0;
        assert!(slq_what(lanczos_extreme_pairs(n, &mut op, &[], cfg)).contains("num_low_positive"));
        cfg.num_low_positive = 1;
        cfg.subspace_dim = 0;
        assert!(slq_what(lanczos_extreme_pairs(n, &mut op, &[], cfg)).contains("subspace_dim"));
        cfg.subspace_dim = n;
        cfg.neg_abs_tol = 1e-6;
        let mut redundant = vec![0.0; n];
        redundant[0] = 2.0;
        let scaled = redundant.iter().map(|x| 5.0 * x).collect::<Vec<_>>();
        let rep =
            lanczos_extreme_pairs(n, &mut op, &[redundant, scaled], cfg).expect("redundant kernel");
        assert!(
            (rep.min_positive_ritz - 2.0).abs() < 1e-6,
            "redundant kernel leaked eigenvalue 1: {}",
            rep.min_positive_ritz
        );

        let mut tiny = vec![0.0; n];
        tiny[0] = 1e-13;
        let rep = lanczos_extreme_pairs(n, &mut op, &[tiny], cfg).expect("tiny kernel vector");
        assert!(
            (rep.min_positive_ritz - 2.0).abs() < 1e-6,
            "tiny kernel vector was dropped: {}",
            rep.min_positive_ritz
        );

        let mut v1 = vec![0.0; n];
        v1[0] = 1e6;
        let mut v2 = vec![0.0; n];
        v2[1] = 1e6;
        let v3 = v1
            .iter()
            .zip(&v2)
            .map(|(&x, &y)| 0.7 * x + 1.3 * y)
            .collect::<Vec<_>>();
        let rep =
            lanczos_extreme_pairs(n, &mut op, &[v1, v2, v3], cfg).expect("large redundant kernel");
        assert!(
            (rep.min_positive_ritz - 3.0).abs() < 1e-6,
            "large redundant kernel invented a direction: {}",
            rep.min_positive_ritz
        );
        let mut overcomplete = (0..n)
            .map(|idx| {
                let mut vector = vec![0.0; n];
                vector[idx] = 1e6;
                vector
            })
            .collect::<Vec<_>>();
        overcomplete.push(vec![1e6; n]);
        assert_eq!(orthonormalize_vectors(&overcomplete, n).unwrap().len(), n);

        let mut tilt = vec![0.0; n];
        tilt[0] = 1.0;
        tilt[1] = 1.0;
        let mut axis = vec![0.0; n];
        axis[0] = 1.0;
        let rep = lanczos_extreme_pairs(n, &mut op, &[tilt, axis], cfg).expect("tilted kernel");
        assert!(
            (rep.min_positive_ritz - 3.0).abs() < 1e-6,
            "non-orthogonal kernel left a direction in: {}",
            rep.min_positive_ritz
        );
    }

    #[test]
    fn hutchpp_rejects_nan_residual_and_duplicate_pairs() {
        let n = 4usize;
        let diag = vec![10.0, 2.0, 3.0, 4.0];
        let mut op = diag_apply(&diag);
        let mut cv = |_z: &[f64]| Ok(0.0);
        let mut id = |x: &[f64], y: &mut [f64]| {
            y.copy_from_slice(x);
            Ok(())
        };
        let cfg = SlqConfig {
            strategy: ProbeStrategy::Rademacher,
            stopping_rule: SlqStoppingRule::FixedSamples,
            min_samples: 2,
            max_samples: 2,
            max_lanczos_steps: 4,
            quad_check_every: 1,
            target_tol: 1.0,
            confidence_level: 0.9,
            seed: 1,
        };
        let options = SlqHutchPpOptions::default();
        let mut axis = vec![0.0; n];
        axis[0] = 1.0;
        let nan_pair = DeflatedPair {
            eigenvalue: -2.0,
            vector: axis.clone(),
            residual: f64::NAN,
        };
        let why = slq_what(slq_logdet_hutchpp(
            n,
            &mut op,
            SlqDeflation {
                kernel: &[],
                negative_pairs: std::slice::from_ref(&nan_pair),
                positive_deflation: &[],
                deflation_lower_estimate: 1.0,
                radau_lower_bound: None,
            },
            &mut cv,
            &mut id,
            options,
            cfg,
        ));
        assert!(
            why.contains("residual"),
            "NaN residual was not refused: {why}"
        );

        let pair = DeflatedPair {
            eigenvalue: -2.0,
            vector: axis.clone(),
            residual: 0.0,
        };
        let why = slq_what(slq_logdet_hutchpp(
            n,
            &mut op,
            SlqDeflation {
                kernel: &[],
                negative_pairs: &[pair.clone(), pair.clone()],
                positive_deflation: &[],
                deflation_lower_estimate: 1.0,
                radau_lower_bound: None,
            },
            &mut cv,
            &mut id,
            options,
            cfg,
        ));
        assert!(
            why.contains("double-count"),
            "duplicate pair was not refused: {why}"
        );

        let mut tiny_axis = vec![0.0; n];
        tiny_axis[0] = 1e-13;
        let tiny_pair = DeflatedPair {
            eigenvalue: 10.0,
            vector: tiny_axis,
            residual: 0.0,
        };
        let tiny = slq_logdet_hutchpp(
            n,
            &mut op,
            SlqDeflation {
                kernel: &[],
                negative_pairs: &[],
                positive_deflation: std::slice::from_ref(&tiny_pair),
                deflation_lower_estimate: 1.0,
                radau_lower_bound: None,
            },
            &mut cv,
            &mut id,
            options,
            cfg,
        )
        .expect("tiny pair remains in projector");
        let exact = 240.0_f64.ln();
        assert!(
            (tiny.logabs_det - exact).abs() < 1e-12,
            "tiny pair gave {} instead of {exact}",
            tiny.logabs_det
        );

        let mut near_duplicate = vec![0.0; n];
        near_duplicate[0] = 9e-5;
        near_duplicate[1] = 9.5e-13;
        let near_pair = DeflatedPair {
            eigenvalue: 2.0,
            vector: near_duplicate,
            residual: 0.0,
        };
        let unit_pair = DeflatedPair {
            eigenvalue: 10.0,
            vector: {
                let mut vector = vec![0.0; n];
                vector[0] = 1.0;
                vector
            },
            residual: 0.0,
        };
        let near = slq_logdet_hutchpp(
            n,
            &mut op,
            SlqDeflation {
                kernel: &[],
                negative_pairs: &[],
                positive_deflation: &[unit_pair, near_pair],
                deflation_lower_estimate: 1.0,
                radau_lower_bound: None,
            },
            &mut cv,
            &mut id,
            options,
            cfg,
        )
        .expect("near-duplicate pair remains in projector");
        assert!(
            (near.logabs_det - exact).abs() < 1e-12,
            "near-duplicate pair gave {} instead of {exact}",
            near.logabs_det
        );

        let positive = DeflatedPair {
            eigenvalue: 8.0,
            vector: axis.clone(),
            residual: f64::INFINITY,
        };
        let why = slq_what(slq_logdet_hutchpp(
            n,
            &mut op,
            SlqDeflation {
                kernel: &[],
                negative_pairs: &[],
                positive_deflation: std::slice::from_ref(&positive),
                deflation_lower_estimate: 1.0,
                radau_lower_bound: None,
            },
            &mut cv,
            &mut id,
            options,
            cfg,
        ));
        assert!(
            why.contains("residual"),
            "infinite residual was not refused: {why}"
        );

        let mut other = vec![0.0; n];
        other[1] = 1.0;
        let second = DeflatedPair {
            eigenvalue: -3.0,
            vector: other,
            residual: 0.0,
        };
        let rep = slq_logdet_hutchpp(
            n,
            &mut op,
            SlqDeflation {
                kernel: &[],
                negative_pairs: &[pair, second],
                positive_deflation: &[],
                deflation_lower_estimate: 1.0,
                radau_lower_bound: None,
            },
            &mut cv,
            &mut id,
            options,
            cfg,
        )
        .expect("independent pairs");
        let expect = 2.0_f64.ln() + 3.0_f64.ln();
        assert!((rep.negative_logabs - expect).abs() < 1e-12);

        let mut v1 = vec![0.0; n];
        v1[0] = 1e6;
        let mut v2 = vec![0.0; n];
        v2[1] = 1e6;
        let v3 = v1
            .iter()
            .zip(&v2)
            .map(|(&x, &y)| 0.7 * x + 1.3 * y)
            .collect::<Vec<_>>();
        let large_kernel = vec![v1, v2, v3];
        let rep = slq_logdet_hutchpp(
            n,
            &mut op,
            SlqDeflation::default().with_kernel(&large_kernel),
            &mut cv,
            &mut id,
            options,
            cfg,
        )
        .expect("large redundant kernel");
        assert!(
            (rep.logabs_det - 12.0_f64.ln()).abs() < 1e-12,
            "large redundant kernel invented a direction: {}",
            rep.logabs_det
        );

        let negative_residual = DeflatedPair {
            eigenvalue: -2.0,
            vector: axis.clone(),
            residual: -1.0,
        };
        assert!(
            hutchpp_rejection(
                SlqDeflation::default()
                    .with_negative_pairs(std::slice::from_ref(&negative_residual))
            )
            .contains("residual")
        );

        let kernel = vec![axis.clone()];
        let repeated_kernel = DeflatedPair {
            eigenvalue: -2.0,
            vector: axis.clone(),
            residual: 0.0,
        };
        assert!(
            hutchpp_rejection(
                SlqDeflation::default()
                    .with_kernel(&kernel)
                    .with_negative_pairs(std::slice::from_ref(&repeated_kernel))
            )
            .contains("double-count")
        );

        let cross_negative = DeflatedPair {
            eigenvalue: -2.0,
            vector: axis.clone(),
            residual: 0.0,
        };
        let cross_positive = DeflatedPair {
            eigenvalue: 2.0,
            vector: axis.clone(),
            residual: 0.0,
        };
        assert!(
            hutchpp_rejection(
                SlqDeflation::default()
                    .with_negative_pairs(std::slice::from_ref(&cross_negative))
                    .with_positive_deflation(std::slice::from_ref(&cross_positive))
            )
            .contains("double-count")
        );

        for vector in [
            vec![0.0; n],
            vec![f64::INFINITY, 0.0, 0.0, 0.0],
            vec![f64::NAN, 0.0, 0.0, 0.0],
        ] {
            let invalid = DeflatedPair {
                eigenvalue: 2.0,
                vector,
                residual: 0.0,
            };
            let why = hutchpp_rejection(
                SlqDeflation::default().with_positive_deflation(std::slice::from_ref(&invalid)),
            );
            assert!(
                why.contains("nonzero") || why.contains("non-finite"),
                "invalid pair vector was not refused: {why}"
            );
        }
    }

    #[test]
    fn slq_items_are_reexported_at_the_crate_root() {
        let _ = crate::student_t_quantile;
        let _ = std::any::type_name::<crate::SlqStoppingRule>();
        let _ = std::any::type_name::<crate::SlqDeflation<'static>>();
        let _ = std::any::type_name::<crate::SlqMoments>();
        let _ = std::any::type_name::<crate::SlqHutchPpOptions>();
        let built = crate::PcgConfig::default().with_rel_tol(1e-10);
        assert_eq!(built.rel_tol, 1e-10);
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum ScalingCv {
        Diagonal,
        Exact,
        KernelAligned,
    }

    type CvQuad = Box<dyn FnMut(&[f64]) -> Result<f64>>;
    type CvMatvec = Box<dyn FnMut(&[f64], &mut [f64]) -> Result<()>>;

    const SCALING_N: usize = 24;
    const SCALING_SKETCH: usize = 6;
    const SCALING_SAMPLES: usize = 16;
    const SCALING_SKETCH_SEED: u64 = 91;

    fn scaling_matrix() -> Vec<f64> {
        let n = SCALING_N;
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            a[i * n + i] = 1.0 + 0.3 * ((i + 1) as f64 * 0.7).sin().abs() + 0.05 * (i as f64);
        }
        for r in 0..12 {
            let weight = 3.0 / ((r + 1) * (r + 1)) as f64;
            let mut v: Vec<f64> = (0..n)
                .map(|i| (((i + 1) * (r + 1)) as f64 * 0.37).sin())
                .collect();
            let nrm = norm2_slice(&v);
            for slot in &mut v {
                *slot /= nrm;
            }
            for i in 0..n {
                for j in 0..n {
                    a[i * n + j] += weight * v[i] * v[j];
                }
            }
        }
        a
    }

    fn scaling_kernel() -> Vec<Vec<f64>> {
        let n = SCALING_N;
        let mut rng = SplitMix64::new(domain_separated_seed(
            SCALING_SKETCH_SEED,
            HUTCHPP_SKETCH_DOMAIN,
        ));
        let first_sketch: Vec<f64> = (0..n).map(|_| rng.next_rademacher()).collect();
        let nrm = norm2_slice(&first_sketch);
        let k0: Vec<f64> = first_sketch.iter().map(|&x| x / nrm).collect();
        let mut k1: Vec<f64> = (0..n).map(|i| ((i + 3) as f64 * 1.3).cos()).collect();
        project_out_basis(&mut k1, std::slice::from_ref(&k0));
        let nrm = norm2_slice(&k1);
        for slot in &mut k1 {
            *slot /= nrm;
        }
        vec![k0, k1]
    }

    fn scaling_report(a: &[f64], c: f64, case: ScalingCv) -> SlqLogDetReport {
        let n = SCALING_N;
        let scaled: Vec<f64> = a.iter().map(|&v| c * v).collect();
        let mut op = |x: &[f64], y: &mut [f64]| dense_apply(&scaled, n, x, y);
        let kernel = if case == ScalingCv::KernelAligned {
            scaling_kernel()
        } else {
            Vec::new()
        };
        let diag: Vec<f64> = (0..n).map(|i| a[i * n + i]).collect();
        let eig = sym_eigh(a, n).expect("eigh");
        let ln_c = c.ln();

        let (mut cv_quad, mut cv_matvec, cv_full_trace): (CvQuad, CvMatvec, f64) =
            if case == ScalingCv::Exact {
                // ln(cA) = ln c * I + ln A, evaluated through the eigenpairs of A.
                let values = eig.values.clone();
                let vectors = eig.vectors.clone();
                let trace: f64 = values.iter().map(|&l| ln_c + l.ln()).sum();
                let reversed = scaled.clone();
                (
                    Box::new(move |z: &[f64]| {
                        let mut total = 0.0;
                        for (k, &lam) in values.iter().enumerate() {
                            let coeff: f64 = (0..n).map(|i| vectors[i * n + k] * z[i]).sum();
                            total += (ln_c + lam.ln()) * coeff * coeff;
                        }
                        Ok(total)
                    }),
                    Box::new(move |x: &[f64], y: &mut [f64]| {
                        for i in 0..n {
                            let mut s = 0.0;
                            for j in (0..n).rev() {
                                s += reversed[i * n + j] * x[j];
                            }
                            y[i] = s;
                        }
                        Ok(())
                    }),
                    trace,
                )
            } else {
                let trace: f64 = diag.iter().map(|&d| ln_c + d.ln()).sum();
                let quad_diag = diag.clone();
                (
                    Box::new(move |z: &[f64]| {
                        Ok(quad_diag
                            .iter()
                            .zip(z)
                            .map(|(&d, &zi)| (ln_c + d.ln()) * zi * zi)
                            .sum())
                    }),
                    Box::new(move |x: &[f64], y: &mut [f64]| {
                        for ((slot, &d), &xi) in y.iter_mut().zip(&diag).zip(x) {
                            *slot = c * d * xi;
                        }
                        Ok(())
                    }),
                    trace,
                )
            };

        slq_logdet_hutchpp(
            n,
            &mut op,
            SlqDeflation::default()
                .with_kernel(&kernel)
                .with_deflation_lower_estimate(0.5 * c),
            &mut cv_quad,
            &mut cv_matvec,
            SlqHutchPpOptions::default()
                .with_cv_full_trace(cv_full_trace)
                .with_hutchpp(
                    HutchPpConfig::default()
                        .with_sketch_dim(SCALING_SKETCH)
                        .with_power_iters(2)
                        .with_sketch_seed(SCALING_SKETCH_SEED),
                ),
            SlqConfig::default()
                .with_max_samples(SCALING_SAMPLES)
                .with_max_lanczos_steps(n)
                .with_target_tol(1e-9)
                .with_seed(5),
        )
        .unwrap_or_else(|err| panic!("{case:?} c={c:e}: {err}"))
    }

    #[test]
    fn hutchpp_logdet_is_invariant_under_operator_scaling() {
        let a = scaling_matrix();
        let n = SCALING_N;
        let exact: f64 = sym_eigh(&a, n)
            .expect("eigh")
            .values
            .iter()
            .map(|&l| l.ln())
            .sum();

        for case in [
            ScalingCv::Diagonal,
            ScalingCv::Exact,
            ScalingCv::KernelAligned,
        ] {
            let rem_dim = if case == ScalingCv::KernelAligned {
                n - 2
            } else {
                n
            };
            let expected_sketch = match case {
                ScalingCv::Diagonal => SCALING_SKETCH,
                ScalingCv::Exact => 0,
                ScalingCv::KernelAligned => SCALING_SKETCH - 1,
            };
            let base = scaling_report(&a, 1.0, case);
            assert_eq!(
                base.probes,
                expected_sketch + SCALING_SAMPLES,
                "{case:?} c=1: probe count"
            );
            if case != ScalingCv::KernelAligned {
                assert!(
                    (base.logabs_det - exact).abs() <= 1e-6 + base.ci_halfwidth,
                    "{case:?} c=1: got {} exact {exact}",
                    base.logabs_det
                );
            }
            if case == ScalingCv::Exact {
                assert!(
                    base.stochastic_se <= 1e-9,
                    "{case:?} c=1: exact control variate left se {:e}",
                    base.stochastic_se
                );
            } else {
                assert!(base.stochastic_se > 1e-8, "{case:?} c=1: degenerate se");
            }

            for &c in &[1e-16_f64, 1e-8, 1e8, 1e16] {
                let rep = scaling_report(&a, c, case);
                let shift = (rem_dim as f64) * c.ln();
                assert_eq!(
                    rep.probes, base.probes,
                    "{case:?} c={c:e}: probe count moved with the operator scale"
                );
                assert_eq!(rep.samples, base.samples, "{case:?} c={c:e}: samples");
                let drift = (rep.logabs_det - (base.logabs_det + shift)).abs();
                assert!(
                    drift <= 1e-10 + 1e-12 * shift.abs(),
                    "{case:?} c={c:e}: logdet {} vs {} + {shift}, drift {drift:e}",
                    rep.logabs_det,
                    base.logabs_det
                );
                let se_drift = (rep.stochastic_se - base.stochastic_se).abs();
                assert!(
                    se_drift <= 1e-9 * base.stochastic_se + 1e-9,
                    "{case:?} c={c:e}: se {:e} vs {:e}",
                    rep.stochastic_se,
                    base.stochastic_se
                );
            }
        }
    }

    #[test]
    fn invariant_breakdown_is_bracketed_only_with_a_lower_bound() {
        let diag = [1.0, 2.0, 5.0, 5.0, 2.0, 1.0];
        let v = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
        let mut op = diag_apply(&diag);

        let fn_est = lanczos_quadrature_fn(&v, &mut op, |x| Ok(x.ln()), diag.len(), 1e-12)
            .expect("fn quadrature");
        assert!(
            fn_est.invariant_breakdown,
            "fn: expected invariant breakdown"
        );
        assert!(
            fn_est.steps < diag.len(),
            "fn: stopped at step {}",
            fn_est.steps
        );
        assert!(
            !fn_est.bracketed,
            "fn: no lower bound was supplied, so nothing is bracketed"
        );

        let unbounded = lanczos_quadrature_log(&v, &mut op, None, diag.len(), 1e-12, 1)
            .expect("log quadrature without a bound");
        assert!(unbounded.invariant_breakdown);
        assert!(!unbounded.bracketed);
        assert!((unbounded.value - fn_est.value).abs() < 1e-12);

        let bounded = lanczos_quadrature_log(&v, &mut op, Some(0.5), diag.len(), 1e-12, 1)
            .expect("log quadrature with a bound");
        assert!(bounded.invariant_breakdown);
        assert!(bounded.bracketed);
    }
}
