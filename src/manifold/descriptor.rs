//! Riemannian manifold on molecular/periodic configuration space induced by a
//! smooth structural descriptor chart (`rgdesc_core::Descriptor`).
//!
//! Equipping the horizontal (rigid-mode-free) tangent space
//! \(T_{[x]}(\mathbb{R}^{3N}/\mathrm{SE}(3))\) (or translation-free periodic
//! space \(\mathbb{R}^{3N}/\mathrm{T}(3)\)) with the unit-trace
//! Oracle-Approximating Shrinkage (OAS) pullback metric
//! \[
//!   \widehat{G}(x) = (1 - \rho)\,\frac{J_Z(x)^\top J_Z(x)}{\mu(x)} + \rho\, I_k,
//!   \qquad
//!   \mu(x) = \frac{\operatorname{tr}(J_Z(x)^\top J_Z(x))}{k},
//! \]
//! where \(\rho = \rho_{\mathrm{OAS}}(A; D_{\mathrm{act}}, k) \in (0, 1]\)
//! follows Chen, Wiesel, Eldar, and Hero, *IEEE Trans. Signal Process.* 58(10),
//! 5016--5029 (2010), Eq. (23) (or \(\rho = \lambda / (1 + \lambda)\) when an
//! explicit positive damping \(\lambda\) is supplied), defines a smooth,
//! scale-free Riemannian geometry directly usable by [`crate::minimize_rlbfgs`],
//! [`crate::minimize_rcg`], and [`crate::minimize_rtr`].
//!
//! The Riemannian gradient satisfies the exact compatibility identity
//! \(g_x(\operatorname{grad} f(x), v) = \langle \nabla f(x), v \rangle\) for
//! every horizontal tangent vector \(v\), with 106-bit compensated Gram
//! products (`rgsafemath_core::dot2`) and exact coordinate-keyed Cholesky
//! caching.

use std::sync::{Arc, Mutex};

use ndarray::{Array1, Array2, ArrayView1};
use rgdesc_core::{CellSpec, Descriptor, SystemView};
use rgsafemath_core::dot2;

use crate::manifold::Manifold;
use crate::rigid::project_out_rot_trans;

/// Closed-form Oracle Approximating Shrinkage (OAS) coefficient
/// \(\rho_{\mathrm{OAS}} \in [\varepsilon_{\mathrm{mach}}, 1]\) for a
/// \(k \times k\) symmetric positive semidefinite Gram matrix \(A = J_Z^\top J_Z\)
/// assembled from \(D_{\mathrm{act}}\) active descriptor channels
/// (Chen, Wiesel, Eldar, and Hero, *IEEE Trans. Signal Process.* 58(10),
/// 5016--5029, 2010, Eq. (23)).
///
/// Zero free parameters: depends solely on \(\operatorname{tr}(A)\),
/// \(\operatorname{tr}(A^2)\), the horizontal dimension \(k\), and
/// \(D_{\mathrm{act}}\).
#[must_use]
pub(crate) fn oas_shrinkage(tr_a: f64, tr_a2: f64, k: usize, active_rows: usize) -> f64 {
    if k <= 1 || !(tr_a.is_finite() && tr_a > f64::EPSILON) || !tr_a2.is_finite() {
        return 1.0;
    }
    let kf = k as f64;
    let nf = (active_rows.max(1)) as f64;
    let iso = (tr_a * tr_a) / kf;
    let excess = tr_a2 - iso;
    if !(excess.is_finite() && excess > f64::EPSILON * iso) {
        return 1.0;
    }
    let num = (1.0 - 2.0 / kf) * tr_a2 + tr_a * tr_a;
    let den = (nf + 1.0 - 2.0 / kf) * excess;
    if !(den.is_finite() && den > 0.0) {
        return 1.0;
    }
    (num / den).clamp(f64::EPSILON, 1.0)
}

/// Build an orthonormal basis \(Z \in \mathbb{R}^{3N \times k}\) of the
/// horizontal (rigid-mode-free or translation-free) tangent space using
/// modified Gram-Schmidt with 106-bit compensated inner products (`dot2`).
pub(crate) fn horizontal_basis(
    x: ArrayView1<'_, f64>,
    periodic: bool,
    remove_rigid: bool,
) -> Array2<f64> {
    let n_dof = x.len();
    if !remove_rigid || n_dof < 3 || !n_dof.is_multiple_of(3) {
        return Array2::<f64>::eye(n_dof);
    }
    let project = |v: &mut Array1<f64>| {
        if periodic {
            let n = v.len() / 3;
            let mut mean = [0.0_f64; 3];
            for a in 0..n {
                mean[0] += v[3 * a];
                mean[1] += v[3 * a + 1];
                mean[2] += v[3 * a + 2];
            }
            let inv = 1.0 / (n as f64);
            for a in 0..n {
                v[3 * a] -= mean[0] * inv;
                v[3 * a + 1] -= mean[1] * inv;
                v[3 * a + 2] -= mean[2] * inv;
            }
        } else {
            project_out_rot_trans(v, x);
        }
    };

    let tol = f64::EPSILON.sqrt();
    let mut basis_cols: Vec<Vec<f64>> = Vec::with_capacity(n_dof);
    for c in 0..n_dof {
        let mut w = Array1::<f64>::zeros(n_dof);
        w[c] = 1.0;
        project(&mut w);
        let mut w_vec: Vec<f64> = w.iter().copied().collect();
        // Two-pass MGS guarantees orthogonality to machine precision.
        for _ in 0..2 {
            for q in &basis_cols {
                let proj = dot2(q, &w_vec);
                for (wi, &qi) in w_vec.iter_mut().zip(q.iter()) {
                    *wi -= proj * qi;
                }
            }
        }
        let nrm = dot2(&w_vec, &w_vec).max(0.0).sqrt();
        if nrm > tol {
            let inv = 1.0 / nrm;
            for wi in &mut w_vec {
                *wi *= inv;
            }
            basis_cols.push(w_vec);
        }
    }
    let k = basis_cols.len();
    let mut z_mat = Array2::<f64>::zeros((n_dof, k));
    for (j, col) in basis_cols.iter().enumerate() {
        for i in 0..n_dof {
            z_mat[(i, j)] = col[i];
        }
    }
    z_mat
}

/// Dense lower-triangular Cholesky factorization \(L L^\top = A\) with 106-bit
/// compensated dot products. Returns `None` if `A` is not numerically SPD.
pub(crate) fn cholesky_lower(a: &Array2<f64>) -> Option<Array2<f64>> {
    let k = a.nrows();
    if k != a.ncols() {
        return None;
    }
    let mut l = Array2::<f64>::zeros((k, k));
    for i in 0..k {
        for j in 0..=i {
            let row_i = &l.as_slice()?[i * k..i * k + j];
            let row_j = &l.as_slice()?[j * k..j * k + j];
            let sum = if j == 0 { 0.0 } else { dot2(row_i, row_j) };
            if i == j {
                let d = a[(i, i)] - sum;
                if !(d.is_finite() && d > 0.0) {
                    return None;
                }
                l[(i, i)] = d.sqrt();
            } else {
                l[(i, j)] = (a[(i, j)] - sum) / l[(j, j)];
            }
        }
    }
    Some(l)
}

/// Solve \(L L^\top x = b\) given the lower Cholesky factor \(L\).
pub(crate) fn cholesky_solve(l: &Array2<f64>, b: &[f64]) -> Array1<f64> {
    let k = l.nrows();
    let l_slice = l.as_slice().expect("contiguous lower Cholesky factor");
    let mut y = vec![0.0_f64; k];
    for i in 0..k {
        let sum = if i == 0 {
            0.0
        } else {
            dot2(&l_slice[i * k..i * k + i], &y[..i])
        };
        y[i] = (b[i] - sum) / l_slice[i * k + i];
    }
    let mut x = vec![0.0_f64; k];
    for i in (0..k).rev() {
        let mut sum = 0.0_f64;
        for j in (i + 1)..k {
            sum += l_slice[j * k + i] * x[j];
        }
        x[i] = (y[i] - sum) / l_slice[i * k + i];
    }
    Array1::from_vec(x)
}

/// Assembled horizontal unit-trace pullback metric \(\widehat{G}(x)\) and its
/// Cholesky factor.
pub(crate) struct HorizontalPullback {
    pub(crate) z_mat: Array2<f64>,
    pub(crate) g_hat: Array2<f64>,
    pub(crate) chol_l: Array2<f64>,
    pub(crate) rho: f64,
    pub(crate) mean_sv2: f64,
}

/// Assemble the unit-trace horizontal pullback metric \(\widehat{G}(x)\) for
/// `descriptor` at `x`.
///
/// When `explicit_damping` is `None`, uses closed-form OAS shrinkage
/// [`oas_shrinkage`]. When `Some(lambda)` with \(\lambda > 0\), uses
/// \(\rho = \lambda / (1 + \lambda)\).
pub(crate) fn assemble_horizontal_pullback(
    descriptor: &dyn Descriptor,
    x: ArrayView1<'_, f64>,
    atomic_numbers: Option<&[u32]>,
    cell: CellSpec,
    remove_rigid: bool,
    explicit_damping: Option<f64>,
) -> Option<HorizontalPullback> {
    let n_dof = x.len();
    if n_dof < 3 || !n_dof.is_multiple_of(3) || x.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let n_atoms = n_dof / 3;
    let mut coords = Vec::with_capacity(n_atoms);
    for a in 0..n_atoms {
        coords.push([x[3 * a], x[3 * a + 1], x[3 * a + 2]]);
    }
    let sys = SystemView::new(&coords, atomic_numbers, cell, None).ok()?;
    let d_dim = descriptor.dim_for_system(&sys).ok()?;
    let mut vals = vec![0.0_f64; d_dim];
    let mut jac = Array2::<f64>::zeros((d_dim, n_dof));
    descriptor
        .eval_with_jacobian(&sys, &mut vals, &mut jac.view_mut())
        .ok()?;

    let periodic = !matches!(cell, CellSpec::Free);
    let z_mat = horizontal_basis(x, periodic, remove_rigid);
    let k = z_mat.ncols();
    if k == 0 {
        return Some(HorizontalPullback {
            z_mat,
            g_hat: Array2::zeros((0, 0)),
            chol_l: Array2::zeros((0, 0)),
            rho: 1.0,
            mean_sv2: 0.0,
        });
    }

    let jz = jac.dot(&z_mat);
    let mut jz_cols: Vec<Vec<f64>> = Vec::with_capacity(k);
    for j in 0..k {
        jz_cols.push(jz.column(j).iter().copied().collect());
    }

    // Horizontal Gram A = J_Z^T J_Z via 106-bit compensated dot2.
    let mut a_mat = Array2::<f64>::zeros((k, k));
    let mut tr_a = 0.0_f64;
    let mut tr_a2 = 0.0_f64;
    for i in 0..k {
        let diag = dot2(&jz_cols[i], &jz_cols[i]).max(0.0);
        a_mat[(i, i)] = diag;
        tr_a += diag;
        tr_a2 += diag * diag;
        for j in (i + 1)..k {
            let v = dot2(&jz_cols[i], &jz_cols[j]);
            a_mat[(i, j)] = v;
            a_mat[(j, i)] = v;
            tr_a2 += 2.0 * v * v;
        }
    }

    let mean_sv2 = tr_a / (k as f64);
    let rho = if !(mean_sv2.is_finite() && mean_sv2 > f64::EPSILON) {
        1.0
    } else if let Some(lam) = explicit_damping {
        (lam / (1.0 + lam)).clamp(f64::EPSILON, 1.0)
    } else {
        // Count active (nonzero) descriptor rows contributing to J_Z.
        let row_thresh = f64::EPSILON * mean_sv2;
        let mut active_rows = 0usize;
        for r in 0..d_dim {
            let row = jz.row(r);
            let rn2 = row.iter().map(|&v| v * v).sum::<f64>();
            if rn2 > row_thresh {
                active_rows += 1;
            }
        }
        oas_shrinkage(tr_a, tr_a2, k, active_rows)
    };

    let mut g_hat = Array2::<f64>::zeros((k, k));
    if rho >= 1.0 || !mean_sv2.is_finite() || mean_sv2 <= f64::EPSILON {
        for i in 0..k {
            g_hat[(i, i)] = 1.0;
        }
    } else {
        let scale_a = (1.0 - rho) / mean_sv2;
        for i in 0..k {
            g_hat[(i, i)] = scale_a * a_mat[(i, i)] + rho;
            for j in (i + 1)..k {
                let v = scale_a * a_mat[(i, j)];
                g_hat[(i, j)] = v;
                g_hat[(j, i)] = v;
            }
        }
    }

    let chol_l = cholesky_lower(&g_hat).unwrap_or_else(|| Array2::<f64>::eye(k));
    Some(HorizontalPullback {
        z_mat,
        g_hat,
        chol_l,
        rho,
        mean_sv2,
    })
}

/// Compute the orthogonal polar factor \(Q\) of a square matrix \(M\) via
/// Newton--Schulz iteration \(Q_{t+1} = \tfrac{1}{2} Q_t (3I - Q_t^\top Q_t)\),
/// converging quadratically to \(Q^\top Q = I\) whenever \(M\) is well-conditioned.
fn polar_orthogonal(m: &Array2<f64>) -> Option<Array2<f64>> {
    let k = m.nrows();
    if k == 0 || k != m.ncols() {
        return None;
    }
    let frob2: f64 = m.iter().map(|&v| v * v).sum();
    if !(frob2.is_finite() && frob2 > 0.0) {
        return None;
    }
    // Scale only if spectral norm could exceed sqrt(3); since ||M||_2 <= ||M||_F
    // and M = Z_to^T Z_from has ||M||_2 <= 1, scale is 1.0 in normal operation.
    let mut q = m.clone();
    let tol = f64::EPSILON.sqrt();
    for _ in 0..16 {
        let qtq = q.t().dot(&q);
        let mut err2 = 0.0_f64;
        for i in 0..k {
            for j in 0..k {
                let diff = qtq[(i, j)] - if i == j { 1.0 } else { 0.0 };
                err2 += diff * diff;
            }
        }
        if !err2.is_finite() {
            return None;
        }
        if err2.sqrt() <= tol {
            return Some(q);
        }
        let mut factor = Array2::<f64>::zeros((k, k));
        for i in 0..k {
            for j in 0..k {
                factor[(i, j)] = (if i == j { 3.0 } else { 0.0 }) - qtq[(i, j)];
            }
        }
        q = q.dot(&factor) * 0.5;
    }
    let qtq = q.t().dot(&q);
    let mut err2 = 0.0_f64;
    for i in 0..k {
        for j in 0..k {
            let diff = qtq[(i, j)] - if i == j { 1.0 } else { 0.0 };
            err2 += diff * diff;
        }
    }
    (err2.is_finite() && err2.sqrt() <= tol.sqrt()).then_some(q)
}

/// Solve \(L^\top u = b\) for lower-triangular \(L\).
fn solve_upper_transpose(l: &Array2<f64>, b: &Array1<f64>) -> Array1<f64> {
    let k = l.nrows();
    let mut u = Array1::<f64>::zeros(k);
    for i in (0..k).rev() {
        let mut s = b[i];
        for j in (i + 1)..k {
            s -= l[(j, i)] * u[j];
        }
        u[i] = s / l[(i, i)];
    }
    u
}

struct CachedDescriptorMetric {
    x_bits: Vec<u64>,
    metric: Arc<HorizontalPullback>,
}

/// Configuration space equipped with the unit-trace OAS pullback metric of an
/// `rgdesc_core::Descriptor`.
pub struct DescriptorManifold {
    descriptor: Arc<dyn Descriptor>,
    atomic_numbers: Option<Vec<u32>>,
    cell: CellSpec,
    /// `None` selects closed-form OAS shrinkage; `Some(lambda)` uses explicit
    /// unit-trace Tikhonov shrinkage \(\rho = \lambda / (1 + \lambda)\).
    explicit_damping: Option<f64>,
    remove_rigid: bool,
    cache: Arc<Mutex<[Option<CachedDescriptorMetric>; 2]>>,
}

impl Clone for DescriptorManifold {
    fn clone(&self) -> Self {
        Self {
            descriptor: Arc::clone(&self.descriptor),
            atomic_numbers: self.atomic_numbers.clone(),
            cell: self.cell,
            explicit_damping: self.explicit_damping,
            remove_rigid: self.remove_rigid,
            cache: Arc::new(Mutex::new([None, None])),
        }
    }
}

impl std::fmt::Debug for DescriptorManifold {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DescriptorManifold")
            .field("atomic_numbers", &self.atomic_numbers)
            .field("cell", &self.cell)
            .field("explicit_damping", &self.explicit_damping)
            .field("remove_rigid", &self.remove_rigid)
            .finish()
    }
}

impl DescriptorManifold {
    /// Construct a descriptor-induced Riemannian manifold with closed-form
    /// Oracle Approximating Shrinkage (OAS) and unit-trace normalization.
    /// Zero free regularization parameters.
    #[must_use]
    pub fn oas(
        descriptor: Arc<dyn Descriptor>,
        atomic_numbers: Option<Vec<u32>>,
        cell: CellSpec,
    ) -> Self {
        Self {
            descriptor,
            atomic_numbers,
            cell,
            explicit_damping: None,
            remove_rigid: true,
            cache: Arc::new(Mutex::new([None, None])),
        }
    }

    /// Construct a descriptor-induced Riemannian manifold.
    ///
    /// - `descriptor`: any smooth `rgdesc_core::Descriptor` (SOAP, ACE,
    ///   MorsePair, InvDist, Steinhardt).
    /// - `atomic_numbers`: optional atomic numbers (required by multi-species
    ///   SOAP/ACE; `None` for single-species or pair descriptors).
    /// - `cell`: [`CellSpec::Free`] for isolated molecules/clusters or a
    ///   periodic [`CellSpec::Triclinic`] cell.
    /// - `damping`: dimensionless scale-normalized Tikhonov regularization
    ///   \(\lambda > 0\), or `0.0` (or non-positive) to select closed-form
    ///   parameter-free OAS shrinkage ([`Self::oas`]).
    #[must_use]
    pub fn new(
        descriptor: Arc<dyn Descriptor>,
        atomic_numbers: Option<Vec<u32>>,
        cell: CellSpec,
        damping: f64,
    ) -> Self {
        let explicit_damping = (damping.is_finite() && damping > 0.0).then_some(damping);
        Self {
            descriptor,
            atomic_numbers,
            cell,
            explicit_damping,
            remove_rigid: true,
            cache: Arc::new(Mutex::new([None, None])),
        }
    }

    /// Toggle horizontal projection of rigid translations/rotations
    /// (enabled by default).
    #[must_use]
    pub fn with_remove_rigid(mut self, enabled: bool) -> Self {
        self.remove_rigid = enabled;
        self.cache = Arc::new(Mutex::new([None, None]));
        self
    }

    fn is_periodic(&self) -> bool {
        !matches!(self.cell, CellSpec::Free)
    }

    fn project_horizontal(&self, x: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
        let mut w = v.clone();
        if !self.remove_rigid || w.len() < 3 || !w.len().is_multiple_of(3) {
            return w;
        }
        if self.is_periodic() {
            let n = w.len() / 3;
            let mut mean = [0.0_f64; 3];
            for a in 0..n {
                mean[0] += w[3 * a];
                mean[1] += w[3 * a + 1];
                mean[2] += w[3 * a + 2];
            }
            let inv = 1.0 / (n as f64);
            for a in 0..n {
                w[3 * a] -= mean[0] * inv;
                w[3 * a + 1] -= mean[1] * inv;
                w[3 * a + 2] -= mean[2] * inv;
            }
        } else {
            project_out_rot_trans(&mut w, x.view());
        }
        w
    }

    fn metric_at(&self, x: &Array1<f64>) -> Option<Arc<HorizontalPullback>> {
        let x_bits: Vec<u64> = x.iter().map(|v| v.to_bits()).collect();
        if let Ok(mut guard) = self.cache.lock() {
            if let Some(entry) = guard[0].as_ref()
                && entry.x_bits == x_bits
            {
                return Some(Arc::clone(&entry.metric));
            }
            if let Some(entry) = guard[1].as_ref()
                && entry.x_bits == x_bits
            {
                let metric = Arc::clone(&entry.metric);
                guard.swap(0, 1);
                return Some(metric);
            }
        }
        let assembled = Arc::new(assemble_horizontal_pullback(
            self.descriptor.as_ref(),
            x.view(),
            self.atomic_numbers.as_deref(),
            self.cell,
            self.remove_rigid,
            self.explicit_damping,
        )?);
        if let Ok(mut guard) = self.cache.lock() {
            guard[1] = guard[0].take();
            guard[0] = Some(CachedDescriptorMetric {
                x_bits,
                metric: Arc::clone(&assembled),
            });
        }
        Some(assembled)
    }

    /// Inspect the shrinkage intensity \(\rho \in (0, 1]\) at `x`.
    #[must_use]
    pub fn shrinkage_at(&self, x: &Array1<f64>) -> Option<f64> {
        self.metric_at(x).map(|m| m.rho)
    }
}

impl Manifold for DescriptorManifold {
    fn required_dim(&self, n: usize) -> Result<(), usize> {
        if n >= 3 && n.is_multiple_of(3) {
            Ok(())
        } else {
            Err(n)
        }
    }

    fn project(&self, x: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
        self.project_horizontal(x, v)
    }

    fn inner(&self, x: &Array1<f64>, u: &Array1<f64>, v: &Array1<f64>) -> f64 {
        let Some(m) = self.metric_at(x) else {
            let uh = self.project_horizontal(x, u);
            let vh = self.project_horizontal(x, v);
            return dot2(
                uh.as_slice().unwrap_or(&uh.to_vec()),
                vh.as_slice().unwrap_or(&vh.to_vec()),
            );
        };
        if m.z_mat.ncols() == 0 {
            return 0.0;
        }
        let zu = m.z_mat.t().dot(u);
        let zv = m.z_mat.t().dot(v);
        let gzv = m.g_hat.dot(&zv);
        dot2(
            zu.as_slice().unwrap_or(&zu.to_vec()),
            gzv.as_slice().unwrap_or(&gzv.to_vec()),
        )
    }

    fn egrad2rgrad(&self, x: &Array1<f64>, egrad: &Array1<f64>) -> Array1<f64> {
        let Some(m) = self.metric_at(x) else {
            return self.project_horizontal(x, egrad);
        };
        if m.z_mat.ncols() == 0 {
            return Array1::zeros(egrad.len());
        }
        let rhs = m.z_mat.t().dot(egrad);
        let rhs_slice = rhs.as_slice().unwrap_or(&[]);
        let alpha = if rhs_slice.len() == m.chol_l.nrows() {
            cholesky_solve(&m.chol_l, rhs_slice)
        } else {
            let v: Vec<f64> = rhs.iter().copied().collect();
            cholesky_solve(&m.chol_l, &v)
        };
        self.project_horizontal(x, &m.z_mat.dot(&alpha))
    }

    fn retract(&self, x: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
        x + &self.project_horizontal(x, v)
    }

    fn transport(&self, x_from: &Array1<f64>, x_to: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
        // Exact isometric Cholesky-polar vector transport:
        //   T_{x -> y}(v) = Z_y L_y^{-T} polar(Z_y^T Z_x) L_x^T Z_x^T v
        // satisfies g_y(T(u), T(w)) == g_x(u, w) to machine precision with
        // zero extra Jacobian evaluations (both endpoints hit the 2-slot cache).
        let (Some(m_from), Some(m_to)) = (self.metric_at(x_from), self.metric_at(x_to)) else {
            return self.project_horizontal(x_to, v);
        };
        let k = m_from.z_mat.ncols();
        if k == 0 || k != m_to.z_mat.ncols() {
            return self.project_horizontal(x_to, v);
        }
        let v_from = m_from.z_mat.t().dot(v);
        let w = m_from.chol_l.t().dot(&v_from);
        let overlap = m_to.z_mat.t().dot(&m_from.z_mat);
        let Some(q) = polar_orthogonal(&overlap) else {
            return self.project_horizontal(x_to, v);
        };
        let rhs = q.dot(&w);
        let u_to = solve_upper_transpose(&m_to.chol_l, &rhs);
        if u_to.iter().all(|x| x.is_finite()) {
            m_to.z_mat.dot(&u_to)
        } else {
            self.project_horizontal(x_to, v)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Control, Oracle, Rlbfgs, minimize_rlbfgs};
    use ndarray::array;
    use rgdesc_core::{
        Aggregation, MorsePairConfig, MorsePairDescriptor, SoapConfig, SoapDescriptor,
    };

    #[test]
    fn riemannian_gradient_compatibility_is_exact() {
        let soap: Arc<dyn Descriptor> = Arc::new(
            SoapDescriptor::new(SoapConfig {
                cutoff: 5.0,
                max_radial: 4,
                max_angular: 3,
                gaussian_width: 0.35,
                species_vocab: vec![1, 6, 7],
                aggregation: Aggregation::PerAtom,
                ..Default::default()
            })
            .unwrap(),
        );
        let m = DescriptorManifold::new(soap, Some(vec![6, 7, 1]), CellSpec::Free, 1e-2);
        let x = array![0.0, 0.0, 0.0, 1.18, 0.0, 0.0, -1.04, 0.38, 0.0];
        let egrad = array![0.4, -0.3, 0.1, -0.25, 0.15, -0.05, -0.15, 0.15, -0.05];
        let rgrad = m.egrad2rgrad(&x, &egrad);
        let v_raw = array![0.1, 0.2, -0.05, -0.15, 0.05, 0.1, 0.05, -0.25, -0.05];
        let v = m.project(&x, &v_raw);

        // Exact Riemannian identity: g_x(rgrad, v) == <egrad, v>_{R^{3N}}
        let lhs = m.inner(&x, &rgrad, &v);
        let rhs = egrad.dot(&v);
        assert!(
            (lhs - rhs).abs() < 1e-11,
            "Riemannian compatibility violated: lhs={lhs}, rhs={rhs}"
        );
    }

    #[test]
    fn rlbfgs_on_descriptor_manifold_converges_stiff_trimer() {
        let morse: Arc<dyn Descriptor> =
            Arc::new(MorsePairDescriptor::new(MorsePairConfig::default()).unwrap());
        let m = DescriptorManifold::new(morse, Some(vec![6, 7, 1]), CellSpec::Free, 1e-2);
        let x0 = array![0.0, 0.0, 0.0, 1.38, 0.0, 0.0, -1.25, 0.42, 0.0];
        let oracle = Oracle::unbounded(9, |x: ndarray::ArrayView1<f64>| {
            let mut e = 0.0;
            let mut g = Array1::<f64>::zeros(9);
            let pairs = [(0, 1, 1.16, 40.0), (0, 2, 1.07, 25.0), (1, 2, 2.23, 2.0)];
            for &(i, j, r0, k) in &pairs {
                let d = [
                    x[3 * j] - x[3 * i],
                    x[3 * j + 1] - x[3 * i + 1],
                    x[3 * j + 2] - x[3 * i + 2],
                ];
                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + 1e-24).sqrt();
                let dr = r - r0;
                e += 0.5 * k * dr * dr;
                let c = k * dr / r;
                for a in 0..3 {
                    g[3 * i + a] -= c * d[a];
                    g[3 * j + a] += c * d[a];
                }
            }
            (e, g)
        });
        let report = minimize_rlbfgs(
            &m,
            &oracle,
            x0,
            &Control::default().with_gtol(1e-6).with_max_evals(200),
            &Rlbfgs::default().with_grad_ratio(0.0),
        )
        .unwrap();
        assert!(
            report.converged && report.grad_norm < 1e-6,
            "rlbfgs did not converge: {report:?}"
        );
    }

    #[test]
    fn oas_manifold_is_unit_trace_cached_and_respects_max_atom_stop() {
        let soap: Arc<dyn Descriptor> = Arc::new(
            SoapDescriptor::new(SoapConfig {
                cutoff: 5.0,
                max_radial: 4,
                max_angular: 3,
                gaussian_width: 0.35,
                species_vocab: vec![1, 6, 7],
                aggregation: Aggregation::PerAtom,
                ..Default::default()
            })
            .unwrap(),
        );
        let m = DescriptorManifold::oas(soap, Some(vec![6, 7, 1]), CellSpec::Free);
        let x = array![0.0, 0.0, 0.0, 1.18, 0.0, 0.0, -1.04, 0.38, 0.0];
        let metric = m.metric_at(&x).expect("oas metric");
        let k = metric.g_hat.nrows();
        let tr: f64 = (0..k).map(|i| metric.g_hat[(i, i)]).sum();
        assert!(
            (tr / (k as f64) - 1.0).abs() < 1e-12,
            "unit trace violated: tr={tr}, k={k}"
        );
        assert!(metric.rho > 0.0 && metric.rho <= 1.0, "rho={}", metric.rho);

        // Cache hit must return identical compatibility and inner products.
        let egrad = array![0.4, -0.3, 0.1, -0.25, 0.15, -0.05, -0.15, 0.15, -0.05];
        let rgrad = m.egrad2rgrad(&x, &egrad);
        let v = m.project(
            &x,
            &array![0.1, 0.2, -0.05, -0.15, 0.05, 0.1, 0.05, -0.25, -0.05],
        );
        assert!((m.inner(&x, &rgrad, &v) - egrad.dot(&v)).abs() < 1e-12);

        // StopNorm::MaxAtom stops on horizontal physical force tolerance.
        let morse: Arc<dyn Descriptor> =
            Arc::new(MorsePairDescriptor::new(MorsePairConfig::default()).unwrap());
        let moas = DescriptorManifold::oas(morse, Some(vec![6, 7, 1]), CellSpec::Free);
        let x0 = array![0.0, 0.0, 0.0, 1.38, 0.0, 0.0, -1.25, 0.42, 0.0];
        let oracle = Oracle::unbounded(9, |p: ndarray::ArrayView1<f64>| {
            let mut e = 0.0;
            let mut g = Array1::<f64>::zeros(9);
            let pairs = [(0, 1, 1.16, 40.0), (0, 2, 1.07, 25.0), (1, 2, 2.23, 2.0)];
            for &(i, j, r0, k_s) in &pairs {
                let d = [
                    p[3 * j] - p[3 * i],
                    p[3 * j + 1] - p[3 * i + 1],
                    p[3 * j + 2] - p[3 * i + 2],
                ];
                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + 1e-24).sqrt();
                let dr = r - r0;
                e += 0.5 * k_s * dr * dr;
                let c = k_s * dr / r;
                for a in 0..3 {
                    g[3 * i + a] -= c * d[a];
                    g[3 * j + a] += c * d[a];
                }
            }
            (e, g)
        });
        let report = minimize_rlbfgs(
            &moas,
            &oracle,
            x0,
            &Control::default()
                .with_stop_norm(crate::StopNorm::MaxAtom)
                .with_gtol(1e-4)
                .with_max_evals(200),
            &Rlbfgs::default().with_grad_ratio(0.0),
        )
        .unwrap();
        assert!(
            report.converged,
            "MaxAtom rlbfgs did not converge: {report:?}"
        );
        assert!(report.grad_norm < 1e-4, "grad_norm={}", report.grad_norm);
    }

    #[test]
    fn isometric_cholesky_polar_transport_preserves_inner_products() {
        let soap: Arc<dyn Descriptor> = Arc::new(
            SoapDescriptor::new(SoapConfig {
                cutoff: 5.0,
                max_radial: 4,
                max_angular: 3,
                gaussian_width: 0.35,
                species_vocab: vec![1, 6, 7],
                aggregation: Aggregation::PerAtom,
                ..Default::default()
            })
            .unwrap(),
        );
        let m = DescriptorManifold::oas(soap, Some(vec![6, 7, 1]), CellSpec::Free);
        let x = array![0.0, 0.0, 0.0, 1.18, 0.0, 0.0, -1.04, 0.38, 0.0];
        let y = array![0.05, -0.02, 0.01, 1.24, 0.06, -0.03, -0.98, 0.44, 0.02];
        let u = m.project(
            &x,
            &array![0.3, -0.2, 0.1, -0.15, 0.25, -0.05, -0.15, -0.05, -0.05],
        );
        let w = m.project(
            &x,
            &array![-0.1, 0.4, -0.2, 0.2, -0.1, 0.15, -0.1, -0.3, 0.05],
        );
        let tu = m.transport(&x, &y, &u);
        let tw = m.transport(&x, &y, &w);
        let g_xy = m.inner(&x, &u, &w);
        let g_ty = m.inner(&y, &tu, &tw);
        assert!(
            (g_xy - g_ty).abs() < 1e-11,
            "Cholesky-polar transport not isometric: g_x={g_xy}, g_y={g_ty}"
        );
        let nu = m.inner(&x, &u, &u);
        let ntu = m.inner(&y, &tu, &tu);
        assert!(
            (nu - ntu).abs() < 1e-11,
            "Cholesky-polar transport did not preserve norm: nu={nu}, ntu={ntu}"
        );
    }
}
