//! Exact second-order isometric-graph Levi-Civita Riemannian manifold on
//! molecular/periodic configuration space induced by a smooth structural
//! descriptor chart (`rgdesc_core::Descriptor`).
//!
//! Equipping the horizontal (rigid-mode-free) tangent space
//! \(T_{[x]}(\mathbb{R}^{3N}/\mathrm{SE}(3))\) (or translation-free periodic
//! space \(\mathbb{R}^{3N}/\mathrm{T}(3)\)) with the pre-factored
//! [`rgdesc_core::PullbackMetric`]
//! \[
//!   \widehat{G}(x) = (1 - \rho)\,\frac{J_Z(x)^\top J_Z(x)}{\mu(x)} + \rho\, I_k,
//!   \qquad
//!   \mu(x) = \frac{\operatorname{tr}(J_Z(x)^\top J_Z(x))}{k},
//! \]
//! where \(\rho = \rho_{\mathrm{OAS}}(A; D_{\mathrm{act}}, k) \in (0, 1]\)
//! follows Chen, Wiesel, Eldar, and Hero, *IEEE Trans. Signal Process.* 58(10),
//! 5016--5029 (2010), Eq. (23) (or explicit Tikhonov damping when supplied),
//! defines a smooth, scale-free Riemannian geometry directly usable by
//! [`crate::minimize_rlbfgs`], [`crate::minimize_rcg`], and
//! [`crate::rtr::minimize_rtr`].
//!
//! Whenever the underlying descriptor implements exact second-order derivatives
//! (`Descriptor::supports_second_order()`), [`DescriptorManifold`] provides:
//! - exact Levi-Civita Christoffel contraction \(\Gamma(x)[u_H, v_H]\),
//! - the second-order geodesic step [`DescriptorManifold::geodesic_step`],
//!   which agrees with the exponential map to \(O(\|v\|^3)\),
//! - parameter-free curvature-adaptive geodesic trust-region retraction
//!   [`Manifold::retract`],
//! - the first-order Levi-Civita transport
//!   [`DescriptorManifold::connection_transport`],
//! - exact isometric Cholesky-polar vector transport [`Manifold::transport`],
//! - exact matrix-free Riemannian Hessian-vector product with Weingarten /
//!   Christoffel correction [`Manifold::ehess2rhess`], and
//! - intrinsic Gauss-equation curvature diagnostics (normal, sectional, Ricci,
//!   and scalar curvature).
//!
//! Neither truncated map is the [`Manifold::exp`] or the
//! [`Manifold::parallel_transport_along`] of this geometry, and the type
//! leaves both at their `None` default. [`Manifold::exp`] is a closed-form
//! exponential and [`Manifold::parallel_transport_along`] an isometry of
//! [`Manifold::inner`]; a quasi-Newton driver that is handed both stores its
//! curvature pairs through them. The geodesic step is a Taylor polynomial
//! whose Christoffel term grows with the square of the step and with the
//! inverse of the smallest metric eigenvalue, and the first-order transport
//! changes the metric length of what it carries by a factor of order one
//! at the step lengths a relaxation takes. Drivers therefore step through
//! [`Manifold::retract`] and carry vectors through the isometric
//! [`Manifold::transport`].

use crate::vecops::{Dot2, dot_slice as dot2};
use std::borrow::Cow;
use std::sync::{Arc, Mutex};

use ndarray::{Array1, Array2, ArrayView1};
use rgdesc_core::{
    CellSpec, Descriptor, GramPrecision, NormalCurvatureReport, PullbackMetric,
    RicciCurvatureReport, ScalarCurvatureReport, SectionalCurvatureReport, SystemView,
};
use rgsafemath_core::{Sum2, unit_roundoff};

use crate::manifold::Manifold;
use crate::rigid::project_out_rot_trans;

/// Two-pass modified Gram-Schmidt orthogonalization count (Daniel-Gragg-Kaufman-Stewart
/// reorthogonalization theorem guarantees machine-precision orthogonality).
const MGS_PASSES: usize = 2;

/// Machine epsilon \(\varepsilon_{\mathrm{mach}} = 2 u\) derived from
/// `rgsafemath_core::unit_roundoff()`.
#[inline]
fn mach_eps() -> f64 {
    2.0 * unit_roundoff()
}

/// Square-root machine epsilon \(\sqrt{\varepsilon_{\mathrm{mach}}}\) for
/// orthonormal basis and polar-factor convergence checks.
#[inline]
fn sqrt_eps() -> f64 {
    mach_eps().sqrt()
}

/// Borrow a contiguous slice of `v` without allocation when already standard layout.
fn contiguous_slice<'a>(v: ArrayView1<'a, f64>) -> Cow<'a, [f64]> {
    match v.to_slice() {
        Some(s) => Cow::Borrowed(s),
        None => Cow::Owned(v.iter().copied().collect()),
    }
}

/// Unpack a flat `3 N` coordinate slice into `[f64; 3]` atomic positions.
fn coords_from_slice(x: &[f64]) -> Option<Vec<[f64; 3]>> {
    let n_dof = x.len();
    if n_dof < 3 || !n_dof.is_multiple_of(3) || x.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let n_atoms = n_dof / 3;
    let mut coords = Vec::with_capacity(n_atoms);
    for a in 0..n_atoms {
        coords.push([x[3 * a], x[3 * a + 1], x[3 * a + 2]]);
    }
    Some(coords)
}

/// Pack `[f64; 3]` atomic positions back into a flat `Array1<f64>`.
fn positions_to_array(positions: &[[f64; 3]]) -> Array1<f64> {
    let mut out = Vec::with_capacity(3 * positions.len());
    for p in positions {
        out.extend_from_slice(p);
    }
    Array1::from_vec(out)
}

/// True when `cell` enforces periodic boundary conditions along at least one axis.
#[inline]
fn cell_has_pbc(cell: CellSpec) -> bool {
    match cell {
        CellSpec::Free => false,
        CellSpec::Orthorhombic { periodic, .. } | CellSpec::Triclinic { periodic, .. } => {
            periodic.iter().any(|&p| p)
        }
    }
}

/// Build orthonormal basis columns \(Z = [z_1, \dots, z_k] \subset \mathbb{R}^{3N}\)
/// of the horizontal tangent space:
/// - When any coordinate in `frozen_coordinates` is `true`, returns the exact
///   canonical orthonormal basis spanning all unfrozen coordinates (strictly
///   zero on every frozen coordinate, without subtracting global rigid-body
///   modes, matching `rgsaddle::DescriptorChart` and
///   `rgdesc_core::PullbackMetric`).
/// - Otherwise, when `remove_rigid` is `true`, projects out rigid translations
///   (periodic cells) or rigid translations and infinitesimal rotations
///   (isolated configurations) via two-pass modified Gram-Schmidt with 106-bit
///   compensated inner products (`dot2`).
///
/// Each returned column has length `x.len()`; `periodic` selects the
/// translation-only projection of a periodic cell.
#[must_use]
pub fn horizontal_basis_cols(
    x: ArrayView1<'_, f64>,
    periodic: bool,
    remove_rigid: bool,
    frozen_coordinates: Option<&[bool]>,
) -> Vec<Vec<f64>> {
    let n_dof = x.len();
    if let Some(mask) = frozen_coordinates
        && mask.len() == n_dof
        && mask.iter().any(|&f| f)
    {
        let mut cols = Vec::with_capacity(n_dof);
        for (c, &frozen) in mask.iter().enumerate() {
            if !frozen {
                let mut col = vec![0.0_f64; n_dof];
                col[c] = 1.0;
                cols.push(col);
            }
        }
        return cols;
    }
    if !remove_rigid || n_dof < 3 || !n_dof.is_multiple_of(3) {
        let mut eye_cols = Vec::with_capacity(n_dof);
        for c in 0..n_dof {
            let mut col = vec![0.0_f64; n_dof];
            col[c] = 1.0;
            eye_cols.push(col);
        }
        return eye_cols;
    }
    let project = |v: &mut Array1<f64>| {
        if periodic {
            let n = v.len() / 3;
            let mut mean = [Sum2::new(); 3];
            for a in 0..n {
                mean[0].add(v[3 * a]);
                mean[1].add(v[3 * a + 1]);
                mean[2].add(v[3 * a + 2]);
            }
            let mean = mean.map(|acc| acc.value());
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

    let tol = sqrt_eps();
    let mut basis_cols: Vec<Vec<f64>> = Vec::with_capacity(n_dof);
    for c in 0..n_dof {
        let mut w = Array1::<f64>::zeros(n_dof);
        w[c] = 1.0;
        project(&mut w);
        let mut w_vec = w.to_vec();
        // Two-pass MGS guarantees orthogonality to machine precision.
        for _ in 0..MGS_PASSES {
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
    basis_cols
}

/// Convert basis columns `[z_1, ..., z_k]` into an `n_dof x k` dense matrix `Z`.
fn basis_cols_to_array2(n_dof: usize, cols: &[Vec<f64>]) -> Array2<f64> {
    let k = cols.len();
    let mut z_mat = Array2::<f64>::zeros((n_dof, k));
    for (j, col) in cols.iter().enumerate() {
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

/// Assembled horizontal unit-trace pullback metric \(\widehat{G}(x)\) used by
/// [`crate::precon::DescriptorPrecon`].
pub(crate) struct HorizontalPullback {
    pub(crate) z_mat: Array2<f64>,
    pub(crate) g_hat: Array2<f64>,
    pub(crate) rho: f64,
    pub(crate) mean_sv2: f64,
}

/// Assemble the unit-trace horizontal pullback metric \(\widehat{G}(x)\) for
/// `descriptor` at `x`.
///
/// When `explicit_damping` is `None`, uses closed-form OAS shrinkage
/// (`rgdesc_core::oas_shrinkage`) with the sample count
/// `rgdesc_core::oas_sample_count` inside [`PullbackMetric`]. This function
/// does not choose a sample count of its own. When `Some(lambda)` with
/// \(\lambda > 0\), uses \(\rho = \lambda / (1 + \lambda)\).
pub(crate) fn assemble_horizontal_pullback(
    descriptor: &dyn Descriptor,
    x: ArrayView1<'_, f64>,
    atomic_numbers: Option<&[u32]>,
    cell: CellSpec,
    remove_rigid: bool,
    explicit_damping: Option<f64>,
) -> Option<HorizontalPullback> {
    let x_slice = contiguous_slice(x);
    let coords = coords_from_slice(&x_slice)?;
    let n_dof = x_slice.len();
    let sys = SystemView::new(&coords, atomic_numbers, cell, None).ok()?;
    let d_dim = descriptor.dim_for_system(&sys).ok()?;

    let z_cols = horizontal_basis_cols(x, cell_has_pbc(cell), remove_rigid, None);
    if z_cols.is_empty() {
        return Some(HorizontalPullback {
            z_mat: Array2::zeros((n_dof, 0)),
            g_hat: Array2::zeros((0, 0)),
            rho: 1.0,
            mean_sv2: 0.0,
        });
    }

    // rgdesc assembles the Gram matrix, the OAS coefficient and the unit-trace
    // metric; this function only reshapes its output.
    let ones = vec![1.0_f64; d_dim];
    let metric = PullbackMetric::from_descriptor_with_basis(
        descriptor,
        &sys,
        ArrayView1::from(ones.as_slice()),
        z_cols,
        vec![false; n_dof],
        explicit_damping.unwrap_or(0.0),
        true,
        GramPrecision::AdaptiveCompensated,
    )
    .ok()?;
    let k = metric.free_dim();
    let z_mat = basis_cols_to_array2(n_dof, metric.z_basis());
    let g_hat = Array2::from_shape_vec((k, k), metric.gram_lambda().to_vec()).ok()?;
    let mut frob2 = Sum2::new();
    for &v in metric.reduced_jacobian() {
        frob2.add_prod(v, v);
    }
    let mean_sv2 = frob2.value().max(0.0) / (k as f64);
    let rho = metric
        .oas_rho()
        .unwrap_or_else(|| metric.eff_damping())
        .clamp(0.0, 1.0);

    Some(HorizontalPullback {
        z_mat,
        g_hat,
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
    let frob2 = crate::vecops::dot_iter(m.iter().map(|&v| (v, v)));
    if !(frob2.is_finite() && frob2 > 0.0) {
        return None;
    }
    // Since M = Z_to^T Z_from has ||M||_2 <= 1, scale is 1.0 in normal operation.
    // Converge to full machine precision (k * eps_mach) so Cholesky-polar vector
    // transport preserves Riemannian inner products to binary64 accuracy.
    let mut q = m.clone();
    let tol = (k as f64) * mach_eps();
    let max_iters = (f64::MANTISSA_DIGITS as usize) / 2;
    for _ in 0..max_iters {
        let qtq = q.t().dot2(&q);
        let mut err2 = crate::vecops::Acc::new();
        for i in 0..k {
            for j in 0..k {
                let diff = qtq[(i, j)] - if i == j { 1.0 } else { 0.0 };
                err2.add_prod(diff, diff);
            }
        }
        let err2 = err2.value();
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
        q = q.dot2(&factor) * 0.5;
    }
    let qtq = q.t().dot2(&q);
    let mut err2 = crate::vecops::Acc::new();
    for i in 0..k {
        for j in 0..k {
            let diff = qtq[(i, j)] - if i == j { 1.0 } else { 0.0 };
            err2.add_prod(diff, diff);
        }
    }
    let err2 = err2.value();
    (err2.is_finite() && err2.sqrt() <= sqrt_eps()).then_some(q)
}

/// Solve \(L^\top u = b\) for lower-triangular \(L\).
fn solve_upper_transpose(l: &Array2<f64>, b: &Array1<f64>) -> Array1<f64> {
    let k = l.nrows();
    let mut u = Array1::<f64>::zeros(k);
    for i in (0..k).rev() {
        let mut s = crate::vecops::Acc::from_value(b[i]);
        for j in (i + 1)..k {
            s.sub_prod(l[(j, i)], u[j]);
        }
        u[i] = s.value() / l[(i, i)];
    }
    u
}

struct CachedDescriptorMetric {
    x_bits: Vec<u64>,
    coords: Vec<[f64; 3]>,
    metric: Arc<PullbackMetric>,
    z_mat: Array2<f64>,
    chol_l: Option<Array2<f64>>,
}

type MetricCacheSlot = Option<Arc<CachedDescriptorMetric>>;
type MetricCache = Arc<Mutex<[MetricCacheSlot; 2]>>;

struct CachedExp {
    x_bits: Vec<u64>,
    d_bits: Vec<u64>,
    y: Array1<f64>,
}

/// Configuration space equipped with the exact second-order isometric-graph
/// Levi-Civita Riemannian pullback metric of an `rgdesc_core::Descriptor`.
pub struct DescriptorManifold {
    descriptor: Arc<dyn Descriptor>,
    atomic_numbers: Option<Vec<u32>>,
    cell: CellSpec,
    /// `None` selects closed-form OAS shrinkage; `Some(lambda)` uses explicit
    /// Tikhonov damping \(\lambda > 0\).
    explicit_damping: Option<f64>,
    remove_rigid: bool,
    unit_trace: bool,
    geodesic_retraction: bool,
    frozen_coordinates: Option<Vec<bool>>,
    cache: MetricCache,
    last_exp: Arc<Mutex<Option<CachedExp>>>,
}

impl Clone for DescriptorManifold {
    fn clone(&self) -> Self {
        Self {
            descriptor: Arc::clone(&self.descriptor),
            atomic_numbers: self.atomic_numbers.clone(),
            cell: self.cell,
            explicit_damping: self.explicit_damping,
            remove_rigid: self.remove_rigid,
            unit_trace: self.unit_trace,
            geodesic_retraction: self.geodesic_retraction,
            frozen_coordinates: self.frozen_coordinates.clone(),
            cache: Arc::new(Mutex::new([None, None])),
            last_exp: Arc::new(Mutex::new(None)),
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
            .field("unit_trace", &self.unit_trace)
            .field("geodesic_retraction", &self.geodesic_retraction)
            .field("frozen_coordinates", &self.frozen_coordinates)
            .field(
                "supports_second_order",
                &self.descriptor.supports_second_order(),
            )
            .finish()
    }
}

impl DescriptorManifold {
    /// Construct a descriptor-induced Riemannian manifold with closed-form
    /// Oracle Approximating Shrinkage (OAS) and unit-trace normalization.
    /// Zero free regularization parameters.
    ///
    /// Curvature-adaptive second-order geodesic retraction is enabled by
    /// default whenever `descriptor.supports_second_order()` is `true`.
    #[must_use]
    pub fn oas(
        descriptor: Arc<dyn Descriptor>,
        atomic_numbers: Option<Vec<u32>>,
        cell: CellSpec,
    ) -> Self {
        let geodesic_retraction = descriptor.supports_second_order();
        Self {
            descriptor,
            atomic_numbers,
            cell,
            explicit_damping: None,
            remove_rigid: true,
            unit_trace: true,
            geodesic_retraction,
            frozen_coordinates: None,
            cache: Arc::new(Mutex::new([None, None])),
            last_exp: Arc::new(Mutex::new(None)),
        }
    }

    /// Construct a descriptor-induced Riemannian manifold.
    ///
    /// - `descriptor`: any smooth `rgdesc_core::Descriptor` (SOAP, ACE,
    ///   MorsePair, InvDist, Steinhardt).
    /// - `atomic_numbers`: optional atomic numbers (required by multi-species
    ///   SOAP/ACE; `None` for single-species or pair descriptors).
    /// - `cell`: [`CellSpec::Free`] for isolated molecules/clusters or a
    ///   periodic [`CellSpec::Orthorhombic`] / [`CellSpec::Triclinic`] cell.
    /// - `damping`: positive Tikhonov regularization \(\lambda > 0\), or `0.0`
    ///   (or non-positive) to select closed-form parameter-free OAS shrinkage
    ///   ([`Self::oas`]).
    #[must_use]
    pub fn new(
        descriptor: Arc<dyn Descriptor>,
        atomic_numbers: Option<Vec<u32>>,
        cell: CellSpec,
        damping: f64,
    ) -> Self {
        let explicit_damping = (damping.is_finite() && damping > 0.0).then_some(damping);
        let geodesic_retraction = descriptor.supports_second_order();
        Self {
            descriptor,
            atomic_numbers,
            cell,
            explicit_damping,
            remove_rigid: true,
            unit_trace: true,
            geodesic_retraction,
            frozen_coordinates: None,
            cache: Arc::new(Mutex::new([None, None])),
            last_exp: Arc::new(Mutex::new(None)),
        }
    }

    /// Toggle horizontal projection of rigid translations/rotations
    /// (enabled by default).
    #[must_use]
    pub fn with_remove_rigid(mut self, enabled: bool) -> Self {
        self.remove_rigid = enabled;
        self.cache = Arc::new(Mutex::new([None, None]));
        self.last_exp = Arc::new(Mutex::new(None));
        self
    }

    /// Toggle curvature-adaptive second-order geodesic retraction in
    /// [`Manifold::retract`] (enabled by default whenever
    /// `descriptor.supports_second_order()` is `true`).
    ///
    /// When disabled (or when the descriptor does not provide second-order
    /// derivatives), [`Manifold::retract`] uses the first-order horizontal
    /// retraction \(x + P_{\mathcal{H}}(x) v\).
    #[must_use]
    pub fn with_geodesic_retraction(mut self, enabled: bool) -> Self {
        self.geodesic_retraction = enabled;
        self
    }

    /// Toggle unit-trace normalization \(\operatorname{tr}(\widehat{G})/k = 1\)
    /// (enabled by default).
    ///
    /// Disabling unit-trace normalization together with an explicit positive
    /// `damping` yields a globally fixed-weight isometric-graph metric
    /// \(G_\lambda(x) = J_Z(x)^\top J_Z(x) + \lambda I_k\) whose Levi-Civita
    /// connection, geodesic flow, and covariant Hessian are globally exact
    /// across configurations.
    #[must_use]
    pub fn with_unit_trace(mut self, enabled: bool) -> Self {
        self.unit_trace = enabled;
        self.cache = Arc::new(Mutex::new([None, None]));
        self.last_exp = Arc::new(Mutex::new(None));
        self
    }

    /// Freeze specific atoms (`frozen_atoms[a] == true` locks all 3 Cartesian
    /// coordinates of atom `a`).
    ///
    /// When any coordinate is frozen, the horizontal tangent space is the exact
    /// canonical orthonormal subspace spanning all unfrozen Cartesian
    /// coordinates (strictly zero on every frozen coordinate and without
    /// subtracting global rigid-body modes, matching `rgsaddle::DescriptorChart`
    /// and `rgdesc_core::PullbackMetric`).
    ///
    /// Passing an empty slice clears any configured frozen-coordinate mask.
    #[must_use]
    pub fn with_frozen_atoms(mut self, frozen_atoms: impl AsRef<[bool]>) -> Self {
        let atoms = frozen_atoms.as_ref();
        if atoms.is_empty() {
            self.frozen_coordinates = None;
        } else {
            let mut mask = Vec::with_capacity(3 * atoms.len());
            for &frozen in atoms {
                mask.push(frozen);
                mask.push(frozen);
                mask.push(frozen);
            }
            self.frozen_coordinates = Some(mask);
        }
        self.cache = Arc::new(Mutex::new([None, None]));
        self.last_exp = Arc::new(Mutex::new(None));
        self
    }

    /// Set a per-coordinate frozen mask (`frozen_coordinates.len() == 3 * n_atoms`).
    ///
    /// When any coordinate is frozen, the horizontal tangent space is the exact
    /// canonical orthonormal subspace spanning all unfrozen Cartesian
    /// coordinates (strictly zero on every frozen coordinate and without
    /// subtracting global rigid-body modes, matching `rgsaddle::DescriptorChart`
    /// and `rgdesc_core::PullbackMetric`).
    ///
    /// Passing an empty vector clears any configured frozen-coordinate mask.
    #[must_use]
    pub fn with_frozen_coordinates(mut self, frozen_coordinates: Vec<bool>) -> Self {
        self.frozen_coordinates = (!frozen_coordinates.is_empty()).then_some(frozen_coordinates);
        self.cache = Arc::new(Mutex::new([None, None]));
        self.last_exp = Arc::new(Mutex::new(None));
        self
    }

    /// Borrow the configured per-coordinate frozen mask, if any.
    #[must_use]
    pub fn frozen_coordinates(&self) -> Option<&[bool]> {
        self.frozen_coordinates.as_deref()
    }

    fn is_periodic(&self) -> bool {
        cell_has_pbc(self.cell)
    }

    fn has_frozen(&self) -> bool {
        self.frozen_coordinates
            .as_ref()
            .is_some_and(|mask| mask.iter().any(|&f| f))
    }

    fn zero_frozen(&self, v: &mut Array1<f64>) {
        if let Some(ref mask) = self.frozen_coordinates
            && mask.len() == v.len()
        {
            for (vi, &frozen) in v.iter_mut().zip(mask.iter()) {
                if frozen {
                    *vi = 0.0;
                }
            }
        }
    }

    fn pin_frozen(&self, x: &Array1<f64>, y: &mut Array1<f64>) {
        if let Some(ref mask) = self.frozen_coordinates
            && mask.len() == x.len()
            && mask.len() == y.len()
        {
            for ((yi, &xi), &frozen) in y.iter_mut().zip(x.iter()).zip(mask.iter()) {
                if frozen {
                    *yi = xi;
                }
            }
        }
    }

    fn project_horizontal(&self, x: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
        let mut w = v.clone();
        if let Some(ref mask) = self.frozen_coordinates
            && mask.len() == w.len()
            && mask.iter().any(|&f| f)
        {
            for (wi, &frozen) in w.iter_mut().zip(mask.iter()) {
                if frozen {
                    *wi = 0.0;
                }
            }
            return w;
        }
        if !self.remove_rigid || w.len() < 3 || !w.len().is_multiple_of(3) {
            return w;
        }
        if self.is_periodic() {
            let n = w.len() / 3;
            let mut mean = [Sum2::new(); 3];
            for a in 0..n {
                mean[0].add(w[3 * a]);
                mean[1].add(w[3 * a + 1]);
                mean[2].add(w[3 * a + 2]);
            }
            let mean = mean.map(|acc| acc.value());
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

    fn cached_at(&self, x: ArrayView1<'_, f64>) -> Option<Arc<CachedDescriptorMetric>> {
        let x_slice = contiguous_slice(x);
        let n_dof = x_slice.len();
        if n_dof < 3 || !n_dof.is_multiple_of(3) || x_slice.iter().any(|v| !v.is_finite()) {
            return None;
        }
        if let Some(ref mask) = self.frozen_coordinates
            && mask.len() != n_dof
        {
            return None;
        }
        let x_bits: Vec<u64> = x_slice.iter().map(|v| v.to_bits()).collect();
        if let Ok(mut guard) = self.cache.lock() {
            if let Some(entry) = guard[0].as_ref()
                && entry.x_bits == x_bits
            {
                return Some(Arc::clone(entry));
            }
            if let Some(entry) = guard[1].as_ref()
                && entry.x_bits == x_bits
            {
                let hit = Arc::clone(entry);
                guard.swap(0, 1);
                return Some(hit);
            }
        }

        let coords = coords_from_slice(&x_slice)?;
        let sys = SystemView::new(&coords, self.atomic_numbers.as_deref(), self.cell, None).ok()?;
        let d_dim = self.descriptor.dim_for_system(&sys).ok()?;
        let ones = vec![1.0_f64; d_dim];
        let frozen = self
            .frozen_coordinates
            .clone()
            .unwrap_or_else(|| vec![false; n_dof]);
        let z_cols = horizontal_basis_cols(
            x,
            self.is_periodic(),
            self.remove_rigid,
            Some(frozen.as_slice()),
        );
        let damping_arg = self.explicit_damping.unwrap_or(0.0);

        let metric = Arc::new(
            PullbackMetric::from_descriptor_with_basis(
                self.descriptor.as_ref(),
                &sys,
                ArrayView1::from(ones.as_slice()),
                z_cols,
                frozen,
                damping_arg,
                self.unit_trace,
                GramPrecision::AdaptiveCompensated,
            )
            .ok()?,
        );
        let z_mat = basis_cols_to_array2(n_dof, metric.z_basis());
        let k = metric.free_dim();
        let chol_l = if k == 0 {
            Some(Array2::zeros((0, 0)))
        } else {
            Array2::from_shape_vec((k, k), metric.gram_lambda().to_vec())
                .ok()
                .and_then(|g| cholesky_lower(&g))
        };

        let entry = Arc::new(CachedDescriptorMetric {
            x_bits,
            coords,
            metric,
            z_mat,
            chol_l,
        });
        if let Ok(mut guard) = self.cache.lock() {
            guard[1] = guard[0].take();
            guard[0] = Some(Arc::clone(&entry));
        }
        Some(entry)
    }

    /// Inspect the shrinkage intensity \(\rho \in (0, 1]\) at `x`.
    #[must_use]
    pub fn shrinkage_at(&self, x: &Array1<f64>) -> Option<f64> {
        let m = self.pullback_metric(x.view())?;
        Some(m.oas_rho().unwrap_or_else(|| {
            if m.free_dim() == 0 {
                1.0
            } else {
                m.eff_damping().clamp(mach_eps(), 1.0)
            }
        }))
    }

    /// Return the cached (or freshly assembled) [`PullbackMetric`] at `x`.
    #[must_use]
    pub fn pullback_metric(&self, x: ArrayView1<'_, f64>) -> Option<Arc<PullbackMetric>> {
        self.cached_at(x).map(|entry| Arc::clone(&entry.metric))
    }

    /// Exact Levi-Civita Christoffel symbol contraction \(\Gamma(x)[u_H, v_H]\)
    /// on the horizontal tangent space at `x`.
    ///
    /// Returns `None` if the descriptor does not support exact second-order
    /// derivatives or if the geometry is invalid.
    #[must_use]
    pub fn christoffel(
        &self,
        x: ArrayView1<'_, f64>,
        u: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> Option<Array1<f64>> {
        if !self.descriptor.supports_second_order() || x.len() != u.len() || x.len() != v.len() {
            return None;
        }
        let entry = self.cached_at(x)?;
        let sys = SystemView::new(
            &entry.coords,
            self.atomic_numbers.as_deref(),
            self.cell,
            None,
        )
        .ok()?;
        let u_slice = contiguous_slice(u);
        let v_slice = contiguous_slice(v);
        let gamma = entry
            .metric
            .levi_civita_christoffel(self.descriptor.as_ref(), &sys, &u_slice, &v_slice)
            .ok()?;
        let out = Array1::from_vec(gamma);
        out.iter().all(|c| c.is_finite()).then_some(out)
    }

    /// Parameter-free directional normal / chart-fold curvature along tangent
    /// vector `v` at `x`.
    ///
    /// Returns `None` if the descriptor does not support exact second-order
    /// derivatives or if the geometry is invalid.
    #[must_use]
    pub fn normal_curvature(
        &self,
        x: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> Option<NormalCurvatureReport> {
        if !self.descriptor.supports_second_order() || x.len() != v.len() {
            return None;
        }
        let entry = self.cached_at(x)?;
        let sys = SystemView::new(
            &entry.coords,
            self.atomic_numbers.as_deref(),
            self.cell,
            None,
        )
        .ok()?;
        let v_slice = contiguous_slice(v);
        entry
            .metric
            .normal_curvature(self.descriptor.as_ref(), &sys, &v_slice)
            .ok()
    }

    /// Exact intrinsic Riemannian sectional curvature \(K(u, v)\) of the
    /// 2-plane \(\operatorname{span}(u_H, v_H)\) at `x` via the Gauss equation.
    ///
    /// Returns `None` if the descriptor does not support exact second-order
    /// derivatives, if the horizontal dimension is less than 2, or if `(u, v)`
    /// span a degenerate 2-plane.
    #[must_use]
    pub fn sectional_curvature(
        &self,
        x: ArrayView1<'_, f64>,
        u: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> Option<SectionalCurvatureReport> {
        if !self.descriptor.supports_second_order() || x.len() != u.len() || x.len() != v.len() {
            return None;
        }
        let entry = self.cached_at(x)?;
        let sys = SystemView::new(
            &entry.coords,
            self.atomic_numbers.as_deref(),
            self.cell,
            None,
        )
        .ok()?;
        let u_slice = contiguous_slice(u);
        let v_slice = contiguous_slice(v);
        entry
            .metric
            .sectional_curvature(self.descriptor.as_ref(), &sys, &u_slice, &v_slice)
            .ok()
    }

    /// Exact intrinsic directional Ricci curvature along horizontal tangent
    /// vector `u` at `x` via the contracted Gauss equation.
    ///
    /// Returns `None` if the descriptor does not support exact second-order
    /// derivatives or if the geometry is invalid.
    #[must_use]
    pub fn ricci_curvature(
        &self,
        x: ArrayView1<'_, f64>,
        u: ArrayView1<'_, f64>,
    ) -> Option<RicciCurvatureReport> {
        if !self.descriptor.supports_second_order() || x.len() != u.len() {
            return None;
        }
        let entry = self.cached_at(x)?;
        let sys = SystemView::new(
            &entry.coords,
            self.atomic_numbers.as_deref(),
            self.cell,
            None,
        )
        .ok()?;
        let u_slice = contiguous_slice(u);
        entry
            .metric
            .ricci_curvature(self.descriptor.as_ref(), &sys, &u_slice)
            .ok()
    }

    /// Exact intrinsic Riemannian scalar curvature \(S(x)\) and extrinsic
    /// mean/Frobenius curvature at `x` via the Gauss equation.
    ///
    /// Returns `None` if the descriptor does not support exact second-order
    /// derivatives or if the geometry is invalid.
    #[must_use]
    pub fn scalar_curvature(&self, x: ArrayView1<'_, f64>) -> Option<ScalarCurvatureReport> {
        if !self.descriptor.supports_second_order() {
            return None;
        }
        let entry = self.cached_at(x)?;
        let sys = SystemView::new(
            &entry.coords,
            self.atomic_numbers.as_deref(),
            self.cell,
            None,
        )
        .ok()?;
        entry
            .metric
            .scalar_curvature(self.descriptor.as_ref(), &sys)
            .ok()
    }

    /// Second-order geodesic step
    /// \(x + v_H - \tfrac{1}{2}\Gamma(x)[v_H, v_H]\), with no bound on the
    /// Christoffel term.
    ///
    /// It matches the exponential map to \(O(\|v\|^3)\) and is not the
    /// exponential map: [`Manifold::exp`] stays `None` for this type. `None`
    /// when the descriptor has no second derivatives or the geometry is
    /// invalid. [`Manifold::retract`] is the same polynomial with the step
    /// shortened where the curvature bounds of the metric ask for it.
    #[must_use]
    pub fn geodesic_step(&self, x: &Array1<f64>, v: &Array1<f64>) -> Option<Array1<f64>> {
        if !self.descriptor.supports_second_order() || x.len() != v.len() {
            return None;
        }
        let entry = self.cached_at(x.view())?;
        let sys = SystemView::new(
            &entry.coords,
            self.atomic_numbers.as_deref(),
            self.cell,
            None,
        )
        .ok()?;
        let v_slice = contiguous_slice(v.view());
        let res = entry
            .metric
            .geodesic_retraction(self.descriptor.as_ref(), &sys, &v_slice)
            .ok()?;
        let mut y = positions_to_array(&res.retracted_positions);
        if y.len() != x.len() || !y.iter().all(|c| c.is_finite()) {
            return None;
        }
        self.pin_frozen(x, &mut y);
        if let Ok(mut guard) = self.last_exp.lock() {
            *guard = Some(CachedExp {
                x_bits: entry.x_bits.clone(),
                d_bits: v_slice.iter().map(|c| c.to_bits()).collect(),
                y: y.clone(),
            });
        }
        Some(y)
    }

    /// First-order Levi-Civita transport \(w_H - \Gamma(x)[d_H, w_H]\) of
    /// `v` along the step `d`, projected onto the horizontal space at
    /// [`Self::geodesic_step`]`(x, d)`.
    ///
    /// It agrees with parallel transport to first order in `d` and is not
    /// an isometry of [`Manifold::inner`], so
    /// [`Manifold::parallel_transport_along`] stays `None` for this type.
    /// [`Manifold::transport`] is the isometric transport.
    #[must_use]
    pub fn connection_transport(
        &self,
        x: &Array1<f64>,
        d: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Option<Array1<f64>> {
        if !self.descriptor.supports_second_order() || d.len() != x.len() || v.len() != x.len() {
            return None;
        }
        let entry = self.cached_at(x.view())?;
        let sys = SystemView::new(
            &entry.coords,
            self.atomic_numbers.as_deref(),
            self.cell,
            None,
        )
        .ok()?;
        let d_slice = contiguous_slice(d.view());
        let v_slice = contiguous_slice(v.view());
        let w_lc = entry
            .metric
            .parallel_transport(self.descriptor.as_ref(), &sys, &d_slice, &v_slice)
            .ok()?;
        let mut w_arr = Array1::from_vec(w_lc);
        if !w_arr.iter().all(|c| c.is_finite()) {
            return None;
        }
        if !self.remove_rigid || self.has_frozen() {
            self.zero_frozen(&mut w_arr);
            return Some(w_arr);
        }
        if self.is_periodic() {
            return Some(self.project_horizontal(x, &w_arr));
        }
        let d_bits: Vec<u64> = d_slice.iter().map(|c| c.to_bits()).collect();
        let cached_y = self.last_exp.lock().ok().and_then(|guard| {
            guard.as_ref().and_then(|ce| {
                (ce.x_bits == entry.x_bits && ce.d_bits == d_bits).then(|| ce.y.clone())
            })
        });
        let y = cached_y
            .or_else(|| self.geodesic_step(x, d))
            .unwrap_or_else(|| x + &self.project_horizontal(x, d));
        Some(self.project_horizontal(&y, &w_arr))
    }
}

impl Manifold for DescriptorManifold {
    fn required_dim(&self, n: usize) -> Result<(), usize> {
        if !(n >= 3 && n.is_multiple_of(3)) {
            return Err(n);
        }
        if let Some(ref mask) = self.frozen_coordinates
            && mask.len() != n
        {
            return Err(mask.len());
        }
        Ok(())
    }

    fn project(&self, x: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
        if x.len() == v.len()
            && let Some(entry) = self.cached_at(x.view())
        {
            let v_slice = contiguous_slice(v.view());
            if let Ok(proj) = entry.metric.project_horizontal(&v_slice) {
                return Array1::from_vec(proj);
            }
        }
        self.project_horizontal(x, v)
    }

    fn inner(&self, x: &Array1<f64>, u: &Array1<f64>, v: &Array1<f64>) -> f64 {
        if x.len() == u.len()
            && x.len() == v.len()
            && let Some(entry) = self.cached_at(x.view())
        {
            let u_slice = contiguous_slice(u.view());
            let v_slice = contiguous_slice(v.view());
            if let Ok(ip) = entry.metric.metric_inner(&u_slice, &v_slice) {
                return ip;
            }
        }
        let uh = self.project_horizontal(x, u);
        let vh = self.project_horizontal(x, v);
        let us = contiguous_slice(uh.view());
        let vs = contiguous_slice(vh.view());
        dot2(&us, &vs)
    }

    fn norm(&self, x: &Array1<f64>, v: &Array1<f64>) -> f64 {
        if x.len() == v.len()
            && let Some(entry) = self.cached_at(x.view())
        {
            let v_slice = contiguous_slice(v.view());
            if let Ok(nrm) = entry.metric.metric_norm(&v_slice) {
                return nrm;
            }
        }
        self.inner(x, v, v).max(0.0).sqrt()
    }

    fn egrad2rgrad(&self, x: &Array1<f64>, egrad: &Array1<f64>) -> Array1<f64> {
        if x.len() == egrad.len()
            && let Some(entry) = self.cached_at(x.view())
        {
            let g_slice = contiguous_slice(egrad.view());
            if let Ok(rg) = entry.metric.riemannian_gradient(&g_slice) {
                return Array1::from_vec(rg);
            }
        }
        self.project_horizontal(x, egrad)
    }

    fn retract(&self, x: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
        if self.geodesic_retraction
            && self.descriptor.supports_second_order()
            && x.len() == v.len()
            && let Some(entry) = self.cached_at(x.view())
            && let Ok(sys) = SystemView::new(
                &entry.coords,
                self.atomic_numbers.as_deref(),
                self.cell,
                None,
            )
        {
            let v_slice = contiguous_slice(v.view());
            if let Ok(adap) = entry.metric.curvature_adaptive_geodesic_retraction(
                self.descriptor.as_ref(),
                &sys,
                &v_slice,
            ) {
                let mut y = positions_to_array(&adap.retraction.retracted_positions);
                if y.len() == x.len() && y.iter().all(|c| c.is_finite()) {
                    self.pin_frozen(x, &mut y);
                    return y;
                }
            }
        }
        let mut y = x + &self.project_horizontal(x, v);
        self.pin_frozen(x, &mut y);
        y
    }

    fn transport(&self, x_from: &Array1<f64>, x_to: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
        // Exact isometric Cholesky-polar vector transport:
        //   T_{x -> y}(v) = Z_y L_y^{-T} polar(Z_y^T Z_x) L_x^T Z_x^T v
        // satisfies g_y(T(u), T(w)) == g_x(u, w) to machine precision with
        // zero extra Jacobian or second-derivative evaluations (both endpoints
        // hit the 2-slot cache).
        let (Some(m_from), Some(m_to)) =
            (self.cached_at(x_from.view()), self.cached_at(x_to.view()))
        else {
            return self.project_horizontal(x_to, v);
        };
        let k = m_from.metric.free_dim();
        if k == 0
            || k != m_to.metric.free_dim()
            || v.len() != x_from.len()
            || x_from.len() != x_to.len()
        {
            return self.project_horizontal(x_to, v);
        }
        let overlap = m_to.z_mat.t().dot2(&m_from.z_mat);
        let Some(q) = polar_orthogonal(&overlap) else {
            return self.project_horizontal(x_to, v);
        };
        if let (Some(l_from), Some(l_to)) = (&m_from.chol_l, &m_to.chol_l) {
            let v_from = m_from.z_mat.t().dot2(v);
            let w = l_from.t().dot2(&v_from);
            let rhs = q.dot2(&w);
            let u_to = solve_upper_transpose(l_to, &rhs);
            if u_to.iter().all(|c| c.is_finite()) {
                let mut out = m_to.z_mat.dot2(&u_to);
                self.zero_frozen(&mut out);
                return out;
            }
        }
        // Ruiz-equilibrated exact isometric fallback via G-orthonormal frames.
        if let (Ok(e_from), Ok(e_to)) = (
            m_from.metric.metric_orthonormal_basis(),
            m_to.metric.metric_orthonormal_basis(),
        ) {
            let v_slice = contiguous_slice(v.view());
            let mut w = Array1::<f64>::zeros(k);
            let mut ok = true;
            for a in 0..k {
                match m_from.metric.metric_inner(&e_from[a], &v_slice) {
                    Ok(ip) if ip.is_finite() => w[a] = ip,
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                let rhs = q.dot2(&w);
                let n_dof = x_to.len();
                let mut out = Array1::<f64>::zeros(n_dof);
                for b in 0..k {
                    let coeff = rhs[b];
                    for i in 0..n_dof {
                        out[i] += coeff * e_to[b][i];
                    }
                }
                if out.iter().all(|c| c.is_finite()) {
                    self.zero_frozen(&mut out);
                    return out;
                }
            }
        }
        self.project_horizontal(x_to, v)
    }

    fn transport_is_isometric(&self) -> bool {
        true
    }

    fn ehess2rhess(
        &self,
        x: &Array1<f64>,
        egrad: &Array1<f64>,
        ehess: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Option<Array1<f64>> {
        if !self.descriptor.supports_second_order()
            || egrad.len() != x.len()
            || ehess.len() != x.len()
            || v.len() != x.len()
        {
            return None;
        }
        let entry = self.cached_at(x.view())?;
        let sys = SystemView::new(
            &entry.coords,
            self.atomic_numbers.as_deref(),
            self.cell,
            None,
        )
        .ok()?;
        let g_slice = contiguous_slice(egrad.view());
        let h_slice = contiguous_slice(ehess.view());
        let v_slice = contiguous_slice(v.view());
        // PullbackMetric::riemannian_hvp takes (desc, sys, euclid_grad, v, euclid_hvp).
        let rhvp = entry
            .metric
            .riemannian_hvp(self.descriptor.as_ref(), &sys, &g_slice, &v_slice, &h_slice)
            .ok()?;
        let out = Array1::from_vec(rhvp);
        out.iter().all(|c| c.is_finite()).then_some(out)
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
        let tol = (x.len() as f64) * unit_roundoff().powf(0.75);
        assert!(
            (lhs - rhs).abs() < tol,
            "Riemannian compatibility violated: lhs={lhs}, rhs={rhs}"
        );
    }

    #[test]
    fn rlbfgs_on_descriptor_manifold_converges_stiff_trimer() {
        let morse: Arc<dyn Descriptor> =
            Arc::new(MorsePairDescriptor::new(MorsePairConfig::default()).unwrap());
        let m = DescriptorManifold::new(morse, Some(vec![6, 7, 1]), CellSpec::Free, 1e-2);
        let x0 = array![0.0, 0.0, 0.0, 1.38, 0.0, 0.0, -1.25, 0.42, 0.0];
        let reg = mach_eps() * mach_eps();
        let oracle = Oracle::unbounded(9, move |x: ndarray::ArrayView1<f64>| {
            let mut e = 0.0;
            let mut g = Array1::<f64>::zeros(9);
            let pairs = [(0, 1, 1.16, 40.0), (0, 2, 1.07, 25.0), (1, 2, 2.23, 2.0)];
            for (i, j, r0, k) in pairs {
                let d = [
                    x[3 * j] - x[3 * i],
                    x[3 * j + 1] - x[3 * i + 1],
                    x[3 * j + 2] - x[3 * i + 2],
                ];
                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + reg).sqrt();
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
        let gtol = unit_roundoff().powf(0.375);
        let report = minimize_rlbfgs(
            &m,
            &oracle,
            x0,
            &Control::default().with_gtol(gtol).with_max_evals(200),
            &Rlbfgs::default().with_grad_ratio(0.0),
        )
        .unwrap();
        assert!(
            report.converged && report.grad_norm < gtol,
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
        let metric = m.pullback_metric(x.view()).expect("oas metric");
        let k = metric.free_dim();
        let g = metric.gram_lambda();
        let tr: f64 = (0..k).map(|i| g[i * k + i]).sum();
        let tol = (k as f64) * mach_eps().powf(0.75);
        assert!(
            (tr / (k as f64) - 1.0).abs() < tol,
            "unit trace violated: tr={tr}, k={k}"
        );
        let rho = m.shrinkage_at(&x).expect("oas shrinkage");
        assert!(rho > 0.0 && rho <= 1.0, "rho={rho}");

        // Cache hit must return identical compatibility and inner products.
        let egrad = array![0.4, -0.3, 0.1, -0.25, 0.15, -0.05, -0.15, 0.15, -0.05];
        let rgrad = m.egrad2rgrad(&x, &egrad);
        let v = m.project(
            &x,
            &array![0.1, 0.2, -0.05, -0.15, 0.05, 0.1, 0.05, -0.25, -0.05],
        );
        assert!((m.inner(&x, &rgrad, &v) - egrad.dot(&v)).abs() < tol);

        // StopNorm::MaxAtom stops on horizontal physical force tolerance.
        let morse: Arc<dyn Descriptor> =
            Arc::new(MorsePairDescriptor::new(MorsePairConfig::default()).unwrap());
        let moas = DescriptorManifold::oas(morse, Some(vec![6, 7, 1]), CellSpec::Free);
        let x0 = array![0.0, 0.0, 0.0, 1.38, 0.0, 0.0, -1.25, 0.42, 0.0];
        let reg = mach_eps() * mach_eps();
        let oracle = Oracle::unbounded(9, move |p: ndarray::ArrayView1<f64>| {
            let mut e = 0.0;
            let mut g = Array1::<f64>::zeros(9);
            let pairs = [(0, 1, 1.16, 40.0), (0, 2, 1.07, 25.0), (1, 2, 2.23, 2.0)];
            for (i, j, r0, k_s) in pairs {
                let d = [
                    p[3 * j] - p[3 * i],
                    p[3 * j + 1] - p[3 * i + 1],
                    p[3 * j + 2] - p[3 * i + 2],
                ];
                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + reg).sqrt();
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
        let max_atom_tol = unit_roundoff().powf(0.25);
        let report = minimize_rlbfgs(
            &moas,
            &oracle,
            x0,
            &Control::default()
                .with_stop_norm(crate::StopNorm::MaxAtom)
                .with_gtol(max_atom_tol)
                .with_max_evals(200),
            &Rlbfgs::default().with_grad_ratio(0.0),
        )
        .unwrap();
        assert!(
            report.converged,
            "MaxAtom rlbfgs did not converge: {report:?}"
        );
        assert!(
            report.grad_norm < max_atom_tol,
            "grad_norm={}, tol={max_atom_tol:e}",
            report.grad_norm
        );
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
        assert!(m.transport_is_isometric());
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
        let tol = (x.len() as f64) * unit_roundoff().powf(0.75);
        assert!(
            (g_xy - g_ty).abs() < tol,
            "Cholesky-polar transport not isometric: g_x={g_xy}, g_y={g_ty}"
        );
        let nu = m.inner(&x, &u, &u);
        let ntu = m.inner(&y, &tu, &tu);
        assert!(
            (nu - ntu).abs() < tol,
            "Cholesky-polar transport did not preserve norm: nu={nu}, ntu={ntu}"
        );
    }

    /// The truncated geodesic maps are not the exponential map and its
    /// parallel transport: the first changes the metric length of the step it
    /// carries, so the type must not offer them under those names, and a
    /// driver must be left with the retraction and the isometric transport.
    #[test]
    fn truncated_geodesic_maps_are_not_offered_as_exp_and_parallel_transport() {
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
        // Six atoms. On the original three-atom cluster the free-cell distance
        // cap puts the OAS metric on top of the identity, and the first-order
        // transport keeps the metric length to the last bit.
        let m = DescriptorManifold::oas(soap, Some(vec![6, 7, 1, 6, 1, 7]), CellSpec::Free);
        let x = array![
            0.0, 0.0, 0.0, 1.18, 0.0, 0.0, -1.04, 0.38, 0.0, 0.42, -0.71, 1.18, 1.55, 1.02, 0.66,
            -0.92, -0.48, 0.77
        ];
        let egrad = array![
            0.4, -0.3, 0.1, -0.25, 0.15, -0.05, -0.15, 0.15, -0.05, 0.2, -0.1, 0.08, -0.12, 0.22,
            -0.18, -0.08, -0.12, 0.1
        ];
        // The steepest-descent step of a relaxation, at the eOn step cap.
        let rgrad = m.egrad2rgrad(&x, &egrad);
        let length = rgrad.dot(&rgrad).sqrt();
        let step = rgrad.mapv(|c| -crate::EON_MAX_MOVE * c / length);

        // The defect: the first-order transport is not an isometry at this
        // step, by far more than rounding.
        let carried = m.connection_transport(&x, &step, &step).unwrap();
        let y = m.geodesic_step(&x, &step).unwrap();
        let before = m.inner(&x, &step, &step);
        let after = m.inner(&y, &carried, &carried);
        let rounding = (x.len() as f64) * unit_roundoff().powf(0.75);
        assert!(
            (after / before - 1.0).abs() > unit_roundoff().sqrt(),
            "first-order transport kept the metric length: {before} -> {after}"
        );

        // The contract: neither map is published through the trait.
        assert!(Manifold::exp(&m, &x, &step).is_none());
        assert!(Manifold::parallel_transport_along(&m, &x, &step, &step).is_none());

        // What a driver gets instead keeps the metric length of the step.
        let landed = m.retract(&x, &step);
        let moved = m.transport(&x, &landed, &step);
        let kept = m.inner(&landed, &moved, &moved);
        assert!(
            (kept - before).abs() < rounding * before.max(1.0),
            "isometric transport changed the metric length: {before} -> {kept}"
        );
    }

    #[test]
    fn frozen_atoms_and_coordinates_builders_and_edge_cases() {
        let morse: Arc<dyn Descriptor> =
            Arc::new(MorsePairDescriptor::new(MorsePairConfig::default()).unwrap());
        let x = array![0.0, 0.0, 0.0, 1.18, 0.0, 0.0, -1.04, 0.38, 0.0];
        let v = array![0.4, -0.3, 0.2, -0.25, 0.15, -0.05, 0.1, -0.2, 0.3];

        // Default has no frozen mask and removes 6 SE(3) rigid modes -> k = 3.
        let m_free =
            DescriptorManifold::oas(Arc::clone(&morse), Some(vec![6, 7, 1]), CellSpec::Free);
        assert_eq!(m_free.frozen_coordinates(), None);
        assert_eq!(m_free.pullback_metric(x.view()).unwrap().free_dim(), 3);

        // Explicit all-false frozen mask preserves rigid-mode removal -> k = 3.
        let m_all_false = m_free.clone().with_frozen_atoms([false, false, false]);
        assert_eq!(
            m_all_false.frozen_coordinates(),
            Some([false; 9].as_slice())
        );
        assert_eq!(m_all_false.pullback_metric(x.view()).unwrap().free_dim(), 3);

        // Per-coordinate mask: freeze atom 0 (3 coords) + z of atom 1 -> k = 5.
        let mask = vec![true, true, true, false, false, true, false, false, false];
        let m_coord = m_free.clone().with_frozen_coordinates(mask.clone());
        assert_eq!(m_coord.frozen_coordinates(), Some(mask.as_slice()));
        assert_eq!(m_coord.required_dim(9), Ok(()));
        assert_eq!(m_coord.required_dim(12), Err(9));
        let metric = m_coord.pullback_metric(x.view()).unwrap();
        assert_eq!(metric.free_dim(), 5);
        for col in metric.z_basis() {
            for (i, &is_frozen) in mask.iter().enumerate() {
                if is_frozen {
                    assert_eq!(col[i], 0.0);
                }
            }
        }
        let vp = m_coord.project(&x, &v);
        let rg = m_coord.egrad2rgrad(&x, &v);
        let y_exp = m_coord.geodesic_step(&x, &v).unwrap();
        let y_ret = m_coord.retract(&x, &v);
        let pt = m_coord.connection_transport(&x, &v, &v).unwrap();
        let tr = m_coord.transport(&x, &y_exp, &v);
        let rhvp = m_coord.ehess2rhess(&x, &v, &v, &v).unwrap();
        for (i, &is_frozen) in mask.iter().enumerate() {
            if is_frozen {
                assert_eq!(vp[i], 0.0);
                assert_eq!(rg[i], 0.0);
                assert_eq!(y_exp[i].to_bits(), x[i].to_bits());
                assert_eq!(y_ret[i].to_bits(), x[i].to_bits());
                assert_eq!(pt[i], 0.0);
                assert_eq!(tr[i], 0.0);
                assert_eq!(rhvp[i], 0.0);
            }
        }

        // All-frozen edge case (k = 0): zero tangents, zero inner/norm, fixed positions.
        let m_all = m_free.clone().with_frozen_atoms([true, true, true]);
        assert_eq!(m_all.pullback_metric(x.view()).unwrap().free_dim(), 0);
        assert_eq!(m_all.inner(&x, &v, &v), 0.0);
        assert_eq!(m_all.norm(&x, &v), 0.0);
        assert!(m_all.project(&x, &v).iter().all(|&c| c == 0.0));
        assert!(m_all.egrad2rgrad(&x, &v).iter().all(|&c| c == 0.0));
        assert_eq!(m_all.geodesic_step(&x, &v).unwrap(), x);
        assert_eq!(m_all.retract(&x, &v), x);
        assert!(
            m_all
                .connection_transport(&x, &v, &v)
                .unwrap()
                .iter()
                .all(|&c| c == 0.0)
        );
        assert!(m_all.transport(&x, &x, &v).iter().all(|&c| c == 0.0));
        assert!(
            m_all
                .ehess2rhess(&x, &v, &v, &v)
                .unwrap()
                .iter()
                .all(|&c| c == 0.0)
        );
        let scal = m_all.scalar_curvature(x.view()).unwrap();
        assert_eq!(scal.free_dim, 0);
        assert_eq!(scal.scalar_curvature, 0.0);

        // Mismatched mask length returns None rather than silently moving frozen atoms.
        let m_bad = m_free.clone().with_frozen_atoms([true, false]);
        assert_eq!(m_bad.required_dim(9), Err(6));
        assert!(m_bad.pullback_metric(x.view()).is_none());
        assert!(m_bad.geodesic_step(&x, &v).is_none());
        assert!(m_bad.ehess2rhess(&x, &v, &v, &v).is_none());

        // Empty slice or vector clears frozen mask.
        let m_cleared = m_all.clone().with_frozen_atoms([false; 0]);
        assert_eq!(m_cleared.frozen_coordinates(), None);
        assert_eq!(m_cleared.pullback_metric(x.view()).unwrap().free_dim(), 3);
        let m_cleared_coords = m_all.with_frozen_coordinates(Vec::new());
        assert_eq!(m_cleared_coords.frozen_coordinates(), None);
        assert_eq!(
            m_cleared_coords
                .pullback_metric(x.view())
                .unwrap()
                .free_dim(),
            3
        );
    }
}
