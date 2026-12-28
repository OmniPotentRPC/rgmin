//! Unit-trace OAS Riemannian descriptor pullback metric as a geometry preconditioner.
//!
//! For any smooth \(E(3)\)-invariant structural descriptor
//! \(p:\mathbb{R}^{3N}\to\mathbb{R}^D\) with analytic Jacobian
//! \(J(x) = \partial p/\partial x\) (`rgdesc_core::Descriptor`), let
//! \(Z(x) \in \mathbb{R}^{3N \times k}\) be an orthonormal basis of the
//! horizontal (rigid-mode-free or translation-free) tangent subspace and let
//! \(\widehat{G}(x) = (1 - \rho) (J_Z^\top J_Z / \mu) + \rho I_k\) be the
//! unit-trace Oracle-Approximating Shrinkage (OAS) horizontal pullback metric
//! (Chen, Wiesel, Eldar, and Hero, *IEEE Trans. Signal Process.* 58(10),
//! 5016--5029, 2010, Eq. (23)). Embedding \(\widehat{G}(x)\) with an exact
//! unit rigid-mode complement yields
//! \[
//!   P_{\mathrm{horiz}}(x) = I_{3N} + Z(x)\bigl(\widehat{G}(x) - I_k\bigr)Z(x)^\top.
//! \]
//! Every rigid mode has exact eigenvalue \(1\) (preventing rigid-force
//! amplification), the average eigenvalue over all \(3N\) coordinates is
//! identically \(1\), and no arbitrary regularization constants are required.
//!
//! Unlike bonded force-field metrics ([`super::Lindh`], [`super::Ff`]),
//! \(P_{\mathrm{horiz}}(x)\) requires no bond topology graph; unlike pairwise
//! exponential metrics ([`super::Exp`]), SOAP and ACE pullbacks capture
//! many-body angular stiffness directly and support periodic cells natively.

use crate::vecops::{Dot2, dot_slice as dot2};
use std::sync::Arc;

use ndarray::{Array1, Array2, ArrayView1};
use rgdesc_core::{CellSpec, Descriptor, SystemView, median_nearest_neighbor_distance};
use rgsafemath_core::Sum2;

use super::geom::require_atoms;
use super::{
    Csr, DEFAULT_PRECON_RTOL, Exec, Metric, N_PAR_LINDH_APPLY, N_PAR_LINDH_SOLVE,
    max_atom_displacement, needs_rebuild,
};
use crate::control::StopNorm;
use crate::error::{Error, Result};
use crate::lowest_mode::{ApplyPreconditioner, PreconditionerKind};
use crate::manifold::descriptor::assemble_horizontal_pullback;
use crate::rigid::project_out_rot_trans;

/// Parameters of the descriptor pullback preconditioner [`DescriptorPrecon`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct DescriptorParams {
    /// Dimensionless Tikhonov damping \(\lambda > 0\), or `0.0` (default) to
    /// select closed-form parameter-free OAS shrinkage.
    pub damping: f64,
    /// Optional energy scale \(\mu\). `None` estimates \(\mu_0\) on the first
    /// refresh via the horizontal preconditioned descent Rayleigh quotient.
    pub mu: Option<f64>,
    /// Rebuild threshold length scale in Angstrom, or `0.0` (default) to derive
    /// the physical nearest-neighbor scale \(r_{\mathrm{nn}}\) directly from
    /// the atomic coordinates (Packwood et al. 2016, Eq. 12).
    pub rebuild_radius: f64,
    /// Relative off-diagonal drop tolerance when storing \(P(x)\) in CSR:
    /// entries with \(|P_{ij}| \le \text{drop\_tol}\sqrt{P_{ii} P_{jj}}\)
    /// are omitted. Default \(\sqrt{\varepsilon_{\mathrm{mach}}}\).
    pub drop_tol: f64,
    /// Re-estimate \(\mu\) whenever the metric is rebuilt. Default `false`.
    pub recalc_mu: bool,
    /// Optional orthorhombic lattice lengths for periodic cells.
    pub lengths: Option<[f64; 3]>,
}

with_setters!(DescriptorParams {
    with_damping => damping: val f64,
    with_mu => mu: opt f64,
    with_rebuild_radius => rebuild_radius: val f64,
    with_drop_tol => drop_tol: val f64,
    with_recalc_mu => recalc_mu: val bool,
    with_lengths => lengths: opt [f64; 3],
});

impl Default for DescriptorParams {
    fn default() -> Self {
        Self {
            damping: 0.0,
            mu: None,
            rebuild_radius: 0.0,
            drop_tol: f64::EPSILON.sqrt(),
            recalc_mu: false,
            lengths: None,
        }
    }
}

fn usable_mu(mu: Option<f64>) -> Result<Option<f64>> {
    if let Some(m) = mu
        && !(m.is_finite() && m > 0.0)
    {
        return Err(Error::Precon {
            what: "mu is not positive",
        });
    }
    Ok(mu)
}

fn validate_params(params: &DescriptorParams) -> Result<()> {
    if !(params.damping.is_finite() && params.damping >= 0.0) {
        return Err(Error::Precon {
            what: "descriptor damping must be finite and non-negative",
        });
    }
    if !(params.rebuild_radius.is_finite() && params.rebuild_radius >= 0.0) {
        return Err(Error::Precon {
            what: "descriptor rebuild_radius must be finite and non-negative",
        });
    }
    if !(params.drop_tol.is_finite() && params.drop_tol >= 0.0) {
        return Err(Error::Precon {
            what: "descriptor drop_tol is negative or non-finite",
        });
    }
    let _ = usable_mu(params.mu)?;
    Ok(())
}

/// Typical nearest-neighbor distance \(r_{\mathrm{nn}}\): the median over atoms of
/// each atom's minimum-image nearest-neighbor distance under `cell`.
///
/// The median, not the maximum, keeps the scale at the bonded length when one
/// fragment drifts away (dissociation, a desorbing adsorbate), and the minimum
/// image keeps it at the bonded length across periodic boundaries. Returns 1.0
/// when fewer than two distinct atoms exist.
fn nearest_neighbor_scale(positions: ArrayView1<f64>, cell: CellSpec) -> f64 {
    let n_atoms = positions.len() / 3;
    if n_atoms < 2 {
        return 1.0;
    }
    let coords: Vec<[f64; 3]> = (0..n_atoms)
        .map(|a| [positions[3 * a], positions[3 * a + 1], positions[3 * a + 2]])
        .collect();
    SystemView::new(&coords, None, cell, None)
        .and_then(|sys| median_nearest_neighbor_distance(&sys))
        .ok()
        .filter(|r| r.is_finite() && *r > f64::EPSILON)
        .unwrap_or(1.0)
}

/// Compensated dot product of two 1-D arrays without copying contiguous storage.
#[inline]
fn dot2_arr(a: &Array1<f64>, b: &Array1<f64>) -> f64 {
    match (a.as_slice(), b.as_slice()) {
        (Some(sa), Some(sb)) => dot2(sa, sb),
        _ => {
            let va = a.to_vec();
            let vb = b.to_vec();
            dot2(&va, &vb)
        }
    }
}

/// Remove the rigid motion of each image from `v`: rotations and translations
/// for a free cell, the net translation otherwise. `positions` and `v` hold
/// `images` geometries of equal size, one after another.
fn project_horizontal_images(
    v: &mut Array1<f64>,
    positions: ArrayView1<f64>,
    images: usize,
    cell: CellSpec,
) {
    let block = positions.len() / images;
    for image in 0..images {
        let span = image * block..(image + 1) * block;
        let mut part = v.slice(ndarray::s![span.clone()]).to_owned();
        if matches!(cell, CellSpec::Free) {
            project_out_rot_trans(&mut part, positions.slice(ndarray::s![span.clone()]));
        } else {
            let n = block / 3;
            if n > 0 {
                let mut sums = [Sum2::new(), Sum2::new(), Sum2::new()];
                for a in 0..n {
                    for (c, sum) in sums.iter_mut().enumerate() {
                        sum.add(part[3 * a + c]);
                    }
                }
                let inv = 1.0 / (n as f64);
                for a in 0..n {
                    for (c, sum) in sums.iter().enumerate() {
                        part[3 * a + c] -= sum.value() * inv;
                    }
                }
            }
        }
        v.slice_mut(ndarray::s![span]).assign(&part);
    }
}

/// The metric of `images` geometries stored one after another: the
/// block-diagonal matrix of each image's descriptor preconditioner. Returns
/// the matrix and the smallest rebuild radius among the images.
fn assemble_images(
    descriptor: &dyn Descriptor,
    positions: ArrayView1<f64>,
    images: usize,
    atomic_numbers: Option<&[u32]>,
    cell: CellSpec,
    params: &DescriptorParams,
) -> Result<(Metric, f64)> {
    if images == 0 || !positions.len().is_multiple_of(images) {
        return Err(Error::Precon {
            what: "positions do not hold a whole number of images",
        });
    }
    if images == 1 {
        let built =
            DescriptorPrecon::assemble(descriptor, positions, atomic_numbers, cell, params)?;
        return Ok((built.metric, built.rebuild_radius));
    }
    let block = positions.len() / images;
    let mut row_ptr = vec![0usize];
    let mut col_idx = Vec::new();
    let mut val = Vec::new();
    let mut diag = Vec::with_capacity(positions.len());
    let mut radius = f64::INFINITY;
    let mut gates = (N_PAR_LINDH_APPLY, N_PAR_LINDH_SOLVE);
    for image in 0..images {
        let offset = image * block;
        let built = DescriptorPrecon::assemble(
            descriptor,
            positions.slice(ndarray::s![offset..offset + block]),
            atomic_numbers,
            cell,
            params,
        )?;
        radius = radius.min(built.rebuild_radius);
        let Some(csr) = built.metric.general_csr() else {
            return Err(Error::Precon {
                what: "descriptor metric is not a general CSR",
            });
        };
        gates = (csr.apply_gate, csr.solve_gate);
        for row in 0..csr.n {
            for k in csr.row_ptr[row]..csr.row_ptr[row + 1] {
                col_idx.push(offset + csr.col_idx[k]);
                val.push(csr.val[k]);
            }
            row_ptr.push(col_idx.len());
        }
        diag.extend_from_slice(&csr.diag);
    }
    let csr = Csr {
        n: positions.len(),
        row_ptr,
        col_idx,
        val,
        diag,
        inv_block3: None,
        apply_gate: gates.0,
        solve_gate: gates.1,
    };
    Ok((
        Metric::from_general_csr(csr, DEFAULT_PRECON_RTOL, true, Exec::default()),
        radius,
    ))
}

/// Estimate initial curvature scale \(\mu_0\) along the horizontal preconditioned
/// descent direction via a single finite-difference Rayleigh quotient
/// \(\mu_0 = \frac{(g(x + v) - g(x))^\top v}{v^\top P v}\) with optimal
/// mixed-precision step \(\delta = \sqrt{\varepsilon_{\mathrm{f32}}}\, r_{\mathrm{nn}}\).
fn descent_rayleigh_scale<G>(
    metric: &Metric,
    positions: ArrayView1<f64>,
    images: usize,
    cell: CellSpec,
    r_nn: f64,
    grad_here: &Array1<f64>,
    grad: G,
) -> Option<f64>
where
    G: Fn(ArrayView1<f64>) -> Array1<f64>,
{
    if grad_here.len() != positions.len() || images == 0 || !positions.len().is_multiple_of(images)
    {
        return None;
    }
    let mut g_h = grad_here.clone();
    project_horizontal_images(&mut g_h, positions, images, cell);
    let mut dir = metric.solve(g_h.view())?;
    if matches!(cell, CellSpec::Free) {
        project_horizontal_images(&mut dir, positions, images, cell);
    }
    let max_atom = StopNorm::MaxAtom.of(dir.view());
    if !(max_atom.is_finite() && max_atom > f64::EPSILON) {
        return None;
    }
    // Optimal forward finite-difference step for mixed fp32/fp64 MLIP forces.
    let delta = f64::from(f32::EPSILON).sqrt() * r_nn;
    let scale = -delta / max_atom;
    let v = &dir * scale;
    let pv = metric.apply(v.view());
    let denom = dot2_arr(&v, &pv);
    if !(denom.is_finite() && denom > 0.0) {
        return None;
    }
    let mut probe = positions.to_owned();
    probe += &v;
    let g_probe = grad(probe.view());
    if g_probe.len() != grad_here.len() || g_probe.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let dg = &g_probe - grad_here;
    let numer = dot2_arr(&dg, &v);
    let mu = numer / denom;
    (mu.is_finite() && mu > f64::EPSILON).then_some(mu)
}

/// Assembled horizontal unit-trace OAS descriptor pullback preconditioner
/// \(P_{\mathrm{horiz}}(x)\).
#[derive(Clone, Debug)]
pub struct DescriptorPrecon {
    metric: Metric,
    lambda_eff: f64,
    rho: f64,
    rebuild_radius: f64,
}

impl DescriptorPrecon {
    /// Assemble \(P_{\mathrm{horiz}}(x) = I_{3N} + Z(\widehat{G}(x) - I_k)Z^\top\)
    /// at `positions` (length `3 N`, C order).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Precon`] if parameters, coordinates, atomic numbers,
    /// or the descriptor evaluation are invalid.
    pub fn assemble(
        descriptor: &dyn Descriptor,
        positions: ArrayView1<f64>,
        atomic_numbers: Option<&[u32]>,
        cell: CellSpec,
        params: &DescriptorParams,
    ) -> Result<Self> {
        validate_params(params)?;
        let n_atoms = require_atoms(positions.len())?;
        if let Some(z) = atomic_numbers
            && z.len() != n_atoms
        {
            return Err(Error::Precon {
                what: "atomic_numbers length does not match positions",
            });
        }
        if positions.iter().any(|v| !v.is_finite()) {
            return Err(Error::Precon {
                what: "positions contain non-finite entries",
            });
        }

        let explicit_damping = (params.damping > 0.0).then_some(params.damping);
        let hp = assemble_horizontal_pullback(
            descriptor,
            positions,
            atomic_numbers,
            cell,
            true,
            explicit_damping,
        )
        .ok_or(Error::Precon {
            what: "failed to assemble horizontal descriptor pullback metric",
        })?;

        let n_dof = 3 * n_atoms;
        let k = hp.z_mat.ncols();
        // P_horiz = I + Z (G_hat - I_k) Z^T
        let mut g_minus_i = hp.g_hat.clone();
        for i in 0..k {
            g_minus_i[(i, i)] -= 1.0;
        }
        let z_delta = hp.z_mat.dot2(&g_minus_i);
        let mut p_dense = z_delta.dot2(&hp.z_mat.t());
        for i in 0..n_dof {
            p_dense[(i, i)] += 1.0;
            for j in (i + 1)..n_dof {
                let sym = 0.5 * (p_dense[(i, j)] + p_dense[(j, i)]);
                p_dense[(i, j)] = sym;
                p_dense[(j, i)] = sym;
            }
        }

        let diag: Vec<f64> = (0..n_dof).map(|i| p_dense[(i, i)]).collect();
        let mut row_ptr = Vec::with_capacity(n_dof + 1);
        let mut col_idx = Vec::new();
        let mut val = Vec::new();
        row_ptr.push(0);
        for i in 0..n_dof {
            for j in 0..n_dof {
                let entry = p_dense[(i, j)];
                let thresh = params.drop_tol * (diag[i] * diag[j]).max(0.0).sqrt();
                if i == j || entry.abs() > thresh {
                    col_idx.push(j);
                    val.push(entry);
                }
            }
            row_ptr.push(col_idx.len());
        }

        let csr = Csr {
            n: n_dof,
            row_ptr,
            col_idx,
            val,
            diag,
            inv_block3: None,
            apply_gate: N_PAR_LINDH_APPLY,
            solve_gate: N_PAR_LINDH_SOLVE,
        };
        let rebuild_radius = if params.rebuild_radius > 0.0 {
            params.rebuild_radius
        } else {
            nearest_neighbor_scale(positions, cell)
        };
        let lambda_eff = if params.damping > 0.0 {
            params.damping * hp.mean_sv2
        } else {
            hp.rho * hp.mean_sv2
        };
        Ok(Self {
            metric: Metric::from_general_csr(csr, DEFAULT_PRECON_RTOL, true, Exec::default()),
            lambda_eff,
            rho: hp.rho,
            rebuild_radius,
        })
    }

    /// Matrix order, `3 N`.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.metric.dim()
    }

    /// Effective scale-normalized damping \(\lambda_{\mathrm{eff}}\) used during assembly.
    #[must_use]
    pub fn lambda_eff(&self) -> f64 {
        self.lambda_eff
    }

    /// Shrinkage intensity \(\rho \in (0, 1]\) used during assembly.
    #[must_use]
    pub fn shrinkage(&self) -> f64 {
        self.rho
    }

    /// Compute `P v`.
    #[must_use]
    pub fn apply(&self, v: ArrayView1<f64>) -> Array1<f64> {
        self.metric.apply(v)
    }

    /// Solve `P x = rhs` via Jacobi-preconditioned CG.
    #[must_use]
    pub fn solve(&self, rhs: ArrayView1<f64>) -> Option<Array1<f64>> {
        self.metric.solve(rhs)
    }

    /// Dense copy of `P`, useful for diagnostics and Cholesky checks.
    #[must_use]
    pub fn to_dense(&self) -> Array2<f64> {
        self.metric.to_dense()
    }
}

impl ApplyPreconditioner for DescriptorPrecon {
    fn apply_preconditioner(&self, _x: ArrayView1<f64>, r: ArrayView1<f64>) -> Array1<f64> {
        self.solve(r).unwrap_or_else(|| r.to_owned())
    }

    fn kind(&self) -> PreconditionerKind {
        PreconditionerKind::User
    }
}

/// Session-owned descriptor preconditioner state inside [`super::Slot`].
pub(crate) struct DescriptorState {
    descriptor: Arc<dyn Descriptor>,
    atomic_numbers: Option<Vec<u32>>,
    cell: CellSpec,
    params: DescriptorParams,
    /// Geometries held one after another in the position vector: 1 for a
    /// single structure, the interior image count for a band.
    images: usize,
    metric: Option<Metric>,
    mu: Option<f64>,
    rebuild_radius: f64,
    built_at: Option<Array1<f64>>,
}

impl DescriptorState {
    pub(crate) fn new(
        descriptor: Arc<dyn Descriptor>,
        positions: ArrayView1<f64>,
        atomic_numbers: Option<Vec<u32>>,
        cell: CellSpec,
        params: &DescriptorParams,
    ) -> Result<Self> {
        Self::for_images(descriptor, positions, 1, atomic_numbers, cell, params)
    }

    /// State for `images` geometries stored one after another in `positions`.
    pub(crate) fn for_images(
        descriptor: Arc<dyn Descriptor>,
        positions: ArrayView1<f64>,
        images: usize,
        atomic_numbers: Option<Vec<u32>>,
        cell: CellSpec,
        params: &DescriptorParams,
    ) -> Result<Self> {
        let (built, rebuild_radius) = assemble_images(
            descriptor.as_ref(),
            positions,
            images,
            atomic_numbers.as_deref(),
            cell,
            params,
        )?;
        let mu = usable_mu(params.mu)?;
        let metric = mu.map(|m| built.scaled(m));
        let built_at = metric.as_ref().map(|_| positions.to_owned());
        Ok(Self {
            descriptor,
            atomic_numbers,
            cell,
            params: params.clone(),
            images,
            metric,
            mu,
            rebuild_radius,
            built_at,
        })
    }

    pub(crate) fn metric(&self) -> Option<&Metric> {
        self.metric.as_ref()
    }

    pub(crate) fn set_threads(&mut self, threads: Option<usize>) -> Result<()> {
        let exec = Exec::new(threads)?;
        if let Some(metric) = &mut self.metric {
            metric.set_exec(exec);
        }
        Ok(())
    }

    pub(crate) fn mu(&self) -> Option<f64> {
        self.mu
    }

    pub(crate) fn refresh<G>(
        &mut self,
        positions: ArrayView1<f64>,
        grad_here: &Array1<f64>,
        grad: G,
    ) -> Result<bool>
    where
        G: Fn(ArrayView1<f64>) -> Array1<f64>,
    {
        let moved = self.built_at.as_ref().map_or(f64::INFINITY, |prev| {
            max_atom_displacement(positions, prev.view())
        });
        if self.metric.is_some() && !needs_rebuild(moved, self.rebuild_radius) {
            return Ok(false);
        }
        let (built, rebuild_radius) = assemble_images(
            self.descriptor.as_ref(),
            positions,
            self.images,
            self.atomic_numbers.as_deref(),
            self.cell,
            &self.params,
        )?;
        self.rebuild_radius = rebuild_radius;
        let mu = match self.mu {
            Some(m) if !self.params.recalc_mu => m,
            prev => descent_rayleigh_scale(
                &built,
                positions,
                self.images,
                self.cell,
                rebuild_radius,
                grad_here,
                grad,
            )
            .or(prev)
            .unwrap_or(1.0),
        };
        self.mu = Some(mu);
        self.metric = Some(built.scaled(mu));
        self.built_at = Some(positions.to_owned());
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Control, Method, Oracle, Solver};
    use ndarray::array;
    use rgdesc_core::{
        Aggregation, MorsePairConfig, MorsePairDescriptor, SoapConfig, SoapDescriptor,
    };

    #[test]
    fn nearest_neighbor_scale_ignores_a_departed_fragment_and_wraps_periodic_images() {
        // Two bonded dimers (1.0 A) plus one atom 40 A away: the maximum of the
        // per-atom minima would be 40 A; the median stays at the bond length.
        let pos = array![
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, // dimer 1
            0.0, 5.0, 0.0, 1.0, 5.0, 0.0, // dimer 2
            40.0, 40.0, 40.0, // departed atom
        ];
        let r = nearest_neighbor_scale(pos.view(), CellSpec::Free);
        assert!((r - 1.0).abs() < 1e-12, "r_nn = {r}");
        // Atoms 0.2 A and 9.8 A along x in a 10 A periodic box are 0.4 A apart.
        let pbc = array![0.2, 0.0, 0.0, 9.8, 0.0, 0.0];
        let cell = CellSpec::Orthorhombic {
            lengths: [10.0, 10.0, 10.0],
            periodic: [true; 3],
        };
        let r = nearest_neighbor_scale(pbc.view(), cell);
        assert!((r - 0.4).abs() < 1e-12, "periodic r_nn = {r}");
        assert_eq!(
            nearest_neighbor_scale(array![0.0, 0.0, 0.0].view(), CellSpec::Free),
            1.0
        );
    }

    #[test]
    fn soap_pullback_precon_is_spd_and_matches_cholesky() {
        let pos = array![
            0.0, 0.0, 0.0, // C
            1.16, 0.0, 0.0, // N
            -1.06, 0.35, 0.0, // H
        ];
        let z = [6u32, 7, 1];
        let soap = SoapDescriptor::new(SoapConfig {
            cutoff: 5.0,
            max_radial: 4,
            max_angular: 3,
            gaussian_width: 0.35,
            species_vocab: vec![1, 6, 7],
            aggregation: Aggregation::PerAtom,
            ..Default::default()
        })
        .unwrap();
        let precon = DescriptorPrecon::assemble(
            &soap,
            pos.view(),
            Some(&z),
            CellSpec::Free,
            &DescriptorParams::default(),
        )
        .unwrap();
        let dense = precon.to_dense();
        for i in 0..9 {
            assert!(dense[(i, i)] > 0.0);
            for j in 0..i {
                assert!((dense[(i, j)] - dense[(j, i)]).abs() < 1e-10);
            }
        }
        let rhs = array![0.2, -0.1, 0.05, -0.3, 0.15, -0.05, 0.1, -0.05, 0.0];
        let sparse = precon.solve(rhs.view()).expect("pcg solve");
        let exact = crate::qn::solve_spd(&dense, &rhs).expect("dense cholesky");
        let err = (&sparse - &exact)
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        assert!(err < 1e-6, "sparse vs dense err={err}");
    }

    #[test]
    fn band_metric_is_the_block_diagonal_of_the_image_metrics() {
        let first = array![0.0, 0.0, 0.0, 1.16, 0.0, 0.0, -1.06, 0.35, 0.0];
        let second = array![0.0, 0.0, 0.0, 1.19, 0.0, 0.0, 0.40, 1.10, 0.0];
        let z = [6u32, 7, 1];
        let soap = SoapDescriptor::new(SoapConfig {
            cutoff: 5.0,
            max_radial: 4,
            max_angular: 3,
            gaussian_width: 0.35,
            species_vocab: vec![1, 6, 7],
            aggregation: Aggregation::PerAtom,
            ..Default::default()
        })
        .unwrap();
        let params = DescriptorParams::default();
        let mut band = Array1::<f64>::zeros(18);
        band.slice_mut(ndarray::s![..9]).assign(&first);
        band.slice_mut(ndarray::s![9..]).assign(&second);
        let (metric, radius) =
            assemble_images(&soap, band.view(), 2, Some(&z), CellSpec::Free, &params).unwrap();
        assert_eq!(metric.dim(), 18);
        let dense = metric.to_dense();
        let mut smallest = f64::INFINITY;
        for (image, pos) in [&first, &second].into_iter().enumerate() {
            let single =
                DescriptorPrecon::assemble(&soap, pos.view(), Some(&z), CellSpec::Free, &params)
                    .unwrap();
            smallest = smallest.min(single.rebuild_radius);
            let block = single.to_dense();
            for i in 0..9 {
                for j in 0..9 {
                    assert_eq!(dense[(9 * image + i, 9 * image + j)], block[(i, j)]);
                    assert_eq!(dense[(9 * image + i, 9 * (1 - image) + j)], 0.0);
                }
            }
        }
        assert_eq!(radius, smallest);
        assert!(assemble_images(&soap, band.view(), 4, Some(&z), CellSpec::Free, &params).is_err());
    }

    #[test]
    fn solver_with_descriptor_precon_relaxes_anisotropic_trimer() {
        let morse: Arc<dyn Descriptor> =
            Arc::new(MorsePairDescriptor::new(MorsePairConfig::default()).unwrap());
        let x0 = array![0.0, 0.0, 0.0, 1.38, 0.0, 0.0, -1.25, 0.42, 0.0];
        let oracle = Oracle::unbounded(9, |x: ArrayView1<f64>| {
            // Stiff C-N stretch + moderate C-H stretch + soft H-C-N bend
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
        let mut solver = Solver::new(
            Method::lbfgs_with_memory(10),
            Control::default().with_gtol(1e-6).with_max_evals(200),
            9,
        );
        solver
            .set_descriptor(
                morse,
                x0.view(),
                Some(vec![6, 7, 1]),
                CellSpec::Free,
                &DescriptorParams::default(),
            )
            .unwrap();
        let mut x = x0;
        let report = solver.run(&oracle, &mut x).unwrap();
        assert!(report.grad_norm < 1e-5, "did not converge: {report:?}");
    }

    #[test]
    fn horizontal_oas_precon_preserves_unit_rigid_eigenvalues_and_unit_trace() {
        let pos = array![0.0, 0.0, 0.0, 1.16, 0.0, 0.0, -1.06, 0.35, 0.0];
        let z = [6u32, 7, 1];
        let soap = SoapDescriptor::new(SoapConfig {
            cutoff: 5.0,
            max_radial: 4,
            max_angular: 3,
            gaussian_width: 0.35,
            species_vocab: vec![1, 6, 7],
            aggregation: Aggregation::PerAtom,
            ..Default::default()
        })
        .unwrap();
        let precon = DescriptorPrecon::assemble(
            &soap,
            pos.view(),
            Some(&z),
            CellSpec::Free,
            &DescriptorParams::default(),
        )
        .unwrap();
        let dense = precon.to_dense();
        let tr: f64 = (0..9).map(|i| dense[(i, i)]).sum();
        assert!(
            (tr / 9.0 - 1.0).abs() < 1e-10,
            "unit trace violated: tr={tr}"
        );

        // Pure translation vector must be an exact eigenvector with eigenvalue 1.0.
        let trans = array![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let p_trans = precon.apply(trans.view());
        let err = (&p_trans - &trans)
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            err < 1e-10,
            "rigid translation not unit eigenvector: err={err}"
        );
    }

    #[test]
    fn recalc_mu_preserves_prior_scale_when_probe_has_zero_gradient() {
        let morse: Arc<dyn Descriptor> =
            Arc::new(MorsePairDescriptor::new(MorsePairConfig::default()).unwrap());
        let pos0 = array![0.0, 0.0, 0.0, 1.2, 0.0, 0.0, -1.1, 0.4, 0.0];
        let params = DescriptorParams::default()
            .with_recalc_mu(true)
            .with_rebuild_radius(0.1);
        let mut state = DescriptorState::new(
            morse,
            pos0.view(),
            Some(vec![6, 7, 1]),
            CellSpec::Free,
            &params,
        )
        .unwrap();

        let stiff_grad = |x: ArrayView1<f64>| {
            let mut g = Array1::<f64>::zeros(x.len());
            // Harmonic stretch on atom 0-1 with k = 50 => mu0 >> 1.
            let dx = x[3] - x[0];
            let r = dx.abs().max(1e-12);
            let f = 50.0 * (r - 1.0) * dx.signum();
            g[0] = -f;
            g[3] = f;
            g
        };
        let g0 = stiff_grad(pos0.view());
        assert!(state.refresh(pos0.view(), &g0, stiff_grad).unwrap());
        let first_mu = state.mu().expect("initial mu estimated");
        assert!(first_mu > 5.0, "expected stiff mu > 5, got {first_mu}");

        // Move past rebuild_radius so refresh rebuilds, but pass a zero gradient so
        // descent_rayleigh_scale returns None: saved mu must be preserved, not clobbered to 1.0.
        let pos1 = array![0.0, 0.0, 0.0, 1.5, 0.0, 0.0, -1.1, 0.4, 0.0];
        let zero_g = Array1::<f64>::zeros(9);
        assert!(
            state
                .refresh(pos1.view(), &zero_g, |_| Array1::zeros(9))
                .unwrap()
        );
        assert_eq!(state.mu(), Some(first_mu));
    }
}
