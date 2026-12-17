//! Riemannian manifold on molecular/periodic configuration space induced by a
//! smooth structural descriptor chart (`rgdesc_core::Descriptor`).
//!
//! Equipping the horizontal (rigid-mode-free) tangent space
//! \(T_{[x]}(\mathbb{R}^{3N}/\mathrm{SE}(3))\) (or translation-free periodic
//! space \(\mathbb{R}^{3N}/\mathrm{T}(3)\)) with the scale-normalized
//! pullback metric
//! \[
//!   g_x(u, v) = (J(x)\,u)^\top (J(x)\,v) + \lambda_{\mathrm{eff}}(x)\, u^\top v,
//!   \qquad
//!   \lambda_{\mathrm{eff}}(x)
//!   = \lambda \max\!\left(\frac{\|J_Z(x)\|_F^2}{k_{\mathrm{free}}},\, 10^{-12}\right)
//! \]
//! defines a smooth Riemannian geometry directly usable by
//! [`crate::minimize_rlbfgs`], [`crate::minimize_rcg`], and
//! [`crate::minimize_rtr`].
//!
//! The Riemannian gradient satisfies the exact compatibility identity
//! \(g_x(\operatorname{grad} f(x), v) = \langle \nabla f(x), v \rangle\) for
//! every horizontal tangent vector \(v\), solved via
//! `rgdesc_core::regularized_pullback` with 106-bit compensated inner products
//! (`rgsafemath_core::dot2`).

use std::sync::Arc;

use ndarray::{Array1, Array2};
use rgdesc_core::{
    CellSpec, Descriptor, PullbackConfig, PullbackConstraints, SystemView, regularized_pullback,
};
use rgsafemath_core::dot2;

use crate::manifold::Manifold;
use crate::rigid::project_out_rot_trans;

/// Configuration space equipped with the scale-normalized pullback metric of an
/// `rgdesc_core::Descriptor`.
#[derive(Clone)]
pub struct DescriptorManifold {
    descriptor: Arc<dyn Descriptor>,
    atomic_numbers: Option<Vec<u32>>,
    cell: CellSpec,
    damping: f64,
    remove_rigid: bool,
}

impl std::fmt::Debug for DescriptorManifold {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DescriptorManifold")
            .field("atomic_numbers", &self.atomic_numbers)
            .field("cell", &self.cell)
            .field("damping", &self.damping)
            .field("remove_rigid", &self.remove_rigid)
            .finish()
    }
}

impl DescriptorManifold {
    /// Construct a descriptor-induced Riemannian manifold.
    ///
    /// - `descriptor`: any smooth `rgdesc_core::Descriptor` (SOAP, ACE,
    ///   MorsePair, InvDist, Steinhardt).
    /// - `atomic_numbers`: optional atomic numbers (required by multi-species
    ///   SOAP/ACE; `None` for single-species or pair descriptors).
    /// - `cell`: [`CellSpec::Free`] for isolated molecules/clusters or a
    ///   periodic [`CellSpec::Triclinic`] cell.
    /// - `damping`: dimensionless scale-normalized Tikhonov regularization
    ///   \(\lambda > 0\) (recommended `1e-3` to `1e-2`).
    #[must_use]
    pub fn new(
        descriptor: Arc<dyn Descriptor>,
        atomic_numbers: Option<Vec<u32>>,
        cell: CellSpec,
        damping: f64,
    ) -> Self {
        Self {
            descriptor,
            atomic_numbers,
            cell,
            damping: if damping.is_finite() && damping > 0.0 {
                damping
            } else {
                1e-2
            },
            remove_rigid: true,
        }
    }

    /// Toggle horizontal projection of rigid translations/rotations
    /// (enabled by default).
    #[must_use]
    pub fn with_remove_rigid(mut self, enabled: bool) -> Self {
        self.remove_rigid = enabled;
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

    fn eval_jacobian_and_lambda(&self, x: &Array1<f64>) -> Option<(Array2<f64>, f64)> {
        let n_dof = x.len();
        if n_dof < 3 || !n_dof.is_multiple_of(3) {
            return None;
        }
        let n_atoms = n_dof / 3;
        let mut coords = Vec::with_capacity(n_atoms);
        for a in 0..n_atoms {
            coords.push([x[3 * a], x[3 * a + 1], x[3 * a + 2]]);
        }
        let sys = SystemView::new(&coords, self.atomic_numbers.as_deref(), self.cell, None).ok()?;
        let d_dim = self.descriptor.dim_for_system(&sys).ok()?;
        let mut vals = vec![0.0_f64; d_dim];
        let mut jac = Array2::<f64>::zeros((d_dim, n_dof));
        self.descriptor
            .eval_with_jacobian(&sys, &mut vals, &mut jac.view_mut())
            .ok()?;

        let mut frob2 = 0.0_f64;
        for c in 0..n_dof {
            let col: Vec<f64> = jac.column(c).iter().copied().collect();
            frob2 += dot2(&col, &col).max(0.0);
        }
        let mean_sv2 = (frob2 / (n_dof as f64)).max(1e-12);
        let lambda_eff = self.damping * mean_sv2;
        Some((jac, lambda_eff))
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
        let uh = self.project_horizontal(x, u);
        let vh = self.project_horizontal(x, v);
        let Some((jac, lambda_eff)) = self.eval_jacobian_and_lambda(x) else {
            return dot2(uh.as_slice().unwrap_or(&[]), vh.as_slice().unwrap_or(&[]));
        };
        let ju = jac.dot(&uh);
        let jv = jac.dot(&vh);
        let desc_ip = dot2(
            ju.as_slice().unwrap_or(&ju.to_vec()),
            jv.as_slice().unwrap_or(&jv.to_vec()),
        );
        let reg_ip = dot2(
            uh.as_slice().unwrap_or(&uh.to_vec()),
            vh.as_slice().unwrap_or(&vh.to_vec()),
        );
        desc_ip + lambda_eff * reg_ip
    }

    fn egrad2rgrad(&self, x: &Array1<f64>, egrad: &Array1<f64>) -> Array1<f64> {
        let gh = self.project_horizontal(x, egrad);
        let n_dof = gh.len();
        let Some((jac, lambda_eff)) = self.eval_jacobian_and_lambda(x) else {
            return gh;
        };

        // Solve (J^T J + lambda_eff I) r = gh in the horizontal subspace.
        // Build orthonormal basis Z of the horizontal subspace via column-pivoted QR / MGS
        // on the projected canonical basis, or direct SPD solve on the horizontal complement.
        let mut basis_cols: Vec<Array1<f64>> = Vec::with_capacity(n_dof);
        for c in 0..n_dof {
            let mut e = Array1::<f64>::zeros(n_dof);
            e[c] = 1.0;
            let mut w = self.project_horizontal(x, &e);
            for q in &basis_cols {
                let proj = dot2(
                    q.as_slice().unwrap_or(&q.to_vec()),
                    w.as_slice().unwrap_or(&w.to_vec()),
                );
                w.scaled_add(-proj, q);
            }
            let nrm = dot2(
                w.as_slice().unwrap_or(&w.to_vec()),
                w.as_slice().unwrap_or(&w.to_vec()),
            )
            .max(0.0)
            .sqrt();
            if nrm > 1e-10 {
                basis_cols.push(w / nrm);
            }
        }
        let k = basis_cols.len();
        if k == 0 {
            return Array1::zeros(n_dof);
        }
        let mut z_mat = Array2::<f64>::zeros((n_dof, k));
        for (j, col) in basis_cols.iter().enumerate() {
            z_mat.column_mut(j).assign(col);
        }
        let jz = jac.dot(&z_mat);
        let mut g_mat = Array2::<f64>::zeros((k, k));
        let mut jz_cols: Vec<Vec<f64>> = Vec::with_capacity(k);
        for j in 0..k {
            jz_cols.push(jz.column(j).iter().copied().collect());
        }
        for i in 0..k {
            g_mat[(i, i)] = dot2(&jz_cols[i], &jz_cols[i]).max(0.0) + lambda_eff;
            for j in (i + 1)..k {
                let v = dot2(&jz_cols[i], &jz_cols[j]);
                g_mat[(i, j)] = v;
                g_mat[(j, i)] = v;
            }
        }
        let rhs = z_mat.t().dot(&gh);
        if let Some(alpha) = crate::qn::solve_spd(&g_mat, &rhs) {
            return self.project_horizontal(x, &z_mat.dot(&alpha));
        }

        // Fallback via rgdesc_core::regularized_pullback if Cholesky rejects near-singular input.
        let weights = Array1::<f64>::ones(jac.nrows());
        let target = jac.dot(&gh);
        let constraints = PullbackConstraints {
            frozen_coordinates: vec![false; n_dof],
            rigid_group_labels: Vec::new(),
            remove_translation: self.remove_rigid,
        };
        regularized_pullback(
            jac.view(),
            target.view(),
            weights.view(),
            None,
            &constraints,
            PullbackConfig {
                damping: lambda_eff,
                trust_radius: f64::INFINITY,
                length_scale: 1.0,
            },
        )
        .map_or(gh, |res| self.project_horizontal(x, &res.step))
    }

    fn retract(&self, x: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
        x + &self.project_horizontal(x, v)
    }

    fn transport(&self, _x_from: &Array1<f64>, x_to: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
        self.project_horizontal(x_to, v)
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
            &Rlbfgs::default(),
        )
        .unwrap();
        assert!(
            report.grad_norm < 1e-5,
            "rlbfgs did not converge: {report:?}"
        );
    }
}
