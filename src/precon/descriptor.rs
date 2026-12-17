//! Scale-normalized Riemannian descriptor pullback metric as a geometry preconditioner.
//!
//! For any smooth \(E(3)\)-invariant structural descriptor
//! \(p:\mathbb{R}^{3N}\to\mathbb{R}^D\) with analytic Jacobian
//! \(J(x) = \partial p/\partial x\) (`rgdesc_core::Descriptor`), the
//! regularized pullback metric tensor is
//! \[
//!   P(x) = J(x)^\top J(x) + \lambda_{\mathrm{eff}} I_{3N},
//!   \qquad
//!   \lambda_{\mathrm{eff}}
//!   = \lambda \max\!\left(\frac{\|J(x)\|_F^2}{3N},\, 10^{-12}\right).
//! \]
//! Unlike bonded force-field metrics ([`super::Lindh`], [`super::Ff`]),
//! \(P(x)\) requires no bond topology graph; unlike pairwise exponential
//! metrics ([`super::Exp`]), SOAP and ACE pullbacks capture many-body
//! angular stiffness directly and support periodic cells natively.
//!
//! Gram products and Frobenius norms use 106-bit compensated inner products
//! (`rgsafemath_core::dot2`). The assembled sparse SPD matrix shares the
//! Jacobi-preconditioned conjugate-gradient solver, sine-probe energy scale
//! [`super::model_scale`], and [`super::needs_rebuild`] hold policy with
//! [`super::Exp`], [`super::Lindh`], and [`super::Ff`].

use std::sync::Arc;

use ndarray::{Array1, Array2, ArrayView1};
use rgdesc_core::{CellSpec, Descriptor, SystemView};
use rgsafemath_core::dot2;

use super::geom::require_atoms;
use super::{
    Csr, Metric, N_PAR_LINDH_APPLY, N_PAR_LINDH_SOLVE, max_atom_displacement, model_scale,
    needs_rebuild,
};
use crate::error::{Error, Result};
use crate::lowest_mode::{ApplyPreconditioner, PreconditionerKind};

/// Parameters of the descriptor pullback preconditioner [`DescriptorPrecon`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct DescriptorParams {
    /// Dimensionless scale-normalized Tikhonov damping \(\lambda > 0\)
    /// multiplying \(\max(\|J\|_F^2 / (3N), 10^{-12})\). Default `1e-2`.
    pub damping: f64,
    /// Optional energy scale \(\mu\). `None` estimates \(\mu\) on the next
    /// solver step via the Packwood sine-probe Rayleigh quotient.
    pub mu: Option<f64>,
    /// Rebuild threshold length scale in Angstrom (passed to
    /// [`super::needs_rebuild`]: rebuilds when max atomic displacement exceeds
    /// `0.5 * rebuild_radius`). Default `1.5`.
    pub rebuild_radius: f64,
    /// Relative off-diagonal drop tolerance when storing \(P(x)\) in CSR:
    /// entries with \(|P_{ij}| \le \text{drop\_tol}\sqrt{P_{ii} P_{jj}}\)
    /// are omitted. Default `1e-10`.
    pub drop_tol: f64,
    /// Re-estimate \(\mu\) whenever the metric is rebuilt. Default `false`.
    pub recalc_mu: bool,
    /// Optional orthorhombic lattice lengths for the sine probe when
    /// `cell` is periodic. `None` uses the coordinate span.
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
            damping: 1e-2,
            mu: None,
            rebuild_radius: 1.5,
            drop_tol: 1e-10,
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
    if !(params.damping.is_finite() && params.damping > 0.0) {
        return Err(Error::Precon {
            what: "descriptor damping is not positive",
        });
    }
    if !(params.rebuild_radius.is_finite() && params.rebuild_radius > 0.0) {
        return Err(Error::Precon {
            what: "descriptor rebuild_radius is not positive",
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

/// Assembled scale-normalized descriptor pullback preconditioner \(P(x)\).
#[derive(Clone, Debug)]
pub struct DescriptorPrecon {
    metric: Metric,
    lambda_eff: f64,
    rebuild_radius: f64,
}

impl DescriptorPrecon {
    /// Assemble \(P(x) = J(x)^\top J(x) + \lambda_{\mathrm{eff}} I_{3N}\)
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

        let mut coords = Vec::with_capacity(n_atoms);
        for a in 0..n_atoms {
            coords.push([positions[3 * a], positions[3 * a + 1], positions[3 * a + 2]]);
        }
        let sys =
            SystemView::new(&coords, atomic_numbers, cell, None).map_err(|_| Error::Precon {
                what: "failed to construct rgdesc SystemView",
            })?;
        let d_dim = descriptor.dim_for_system(&sys).map_err(|_| Error::Precon {
            what: "descriptor dim_for_system failed",
        })?;
        let n_dof = 3 * n_atoms;
        let mut values = vec![0.0_f64; d_dim];
        let mut jac = Array2::<f64>::zeros((d_dim, n_dof));
        descriptor
            .eval_with_jacobian(&sys, &mut values, &mut jac.view_mut())
            .map_err(|_| Error::Precon {
                what: "descriptor eval_with_jacobian failed",
            })?;

        // Extract contiguous columns for 106-bit compensated dot2 Gram assembly.
        let mut cols: Vec<Vec<f64>> = Vec::with_capacity(n_dof);
        for c in 0..n_dof {
            cols.push(jac.column(c).iter().copied().collect());
        }
        let mut diag_raw = vec![0.0_f64; n_dof];
        let mut frob2 = 0.0_f64;
        for c in 0..n_dof {
            let d = dot2(&cols[c], &cols[c]).max(0.0);
            diag_raw[c] = d;
            frob2 += d;
        }
        let mean_sv2 = (frob2 / (n_dof as f64)).max(1e-12);
        let lambda_eff = params.damping * mean_sv2;

        // Normalize metric so average diagonal is O(1) before optional energy scale mu.
        let inv_scale = 1.0 / (mean_sv2 + lambda_eff);
        let mut diag = vec![0.0_f64; n_dof];
        for c in 0..n_dof {
            diag[c] = (diag_raw[c] + lambda_eff) * inv_scale;
        }

        let mut row_ptr = Vec::with_capacity(n_dof + 1);
        let mut col_idx = Vec::new();
        let mut val = Vec::new();
        row_ptr.push(0);
        for i in 0..n_dof {
            for j in 0..n_dof {
                let entry = if i == j {
                    diag[i]
                } else {
                    dot2(&cols[i], &cols[j]) * inv_scale
                };
                let thresh = params.drop_tol * (diag[i] * diag[j]).sqrt();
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
            apply_gate: N_PAR_LINDH_APPLY,
            solve_gate: N_PAR_LINDH_SOLVE,
        };
        Ok(Self {
            metric: Metric::from_csr(csr),
            lambda_eff,
            rebuild_radius: params.rebuild_radius,
        })
    }

    /// Matrix order, `3 N`.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.metric.dim()
    }

    /// Scale-normalized damping \(\lambda_{\mathrm{eff}}\) used during assembly.
    #[must_use]
    pub fn lambda_eff(&self) -> f64 {
        self.lambda_eff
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
        let built = DescriptorPrecon::assemble(
            descriptor.as_ref(),
            positions,
            atomic_numbers.as_deref(),
            cell,
            params,
        )?;
        let mu = usable_mu(params.mu)?;
        let metric = mu.map(|m| built.metric.scaled(m));
        let built_at = metric.as_ref().map(|_| positions.to_owned());
        Ok(Self {
            descriptor,
            atomic_numbers,
            cell,
            params: params.clone(),
            metric,
            mu,
            rebuild_radius: built.rebuild_radius,
            built_at,
        })
    }

    pub(crate) fn metric(&self) -> Option<&Metric> {
        self.metric.as_ref()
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
        let built = DescriptorPrecon::assemble(
            self.descriptor.as_ref(),
            positions,
            self.atomic_numbers.as_deref(),
            self.cell,
            &self.params,
        )?;
        let mu = match self.mu {
            Some(m) if !self.params.recalc_mu => m,
            _ => model_scale(
                &built.metric,
                positions,
                self.rebuild_radius,
                self.params.lengths,
                grad_here,
                grad,
            )
            .unwrap_or(1.0),
        };
        self.mu = Some(mu);
        self.metric = Some(built.metric.scaled(mu));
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
}
