//! The Lindh model Hessian with fewer terms and a larger ridge.
//!
//! The stretches and bends of Lindh, Bernhardsson, Karlström, and
//! Malmqvist, Chem. Phys. Lett. 241, 423 (1995),
//! <https://doi.org/10.1016/0009-2614(95)00646-L>, with the constants
//! tabulated by Bakken and Helgaker, J. Chem. Phys. 117, 9160 (2002),
//! <https://doi.org/10.1063/1.1515483>. [`crate::Lindh`] is the same model
//! and comes from the same assembly. Here torsions are left out, a stretch
//! is kept down to a weight of `1e-4`, and a bend needs a weight of `0.05`
//! on both of its legs. An atomic number past argon uses the third row of
//! the table.
//!
//! [`crate::Solver::set_lindh_model`] makes it the metric of an L-BFGS
//! session, and [`crate::lindh::apply_inverse`] solves with it at one
//! geometry. `μ` scales the matrix, which holds hartree and Å, into the
//! units of the objective, and `c_stab I` keeps it positive definite.
//!
//! The solve is a conjugate gradient iteration, preconditioned by the
//! inverses of the 3 by 3 diagonal blocks. It stops at a relative residual
//! of [`crate::lindh::SOLVE_RTOL`] or after `SOLVE_MAXIT` products. Neither
//! depends on the number of atoms, so one application is linear in it.

use crate::error::{Error, Result};
use crate::precon::geom::{Lattice, pos_of, require_atoms};
use crate::precon::lindh::{HARTREE, Model, Site, assemble_model, row_of};
use crate::precon::{Exec, LindhParams, LindhState, Metric, Settings};

/// Least weight of a stretch.
const STRETCH_RHO: f64 = 1.0e-4;
/// Least weight of each leg of a bend.
const BEND_RHO: f64 = 0.05;

/// Relative residual at which the preconditioner solve stops.
pub const SOLVE_RTOL: f64 = 1.0e-2;

/// Iteration cap. It does not grow with the number of atoms.
const SOLVE_MAXIT: usize = 32;

/// Atomic numbers and the ridge used to build the model.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct LindhSpec {
    /// Length `N`. Empty means every atom is period 1 (H, He).
    pub z: Vec<u8>,
    /// Diagonal ridge in the unscaled matrix, hartree/Å². Must be positive.
    pub c_stab: f64,
    /// Periodic lengths. A non-positive entry is open.
    pub cell: [f64; 3],
}

impl LindhSpec {
    /// Atomic numbers `z`, ridge `c_stab`, and periodic lengths `cell`.
    pub fn new(z: Vec<u8>, c_stab: f64, cell: [f64; 3]) -> Self {
        Self { z, c_stab, cell }
    }

    /// The metric of `atoms` atoms with this model. The first refresh
    /// assembles its matrix.
    pub(crate) fn metric(&self, atoms: usize) -> Result<LindhState> {
        let z = if self.z.is_empty() {
            vec![1; atoms]
        } else {
            self.z.iter().map(|z| i32::from(*z).max(1)).collect()
        };
        if z.len() != atoms {
            return Err(Error::Precon {
                what: "atomic numbers do not match the dimension",
            });
        }
        let params = LindhParams::default()
            .with_c_stab(HARTREE * self.c_stab)
            .with_lengths(self.cell);
        LindhState::with_terms(z, &params, model(self.c_stab))
    }
}

with_setters!(LindhSpec {
    with_z => z: val Vec<u8>,
    with_c_stab => c_stab: val f64,
    with_cell => cell: val [f64; 3],
});

/// `μ P` at one geometry.
#[derive(Clone, Debug)]
pub(crate) struct LindhFactor {
    metric: Metric,
}

/// Build `μ P` and replace `rhs` with an approximate `P⁻¹ rhs`.
///
/// False when the lengths differ, a scale is not positive or the geometry
/// has no model, and `rhs` is then unchanged. The residual is at most
/// [`SOLVE_RTOL`] times `‖rhs‖` when the iteration runs to completion.
#[must_use]
pub fn apply_inverse(
    x: &[f64],
    z: &[u8],
    c_stab: f64,
    cell: [f64; 3],
    mu: f64,
    rhs: &mut [f64],
) -> bool {
    let Some(factor) = factor(x, z, c_stab, cell, mu) else {
        return false;
    };
    factor.solve_slice(rhs, SOLVE_RTOL, SOLVE_MAXIT)
}

/// `μ P` at `x`. `None` when the dimension is not a multiple of 3, a scale
/// is not positive, a coordinate is not finite or the cell is too thin for
/// the range of the model.
#[must_use]
pub(crate) fn factor(
    x: &[f64],
    z: &[u8],
    c_stab: f64,
    cell: [f64; 3],
    mu: f64,
) -> Option<LindhFactor> {
    let usable = |v: f64| v.is_finite() && v > 0.0;
    if !(usable(mu) && usable(c_stab)) {
        return None;
    }
    let atoms = require_atoms(x.len()).ok()?;
    let lattice = Lattice::orthorhombic(Some(cell)).ok()?;
    let (matrix, _) = assemble_model(&sites(x, z), atoms, &lattice, &model(c_stab)).ok()?;
    let metric = Metric::of_blocks(matrix, Settings::on(Exec::default()));
    Some(LindhFactor {
        metric: metric.scaled(mu),
    })
}

/// The atoms of `x`. One without an atomic number is period 1.
fn sites(x: &[f64], z: &[u8]) -> Vec<Site> {
    (0..x.len() / 3)
        .map(|atom| Site {
            row: z.get(atom).map_or(0, |z| row_of(i32::from(*z))),
            pos: pos_of(x, atom),
        })
        .collect()
}

fn model(c_stab: f64) -> Model {
    Model {
        energy: 1.0,
        bond: STRETCH_RHO,
        leg: BEND_RHO,
        chain: 0.0,
        r_cut: None,
        bends: true,
        torsions: false,
        c_stab,
    }
}

impl LindhFactor {
    /// `P⁻¹ q`. False when the lengths differ or the iterate is not finite,
    /// and `q` is then unchanged.
    fn solve_slice(&self, q: &mut [f64], rtol: f64, maxit: usize) -> bool {
        let Some(solved) = self.metric.solve_loosely(q, rtol, maxit) else {
            return false;
        };
        q.copy_from_slice(&solved);
        true
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use ndarray::Array1;

    use super::*;
    use crate::precon::geom::norm;
    use crate::precon::geom::reference::mic;
    use crate::precon::lindh::{ALPHA, BOHR, RREF, bonds, reach};

    impl LindhFactor {
        /// `P⁻¹ q`, to [`SOLVE_RTOL`].
        fn solve_into(&self, q: &mut Array1<f64>) -> bool {
            self.solve_tol(q, SOLVE_RTOL, SOLVE_MAXIT)
        }

        fn solve_tol(&self, q: &mut Array1<f64>, rtol: f64, maxit: usize) -> bool {
            q.as_slice_mut()
                .is_some_and(|q| self.solve_slice(q, rtol, maxit))
        }

        /// `vᵀ P v`. The length of `v` is the order of the matrix.
        fn quadratic_form(&self, v: &[f64]) -> f64 {
            let mut pv = vec![0.0; v.len()];
            self.mul(v, &mut pv);
            crate::vecops::dot_slice(v, &pv)
        }

        /// `y = P x`.
        fn mul(&self, x: &[f64], y: &mut [f64]) {
            self.metric.product(x, y);
        }
    }

    /// The pairs of the model with their weights.
    fn cell_bonds(x: &[f64], z: &[u8], cell: [f64; 3]) -> Vec<(usize, usize, f64)> {
        let lattice = Lattice::orthorhombic(Some(cell)).expect("box");
        let bonds = bonds(&sites(x, z), &lattice, &model(0.1)).expect("pairs");
        bonds
            .iter()
            .map(|bond| (bond.i, bond.j, bond.rho))
            .collect()
    }

    /// Vector from atom `i` to the nearest image of atom `j`.
    fn delta(x: &[f64], i: usize, j: usize, cell: [f64; 3]) -> [f64; 3] {
        mic(pos_of(x, j), pos_of(x, i), Some(cell))
    }

    fn shape_quad(x: &[f64], z: &[u8], c_stab: f64, cell: [f64; 3], v: &[f64]) -> f64 {
        let model = factor(x, z, c_stab, cell, 1.0).expect("model");
        model.quadratic_form(v)
    }

    fn brute_pairs(x: &[f64], z: &[u8], cell: [f64; 3]) -> BTreeSet<(usize, usize)> {
        let sites = sites(x, z);
        let cutoff = reach(&sites, STRETCH_RHO);
        let n = x.len() / 3;
        let mut out = BTreeSet::new();
        for i in 0..n {
            for j in (i + 1)..n {
                let d = delta(x, i, j, cell);
                let r = norm(d);
                if r <= 1e-8 || r > cutoff {
                    continue;
                }
                let r_bohr = r / BOHR;
                let alpha = ALPHA[sites[i].row][sites[j].row];
                let rref = RREF[sites[i].row][sites[j].row];
                let rho = crate::portable::exp(alpha * (rref * rref - r_bohr * r_bohr));
                if rho > STRETCH_RHO {
                    out.insert((i, j));
                }
            }
        }
        out
    }

    #[test]
    fn the_cell_list_matches_the_all_pairs_scan() {
        let mut x = Vec::new();
        for i in 0..12 {
            x.extend_from_slice(&[
                0.4 * (i % 3) as f64,
                0.5 * ((i / 3) % 2) as f64,
                0.3 * (i / 6) as f64,
            ]);
        }
        // A neighbour across the periodic boundary.
        x[0] = 0.05;
        x[3] = 3.95;
        let z = vec![1u8; 12];
        let cell = [4.0, 0.0, 0.0];
        let brute = brute_pairs(&x, &z, cell);
        let list = cell_bonds(&x, &z, cell);
        let got: BTreeSet<_> = list.iter().map(|(i, j, _)| (*i, *j)).collect();
        assert_eq!(list.len(), got.len(), "duplicate cell-list pairs");
        assert_eq!(got, brute);
        assert!(got.contains(&(0, 1)), "periodic pair missing: {got:?}");
    }

    #[test]
    fn the_cell_list_matches_a_periodic_slab() {
        let a = 2.556 * std::f64::consts::SQRT_2;
        let (nx, ny, nz) = (6usize, 6, 3);
        let mut x = Vec::new();
        let basis = [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
        ];
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    for b in basis {
                        let p = [
                            (ix as f64 + b[0]) * a,
                            (iy as f64 + b[1]) * a,
                            (iz as f64 + b[2]) * a,
                        ];
                        let k = x.len() / 3;
                        for (c, v) in p.iter().enumerate() {
                            x.push(v + 0.04 * ((k * 3 + c) as f64 * 1.7).sin());
                        }
                    }
                }
            }
        }
        let z = vec![29u8; x.len() / 3];
        let cell = [nx as f64 * a, ny as f64 * a, 0.0];
        let brute = brute_pairs(&x, &z, cell);
        let list = cell_bonds(&x, &z, cell);
        let got: BTreeSet<_> = list.iter().map(|(i, j, _)| (*i, *j)).collect();
        assert_eq!(list.len(), got.len(), "duplicate pairs");
        if got.len() != brute.len() {
            let missing: Vec<_> = brute.difference(&got).take(3).copied().collect::<Vec<_>>();
            let (i, j) = missing[0];
            let d = delta(&x, i, j, cell);
            let r = norm(d);
            panic!(
                "cell {} brute {} missing {:?} r {r} i {:?} j {:?}",
                got.len(),
                brute.len(),
                missing,
                &x[3 * i..3 * i + 3],
                &x[3 * j..3 * j + 3]
            );
        }
        assert_eq!(got, brute);
    }

    #[test]
    fn a_tight_solve_matches_a_dense_product() {
        let x = [0.0, 0.0, 0.0, 0.74, 0.0, 0.0, 0.2, 0.9, 0.05];
        let z = [1u8, 1, 8];
        let factor = factor(&x, &z, 0.1, [0.0; 3], 1.7).unwrap();
        let rhs = [0.2, -0.1, 0.05, 0.3, 0.0, -0.2, 0.1, 0.4, -0.3];
        let mut q = ndarray::Array1::from(rhs.to_vec());
        assert!(factor.solve_tol(&mut q, 1e-10, 64));
        let mut pv = vec![0.0; 9];
        factor.mul(q.as_slice().unwrap(), &mut pv);
        for i in 0..9 {
            assert!(
                (pv[i] - rhs[i]).abs() < 1e-6,
                "{i}: {} vs {}",
                pv[i],
                rhs[i]
            );
        }
    }

    #[test]
    fn the_loose_solve_stops_inside_its_tolerance() {
        let x = [0.0, 0.0, 0.0, 0.74, 0.0, 0.0, 0.2, 0.9, 0.05];
        let factor = factor(&x, &[1, 1, 8], 0.1, [0.0; 3], 1.0).unwrap();
        let rhs = [0.3, -0.2, 0.1, 0.0, 0.4, -0.1, 0.2, 0.0, -0.3];
        let mut q = ndarray::Array1::from(rhs.to_vec());
        assert!(factor.solve_into(&mut q));
        let mut pv = vec![0.0; rhs.len()];
        factor.mul(q.as_slice().unwrap(), &mut pv);
        let mut r2 = 0.0;
        let mut b2 = 0.0;
        for i in 0..rhs.len() {
            let d = pv[i] - rhs[i];
            r2 += d * d;
            b2 += rhs[i] * rhs[i];
        }
        assert!(
            r2.sqrt() <= SOLVE_RTOL * b2.sqrt() * 1.01,
            "residual {} tol {}",
            r2.sqrt(),
            SOLVE_RTOL * b2.sqrt()
        );
    }

    #[test]
    fn a_bond_is_stiffer_than_a_perpendicular_shift() {
        let x = [0.0, 0.0, 0.0, 0.74, 0.0, 0.0];
        let along = [-1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let perp = [0.0, -1.0, 0.0, 0.0, 1.0, 0.0];
        let qa = shape_quad(&x, &[1, 1], 0.05, [0.0; 3], &along);
        let qp = shape_quad(&x, &[1, 1], 0.05, [0.0; 3], &perp);
        assert!(qa > qp * 2.0, "bond {qa} perp {qp}");
    }

    #[test]
    fn a_lone_atom_solves_as_the_ridge() {
        let x = [0.0, 0.0, 0.0];
        let f = factor(&x, &[1], 2.0, [0.0; 3], 1.0).unwrap();
        let mut q = ndarray::Array1::from(vec![2.0, 0.0, -2.0]);
        assert!(f.solve_into(&mut q));
        assert!((q[0] - 1.0).abs() < 1e-8, "{}", q[0]);
        assert!(q[1].abs() < 1e-8, "{}", q[1]);
        assert!((q[2] + 1.0).abs() < 1e-8, "{}", q[2]);
    }

    #[test]
    fn a_wide_lattice_still_factors() {
        let side = 16usize;
        let n = side * side * side;
        let mut x = Vec::with_capacity(3 * n);
        for iz in 0..side {
            for iy in 0..side {
                for ix in 0..side {
                    x.push(1.2 * ix as f64);
                    x.push(1.2 * iy as f64);
                    x.push(1.2 * iz as f64);
                }
            }
        }
        let f = factor(&x, &[], 0.1, [0.0; 3], 1.0);
        assert!(f.is_some(), "cell-list factor refused {n} atoms");
        let f = f.unwrap();
        let mut q = ndarray::Array1::zeros(x.len());
        q[0] = 1.0;
        q[3] = -0.5;
        assert!(f.solve_into(&mut q));
        assert!(q.iter().all(|v| v.is_finite()));
    }
}
