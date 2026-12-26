//! The matrix of the exponential metric, `P = A ⊗ I_3`.
//!
//! `A` has one row for each atom. Its product and its preconditioner act on the
//! three Cartesian components together. The sums of a row run in a fixed order
//! and fuse no operation, so a product has the same bits on every host.

use std::mem::size_of_val;
use std::ops::Range;

use ndarray::Array2;

use super::ExpPcKind;
use super::exec::{Crew, rows_per_piece};
use super::solve::{Spd, VECTOR_PIECE};

/// Atoms in one diagonal block of the incomplete factorization.
const IC_BLOCK_ATOMS: usize = 1024;

/// Pairs whose distances or weights are worth another thread.
pub(super) const PAIR_PIECE: usize = 2_048;

/// `(i, j, r)` with `i < j`.
pub(super) type BondRow = (usize, usize, f64);
/// `(atom, r)` for a bond to an atom outside of the matrix.
pub(super) type AnchorRow = (usize, f64);

/// `A` in compressed rows.
#[derive(Clone, Debug)]
pub(super) struct ScalarCsr {
    row_ptr: Vec<usize>,
    col_idx: Vec<u32>,
    val: Vec<f64>,
    diag: Vec<f64>,
    /// Incomplete factors of the diagonal blocks of [`IC_BLOCK_ATOMS`] atoms.
    /// `None` preconditions with the diagonal.
    factors: Option<Vec<Factor>>,
}

impl ScalarCsr {
    /// The matrix with `shift` on the diagonal, where every bond adds its
    /// `weight` to the diagonal of its atoms and takes it off between them. The
    /// `pairs` ascend. An anchor adds to the diagonal alone.
    pub(super) fn assemble(
        atoms: usize,
        pairs: &[BondRow],
        anchors: &[AnchorRow],
        shift: f64,
        weight: impl Fn(f64) -> f64 + Sync,
        pc: ExpPcKind,
        crew: Crew,
    ) -> Self {
        let mut weights = vec![0.0; pairs.len()];
        crew.pieces(&mut weights, PAIR_PIECE, |first, weights| {
            for (w, (_, _, r)) in weights.iter_mut().zip(&pairs[first..]) {
                *w = weight(*r);
            }
        });
        let mut diag = vec![shift; atoms];
        let mut row_ptr = vec![0usize; atoms + 1];
        let mut below = vec![0usize; atoms];
        for (&(i, j, _), w) in pairs.iter().zip(&weights) {
            diag[i] += w;
            diag[j] += w;
            row_ptr[i + 1] += 1;
            row_ptr[j + 1] += 1;
            below[j] += 1;
        }
        for &(atom, r) in anchors {
            diag[atom] += weight(r);
        }
        for i in 0..atoms {
            row_ptr[i + 1] += row_ptr[i] + 1;
        }
        // A row holds its lower columns, the diagonal and its upper columns. The
        // pairs ascend, so both groups are filled in ascending order.
        let diagonal: Vec<usize> = (0..atoms).map(|i| row_ptr[i] + below[i]).collect();
        let mut col_idx = vec![0u32; row_ptr[atoms]];
        let mut val = vec![0.0; row_ptr[atoms]];
        for (i, &at) in diagonal.iter().enumerate() {
            col_idx[at] = i as u32;
            val[at] = diag[i];
        }
        let mut lower = row_ptr[..atoms].to_vec();
        let mut upper: Vec<usize> = diagonal.iter().map(|at| at + 1).collect();
        for (&(i, j, _), w) in pairs.iter().zip(&weights) {
            for (next, col) in [(&mut upper[i], j), (&mut lower[j], i)] {
                col_idx[*next] = col as u32;
                val[*next] = -w;
                *next += 1;
            }
        }
        let mut matrix = Self {
            row_ptr,
            col_idx,
            val,
            diag,
            factors: None,
        };
        if pc == ExpPcKind::BlockIc0 {
            let factors = crew.map(atoms.div_ceil(IC_BLOCK_ATOMS), |block| {
                let first = block * IC_BLOCK_ATOMS;
                let rows = first..(first + IC_BLOCK_ATOMS).min(atoms);
                Factor::new(&matrix, &diagonal, rows)
            });
            matrix.factors = factors.into_iter().collect();
        }
        matrix
    }

    pub(super) fn scale(&mut self, factor: f64) {
        for v in self.val.iter_mut().chain(&mut self.diag) {
            *v *= factor;
        }
        let root = factor.sqrt();
        for part in self.factors.iter_mut().flatten() {
            for v in &mut part.val {
                *v *= root as f32;
            }
            for v in &mut part.inv_d {
                *v /= root;
            }
        }
    }
}

impl Spd for ScalarCsr {
    fn order(&self) -> usize {
        3 * self.diag.len()
    }

    fn product(&self, x: &[f64], y: &mut [f64], crew: Crew) {
        let x: &[[f64; 3]] = x.as_chunks().0;
        let y: &mut [[f64; 3]] = y.as_chunks_mut().0;
        let rows = rows_per_piece(y.len(), 3 * self.val.len());
        crew.pieces(y, rows, |first, y| {
            for (row, y) in (first..).zip(y) {
                let at = self.row_ptr[row]..self.row_ptr[row + 1];
                let mut sum = [0.0; 3];
                for (v, col) in self.val[at.clone()].iter().zip(&self.col_idx[at]) {
                    for (s, x) in sum.iter_mut().zip(x[*col as usize]) {
                        *s += v * x;
                    }
                }
                *y = sum;
            }
        });
    }

    fn usable(&self) -> bool {
        super::positive(&self.diag)
    }

    fn precondition(&self, r: &[f64], z: &mut [f64], crew: Crew) {
        let r: &[[f64; 3]] = r.as_chunks().0;
        let z: &mut [[f64; 3]] = z.as_chunks_mut().0;
        let Some(factors) = &self.factors else {
            crew.pieces(z, VECTOR_PIECE / 3, |first, z| {
                for ((z, r), d) in z.iter_mut().zip(&r[first..]).zip(&self.diag[first..]) {
                    let inverse = 1.0 / d;
                    *z = r.map(|v| v * inverse);
                }
            });
            return;
        };
        crew.pieces(z, IC_BLOCK_ATOMS, |first, z| {
            factors[first / IC_BLOCK_ATOMS].solve(&r[first..first + z.len()], z);
        });
    }

    fn stored_nonzeros(&self) -> usize {
        self.val.len()
    }

    fn csr_bytes(&self) -> usize {
        size_of_val(self.row_ptr.as_slice())
            + size_of_val(self.col_idx.as_slice())
            + size_of_val(self.val.as_slice())
            + size_of_val(self.diag.as_slice())
    }

    fn to_dense(&self) -> Array2<f64> {
        let mut dense = Array2::zeros((self.order(), self.order()));
        for (row, at) in self.row_ptr.windows(2).enumerate() {
            for k in at[0]..at[1] {
                for x in 0..3 {
                    dense[(3 * row + x, 3 * self.col_idx[k] as usize + x)] = self.val[k];
                }
            }
        }
        dense
    }
}

/// Zero-fill incomplete Cholesky factor `L` of one diagonal block of atoms.
///
/// The entries below the diagonal are single precision. The factor only shapes
/// the residual of the conjugate gradients, and it stays symmetric and definite
/// whatever its entries are rounded to.
#[derive(Clone, Debug)]
struct Factor {
    row_ptr: Vec<usize>,
    /// Columns below the diagonal, counted from the first atom of the block.
    col_idx: Vec<u16>,
    val: Vec<f32>,
    /// Reciprocals of the diagonal of `L`.
    inv_d: Vec<f64>,
}

impl Factor {
    /// Factors the rows and columns `atoms` of `a`. `diagonal` holds the place of
    /// the diagonal entry of every row. `None` when a pivot is not positive.
    fn new(a: &ScalarCsr, diagonal: &[usize], atoms: Range<usize>) -> Option<Self> {
        let first = atoms.start;
        // Entries of a row below the diagonal and inside of the block.
        let inside = |row: usize| {
            let lower = a.row_ptr[row]..diagonal[row];
            let before = a.col_idx[lower.clone()].partition_point(|col| (*col as usize) < first);
            lower.start + before..lower.end
        };
        let entries = atoms.clone().map(|row| inside(row).len()).sum();
        let mut factor = Self {
            row_ptr: Vec::with_capacity(atoms.len() + 1),
            col_idx: Vec::with_capacity(entries),
            val: Vec::with_capacity(entries),
            inv_d: Vec::with_capacity(atoms.len()),
        };
        factor.row_ptr.push(0);
        // The row in work by columns, zero everywhere else.
        let mut row = vec![0.0; atoms.len()];
        for atom in atoms {
            let start = factor.col_idx.len();
            for k in inside(atom) {
                let col = a.col_idx[k] as usize - first;
                row[col] = a.val[k];
                factor.col_idx.push(col as u16);
            }
            for k in start..factor.col_idx.len() {
                let col = usize::from(factor.col_idx[k]);
                let mut known = 0.0;
                for (c, l) in factor.row(col) {
                    known += row[c] * l;
                }
                let entry = ((row[col] - known) * factor.inv_d[col]) as f32;
                if !entry.is_finite() {
                    return None;
                }
                factor.val.push(entry);
                row[col] = f64::from(entry);
            }
            let mut pivot = a.diag[atom];
            for col in &factor.col_idx[start..] {
                let entry = std::mem::take(&mut row[usize::from(*col)]);
                pivot -= entry * entry;
            }
            if !(pivot.is_finite() && pivot > 0.0) {
                return None;
            }
            factor.inv_d.push(1.0 / pivot.sqrt());
            factor.row_ptr.push(factor.col_idx.len());
        }
        Some(factor)
    }

    /// The columns and entries of a row below the diagonal.
    fn row(&self, row: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let at = self.row_ptr[row]..self.row_ptr[row + 1];
        let columns = self.col_idx[at.clone()].iter().map(|c| usize::from(*c));
        columns.zip(self.val[at].iter().map(|v| f64::from(*v)))
    }

    /// `z = (L L^T)^-1 r` for the three components of every atom.
    fn solve(&self, r: &[[f64; 3]], z: &mut [[f64; 3]]) {
        for row in 0..z.len() {
            let mut rest = r[row];
            for (col, l) in self.row(row) {
                for (rest, z) in rest.iter_mut().zip(z[col]) {
                    *rest -= l * z;
                }
            }
            z[row] = rest.map(|v| v * self.inv_d[row]);
        }
        for row in (0..z.len()).rev() {
            let own = z[row].map(|v| v * self.inv_d[row]);
            z[row] = own;
            for (col, l) in self.row(row) {
                for (z, own) in z[col].iter_mut().zip(own) {
                    *z -= l * own;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ring of `atoms` with bonds to the next four atoms and one anchor.
    fn ring(atoms: usize, pc: ExpPcKind) -> ScalarCsr {
        let mut pairs: Vec<BondRow> = (0..atoms)
            .flat_map(|i| (1..5).map(move |d| (i, (i + d) % atoms, 1.0 + 0.3 * d as f64)))
            .map(|(i, j, r)| (i.min(j), i.max(j), r))
            .collect();
        pairs.sort_by_key(|(i, j, _)| (*i, *j));
        let weight = |r: f64| crate::portable::exp(-r);
        ScalarCsr::assemble(atoms, &pairs, &[(2, 1.1)], 0.05, weight, pc, Crew::ALONE)
    }

    #[test]
    fn the_product_is_the_one_of_the_dense_matrix() {
        let matrix = ring(11, ExpPcKind::Jacobi);
        assert_eq!(matrix.stored_nonzeros(), 11 + 2 * 44);
        let dense = matrix.to_dense();
        let n = matrix.order();
        let x: Vec<f64> = (0..n).map(|i| ((i * 7) % 13) as f64 / 5.0 - 1.1).collect();
        let mut y = vec![0.0; n];
        matrix.product(&x, &mut y, Crew::ALONE);
        for (i, y) in y.iter().enumerate() {
            let terms = || (0..n).map(|j| dense[(i, j)] * x[j]);
            let size: f64 = terms().map(f64::abs).sum();
            assert!((y - terms().sum::<f64>()).abs() <= n as f64 * f64::EPSILON * size);
            for j in 0..i {
                assert_eq!(dense[(i, j)], dense[(j, i)]);
            }
        }
    }

    #[test]
    fn the_factor_reproduces_the_matrix_on_its_pattern() {
        let matrix = ring(40, ExpPcKind::BlockIc0);
        let factors = matrix.factors.as_ref().expect("definite blocks");
        assert_eq!(factors.len(), 1);
        let mut l = Array2::<f64>::zeros((40, 40));
        for i in 0..40 {
            l[(i, i)] = 1.0 / factors[0].inv_d[i];
            for (j, v) in factors[0].row(i) {
                l[(i, j)] = v;
            }
        }
        let product = l.dot(&l.t());
        let dense = matrix.to_dense();
        for i in 0..40 {
            for j in 0..=i {
                if dense[(3 * i, 3 * j)] != 0.0 {
                    let off = (product[(i, j)] - dense[(3 * i, 3 * j)]).abs();
                    assert!(off < 1e-6, "{i} {j}: {off}");
                }
            }
        }
        // The two triangular solves invert that product.
        let r: Vec<f64> = (0..120).map(|i| ((i * 5) % 9) as f64 - 4.0).collect();
        let mut z = vec![0.0; 120];
        matrix.precondition(&r, &mut z, Crew::ALONE);
        for (i, r) in r.iter().enumerate() {
            let back: f64 = (0..40)
                .map(|j| product[(i / 3, j)] * z[3 * j + i % 3])
                .sum();
            assert!((back - r).abs() < 1e-12, "{i}: {back} against {r}");
        }
    }

    #[test]
    fn a_scaled_matrix_keeps_its_preconditioner() {
        for pc in [ExpPcKind::BlockIc0, ExpPcKind::Jacobi] {
            let plain = ring(17, pc);
            let mut scaled = plain.clone();
            scaled.scale(2.5);
            let r: Vec<f64> = (0..51).map(|i| (i % 7) as f64 - 3.0).collect();
            let (mut one, mut two) = (vec![0.0; 51], vec![0.0; 51]);
            plain.precondition(&r, &mut one, Crew::ALONE);
            scaled.precondition(&r, &mut two, Crew::ALONE);
            for (one, two) in one.iter().zip(&two) {
                assert!((one - 2.5 * two).abs() < 1e-6 * one.abs().max(1.0));
            }
        }
    }
}
