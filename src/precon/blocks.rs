//! Symmetric matrices of 3 by 3 blocks, one block row for each free atom.
//!
//! A bonded metric names the blocks of its upper triangle in a [`Pattern`] and
//! adds its terms to an [`Upper`]. The product runs over whole rows, so
//! [`Upper::finish`] writes the lower triangle as the exact transpose of the
//! upper one. The matrix is then symmetric to the last bit, and each entry of a
//! product comes from one row alone, whatever thread computes it. The sums of a
//! row run in a fixed order and fuse no operation, so a product has the same
//! bits on every host.

use std::mem::size_of_val;

use ndarray::Array2;

use super::exec::{Crew, rows_per_piece};
use super::solve::Spd;
use crate::error::{Error, Result};

/// Entries as `block[row][column]`.
pub(crate) type Block = [[f64; 3]; 3];

/// `scale a b^T`.
#[inline]
pub(crate) fn outer(scale: f64, a: [f64; 3], b: [f64; 3]) -> Block {
    a.map(|ak| b.map(|bl| scale * ak * bl))
}

/// `sum += block`.
#[inline]
pub(crate) fn add_to(sum: &mut Block, block: &Block) {
    for (row, add) in sum.iter_mut().zip(block) {
        for (s, v) in row.iter_mut().zip(add) {
            *s += v;
        }
    }
}

/// `sum += factor block`.
#[inline]
pub(crate) fn add_scaled(sum: &mut Block, factor: f64, block: &Block) {
    for (row, add) in sum.iter_mut().zip(block) {
        for (s, v) in row.iter_mut().zip(add) {
            *s += factor * v;
        }
    }
}

/// `block^T`.
#[inline]
pub(crate) fn transposed(b: &Block) -> Block {
    std::array::from_fn(|k| std::array::from_fn(|l| b[l][k]))
}

/// `-block`.
pub(crate) fn negative(block: &Block) -> Block {
    block.map(|row| row.map(|v| -v))
}

/// Least minors that count as more than rounding in a block whose largest
/// diagonal entry is 1.
const RESOLVED: f64 = 1e-12;

/// Upper triangle of the inverse of a symmetric positive definite block, from
/// its cofactors. `None` when the block is not definite, or too close to a
/// singular one for them.
fn invert_spd3(d00: f64, d01: f64, d02: f64, d11: f64, d12: f64, d22: f64) -> Option<[f64; 6]> {
    let largest = d00.max(d11).max(d22);
    let [a, b, c, d, e, f] = [d00, d01, d02, d11, d12, d22].map(|v| v / largest);
    let minor = a * d - b * b;
    let (c00, c01, c02) = (d * f - e * e, c * e - b * f, b * e - c * d);
    let determinant = a * c00 + b * c01 + c * c02;
    if !(largest > 0.0 && a > 0.0 && minor > RESOLVED && determinant > RESOLVED) {
        return None;
    }
    let unit = 1.0 / determinant / largest;
    let inverse = [c00, c01, c02, a * f - c * c, b * c - a * e, minor].map(|v| v * unit);
    inverse.iter().all(|v| v.is_finite()).then_some(inverse)
}

/// The inverse of every diagonal block. A block too close to a singular one has
/// the inverse of its diagonal. `None` when an entry of a diagonal is not
/// positive and finite.
fn inverses(val: &[Block], diagonal: &[usize]) -> Option<Vec<[f64; 6]>> {
    let inverse = |at: &usize| {
        let [[a, b, c], [_, d, e], [_, _, f]] = val[*at];
        let alone = [1.0 / a, 0.0, 0.0, 1.0 / d, 0.0, 1.0 / f];
        super::positive(&[a, d, f]).then(|| invert_spd3(a, b, c, d, e, f).unwrap_or(alone))
    };
    diagonal.iter().map(inverse).collect()
}

/// A row of blocks, held by columns, times the atoms `cols` of `x`.
///
/// Each of the three columns of the blocks has a sum of its own, so three
/// additions run side by side.
fn row_times(blocks: &[Block], cols: &[usize], x: &[[f64; 3]]) -> [f64; 3] {
    let mut sums = Block::default();
    for (block, &col) in blocks.iter().zip(cols) {
        for ((sum, column), factor) in sums.iter_mut().zip(block).zip(x[col]) {
            for (s, entry) in sum.iter_mut().zip(column) {
                *s += entry * factor;
            }
        }
    }
    std::array::from_fn(|a| sums[0][a] + sums[1][a] + sums[2][a])
}

/// The blocks on and above the diagonal, row by row. A row starts with its
/// diagonal block, and its other columns ascend.
pub(crate) struct Pattern {
    row_ptr: Vec<usize>,
    col: Vec<usize>,
}

impl Pattern {
    pub(crate) fn new() -> Self {
        Self {
            row_ptr: vec![0],
            col: Vec::new(),
        }
    }

    /// Appends the row of the next atom. `above` lists its partners with a
    /// higher number in any order, with repeats allowed, and comes back empty.
    pub(crate) fn push(&mut self, above: &mut Vec<usize>) {
        above.sort_unstable();
        above.dedup();
        self.col.push(self.row_ptr.len() - 1);
        self.col.append(above);
        self.row_ptr.push(self.col.len());
    }
}

/// The partners of every atom, noted term by term in any order.
pub(crate) struct Partners {
    above: Vec<Vec<usize>>,
}

impl Partners {
    pub(crate) fn new(atoms: usize) -> Self {
        Self {
            above: vec![Vec::new(); atoms],
        }
    }

    /// Notes that one term holds both atoms.
    pub(crate) fn note(&mut self, s: usize, t: usize) {
        let row = &mut self.above[s.min(t)];
        if row.len() == row.capacity() {
            // Repeats go before the list grows, so its length stays in
            // proportion to the number of partners and not of terms.
            row.sort_unstable();
            row.dedup();
            row.reserve(row.len());
        }
        row.push(s.max(t));
    }

    pub(crate) fn pattern(self) -> Pattern {
        let mut pattern = Pattern::new();
        for mut row in self.above {
            pattern.push(&mut row);
        }
        pattern
    }
}

/// The matrix while its terms are added on and above the diagonal. The blocks
/// below it have their places already and stay zero until [`Upper::finish`].
pub(crate) struct Upper {
    row_ptr: Vec<usize>,
    col: Vec<usize>,
    /// Entries as `val[k][row][column]`.
    val: Vec<Block>,
    /// Place of the diagonal block of every row.
    diagonal: Vec<usize>,
    /// Whether the pattern had a block for every pair so far.
    covered: bool,
}

impl Upper {
    pub(crate) fn new(pattern: Pattern) -> Self {
        let Pattern {
            row_ptr: upper,
            col: above,
        } = pattern;
        let atoms = upper.len() - 1;
        let own = |s: usize| &above[upper[s]..upper[s + 1]];
        let mut row_ptr = vec![0usize; atoms + 1];
        for s in 0..atoms {
            row_ptr[s + 1] += own(s).len();
            for t in &own(s)[1..] {
                row_ptr[t + 1] += 1;
            }
        }
        for s in 0..atoms {
            row_ptr[s + 1] += row_ptr[s];
        }
        // Rows are read in ascending order. Row `s` has then received all of
        // its lower columns, in ascending order, when its own columns follow,
        // and its place no longer moves.
        let mut place = row_ptr[..atoms].to_vec();
        let mut col = vec![0; row_ptr[atoms]];
        for s in 0..atoms {
            col[place[s]..row_ptr[s + 1]].copy_from_slice(own(s));
            for t in &own(s)[1..] {
                col[place[*t]] = s;
                place[*t] += 1;
            }
        }
        Self {
            val: vec![[[0.0; 3]; 3]; col.len()],
            row_ptr,
            col,
            diagonal: place,
            covered: true,
        }
    }

    fn atoms(&self) -> usize {
        self.diagonal.len()
    }

    /// Adds `block` at `(s, t)` and its transpose at `(t, s)`. For `s == t`
    /// both land on the diagonal block. A site at or beyond the number of rows
    /// is a frozen atom and takes nothing. [`Self::finish`] refuses the matrix
    /// when the pattern has no block for a pair.
    pub(crate) fn add_pair(&mut self, s: usize, t: usize, block: &Block) {
        if s.max(t) >= self.atoms() {
            return;
        }
        let diagonal = self.diagonal[s.min(t)];
        if s == t {
            add_to(&mut self.val[diagonal], block);
            add_to(&mut self.val[diagonal], &transposed(block));
            return;
        }
        let above = diagonal + 1..self.row_ptr[s.min(t) + 1];
        let Ok(at) = self.col[above].binary_search(&s.max(t)) else {
            self.covered = false;
            return;
        };
        let sum = &mut self.val[diagonal + 1 + at];
        if s < t {
            add_to(sum, block);
        } else {
            add_to(sum, &transposed(block));
        }
    }

    /// Adds a symmetric `block` at `(s, s)`.
    pub(crate) fn add_diagonal(&mut self, s: usize, block: &Block) {
        if s < self.atoms() {
            add_to(&mut self.val[self.diagonal[s]], block);
        }
    }

    /// Adds `k g g^T`. `g` is the derivative of one coordinate, given for each
    /// of its atoms.
    pub(crate) fn add_term(&mut self, k: f64, g: &[(usize, [f64; 3])]) {
        for (n, (s, at_s)) in g.iter().enumerate() {
            self.add_diagonal(*s, &outer(k, *at_s, *at_s));
            for (t, at_t) in &g[n + 1..] {
                self.add_pair(*s, *t, &outer(k, *at_s, *at_t));
            }
        }
    }

    /// The whole matrix with `shift` added to its diagonal. Refused when a term
    /// held a pair outside the pattern, because the sum then lacks a part of
    /// that term.
    pub(crate) fn finish(self, shift: f64) -> Result<Blocks> {
        if !self.covered {
            return Err(Error::Precon {
                what: "the pattern has no block for a pair of a term",
            });
        }
        let Self {
            row_ptr,
            col,
            mut val,
            diagonal,
            ..
        } = self;
        let mut below = row_ptr.clone();
        for (s, &at) in diagonal.iter().enumerate() {
            let block = &mut val[at];
            for a in 0..3 {
                for b in 0..a {
                    block[a][b] = block[b][a];
                }
                block[a][a] += shift;
            }
            for k in at + 1..row_ptr[s + 1] {
                let t = col[k];
                // The columns of the transpose are the rows of the block.
                val[below[t]] = val[k];
                below[t] += 1;
                val[k] = transposed(&val[k]);
            }
        }
        let inverses = inverses(&val, &diagonal);
        Ok(Blocks {
            row_ptr,
            col,
            val,
            diagonal,
            inverses,
        })
    }
}

/// A symmetric matrix in block rows.
#[derive(Clone, Debug)]
pub(crate) struct Blocks {
    row_ptr: Vec<usize>,
    col: Vec<usize>,
    /// Entries as `val[k][column][row]`: the product takes one column at a
    /// time, three rows together.
    val: Vec<Block>,
    /// Place of the diagonal block of every row.
    diagonal: Vec<usize>,
    /// Upper triangles of the inverses of the diagonal blocks, which
    /// precondition the solves. `None` when an entry of the diagonal is not
    /// positive and finite.
    inverses: Option<Vec<[f64; 6]>>,
}

impl Blocks {
    pub(crate) fn scale(&mut self, factor: f64) {
        for v in self.val.iter_mut().flatten().flatten() {
            *v *= factor;
        }
        let unit = 1.0 / factor;
        for v in self.inverses.iter_mut().flatten().flatten() {
            *v *= unit;
        }
    }
}

impl Spd for Blocks {
    fn order(&self) -> usize {
        3 * self.diagonal.len()
    }

    fn product(&self, x: &[f64], y: &mut [f64], crew: Crew) {
        let x: &[[f64; 3]] = x.as_chunks().0;
        let y: &mut [[f64; 3]] = y.as_chunks_mut().0;
        let rows = rows_per_piece(y.len(), 9 * self.val.len());
        crew.pieces(y, rows, |first, y| {
            for (s, y) in (first..).zip(y) {
                let at = self.row_ptr[s]..self.row_ptr[s + 1];
                *y = row_times(&self.val[at.clone()], &self.col[at], x);
            }
        });
    }

    fn usable(&self) -> bool {
        self.inverses.is_some()
    }

    fn precondition(&self, r: &[f64], z: &mut [f64], crew: Crew) {
        let Some(inverses) = &self.inverses else {
            return;
        };
        let r: &[[f64; 3]] = r.as_chunks().0;
        let z: &mut [[f64; 3]] = z.as_chunks_mut().0;
        let atoms = rows_per_piece(z.len(), 9 * z.len());
        crew.pieces(z, atoms, |first, z| {
            for ((z, r), m) in z.iter_mut().zip(&r[first..]).zip(&inverses[first..]) {
                *z = [
                    m[0] * r[0] + m[1] * r[1] + m[2] * r[2],
                    m[1] * r[0] + m[3] * r[1] + m[4] * r[2],
                    m[2] * r[0] + m[4] * r[1] + m[5] * r[2],
                ];
            }
        });
    }

    fn stored_nonzeros(&self) -> usize {
        9 * self.val.len()
    }

    fn csr_bytes(&self) -> usize {
        size_of_val(self.row_ptr.as_slice())
            + size_of_val(self.col.as_slice())
            + size_of_val(self.val.as_slice())
            + size_of_val(self.diagonal.as_slice())
    }

    fn to_dense(&self) -> Array2<f64> {
        let mut dense = Array2::zeros((self.order(), self.order()));
        for (s, at) in self.row_ptr.windows(2).enumerate() {
            for k in at[0]..at[1] {
                for (b, column) in self.val[k].iter().enumerate() {
                    for (a, v) in column.iter().enumerate() {
                        dense[(3 * s + a, 3 * self.col[k] + b)] = *v;
                    }
                }
            }
        }
        dense
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example() -> Upper {
        let mut pattern = Pattern::new();
        pattern.push(&mut vec![2, 1, 2]);
        pattern.push(&mut vec![3]);
        pattern.push(&mut vec![]);
        pattern.push(&mut vec![]);
        Upper::new(pattern)
    }

    #[test]
    fn a_term_lands_in_both_triangles() {
        let mut upper = example();
        let block = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
        upper.add_pair(0, 2, &block);
        upper.add_pair(3, 1, &block);
        upper.add_pair(1, 1, &block);
        upper.add_diagonal(3, &outer(2.0, [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]));
        // A frozen atom takes nothing.
        upper.add_pair(0, 4, &block);
        upper.add_diagonal(4, &block);
        let full = upper.finish(0.5).expect("matrix");
        let dense = full.to_dense();
        let mut expect = Array2::<f64>::zeros((12, 12));
        for a in 0..3 {
            for b in 0..3 {
                expect[(a, 6 + b)] += block[a][b];
                expect[(6 + b, a)] += block[a][b];
                expect[(9 + a, 3 + b)] += block[a][b];
                expect[(3 + b, 9 + a)] += block[a][b];
                expect[(3 + a, 3 + b)] += block[a][b] + block[b][a];
                expect[(9 + a, 9 + b)] += 2.0 * (a + 1) as f64 * (b + 1) as f64;
            }
        }
        for i in 0..12 {
            expect[(i, i)] += 0.5;
        }
        assert_eq!(dense, expect);
    }

    #[test]
    fn a_term_outside_the_pattern_refuses_the_matrix() {
        let mut upper = example();
        upper.add_pair(2, 3, &[[1.0; 3]; 3]);
        let refused = upper.finish(0.5).unwrap_err();
        assert!(refused.to_string().contains("no block for a pair"));
    }

    /// A diagonally dominant matrix over the pattern of [`example`].
    fn dominant() -> Blocks {
        let mut upper = example();
        for (s, t) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 3), (2, 2), (3, 3)] {
            let block = std::array::from_fn(|a| {
                std::array::from_fn(|b| 1.0 / (1 + s + 2 * t + 3 * a + 5 * b) as f64 - 0.13)
            });
            upper.add_pair(s, t, &block);
        }
        let mut full = upper.finish(4.0).expect("matrix");
        full.scale(1.7);
        full
    }

    #[test]
    fn the_product_is_the_one_of_the_dense_matrix() {
        let full = dominant();
        let dense = full.to_dense();
        let x: Vec<f64> = (0..12).map(|i| ((i * 7) % 11) as f64 / 3.0 - 1.9).collect();
        let mut y = vec![0.0; 12];
        full.product(&x, &mut y, Crew::ALONE);
        for (i, y) in y.iter().enumerate() {
            let terms = || (0..12).map(|j| dense[(i, j)] * x[j]);
            let size: f64 = terms().map(f64::abs).sum();
            assert!((y - terms().sum::<f64>()).abs() <= 12.0 * f64::EPSILON * size);
        }
    }

    #[test]
    fn the_preconditioner_inverts_the_diagonal_blocks() {
        let full = dominant();
        let dense = full.to_dense();
        let r: Vec<f64> = (0..12).map(|i| 0.3 * i as f64 - 1.4).collect();
        let mut z = vec![0.0; 12];
        full.precondition(&r, &mut z, Crew::ALONE);
        for i in 0..12 {
            let atom = 3 * (i / 3);
            let back: f64 = (atom..atom + 3).map(|j| dense[(i, j)] * z[j]).sum();
            assert!((back - r[i]).abs() < 1e-14, "{back} against {}", r[i]);
        }
    }

    #[test]
    fn an_inverse_block_is_definite_or_refused() {
        // One bond with the stiffness `k` on the shift `c`.
        let along = [0.6, 0.0, 0.8];
        let bond = |k: f64, c: f64| -> Block {
            std::array::from_fn(|a| {
                std::array::from_fn(|b| k * (along[a] * along[b]) + if a == b { c } else { 0.0 })
            })
        };
        let inverse = |k: f64, c: f64| Some(inverses(&[bond(k, c)], &[0])?[0]);
        for unit in [1e-160, 1.0, 1e150] {
            let m = inverse(50.0 * unit, 0.1 * unit).expect("definite");
            let compliance = (0.36 * m[0] + 0.96 * m[2] + 0.64 * m[5]) * unit;
            assert!((compliance * 50.1 - 1.0).abs() < 1e-12, "{compliance}");
        }
        // The shift drowns in the rounding of the stiff direction.
        let m = inverse(50.0, 1e-9).expect("positive diagonal");
        assert_eq!(m[2], 0.0);
        assert_eq!(m[3], 1.0 / 1e-9);
        assert!(inverse(0.0, 0.0).is_none());
        assert!(inverse(f64::NAN, 1.0).is_none());
    }

    #[test]
    fn invert_spd3_guard_and_preconditioned_action_are_scale_invariant() {
        let a = [4.0, 1.5, 0.25, 3.0, 0.5, 2.5];
        let rhs = [0.8, -0.4, 0.2];
        let apply_inv = |inv: [f64; 6], b: [f64; 3]| -> [f64; 3] {
            [
                inv[0] * b[0] + inv[1] * b[1] + inv[2] * b[2],
                inv[1] * b[0] + inv[3] * b[1] + inv[4] * b[2],
                inv[2] * b[0] + inv[4] * b[1] + inv[5] * b[2],
            ]
        };
        let inv_ref = invert_spd3(a[0], a[1], a[2], a[3], a[4], a[5]).expect("base SPD block");
        let z_ref = apply_inv(inv_ref, rhs);
        for p in [-40_i32, 40_i32] {
            let s = 2.0_f64.powi(p);
            let inv = invert_spd3(s * a[0], s * a[1], s * a[2], s * a[3], s * a[4], s * a[5])
                .expect("scaled SPD block");
            let z = apply_inv(inv, [s * rhs[0], s * rhs[1], s * rhs[2]]);
            for i in 0..3 {
                let scale = z_ref[i].abs().max(z[i].abs()).max(1.0);
                let tol = 64.0 * f64::EPSILON * scale;
                assert!(
                    (z[i] - z_ref[i]).abs() <= tol,
                    "scale 2^{p}: component {i} drifted {} vs {} (tol {tol})",
                    z[i],
                    z_ref[i]
                );
            }
        }
    }

    #[test]
    fn invert_spd3_rejects_exactly_singular_minor() {
        assert!(
            invert_spd3(1.0, 1.0, 0.0, 1.0, 0.0, 1.0).is_none(),
            "exactly singular leading minor must be rejected"
        );
    }

    /// Positive leading minor below eps*s^2. `minor2 > 0.0` returns Some;
    /// the scale-relative floor returns None.
    #[test]
    fn invert_spd3_rejects_positive_minor_below_scale_floor() {
        assert!(
            invert_spd3(
                0.18939220242941968,
                0.17896518182033547,
                0.0,
                0.1691122226424382,
                0.0,
                0.20499081484829917,
            )
            .is_none(),
            "positive minor below eps*s^2 must be rejected"
        );
    }
}
