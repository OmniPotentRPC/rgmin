//! A symmetric matrix in rows of single numbers, for a metric that couples any
//! two coordinates. The sums of its products are compensated.

use std::mem::size_of_val;

use ndarray::Array2;

use super::exec::{Crew, rows_per_piece};
use super::solve::{Spd, VECTOR_PIECE};

/// Compressed rows. `diag` repeats the diagonal.
#[derive(Clone, Debug)]
pub(super) struct Csr {
    pub(super) n: usize,
    pub(super) row_ptr: Vec<usize>,
    pub(super) col_idx: Vec<usize>,
    pub(super) val: Vec<f64>,
    pub(super) diag: Vec<f64>,
}

impl Csr {
    pub(super) fn scale(&mut self, factor: f64) {
        for v in self.val.iter_mut().chain(&mut self.diag) {
            *v *= factor;
        }
    }
}

impl Spd for Csr {
    fn order(&self) -> usize {
        self.n
    }

    fn product(&self, x: &[f64], y: &mut [f64], crew: Crew) {
        // A compensated product takes the time of about four plain ones.
        let rows = rows_per_piece(self.n, 4 * self.val.len());
        crew.pieces(y, rows, |first, y| {
            for (row, y) in (first..).zip(y) {
                let at = self.row_ptr[row]..self.row_ptr[row + 1];
                let columns = self.col_idx[at.clone()].iter().map(|col| x[*col]);
                *y = crate::vecops::dot_iter(self.val[at].iter().copied().zip(columns));
            }
        });
    }

    fn usable(&self) -> bool {
        super::positive(&self.diag)
    }

    fn precondition(&self, r: &[f64], z: &mut [f64], crew: Crew) {
        crew.pieces(z, VECTOR_PIECE, |first, z| {
            for ((z, r), d) in z.iter_mut().zip(&r[first..]).zip(&self.diag[first..]) {
                *z = r / d;
            }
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
        let mut dense = Array2::zeros((self.n, self.n));
        for (row, at) in self.row_ptr.windows(2).enumerate() {
            for k in at[0]..at[1] {
                dense[(row, self.col_idx[k])] = self.val[k];
            }
        }
        dense
    }
}
