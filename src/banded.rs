//! Log-determinant and inertia of a banded symmetric matrix that is positive
//! definite except for a small block.
//!
//! The Hessian of an action in a frequency basis has this shape. The high
//! frequencies couple within a band and are positive definite. The few
//! negative and soft directions sit among the low frequencies, and the
//! constraint vectors of a bordered determinant couple to every row. Order the
//! rows so that the low frequencies come last, and store the rows that couple
//! to everything as a dense border:
//!
//! ```text
//!     [ H   C ]
//! A = [       ],      S = L - Cᵀ H⁻¹ C,
//!     [ Cᵀ  L ]
//!
//! log|det A| = log det H + log|det S|,      In(A) = In(H) + In(S).
//! ```
//!
//! The second line is the block factorization of `A` and Haynsworth's inertia
//! additivity (Haynsworth 1968). [`BandedSymmetric::eliminate`] removes `H` by
//! a Cholesky factorization, which creates no entry outside the envelope of the
//! rows (Jennings 1966). It needs no pivoting, and it stops at the first pivot
//! that is not positive. A finished elimination therefore shows that `H` is
//! positive definite up to the backward error of the factorization (Higham
//! 2002, Section 10.1), so every negative eigenvalue of `A` is one of `S`. The
//! block `S` is small and dense and goes to [`BunchKaufman`], which pivots.
//!
//! # Cost
//!
//! With `n` rows of half-bandwidth `b` the elimination costs about `n b²`
//! operations against `n³ / 3` for a dense factorization.
//! [`elimination_flops`](crate::banded::elimination_flops) counts them for a
//! given envelope. Columns are eliminated in panels of
//! [`BandedOptions::panel`], and each panel updates the rows behind it by
//! matrix products. The panel width changes the result by rounding only. The
//! matrix products come from `matrixmultiply`, whose kernel depends on the
//! processor, so the last bits do too.
//!
//! # Choice of method
//!
//! A band factorization with symmetric pivoting over all rows needs no
//! knowledge of where the negative directions are, but its interchanges widen
//! the band, and keeping them inside a bounded band takes an extra reduction
//! after every pivot (Irony and Toledo 2006). Here the caller knows a small
//! set of rows that contains them. Pivoting is confined to that set, and a
//! wrong guess is an error, not a wrong inertia.
//!
//! References:
//! - E. V. Haynsworth, *Determination of the inertia of a partitioned
//!   Hermitian matrix*, Linear Algebra Appl. 1 (1968) 73--81,
//!   <https://doi.org/10.1016/0024-3795(68)90050-5>.
//! - A. Jennings, *A compact storage scheme for the solution of symmetric
//!   linear simultaneous equations*, Comput. J. 9 (1966) 281--285,
//!   <https://doi.org/10.1093/comjnl/9.3.281>.
//! - N. J. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed.,
//!   SIAM, 2002, <https://doi.org/10.1137/1.9780898718027>.
//! - J. R. Bunch and L. Kaufman, *Some stable methods for calculating inertia
//!   and solving symmetric linear systems*, Math. Comp. 31 (1977) 163--179,
//!   <https://doi.org/10.1090/S0025-5718-1977-0428694-0>.
//! - D. Irony and S. Toledo, *The snap-back pivoting method for symmetric
//!   banded indefinite matrices*, SIAM J. Matrix Anal. Appl. 28 (2006)
//!   398--424, <https://doi.org/10.1137/040610106>.
//!
//! A ring of `n` sites with diagonal `2 cos θ` and neighbour coupling `-1` has
//! determinant `2 cos(n θ) - 2` and one negative eigenvalue for
//! `0 < θ < 2π / n`. The last site closes the ring and goes into the border:
//!
//! ```
//! use rgmin::banded::{BandedOptions, BandedSymmetric};
//!
//! let (n, theta) = (40_usize, 0.05_f64);
//! let reach: Vec<usize> = (0..n - 1).map(|i| (i + 2).min(n - 1)).collect();
//! let mut ring = BandedSymmetric::zeros(&reach, 1, &BandedOptions::default()).unwrap();
//! for i in 0..n - 1 {
//!     let row = ring.row_mut(i);
//!     row[0] = 2.0 * theta.cos();
//!     if let Some(next) = row.get_mut(1) {
//!         *next = -1.0;
//!     }
//! }
//! let last = ring.border_mut(0);
//! last[0] = -1.0;
//! last[n - 2] = -1.0;
//! ring.corner_mut()[0] = 2.0 * theta.cos();
//!
//! let det = ring.log_det(n - 1).unwrap();
//! let exact = (2.0 - 2.0 * (n as f64 * theta).cos()).ln();
//! assert!((det.log_abs_det - exact).abs() < 1e-11);
//! assert_eq!((det.negative, det.positive), (1, n - 1));
//! ```

use ndarray::linalg::general_mat_mul;
use ndarray::{ArrayView2, ArrayViewMut2, Axis, ShapeBuilder, s};
use thiserror::Error;

use crate::newton::{BunchKaufman, LdlError};
use crate::vecops::{Acc, axpy_slice, scale_slice};

/// Rows of the trailing block that one matrix product updates. Large enough
/// for the packed kernel, small enough that the square on the diagonal, of
/// which half is thrown away, stays a small part of the work. Of 48, 96 and
/// 192 rows, 48 was fastest for half-bandwidths of 250 and 450 with the
/// default panel.
const STRIP: usize = 48;

/// Controls of the elimination. Chain the `with_*` setters after `default()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct BandedOptions {
    /// Columns eliminated between two matrix products. The default is 32.
    pub panel: usize,
}

impl Default for BandedOptions {
    fn default() -> Self {
        Self { panel: 32 }
    }
}

with_setters!(BandedOptions {
    with_panel => panel: val usize,
});

/// A banded matrix that could not be built or factored.
#[derive(Clone, Copy, Debug, PartialEq, Error)]
#[non_exhaustive]
pub enum BandedError {
    /// The envelope is not one: `reach[row]` is at most `row`, above the
    /// number of rows, or below `reach[row - 1]`.
    #[error("row {row} of the envelope ends at column {reach}")]
    Envelope {
        /// Row index.
        row: usize,
        /// Column the row ends before.
        reach: usize,
    },
    /// An option is outside its range.
    #[error("banded options: {what}")]
    InvalidOption {
        /// What was refused.
        what: &'static str,
    },
    /// More rows were asked for than there are.
    #[error("{asked} rows were asked for, the matrix has {available}")]
    Rows {
        /// Rows to eliminate, or probe rows.
        asked: usize,
        /// Rows that exist.
        available: usize,
    },
    /// The leading block is not positive definite. The first `column` columns
    /// are, so an elimination of `column` rows succeeds.
    #[error("pivot {pivot:e} of column {column} is not positive")]
    NotPositiveDefinite {
        /// Column of the pivot.
        column: usize,
        /// Its value.
        pivot: f64,
    },
    /// A pivot is NaN or infinite.
    #[error("the pivot of column {column} is not finite")]
    NonFinite {
        /// Column of the pivot.
        column: usize,
    },
    /// The dense remainder could not be factored.
    #[error(transparent)]
    Remainder(#[from] LdlError),
}

/// Upper triangle of a symmetric matrix with a variable band and a dense
/// border.
///
/// Row `i` of the band holds the columns `i..reach[i]`, with `reach` not
/// decreasing. Border rows follow the banded rows. Each one holds a full row
/// of couplings to the band, and the square `corner` couples them to each
/// other.
#[derive(Clone, Debug)]
pub struct BandedSymmetric {
    reach: Vec<usize>,
    panel: usize,
    /// Entry `(i, j)` of the band sits at `i * stride + j - i`. A block of
    /// rows and columns above the diagonal is then a matrix with row stride
    /// `stride - 1`.
    stride: usize,
    band: Vec<f64>,
    borders: usize,
    /// One row of length `reach.len()` per border row.
    border: Vec<f64>,
    corner: Vec<f64>,
}

impl BandedSymmetric {
    /// A zero matrix with the envelope `reach` and `borders` dense rows.
    pub fn zeros(
        reach: &[usize],
        borders: usize,
        options: &BandedOptions,
    ) -> Result<Self, BandedError> {
        let rows = reach.len();
        if options.panel == 0 {
            return Err(BandedError::InvalidOption {
                what: "panel must be positive",
            });
        }
        let mut before = 0;
        for (row, &end) in reach.iter().enumerate() {
            if end <= row || end > rows || end < before {
                return Err(BandedError::Envelope { row, reach: end });
            }
            before = end;
        }
        // A panel reads its rows out to the end of its last one.
        let stride = (0..rows)
            .step_by(options.panel)
            .map(|first| reach[(first + options.panel).min(rows) - 1] - first)
            .max()
            .unwrap_or(1);
        Ok(Self {
            reach: reach.to_vec(),
            panel: options.panel,
            stride,
            band: vec![0.0; rows * stride],
            borders,
            border: vec![0.0; borders * rows],
            corner: vec![0.0; borders * borders],
        })
    }

    /// Number of banded rows.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.reach.len()
    }

    /// Number of border rows.
    #[must_use]
    pub fn borders(&self) -> usize {
        self.borders
    }

    /// Entries `(row, row)` to `(row, reach[row] - 1)`.
    ///
    /// # Panics
    ///
    /// When `row` is not a banded row.
    pub fn row_mut(&mut self, row: usize) -> &mut [f64] {
        let width = self.reach[row] - row;
        &mut self.band[row * self.stride..][..width]
    }

    /// Couplings of one border row to all banded rows.
    ///
    /// # Panics
    ///
    /// When `border` is not a border row.
    pub fn border_mut(&mut self, border: usize) -> &mut [f64] {
        let rows = self.reach.len();
        &mut self.border[border * rows..(border + 1) * rows]
    }

    /// Row-major couplings between the border rows. Only the diagonal and the
    /// entries above it are read.
    pub fn corner_mut(&mut self) -> &mut [f64] {
        &mut self.corner
    }

    /// `log|det A|` and the inertia, with the first `leading` rows eliminated
    /// by Cholesky and the others factored as a dense matrix.
    ///
    /// The first `leading` rows must be positive definite. The remainder has
    /// `rows() - leading + borders()` rows.
    pub fn log_det(self, leading: usize) -> Result<BandedLogDet, BandedError> {
        self.eliminate(leading)?.log_det(0)
    }

    /// Eliminate the first `leading` rows and return the Schur complement of
    /// the others.
    pub fn eliminate(mut self, leading: usize) -> Result<LeadingElimination, BandedError> {
        let rows = self.reach.len();
        if leading > rows {
            return Err(BandedError::Rows {
                asked: leading,
                available: rows,
            });
        }
        let mut log_det = Acc::new();
        let mut square = vec![0.0; STRIP * STRIP];
        let mut first = 0;
        while first < leading {
            let last = (first + self.panel).min(leading);
            self.factor_panel(first, last, &mut log_det)?;
            self.update_band(first, last, &mut square)?;
            self.update_border(first, last)?;
            first = last;
        }
        self.remainder(leading, log_det.value())
    }

    /// Factor columns `first..last` within the panel and scale their rows, so
    /// that row `p` holds row `p` of the Cholesky factor.
    fn factor_panel(
        &mut self,
        first: usize,
        last: usize,
        log_det: &mut Acc,
    ) -> Result<(), BandedError> {
        let (rows, stride) = (self.reach.len(), self.stride);
        for p in first..last {
            let end = self.reach[p];
            let (done, open) = self.band.split_at_mut((p + 1) * stride);
            let row = &mut done[p * stride..][..end - p];
            let pivot = row[0];
            if !pivot.is_finite() {
                return Err(BandedError::NonFinite { column: p });
            }
            if pivot <= 0.0 {
                return Err(BandedError::NotPositiveDefinite { column: p, pivot });
            }
            log_det.add(rgsafemath_core::ln_certified(pivot));
            let root = pivot.sqrt();
            row[0] = root;
            scale_slice(root.recip(), &mut row[1..]);
            let inside = last.min(end);
            for i in p + 1..inside {
                let below = &mut open[(i - p - 1) * stride..][..end - i];
                axpy_slice(-row[i - p], &row[i - p..], below);
            }
            for line in self.border.chunks_exact_mut(rows) {
                line[p] /= root;
                axpy_slice(-line[p], &row[1..inside - p], &mut line[p + 1..inside]);
            }
        }
        Ok(())
    }

    /// Subtract the outer product of the factored rows `first..last` from the
    /// banded rows behind them.
    fn update_band(
        &mut self,
        first: usize,
        last: usize,
        square: &mut [f64],
    ) -> Result<(), BandedError> {
        let end = self.reach[last - 1];
        let stride = self.stride;
        let (done, open) = self.band.split_at_mut(last * stride);
        let factor = |from: usize, to: usize| {
            block(
                &done[first * stride + from - first..],
                last - first,
                to - from,
                stride,
            )
        };
        let mut top = last;
        while top < end {
            let bottom = (top + STRIP).min(end);
            let size = bottom - top;
            let left = factor(top, bottom)?;
            let square = &mut square[..size * size];
            let mut product =
                ArrayViewMut2::from_shape((size, size), &mut *square).map_err(|_| {
                    BandedError::InvalidOption {
                        what: "scratch square shape mismatch",
                    }
                })?;
            general_mat_mul(1.0, &left.t(), &left, 0.0, &mut product);
            for (i, line) in square.chunks_exact(size).enumerate() {
                let row = &mut open[(top - last + i) * stride..][..size - i];
                axpy_slice(-1.0, &line[i..], row);
            }
            if bottom < end {
                let start = (top - last) * stride + size;
                let mut target = block_mut(&mut open[start..], size, end - bottom, stride)?;
                let right = factor(bottom, end)?;
                general_mat_mul(-1.0, &left.t(), &right, 1.0, &mut target);
            }
            top = bottom;
        }
        Ok(())
    }

    /// The same update for the border rows, behind the panel.
    fn update_border(&mut self, first: usize, last: usize) -> Result<(), BandedError> {
        let end = self.reach[last - 1];
        if self.borders == 0 || end == last {
            return Ok(());
        }
        let stride = self.stride;
        let factor = block(
            &self.band[first * stride + last - first..],
            last - first,
            end - last,
            stride,
        )?;
        let border = ArrayViewMut2::from_shape((self.borders, self.reach.len()), &mut self.border)
            .map_err(|_| BandedError::InvalidOption {
                what: "border storage shape mismatch",
            })?;
        let (done, mut open) = border.split_at(Axis(1), last);
        general_mat_mul(
            -1.0,
            &done.slice(s![.., first..]),
            &factor,
            1.0,
            &mut open.slice_mut(s![.., ..end - last]),
        );
        Ok(())
    }

    /// Collect what is left behind `leading` eliminated rows.
    fn remainder(
        mut self,
        leading: usize,
        log_det: f64,
    ) -> Result<LeadingElimination, BandedError> {
        let rows = self.reach.len();
        let banded = rows - leading;
        let order = banded + self.borders;
        let mut schur = vec![0.0; order * order];
        let mut put = |i: usize, j: usize, value: f64| {
            schur[i * order + j] = value;
            schur[j * order + i] = value;
        };
        for i in 0..banded {
            let row = leading + i;
            let entries = &self.band[row * self.stride..][..self.reach[row] - row];
            for (offset, &value) in entries.iter().enumerate() {
                put(i, i + offset, value);
            }
        }
        if self.borders > 0 {
            let border =
                ArrayView2::from_shape((self.borders, rows), &self.border).map_err(|_| {
                    BandedError::InvalidOption {
                        what: "border storage shape mismatch",
                    }
                })?;
            let done = border.slice(s![.., ..leading]);
            let mut corner =
                ArrayViewMut2::from_shape((self.borders, self.borders), &mut self.corner).map_err(
                    |_| BandedError::InvalidOption {
                        what: "corner storage shape mismatch",
                    },
                )?;
            general_mat_mul(-1.0, &done, &done.t(), 1.0, &mut corner);
            for b in 0..self.borders {
                for i in 0..banded {
                    put(i, banded + b, border[(b, leading + i)]);
                }
                for c in b..self.borders {
                    put(banded + b, banded + c, corner[(b, c)]);
                }
            }
        }
        Ok(LeadingElimination {
            leading,
            log_det,
            order,
            schur,
        })
    }
}

/// `rows x columns` block above the diagonal whose first entry is `entries[0]`.
fn block(
    entries: &[f64],
    rows: usize,
    columns: usize,
    stride: usize,
) -> Result<ArrayView2<'_, f64>, BandedError> {
    ArrayView2::from_shape((rows, columns).strides((stride - 1, 1)), entries).map_err(|_| {
        BandedError::InvalidOption {
            what: "band block lies outside storage",
        }
    })
}

/// [`block`] for writing. A block that starts right of the diagonal of its
/// first row is at most `stride - 1` columns wide, so its rows do not overlap.
fn block_mut(
    entries: &mut [f64],
    rows: usize,
    columns: usize,
    stride: usize,
) -> Result<ArrayViewMut2<'_, f64>, BandedError> {
    ArrayViewMut2::from_shape((rows, columns).strides((stride - 1, 1)), entries).map_err(|_| {
        BandedError::InvalidOption {
            what: "band block lies outside storage",
        }
    })
}

/// A positive definite leading block after its elimination, and the Schur
/// complement of the other rows.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct LeadingElimination {
    /// Eliminated rows.
    pub leading: usize,
    /// `log det H` of the eliminated block.
    pub log_det: f64,
    /// Rows of the Schur complement: the banded rows that are left, then the
    /// border rows.
    pub order: usize,
    /// The Schur complement, row-major with both triangles.
    pub schur: Vec<f64>,
}

impl LeadingElimination {
    /// Factor the Schur complement and complete the log-determinant.
    ///
    /// The last `probes` rows are not part of the matrix. With `A` the matrix
    /// without them, `B` their couplings to `A` and `P` their own block, they
    /// return [`BandedLogDet::complement`] `= P - Bᵀ A⁻¹ B`. Border rows with a
    /// zero corner therefore read off blocks of the inverse without a solve
    /// with the full matrix.
    pub fn log_det(self, probes: usize) -> Result<BandedLogDet, BandedError> {
        let Self {
            leading,
            log_det,
            order,
            schur,
        } = self;
        let Some(kept) = order.checked_sub(probes) else {
            return Err(BandedError::Rows {
                asked: probes,
                available: order,
            });
        };
        if kept == 0 {
            return Ok(BandedLogDet {
                log_abs_det: log_det,
                negative: 0,
                positive: leading,
                ambiguous: 0,
                remaining: None,
                complement: schur,
            });
        }
        let part = |rows: std::ops::Range<usize>, columns: std::ops::Range<usize>| -> Vec<f64> {
            rows.flat_map(|i| &schur[i * order + columns.start..i * order + columns.end])
                .copied()
                .collect()
        };
        let factor = BunchKaufman::factor(&part(0..kept, 0..kept), kept)?;
        let inertia = factor.inertia_with_backward_bound()?;
        let mut complement = part(kept..order, kept..order);
        if probes > 0 {
            let coupling = part(0..kept, kept..order);
            let mut solved = coupling.clone();
            factor.solve_in_place(&mut solved, probes)?;
            let shape = (kept, probes);
            let coupling = ArrayView2::from_shape(shape, &coupling).map_err(|_| {
                BandedError::InvalidOption {
                    what: "coupling block shape mismatch",
                }
            })?;
            let solved =
                ArrayView2::from_shape(shape, &solved).map_err(|_| BandedError::InvalidOption {
                    what: "solved block shape mismatch",
                })?;
            let mut target =
                ArrayViewMut2::from_shape((probes, probes), &mut complement).map_err(|_| {
                    BandedError::InvalidOption {
                        what: "complement block shape mismatch",
                    }
                })?;
            general_mat_mul(-1.0, &coupling.t(), &solved, 1.0, &mut target);
        }
        let mut total = Acc::from_value(log_det);
        total.add(factor.log_abs_det());
        Ok(BandedLogDet {
            log_abs_det: total.value(),
            negative: inertia.negative,
            positive: leading + inertia.positive,
            ambiguous: inertia.ambiguous_pivots,
            remaining: Some(factor),
            complement,
        })
    }
}

/// Log-determinant and inertia of a [`BandedSymmetric`] matrix.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct BandedLogDet {
    /// `log|det A|`, minus infinity for a singular matrix.
    pub log_abs_det: f64,
    /// Negative eigenvalues of `A`.
    pub negative: usize,
    /// Positive eigenvalues of `A`.
    pub positive: usize,
    /// Eigenvalues of the pivot blocks of the dense remainder whose enclosure
    /// contains zero.
    ///
    /// Zero here does not certify the counts. The enclosures cover the pivots
    /// as computed and not the backward error of the two factorizations, so a
    /// singular matrix can end in a tiny pivot of either sign. The counts are
    /// those of a matrix within that error. Where an eigenvalue can lie that
    /// close to zero, take [`LeadingElimination::schur`] and certify its
    /// inertia with [`certify_shifted_ldlt_inertia`], with a perturbation
    /// bound that covers the elimination.
    ///
    /// [`certify_shifted_ldlt_inertia`]: crate::newton::certify_shifted_ldlt_inertia
    pub ambiguous: usize,
    /// The factored Schur complement `S`. Its inverse is the block of `A⁻¹` on
    /// the rows that were not eliminated. `None` when every row was.
    pub remaining: Option<BunchKaufman>,
    /// Row-major `P - Bᵀ A⁻¹ B` on the probe rows of
    /// [`LeadingElimination::log_det`], empty without probes.
    pub complement: Vec<f64>,
}

/// Floating-point operations that eliminating the first `leading` rows of the
/// envelope `reach` with `borders` border rows takes.
///
/// A column that couples to `r` later rows costs one square root, `r`
/// divisions and `r (r + 1)` additions and multiplications. Use it to compare
/// two envelopes, or the band with the `n³ / 3` of a dense factorization. The
/// envelope is not checked: a row that ends before its diagonal counts as one
/// that couples to nothing in the band.
#[must_use]
pub fn elimination_flops(reach: &[usize], borders: usize, leading: usize) -> f64 {
    reach
        .iter()
        .take(leading)
        .enumerate()
        .map(|(row, &end)| {
            let coupled = end.saturating_sub(row + 1) as f64 + borders as f64;
            1.0 + coupled + coupled * (coupled + 1.0)
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    const U: f64 = 0.5 * f64::EPSILON;

    /// Deterministic entries in `[-1, 1)`.
    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    fn fill(
        reach: &[usize],
        borders: usize,
        panel: usize,
        entry: impl Fn(usize, usize) -> f64,
    ) -> BandedSymmetric {
        let n = reach.len();
        let options = BandedOptions::default().with_panel(panel);
        let mut a = BandedSymmetric::zeros(reach, borders, &options).expect("envelope");
        assert_eq!((a.rows(), a.borders()), (n, borders));
        for i in 0..n {
            for (k, slot) in a.row_mut(i).iter_mut().enumerate() {
                *slot = entry(i, i + k);
            }
        }
        for b in 0..borders {
            for (i, slot) in a.border_mut(b).iter_mut().enumerate() {
                *slot = entry(i, n + b);
            }
            for c in b..borders {
                a.corner_mut()[b * borders + c] = entry(n + b, n + c);
            }
        }
        a
    }

    fn chain(n: usize) -> Vec<usize> {
        (0..n).map(|i| (i + 2).min(n)).collect()
    }

    fn hopping(diagonal: f64) -> impl Fn(usize, usize) -> f64 {
        move |i, j| if i == j { diagonal } else { -1.0 }
    }

    /// First-order bound `sum_ij |(A^-1)_ij| |E_ij|` on the error of
    /// `log|det A|` for a chain or ring of `n` sites with diagonal at most 2
    /// and couplings of one. `entry` is the largest entry of the inverse and
    /// `norm` its spectral norm.
    fn hopping_bar(det: &BandedLogDet, n: usize, entry: f64, norm: f64) -> f64 {
        // The factors reproduce A + E. A pivot takes one product, one
        // subtraction and one square root, a coupling at most one product,
        // one subtraction and one division, and no term exceeds the diagonal
        // (Higham 2002, Theorem 10.3). The 5 n entries of the band and the
        // border then sum to at most 20 u n. The corner collects n squares
        // with the sum 2, another 2 u n. A logarithm adds 2 u.
        let eliminated = (22.0 * entry + 2.0) * U * n as f64;
        // A symmetric perturbation of the dense remainder S changes
        // log|det S| by at most its order times |S^-1| |E|, and S^-1 is a
        // block of the inverse.
        let dense = det.remaining.as_ref().map_or(0.0, |factor| {
            let bound = factor.inertia_with_backward_bound().expect("inertia");
            factor.order() as f64 * norm * bound.backward_error
        });
        eliminated + dense
    }

    #[test]
    fn chain_with_a_gap_has_its_closed_determinant() {
        for theta in [1e-2_f64, 0.3, 2.0] {
            for n in [1_usize, 2, 31, 32, 33, 500] {
                let end = (n + 1) as f64;
                // sinh((n + 1) theta) / sinh(theta) without overflow.
                let exact = n as f64 * theta + (-(-2.0 * end * theta).exp_m1()).ln()
                    - (-(-2.0 * theta).exp_m1()).ln();
                // The pivots obey p' = 2 cosh(theta) - 1 / p with
                // p >= exp(theta), so an error of one pivot shrinks by
                // exp(-2 theta) per row and the rounding of a step, at most
                // 9 u (p + 1 / p), stays below 18 u / (1 - exp(-2 theta))
                // relative to the pivot.
                let bar = U
                    * (20.0 * n as f64 / -(-2.0 * theta).exp_m1()
                        + 8.0 * (n as f64 * theta + exact.abs()));
                for leading in [n, n - n / 3, 0] {
                    let a = fill(&chain(n), 0, 32, hopping(2.0 * theta.cosh()));
                    let det = a.log_det(leading).expect("positive definite");
                    assert!(
                        (det.log_abs_det - exact).abs() <= bar,
                        "theta {theta} n {n} leading {leading}: {} vs {exact}, bar {bar:e}",
                        det.log_abs_det
                    );
                    assert_eq!((det.negative, det.positive, det.ambiguous), (0, n, 0));
                    assert_eq!(det.remaining.is_none(), leading == n);
                }
            }
        }
    }

    #[test]
    fn ring_below_its_first_resonance_has_one_negative_direction() {
        for (n, theta) in [(3_usize, 0.4_f64), (40, 0.05), (65, 0.03), (400, 0.006)] {
            let half = 0.5 * n as f64 * theta;
            let exact = (4.0 * half.sin().powi(2)).ln();
            // The eigenvalues are 2 cos(theta) - 2 cos(2 pi k / n), and the
            // inverse has the entries
            // -cos((n / 2 - |i - j|) theta) / (2 sin(theta) sin(n theta / 2)).
            let entry_max = 0.5 / (theta.sin() * half.sin());
            let gap = |k: usize| {
                let mode = 2.0 * std::f64::consts::PI * k as f64 / n as f64;
                (2.0 * theta.cos() - 2.0 * mode.cos()).abs()
            };
            let norm = (0..n).map(gap).fold(f64::MAX, f64::min).recip();
            let entry = |i: usize, j: usize| match (i, j) {
                (i, j) if i == j => 2.0 * theta.cos(),
                (i, j) if j + 1 == n && i != 0 && i + 1 != j => 0.0,
                _ => -1.0,
            };
            for leading in [n - 1, (n - 1) / 2, 0] {
                let det = fill(&chain(n - 1), 1, 32, entry)
                    .log_det(leading)
                    .expect("the open chain is positive definite");
                let bar = hopping_bar(&det, n, entry_max, norm);
                assert!(
                    (det.log_abs_det - exact).abs() <= bar,
                    "n {n} theta {theta} leading {leading}: {} vs {exact}, bar {bar:e}",
                    det.log_abs_det
                );
                assert_eq!((det.negative, det.positive), (1, n - 1));
            }
        }
    }

    #[test]
    fn the_counts_of_a_singular_ring_are_not_certified() {
        // Diagonal 2 and couplings -1: the constant vector has eigenvalue 0,
        // and the last pivot is what rounding leaves of it.
        let n = 40_usize;
        let entry = |i: usize, j: usize| match (i, j) {
            (i, j) if i == j => 2.0,
            (i, j) if j + 1 == n && i != 0 && i + 1 != j => 0.0,
            _ => -1.0,
        };
        let elimination = fill(&chain(n - 1), 1, 32, entry)
            .eliminate(n - 1)
            .expect("the open chain is positive definite");
        // The elimination is exact for A + E, and the Schur complement moves
        // by v^T E v to first order, with v = (-H^-1 c, 1) the constant
        // vector. The entries of E sum to at most 22 u n, see `hopping_bar`.
        let bar = 22.0 * U * n as f64;
        let schur = elimination.schur.clone();
        assert!(schur.len() == 1 && schur[0].abs() <= bar, "{schur:?}");
        let det = elimination.log_det(0).expect("a finite remainder");
        assert_eq!(det.negative + det.positive + det.ambiguous, n);
        let certified = crate::newton::certify_shifted_ldlt_inertia(&schur, 1, 2.0, bar);
        assert!(
            matches!(
                certified,
                Err(crate::newton::ShiftedLdlRefusal::UnresolvedInertia { unresolved: 1, .. })
            ),
            "{certified:?}"
        );
    }

    #[test]
    fn a_negative_direction_in_the_leading_block_is_an_error_not_an_inertia() {
        // The chain has the eigenvalues 2 cos(theta) - 2 cos(k pi / (n + 1)),
        // and its pivot p is sin((p + 2) theta) / sin((p + 1) theta).
        let (n, theta) = (90_usize, 0.11_f64);
        let first = (0..n)
            .find(|&p| (p + 2) as f64 * theta >= std::f64::consts::PI)
            .expect("the chain is longer than half a turn");
        let build = |panel| fill(&chain(n), 0, panel, hopping(2.0 * theta.cos()));
        for panel in [1, 7, 32] {
            for leading in [first + 1, n] {
                match build(panel).log_det(leading) {
                    Err(BandedError::NotPositiveDefinite { column, pivot }) => {
                        assert_eq!(column, first);
                        assert!(pivot <= 0.0);
                    }
                    other => panic!("expected a refusal, got {other:?}"),
                }
            }
        }
        let det = build(32).log_det(first).expect("the columns before it");
        let mode = |k: usize| k as f64 * std::f64::consts::PI / (n + 1) as f64;
        let negative = (1..=n).filter(|&k| mode(k) < theta).count();
        assert_eq!((det.negative, det.positive), (negative, n - negative));
        // The inverse has the entries, for i <= j,
        // sin(i theta) sin((n + 1 - j) theta) / (sin(theta) sin((n + 1) theta)).
        let end = ((n + 1) as f64 * theta).sin().abs();
        let exact = (end / theta.sin()).ln();
        let norm = (1..=n)
            .map(|k| (2.0 * theta.cos() - 2.0 * mode(k).cos()).abs())
            .fold(f64::MAX, f64::min)
            .recip();
        let bar = hopping_bar(&det, n, 1.0 / (theta.sin() * end), norm);
        assert!(
            (det.log_abs_det - exact).abs() <= bar,
            "{} vs {exact}, bar {bar:e}",
            det.log_abs_det
        );
    }

    /// An envelope with random steps, positive definite in its first `leading`
    /// rows and indefinite behind them, as dense entries.
    fn random(n: usize, borders: usize, leading: usize, seed: u64) -> (Vec<usize>, Vec<f64>) {
        let mut state = seed;
        let mut reach = Vec::with_capacity(n);
        let mut end = 1;
        for i in 0..n {
            let step = ((lcg(&mut state) + 1.0) * 3.0) as usize;
            end = (end + step).clamp(i + 1, n);
            reach.push(end);
        }
        let order = n + borders;
        let mut dense = vec![0.0; order * order];
        for i in 0..order {
            let stop = if i < n { reach[i] } else { order };
            for j in (i + 1..stop).chain(n.max(i + 1)..order) {
                let value = lcg(&mut state);
                dense[i * order + j] = value;
                dense[j * order + i] = value;
            }
        }
        for i in 0..order {
            let row: f64 = dense[i * order..(i + 1) * order]
                .iter()
                .map(|v| v.abs())
                .sum();
            dense[i * order + i] = if i < leading {
                1.0 + row
            } else {
                (1.0 + row) * lcg(&mut state).signum()
            };
        }
        (reach, dense)
    }

    #[test]
    fn random_envelopes_match_the_dense_factorization() {
        let mut worst = 0.0_f64;
        for (n, borders, leading) in [
            (1, 0, 1),
            (1, 2, 1),
            (5, 0, 3),
            (40, 1, 40),
            (97, 3, 80),
            (150, 0, 110),
            (230, 7, 200),
        ] {
            for seed in 1..=3 {
                let (reach, dense) = random(n, borders, leading, seed);
                let order = n + borders;
                let reference = BunchKaufman::factor(&dense, order).expect("dense");
                let inertia = reference.inertia_with_backward_bound().expect("inertia");
                let inverse = reference.inverse().expect("inverse");
                let norm = inverse
                    .chunks_exact(order)
                    .map(|row| row.iter().map(|v| v.abs()).sum::<f64>())
                    .fold(0.0, f64::max);
                // log|det| moves by at most order * |A^-1| * |dA| to first
                // order. Both factorizations are backward stable, and the
                // explicit constant of the dense one is the larger.
                let bar = 2.0 * order as f64 * norm * inertia.backward_error;
                for panel in [1, 7, 32, 500] {
                    let det = fill(&reach, borders, panel, |i, j| dense[i * order + j])
                        .log_det(leading)
                        .expect("the leading rows are diagonally dominant");
                    let error = (det.log_abs_det - reference.log_abs_det()).abs();
                    worst = worst.max(error / bar);
                    assert!(
                        error <= bar,
                        "n {n} borders {borders} panel {panel}: {error:e} above {bar:e}"
                    );
                    assert_eq!(
                        (det.negative, det.positive, det.ambiguous),
                        (inertia.negative, inertia.positive, 0)
                    );
                    let rest = order - leading;
                    if let Some(factor) = &det.remaining {
                        assert_eq!(factor.order(), rest);
                        // The inverse of the Schur complement is a block of
                        // the inverse.
                        let block = factor.inverse().expect("regular");
                        for i in 0..rest {
                            for j in 0..rest {
                                let full = inverse[(leading + i) * order + leading + j];
                                assert!((block[i * rest + j] - full).abs() <= bar);
                            }
                        }
                    }
                }
            }
        }
        assert!(worst < 1.0, "largest error over its bound: {worst}");
    }

    #[test]
    fn probe_rows_return_blocks_of_the_inverse() {
        let (n, borders, probes, leading) = (120, 2, 5, 100);
        let (reach, dense) = random(n, borders + probes, leading, 11);
        let (order, kept) = (n + borders + probes, n + borders);
        let a: Vec<f64> = (0..kept)
            .flat_map(|i| dense[i * order..i * order + kept].to_vec())
            .collect();
        let reference = BunchKaufman::factor(&a, kept).expect("dense");
        let mut solved: Vec<f64> = (0..kept)
            .flat_map(|i| dense[i * order + kept..(i + 1) * order].to_vec())
            .collect();
        reference
            .solve_in_place(&mut solved, probes)
            .expect("dense solve");
        let elimination = fill(&reach, borders + probes, 32, |i, j| dense[i * order + j])
            .eliminate(leading)
            .expect("diagonally dominant");
        assert_eq!(elimination.order, order - leading);
        let det = elimination.log_det(probes).expect("regular");
        let backward = reference
            .inertia_with_backward_bound()
            .expect("inertia")
            .backward_error;
        let trace: f64 = reference
            .inverse()
            .expect("regular")
            .iter()
            .map(|v| v.abs())
            .sum();
        assert!((det.log_abs_det - reference.log_abs_det()).abs() <= 2.0 * trace * backward);
        let length = |p: usize| {
            let squares: f64 = (0..kept).map(|i| solved[i * probes + p].powi(2)).sum();
            squares.sqrt()
        };
        for p in 0..probes {
            for q in 0..probes {
                let terms = (0..kept).map(|i| dense[i * order + kept + p] * solved[i * probes + q]);
                let through: f64 = terms.clone().sum();
                let size: f64 = terms.map(f64::abs).sum();
                let exact = dense[(kept + p) * order + kept + q] - through;
                let found = det.complement[p * probes + q];
                // With X = A^-1 B a backward error E of either factorization
                // moves B^T A^-1 B by X^T E X. The sums of the products, here
                // and in the elimination, round to order u per term.
                let bar = 2.0 * backward * length(p) * length(q)
                    + 2.0 * (kept + 2) as f64 * U * (size + exact.abs());
                assert!(
                    (found - exact).abs() <= bar,
                    "({p}, {q}): {found} vs {exact}, bar {bar:e}"
                );
            }
        }
    }

    #[test]
    fn a_border_alone_and_probes_alone_are_matrices_too() {
        let empty = BandedSymmetric::zeros(&[], 2, &BandedOptions::default());
        let mut corner = empty.expect("no banded rows");
        corner.corner_mut().copy_from_slice(&[0.0, 3.0, 0.0, 0.0]);
        let det = corner.log_det(0).expect("the exchange matrix");
        assert!((det.log_abs_det - 9.0_f64.ln()).abs() < 4.0 * U);
        assert_eq!((det.negative, det.positive), (1, 1));

        // [4] with the probe [2]: 0 - 2 * 2 / 4.
        let mut one = BandedSymmetric::zeros(&[1], 1, &BandedOptions::default()).expect("one row");
        one.row_mut(0)[0] = 4.0;
        one.border_mut(0)[0] = 2.0;
        let det = one
            .eliminate(1)
            .expect("positive")
            .log_det(1)
            .expect("probe");
        assert_eq!(det.complement, vec![-1.0]);
        assert_eq!((det.negative, det.positive), (0, 1));
        assert!(det.remaining.is_none());
    }

    #[test]
    fn malformed_requests_are_refused() {
        let options = BandedOptions::default();
        for (reach, row) in [(vec![0, 2], 0), (vec![2, 3], 1), (vec![3, 2, 3], 1)] {
            match BandedSymmetric::zeros(&reach, 0, &options) {
                Err(BandedError::Envelope { row: found, .. }) => assert_eq!(found, row),
                other => panic!("{reach:?}: {other:?}"),
            }
        }
        assert!(matches!(
            BandedSymmetric::zeros(&[1], 0, &options.with_panel(0)),
            Err(BandedError::InvalidOption { .. })
        ));
        let identity = |n: usize| {
            let reach: Vec<usize> = (1..=n).collect();
            fill(&reach, 0, 1, |_, _| 1.0)
        };
        assert_eq!(
            identity(2).eliminate(3).unwrap_err(),
            BandedError::Rows {
                asked: 3,
                available: 2
            }
        );
        assert_eq!(
            identity(3).eliminate(2).unwrap().log_det(2).unwrap_err(),
            BandedError::Rows {
                asked: 2,
                available: 1
            }
        );
        for bad in [f64::NAN, f64::INFINITY] {
            let poisoned = |at: (usize, usize)| {
                fill(&chain(6), 0, 2, move |i, j| {
                    if (i, j) == at {
                        bad
                    } else if i == j {
                        4.0
                    } else {
                        -1.0
                    }
                })
            };
            assert!(matches!(
                poisoned((2, 2)).log_det(6),
                Err(BandedError::NonFinite { column: 2 })
            ));
            assert!(matches!(
                poisoned((2, 3)).log_det(6),
                Err(BandedError::NonFinite { column: 3 })
            ));
            assert!(matches!(
                poisoned((4, 5)).log_det(3),
                Err(BandedError::Remainder(LdlError::NonFiniteInput { .. }))
            ));
        }
    }

    #[test]
    fn flop_count_of_a_full_envelope_is_that_of_cholesky() {
        let n = 50_usize;
        let full = vec![n; n];
        let m = n as f64;
        let exact = m + m * (m - 1.0) + (m - 1.0) * m * (2.0 * m - 1.0) / 6.0;
        assert_eq!(elimination_flops(&full, 0, n), exact);
        // Half-bandwidth 1: two entries per row but the last.
        assert_eq!(elimination_flops(&chain(n), 0, n), 4.0 * (m - 1.0) + 1.0);
        // A border row adds one coupled row to every column.
        assert_eq!(elimination_flops(&chain(n), 1, 3), 3.0 * (1.0 + 2.0 + 6.0));
        // Rows that end before their diagonal, as in no envelope: row 0 as if
        // it ended at 1 and row 1 as if it ended at 2.
        assert_eq!(elimination_flops(&[0, 1], 0, 2), 2.0);
        assert_eq!(elimination_flops(&[0, 1], 1, 2), 2.0 * (1.0 + 1.0 + 2.0));
    }
}
