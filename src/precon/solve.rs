//! The linear solve of a metric: conjugate gradients with the preconditioner of
//! the matrix.
//!
//! A metric keeps its [`Workspace`], so a further solve on one thread allocates
//! nothing but its result. A dot product is compensated within chunks of
//! [`DOT_CHUNK`] numbers, and the chunk values are added along one binary tree.
//! The bits of a solution therefore depend neither on the host nor on the number
//! of threads.

use std::ops::Range;

use ndarray::Array2;

use super::exec::Crew;

/// Relative residual accepted when the step limit comes before the tolerance.
const FALLBACK_RTOL: f64 = 1.0e-6;

/// Largest residual of a warm start, relative to the start at zero.
const WARM_START_MAX_RATIO: f64 = 0.95;

/// Numbers in one chunk of a dot product.
const DOT_CHUNK: usize = 1024;

/// Numbers of a vector that a thread takes at a time: whole atoms and whole
/// chunks of a dot product.
pub(super) const BLOCK: usize = 3 * DOT_CHUNK;

/// A symmetric positive definite matrix with the preconditioner of its solves.
///
/// Both act on a range of numbers, so that several threads can share the work.
pub(crate) trait Spd: Sync {
    /// Number of scalar rows, `3 N`.
    fn order(&self) -> usize;
    /// Rows of a product that are worth another thread, a whole number of rows
    /// in the stored form.
    fn piece(&self) -> usize;
    /// The rows `first..first + y.len()` of `y = A x`. `first` is a multiple of
    /// [`Self::piece`].
    fn product(&self, x: &[f64], first: usize, y: &mut [f64]);
    /// Whether every entry of the diagonal is positive and finite. No other
    /// matrix is solved.
    fn usable(&self) -> bool;
    /// The rows `first..first + z.len()` of `z = M^-1 r` for the preconditioner
    /// `M` of a usable matrix, one [`BLOCK`] or the shorter last one. `M` has no
    /// entry between two blocks.
    fn precondition(&self, r: &[f64], first: usize, z: &mut [f64]);
    /// Numbers in the stored form of the matrix.
    fn stored_nonzeros(&self) -> usize;
    /// Bytes of that form, without the preconditioner.
    fn csr_bytes(&self) -> usize;
    /// The matrix as a dense array.
    fn to_dense(&self) -> Array2<f64>;
}

/// A matrix between the coordinates that move. The rows and the columns of the
/// `still` ones are zero.
///
/// Vectors that are zero in the still coordinates stay so in a product and in a
/// solve. The preconditioner is the one of the whole matrix with those rows and
/// columns left out, which is positive definite for the moving coordinates.
pub(super) struct Restricted<'a> {
    pub(super) matrix: &'a dyn Spd,
    /// In ascending order.
    pub(super) still: &'a [usize],
}

impl Restricted<'_> {
    /// Zeros in the still coordinates of `v`, which begins with number `first`.
    pub(super) fn clear(&self, first: usize, v: &mut [f64]) {
        let from = self.still.partition_point(|k| *k < first);
        let to = self.still.partition_point(|k| *k < first + v.len());
        for k in &self.still[from..to] {
            v[k - first] = 0.0;
        }
    }
}

impl Spd for Restricted<'_> {
    fn order(&self) -> usize {
        self.matrix.order()
    }

    fn piece(&self) -> usize {
        self.matrix.piece()
    }

    fn product(&self, x: &[f64], first: usize, y: &mut [f64]) {
        self.matrix.product(x, first, y);
        self.clear(first, y);
    }

    fn usable(&self) -> bool {
        self.matrix.usable()
    }

    fn precondition(&self, r: &[f64], first: usize, z: &mut [f64]) {
        self.matrix.precondition(r, first, z);
        self.clear(first, z);
    }

    fn stored_nonzeros(&self) -> usize {
        self.matrix.stored_nonzeros()
    }

    fn csr_bytes(&self) -> usize {
        self.matrix.csr_bytes()
    }

    fn to_dense(&self) -> Array2<f64> {
        let mut dense = self.matrix.to_dense();
        for &k in self.still {
            dense.row_mut(k).fill(0.0);
            dense.column_mut(k).fill(0.0);
        }
        dense
    }
}

/// Threads that a solve with `a` keeps busy.
pub(super) fn hands(a: &dyn Spd) -> usize {
    let n = a.order();
    n.div_ceil(a.piece()).max(n.div_ceil(BLOCK))
}

/// `y = A x`.
pub(super) fn product(a: &dyn Spd, x: &[f64], y: &mut [f64], crew: Crew) {
    let piece = a.piece();
    crew.each(y.chunks_mut(piece), |k, y| a.product(x, k * piece, y));
}

/// Vectors that a metric keeps between its solves.
#[derive(Debug, Default)]
pub(super) struct Workspace {
    x: Vec<f64>,
    r: Vec<f64>,
    z: Vec<f64>,
    p: Vec<f64>,
    ap: Vec<f64>,
    /// Chunk values of a dot product.
    sums: Vec<f64>,
    /// The last solution. Empty when there is none.
    last: Vec<f64>,
}

impl Workspace {
    fn fit(&mut self, n: usize) {
        let Self { x, r, z, p, ap, .. } = self;
        for v in [x, r, z, p, ap] {
            v.resize(n, 0.0);
        }
        self.sums.resize(n.div_ceil(DOT_CHUNK), 0.0);
    }

    /// Starts at `x = 0` with the residual `b`.
    fn start_at_zero(&mut self, b: &[f64]) {
        self.x.fill(0.0);
        self.r.copy_from_slice(b);
    }

    /// Starts at the multiple of the last solution that is closest to the new
    /// one in the norm of `a`, and returns the norm of its residual. `None` when
    /// it saves nothing against zero. `size` is the norm of `b`.
    fn start_warm(&mut self, a: &dyn Spd, b: &[f64], size: f64, crew: Crew) -> Option<f64> {
        let Self {
            x,
            r,
            ap,
            sums,
            last,
            ..
        } = self;
        if last.len() != b.len() {
            return None;
        }
        product(a, last, ap, crew);
        let energy = dot_on(last, ap, sums, crew);
        let factor = dot_on(b, last, sums, crew) / energy;
        if !(usable(energy) && factor.is_finite()) {
            return None;
        }
        let vectors = blocks(x).zip(blocks(r));
        crew.each(vectors.zip(sums.chunks_mut(3)), |k, ((x, r), sums)| {
            let at = k * BLOCK;
            for (x, last) in x.iter_mut().zip(&last[at..]) {
                *x = factor * last;
            }
            for ((r, b), ax) in r.iter_mut().zip(&b[at..]).zip(&ap[at..]) {
                *r = b - factor * ax;
            }
            chunk_values(r, r, sums);
        });
        let residual = total(sums).sqrt();
        (residual < WARM_START_MAX_RATIO * size).then_some(residual)
    }
}

fn usable(v: f64) -> bool {
    v.is_finite() && v > 0.0
}

/// Why [`conjugate_gradients`] returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stop {
    /// The residual reached the tolerance.
    Converged,
    /// The step limit came first.
    Steps,
    /// A curvature or a residual product is not positive and finite.
    Breakdown,
}

/// How [`conjugate_gradients`] ended.
struct End {
    steps: usize,
    /// Norm of the recursive residual.
    residual: f64,
    stop: Stop,
}

/// Preconditioned conjugate gradients from `work.x`, whose residual `work.r` has
/// the norm `start`, until that norm is at most `tol` or `limit` products are
/// spent.
fn conjugate_gradients(
    a: &dyn Spd,
    start: f64,
    tol: f64,
    limit: usize,
    work: &mut Workspace,
    crew: Crew,
) -> End {
    let Workspace {
        x,
        r,
        z,
        p,
        ap,
        sums,
        ..
    } = work;
    let mut end = End {
        steps: 0,
        residual: start,
        stop: Stop::Converged,
    };
    if start <= tol {
        return end;
    }
    let mut rz = precondition(a, r, z, sums, crew);
    p.copy_from_slice(z);
    loop {
        if end.steps == limit {
            end.stop = Stop::Steps;
            return end;
        }
        end.stop = Stop::Breakdown;
        if !usable(rz) {
            return end;
        }
        product(a, p, ap, crew);
        let curvature = dot_on(p, ap, sums, crew);
        let alpha = rz / curvature;
        if !(usable(curvature) && alpha.is_finite()) {
            return end;
        }
        end.steps += 1;
        let vectors = blocks(x).zip(blocks(r));
        crew.each(vectors.zip(sums.chunks_mut(3)), |k, ((x, r), sums)| {
            let at = k * BLOCK;
            for (x, p) in x.iter_mut().zip(&p[at..]) {
                *x += alpha * p;
            }
            for (r, ap) in r.iter_mut().zip(&ap[at..]) {
                *r -= alpha * ap;
            }
            chunk_values(r, r, sums);
        });
        end.residual = total(sums).sqrt();
        if end.residual <= tol {
            end.stop = Stop::Converged;
            return end;
        }
        let rz_new = precondition(a, r, z, sums, crew);
        let beta = rz_new / rz;
        crew.each(blocks(p), |k, p| {
            for (p, z) in p.iter_mut().zip(&z[k * BLOCK..]) {
                *p = z + beta * *p;
            }
        });
        rz = rz_new;
    }
}

/// `z = M^-1 r` and `r . z`.
fn precondition(a: &dyn Spd, r: &[f64], z: &mut [f64], sums: &mut [f64], crew: Crew) -> f64 {
    crew.each(blocks(z).zip(sums.chunks_mut(3)), |k, (z, sums)| {
        let first = k * BLOCK;
        a.precondition(r, first, z);
        chunk_values(&r[first..], z, sums);
    });
    total(sums)
}

/// `A x = b` to a residual of `rtol ‖b‖`, with the number of steps.
///
/// `warm` starts from the last solution where that helps, and stores the new
/// one. `None` when the matrix is not positive definite on the Krylov space,
/// when the residual stays above `1e-6 ‖b‖`, or when a number is not finite.
pub(super) fn solve_pcg(
    a: &dyn Spd,
    b: &[f64],
    rtol: f64,
    warm: bool,
    work: &mut Workspace,
    crew: Crew,
) -> Option<(Vec<f64>, usize)> {
    let n = a.order();
    if b.len() != n {
        return None;
    }
    let size = dot(b, b).sqrt();
    if size == 0.0 {
        work.last.clear();
        return Some((vec![0.0; n], 0));
    }
    if !a.usable() {
        return None;
    }
    work.fit(n);
    let mut start = None;
    if warm {
        start = work.start_warm(a, b, size, crew);
    }
    let start = start.unwrap_or_else(|| {
        work.start_at_zero(b);
        size
    });
    let end = conjugate_gradients(a, start, rtol * size, (8 * n).max(64), work, crew);
    let solved = match end.stop {
        Stop::Converged => true,
        Stop::Steps => end.residual <= FALLBACK_RTOL.max(rtol) * size,
        Stop::Breakdown => false,
    };
    if !(solved && finite(&work.x)) {
        return None;
    }
    if warm {
        work.last.clone_from(&work.x);
    }
    Some((std::mem::take(&mut work.x), end.steps))
}

/// An approximate `A^-1 b` for a step that needs no more than a good direction:
/// the iterate at a relative residual of `rtol`, after `limit` products or at a
/// breakdown. A breakdown before the first step gives the preconditioned
/// right-hand side. `None` when the lengths differ, the diagonal is not positive
/// or the iterate is not finite.
pub(super) fn solve_loosely(
    a: &dyn Spd,
    b: &[f64],
    rtol: f64,
    limit: usize,
    crew: Crew,
) -> Option<Vec<f64>> {
    if b.len() != a.order() || !a.usable() {
        return None;
    }
    let mut work = Workspace::default();
    work.fit(b.len());
    work.start_at_zero(b);
    let size = dot(b, b).sqrt();
    let end = conjugate_gradients(a, size, rtol * size, limit, &mut work, crew);
    let found = if end.stop == Stop::Breakdown && end.steps == 0 {
        work.z
    } else {
        work.x
    };
    finite(&found).then_some(found)
}

fn finite(x: &[f64]) -> bool {
    x.iter().all(|v| v.is_finite())
}

fn blocks(v: &mut [f64]) -> std::slice::ChunksMut<'_, f64> {
    v.chunks_mut(BLOCK)
}

/// Dot product of two vectors of equal length.
pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let chunk = |k: usize| {
        let at = k * DOT_CHUNK..a.len().min((k + 1) * DOT_CHUNK);
        crate::vecops::dot_slice(&a[at.clone()], &b[at])
    };
    let (sum, lost) = tree(0..a.len().div_ceil(DOT_CHUNK), &chunk);
    sum + lost
}

/// [`dot`] with its chunk values in `sums`.
fn dot_on(a: &[f64], b: &[f64], sums: &mut [f64], crew: Crew) -> f64 {
    crew.each(sums.chunks_mut(3), |k, sums| {
        let at = k * BLOCK;
        chunk_values(&a[at..], &b[at..], sums);
    });
    total(sums)
}

/// The chunk values of a dot product, as many as `sums` has room for.
fn chunk_values(a: &[f64], b: &[f64], sums: &mut [f64]) {
    let chunks = a.chunks(DOT_CHUNK).zip(b.chunks(DOT_CHUNK));
    for (sum, (a, b)) in sums.iter_mut().zip(chunks) {
        *sum = crate::vecops::dot_slice(a, b);
    }
}

/// The dot product of the chunk values `sums`.
fn total(sums: &[f64]) -> f64 {
    let (sum, lost) = tree(0..sums.len(), &|k| sums[k]);
    sum + lost
}

/// The sum of the chunk values and its rounding error. The tree depends on
/// nothing but the number of chunks.
fn tree(chunks: Range<usize>, value: &impl Fn(usize) -> f64) -> (f64, f64) {
    match chunks.len() {
        0 => (0.0, 0.0),
        1 => (value(chunks.start), 0.0),
        n => {
            let half = chunks.start + n / 2;
            let left = tree(chunks.start..half, value);
            let right = tree(half..chunks.end, value);
            let (sum, lost) = rgsafemath_core::two_sum(left.0, right.0);
            (sum, lost + (left.1 + right.1))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::exec::Exec;
    use super::*;

    #[test]
    fn a_dot_product_has_the_same_bits_on_any_number_of_threads() {
        let number = |k: usize| ((k * 7919 + 13) % 10_007) as f64 / 97.0 - 50.0;
        let a: Vec<f64> = (0..100_000).map(number).collect();
        let b: Vec<f64> = (0..100_000).map(|k| number(k + 31)).collect();
        let on = |threads| {
            let exec = Exec::new(Some(threads)).expect("threads");
            let mut sums = vec![0.0; a.len().div_ceil(DOT_CHUNK)];
            exec.run(threads, |crew| dot_on(&a, &b, &mut sums, crew))
        };
        for threads in [1, 2, 3, 8] {
            assert_eq!(on(threads).to_bits(), dot(&a, &b).to_bits(), "{threads}");
        }
        assert_eq!(dot(&[], &[]), 0.0);
    }

    #[test]
    fn a_range_clears_its_still_coordinates() {
        let still = [1, 4, 5, 9];
        let cleared = |first: usize, len: usize| -> Vec<usize> {
            struct Nothing;
            impl Spd for Nothing {
                fn order(&self) -> usize {
                    10
                }
                fn piece(&self) -> usize {
                    1
                }
                fn product(&self, _: &[f64], _: usize, _: &mut [f64]) {}
                fn usable(&self) -> bool {
                    true
                }
                fn precondition(&self, _: &[f64], _: usize, _: &mut [f64]) {}
                fn stored_nonzeros(&self) -> usize {
                    0
                }
                fn csr_bytes(&self) -> usize {
                    0
                }
                fn to_dense(&self) -> Array2<f64> {
                    Array2::zeros((10, 10))
                }
            }
            let matrix = Restricted {
                matrix: &Nothing,
                still: &still,
            };
            let mut v = vec![1.0; len];
            matrix.product(&[], first, &mut v);
            (0..len)
                .filter(|k| v[*k] == 0.0)
                .map(|k| first + k)
                .collect()
        };
        assert_eq!(cleared(0, 10), still);
        assert_eq!(cleared(0, 4), [1]);
        assert_eq!(cleared(4, 2), [4, 5]);
        assert!(cleared(6, 3).is_empty());
        assert_eq!(cleared(9, 1), [9]);
    }
}
