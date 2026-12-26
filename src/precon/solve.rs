//! The linear solve of a metric: conjugate gradients with the preconditioner of
//! the matrix.
//!
//! A metric keeps its [`Workspace`], so a further solve allocates nothing but
//! its result. A dot product is compensated within chunks of [`DOT_CHUNK`]
//! numbers, and the chunk values are added along one binary tree. The bits of a
//! solution therefore depend neither on the host nor on the number of threads.

use ndarray::Array2;

use super::exec::Crew;

/// Relative residual accepted when the step limit comes before the tolerance.
const FALLBACK_RTOL: f64 = 1.0e-6;

/// Largest residual of a warm start, relative to the start at zero.
const WARM_START_MAX_RATIO: f64 = 0.95;

/// Numbers in one chunk of a dot product.
const DOT_CHUNK: usize = 1024;

/// Numbers of a vector that are worth another thread.
pub(super) const VECTOR_PIECE: usize = 32_768;

/// A symmetric positive definite matrix with the preconditioner of its solves.
pub(crate) trait Spd: Sync {
    /// Number of scalar rows, `3 N`.
    fn order(&self) -> usize;
    /// `y = A x`.
    fn product(&self, x: &[f64], y: &mut [f64], crew: Crew);
    /// Whether every entry of the diagonal is positive and finite. No other
    /// matrix is solved.
    fn usable(&self) -> bool;
    /// `z = M^-1 r` for the preconditioner `M` of a usable matrix.
    fn precondition(&self, r: &[f64], z: &mut [f64], crew: Crew);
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
    pub(super) still: &'a [usize],
}

impl Restricted<'_> {
    /// Zeros in the still coordinates.
    pub(super) fn clear(&self, v: &mut [f64]) {
        for &k in self.still {
            v[k] = 0.0;
        }
    }
}

impl Spd for Restricted<'_> {
    fn order(&self) -> usize {
        self.matrix.order()
    }

    fn product(&self, x: &[f64], y: &mut [f64], crew: Crew) {
        self.matrix.product(x, y, crew);
        self.clear(y);
    }

    fn usable(&self) -> bool {
        self.matrix.usable()
    }

    fn precondition(&self, r: &[f64], z: &mut [f64], crew: Crew) {
        self.matrix.precondition(r, z, crew);
        self.clear(z);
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

/// Vectors that a metric keeps between its solves.
#[derive(Debug, Default)]
pub(super) struct Workspace {
    x: Vec<f64>,
    r: Vec<f64>,
    z: Vec<f64>,
    p: Vec<f64>,
    ap: Vec<f64>,
    /// The last solution. Empty when there is none.
    last: Vec<f64>,
}

impl Workspace {
    fn fit(&mut self, n: usize) {
        let Self { x, r, z, p, ap, .. } = self;
        for v in [x, r, z, p, ap] {
            v.resize(n, 0.0);
        }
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
        if self.last.len() != b.len() {
            return None;
        }
        a.product(&self.last, &mut self.ap, crew);
        let energy = dot(&self.last, &self.ap, crew);
        let factor = dot(b, &self.last, crew) / energy;
        if !(usable(energy) && factor.is_finite()) {
            return None;
        }
        self.r.copy_from_slice(b);
        update(&mut self.x, &self.last, crew, |_, last| factor * last);
        update(&mut self.r, &self.ap, crew, |b, ax| b - factor * ax);
        let residual = nrm2(&self.r, crew);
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
    let Workspace { x, r, z, p, ap, .. } = work;
    let mut end = End {
        steps: 0,
        residual: start,
        stop: Stop::Converged,
    };
    if start <= tol {
        return end;
    }
    let large = x.len() > VECTOR_PIECE;
    a.precondition(r, z, crew);
    p.copy_from_slice(z);
    let mut rz = dot(r, z, crew);
    loop {
        if end.steps == limit {
            end.stop = Stop::Steps;
            return end;
        }
        end.stop = Stop::Breakdown;
        if !usable(rz) {
            return end;
        }
        a.product(p, ap, crew);
        let curvature = dot(p, ap, crew);
        let alpha = rz / curvature;
        if !(usable(curvature) && alpha.is_finite()) {
            return end;
        }
        end.steps += 1;
        crew.join(
            large,
            || update(x, p, crew, |x, p| x + alpha * p),
            || update(r, ap, crew, |r, ap| r - alpha * ap),
        );
        end.residual = nrm2(r, crew);
        if end.residual <= tol {
            end.stop = Stop::Converged;
            return end;
        }
        a.precondition(r, z, crew);
        let rz_new = dot(r, z, crew);
        let beta = rz_new / rz;
        update(p, z, crew, |p, z| z + beta * p);
        rz = rz_new;
    }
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
    let size = nrm2(b, crew);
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
    let size = nrm2(b, crew);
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

/// `y = f(y, x)` for every entry.
fn update(y: &mut [f64], x: &[f64], crew: Crew, f: impl Fn(f64, f64) -> f64 + Sync) {
    crew.pieces(y, VECTOR_PIECE, |first, y| {
        for (y, x) in y.iter_mut().zip(&x[first..]) {
            *y = f(*y, *x);
        }
    });
}

/// Dot product of two vectors of equal length.
pub(super) fn dot(a: &[f64], b: &[f64], crew: Crew) -> f64 {
    let (sum, lost) = dot_tree(a, b, crew);
    sum + lost
}

fn nrm2(a: &[f64], crew: Crew) -> f64 {
    dot(a, a, crew).sqrt()
}

/// The dot product as the sum of its chunk values and the rounding error of that
/// sum. The tree splits at whole chunks, whatever the number of threads.
fn dot_tree(a: &[f64], b: &[f64], crew: Crew) -> (f64, f64) {
    if a.len() <= DOT_CHUNK {
        return (crate::vecops::dot_slice(a, b), 0.0);
    }
    let half = a.len().div_ceil(DOT_CHUNK) / 2 * DOT_CHUNK;
    let (a, b) = (a.split_at(half), b.split_at(half));
    let (left, right) = crew.join(
        half + a.1.len() > VECTOR_PIECE,
        || dot_tree(a.0, b.0, crew),
        || dot_tree(a.1, b.1, crew),
    );
    let (sum, lost) = rgsafemath_core::two_sum(left.0, right.0);
    (sum, lost + (left.1 + right.1))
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
            exec.run(true, |crew| dot(&a, &b, crew)).to_bits()
        };
        for threads in [2, 3, 8] {
            assert_eq!(on(threads), on(1), "{threads} threads");
        }
        assert_eq!(dot(&[], &[], Crew::ALONE), 0.0);
    }
}
