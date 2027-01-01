//! Small symmetric eigenproblems and the trust step from their spectrum.
//!
//! Cyclic Jacobi uses the relative stopping rule of Demmel and Veselić,
//! *Jacobi's method is more accurate than QR*, SIAM J. Matrix Anal. Appl. 13
//! (1992), <https://doi.org/10.1137/0613074>. The symmetric tridiagonal
//! factor is the implicit QL iteration with a Wilkinson shift from Parlett,
//! *The Symmetric Eigenvalue Problem* (1998),
//! <https://doi.org/10.1137/1.9781611971163>. The trust step solves the
//! secular equation of Moré and Sorensen, *Computing a Trust Region Step*,
//! SIAM J. Sci. Stat. Comput. 4 (1983), <https://doi.org/10.1137/0904038>,
//! including the hard case and both signs of its null-space component.
//!
//! `symmetric_eigh` uses cyclic Jacobi at every order, because it keeps the
//! relative accuracy of a small eigenvalue. On the graded family in
//! `examples/graded_cutoff.rs`, a release run of
//! `cargo +1.91.1 run --locked --release --example graded_cutoff` piped to
//! `python3 examples/graded_reference.py` keeps the Jacobi error of the
//! smallest eigenvalue at `1.5224245e-16` or smaller through order 60.
//! The reference precision is at least 256 bits and is the `prec` column of
//! that run.
//!
//! [`symmetric_tridiagonalized`] is the faster solve: without the bounds it
//! takes about a fiftieth of the time of Jacobi at order 128. Its error is a rounding of the largest eigenvalue. A smaller eigenvalue
//! keeps its relative accuracy where the rows are graded smoothly, as in that
//! family, and loses it where they fall into groups of very different size, as
//! those of variables in different units do.

use rgsafemath_core::{
    Sum2, blue_norm2, dot2_seq, gamma, gemm_exact_residual, ldexp_f64, safe_givens,
    sym_gev_exact_residual, unit_roundoff,
};
use thiserror::Error;

use crate::portable::hypot;

/// Failure of a small symmetric eigensolve or of the secular trust step.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum SmallEigenError {
    /// An entry of a matrix or a vector is NaN or infinite.
    #[error("a matrix or vector entry is not finite")]
    NotFinite,
    /// The slice length does not match the stated order.
    #[error("the matrix shape does not match its order")]
    Shape,
    /// Cyclic Jacobi used its sweep budget before the relative stop.
    #[error("Jacobi reached the sweep limit of {sweeps}")]
    SweepLimit {
        /// Sweeps that were allowed.
        sweeps: usize,
    },
    /// The symmetric tridiagonal QL iteration did not converge.
    #[error("the symmetric tridiagonal QL iteration did not converge")]
    NotConverged,
    /// The trust radius is not finite and positive.
    #[error("the trust radius is not finite and positive")]
    Radius,
    /// The safeguarded secular iteration did not meet the radius.
    #[error("the secular iteration did not meet the trust radius")]
    Secular,
}

/// Which eigenvectors of a symmetric tridiagonal matrix to return.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TridiagVectors {
    /// Eigenvalues only.
    Values,
    /// The first component of each eigenvector, in the order of the values.
    First,
    /// Every eigenvector, stored row-major, one column per eigenvalue.
    All,
}

/// Eigenvalues, eigenvectors, and the bounds attained for one symmetric matrix.
///
/// `vectors` is row-major. Column `j` is the eigenvector of `values[j]`.
/// `residual_bound` is an upper bound on `||A V - V diag(values)||_F`.
/// `orthogonality_bound` is an upper bound on `||V^T V - I||_F`.
/// Both hold for the stored values and vectors as long as no entry of the
/// two differences underflows. Zero says that the difference is exactly zero.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SymmetricEig {
    /// Eigenvalues in ascending order.
    pub values: Vec<f64>,
    /// Row-major eigenvectors, one column per eigenvalue.
    pub vectors: Vec<f64>,
    /// Upper bound on the Frobenius residual `||A V - V diag(values)||_F`.
    pub residual_bound: f64,
    /// Upper bound on the Frobenius departure `||V^T V - I||_F`.
    pub orthogonality_bound: f64,
}

/// Eigenvalues of a symmetric tridiagonal matrix, plus the vectors that were requested.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct TridiagonalEig {
    /// Eigenvalues in ascending order.
    pub values: Vec<f64>,
    /// First component of each eigenvector, when [`TridiagVectors::First`] was requested.
    pub first: Option<Vec<f64>>,
    /// Row-major eigenvectors, when [`TridiagVectors::All`] was requested.
    pub vectors: Option<Vec<f64>>,
}

/// A step from the secular equation `(B + λ I) s = -g` inside a Euclidean ball.
///
/// `shift` is `λ`. In the hard case the gradient has no component in the
/// leftmost invariant subspace beyond the rounding of its projection, and
/// `other` is the second boundary step, the opposite sign of the component in
/// that subspace. Both steps meet the radius and the same shifted equation.
///
/// A kernel of dimension greater than one has a sphere of boundary steps.
/// The two steps returned use the first eigenvector of that cluster.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct TrustStep {
    /// One minimizer of the quadratic model in the ball.
    pub step: Vec<f64>,
    /// The other hard-case step, when the two signs differ.
    pub other: Option<Vec<f64>>,
    /// The secular shift `λ` in `(B + λ I) s = -g`.
    pub shift: f64,
    /// True when `B + λ I` is singular and the step uses the null space.
    pub hard_case: bool,
}

/// Eigenvalues and eigenvectors of a symmetric matrix, ascending.
///
/// The matrix is row-major and is read as its symmetric part.
///
/// # Errors
///
/// [`SmallEigenError::NotFinite`] when an entry is not finite,
/// [`SmallEigenError::Shape`] when the slice length is not the square of the order,
/// [`SmallEigenError::SweepLimit`] when the sweep budget runs out.
pub fn jacobi_symmetric(a: &[f64], n: usize) -> Result<SymmetricEig, SmallEigenError> {
    jacobi_symmetric_limited(a, n, SWEEP_BUDGET)
}

/// [`jacobi_symmetric`] with an explicit sweep budget.
///
/// A diagonal matrix returns at once. Any other matrix that still misses
/// the relative stop after `max_sweeps` sweeps returns
/// [`SmallEigenError::SweepLimit`].
///
/// # Errors
///
/// The errors of [`jacobi_symmetric`].
pub fn jacobi_symmetric_limited(
    a: &[f64],
    n: usize,
    max_sweeps: usize,
) -> Result<SymmetricEig, SmallEigenError> {
    let sym = load_symmetric(a, n)?;
    let (values, vectors) = jacobi_pairs(&sym, n, max_sweeps)?;
    with_bounds(&sym, values, vectors, n)
}

/// The pairs of [`jacobi_symmetric`] without their bounds, for the solvers of
/// this crate.
///
/// The two bounds cost more than the rotations up to order 60. A matrix with
/// an entry that is not finite, and one that needs more than the sweep budget,
/// has NaN in every value and vector, so the caller's test for a finite
/// spectrum refuses it.
pub(crate) fn jacobi_spectrum(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    load_symmetric(a, n)
        .and_then(|sym| jacobi_pairs(&sym, n, SWEEP_BUDGET))
        .unwrap_or_else(|_| (vec![f64::NAN; n], vec![f64::NAN; n * n]))
}

/// Ascending eigenvalues and row-major eigenvectors of `sym` by cyclic Jacobi.
fn jacobi_pairs(
    sym: &[f64],
    n: usize,
    max_sweeps: usize,
) -> Result<(Vec<f64>, Vec<f64>), SmallEigenError> {
    let mut work = sym.to_vec();
    let mut vectors = identity(n);
    {
        let mut work_view = Strided {
            data: &mut work,
            stride: n,
        };
        let mut vector_view = Strided {
            data: &mut vectors,
            stride: n,
        };
        diagonalize_block(&mut work_view, &mut vector_view, n, max_sweeps)?;
    }
    let mut diag = vec![0.0; n];
    for i in 0..n {
        diag[i] = work[i * n + i];
    }
    if diag.iter().any(|value| !value.is_finite()) || vectors.iter().any(|value| !value.is_finite())
    {
        return Err(SmallEigenError::NotFinite);
    }
    Ok(sort_dense(&diag, &vectors, n))
}

/// Cyclic Jacobi on the leading `n` by `n` block of a row-major array of
/// stride `N`.
///
/// The block stays on the stack. [`jacobi_symmetric`] packs the same block
/// into a vector and calls this rotation kernel, so a fixed order and a
/// general order apply one sequence of rotations.
///
/// Eigenvalues occupy the first `n` entries, in ascending order. Column `j`
/// of `vectors` is the eigenvector of eigenvalue `j`. Entries beyond `n`
/// are zero.
///
/// # Errors
///
/// [`SmallEigenError::Shape`] when `n` is larger than `N`,
/// [`SmallEigenError::NotFinite`] when a leading entry is not finite,
/// [`SmallEigenError::SweepLimit`] when the sweep budget runs out.
pub fn jacobi_symmetric_fixed<const N: usize>(
    matrix: &[[f64; N]; N],
    n: usize,
) -> Result<([f64; N], [[f64; N]; N]), SmallEigenError> {
    if n > N {
        return Err(SmallEigenError::Shape);
    }
    let mut work = [[0.0; N]; N];
    let mut vectors = [[0.0; N]; N];
    for row in 0..n {
        for col in 0..n {
            let value = matrix[row][col];
            if !value.is_finite() {
                return Err(SmallEigenError::NotFinite);
            }
            work[row][col] = value;
        }
        vectors[row][row] = 1.0;
    }
    for row in 0..n {
        for col in (row + 1)..n {
            let mean = f64::midpoint(work[row][col], work[col][row]);
            work[row][col] = mean;
            work[col][row] = mean;
        }
    }
    diagonalize_block(&mut work, &mut vectors, n, SWEEP_BUDGET)?;
    let mut values = [0.0_f64; N];
    let mut basis = [[0.0; N]; N];
    for col in 0..n {
        let value = work[col][col];
        if !value.is_finite() {
            return Err(SmallEigenError::NotFinite);
        }
        values[col] = value;
        for row in 0..n {
            let component = vectors[row][col];
            if !component.is_finite() {
                return Err(SmallEigenError::NotFinite);
            }
            basis[row][col] = component;
        }
    }
    let mut order = [0usize; N];
    for index in 0..N {
        order[index] = index;
    }
    order[..n].sort_by(|&left, &right| values[left].total_cmp(&values[right]));
    let mut sorted_values = [0.0; N];
    let mut sorted_basis = [[0.0; N]; N];
    for (new_col, &old_col) in order.iter().take(n).enumerate() {
        sorted_values[new_col] = values[old_col];
        for row in 0..n {
            sorted_basis[row][new_col] = basis[row][old_col];
        }
    }
    Ok((sorted_values, sorted_basis))
}

/// One symmetric matrix addressed by row and column.
///
/// The allocating solver and the fixed-size solver both implement this, so
/// they call one rotation.
trait Entries {
    fn entry(&self, row: usize, col: usize) -> f64;
    fn put(&mut self, row: usize, col: usize, value: f64);
}

struct Strided<'a> {
    data: &'a mut [f64],
    stride: usize,
}

impl Entries for Strided<'_> {
    #[inline]
    fn entry(&self, row: usize, col: usize) -> f64 {
        self.data[row * self.stride + col]
    }

    #[inline]
    fn put(&mut self, row: usize, col: usize, value: f64) {
        self.data[row * self.stride + col] = value;
    }
}

impl<const N: usize> Entries for [[f64; N]; N] {
    #[inline]
    fn entry(&self, row: usize, col: usize) -> f64 {
        self[row][col]
    }

    #[inline]
    fn put(&mut self, row: usize, col: usize, value: f64) {
        self[row][col] = value;
    }
}

/// Scale, rotate and restore the leading block. On success the diagonal
/// holds the eigenvalues in their unscaled order and the columns of
/// `vectors` match.
fn diagonalize_block<M: Entries>(
    work: &mut M,
    vectors: &mut M,
    n: usize,
    max_sweeps: usize,
) -> Result<(), SmallEigenError> {
    let shift = scale_exponent(work, n);
    if shift != 0 {
        for row in 0..n {
            for col in 0..n {
                let value = ldexp_f64(work.entry(row, col), -shift);
                work.put(row, col, value);
            }
        }
    }
    let tolerance = relative_tolerance(n);
    if !relatively_converged(work, n, tolerance) {
        run_jacobi_sweeps(work, vectors, n, max_sweeps, tolerance)?;
    }
    if shift != 0 {
        let scale = ldexp_f64(1.0, shift);
        for index in 0..n {
            let value = work.entry(index, index) * scale;
            work.put(index, index, value);
        }
    }
    Ok(())
}

/// Eigenvalues and eigenvectors by Householder tridiagonalization and implicit QL.
///
/// The error of an eigenvalue is a rounding of the largest one in magnitude.
/// [`symmetric_eigh`] takes longer and also keeps the digits of the small
/// eigenvalues where the rows fall into groups of very different size. Parts of the matrix that no entry couples
/// are solved one by one, so an eigenvector is exactly zero outside its part.
/// The digits are the same on every processor.
///
/// # Errors
///
/// [`SmallEigenError::NotFinite`], [`SmallEigenError::Shape`], and
/// [`SmallEigenError::NotConverged`].
pub fn symmetric_tridiagonalized(a: &[f64], n: usize) -> Result<SymmetricEig, SmallEigenError> {
    let sym = load_symmetric(a, n)?;
    let (values, vectors) = tridiagonalized_pairs(&sym, n)?;
    with_bounds(&sym, values, vectors, n)
}

/// The pairs of [`symmetric_tridiagonalized`] without their bounds.
pub(crate) fn tridiagonalized_spectrum(
    a: &[f64],
    n: usize,
) -> Result<(Vec<f64>, Vec<f64>), SmallEigenError> {
    let sym = load_symmetric(a, n)?;
    tridiagonalized_pairs(&sym, n)
}

fn tridiagonalized_pairs(sym: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>), SmallEigenError> {
    let mut diag = Vec::with_capacity(n);
    let mut vectors = vec![0.0; n * n];
    for part in uncoupled_parts(sym, n) {
        let (values, rows) = part_pairs(sym, n, &part)?;
        for (row, &i) in rows.chunks_exact(part.len()).zip(&part) {
            vectors[i * n + diag.len()..][..part.len()].copy_from_slice(row);
        }
        diag.extend(values);
    }
    if !slice_finite(&vectors) {
        return Err(SmallEigenError::NotFinite);
    }
    Ok(sort_dense(&diag, &vectors, n))
}

/// The sets of rows of `sym` that no entry couples, each ordered by the size of
/// its diagonal entries.
///
/// An entry of at most `eps sqrt(|a_ii a_jj|)` counts as zero. Without it no
/// eigenvalue moves by more than `n eps` times the largest entry, and an
/// eigenvalue of a positive definite matrix moves by a rounding error of that
/// eigenvalue, however small it is (Demmel and Veselić 1992).
fn uncoupled_parts(sym: &[f64], n: usize) -> Vec<Vec<usize>> {
    let size: Vec<f64> = (0..n).map(|i| sym[i * n + i].abs()).collect();
    let root: Vec<f64> = size.iter().map(|size| size.sqrt()).collect();
    let mut rest: Vec<usize> = (0..n).collect();
    let mut parts = Vec::new();
    while !rest.is_empty() {
        let mut part = vec![rest.remove(0)];
        let mut next = 0;
        while next < part.len() {
            let i = part[next];
            next += 1;
            rest.retain(|&j| {
                let coupled = sym[i * n + j].abs() > f64::EPSILON * root[i] * root[j];
                if coupled {
                    part.push(j);
                }
                !coupled
            });
        }
        part.sort_by(|&i, &j| size[i].total_cmp(&size[j]).then(i.cmp(&j)));
        parts.push(part);
    }
    parts
}

/// Ascending eigenvalues of the rows and columns `part` of `sym`, and their
/// eigenvectors as the columns of a row-major matrix.
///
/// Householder reflections reduce the matrix to tridiagonal form from the last
/// row up (Martin, Reinsch, and Wilkinson, Numer. Math. 11, 181 (1968),
/// <https://doi.org/10.1007/BF02161841>). The reduction and the QL iteration
/// lose the small eigenvalues of a graded matrix unless its large entries stand
/// last, which is the order of `part`. Rows in two groups of very different size
/// lose them in either order.
fn part_pairs(
    sym: &[f64],
    n: usize,
    part: &[usize],
) -> Result<(Vec<f64>, Vec<f64>), SmallEigenError> {
    let m = part.len();
    let mut work = Vec::with_capacity(m * m);
    for &i in part {
        work.extend(part.iter().map(|&j| sym[i * n + j]));
    }
    let (off, weight) = reduce(&mut work, m);
    let diag: Vec<f64> = (0..m).map(|i| work[i * m + i]).collect();
    let tri = tridiagonal_eig(&diag, &off, TridiagVectors::All)?;
    let mut rows = tri.vectors.ok_or(SmallEigenError::NotConverged)?;
    reflect_back(&work, &weight, &mut rows, m);
    Ok((tri.values, rows))
}

/// Eigenvalues and eigenvectors of a symmetric matrix.
///
/// Every order uses cyclic Jacobi, which keeps the relative accuracy of a small
/// eigenvalue. [`symmetric_tridiagonalized`] is faster and does not.
///
/// # Errors
///
/// The errors of [`jacobi_symmetric`].
pub fn symmetric_eigh(a: &[f64], n: usize) -> Result<SymmetricEig, SmallEigenError> {
    jacobi_symmetric(a, n)
}

/// Eigenvalues of a symmetric tridiagonal matrix, and the vectors named by `which`.
///
/// `diag` has length `n` and `off` has length `n - 1`. Values are ascending.
///
/// # Errors
///
/// [`SmallEigenError::NotFinite`], [`SmallEigenError::Shape`], and
/// [`SmallEigenError::NotConverged`].
pub fn tridiagonal_eig(
    diag: &[f64],
    off: &[f64],
    which: TridiagVectors,
) -> Result<TridiagonalEig, SmallEigenError> {
    let n = diag.len();
    if !slice_finite(diag) || !slice_finite(off) {
        return Err(SmallEigenError::NotFinite);
    }
    if n == 0 {
        if !off.is_empty() {
            return Err(SmallEigenError::Shape);
        }
        return Ok(TridiagonalEig {
            values: Vec::new(),
            first: match which {
                TridiagVectors::First => Some(Vec::new()),
                _ => None,
            },
            vectors: match which {
                TridiagVectors::All => Some(Vec::new()),
                _ => None,
            },
        });
    }
    if off.len() + 1 != n {
        return Err(SmallEigenError::Shape);
    }
    if n == 1 {
        return Ok(TridiagonalEig {
            values: vec![diag[0]],
            first: match which {
                TridiagVectors::First => Some(vec![1.0]),
                _ => None,
            },
            vectors: match which {
                TridiagVectors::All => Some(vec![1.0]),
                _ => None,
            },
        });
    }
    implicit_ql(diag, off, which)
}

/// Every eigenpair of a symmetric tridiagonal matrix, in storage of the caller.
///
/// A loop that solves one small matrix per iteration keeps the three slices
/// between its solves, and nothing is allocated. `diag` holds the `n` diagonal
/// entries. `off` holds the `n - 1` couplings and one spare entry behind them,
/// whose value is not read. `vectors` has `n * n` entries, whose values are not
/// read.
///
/// On return `diag[j]` is an eigenvalue and `vectors[j * n..(j + 1) * n]` its
/// eigenvector. The pairs are those of [`tridiagonal_eig`], but they stay in the
/// order in which the iteration leaves them, which is not the ascending one.
/// `off` is used up. After an error the slices hold no result.
///
/// # Errors
///
/// [`SmallEigenError::NotFinite`], [`SmallEigenError::Shape`], and
/// [`SmallEigenError::NotConverged`].
pub fn tridiagonal_eig_in_place(
    diag: &mut [f64],
    off: &mut [f64],
    vectors: &mut [f64],
) -> Result<(), SmallEigenError> {
    let n = diag.len();
    let cells = n.checked_mul(n).ok_or(SmallEigenError::Shape)?;
    if off.len() != n || vectors.len() != cells {
        return Err(SmallEigenError::Shape);
    }
    if let Some(spare) = off.last_mut() {
        *spare = 0.0;
    }
    if !slice_finite(diag) || !slice_finite(off) {
        return Err(SmallEigenError::NotFinite);
    }
    set_identity(vectors, n);
    ql_sweeps(diag, off, &mut Columns::Full(vectors), n)?;
    if !slice_finite(diag) || !slice_finite(vectors) {
        return Err(SmallEigenError::NotFinite);
    }
    Ok(())
}

/// Trust-region step from an eigendecomposition, by the secular equation.
///
/// `values` and the columns of row-major `vectors` are eigenpairs of `B`.
/// `gradient` is `g` in `(B + λ I) s = -g`. `radius` is the Euclidean bound.
///
/// # Errors
///
/// [`SmallEigenError::NotFinite`], [`SmallEigenError::Shape`],
/// [`SmallEigenError::Radius`], and [`SmallEigenError::Secular`].
pub fn trust_region_step(
    values: &[f64],
    vectors: &[f64],
    gradient: &[f64],
    radius: f64,
) -> Result<TrustStep, SmallEigenError> {
    let n = values.len();
    let cells = n.checked_mul(n).ok_or(SmallEigenError::Shape)?;
    if vectors.len() != cells || gradient.len() != n {
        return Err(SmallEigenError::Shape);
    }
    if !slice_finite(values) || !slice_finite(vectors) || !slice_finite(gradient) {
        return Err(SmallEigenError::NotFinite);
    }
    if !radius.is_finite() || radius <= 0.0 {
        return Err(SmallEigenError::Radius);
    }
    if n == 0 {
        return Ok(TrustStep {
            step: Vec::new(),
            other: None,
            shift: 0.0,
            hard_case: false,
        });
    }
    secular_step(values, vectors, gradient, radius)
}

fn slice_finite(values: &[f64]) -> bool {
    values.iter().all(|value| value.is_finite())
}

fn load_symmetric(a: &[f64], n: usize) -> Result<Vec<f64>, SmallEigenError> {
    let cells = n.checked_mul(n).ok_or(SmallEigenError::Shape)?;
    if a.len() != cells {
        return Err(SmallEigenError::Shape);
    }
    if !slice_finite(a) {
        return Err(SmallEigenError::NotFinite);
    }
    if n <= 1 {
        return Ok(a.to_vec());
    }
    let mut sym = vec![0.0; cells];
    for i in 0..n {
        sym[i * n + i] = a[i * n + i];
        for j in (i + 1)..n {
            let mean = f64::midpoint(a[i * n + j], a[j * n + i]);
            sym[i * n + j] = mean;
            sym[j * n + i] = mean;
        }
    }
    Ok(sym)
}

fn identity(n: usize) -> Vec<f64> {
    let mut vectors = vec![0.0; n * n];
    set_identity(&mut vectors, n);
    vectors
}

fn set_identity(vectors: &mut [f64], n: usize) {
    vectors.fill(0.0);
    for i in 0..n {
        vectors[i * n + i] = 1.0;
    }
}

/// Sweeps of [`jacobi_symmetric`]. Cyclic Jacobi converges quadratically once
/// the couplings are small, so the number of sweeps grows only slowly with the
/// order.
const SWEEP_BUDGET: usize = 2 * UNORDERED_SWEEPS;

/// Sweeps before the diagonal is put in order.
///
/// Quadratic convergence needs the diagonal entries that approach one repeated
/// eigenvalue in successive rows (van Kempen, Numer. Math. 9, 19, 1966).
/// Otherwise a sweep gains only a constant factor. The order changes the
/// rounding, so a matrix that converges without it never gets there.
const UNORDERED_SWEEPS: usize = 64;

fn relative_tolerance(n: usize) -> f64 {
    let factor = gamma(n.saturating_mul(n).max(1));
    if factor.is_finite() && factor > 0.0 {
        factor
    } else {
        unit_roundoff()
    }
}

fn relatively_converged<M: Entries>(a: &M, n: usize, tolerance: f64) -> bool {
    for p in 0..n {
        let left = a.entry(p, p).abs().sqrt();
        for q in (p + 1)..n {
            let coupling = a.entry(p, q);
            if coupling == 0.0 {
                continue;
            }
            let limit = tolerance * left * a.entry(q, q).abs().sqrt();
            if coupling.abs() > limit {
                return false;
            }
        }
    }
    true
}

fn run_jacobi_sweeps<M: Entries>(
    work: &mut M,
    vectors: &mut M,
    n: usize,
    max_sweeps: usize,
    tolerance: f64,
) -> Result<(), SmallEigenError> {
    for sweep in 0..max_sweeps {
        if sweep >= UNORDERED_SWEEPS {
            order_diagonal(work, vectors, n);
        }
        for p in 0..n {
            for q in (p + 1)..n {
                rotate_pair(work, vectors, n, p, q);
            }
        }
        if relatively_converged(work, n, tolerance) {
            return Ok(());
        }
    }
    Err(SmallEigenError::SweepLimit { sweeps: max_sweeps })
}

/// Permutes `a` and the columns of `vectors` until the diagonal ascends.
fn order_diagonal<M: Entries>(a: &mut M, vectors: &mut M, n: usize) {
    for target in 0..n {
        let mut least = target;
        for candidate in (target + 1)..n {
            if a.entry(candidate, candidate) < a.entry(least, least) {
                least = candidate;
            }
        }
        if least == target {
            continue;
        }
        for i in 0..n {
            let (left, right) = (a.entry(i, target), a.entry(i, least));
            a.put(i, target, right);
            a.put(i, least, left);
        }
        for i in 0..n {
            let (upper, lower) = (a.entry(target, i), a.entry(least, i));
            a.put(target, i, lower);
            a.put(least, i, upper);
        }
        for row in 0..n {
            let (left, right) = (vectors.entry(row, target), vectors.entry(row, least));
            vectors.put(row, target, right);
            vectors.put(row, least, left);
        }
    }
}

fn rotate_pair<M: Entries>(a: &mut M, vectors: &mut M, n: usize, p: usize, q: usize) {
    let app = a.entry(p, p);
    let aqq = a.entry(q, q);
    let apq = a.entry(p, q);
    if apq == 0.0 {
        return;
    }
    let (cosine_2, sine_2, _) = safe_givens(aqq - app, apq + apq);
    let denom = 1.0 + cosine_2;
    let tangent = if denom == 0.0 {
        if sine_2 >= 0.0 { 1.0 } else { -1.0 }
    } else {
        sine_2 / denom
    };
    let (cosine, sine, _) = safe_givens(1.0, tangent);
    let update = tangent * apq;
    a.put(p, p, app - update);
    a.put(q, q, aqq + update);
    a.put(p, q, 0.0);
    a.put(q, p, 0.0);
    for i in 0..n {
        if i == p || i == q {
            continue;
        }
        let aip = a.entry(i, p);
        let aiq = a.entry(i, q);
        let new_p = cosine * aip - sine * aiq;
        let new_q = sine * aip + cosine * aiq;
        a.put(i, p, new_p);
        a.put(p, i, new_p);
        a.put(i, q, new_q);
        a.put(q, i, new_q);
    }
    for row in 0..n {
        let vp = vectors.entry(row, p);
        let vq = vectors.entry(row, q);
        vectors.put(row, p, cosine * vp - sine * vq);
        vectors.put(row, q, sine * vp + cosine * vq);
    }
}

fn binary_exponent(value: f64) -> Option<i32> {
    let field = ((value.abs().to_bits() >> 52) & 0x7ff) as i32;
    if field == 0 {
        None
    } else {
        Some(field - (f64::MAX_EXP - 1))
    }
}

fn scale_exponent<M: Entries>(a: &M, n: usize) -> i32 {
    let mut max_exp = i32::MIN;
    let mut min_exp = i32::MAX;
    let mut seen = false;
    for row in 0..n {
        for col in 0..n {
            let Some(exp) = binary_exponent(a.entry(row, col)) else {
                continue;
            };
            max_exp = max_exp.max(exp);
            min_exp = min_exp.min(exp);
            seen = true;
        }
    }
    if !seen {
        return 0;
    }
    let Some(normal_min) = binary_exponent(f64::MIN_POSITIVE) else {
        return 0;
    };
    let headroom = min_exp - normal_min;
    if headroom <= 0 {
        0
    } else {
        max_exp.min(headroom)
    }
}

fn sort_dense(diag: &[f64], vectors: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&left, &right| diag[left].total_cmp(&diag[right]));
    let values = order.iter().map(|&old| diag[old]).collect();
    let mut sorted = vec![0.0; n * n];
    for (new_col, &old_col) in order.iter().enumerate() {
        for row in 0..n {
            sorted[row * n + new_col] = vectors[row * n + old_col];
        }
    }
    (values, sorted)
}

/// The pairs together with their bounds.
fn with_bounds(
    sym: &[f64],
    values: Vec<f64>,
    vectors: Vec<f64>,
    n: usize,
) -> Result<SymmetricEig, SmallEigenError> {
    let unit = identity(n);
    let mut difference = vec![0.0; n * n];
    if sym_gev_exact_residual(sym, &unit, &vectors, &values, n, n, &mut difference).is_err() {
        return Err(SmallEigenError::NotFinite);
    }
    let residual_bound = norm_bound(&difference);
    let mut columns = vec![0.0; n * n];
    for row in 0..n {
        for col in 0..n {
            columns[col * n + row] = vectors[row * n + col];
        }
    }
    if gemm_exact_residual(&columns, &vectors, &unit, n, n, n, &mut difference).is_err() {
        return Err(SmallEigenError::NotFinite);
    }
    let orthogonality_bound = norm_bound(&difference);
    if !residual_bound.is_finite() || !orthogonality_bound.is_finite() {
        return Err(SmallEigenError::NotFinite);
    }
    Ok(SymmetricEig {
        values,
        vectors,
        residual_bound,
        orthogonality_bound,
    })
}

/// Upper bound on the Euclidean norm of numbers that `entries` holds after one
/// rounding each.
///
/// The rounding of the entries, the compensated sum of their squares, the root
/// and the product below are fewer than eight roundings.
fn norm_bound(entries: &[f64]) -> f64 {
    const ROUNDINGS: usize = 8;
    blue_norm2(entries) * (1.0 + gamma(ROUNDINGS))
}

/// The part of the eigenvectors that the QL iteration rotates along.
enum Columns<'a> {
    Skip,
    /// The first component of each vector.
    First(&'a mut [f64]),
    /// Vector `j` in entries `j * m .. (j + 1) * m`.
    Full(&'a mut [f64]),
}

fn implicit_ql(
    diag: &[f64],
    off: &[f64],
    which: TridiagVectors,
) -> Result<TridiagonalEig, SmallEigenError> {
    let m = diag.len();
    let mut d = diag.to_vec();
    let mut e = vec![0.0; m];
    e[..m - 1].copy_from_slice(off);
    let mut table = match which {
        TridiagVectors::Values => Vec::new(),
        TridiagVectors::First => {
            let mut first = vec![0.0; m];
            first[0] = 1.0;
            first
        }
        TridiagVectors::All => identity(m),
    };
    let mut columns = match which {
        TridiagVectors::Values => Columns::Skip,
        TridiagVectors::First => Columns::First(&mut table),
        TridiagVectors::All => Columns::Full(&mut table),
    };
    ql_sweeps(&mut d, &mut e, &mut columns, m)?;
    if !slice_finite(&d) || !slice_finite(&table) {
        return Err(SmallEigenError::NotFinite);
    }
    Ok(pack_tridiagonal(&d, &table, which, m))
}

/// Iterations of the implicit QL for one eigenvalue.
const QL_ITERATIONS: usize = 60;

fn ql_sweeps(
    d: &mut [f64],
    e: &mut [f64],
    columns: &mut Columns<'_>,
    m: usize,
) -> Result<(), SmallEigenError> {
    if m <= 1 {
        return Ok(());
    }
    for l in 0..m {
        let mut iter = 0usize;
        loop {
            let mm = deflated_end(d, e, l, m);
            if mm == l {
                break;
            }
            if iter >= QL_ITERATIONS {
                return Err(SmallEigenError::NotConverged);
            }
            iter += 1;
            wilkinson_chase(d, e, columns, m, l, mm);
        }
    }
    Ok(())
}

fn deflated_end(d: &[f64], e: &[f64], start: usize, m: usize) -> usize {
    let mut mm = start;
    while mm + 1 < m {
        let scale = d[mm].abs() + d[mm + 1].abs();
        if e[mm].abs() <= f64::EPSILON * scale {
            break;
        }
        mm += 1;
    }
    mm
}

fn wilkinson_chase(
    d: &mut [f64],
    e: &mut [f64],
    columns: &mut Columns<'_>,
    m: usize,
    start: usize,
    end: usize,
) {
    let mut g = (d[start + 1] - d[start]) / (2.0 * e[start]);
    let radius = hypot(g, 1.0);
    let signed = if g >= 0.0 { radius } else { -radius };
    g = d[end] - d[start] + e[start] / (g + signed);

    let mut sine = 1.0;
    let mut cosine = 1.0;
    let mut p = 0.0;
    let mut broke_underflow = false;
    for i in (start..end).rev() {
        let f = sine * e[i];
        let b = cosine * e[i];
        let radius = hypot(f, g);
        e[i + 1] = radius;
        if radius == 0.0 {
            d[i + 1] -= p;
            e[end] = 0.0;
            broke_underflow = true;
            break;
        }
        sine = f / radius;
        cosine = g / radius;
        g = d[i + 1] - p;
        let t = (d[i] - g) * sine + 2.0 * cosine * b;
        p = sine * t;
        d[i + 1] = g + p;
        g = cosine * t - b;
        rotate_columns(columns, m, i, sine, cosine);
    }
    if !broke_underflow {
        d[start] -= p;
        e[start] = g;
        e[end] = 0.0;
    }
}

fn rotate_columns(columns: &mut Columns<'_>, m: usize, i: usize, sine: f64, cosine: f64) {
    match columns {
        Columns::Skip => {}
        Columns::First(first) => {
            let current = first[i];
            let next = first[i + 1];
            first[i + 1] = sine * current + cosine * next;
            first[i] = cosine * current - sine * next;
        }
        Columns::Full(z) => {
            let col_i = i * m;
            let col_next = (i + 1) * m;
            for k in 0..m {
                let current = z[col_i + k];
                let next = z[col_next + k];
                z[col_next + k] = sine * current + cosine * next;
                z[col_i + k] = cosine * current - sine * next;
            }
        }
    }
}

fn pack_tridiagonal(d: &[f64], table: &[f64], which: TridiagVectors, m: usize) -> TridiagonalEig {
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&left, &right| d[left].total_cmp(&d[right]));
    let values = order.iter().map(|&old| d[old]).collect();
    let (first, vectors) = match which {
        TridiagVectors::Values => (None, None),
        TridiagVectors::First => {
            let first = order.iter().map(|&old| table[old]).collect();
            (Some(first), None)
        }
        TridiagVectors::All => {
            let mut vectors = vec![0.0; m * m];
            for (new_col, &old_col) in order.iter().enumerate() {
                let src = old_col * m;
                for row in 0..m {
                    vectors[row * m + new_col] = table[src + row];
                }
            }
            (None, Some(vectors))
        }
    };
    TridiagonalEig {
        values,
        first,
        vectors,
    }
}

/// Reduce the row-major symmetric `a` to tridiagonal form.
///
/// The diagonal of the form stays on the diagonal of `a`. Returned are the
/// couplings of rows `i` and `i + 1` and the weight `h = u.u / 2` of the
/// reflection `1 - u u^T / h` of each row, whose `u` is left in the row before
/// the diagonal. A weight of zero means that the row needed no reflection.
fn reduce(a: &mut [f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut off = vec![0.0; n - 1];
    let mut weight = vec![0.0; n];
    let mut p = vec![0.0; n];
    for i in (1..n).rev() {
        let (above, rest) = a.split_at_mut(i * n);
        let u = &mut rest[..i];
        let scale = u[..i - 1].iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        if scale == 0.0 {
            off[i - 1] = u[i - 1];
            continue;
        }
        let scale = scale.max(u[i - 1].abs());
        for x in u.iter_mut() {
            *x /= scale;
        }
        let square = ordered_dot(u, u);
        let last = u[i - 1];
        let g = if last >= 0.0 {
            -square.sqrt()
        } else {
            square.sqrt()
        };
        off[i - 1] = scale * g;
        let h = square - last * g;
        u[i - 1] = last - g;
        weight[i] = h;

        let p = &mut p[..i];
        p.fill(0.0);
        for (row, &x) in above.chunks_exact(n).zip(u.iter()) {
            for (sum, &entry) in p.iter_mut().zip(row) {
                *sum += x * entry;
            }
        }
        let half = ordered_dot(p, u) / (h + h);
        for (x, &y) in p.iter_mut().zip(u.iter()) {
            *x = (*x - half * y) / h;
        }
        for (row, (&uj, &pj)) in above.chunks_exact_mut(n).zip(u.iter().zip(p.iter())) {
            for (entry, (&uk, &pk)) in row.iter_mut().zip(u.iter().zip(p.iter())) {
                *entry -= uj * pk + pj * uk;
            }
        }
    }
    (off, weight)
}

/// Apply the reflections of [`reduce`] to the row-major `vectors`, one
/// eigenvector per column, in the reverse of the order in which they were made.
fn reflect_back(a: &[f64], weight: &[f64], vectors: &mut [f64], n: usize) {
    let mut sums = vec![0.0; n];
    for i in 1..n {
        if weight[i] == 0.0 {
            continue;
        }
        let u = &a[i * n..i * n + i];
        sums.fill(0.0);
        for (row, &x) in vectors.chunks_exact(n).zip(u) {
            for (sum, &entry) in sums.iter_mut().zip(row) {
                *sum += x * entry;
            }
        }
        for (row, &x) in vectors.chunks_exact_mut(n).zip(u) {
            let x = x / weight[i];
            for (entry, &sum) in row.iter_mut().zip(&sums) {
                *entry -= x * sum;
            }
        }
    }
}

/// Dot product summed in the order of the entries.
fn ordered_dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).fold(0.0, |sum, (a, b)| sum + a * b)
}

fn secular_step(
    values: &[f64],
    vectors: &[f64],
    gradient: &[f64],
    radius: f64,
) -> Result<TrustStep, SmallEigenError> {
    let n = values.len();
    let components = eigen_gradient(vectors, gradient, n);
    let lambda_min = values.iter().copied().fold(values[0], f64::min);

    if lambda_min > 0.0
        && let Some(coeff) = secular_coefficients(values, &components, 0.0)
        && blue_norm2(&coeff) <= radius
    {
        return Ok(interior_step(vectors, &coeff, n));
    }

    // Eigenvalues measured from the pole of the secular function. The
    // distance of the shift from the pole is the unknown, so it keeps its
    // digits when it is much smaller than the pole.
    let origin = lambda_min.min(0.0);
    let gaps: Vec<f64> = values.iter().map(|value| value - origin).collect();
    if lambda_min <= 0.0
        && let Some((index, coeff)) = null_space_step(values, &gaps, &components, gradient)
        && blue_norm2(&coeff) <= radius
    {
        if lambda_min == 0.0 {
            return Ok(interior_step(vectors, &coeff, n));
        }
        return Ok(hard_case_steps(
            vectors,
            &coeff,
            index,
            -lambda_min,
            radius,
            n,
        ));
    }

    let distance = boundary_distance(&gaps, &components, blue_norm2(gradient), radius)?;
    let coeff =
        secular_coefficients(&gaps, &components, distance).ok_or(SmallEigenError::Secular)?;
    Ok(TrustStep {
        step: apply_vectors(vectors, &coeff, n),
        other: None,
        shift: distance - origin,
        hard_case: false,
    })
}

fn interior_step(vectors: &[f64], coeff: &[f64], n: usize) -> TrustStep {
    TrustStep {
        step: apply_vectors(vectors, coeff, n),
        other: None,
        shift: 0.0,
        hard_case: false,
    }
}

fn eigen_gradient(vectors: &[f64], gradient: &[f64], n: usize) -> Vec<f64> {
    let mut column = vec![0.0; n];
    let mut components = vec![0.0; n];
    for col in 0..n {
        for row in 0..n {
            column[row] = vectors[row * n + col];
        }
        components[col] = dot2_seq(&column, gradient);
    }
    components
}

/// Step at the pole when the gradient has no component in the leftmost
/// invariant subspace, and the first eigenvector of that subspace.
///
/// The subspace holds the eigenvalues that the rounding of the largest one
/// does not separate from the lowest. A projection of the gradient within its
/// own rounding counts as zero.
fn null_space_step(
    values: &[f64],
    gaps: &[f64],
    components: &[f64],
    gradient: &[f64],
) -> Option<(usize, Vec<f64>)> {
    let n = values.len();
    let largest = values
        .iter()
        .fold(0.0_f64, |top, value| top.max(value.abs()));
    let width = gamma(n) * largest;
    let inside: Vec<f64> = components
        .iter()
        .zip(gaps)
        .filter_map(|(&component, &gap)| (gap <= width).then_some(component))
        .collect();
    if blue_norm2(&inside) > gamma(n) * blue_norm2(gradient) {
        return None;
    }
    let outside: Vec<f64> = components
        .iter()
        .zip(gaps)
        .map(|(&component, &gap)| if gap <= width { 0.0 } else { component })
        .collect();
    let index = gaps.iter().position(|&gap| gap <= width)?;
    Some((index, secular_coefficients(gaps, &outside, 0.0)?))
}

/// Coefficients `-g_i / (d_i + shift)` of the step in the eigenbasis, when
/// every one is finite and no denominator is negative.
fn secular_coefficients(diagonal: &[f64], components: &[f64], shift: f64) -> Option<Vec<f64>> {
    let mut coeff = Vec::with_capacity(diagonal.len());
    for (&value, &component) in diagonal.iter().zip(components) {
        if component == 0.0 {
            coeff.push(0.0);
            continue;
        }
        let denom = value + shift;
        if denom <= 0.0 {
            return None;
        }
        coeff.push(-component / denom);
    }
    coeff.iter().all(|value| value.is_finite()).then_some(coeff)
}

fn apply_vectors(vectors: &[f64], coeff: &[f64], n: usize) -> Vec<f64> {
    let mut step = vec![0.0; n];
    for row in 0..n {
        let mut sum = Sum2::new();
        for col in 0..n {
            sum.add_prod(vectors[row * n + col], coeff[col]);
        }
        step[row] = sum.value();
    }
    step
}

fn hard_case_steps(
    vectors: &[f64],
    coeff: &[f64],
    index: usize,
    shift: f64,
    radius: f64,
    n: usize,
) -> TrustStep {
    let mut particular = apply_vectors(vectors, coeff, n);
    let mut direction = vec![0.0; n];
    for row in 0..n {
        direction[row] = vectors[row * n + index];
    }
    let norm = blue_norm2(&direction);
    if norm != 0.0 && norm != 1.0 {
        for value in &mut direction {
            *value /= norm;
        }
    }
    let overlap = dot2_seq(&particular, &direction);
    if overlap != 0.0 {
        for (slot, &component) in particular.iter_mut().zip(&direction) {
            *slot -= overlap * component;
        }
    }
    let share = blue_norm2(&particular) / radius;
    let tau = if share < 1.0 {
        radius * ((1.0 - share) * (1.0 + share)).sqrt()
    } else {
        0.0
    };
    let mut plus = particular.clone();
    let mut minus = particular;
    for i in 0..n {
        let along = tau * direction[i];
        plus[i] += along;
        minus[i] -= along;
    }
    TrustStep {
        step: plus,
        other: if tau == 0.0 { None } else { Some(minus) },
        shift,
        hard_case: true,
    }
}

/// Distance of the shift from the pole at which the step has length `radius`.
///
/// Newton's iteration on `1 / radius - 1 / |s|` of Moré and Sorensen, kept
/// inside a bracket. The upper end of the bracket always gives a step inside
/// the ball, and it is the answer.
fn boundary_distance(
    gaps: &[f64],
    components: &[f64],
    gradient_norm: f64,
    radius: f64,
) -> Result<f64, SmallEigenError> {
    let lowest = gaps.iter().copied().fold(f64::INFINITY, f64::min);
    let start = gradient_norm / radius - lowest;
    if !start.is_finite() {
        return Err(SmallEigenError::Secular);
    }
    let mut lo = 0.0;
    let mut hi = feasible_upper(gaps, components, start.max(0.0), radius)?;
    let mut distance = hi;
    let mut shortfall = f64::INFINITY;
    for _ in 0..BRACKET_HALVINGS {
        // A step without a finite length is longer than every radius.
        let mut newton = lo;
        match secular_model(gaps, components, distance, radius) {
            Some((excess, decay)) => {
                if excess > 0.0 {
                    lo = distance;
                } else {
                    hi = distance;
                    shortfall = -excess;
                }
                if decay > 0.0 {
                    newton = distance + excess / decay;
                }
            }
            None => lo = distance,
        }
        if shortfall <= unit_roundoff() {
            break;
        }
        distance = if newton > lo && newton < hi {
            newton
        } else {
            bracket_mid(lo, hi)
        };
        if !(distance > lo && distance < hi) {
            break;
        }
    }
    // A closed bracket leaves the length of the step with its own rounding.
    const LENGTH_ROUNDINGS: usize = 16;
    if shortfall <= gamma(LENGTH_ROUNDINGS) {
        Ok(hi)
    } else {
        Err(SmallEigenError::Secular)
    }
}

/// Halvings that take the largest finite number below the smallest one.
const BRACKET_HALVINGS: usize =
    (f64::MAX_EXP - f64::MIN_EXP) as usize + f64::MANTISSA_DIGITS as usize;

fn feasible_upper(
    gaps: &[f64],
    components: &[f64],
    mut hi: f64,
    radius: f64,
) -> Result<f64, SmallEigenError> {
    for _ in 0..BRACKET_HALVINGS {
        if let Some(coeff) = secular_coefficients(gaps, components, hi)
            && blue_norm2(&coeff) <= radius
        {
            return Ok(hi);
        }
        hi = if hi == 0.0 {
            f64::MIN_POSITIVE
        } else {
            hi + hi
        };
        if !hi.is_finite() {
            break;
        }
    }
    Err(SmallEigenError::Secular)
}

/// Relative excess `|s| / radius - 1` of the step at `shift`, and the decay
/// `-d ln|s| / d shift` of its length, when that length is finite.
fn secular_model(gaps: &[f64], components: &[f64], shift: f64, radius: f64) -> Option<(f64, f64)> {
    let coeff = secular_coefficients(gaps, components, shift)?;
    let length = blue_norm2(&coeff);
    if !length.is_finite() {
        return None;
    }
    let mut decay = Sum2::new();
    for (&value, &gap) in coeff.iter().zip(gaps) {
        if value != 0.0 {
            let share = value / length;
            decay.add_prod(share, share / (gap + shift));
        }
    }
    Some((length / radius - 1.0, decay.value()))
}

fn bracket_mid(lo: f64, hi: f64) -> f64 {
    if lo > 0.0 && hi > 0.0 {
        let geometric = lo.sqrt() * hi.sqrt();
        if geometric > lo && geometric < hi {
            return geometric;
        }
    }
    f64::midpoint(lo, hi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng, rngs::StdRng};
    use rgsafemath_core::{
        blue_norm2, exact_dot_f64, gamma, ldexp_f64, solve_quadratic_real, sym_gev_exact_residual,
    };

    fn slack(ops: usize, scale: f64) -> f64 {
        let bound = gamma(ops) * scale.abs();
        if bound == 0.0 { 0.0 } else { bound.next_up() }
    }

    fn symmetrized(a: &[f64], n: usize) -> Vec<f64> {
        let mut sym = a.to_vec();
        for i in 0..n {
            for j in (i + 1)..n {
                let mean = 0.5 * (a[i * n + j] + a[j * n + i]);
                sym[i * n + j] = mean;
                sym[j * n + i] = mean;
            }
        }
        sym
    }

    fn fresh_residual(a: &[f64], eig: &SymmetricEig, n: usize) -> f64 {
        let sym = symmetrized(a, n);
        let mut identity = vec![0.0; n * n];
        for i in 0..n {
            identity[i * n + i] = 1.0;
        }
        let mut residual = vec![0.0; n * n];
        sym_gev_exact_residual(
            &sym,
            &identity,
            &eig.vectors,
            &eig.values,
            n,
            n,
            &mut residual,
        )
        .unwrap();
        blue_norm2(&residual)
    }

    fn random_symmetric(rng: &mut StdRng, n: usize) -> Vec<f64> {
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in i..n {
                let value = rng.random_range(-1.0..1.0);
                a[i * n + j] = value;
                a[j * n + i] = value;
            }
        }
        a
    }

    /// `||V^T V - I||_F` from entries that are one rounding of their exact value.
    fn exact_departure(vectors: &[f64], n: usize) -> f64 {
        let mut entries = Vec::with_capacity(n * n);
        for i in 0..n {
            for j in 0..n {
                let mut left: Vec<f64> = (0..n).map(|row| vectors[row * n + i]).collect();
                let mut right: Vec<f64> = (0..n).map(|row| vectors[row * n + j]).collect();
                if i == j {
                    left.push(-1.0);
                    right.push(1.0);
                }
                entries.push(exact_dot_f64(&left, &right));
            }
        }
        blue_norm2(&entries)
    }

    /// The conditions of a minimizer of the model in the ball, each within
    /// the rounding of its own scale.
    fn assert_minimizes(b: &[f64], values: &[f64], g: &[f64], radius: f64, found: &TrustStep) {
        let n = g.len();
        let largest = values
            .iter()
            .fold(0.0_f64, |top, value| top.max(value.abs()));
        for step in std::iter::once(&found.step).chain(&found.other) {
            let length = blue_norm2(step);
            let mut left = Vec::with_capacity(n);
            for i in 0..n {
                let mut row = b[i * n..(i + 1) * n].to_vec();
                let mut with = step.clone();
                row.extend([found.shift, 1.0]);
                with.extend([step[i], g[i]]);
                left.push(exact_dot_f64(&row, &with));
            }
            let scale = (largest + found.shift) * length + blue_norm2(g);
            assert!(
                blue_norm2(&left) <= slack(64 * n, scale),
                "equation {:e} at scale {scale:e}: {found:?}",
                blue_norm2(&left)
            );
            assert!(length <= radius + slack(32 * n, radius), "{found:?}");
            if found.shift > 0.0 {
                assert!(
                    (length - radius).abs() <= slack(32 * n, radius),
                    "length {length:e} of radius {radius:e}: {found:?}"
                );
            }
        }
        assert!(found.shift >= 0.0 && found.shift >= -values[0], "{found:?}");
    }

    #[test]
    fn empty_and_scalar_orders_are_exact() {
        let empty = symmetric_eigh(&[], 0).unwrap();
        assert!(empty.values.is_empty());
        assert!(empty.vectors.is_empty());
        assert_eq!(empty.residual_bound, 0.0);
        assert_eq!(empty.orthogonality_bound, 0.0);

        let one = jacobi_symmetric(&[4.0], 1).unwrap();
        assert_eq!(one.values, vec![4.0]);
        assert_eq!(one.vectors, vec![1.0]);
        assert_eq!(one.residual_bound, 0.0);
        assert_eq!(one.orthogonality_bound, 0.0);

        let tri = tridiagonal_eig(&[], &[], TridiagVectors::All).unwrap();
        assert!(tri.values.is_empty());
        assert!(tri.vectors.unwrap().is_empty());
        assert!(tri.first.is_none());

        let scalar = tridiagonal_eig(&[7.0], &[], TridiagVectors::First).unwrap();
        assert_eq!(scalar.values, vec![7.0]);
        assert_eq!(scalar.first.unwrap(), vec![1.0]);
        assert!(scalar.vectors.is_none());
    }

    #[test]
    fn nonfinite_input_and_a_bad_shape_are_refused() {
        assert!(matches!(
            jacobi_symmetric(&[f64::NAN], 1),
            Err(SmallEigenError::NotFinite)
        ));
        assert!(matches!(
            jacobi_symmetric(&[f64::INFINITY], 1),
            Err(SmallEigenError::NotFinite)
        ));
        assert!(matches!(
            tridiagonal_eig(&[1.0, f64::NAN], &[0.0], TridiagVectors::Values),
            Err(SmallEigenError::NotFinite)
        ));
        assert!(matches!(
            tridiagonal_eig(&[0.0], &[f64::NEG_INFINITY], TridiagVectors::Values),
            Err(SmallEigenError::NotFinite)
        ));
        assert!(matches!(
            trust_region_step(&[1.0], &[1.0], &[f64::NAN], 1.0),
            Err(SmallEigenError::NotFinite)
        ));
        assert!(matches!(
            trust_region_step(&[1.0], &[1.0], &[1.0], f64::INFINITY),
            Err(SmallEigenError::Radius)
        ));
        assert!(matches!(
            trust_region_step(&[1.0], &[1.0], &[1.0], 0.0),
            Err(SmallEigenError::Radius)
        ));
        assert!(matches!(
            jacobi_symmetric(&[1.0, 0.0], 2),
            Err(SmallEigenError::Shape)
        ));
        assert!(matches!(
            tridiagonal_eig(&[1.0, 2.0], &[], TridiagVectors::Values),
            Err(SmallEigenError::Shape)
        ));
    }

    #[test]
    fn an_empty_tridiagonal_matrix_returns_what_was_asked() {
        let first = tridiagonal_eig(&[], &[], TridiagVectors::First).unwrap();
        assert_eq!(first.first, Some(Vec::new()));
        assert!(first.vectors.is_none());
        let values = tridiagonal_eig(&[], &[], TridiagVectors::Values).unwrap();
        assert!(values.first.is_none() && values.vectors.is_none());
    }

    #[test]
    fn two_couplings_near_the_largest_number_have_a_mean() {
        let coupling = 1.5e308;
        let eig = jacobi_symmetric(&[0.0, coupling, coupling, 0.0], 2).unwrap();
        assert_eq!(eig.values, vec![-coupling, coupling]);
    }

    #[test]
    fn the_bounds_cover_the_exact_differences() {
        let mut rng = StdRng::seed_from_u64(20261223);
        let mut departed = 0;
        for n in 2..=9 {
            for _ in 0..40 {
                let a = random_symmetric(&mut rng, n);
                for eig in [
                    jacobi_symmetric(&a, n).unwrap(),
                    symmetric_tridiagonalized(&a, n).unwrap(),
                ] {
                    let departure = exact_departure(&eig.vectors, n);
                    assert!(
                        eig.orthogonality_bound >= departure,
                        "order {n}: bound {:e}, exact {departure:e}",
                        eig.orthogonality_bound
                    );
                    assert!(eig.residual_bound >= fresh_residual(&a, &eig, n));
                    assert!(eig.orthogonality_bound <= slack(64 * n, 1.0));
                    departed += usize::from(departure > 0.0);
                }
            }
        }
        assert!(departed > 600, "{departed} of 640 differ from orthogonal");
    }

    #[test]
    fn the_solves_inside_the_crate_return_the_pairs_of_the_public_ones() {
        let mut rng = StdRng::seed_from_u64(7);
        for n in [0usize, 1, 2, 5, 12] {
            let a = random_symmetric(&mut rng, n);
            let eig = jacobi_symmetric(&a, n).unwrap();
            assert_eq!(jacobi_spectrum(&a, n), (eig.values, eig.vectors));
            let eig = symmetric_tridiagonalized(&a, n).unwrap();
            assert_eq!(
                tridiagonalized_spectrum(&a, n).unwrap(),
                (eig.values, eig.vectors)
            );
        }
        let (values, vectors) = jacobi_spectrum(&[1.0, f64::INFINITY, f64::INFINITY, 1.0], 2);
        assert!(values.len() == 2 && values.iter().all(|value| value.is_nan()));
        assert!(vectors.len() == 4 && vectors.iter().all(|value| value.is_nan()));
    }

    #[test]
    fn a_sweep_limit_of_zero_refuses_an_off_diagonal_pair() {
        let err = jacobi_symmetric_limited(&[1.0, 0.5, 0.5, 1.0], 2, 0).unwrap_err();
        assert!(matches!(err, SmallEigenError::SweepLimit { sweeps: 0 }));
        let diag = jacobi_symmetric_limited(&[2.0, 0.0, 0.0, 3.0], 2, 0).unwrap();
        assert_eq!(diag.values, vec![2.0, 3.0]);
        assert_eq!(diag.residual_bound, 0.0);
    }

    #[test]
    fn repeated_and_nearly_degenerate_spectra_are_exact() {
        let eye = [2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0];
        let repeated = jacobi_symmetric(&eye, 3).unwrap();
        assert_eq!(repeated.values, vec![2.0, 2.0, 2.0]);
        assert_eq!(repeated.residual_bound, 0.0);
        assert_eq!(repeated.orthogonality_bound, 0.0);

        let swap = [0.0, 1.0, 1.0, 0.0];
        let indefinite = jacobi_symmetric(&swap, 2).unwrap();
        assert_eq!(indefinite.values, vec![-1.0, 1.0]);
        assert!(fresh_residual(&swap, &indefinite, 2) <= indefinite.residual_bound);
        assert!(indefinite.orthogonality_bound <= slack(32, 1.0));

        let coupling = ldexp_f64(1.0, -20);
        let pair = [1.0, coupling, coupling, 1.0];
        let split = jacobi_symmetric(&pair, 2).unwrap();
        assert_eq!(split.values[0].to_bits(), (1.0 - coupling).to_bits());
        assert_eq!(split.values[1].to_bits(), (1.0 + coupling).to_bits());
    }

    #[test]
    fn the_small_eigenvalue_of_a_graded_pair_keeps_its_digits() {
        let coupling = ldexp_f64(1.0, -20);
        let corner = ldexp_f64(1.0, -30);
        let matrix = [1.0, coupling, coupling, corner];
        let eig = jacobi_symmetric(&matrix, 2).unwrap();
        let (low, high) =
            solve_quadratic_real(1.0, -(1.0 + corner), corner - coupling * coupling).unwrap();
        assert!((eig.values[0] - low).abs() <= slack(32, low));
        assert!((eig.values[1] - high).abs() <= slack(32, high));
        assert!(fresh_residual(&matrix, &eig, 2) <= eig.residual_bound);
    }

    #[test]
    fn scaling_by_a_power_of_two_scales_the_eigenvalues() {
        let matrix = [4.0, 1.0, 1.0, 3.0];
        let base = jacobi_symmetric(&matrix, 2).unwrap();
        let factor = ldexp_f64(1.0, 10);
        let scaled: Vec<f64> = matrix.iter().map(|value| value * factor).collect();
        let got = jacobi_symmetric(&scaled, 2).unwrap();
        for (left, right) in base.values.iter().zip(&got.values) {
            assert_eq!((*left * factor).to_bits(), right.to_bits());
        }
    }

    #[test]
    fn tridiagonal_requests_share_one_spectrum() {
        let order = 8usize;
        let diag = vec![2.0; order];
        let off = vec![-1.0; order - 1];
        let full = tridiagonal_eig(&diag, &off, TridiagVectors::All).unwrap();
        let values = tridiagonal_eig(&diag, &off, TridiagVectors::Values).unwrap();
        let first = tridiagonal_eig(&diag, &off, TridiagVectors::First).unwrap();
        assert_eq!(values.values, full.values);
        assert!(values.vectors.is_none());
        assert!(values.first.is_none());
        let vectors = full.vectors.unwrap();
        let head: Vec<f64> = (0..order).map(|col| vectors[col]).collect();
        assert_eq!(first.first.unwrap(), head);
        assert!(first.vectors.is_none());

        let mut dense = vec![0.0; order * order];
        for i in 0..order {
            dense[i * order + i] = 2.0;
            if i + 1 < order {
                dense[i * order + i + 1] = -1.0;
                dense[(i + 1) * order + i] = -1.0;
            }
        }
        let jac = jacobi_symmetric(&dense, order).unwrap();
        for (k, got) in full.values.iter().enumerate() {
            let exact =
                2.0 - 2.0 * (std::f64::consts::PI * (k + 1) as f64 / (order as f64 + 1.0)).cos();
            assert!((got - exact).abs() <= slack(64, 4.0));
            assert!((got - jac.values[k]).abs() <= jac.residual_bound.max(slack(64, 4.0)));
        }
        let reduced = symmetric_tridiagonalized(&dense, order).unwrap();
        assert!(fresh_residual(&dense, &reduced, order) <= reduced.residual_bound);
        for (left, right) in reduced.values.iter().zip(&jac.values) {
            assert!((left - right).abs() <= reduced.residual_bound + jac.residual_bound);
        }
    }

    /// The rotations call no function of the host's math library, so one
    /// record holds on every host.
    #[test]
    fn the_tridiagonal_solution_has_the_same_bits_on_every_host() {
        let diag = [2.0, -0.75, 1.5, 0.3125, -1.25, 0.875, 1.0];
        let off = [1.0, 0.5, -0.625, 1.125, 0.25, -0.875];
        let eig = tridiagonal_eig(&diag, &off, TridiagVectors::First).unwrap();
        let first = eig.first.unwrap();

        // The first components are quadrature weights after squaring.
        // Check all 2n moments by direct multiplication of the tridiagonal
        // matrix. Division by four puts its row norm below one.
        let mut column = [0.0; 7];
        column[0] = 1.0;
        for degree in 0..14 {
            let moment: f64 = eig
                .values
                .iter()
                .zip(&first)
                .map(|(&lambda, &q)| q * q * (lambda / 4.0).powi(degree))
                .sum();
            assert!(
                (moment - column[0]).abs() <= slack(64, 1.0),
                "moment {degree}: {moment} against {}",
                column[0]
            );
            let mut next = std::array::from_fn(|i| diag[i] * column[i]);
            for (i, &edge) in off.iter().enumerate() {
                next[i] += edge * column[i + 1];
                next[i + 1] += edge * column[i];
            }
            column = next.map(|value| value / 4.0);
        }
        let bits: Vec<u64> = eig
            .values
            .iter()
            .chain(&first)
            .map(|x| x.to_bits())
            .collect();
        let record = [
            0xbffe_2c22_d8d5_c35d,
            0xbff2_9550_65ae_a91a,
            0x3faf_04c3_f180_bf36,
            0x3fe3_b180_5287_4d6e,
            0x3ffc_fc42_3dc5_29ad,
            0x3ffe_14ed_b2d1_f168,
            0x4002_efae_828e_d258,
            0x3f8c_8c81_c969_dddf,
            0xbfd2_eafc_dfeb_8a6a,
            0xbf88_2ff4_e049_d6de,
            0x3fb4_457e_bdcd_3c6c,
            0x3fc1_3ed1_fc1e_fafe,
            0xbfd1_86cf_f22c_a048,
            0xbfec_d9dd_66f4_a1e9,
        ];
        assert_eq!(bits, record);
    }

    #[test]
    fn a_solve_in_borrowed_storage_returns_the_pairs_of_the_owned_one() {
        const LARGEST: usize = 12;
        let mut rng = StdRng::seed_from_u64(20261224);
        // One set of slices serves every order, so each solve finds used storage.
        let mut values = [f64::NAN; LARGEST];
        let mut couplings = [f64::NAN; LARGEST];
        let mut vectors = [f64::NAN; LARGEST * LARGEST];
        for n in 0..=LARGEST {
            let diag: Vec<f64> = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();
            let off: Vec<f64> = (1..n).map(|_| rng.random_range(-1.0..1.0)).collect();
            let owned = tridiagonal_eig(&diag, &off, TridiagVectors::All).unwrap();
            let table = owned.vectors.unwrap();

            let values = &mut values[..n];
            let vectors = &mut vectors[..n * n];
            values.copy_from_slice(&diag);
            couplings[..off.len()].copy_from_slice(&off);
            tridiagonal_eig_in_place(values, &mut couplings[..n], vectors).unwrap();

            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&left, &right| values[left].total_cmp(&values[right]));
            for (col, &j) in order.iter().enumerate() {
                assert_eq!(values[j].to_bits(), owned.values[col].to_bits());
                for row in 0..n {
                    assert_eq!(
                        vectors[j * n + row].to_bits(),
                        table[row * n + col].to_bits(),
                        "order {n}, vector {j}, component {row}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_solve_in_borrowed_storage_refuses_bad_entries_and_shapes() {
        let solve = |diag: &[f64], off: &[f64], cells: usize| {
            tridiagonal_eig_in_place(&mut diag.to_vec(), &mut off.to_vec(), &mut vec![0.0; cells])
        };
        assert_eq!(
            solve(&[1.0, f64::NAN], &[0.5, 0.0], 4),
            Err(SmallEigenError::NotFinite)
        );
        assert_eq!(
            solve(&[1.0, 2.0], &[f64::INFINITY, 0.0], 4),
            Err(SmallEigenError::NotFinite)
        );
        for (couplings, cells) in [(1, 4), (3, 4), (2, 3), (2, 5)] {
            assert_eq!(
                solve(&[1.0, 2.0], &vec![0.0; couplings], cells),
                Err(SmallEigenError::Shape),
                "{couplings} couplings, {cells} cells"
            );
        }
        // The spare entry is not an entry of the matrix.
        assert_eq!(solve(&[1.0, 2.0], &[0.5, f64::NAN], 4), Ok(()));
    }

    #[test]
    fn a_positive_definite_step_inside_the_ball_is_the_newton_step() {
        let step =
            trust_region_step(&[2.0, 3.0], &[1.0, 0.0, 0.0, 1.0], &[1.0, 0.0], 10.0).unwrap();
        assert!(!step.hard_case);
        assert!(step.other.is_none());
        assert_eq!(step.shift, 0.0);
        assert_eq!(step.step[0].to_bits(), (-0.5f64).to_bits());
        assert_eq!(step.step[1], 0.0);
    }

    #[test]
    fn the_secular_root_lands_on_the_trust_sphere() {
        let step = trust_region_step(&[2.0, 3.0], &[1.0, 0.0, 0.0, 1.0], &[4.0, 0.0], 1.0).unwrap();
        assert!(!step.hard_case);
        assert!(step.other.is_none());
        assert_eq!(step.shift.to_bits(), 2.0f64.to_bits());
        assert_eq!(step.step[0].to_bits(), (-1.0f64).to_bits());
        assert_eq!(step.step[1], 0.0);
        assert!((blue_norm2(&step.step) - 1.0).abs() <= slack(8, 1.0));
    }

    #[test]
    fn the_hard_case_returns_both_boundary_steps() {
        let values = [-1.0, 2.0];
        let vectors = [1.0, 0.0, 0.0, 1.0];
        let gradient = [0.0, 1.0];
        let radius = 2.0;
        let step = trust_region_step(&values, &vectors, &gradient, radius).unwrap();
        assert!(step.hard_case);
        assert_eq!(step.shift, 1.0);
        let other = step.other.expect("second hard-case step");
        assert!(step.step[0] != 0.0);
        assert_eq!(step.step[0].to_bits(), (-other[0]).to_bits());
        assert_eq!(step.step[1].to_bits(), other[1].to_bits());
        for candidate in [&step.step, &other] {
            let norm = blue_norm2(candidate);
            assert!((norm - radius).abs() <= slack(8, radius));
            let first = (values[0] + step.shift) * candidate[0] + gradient[0];
            let second = (values[1] + step.shift) * candidate[1] + gradient[1];
            assert!(first.abs() <= slack(8, 1.0));
            assert!(second.abs() <= slack(8, 1.0));
        }

        let exchanged =
            trust_region_step(&[2.0, -1.0], &[0.0, 1.0, 1.0, 0.0], &gradient, radius).unwrap();
        assert!(exchanged.hard_case);
        assert_eq!(exchanged.step[0].to_bits(), step.step[0].to_bits());
        assert_eq!(exchanged.step[1].to_bits(), step.step[1].to_bits());
    }

    #[test]
    fn a_component_along_the_lowest_mode_meets_the_radius_at_every_size() {
        let b = [-1.0, 0.0, 0.0, 2.0];
        let unit = [1.0, 0.0, 0.0, 1.0];
        for decade in 0..=320 {
            let gradient = [10f64.powi(-decade), 1.0];
            let found = trust_region_step(&[-1.0, 2.0], &unit, &gradient, 2.0).unwrap();
            assert_minimizes(&b, &[-1.0, 2.0], &gradient, 2.0, &found);
            assert_eq!(found.hard_case, decade >= 16, "1e-{decade}");
            assert_eq!(found.other.is_some(), found.hard_case);
            if !found.hard_case {
                assert!(found.step[0] < 0.0, "the step goes down the slope");
            }
        }
    }

    #[test]
    fn a_projection_within_its_rounding_is_the_hard_case() {
        let mut rng = StdRng::seed_from_u64(3);
        let mut rounded = 0;
        for n in 2..=8 {
            for _ in 0..40 {
                let a = random_symmetric(&mut rng, n);
                let eig = jacobi_symmetric(&a, n).unwrap();
                if eig.values[0] >= 0.0 {
                    continue;
                }
                // A gradient in the span of every mode but the lowest.
                let mut coeff: Vec<f64> = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();
                coeff[0] = 0.0;
                let gradient = apply_vectors(&eig.vectors, &coeff, n);
                rounded += usize::from(eigen_gradient(&eig.vectors, &gradient, n)[0] != 0.0);
                let radius = 1.0e3;
                let found =
                    trust_region_step(&eig.values, &eig.vectors, &gradient, radius).unwrap();
                assert_minimizes(&a, &eig.values, &gradient, radius, &found);
                assert!(found.hard_case && found.other.is_some(), "{found:?}");
            }
        }
        assert!(rounded > 100, "{rounded} projections are not zero");
    }

    #[test]
    fn random_models_are_minimized_in_the_ball() {
        let mut rng = StdRng::seed_from_u64(11);
        for n in 1..=8 {
            for _ in 0..100 {
                let a = random_symmetric(&mut rng, n);
                let eig = jacobi_symmetric(&a, n).unwrap();
                let gradient: Vec<f64> = (0..n).map(|_| rng.random_range(-1.0..1.0)).collect();
                let radius = 10f64.powf(rng.random_range(-6.0..6.0));
                let found =
                    trust_region_step(&eig.values, &eig.vectors, &gradient, radius).unwrap();
                assert_minimizes(&a, &eig.values, &gradient, radius, &found);
            }
        }
    }

    #[test]
    fn the_hard_case_does_not_depend_on_the_scale_of_the_model() {
        let unit = [1.0, 0.0, 0.0, 1.0];
        let base = trust_region_step(&[-1.0, 2.0], &unit, &[0.0, 1.0], 2.0).unwrap();
        for exponent in [-300, -60, 60, 300] {
            let scale = ldexp_f64(1.0, exponent);
            let found =
                trust_region_step(&[-scale, 2.0 * scale], &unit, &[0.0, scale], 2.0).unwrap();
            assert!(found.hard_case, "2^{exponent}");
            assert_eq!(found.shift, base.shift * scale);
            assert_eq!(found.step, base.step);
            assert_eq!(found.other, base.other);
        }
    }

    #[test]
    fn negative_curvature_with_a_zero_gradient_uses_both_signs() {
        let step =
            trust_region_step(&[-4.0, 5.0], &[1.0, 0.0, 0.0, 1.0], &[0.0, 0.0], 0.5).unwrap();
        assert!(step.hard_case);
        assert_eq!(step.shift, 4.0);
        let other = step.other.expect("second null step");
        assert_eq!(step.step[0].abs().to_bits(), 0.5f64.to_bits());
        assert_eq!(step.step[1], 0.0);
        assert_eq!(other[0].to_bits(), (-step.step[0]).to_bits());
        assert_eq!(other[1], 0.0);
    }

    #[test]
    fn a_fixed_block_matches_the_allocating_solver() {
        let mut rng = StdRng::seed_from_u64(29);
        for n in 0..=6 {
            for _ in 0..20 {
                let mut matrix = [[0.0; 6]; 6];
                for row in 0..n {
                    for col in row..n {
                        let value = rng.random_range(-2.0..2.0);
                        matrix[row][col] = value;
                        matrix[col][row] = value;
                    }
                }
                let flat = pack6(&matrix, n);
                let heap = jacobi_symmetric(&flat, n).unwrap();
                let (values, vectors) = jacobi_symmetric_fixed(&matrix, n).unwrap();
                for index in 0..n {
                    assert_eq!(values[index].to_bits(), heap.values[index].to_bits());
                    for row in 0..n {
                        assert_eq!(
                            vectors[row][index].to_bits(),
                            heap.vectors[row * n + index].to_bits()
                        );
                    }
                }
            }
        }
        for scale in [1e-20, 1.0, 1e10] {
            let mut matrix = [[0.0; 6]; 6];
            for row in 0..6 {
                for col in 0..6 {
                    matrix[row][col] = scale / (row + col + 1) as f64;
                }
            }
            let flat: Vec<f64> = (0..36).map(|index| matrix[index / 6][index % 6]).collect();
            let heap = jacobi_symmetric(&flat, 6).unwrap();
            let (values, _) = jacobi_symmetric_fixed(&matrix, 6).unwrap();
            for index in 0..6 {
                assert_eq!(
                    values[index].to_bits(),
                    heap.values[index].to_bits(),
                    "{scale:e}"
                );
            }
        }
        assert!(matches!(
            jacobi_symmetric_fixed(&[[f64::NAN; 4]; 4], 4),
            Err(SmallEigenError::NotFinite)
        ));
        assert!(matches!(
            jacobi_symmetric_fixed(&[[0.0; 4]; 4], 5),
            Err(SmallEigenError::Shape)
        ));
    }

    fn pack6(matrix: &[[f64; 6]; 6], n: usize) -> Vec<f64> {
        let mut flat = vec![0.0; n * n];
        for row in 0..n {
            for col in 0..n {
                flat[row * n + col] = matrix[row][col];
            }
        }
        flat
    }
}
