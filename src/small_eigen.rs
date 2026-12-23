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
//! `symmetric_eigh` selects Jacobi or tridiagonalization. The order where
//! tridiagonalization takes over is recorded with the graded-matrix
//! comparison.

use thiserror::Error;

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
/// `shift` is `λ`. In the hard case `other` is the second boundary step,
/// the opposite sign of the component in the leftmost invariant subspace.
/// Both steps meet the radius and the same shifted equation.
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
    let _ = (a, n);
    Err(SmallEigenError::SweepLimit { sweeps: 0 })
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
    let _ = (a, n, max_sweeps);
    Err(SmallEigenError::SweepLimit { sweeps: 0 })
}

/// Eigenvalues and eigenvectors by Householder tridiagonalization and implicit QL.
///
/// # Errors
///
/// [`SmallEigenError::NotFinite`], [`SmallEigenError::Shape`], and
/// [`SmallEigenError::NotConverged`].
pub fn symmetric_tridiagonalized(a: &[f64], n: usize) -> Result<SymmetricEig, SmallEigenError> {
    let _ = (a, n);
    Err(SmallEigenError::SweepLimit { sweeps: 0 })
}

/// Eigenvalues and eigenvectors, Jacobi below the measured cutoff and
/// tridiagonalization above it.
///
/// # Errors
///
/// The errors of the method that runs.
pub fn symmetric_eigh(a: &[f64], n: usize) -> Result<SymmetricEig, SmallEigenError> {
    let _ = (a, n);
    Err(SmallEigenError::SweepLimit { sweeps: 0 })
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
    let _ = (diag, off, which);
    Err(SmallEigenError::SweepLimit { sweeps: 0 })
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
    let _ = (values, vectors, gradient, radius);
    Err(SmallEigenError::SweepLimit { sweeps: 0 })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rgsafemath_core::{
        blue_norm2, gamma, ldexp_f64, solve_quadratic_real, sym_gev_exact_residual,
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
}
