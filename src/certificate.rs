//! A-posteriori Newton--Kantorovich, adjoint functional, Morse-gap and
//! log-determinant bounds.
//!
//! The caller supplies operator-norm majorants in one consistent norm on the
//! primal space, together with the matching dual norm for linear functionals
//! and the induced operator norm for linear maps. This module only combines
//! those proved inputs; it does not estimate a Lipschitz constant from sampled
//! Jacobians. All arithmetic is IEEE 754 `f64` in the default rounding mode,
//! round to nearest with ties to even. This module does not change that mode
//! and does not use directed rounding or interval arithmetic, so each returned
//! quantity is the nearest estimate of the corresponding analytical majorant
//! rather than a machine-rigorous enclosure. Products of three or more majorants
//! keep their binary exponents apart until one final scaling, so a bound
//! underflows or overflows only when its exact value does. The exceptions are
//! the matrix products in [`partitioned_inverse_bounds`] and
//! [`log_det_change`], which run from left to right. A non-finite bound is
//! returned as [`CertificateError::InvalidMajorant`].
//!
//! References:
//! - L. V. Kantorovich and G. P. Akilov, *Functional Analysis*, 2nd ed.,
//!   Chapter XVIII ("Newton's Method"), Pergamon, 1982,
//!   <https://doi.org/10.1016/B978-0-08-023036-8.50024-2>;
//!   W. B. Gragg and R. A. Tapia, *Optimal Error Bounds for the
//!   Newton--Kantorovich Theorem*, SIAM J. Numer. Anal. 11 (1974) 10--13,
//!   <https://doi.org/10.1137/0711002>.
//! - R. Becker and R. Rannacher, *An optimal control approach to a posteriori
//!   error estimation in finite element methods*, Acta Numer. 10 (2001)
//!   1--102, <https://doi.org/10.1017/S0962492901000010>.
//! - H. Weyl, *Das asymptotische Verteilungsgesetz der Eigenwerte linearer
//!   partieller Differentialgleichungen*, Math. Ann. 71 (1912) 441--479,
//!   <https://doi.org/10.1007/BF01456804>.
//! - F. Robert, *Blocs-H-matrices et convergence des methodes iteratives
//!   classiques par blocs*, Linear Algebra Appl. 2 (1969) 223--265,
//!   <https://doi.org/10.1016/0024-3795(69)90029-9>.
//! - B. Simon, *Notes on infinite determinants of Hilbert space operators*,
//!   Adv. Math. 24 (1977) 244--273,
//!   <https://doi.org/10.1016/0001-8708(77)90057-3>.

use core::fmt;

/// A failure to prove an a-posteriori bound from the supplied majorants.
///
/// The enum is non-exhaustive, so a `match` outside this crate needs a
/// wildcard arm.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum CertificateError {
    /// An input was negative or non-finite.
    InvalidMajorant {
        /// Name of the invalid input.
        input: &'static str,
        /// Supplied value.
        value: f64,
    },
    /// The Newton--Kantorovich smallness condition `h <= 1/2` failed.
    NoExistenceBall {
        /// Affine-invariant Kantorovich parameter.
        h: f64,
    },
    /// The perturbation enclosure reaches the spectral origin.
    UnresolvedMorseGap {
        /// Distance of the computed spectrum from zero.
        gap: f64,
        /// Residual-induced operator perturbation plus eigensolver roundoff.
        uncertainty: f64,
    },
    /// A table of block norms does not have the size its order asks for.
    Dimension {
        /// Name of the table.
        input: &'static str,
        /// Supplied length.
        len: usize,
        /// Expected length.
        expected: usize,
    },
    /// The coupling between the blocks outweighs their diagonal, so the
    /// comparison matrix of [`block_inverse_bounds`] is not positive definite.
    CouplingDominates {
        /// Block whose pivot is not positive.
        block: usize,
        /// The pivot.
        pivot: f64,
    },
    /// The perturbation is not small against the matrix: its norm relative to
    /// the matrix is not below one, and an eigenvalue may cross zero.
    LargePerturbation {
        /// Frobenius bound on the relative perturbation.
        relative: f64,
    },
}

impl fmt::Display for CertificateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMajorant { input, value } => {
                write!(f, "invalid certificate majorant {input}={value:.16e}")
            }
            Self::NoExistenceBall { h } => {
                write!(f, "Newton--Kantorovich condition failed: h={h:.16e} > 1/2")
            }
            Self::UnresolvedMorseGap { gap, uncertainty } => write!(
                f,
                "Morse gap unresolved: gap={gap:.16e}, uncertainty={uncertainty:.16e}"
            ),
            Self::Dimension {
                input,
                len,
                expected,
            } => write!(
                f,
                "certificate table {input} has {len} entries, expected {expected}"
            ),
            Self::CouplingDominates { block, pivot } => write!(
                f,
                "comparison matrix not positive definite: pivot {pivot:.16e} of block {block}"
            ),
            Self::LargePerturbation { relative } => {
                write!(f, "relative perturbation {relative:.16e} is not below one")
            }
        }
    }
}

impl std::error::Error for CertificateError {}

/// Newton--Kantorovich ball evaluated from caller-supplied majorants.
///
/// Instances are constructed by [`kantorovich_ball`], which validates the
/// majorants and enforces `h <= 1/2` so a negative radius or nonlinear
/// remainder cannot be forged. The radius and remainder are IEEE 754
/// binary64 evaluations in the default mode, round to nearest, ties to
/// even. This module does not change that mode.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct KantorovichBall {
    newton_step: f64,
    h: f64,
    radius: f64,
    nonlinear_remainder: f64,
}

impl KantorovichBall {
    /// Norm of the exact Newton correction `||J(x0)^{-1} F(x0)||`.
    #[must_use]
    pub const fn newton_step(&self) -> f64 {
        self.newton_step
    }

    /// Affine-invariant Kantorovich parameter `h = ||J(x0)^{-1}|| Lip(J) ||J(x0)^{-1} F(x0)||`.
    #[must_use]
    pub const fn h(&self) -> f64 {
        self.h
    }

    /// Estimate of the existence radius `2 eta / (1 + sqrt(1 - 2 h))`.
    ///
    /// Each operation is IEEE 754 binary64 in the default mode, round to
    /// nearest, ties to even. This module does not change that mode.
    #[must_use]
    pub const fn radius(&self) -> f64 {
        self.radius
    }

    /// Estimate of the nonlinear displacement `h * radius / (1 + sqrt(1 - 2 h))`.
    ///
    /// Each operation is IEEE 754 binary64 in the default mode, round to
    /// nearest, ties to even. This module does not change that mode.
    #[must_use]
    pub const fn nonlinear_remainder(&self) -> f64 {
        self.nonlinear_remainder
    }
}

/// Adjoint functional estimate and its second-order remainder.
///
/// Instances are constructed by [`adjoint_functional_bar`]; the struct is
/// non-exhaustive, so it cannot be built by a struct literal outside this
/// crate. Each stored value is an IEEE 754 binary64 evaluation in the
/// default mode, round to nearest, ties to even. This module does not
/// change that mode.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct AdjointFunctionalBar {
    /// Absolute first-order dual-weighted residual `|lambda^T F(x0)|`.
    pub first_order: f64,
    /// Linear displacement remainder plus the quadratic functional remainder.
    pub remainder: f64,
    /// Sum of `first_order` and `remainder`.
    pub total: f64,
}

/// Estimate of the distance from zero of a perturbed self-adjoint spectrum.
///
/// Instances are constructed by [`certify_morse_gap`]; the struct is
/// non-exhaustive, so it cannot be built by a struct literal outside this
/// crate. Each stored value is an IEEE 754 binary64 evaluation in the
/// default mode, round to nearest, ties to even. This module does not
/// change that mode.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct MorseGap {
    /// Gap of the computed projected operator.
    pub computed: f64,
    /// Residual-induced perturbation plus eigensolver roundoff.
    pub uncertainty: f64,
    /// Estimate of the real value `computed - uncertainty`.
    ///
    /// `computed` is the supplied gap. `uncertainty` is the round-to-nearest
    /// evaluation of `operator_lipschitz * radius + eigensolver_roundoff`.
    /// Their difference is IEEE 754 binary64 in the default mode, round to
    /// nearest, ties to even. This module does not change that mode, so the
    /// stored value is the nearest representable estimate of that real
    /// expression.
    pub certified: f64,
}

fn nonnegative(input: &'static str, value: f64) -> Result<f64, CertificateError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else if value == 0.0 {
        // -0.0 compares equal to zero and would otherwise keep its sign bit.
        Ok(0.0)
    } else {
        Err(CertificateError::InvalidMajorant { input, value })
    }
}

fn positive(input: &'static str, value: f64) -> Result<f64, CertificateError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(CertificateError::InvalidMajorant { input, value })
    }
}

/// Product of finite nonnegative factors that underflows or overflows only
/// when the exact product does.
///
/// A left-to-right product can flush an intermediate to zero or infinity
/// while the exact result is representable, as in `0.5 * h * r * r` with a
/// subnormal `h` and `r` near `f64::MAX`. The significands in `[0.5, 1)` are
/// multiplied apart from the binary exponents, so their running product
/// stays within `[2^-N, 1)`, and the exponent is applied by one correctly
/// rounded scaling.
fn scaled_product<const N: usize>(factors: [f64; N]) -> f64 {
    let mut significand = 1.0;
    let mut exponent = 0_i32;
    for factor in factors {
        if factor == 0.0 {
            return 0.0;
        }
        let (mantissa, power) = libm::frexp(factor);
        significand *= mantissa;
        exponent += power;
    }
    libm::scalbn(significand, exponent)
}

/// Evaluate the classical Newton--Kantorovich existence ball.
///
/// Given a chosen primal norm `||.||` and its induced operator norm on linear
/// maps, `inverse_norm` bounds `||J(x0)^{-1}||`, `newton_step` is
/// `eta = ||J(x0)^{-1} F(x0)||`, and `jacobian_lipschitz` bounds the operator
/// Lipschitz ratio `||J(x) - J(y)|| / ||x - y||` on the ball. Since the
/// returned existence radius satisfies `r <= 2 eta` whenever `h <= 1/2`, a
/// Lipschitz bound valid on `B(x0, 2 eta)` suffices prior to evaluating `r`.
/// The returned radius uses the cancellation-free form
/// `2 eta / (1 + sqrt(1 - 2 h))` (Kantorovich and Akilov 1982,
/// <https://doi.org/10.1016/B978-0-08-023036-8.50024-2>; Gragg and Tapia
/// 1974, <https://doi.org/10.1137/0711002>). Each operation is IEEE 754
/// binary64 in the default mode, round to nearest, ties to even. This
/// function does not change that mode.
pub fn kantorovich_ball(
    newton_step: f64,
    inverse_norm: f64,
    jacobian_lipschitz: f64,
) -> Result<KantorovichBall, CertificateError> {
    let eta = nonnegative("newton_step", newton_step)?;
    let inverse = positive("inverse_norm", inverse_norm)?;
    let lipschitz = nonnegative("jacobian_lipschitz", jacobian_lipschitz)?;
    let h = scaled_product([inverse, lipschitz, eta]);
    if !h.is_finite() {
        return Err(CertificateError::InvalidMajorant {
            input: "h",
            value: h,
        });
    }
    if h > 0.5 {
        return Err(CertificateError::NoExistenceBall { h });
    }
    let denominator = 1.0 + (1.0 - 2.0 * h).sqrt();
    let radius = if eta == 0.0 {
        0.0
    } else {
        eta * (2.0 / denominator)
    };
    if !radius.is_finite() {
        return Err(CertificateError::InvalidMajorant {
            input: "radius",
            value: radius,
        });
    }
    // With d = 1 + sqrt(1 - 2h), r = 2 eta / d and
    // r - eta = eta(1 - sqrt(1 - 2h))/d = h r / d.
    let nonlinear_remainder = h * (radius / denominator);
    Ok(KantorovichBall {
        newton_step: eta,
        h,
        radius,
        nonlinear_remainder,
    })
}

/// Evaluate a scalar functional bound at the zero enclosed by `ball`.
///
/// For the exact adjoint equation `J(x0)^T lambda = grad q(x0)`, `first_order`
/// is the dual-weighted residual `|lambda^T F(x0)|`, which assumes an exact
/// adjoint solve (any inexact-adjoint defect `||(J(x0)^T lambda - grad q(x0))||_*`
/// times `ball.radius()` must be added by the caller). `gradient_norm` bounds
/// `||grad q(x0)||_*` in the dual norm paired with `ball`'s primal norm, while
/// `hessian_bound` bounds `||D^2 q(x)||` in the induced operator norm from the
/// primal space to its dual throughout the existence ball (for example on
/// `B(x0, 2 eta)`). The remainder combines the linear displacement remainder
/// beyond the Newton step with the quadratic Taylor remainder of `q` (Becker
/// and Rannacher 2001, <https://doi.org/10.1017/S0962492901000010>). Each
/// operation is IEEE 754 binary64 in the default mode, round to nearest,
/// ties to even. This function does not change that mode.
pub fn adjoint_functional_bar(
    ball: KantorovichBall,
    first_order: f64,
    gradient_norm: f64,
    hessian_bound: f64,
) -> Result<AdjointFunctionalBar, CertificateError> {
    let first = nonnegative("first_order", first_order)?;
    let gradient = nonnegative("gradient_norm", gradient_norm)?;
    let hessian = nonnegative("hessian_bound", hessian_bound)?;
    let quadratic = scaled_product([0.5, hessian, ball.radius, ball.radius]);
    let remainder = gradient * ball.nonlinear_remainder + quadratic;
    if !remainder.is_finite() {
        return Err(CertificateError::InvalidMajorant {
            input: "functional_remainder",
            value: remainder,
        });
    }
    let total = first + remainder;
    if !total.is_finite() {
        return Err(CertificateError::InvalidMajorant {
            input: "functional_bar",
            value: total,
        });
    }
    Ok(AdjointFunctionalBar {
        first_order: first,
        remainder,
        total,
    })
}

/// Estimate the Morse gap of a projected self-adjoint operator.
///
/// By Weyl's inequality for the ordered eigenvalues of a sum of symmetric
/// kernels (Weyl 1912, Satz I, <https://doi.org/10.1007/BF01456804>), each
/// exact eigenvalue differs from the corresponding unperturbed eigenvalue
/// by at most the leading eigenvalue of the perturbation. For a
/// self-adjoint perturbation that leading eigenvalue is the spectral norm,
/// the Euclidean operator 2-norm. Therefore
/// `operator_lipschitz` must bound the spectral-norm Lipschitz constant of the
/// projected self-adjoint operator over the existence ball (for example on
/// `B(x0, 2 eta)`), so that `operator_lipschitz * ball.radius()` bounds the
/// spectral-norm change between the approximate and exact stationary points.
/// `eigensolver_roundoff` is added before comparing that perturbation with the
/// computed spectral gap `computed_gap` from zero. The comparison and
/// [`MorseGap::certified`] use IEEE 754 binary64 in the default mode, round
/// to nearest, ties to even. This function does not change that mode, so
/// `certified` is the nearest estimate of `computed - uncertainty`.
pub fn certify_morse_gap(
    computed_gap: f64,
    operator_lipschitz: f64,
    eigensolver_roundoff: f64,
    ball: KantorovichBall,
) -> Result<MorseGap, CertificateError> {
    let gap = nonnegative("computed_gap", computed_gap)?;
    let lipschitz = nonnegative("operator_lipschitz", operator_lipschitz)?;
    let roundoff = nonnegative("eigensolver_roundoff", eigensolver_roundoff)?;
    let radius = nonnegative("radius", ball.radius)?;
    let uncertainty = lipschitz * radius + roundoff;
    if !uncertainty.is_finite() {
        return Err(CertificateError::InvalidMajorant {
            input: "morse_uncertainty",
            value: uncertainty,
        });
    }
    if uncertainty >= gap {
        return Err(CertificateError::UnresolvedMorseGap { gap, uncertainty });
    }
    Ok(MorseGap {
        computed: gap,
        uncertainty,
        certified: gap - uncertainty,
    })
}

/// Bound on the change of a log-determinant.
///
/// Instances are constructed by [`log_det_change`]; the struct is
/// non-exhaustive, so it cannot be built by a struct literal outside this
/// crate. Each stored value is an IEEE 754 binary64 evaluation in the
/// default mode, round to nearest, ties to even. This module does not
/// change that mode.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct LogDetChange {
    /// Bound on the first-order term `|tr(A^{-1} E)|`.
    pub first_order: f64,
    /// Bound on everything behind the first-order term.
    pub remainder: f64,
    /// Sum of `first_order` and `remainder`.
    pub total: f64,
    /// Bound on the Frobenius norm of the perturbation relative to the matrix.
    /// It is below one, so the inertia of the matrix does not change.
    pub relative: f64,
}

/// Check a `rows x columns` table of nonnegative norms.
fn norms(
    input: &'static str,
    table: &[f64],
    rows: usize,
    columns: usize,
) -> Result<(), CertificateError> {
    // No slice has `usize::MAX` entries of this type.
    let expected = rows.saturating_mul(columns);
    if table.len() != expected {
        return Err(CertificateError::Dimension {
            input,
            len: table.len(),
            expected,
        });
    }
    for &value in table {
        nonnegative(input, value)?;
    }
    Ok(())
}

/// The table of bounds, when every one of them is finite.
fn finite(input: &'static str, bounds: Vec<f64>) -> Result<Vec<f64>, CertificateError> {
    match bounds.iter().find(|bound| !bound.is_finite()) {
        Some(&value) => Err(CertificateError::InvalidMajorant { input, value }),
        None => Ok(bounds),
    }
}

/// `A B` of row-major nonnegative tables, `rows x inner` and `inner x columns`.
fn table_product(a: &[f64], b: &[f64], rows: usize, inner: usize, columns: usize) -> Vec<f64> {
    let mut product = vec![0.0; rows * columns];
    for (i, line) in product.chunks_exact_mut(columns.max(1)).enumerate() {
        for k in 0..inner {
            crate::vecops::axpy_slice(a[i * inner + k], &b[k * columns..(k + 1) * columns], line);
        }
    }
    product
}

/// Norms of the blocks of `H^{-1}` for a symmetric matrix `H` whose diagonal
/// blocks outweigh its couplings.
///
/// `smallest[i]` is a lower bound on the smallest eigenvalue of the diagonal
/// block `H_ii`, and `coupling`, row-major with `n = smallest.len()` rows, an
/// upper bound on the spectral norms `||H_ij||` for `i != j`. The diagonal of
/// `coupling` does not enter. The comparison matrix `M` has `smallest` on its
/// diagonal and `-coupling` off it. If `M` is positive definite, then for the
/// vector `xi` of block norms of any `x`
///
/// `x^T H x >= xi^T M xi`,
///
/// so `H` is positive definite and its smallest eigenvalue is not below that
/// of `M`. `M` has no positive entry off its diagonal, so it is an M-matrix,
/// the Neumann series of `H^{-1}` about the block diagonal converges, and each
/// of its terms is bounded by the corresponding term of `M^{-1}`:
///
/// `||(H^{-1})_ij|| <= (M^{-1})_ij`
///
/// (Robert 1969, <https://doi.org/10.1016/0024-3795(69)90029-9>). Returns
/// `M^{-1}`, row-major. For blocks of size one with nonpositive couplings
/// `H` equals `M` and the bounds are the entries of the inverse.
pub fn block_inverse_bounds(
    smallest: &[f64],
    coupling: &[f64],
) -> Result<Vec<f64>, CertificateError> {
    let n = smallest.len();
    norms("coupling", coupling, n, n)?;
    let mut m: Vec<f64> = coupling.iter().map(|&c| -c).collect();
    for (i, &mu) in smallest.iter().enumerate() {
        m[i * n + i] = positive("smallest", mu)?;
    }
    // Gauss-Jordan elimination in place. The pivots are those of Gaussian
    // elimination, positive exactly when M is positive definite. Off the
    // diagonal every update adds numbers of one sign, so nothing cancels.
    let mut pivot_row = vec![0.0; n];
    for k in 0..n {
        let pivot = m[k * n + k];
        if !(pivot > 0.0 && pivot.is_finite()) {
            return Err(CertificateError::CouplingDominates { block: k, pivot });
        }
        m[k * n + k] = 1.0;
        crate::vecops::scale_slice(pivot.recip(), &mut m[k * n..(k + 1) * n]);
        pivot_row.copy_from_slice(&m[k * n..(k + 1) * n]);
        for (i, line) in m.chunks_exact_mut(n).enumerate() {
            if i != k {
                let factor = std::mem::replace(&mut line[k], 0.0);
                crate::vecops::axpy_slice(-factor, &pivot_row, line);
            }
        }
    }
    finite("block_inverse_bounds", m)
}

/// Norms of the blocks of `A^{-1}` for `A = [H, C; C^T, L]` from those of its
/// parts.
///
/// `leading` bounds the blocks of `H^{-1}` (`n` blocks, from
/// [`block_inverse_bounds`]), `coupling` those of `C` (`n x m`), and `schur`
/// those of the inverse of `S = L - C^T H^{-1} C` (`m` blocks). The inverse of
/// `A` has the blocks
///
/// `H^{-1} + H^{-1} C S^{-1} C^T H^{-1}`, `-H^{-1} C S^{-1}` and `S^{-1}`,
///
/// and the norm of a product is not above the product of the norms. Returns
/// the bounds for the `n + m` blocks, row-major.
pub fn partitioned_inverse_bounds(
    leading: &[f64],
    coupling: &[f64],
    schur: &[f64],
    n: usize,
    m: usize,
) -> Result<Vec<f64>, CertificateError> {
    norms("leading", leading, n, n)?;
    norms("coupling", coupling, n, m)?;
    norms("schur", schur, m, m)?;
    let order = n + m;
    let mut bounds = vec![0.0; order * order];
    let solved = table_product(leading, coupling, n, n, m);
    let mixed = table_product(&solved, schur, n, m, m);
    for i in 0..n {
        for j in 0..n {
            let through =
                crate::vecops::dot_slice(&mixed[i * m..(i + 1) * m], &solved[j * m..(j + 1) * m]);
            bounds[i * order + j] = leading[i * n + j] + through;
        }
        for k in 0..m {
            bounds[i * order + n + k] = mixed[i * m + k];
            bounds[(n + k) * order + i] = mixed[i * m + k];
        }
    }
    for k in 0..m {
        for l in 0..m {
            bounds[(n + k) * order + n + l] = schur[k * m + l];
        }
    }
    finite("partitioned_inverse_bounds", bounds)
}

/// Bound on `log|det(A + E)| - log|det A|` for symmetric `A` and `E` in `n`
/// blocks.
///
/// `inverse` bounds the spectral norms of the blocks of `A^{-1}` (for example
/// [`partitioned_inverse_bounds`]), `nuclear` and `frobenius` the nuclear and
/// Frobenius norms of the blocks of `E`, all row-major `n x n`.
///
/// The change is `log|det(I + A^{-1} E)|`. Its first-order term is
/// `tr(A^{-1} E)`, at most the sum of `||(A^{-1})_ij|| ||E_ji||_*` over all
/// blocks. A similarity by a diagonal matrix `T` leaves the determinant alone,
/// so the rest depends on `Y = T^{-1} A^{-1} E T`. With `y = ||Y||_F < 1` the
/// series of the logarithm converges, `|tr(Y^k)| <= y^k` for `k >= 2`, and
///
/// `sum_{k >= 2} y^k / k <= y^2 / (2 (1 - y))`
///
/// (Simon 1977, <https://doi.org/10.1016/0001-8708(77)90057-3>, for the
/// determinant with its trace removed). `T` holds the square roots of the
/// diagonal of `inverse`, which weighs a perturbation by the matrix it
/// perturbs and not by the largest block. Because `I + s Y` is regular for
/// `0 <= s <= 1`, no eigenvalue of `A + s E` crosses zero and the inertia of
/// `A + E` is that of `A`.
///
/// A block whose row and column of `E` vanish drops out of
/// `det(I + A^{-1} E)`. It may be left out of all three tables, and
/// `inverse` then holds the remaining blocks of the inverse of the whole
/// `A`.
///
/// The bound covers `E`, not the rounding of a computed `log|det A|`.
pub fn log_det_change(
    inverse: &[f64],
    nuclear: &[f64],
    frobenius: &[f64],
    n: usize,
) -> Result<LogDetChange, CertificateError> {
    norms("inverse", inverse, n, n)?;
    norms("nuclear", nuclear, n, n)?;
    norms("frobenius", frobenius, n, n)?;
    let first_order = crate::vecops::dot_slice(inverse, nuclear);
    let product = table_product(inverse, frobenius, n, n, n);
    let scale = (0..n)
        .map(|i| positive("inverse", inverse[i * n + i]).map(f64::sqrt))
        .collect::<Result<Vec<f64>, _>>()?;
    // The entries of T^{-1} A^{-1} E T. The square roots and their reciprocals
    // are finite, so an entry leaves the exponent range only by itself.
    let mut weighted = product;
    for (i, line) in weighted.chunks_exact_mut(n.max(1)).enumerate() {
        for (entry, &column) in line.iter_mut().zip(&scale) {
            if entry.is_finite() {
                *entry = scaled_product([*entry, column, scale[i].recip()]);
            }
        }
    }
    let relative = crate::vecops::nrm2_scaled(&weighted);
    if relative.is_nan() || relative >= 1.0 {
        return Err(CertificateError::LargePerturbation { relative });
    }
    let remainder = 0.5 * relative * relative / (1.0 - relative);
    let total = first_order + remainder;
    if !total.is_finite() {
        return Err(CertificateError::InvalidMajorant {
            input: "log_det_change",
            value: total,
        });
    }
    Ok(LogDetChange {
        first_order,
        remainder,
        total,
        relative,
    })
}

/// Smallest positive binary64 subnormal (`2^-1074`).
const MIN_SUBNORMAL: f64 = f64::from_bits(1);

/// Half unit roundoff (`2^-53`) for IEEE 754 binary64.
const HALF_EPS: f64 = 0.5 * f64::EPSILON;

/// Verify that gradual underflow is active (not flush-to-zero / denormals-are-zero).
fn check_gradual_underflow() -> Result<(), CertificateError> {
    let half_min = std::hint::black_box(f64::MIN_POSITIVE) * 0.5;
    if half_min == 0.0 {
        return Err(CertificateError::InvalidMajorant {
            input: "ieee_gradual_underflow",
            value: half_min,
        });
    }
    Ok(())
}

/// Outward upper bound on `a + b` for finite nonnegative `a, b`.
#[inline]
fn add_up(a: f64, b: f64) -> f64 {
    if a == 0.0 {
        b
    } else if b == 0.0 {
        a
    } else {
        (a + b).next_up()
    }
}

/// Outward upper bound on `a * b` for finite nonnegative `a, b`.
#[inline]
fn mul_up(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        0.0
    } else {
        (a * b).next_up()
    }
}

/// Outward upper bound on `a / b` for finite `a >= 0, b > 0`.
#[inline]
fn div_up(a: f64, b: f64) -> f64 {
    if a == 0.0 { 0.0 } else { (a / b).next_up() }
}

/// Outward lower bound on `max(0, a - b)` for finite `a, b`.
#[inline]
fn sub_down_pos(a: f64, b: f64) -> f64 {
    if a <= b {
        0.0
    } else {
        (a - b).next_down().max(0.0)
    }
}

/// Outward upper bound on `sqrt(a)` for finite `a >= 0`.
#[inline]
fn sqrt_up(a: f64) -> f64 {
    if a == 0.0 { 0.0 } else { a.sqrt().next_up() }
}

/// Outward upper bound on `log((1 + t) / (1 - t))` for `0 <= t < 1`.
fn atanh_upper(t: f64) -> f64 {
    if t == 0.0 {
        return 0.0;
    }
    let t2 = mul_up(t, t);
    let den = sub_down_pos(1.0, t2);
    if den.is_nan() || den <= 0.0 {
        return f64::INFINITY;
    }
    let mut p = t;
    let mut s = t;
    let mut k = 3_u32;
    while k <= 47 {
        p = mul_up(p, t2);
        s = add_up(s, div_up(p, f64::from(k)));
        k += 2;
    }
    p = mul_up(p, t2);
    let tail = div_up(div_up(p, 49.0), den);
    mul_up(2.0, add_up(s, tail))
}

/// Outward upper bound on `phi(q) = -log(1 - q) - q` for `0 <= q < 1`
/// without cancellation at tiny `q`.
fn phi_upper(q: f64) -> f64 {
    if q == 0.0 {
        return 0.0;
    }
    if q <= 0.5 {
        let mut p = mul_up(q, q);
        let mut s = div_up(p, 2.0);
        for k in 3_u32..=32 {
            p = mul_up(p, q);
            s = add_up(s, div_up(p, f64::from(k)));
        }
        p = mul_up(p, q);
        let den = sub_down_pos(1.0, q);
        if den.is_nan() || den <= 0.0 {
            return f64::INFINITY;
        }
        add_up(s, div_up(div_up(p, 33.0), den))
    } else {
        let delta = (1.0 - q).next_down();
        if delta.is_nan() || delta <= 0.0 {
            return f64::INFINITY;
        }
        let (f, e) = libm::frexp(delta);
        let num = if f >= 1.0 { 0.0 } else { (1.0 - f).next_up() };
        let den = (1.0 + f).next_down();
        let t = div_up(num, den);
        let l2 = atanh_upper(div_up(1.0, 3.0));
        let neg_log = add_up(atanh_upper(t), mul_up(f64::from(-e), l2));
        if !neg_log.is_finite() {
            return f64::INFINITY;
        }
        (neg_log - q).next_up().max(0.0)
    }
}

/// Iterative Tarjan strongly connected components over a dense `n x n` adjacency table.
///
/// Returns `(component_id, component_count)` where each vertex has an ID in
/// `0..component_count`.
fn tarjan_scc(edge: &[bool], n: usize) -> (Vec<usize>, usize) {
    const UNSEEN: usize = usize::MAX;
    let mut index = vec![UNSEEN; n];
    let mut low = vec![0_usize; n];
    let mut on_stack = vec![false; n];
    let mut comp = vec![UNSEEN; n];
    let mut stack = Vec::with_capacity(n);
    let mut frames: Vec<(usize, usize)> = Vec::with_capacity(n);
    let mut tick = 0_usize;
    let mut nc = 0_usize;

    for root in 0..n {
        if index[root] != UNSEEN {
            continue;
        }
        frames.push((root, 0));
        while let Some(frame) = frames.last_mut() {
            let v = frame.0;
            let mut w = frame.1;
            if w == 0 && index[v] == UNSEEN {
                index[v] = tick;
                low[v] = tick;
                tick += 1;
                stack.push(v);
                on_stack[v] = true;
            }
            let row = v * n;
            while w < n && !edge[row + w] {
                w += 1;
            }
            if w < n {
                frame.1 = w + 1;
                if index[w] == UNSEEN {
                    frames.push((w, 0));
                } else if on_stack[w] {
                    low[v] = low[v].min(index[w]);
                }
                continue;
            }
            frames.pop();
            if let Some(&(parent, _)) = frames.last() {
                low[parent] = low[parent].min(low[v]);
            }
            if low[v] == index[v] {
                while let Some(node) = stack.pop() {
                    on_stack[node] = false;
                    comp[node] = nc;
                    if node == v {
                        break;
                    }
                }
                nc += 1;
            }
        }
    }
    (comp, nc)
}

/// Outward-positive Schur elimination over each strongly connected component of `m`.
fn schur_scc_remainder(
    m: &mut [f64],
    edge: &[bool],
    comp: &[usize],
    nc: usize,
    n: usize,
) -> Result<(f64, usize, u64), CertificateError> {
    let mut rem = 0.0_f64;
    let mut largest = 0_usize;
    let mut work = 0_u64;
    let mut ids = Vec::with_capacity(n);

    for c in 0..nc {
        ids.clear();
        for (i, &ci) in comp.iter().enumerate() {
            if ci == c {
                ids.push(i);
            }
        }
        let r = ids.len();
        largest = largest.max(r);
        if r == 1 && !edge[ids[0] * n + ids[0]] {
            continue;
        }
        for a in 0..r {
            let k = ids[a];
            let p = m[k * n + k];
            if !p.is_finite() {
                return Err(CertificateError::InvalidMajorant {
                    input: "feedback_logdet_pivot",
                    value: p,
                });
            }
            if p.is_nan() || p >= 1.0 {
                return Err(CertificateError::LargePerturbation { relative: p });
            }
            rem = add_up(rem, phi_upper(p));
            let den = sub_down_pos(1.0, p);
            if den.is_nan() || den <= 0.0 {
                return Err(CertificateError::LargePerturbation { relative: p });
            }
            for h in (a + 1)..r {
                let i = ids[h];
                let mik = m[i * n + k];
                if mik == 0.0 {
                    continue;
                }
                for w in (a + 1)..r {
                    let j = ids[w];
                    let mkj = m[k * n + j];
                    if mkj == 0.0 {
                        continue;
                    }
                    let inc = div_up(mul_up(mik, mkj), den);
                    m[i * n + j] = add_up(m[i * n + j], inc);
                    if i == j {
                        rem = add_up(rem, inc);
                    }
                    work = work.saturating_add(1);
                }
            }
        }
    }
    if !rem.is_finite() {
        return Err(CertificateError::InvalidMajorant {
            input: "feedback_logdet_remainder",
            value: rem,
        });
    }
    Ok((rem, largest, work))
}

/// Outwardly certified feedback-cycle log-determinant and inertia bound.
///
/// Constructed by [`feedback_logdet_gate`] or [`feedback_logdet_majorant`].
/// Every bound is accumulated with outward directed steps in IEEE 754 binary64
/// round-to-nearest mode with gradual underflow.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct FeedbackLogDet {
    /// Outward upper bound on the first-order term `|tr(A^{-1} E)|`.
    pub first_order: f64,
    /// Outward upper bound on `-log det(I - M) - tr(M) = sum_{k >= 2} tr(M^k) / k`,
    /// which bounds `|log|det(I + A^{-1} E)| - tr(A^{-1} E)|`.
    pub remainder: f64,
    /// Outward upper bound on `first_order + remainder`.
    pub total: f64,
    /// Number of strongly connected components in the support of `M`.
    pub components: usize,
    /// Size of the largest strongly connected component.
    pub largest_component: usize,
    /// Number of positive Schur fill updates executed inside SCCs.
    pub work: u64,
}

/// Reusable certified signed block pre-product profile for proportional updates
/// `A + alpha * E` with block-diagonal perturbation `E`.
///
/// Constructed by [`signed_block_profile`] and evaluated at any nonnegative
/// scalar step `alpha` by [`feedback_logdet_scaled`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct SignedBlockProfile {
    /// Number of diagonal blocks `n`.
    pub blocks: usize,
    /// Approximate signed first-order trace center `tr(Z E)`.
    pub center: f64,
    /// Outward error radius covering `|tr(A^{-1} E) - center|`.
    pub trace_radius: f64,
    /// Row-major `n x n` nonnegative majorant `M` satisfying `M_ij >= ||(A^{-1} E)_ij||_F`.
    pub majorant: Vec<f64>,
}

/// Outwardly certified signed enclosure on `log|det(A + alpha E)| - log|det A|`.
///
/// The exact change lies in `[center - total_radius, center + total_radius]`,
/// and the inertia of `A + s E` is invariant for all `0 <= s <= alpha`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct SignedLogDetChange {
    /// Signed first-order trace center `alpha * tr(Z E)`.
    pub center: f64,
    /// Outward radius on `|alpha * tr(A^{-1} E) - center|`.
    pub trace_radius: f64,
    /// Outward bound on `|log|det(I + alpha A^{-1} E)| - alpha tr(A^{-1} E)|`.
    pub remainder: f64,
    /// Outward upper bound on `trace_radius + remainder`.
    pub total_radius: f64,
    /// Number of strongly connected components in the support of `alpha M`.
    pub components: usize,
    /// Size of the largest strongly connected component.
    pub largest_component: usize,
    /// Number of positive Schur fill updates executed inside SCCs.
    pub work: u64,
}

/// Certified infinity-norm residual and operator-norm inverse error bound for
/// an approximate inverse `Z` of a matrix `A`.
///
/// Constructed by [`inverse_residual_bound`]. For symmetric `A` and `Z`,
/// `||A^{-1} - Z||_2 <= ||A^{-1} - Z||_inf <= error_bound`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct InverseResidualBound {
    /// Outward upper bound on `||I - A Z||_inf < 1`.
    pub residual_inf: f64,
    /// Outward upper bound on `||Z||_inf`.
    pub inverse_inf: f64,
    /// Outward upper bound on `||Z||_inf * residual_inf / (1 - residual_inf)`.
    pub error_bound: f64,
}

/// Outwardly certified feedback-cycle log-determinant and inertia bound from
/// block norm tables `inverse`, `nuclear`, and `frobenius` (each row-major `n x n`).
///
/// Only closed walks in the support graph of `M = inverse * frobenius`
/// contribute to `tr(M^k)` for `k >= 2`. Partitioning the support graph into
/// strongly connected components (Tarjan) skips feed-forward couplings across
/// components, and outward positive Schur elimination of `I - M` inside each
/// component certifies `rho(M) < 1` (hence unchanged inertia of `A + s E` for
/// `0 <= s <= 1`) while accumulating `-log det(I - M) - tr(M)` without
/// catastrophic cancellation.
///
/// Unlike [`log_det_change`], this gate handles unbalanced diagonal scales and
/// acyclic couplings exactly (returning `remainder == 0.0` on a DAG) and uses
/// outward rounding throughout.
pub fn feedback_logdet_gate(
    inverse: &[f64],
    nuclear: &[f64],
    frobenius: &[f64],
    n: usize,
) -> Result<FeedbackLogDet, CertificateError> {
    check_gradual_underflow()?;
    norms("inverse", inverse, n, n)?;
    norms("nuclear", nuclear, n, n)?;
    norms("frobenius", frobenius, n, n)?;
    if n == 0 {
        return Ok(FeedbackLogDet {
            first_order: 0.0,
            remainder: 0.0,
            total: 0.0,
            components: 0,
            largest_component: 0,
            work: 0,
        });
    }

    let mut first_order = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            first_order = add_up(first_order, mul_up(inverse[i * n + j], nuclear[j * n + i]));
        }
    }
    if !first_order.is_finite() {
        return Err(CertificateError::InvalidMajorant {
            input: "feedback_logdet_first_order",
            value: first_order,
        });
    }

    let mut edge = vec![false; n * n];
    for k in 0..n {
        let f_row = k * n;
        for j in 0..n {
            if frobenius[f_row + j] == 0.0 {
                continue;
            }
            for i in 0..n {
                if inverse[i * n + k] > 0.0 {
                    edge[i * n + j] = true;
                }
            }
        }
    }

    let (comp, nc) = tarjan_scc(&edge, n);
    let mut m = vec![0.0_f64; n * n];
    for k in 0..n {
        let f_row = k * n;
        for j in 0..n {
            let val = frobenius[f_row + j];
            if val == 0.0 {
                continue;
            }
            let cj = comp[j];
            for i in 0..n {
                if comp[i] != cj {
                    continue;
                }
                let b_ik = inverse[i * n + k];
                if b_ik == 0.0 {
                    continue;
                }
                m[i * n + j] = add_up(m[i * n + j], mul_up(b_ik, val));
            }
        }
    }

    let (remainder, largest_component, work) = schur_scc_remainder(&mut m, &edge, &comp, nc, n)?;
    let total = add_up(first_order, remainder);
    if !total.is_finite() {
        return Err(CertificateError::InvalidMajorant {
            input: "feedback_logdet_total",
            value: total,
        });
    }
    Ok(FeedbackLogDet {
        first_order,
        remainder,
        total,
        components: nc,
        largest_component,
        work,
    })
}

/// Outwardly certified feedback-cycle remainder and inertia gate directly on a
/// nonnegative `n x n` block majorant `M` with `M_ij >= ||(A^{-1} E)_ij||_F`.
///
/// Sets `first_order = 0.0` and `total = remainder`.
pub fn feedback_logdet_majorant(
    majorant: &[f64],
    n: usize,
) -> Result<FeedbackLogDet, CertificateError> {
    check_gradual_underflow()?;
    norms("majorant", majorant, n, n)?;
    if n == 0 {
        return Ok(FeedbackLogDet {
            first_order: 0.0,
            remainder: 0.0,
            total: 0.0,
            components: 0,
            largest_component: 0,
            work: 0,
        });
    }
    let edge: Vec<bool> = majorant.iter().map(|&v| v > 0.0).collect();
    let (comp, nc) = tarjan_scc(&edge, n);
    let mut m = vec![0.0_f64; n * n];
    for i in 0..n {
        let ci = comp[i];
        let row = i * n;
        for j in 0..n {
            if comp[j] == ci {
                m[row + j] = majorant[row + j];
            }
        }
    }
    let (remainder, largest_component, work) = schur_scc_remainder(&mut m, &edge, &comp, nc, n)?;
    Ok(FeedbackLogDet {
        first_order: 0.0,
        remainder,
        total: remainder,
        components: nc,
        largest_component,
        work,
    })
}

/// Outwardly certify an approximate inverse `Z` of an `n x n` matrix `A`
/// (both row-major) using the exact nonzero row pattern of `A`.
///
/// Certifies `r_inf = ||I - A Z||_inf < 1` and returns an outward upper bound
/// on `||A^{-1} - Z||_inf <= ||Z||_inf * r_inf / (1 - r_inf)`. When `A` and `Z`
/// are symmetric, this also bounds `||A^{-1} - Z||_2`.
pub fn inverse_residual_bound(
    a: &[f64],
    z: &[f64],
    n: usize,
) -> Result<InverseResidualBound, CertificateError> {
    check_gradual_underflow()?;
    let expected = n.saturating_mul(n);
    if a.len() != expected {
        return Err(CertificateError::Dimension {
            input: "a",
            len: a.len(),
            expected,
        });
    }
    if z.len() != expected {
        return Err(CertificateError::Dimension {
            input: "z",
            len: z.len(),
            expected,
        });
    }
    if n == 0 {
        return Err(CertificateError::InvalidMajorant {
            input: "n",
            value: 0.0,
        });
    }
    let mut val = Vec::with_capacity(n);
    let mut ind = Vec::with_capacity(n);
    let mut r_inf = 0.0_f64;
    let mut z_inf = 0.0_f64;

    for i in 0..n {
        val.clear();
        ind.clear();
        let mut zn = 0.0_f64;
        let row = i * n;
        for k in 0..n {
            let a_ik = a[row + k];
            let z_ik = z[row + k];
            if !a_ik.is_finite() {
                return Err(CertificateError::InvalidMajorant {
                    input: "a",
                    value: a_ik,
                });
            }
            if !z_ik.is_finite() {
                return Err(CertificateError::InvalidMajorant {
                    input: "z",
                    value: z_ik,
                });
            }
            if a_ik != 0.0 {
                ind.push(k);
                val.push(a_ik);
            }
            zn = add_up(zn, z_ik.abs());
        }
        z_inf = z_inf.max(zn);

        let nz = val.len();
        let tx = mul_up((2 * nz + 4) as f64, HALF_EPS);
        let den_tx = sub_down_pos(1.0, tx);
        if den_tx.is_nan() || den_tx <= 0.0 {
            return Err(CertificateError::InvalidMajorant {
                input: "gamma_row",
                value: tx,
            });
        }
        let g = div_up(tx, den_tx);
        let den_g = sub_down_pos(1.0, g);
        if den_g.is_nan() || den_g <= 0.0 {
            return Err(CertificateError::InvalidMajorant {
                input: "gamma_row",
                value: g,
            });
        }
        let under = mul_up((4 * nz + 16) as f64, MIN_SUBNORMAL);

        let mut rr = 0.0_f64;
        for j in 0..n {
            let mut s = 0.0_f64;
            let mut sa = 0.0_f64;
            for (&col, &aik) in ind.iter().zip(&val) {
                let pr = aik * z[col * n + j];
                s += pr;
                sa += pr.abs();
            }
            if !s.is_finite() || !sa.is_finite() {
                return Err(CertificateError::InvalidMajorant {
                    input: "residual_dot",
                    value: if !s.is_finite() { s } else { sa },
                });
            }
            let er = add_up(mul_up(g, div_up(add_up(sa, under), den_g)), under);
            let mag = if i == j {
                let d = (1.0 - s).abs();
                if d == 0.0 { 0.0 } else { d.next_up() }
            } else {
                s.abs()
            };
            rr = add_up(rr, add_up(mag, er));
        }
        r_inf = r_inf.max(rr);
    }

    if !r_inf.is_finite() || !z_inf.is_finite() {
        return Err(CertificateError::InvalidMajorant {
            input: "inverse_residual",
            value: if !r_inf.is_finite() { r_inf } else { z_inf },
        });
    }
    if r_inf.is_nan() || r_inf >= 1.0 {
        return Err(CertificateError::LargePerturbation { relative: r_inf });
    }
    let den = sub_down_pos(1.0, r_inf);
    if den.is_nan() || den <= 0.0 {
        return Err(CertificateError::LargePerturbation { relative: r_inf });
    }
    let error_bound = div_up(mul_up(z_inf, r_inf), den);
    if !error_bound.is_finite() {
        return Err(CertificateError::InvalidMajorant {
            input: "inverse_error_bound",
            value: error_bound,
        });
    }
    Ok(InverseResidualBound {
        residual_inf: r_inf,
        inverse_inf: z_inf,
        error_bound,
    })
}

/// Form a certified signed block pre-product profile for a block-diagonal
/// perturbation `E = diag(E_0, ..., E_{n-1})` against an approximate inverse `Z`
/// whose spectral error satisfies `||A^{-1} - Z||_2 <= inv_error`.
///
/// `z` is `(n_blocks * block_dim) x (n_blocks * block_dim)` row-major and
/// `e_blocks` stores the `n_blocks` contiguous `block_dim x block_dim`
/// row-major diagonal blocks of `E`.
pub fn signed_block_profile(
    z: &[f64],
    e_blocks: &[f64],
    n_blocks: usize,
    block_dim: usize,
    inv_error: f64,
) -> Result<SignedBlockProfile, CertificateError> {
    check_gradual_underflow()?;
    let inv_error = nonnegative("inv_error", inv_error)?;
    if n_blocks == 0 || block_dim == 0 {
        return Err(CertificateError::InvalidMajorant {
            input: "block_dimensions",
            value: 0.0,
        });
    }
    let p = n_blocks.saturating_mul(block_dim);
    let expected_z = p.saturating_mul(p);
    if z.len() != expected_z {
        return Err(CertificateError::Dimension {
            input: "z",
            len: z.len(),
            expected: expected_z,
        });
    }
    let block_len = block_dim.saturating_mul(block_dim);
    let expected_e = n_blocks.saturating_mul(block_len);
    if e_blocks.len() != expected_e {
        return Err(CertificateError::Dimension {
            input: "e_blocks",
            len: e_blocks.len(),
            expected: expected_e,
        });
    }
    for &entry in z {
        if !entry.is_finite() {
            return Err(CertificateError::InvalidMajorant {
                input: "z",
                value: entry,
            });
        }
    }

    let under = mul_up((4 * block_dim + 16) as f64, MIN_SUBNORMAL);
    let tx = mul_up((2 * block_dim + 4) as f64, HALF_EPS);
    let den_tx = sub_down_pos(1.0, tx);
    if den_tx.is_nan() || den_tx <= 0.0 {
        return Err(CertificateError::InvalidMajorant {
            input: "gamma_block",
            value: tx,
        });
    }
    let g = div_up(tx, den_tx);
    let den_g = sub_down_pos(1.0, g);
    if den_g.is_nan() || den_g <= 0.0 {
        return Err(CertificateError::InvalidMajorant {
            input: "gamma_block",
            value: g,
        });
    }

    let tx_p = mul_up((2 * p + 4) as f64, HALF_EPS);
    let den_tx_p = sub_down_pos(1.0, tx_p);
    if den_tx_p.is_nan() || den_tx_p <= 0.0 {
        return Err(CertificateError::InvalidMajorant {
            input: "gamma_trace",
            value: tx_p,
        });
    }
    let gtag = div_up(tx_p, den_tx_p);

    let sqrt_d = sqrt_up(block_dim as f64);
    let mut fn_norm = vec![0.0_f64; n_blocks];
    let mut trace_radius = 0.0_f64;
    for i in 0..n_blocks {
        let mut sq = 0.0_f64;
        let base = i * block_len;
        for &entry in &e_blocks[base..base + block_len] {
            if !entry.is_finite() {
                return Err(CertificateError::InvalidMajorant {
                    input: "e_blocks",
                    value: entry,
                });
            }
            let mag = entry.abs();
            sq = add_up(sq, mul_up(mag, mag));
        }
        fn_norm[i] = sqrt_up(sq);
        let nu = mul_up(sqrt_d, fn_norm[i]);
        trace_radius = add_up(trace_radius, mul_up(inv_error, nu));
    }

    let mut majorant = vec![0.0_f64; n_blocks * n_blocks];
    let mut center = 0.0_f64;
    let mut total_abs = 0.0_f64;
    for j in 0..n_blocks {
        if fn_norm[j] == 0.0 {
            continue;
        }
        let e_base = j * block_len;
        let inv_term = mul_up(inv_error, fn_norm[j]);
        for i in 0..n_blocks {
            let mut sq = 0.0_f64;
            for a in 0..block_dim {
                let z_row = (i * block_dim + a) * p + j * block_dim;
                for b in 0..block_dim {
                    let mut s = 0.0_f64;
                    let mut sa = 0.0_f64;
                    for k in 0..block_dim {
                        let pr = z[z_row + k] * e_blocks[e_base + k * block_dim + b];
                        s += pr;
                        sa += pr.abs();
                    }
                    if !s.is_finite() || !sa.is_finite() {
                        return Err(CertificateError::InvalidMajorant {
                            input: "signed_block_dot",
                            value: if !s.is_finite() { s } else { sa },
                        });
                    }
                    let er = add_up(mul_up(g, div_up(add_up(sa, under), den_g)), under);
                    let mag = add_up(s.abs(), er);
                    sq = add_up(sq, mul_up(mag, mag));
                    if i == j && a == b {
                        center += s;
                        total_abs = add_up(total_abs, s.abs());
                        trace_radius = add_up(trace_radius, er);
                    }
                }
            }
            majorant[i * n_blocks + j] = add_up(sqrt_up(sq), inv_term);
        }
    }

    trace_radius = add_up(
        trace_radius,
        add_up(
            mul_up(gtag, total_abs),
            mul_up((4 * p + 16) as f64, MIN_SUBNORMAL),
        ),
    );
    if !center.is_finite() || !trace_radius.is_finite() || majorant.iter().any(|v| !v.is_finite()) {
        return Err(CertificateError::InvalidMajorant {
            input: "signed_block_profile",
            value: if !center.is_finite() {
                center
            } else {
                trace_radius
            },
        });
    }

    Ok(SignedBlockProfile {
        blocks: n_blocks,
        center,
        trace_radius,
        majorant,
    })
}

/// Evaluate a cached [`SignedBlockProfile`] at any nonnegative step length `alpha`
/// for the proportional perturbation `A + alpha * E`.
pub fn feedback_logdet_scaled(
    profile: &SignedBlockProfile,
    alpha: f64,
) -> Result<SignedLogDetChange, CertificateError> {
    check_gradual_underflow()?;
    let alpha = nonnegative("alpha", alpha)?;
    let n = profile.blocks;
    if n == 0 {
        return Err(CertificateError::InvalidMajorant {
            input: "blocks",
            value: 0.0,
        });
    }
    norms("majorant", &profile.majorant, n, n)?;
    let base_radius = nonnegative("trace_radius", profile.trace_radius)?;
    if !profile.center.is_finite() {
        return Err(CertificateError::InvalidMajorant {
            input: "center",
            value: profile.center,
        });
    }

    let scaled: Vec<f64> = if alpha == 1.0 {
        profile.majorant.clone()
    } else {
        profile
            .majorant
            .iter()
            .map(|&entry| mul_up(alpha, entry))
            .collect()
    };
    let center = alpha * profile.center;
    if !center.is_finite() {
        return Err(CertificateError::InvalidMajorant {
            input: "scaled_center",
            value: center,
        });
    }
    let round_err = if alpha == 0.0 || profile.center == 0.0 || alpha == 1.0 {
        0.0
    } else {
        let abs_c = center.abs();
        (abs_c.next_up() - abs_c).max(MIN_SUBNORMAL)
    };
    let trace_radius = add_up(mul_up(alpha, base_radius), round_err);
    if !trace_radius.is_finite() {
        return Err(CertificateError::InvalidMajorant {
            input: "scaled_trace_radius",
            value: trace_radius,
        });
    }

    let gate = feedback_logdet_majorant(&scaled, n)?;
    let total_radius = add_up(trace_radius, gate.remainder);
    if !total_radius.is_finite() {
        return Err(CertificateError::InvalidMajorant {
            input: "scaled_total_radius",
            value: total_radius,
        });
    }
    Ok(SignedLogDetChange {
        center,
        trace_radius,
        remainder: gate.remainder,
        total_radius,
        components: gate.components,
        largest_component: gate.largest_component,
        work: gate.work,
    })
}

/// One-shot signed block pre-product and feedback-cycle log-determinant
/// certificate for `A + E` with block-diagonal `E`.
///
/// Equivalent to [`signed_block_profile`] followed by
/// [`feedback_logdet_scaled`] at `alpha = 1.0`.
pub fn feedback_logdet_direct(
    z: &[f64],
    e_blocks: &[f64],
    n_blocks: usize,
    block_dim: usize,
    inv_error: f64,
) -> Result<SignedLogDetChange, CertificateError> {
    let profile = signed_block_profile(z, e_blocks, n_blocks, block_dim, inv_error)?;
    feedback_logdet_scaled(&profile, 1.0)
}
