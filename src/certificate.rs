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
