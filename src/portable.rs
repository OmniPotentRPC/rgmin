//! One libm for results that must match on every host.
//!
//! `f64::exp`, `f64::ln`, `f64::sin`, `f64::cos` and `f64::hypot` call
//! the math library of the host, and two hosts can disagree in the last
//! bit. The pair weights of the geometry metrics, the sine probe that
//! estimates μ, the rotations of the tridiagonal solver and the rational
//! fit go through these functions.

/// `exp` from the `libm` crate.
#[must_use]
pub(crate) fn exp(x: f64) -> f64 {
    libm::exp(x)
}

/// `ln` from the `libm` crate.
#[must_use]
pub(crate) fn ln(x: f64) -> f64 {
    libm::log(x)
}

/// `sin` from the `libm` crate.
#[must_use]
pub(crate) fn sin(x: f64) -> f64 {
    libm::sin(x)
}

/// `cos` from the `libm` crate.
#[must_use]
pub(crate) fn cos(x: f64) -> f64 {
    libm::cos(x)
}

/// `hypot` from the `libm` crate.
#[must_use]
pub(crate) fn hypot(x: f64, y: f64) -> f64 {
    libm::hypot(x, y)
}
