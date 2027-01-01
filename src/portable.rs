//! Elementary functions shared by solver steps and their error estimates.

pub(crate) use libm::frexp;
pub(crate) use rgsafemath_core::{
    cos_certified as cos, exp_certified as exp, hypot_certified as hypot, ldexp_f64 as ldexp,
    ln_certified as ln, sin_certified as sin,
};
