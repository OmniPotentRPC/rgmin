//! Barzilai-Borwein two-point spectral step.
//!
//! Barzilai and Borwein, *Two-Point Step Size Gradient Methods*,
//! <https://doi.org/10.1093/imanum/8.1.141>.
//! Raydan, *The Barzilai and Borwein Gradient Method for the Large
//! Scale Unconstrained Minimization Problem*,
//! <https://doi.org/10.1137/S1052623494266365>.

use ndarray::{Array1, ArrayView1};

/// Bounds on the length a step takes, in the units of the host.
const ALPHA_MIN: f64 = 1e-12;
const ALPHA_MAX: f64 = 1e12;

/// Barzilai-Borwein length `(s · s) / (s · y)` of a move `s` and the change
/// `y` of the gradient along it: the inverse of the curvature the move has
/// seen.
///
/// `None` when the pair measures no positive curvature: `s · y` is not
/// positive, not finite or within the rounding of its own terms, or the
/// quotient is not positive and finite. The test compares `s · y` with
/// `eps sum_i |s_i y_i|`, so a short move near a minimum still gives its
/// length.
///
/// Barzilai and Borwein, *Two-Point Step Size Gradient Methods*,
/// <https://doi.org/10.1093/imanum/8.1.141>.
///
/// ```
/// use ndarray::array;
/// use rgmin::bb1_length;
///
/// // H = diag(2, 8) and a move of 1e-9 along both axes.
/// let s = array![1e-9, 1e-9];
/// let y = array![2e-9, 8e-9];
/// let length = bb1_length(s.view(), y.view()).unwrap();
/// assert!((length - 0.2).abs() < 1e-15);
/// assert_eq!(bb1_length(s.view(), (-&y).view()), None);
/// ```
#[must_use]
pub fn bb1_length(s: ArrayView1<'_, f64>, y: ArrayView1<'_, f64>) -> Option<f64> {
    let curvature = crate::nlcg::resolved_dot(s, y);
    let length = crate::vecops::dot(s, s) / curvature;
    (curvature > 0.0 && length > 0.0 && length.is_finite()).then_some(length)
}

/// Spectral descent direction `-α g`.
pub fn bb_direction(
    s: Option<&Array1<f64>>,
    y: Option<&Array1<f64>>,
    g: &Array1<f64>,
    istep: f64,
) -> Array1<f64> {
    let alpha = match (s, y) {
        (Some(s), Some(y)) => bb1_length(s.view(), y.view()),
        _ => None,
    };
    let alpha = alpha.map_or(istep.max(ALPHA_MIN), |a| a.clamp(ALPHA_MIN, ALPHA_MAX));
    g.mapv(|v| -alpha * v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn bb1_recovers_the_quadratic_scale() {
        // f = (1/2) x^T diag(2, 8) x, so H = diag(2, 8).
        // A step s = (1, 1) gives y = H s = (2, 8), α = 2/10 = 0.2.
        let s = array![1.0, 1.0];
        let y = array![2.0, 8.0];
        let a = bb1_length(s.view(), y.view()).unwrap();
        assert!((a - 0.2).abs() < 1e-15);
        let d = bb_direction(Some(&s), Some(&y), &array![1.0, -2.0], 1.0);
        assert_eq!(d, array![-a, 2.0 * a]);
    }

    #[test]
    fn negative_curvature_falls_back() {
        let s = array![1.0];
        let y = array![-1.0];
        assert_eq!(bb1_length(s.view(), y.view()), None);
        let g = array![1.0];
        assert_eq!(bb_direction(Some(&s), Some(&y), &g, 0.3), array![-0.3]);
        assert_eq!(bb_direction(None, None, &g, 0.3), array![-0.3]);
    }
}
