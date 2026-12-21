//! Opt-in line searches matching three LAMMPS `min_modify line` styles.
//!
//! Quadratic, backtrack, and forcezero follow `src/min_linesearch.cpp` in
//! LAMMPS commit 298d74992c38296279a7d13cf96c0a706dd4eca6. The comment in
//! that file names Nocedal and Wright procedure 3.1 for backtrack and a
//! Dennis and Schnabel model for the quadratic search. The default
//! `linestyle` in `src/min.cpp` is 1, and the enum in `src/min.h` lists
//! `QUADRATIC` second, so quadratic is the LAMMPS default. Spin styles
//! are not implemented. LAMMPS extra per-atom and global degrees of
//! freedom are not modelled. The sources are
//! <https://github.com/lammps/lammps/blob/298d74992c38296279a7d13cf96c0a706dd4eca6/src/min_linesearch.cpp>,
//! <https://github.com/lammps/lammps/blob/298d74992c38296279a7d13cf96c0a706dd4eca6/src/min.cpp>,
//! and
//! <https://github.com/lammps/lammps/blob/298d74992c38296279a7d13cf96c0a706dd4eca6/src/min.h>.
//!
//! No default solver calls this module. Pass a direction and a slope.
//! The slope is the directional derivative of the objective, in energy
//! per unit step. LAMMPS stores the force, which is the negative
//! gradient, so its force projection is the negation of this slope.
//! Values are in the caller's energy unit. Nothing is divided by an
//! atom count. A caller who wants the LAMMPS `thermo_modify norm yes`
//! tests divides the value and the slope before the call.
//!
//! `dmax` is in the coordinate unit. The LAMMPS default is
//! [`lammps_line::DMAX`].
//! A coefficient `alpha` is dimensionless: the step adds `alpha` times
//! the direction to the start. Quadratic and backtrack open at the
//! minimum of [`lammps_line::ALPHA_MAX`] and `dmax` divided by the
//! largest absolute direction component. Forcezero does not apply
//! [`lammps_line::ALPHA_MAX`]. Its alpha limit is `dmax` divided by
//! that same component.
//!
//! The returned [`lammps_line::Outcome::alpha`] is the coefficient of
//! the accepted point. When a quadratic projection is kept, that
//! coefficient is the projected step. LAMMPS leaves its alpha argument
//! at the backtracking trial and moves the atoms inside the step
//! routine.
//!
//! Whether coefficient 0 is probed depends on the stop.
//! [`lammps_line::Stop::Success`] returns the accepted coefficient and
//! does not probe the start again. [`lammps_line::Stop::NotDownhill`]
//! and [`lammps_line::Stop::ZeroDirection`] return before any probe.
//! [`lammps_line::Stop::Invalid`] returns the supplied start value. A
//! refused input makes no probe. A non-finite probe returns from that
//! trial. When that trial's coefficient is not 0, coefficient 0 is not
//! probed. A non-finite probe at coefficient 0, including a reset, does
//! call the probe at the start, discards that value, and still returns
//! the supplied start value. The probe budget and a non-finite
//! forcezero increment return before the next probe.
//! [`lammps_line::Stop::ZeroAlpha`],
//! [`lammps_line::Stop::EnergyTolerance`], and
//! [`lammps_line::Stop::ZeroQuadratic`] probe coefficient 0 and return
//! that value.
//!
//! A negative `dmax` is refused after the downhill and zero-direction
//! checks. LAMMPS would build a negative limit. A search that has not
//! returned after [`lammps_line::MAX_PROBES`] probes returns
//! [`lammps_line::Stop::Invalid`]. The LAMMPS routines have no such
//! cap. Forcezero with `dmax` equal to zero does not terminate there;
//! it hits this cap.

/// Largest opening coefficient of the quadratic and backtrack styles.
///
/// Dimensionless.
pub const ALPHA_MAX: f64 = 1.0;

/// Shrink applied to a rejected backtracking coefficient.
pub const ALPHA_REDUCE: f64 = 0.5;

/// Sufficient-decrease factor. Dimensionless.
///
/// A trial is accepted when the drop in the objective is at least this
/// factor times the coefficient times the initial force projection.
pub const BACKTRACK_SLOPE: f64 = 0.4;

/// Relative residual allowed before a quadratic projection. Dimensionless.
pub const QUADRATIC_TOL: f64 = 0.1;

/// Absolute energy window, in the unit of the supplied objective value.
///
/// Backtrack treats a promised decrease no larger than this as exhausted.
/// A quadratic projection is kept when the projected value is strictly
/// below the starting value plus this constant.
pub const EMACH: f64 = 1.0e-8;

/// Floor on the absolute force projection and on its change.
///
/// The projection is the negation of the supplied slope. A smaller
/// projection or change ends the quadratic search at the start.
pub const EPS_QUAD: f64 = 1.0e-28;

/// LAMMPS default `dmax`, in the coordinate unit.
pub const DMAX: f64 = 0.1;

/// Shrink of a forcezero increment when the energy rose and the force
/// projection did not change sign.
pub const FORCEZERO_ALPHA_FACT: f64 = 0.1;

/// Energy rise, in the objective unit, that forces a forcezero backtrack.
///
/// The comparison uses the previous trial's energy.
pub const FORCEZERO_ZERO_ENERGY: f64 = 1e-12;

/// Success when the absolute force projection has fallen to this fraction
/// of its initial value.
pub const FORCEZERO_GRAD_TOL: f64 = 0.1;

/// Coordinate change, in the coordinate unit, at or below which
/// forcezero refuses the next increment. The change is the largest
/// absolute direction component times the increment. A change equal
/// to this constant is refused.
pub const FORCEZERO_MIN_ALPHA_FAC: f64 = 1e-14;

/// Largest multiplier applied to a successful forcezero increment.
pub const FORCEZERO_LIMIT_BOOST: f64 = 4.0;

/// Probe budget. The LAMMPS routines do not have one.
///
/// A search that has not returned after this many probes returns
/// [`Stop::Invalid`].
pub const MAX_PROBES: usize = 10_000;

/// Which LAMMPS line style to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Style {
    /// Dennis-Schnabel secant projection, with the backtrack fallback.
    Quadratic,
    /// Sufficient decrease, shrinking by [`ALPHA_REDUCE`].
    Backtrack,
    /// Drive the force projection toward zero.
    ForceZero,
}

/// Why a search returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Stop {
    /// The accepted point is the start plus [`Outcome::alpha`] times the direction.
    Success,
    /// The initial force projection was not strictly positive.
    NotDownhill,
    /// The force projection was positive and every direction component was zero.
    ZeroDirection,
    /// The coefficient is not positive, or the promised decrease is no
    /// larger than [`EMACH`].
    ///
    /// Quadratic returns this on that exit whether or not the last trial
    /// descended. That is the `linemin_quadratic` exit in
    /// LAMMPS commit 298d74992c38296279a7d13cf96c0a706dd4eca6, so a
    /// negative last trial still returns this variant. Backtrack returns
    /// this on that exit only when the last trial did not descend.
    /// Forcezero returns this when the next increment would move the
    /// largest absolute direction component by at most
    /// [`FORCEZERO_MIN_ALPHA_FAC`]. Each of these paths then probes
    /// coefficient 0.
    ZeroAlpha,
    /// Backtrack only: the promised decrease is no larger than [`EMACH`]
    /// and the last trial did descend. The search then probes coefficient 0.
    EnergyTolerance,
    /// The quadratic force projection or its change is below [`EPS_QUAD`].
    /// The search then probes coefficient 0.
    ZeroQuadratic,
    /// A non-finite input, a negative `dmax`, a non-finite probe, or [`MAX_PROBES`].
    ///
    /// These paths return the supplied start value. A refused input, the
    /// probe budget, and a non-finite forcezero increment do not probe
    /// coefficient 0. A non-finite probe returns from that trial and
    /// probes coefficient 0 only when that trial is already there.
    Invalid,
}

/// Coefficient, value, and probe count of one search.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Outcome {
    /// Why the search stopped.
    pub stop: Stop,
    /// Coefficient of the accepted point. Zero when the point is the start.
    pub alpha: f64,
    /// Objective value at the accepted point, in the caller's energy unit.
    pub value: f64,
    /// Probes. The initial value and slope are not a probe.
    pub evaluations: usize,
}

/// Where [`steepest`] stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SteepestStop {
    /// The current value and every gradient component are finite, the
    /// gradient length matches the coordinates, and the infinity norm of
    /// that gradient is strictly below `gtol`.
    Gradient,
    /// The search stop is not [`Stop::Success`], or the coefficient is
    /// not strictly positive, or the coefficient is not finite. A
    /// non-finite probe reaches this variant as [`Stop::Invalid`].
    Search(Stop),
    /// The current value and every gradient component are finite, the
    /// gradient length matches the coordinates, the infinity norm is at
    /// least `gtol`, and `steps` is at least `max_steps`.
    Budget,
    /// Either `dmax` or `gtol` is not finite, or at the current
    /// coordinates the value or a gradient component is not finite or
    /// the gradient length differs from the coordinate length.
    Invalid,
}

/// Point, gradient norm, and evaluation count of [`steepest`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct SteepestReport {
    /// Why the walk stopped.
    pub stop: SteepestStop,
    /// Objective value at the returned coordinates.
    pub value: f64,
    /// Infinity norm of the gradient at those coordinates, in the gradient unit.
    pub gradient_inf: f64,
    /// Accepted steps.
    pub steps: usize,
    /// Objective evaluations, including line-search probes.
    pub evaluations: usize,
}

/// Run one LAMMPS line style from a supplied value and slope.
///
/// `probe(alpha)` returns the objective value and the directional
/// derivative at the start plus `alpha` times `direction`. `slope0` is
/// that derivative at the start. `dmax` uses the coordinate unit.
///
/// ```
/// use rgmin::nlcg::lammps_line::{Stop, Style, search};
/// let out = search(Style::Backtrack, &[1.0], 1.0, -2.0, 0.1, |alpha| {
///     let z = alpha - 1.0;
///     (z * z, 2.0 * z)
/// });
/// assert_eq!(out.stop, Stop::Success);
/// assert!((out.alpha - 0.1).abs() <= 1e-9);
/// assert_eq!(out.evaluations, 1);
/// ```
pub fn search<F>(
    style: Style,
    direction: &[f64],
    value0: f64,
    slope0: f64,
    dmax: f64,
    mut probe: F,
) -> Outcome
where
    F: FnMut(f64) -> (f64, f64),
{
    match open(direction, value0, slope0, dmax) {
        Err(outcome) => outcome,
        Ok((fh0, hmax)) => match style {
            Style::Quadratic => quadratic(fh0, hmax, value0, dmax, &mut probe),
            Style::Backtrack => backtrack(fh0, hmax, value0, dmax, &mut probe),
            Style::ForceZero => forcezero(fh0, hmax, value0, dmax, &mut probe),
        },
    }
}

/// Steepest descent along the negative gradient, using [`search`].
///
/// Each direction is the negation of the gradient, so a component of the
/// step is `alpha` times that negated component. `dmax` limits the
/// largest absolute component of that step, in the coordinate unit, once
/// `alpha` is capped by the line style. `gtol` is in the gradient unit.
/// The walk stops when the infinity norm of the gradient is strictly
/// below `gtol`.
///
/// The coordinates are updated only after a search accepts a positive
/// coefficient. A failed search leaves those coordinates unchanged. No
/// default minimizer calls this function.
pub fn steepest<F>(
    style: Style,
    x: &mut [f64],
    dmax: f64,
    gtol: f64,
    max_steps: usize,
    mut fg: F,
) -> SteepestReport
where
    F: FnMut(&[f64]) -> (f64, Vec<f64>),
{
    if !dmax.is_finite() || !gtol.is_finite() {
        return SteepestReport {
            stop: SteepestStop::Invalid,
            value: f64::NAN,
            gradient_inf: f64::NAN,
            steps: 0,
            evaluations: 0,
        };
    }
    let mut steps = 0usize;
    let mut evaluations = 0usize;
    loop {
        let (value, gradient) = fg(x);
        evaluations += 1;
        if gradient.len() != x.len()
            || !value.is_finite()
            || gradient.iter().any(|g| !g.is_finite())
        {
            return SteepestReport {
                stop: SteepestStop::Invalid,
                value,
                gradient_inf: f64::INFINITY,
                steps,
                evaluations,
            };
        }
        let gradient_inf = gradient.iter().fold(0.0_f64, |max, g| max.max(g.abs()));
        if gradient_inf < gtol {
            return SteepestReport {
                stop: SteepestStop::Gradient,
                value,
                gradient_inf,
                steps,
                evaluations,
            };
        }
        if steps >= max_steps {
            return SteepestReport {
                stop: SteepestStop::Budget,
                value,
                gradient_inf,
                steps,
                evaluations,
            };
        }
        let direction: Vec<f64> = gradient.iter().map(|g| -g).collect();
        let slope0 = crate::vecops::dot_slice(&gradient, &direction);
        let outcome = search(style, &direction, value, slope0, dmax, |alpha| {
            let trial: Vec<f64> = x
                .iter()
                .zip(&direction)
                .map(|(xi, di)| xi + alpha * di)
                .collect();
            let (trial_value, trial_gradient) = fg(&trial);
            if trial_gradient.len() != direction.len() || !trial_value.is_finite() {
                return (f64::NAN, f64::NAN);
            }
            let slope = crate::vecops::dot_slice(&trial_gradient, &direction);
            (trial_value, slope)
        });
        evaluations += outcome.evaluations;
        if outcome.stop != Stop::Success || outcome.alpha <= 0.0 || !outcome.alpha.is_finite() {
            return SteepestReport {
                stop: SteepestStop::Search(outcome.stop),
                value,
                gradient_inf,
                steps,
                evaluations,
            };
        }
        for (xi, di) in x.iter_mut().zip(&direction) {
            *xi += outcome.alpha * di;
        }
        steps += 1;
    }
}

fn open(direction: &[f64], value0: f64, slope0: f64, dmax: f64) -> Result<(f64, f64), Outcome> {
    if !value0.is_finite() || !slope0.is_finite() || !dmax.is_finite() {
        return Err(refused(Stop::Invalid, value0));
    }
    let mut hmax = 0.0_f64;
    for &component in direction {
        if !component.is_finite() {
            return Err(refused(Stop::Invalid, value0));
        }
        hmax = hmax.max(component.abs());
    }
    let fh0 = -slope0;
    if fh0 <= 0.0 {
        return Err(refused(Stop::NotDownhill, value0));
    }
    if hmax == 0.0 {
        return Err(refused(Stop::ZeroDirection, value0));
    }
    if dmax < 0.0 {
        return Err(refused(Stop::Invalid, value0));
    }
    Ok((fh0, hmax))
}

fn refused(stop: Stop, value: f64) -> Outcome {
    Outcome {
        stop,
        alpha: 0.0,
        value,
        evaluations: 0,
    }
}

fn capped(evaluations: usize, value0: f64) -> Outcome {
    Outcome {
        stop: Stop::Invalid,
        alpha: 0.0,
        value: value0,
        evaluations,
    }
}

fn take<F>(
    probe: &mut F,
    evaluations: &mut usize,
    alpha: f64,
    value0: f64,
) -> Result<(f64, f64), Outcome>
where
    F: FnMut(f64) -> (f64, f64),
{
    if *evaluations >= MAX_PROBES {
        return Err(capped(*evaluations, value0));
    }
    *evaluations += 1;
    let (value, slope) = probe(alpha);
    if !value.is_finite() || !slope.is_finite() {
        return Err(capped(*evaluations, value0));
    }
    Ok((value, slope))
}

fn backtrack<F>(fh0: f64, hmax: f64, value0: f64, dmax: f64, probe: &mut F) -> Outcome
where
    F: FnMut(f64) -> (f64, f64),
{
    let mut evaluations = 0usize;
    let mut alpha = ALPHA_MAX.min(dmax / hmax);
    loop {
        let (value, _) = match take(probe, &mut evaluations, alpha, value0) {
            Ok(pair) => pair,
            Err(outcome) => return outcome,
        };
        let de_ideal = -BACKTRACK_SLOPE * alpha * fh0;
        let de = value - value0;
        if de <= de_ideal {
            return Outcome {
                stop: Stop::Success,
                alpha,
                value,
                evaluations,
            };
        }
        alpha *= ALPHA_REDUCE;
        if alpha <= 0.0 || de_ideal >= -EMACH {
            let reset = match take(probe, &mut evaluations, 0.0, value0) {
                Ok((value, _)) => value,
                Err(outcome) => return outcome,
            };
            let stop = if de < 0.0 {
                Stop::EnergyTolerance
            } else {
                Stop::ZeroAlpha
            };
            return Outcome {
                stop,
                alpha: 0.0,
                value: reset,
                evaluations,
            };
        }
    }
}

fn quadratic<F>(fh0: f64, hmax: f64, value0: f64, dmax: f64, probe: &mut F) -> Outcome
where
    F: FnMut(f64) -> (f64, f64),
{
    let mut evaluations = 0usize;
    let alphamax = ALPHA_MAX.min(dmax / hmax);
    let mut alpha = alphamax;
    let mut fh_prev = fh0;
    let mut energy_prev = value0;
    let mut alpha_prev = 0.0;
    loop {
        let (value, slope) = match take(probe, &mut evaluations, alpha, value0) {
            Ok(pair) => pair,
            Err(outcome) => return outcome,
        };
        let fh = -slope;
        let delfh = fh - fh_prev;
        if fh.abs() < EPS_QUAD || delfh.abs() < EPS_QUAD {
            return reset_at(Stop::ZeroQuadratic, probe, &mut evaluations, value0);
        }
        let relerr =
            (1.0 - (0.5 * (alpha - alpha_prev) * (fh + fh_prev) + value) / energy_prev).abs();
        let alpha0 = alpha - (alpha - alpha_prev) * fh / delfh;
        let mut current = value;
        let mut applied = alpha;
        if relerr <= QUADRATIC_TOL && alpha0 > 0.0 && alpha0 < alphamax {
            match take(probe, &mut evaluations, alpha0, value0) {
                Ok((projected, _)) => {
                    current = projected;
                    applied = alpha0;
                    if current - value0 < EMACH {
                        return Outcome {
                            stop: Stop::Success,
                            alpha: applied,
                            value: current,
                            evaluations,
                        };
                    }
                }
                Err(outcome) => return outcome,
            }
        }
        let de_ideal = -BACKTRACK_SLOPE * alpha * fh0;
        let de = current - value0;
        if de <= de_ideal {
            return Outcome {
                stop: Stop::Success,
                alpha: applied,
                value: current,
                evaluations,
            };
        }
        // The saved projection is the one from the trial coefficient.
        // The saved energy is the projected point when a projection was
        // attempted and refused, and the trial energy otherwise.
        fh_prev = fh;
        energy_prev = current;
        alpha_prev = alpha;
        alpha *= ALPHA_REDUCE;
        if alpha <= 0.0 || de_ideal >= -EMACH {
            return reset_at(Stop::ZeroAlpha, probe, &mut evaluations, value0);
        }
    }
}

fn forcezero<F>(fh0: f64, hmax: f64, value0: f64, dmax: f64, probe: &mut F) -> Outcome
where
    F: FnMut(f64) -> (f64, f64),
{
    let mut evaluations = 0usize;
    let alpha_max = dmax / hmax;
    let alpha_init = EPS_QUAD.max(0.1 * value0.abs() / fh0);
    let mut alpha_del = alpha_init.min(0.5 * alpha_max);
    let mut alpha = 0.0_f64;
    let mut fh_curr = fh0;
    let mut energy = value0;
    loop {
        if !alpha_del.is_finite() || !alpha.is_finite() {
            return capped(evaluations, value0);
        }
        let fh_prev = fh_curr;
        let energy_prev = energy;
        alpha += alpha_del;
        if alpha > alpha_max {
            alpha -= alpha_del;
            return Outcome {
                stop: Stop::Success,
                alpha,
                value: energy,
                evaluations,
            };
        }
        let (value, slope) = match take(probe, &mut evaluations, alpha, value0) {
            Ok(pair) => pair,
            Err(outcome) => return outcome,
        };
        energy = value;
        fh_curr = -slope;
        let rise = energy - energy_prev;
        let mut back = rise >= FORCEZERO_ZERO_ENERGY;
        if !back && (fh_curr / fh0).abs() <= FORCEZERO_GRAD_TOL {
            return Outcome {
                stop: Stop::Success,
                alpha,
                value: energy,
                evaluations,
            };
        }
        if fh_curr < 0.0 {
            back = true;
        }
        if back {
            alpha -= alpha_del;
            if fh_curr < 0.0 {
                alpha_del *= fh_prev / (fh_prev - fh_curr);
            } else {
                alpha_del *= FORCEZERO_ALPHA_FACT;
            }
            energy = energy_prev;
            fh_curr = fh_prev;
            if hmax * alpha_del <= FORCEZERO_MIN_ALPHA_FAC {
                return reset_at(Stop::ZeroAlpha, probe, &mut evaluations, value0);
            }
        } else {
            let mut boost = FORCEZERO_LIMIT_BOOST;
            if fh_prev > fh_curr {
                boost = fh_curr / (fh_prev - fh_curr);
            }
            alpha_del *= boost.min(FORCEZERO_LIMIT_BOOST);
        }
    }
}

fn reset_at<F>(stop: Stop, probe: &mut F, evaluations: &mut usize, value0: f64) -> Outcome
where
    F: FnMut(f64) -> (f64, f64),
{
    match take(probe, evaluations, 0.0, value0) {
        Ok((value, _)) => Outcome {
            stop,
            alpha: 0.0,
            value,
            evaluations: *evaluations,
        },
        Err(outcome) => outcome,
    }
}
