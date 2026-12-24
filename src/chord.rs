//! Chord Newton: one factored Jacobian for several steps.
//!
//! For `F(x) = 0` with a Jacobian far more expensive than a residual, the
//! correction is `-J^{-1} F(x)` with `J` factored at an earlier iterate, on
//! a coarser grid, or taken from an earlier solve. A step then costs one
//! residual and one backsolve. The iteration converges linearly, at about
//! the relative error of `J`, to the root of the exact residual (Kelley
//! 1995, Chapter 5), and an error of `J` that still contracts changes the
//! rate but not the attainable accuracy (Tisseur 2001). A stale or coarse
//! `J` therefore costs steps, never accuracy.
//!
//! # Jacobian levels
//!
//! [`ChordProblem::levels`] orders the Jacobians a problem can offer from the
//! cheapest to the exact one, for example the Hessians of the previous solve,
//! a coarse quadrature and the full quadrature. The solve starts on the first
//! level. It moves up one level when a level has no factor, when no damped
//! step lowers the residual, and when a step contracts by less than
//! [`ChordOptions::slow_contraction`]. On the last level one factor is kept
//! until a step is rejected, or until the contraction exceeds
//! [`ChordOptions::refresh_above`]. A carried factor there is kept until a
//! step is rejected, because nothing can replace it. A rejected step from a
//! Jacobian measured at the current point ends the solve.
//!
//! # Stop
//!
//! With [`ChordMeasure::Residual`] the solve stops when the norm the problem
//! reports is below the tolerance. With [`ChordMeasure::Correction`] it stops
//! on the estimated error `‖Δ‖ / (1 - Θ)`, where `Δ` is the correction at the
//! current point and `Θ` the contraction of the last full step with the same
//! factor. That stop and its monotonicity test do not change when `F` is
//! replaced by `A F` with an invertible `A` (Deuflhard 2011, Section 2.1),
//! which is the right choice when the residual has no natural scale.
//!
//! An evaluator with noise has a residual floor. A step that fails from a
//! fresh Jacobian below [`ChordOptions::floor`] ends the solve at the current
//! point with [`ChordStatus::AtFloor`] instead of an error. Newton's method
//! in floating point lowers the residual until a floor that a Jacobian
//! error which still contracts does not remove (Tisseur 2001, Corollary 2.5).
//!
//! # Secant refresh
//!
//! [`ChordOptions::secant`] passes every accepted pair of step and residual
//! change to [`ChordProblem::secant`], so an approximate Jacobian regains
//! superlinear convergence without a new measurement. Bofill's update is the
//! one for the indefinite symmetric Jacobians of saddle points (Bofill 1994).
//!
//! References:
//! - C. T. Kelley, *Iterative Methods for Linear and Nonlinear Equations*,
//!   SIAM, 1995, <https://doi.org/10.1137/1.9781611970944>.
//! - P. Deuflhard, *Newton Methods for Nonlinear Problems*, Springer, 2011,
//!   <https://doi.org/10.1007/978-3-642-23899-4>.
//! - F. Tisseur, *Newton's Method in Floating Point Arithmetic and Iterative
//!   Refinement of Generalized Eigenvalue Problems*, SIAM J. Matrix Anal.
//!   Appl. 22 (2001) 1038--1057,
//!   <https://doi.org/10.1137/S0895479899359837>.
//! - J. M. Bofill, *Updated Hessian matrix and the restricted step method for
//!   locating transition structures*, J. Comput. Chem. 15 (1994) 1--11,
//!   <https://doi.org/10.1002/jcc.540150102>.
//!
//! The square root of two with the Jacobian of the starting point:
//!
//! ```
//! use rgmin::chord::{ChordOptions, ChordProblem, JacobianSource, chord_newton};
//!
//! struct SquareRoot;
//! impl ChordProblem for SquareRoot {
//!     type Evaluation = f64;
//!     type Factor = f64;
//!     type Error = std::convert::Infallible;
//!     fn evaluate(&mut self, x: &[f64]) -> Result<f64, Self::Error> {
//!         Ok(x[0] * x[0] - 2.0)
//!     }
//!     fn residual_norm(&self, at: &f64) -> f64 {
//!         at.abs()
//!     }
//!     fn factor(
//!         &mut self,
//!         x: &[f64],
//!         _: &f64,
//!         _: usize,
//!     ) -> Result<Option<(f64, JacobianSource)>, Self::Error> {
//!         Ok(Some((2.0 * x[0], JacobianSource::Measured)))
//!     }
//!     fn correction(&mut self, j: &f64, _: &[f64], at: &f64) -> Result<Vec<f64>, Self::Error> {
//!         Ok(vec![-at / j])
//!     }
//! }
//!
//! let options = ChordOptions::default().with_tolerance(1e-13);
//! let root = chord_newton(&mut SquareRoot, vec![1.5], None, &options).unwrap();
//! assert!((root.x[0] - std::f64::consts::SQRT_2).abs() < 1e-13);
//! assert_eq!(root.factorizations, 1);
//! ```

use thiserror::Error;

use crate::secant::SecantKind;

/// Where a factored Jacobian came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JacobianSource {
    /// Measured at the point it was asked for. Asking again measures again.
    Measured,
    /// Taken from an earlier solve. Asking again returns the same matrix, so
    /// a factor that has to be replaced is replaced from the next level.
    Carried,
}

/// A square system `F(x) = 0` as [`chord_newton`] sees it.
///
/// The problem owns the residual and its norm, the constraint borders, the
/// factorization and the backsolve. The driver owns the damping, the choice
/// of Jacobian level, the reuse of the factor and the stop.
pub trait ChordProblem {
    /// What one residual evaluation leaves behind for the later calls: the
    /// residual, and whatever borders or norms belong to the same point.
    type Evaluation;
    /// A factored Jacobian.
    type Factor;
    /// Failure of an evaluation, a factorization or a backsolve.
    type Error;

    /// Evaluate the residual at `x`.
    fn evaluate(&mut self, x: &[f64]) -> Result<Self::Evaluation, Self::Error>;

    /// The norm that is compared with the tolerance.
    fn residual_norm(&self, at: &Self::Evaluation) -> f64;

    /// Number of Jacobian levels, at least one.
    fn levels(&self) -> usize {
        1
    }

    /// The factored Jacobian of `level` at `x`, with `at` the evaluation
    /// there.
    ///
    /// `Ok(None)` says that this level has no usable factor, for example
    /// because its matrix is singular. The next level is then asked. The last
    /// level reports its failure as an error.
    fn factor(
        &mut self,
        x: &[f64],
        at: &Self::Evaluation,
        level: usize,
    ) -> Result<Option<(Self::Factor, JacobianSource)>, Self::Error>;

    /// The Newton correction `-J^{-1} F(x)` from `factor`.
    fn correction(
        &mut self,
        factor: &Self::Factor,
        x: &[f64],
        at: &Self::Evaluation,
    ) -> Result<Vec<f64>, Self::Error>;

    /// Norm of a correction for [`ChordMeasure::Correction`]. The default is
    /// the Euclidean norm.
    fn correction_norm(&self, correction: &[f64]) -> f64 {
        crate::vecops::dot_slice(correction, correction).sqrt()
    }

    /// Whether `trial`, one damped step from `x`, may be taken. A refused
    /// trial is damped further. It is not evaluated, unless the evaluator
    /// [learns](Self::learns) from it. A trial with a NaN or an infinite
    /// entry is refused before this call and never evaluated.
    fn admissible(&mut self, x: &[f64], trial: &[f64]) -> bool {
        let _ = (x, trial);
        true
    }

    /// Whether `factor` still belongs to the system at `at`. A problem whose
    /// constraint borders change with `x` returns `false` when their number
    /// has changed.
    fn fits(&self, factor: &Self::Factor, at: &Self::Evaluation) -> bool {
        let _ = (factor, at);
        true
    }

    /// Update `factor` with the accepted `step` from `before` to `after`.
    ///
    /// Called only with [`ChordOptions::secant`] set and a factor that fits
    /// `after`. Returns whether the factor carries the pair. The default
    /// keeps the factor as it is.
    fn secant(
        &mut self,
        kind: SecantKind,
        factor: &mut Self::Factor,
        step: &[f64],
        before: &Self::Evaluation,
        after: &Self::Evaluation,
    ) -> Result<bool, Self::Error> {
        let _ = (kind, factor, step, before, after);
        Ok(false)
    }

    /// Whether the evaluator learns from every evaluation, as a surrogate
    /// that is refitted does. The Jacobian of such a problem differs after a
    /// rejected step, so a rejection is retried with a new one, and a factor
    /// without secant updates is not kept over an accepted step. Refused
    /// trials are evaluated too: with none evaluated, the next Jacobian would
    /// be the one that failed.
    fn learns(&self) -> bool {
        false
    }

    /// Called once per attempted step, accepted or not, with the undamped
    /// correction.
    fn observe(&mut self, step: &ChordStep, correction: &[f64]) -> Result<(), Self::Error> {
        let _ = (step, correction);
        Ok(())
    }
}

/// The quantity a chord solve lowers and stops on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChordMeasure {
    /// [`ChordProblem::residual_norm`], which must fall below the tolerance.
    #[default]
    Residual,
    /// [`ChordProblem::correction_norm`] of the correction from the factor in
    /// use. The estimated error `‖Δ‖ / (1 - Θ)` must not exceed the
    /// tolerance. A trial that the factor does not fit is damped further.
    ///
    /// `Θ` counts as zero until the factor has taken a full step, so the
    /// first correction itself is compared with the tolerance. A solve that
    /// ends there with a coarse or carried factor of contraction `Θ` has an
    /// error up to `1 / (1 - Θ)` times the tolerance.
    Correction,
}

/// Controls of [`chord_newton`]. Chain the `with_*` setters after
/// `default()`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct ChordOptions {
    /// Bound on the measure at the returned point. The default is `1e-10`.
    pub tolerance: f64,
    /// What the solve lowers and stops on.
    pub measure: ChordMeasure,
    /// Below this value of the measure a step that fails from a fresh
    /// Jacobian, or the step limit, ends the solve without an error. `None`
    /// makes both an error.
    pub floor: Option<f64>,
    /// Attempted steps before the solve gives up. The default is 50.
    pub max_steps: usize,
    /// Halvings of a step that does not lower the measure. The default is 3,
    /// down to one eighth.
    pub backtracks: usize,
    /// Contraction above which a factor below the last level is replaced from
    /// the next level. The default is one half.
    pub slow_contraction: f64,
    /// Contraction above which the last level is measured again. The default
    /// `None` keeps its factor until a step is rejected, which is the cheaper
    /// choice when a Jacobian costs tens of residuals.
    pub refresh_above: Option<f64>,
    /// Secant formula for [`ChordProblem::secant`]. `None` keeps factors
    /// unchanged.
    pub secant: Option<SecantKind>,
}

impl Default for ChordOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-10,
            measure: ChordMeasure::Residual,
            floor: None,
            max_steps: 50,
            backtracks: 3,
            slow_contraction: 0.5,
            refresh_above: None,
            secant: None,
        }
    }
}

with_setters!(ChordOptions {
    with_tolerance => tolerance: val f64,
    with_measure => measure: val ChordMeasure,
    with_floor => floor: opt f64,
    with_max_steps => max_steps: val usize,
    with_backtracks => backtracks: val usize,
    with_slow_contraction => slow_contraction: val f64,
    with_refresh_above => refresh_above: opt f64,
    with_secant => secant: opt SecantKind,
});

impl ChordOptions {
    fn check<E>(&self) -> Result<(), ChordError<E>> {
        let refuse = |what| Err(ChordError::InvalidOption { what });
        if !(self.tolerance.is_finite() && self.tolerance > 0.0) {
            return refuse("tolerance must be finite and positive");
        }
        if self.floor.is_some_and(|f| !(f.is_finite() && f > 0.0)) {
            return refuse("floor must be finite and positive");
        }
        if !(self.slow_contraction > 0.0 && self.slow_contraction <= 1.0) {
            return refuse("slow_contraction must be in (0, 1]");
        }
        if self.refresh_above.is_some_and(|r| !(r > 0.0 && r < 1.0)) {
            return refuse("refresh_above must be in (0, 1)");
        }
        Ok(())
    }
}

/// One attempted step, as [`ChordProblem::observe`] receives it.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct ChordStep {
    /// Attempts before this one.
    pub iteration: usize,
    /// Level of the Jacobian the correction came from.
    pub level: usize,
    /// Damping of the last trial: 1, 1/2, 1/4, ...
    pub damping: f64,
    /// Measure before the step.
    pub before: f64,
    /// Measure at the last evaluated trial, or `before` when none was
    /// evaluated.
    pub after: f64,
    /// Whether the last trial was taken.
    pub accepted: bool,
}

/// Why a chord solve ended without an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChordStatus {
    /// The measure met the tolerance.
    Converged,
    /// The measure is below [`ChordOptions::floor`] and no step lowers it.
    AtFloor,
}

/// End point of a chord solve.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct ChordSolution<V, F> {
    /// The point.
    pub x: Vec<f64>,
    /// Evaluation at `x`.
    pub evaluation: V,
    /// Measure at `x`.
    pub measure: f64,
    /// Which stop ended the solve.
    pub status: ChordStatus,
    /// Accepted steps.
    pub steps: usize,
    /// Attempted steps.
    pub attempts: usize,
    /// Jacobians factored or taken over, without the secant updates.
    pub factorizations: usize,
    /// Contraction `Θ₀` at the starting point, which is what a continuation
    /// step length is chosen from: the measure after the full step over the
    /// measure before it, with the factor of the first accepted step. It is
    /// at least one when that step had to be damped, and infinite when the
    /// full step was refused or has no finite measure. `None` when the
    /// solve took no step.
    pub contraction: Option<f64>,
    /// The factor in use at the end, if any. It belongs to an earlier iterate
    /// unless no step was taken since it was built.
    pub factor: Option<F>,
}

/// What [`chord_newton`] returns for the problem `P`.
pub type ChordResult<P> = Result<
    ChordSolution<<P as ChordProblem>::Evaluation, <P as ChordProblem>::Factor>,
    ChordError<<P as ChordProblem>::Error>,
>;

/// A chord solve that did not reach its tolerance.
#[derive(Clone, Debug, PartialEq, Error)]
#[non_exhaustive]
pub enum ChordError<E> {
    /// The problem refused an evaluation, a factorization or a backsolve.
    #[error("the chord problem failed")]
    Problem(E),
    /// An option is outside its range.
    #[error("chord options: {what}")]
    InvalidOption {
        /// What was refused.
        what: &'static str,
    },
    /// The measure is NaN or infinite at an accepted point.
    #[error("the chord measure is not finite after {steps} steps")]
    NonFinite {
        /// Accepted steps.
        steps: usize,
    },
    /// A correction does not have the length of `x`.
    #[error("a chord correction has length {got}, expected {expected}")]
    Dimension {
        /// Length of the correction.
        got: usize,
        /// Length of `x`.
        expected: usize,
    },
    /// No level supplied a factor.
    #[error("no Jacobian level supplied a factor after {steps} steps")]
    NoJacobian {
        /// Accepted steps.
        steps: usize,
    },
    /// No damped step from a fresh Jacobian lowers the measure.
    #[error("no step down to a damping of {damping} lowers the measure {measure:e}")]
    Rejected {
        /// Measure at the last accepted point.
        measure: f64,
        /// Smallest damping tried.
        damping: f64,
    },
    /// The step limit ran out above the floor.
    #[error("{attempts} chord steps left the measure at {measure:e}")]
    StepLimit {
        /// Attempted steps.
        attempts: usize,
        /// Measure at the last accepted point.
        measure: f64,
    },
}

/// The factor in use and the level the next one comes from.
struct Ladder<F> {
    level: usize,
    levels: usize,
    held: Option<Held<F>>,
}

struct Held<F> {
    factor: F,
    source: JacobianSource,
    /// Measured at the current point.
    fresh: bool,
}

impl<F> Ladder<F> {
    /// Drop the factor. A level that would hand out the same matrix again is
    /// left.
    fn release(&mut self) {
        if let Some(held) = self.held.take()
            && held.source == JacobianSource::Carried
        {
            self.level += 1;
        }
    }

    /// Drop the factor and leave its level.
    fn raise(&mut self) {
        self.held = None;
        self.level += 1;
    }

    /// Whether a better Jacobian than the one in use exists.
    fn can_raise(&self) -> bool {
        self.level + 1 < self.levels
    }

    fn fresh(&self) -> bool {
        self.held.as_ref().is_some_and(|held| held.fresh)
    }
}

/// Solve `F(x) = 0` from `start` with as few Jacobians as the contraction
/// allows.
///
/// `initial` is the evaluation at `start` when the caller has it already.
/// The [module documentation](self) describes the iteration.
///
/// # Errors
///
/// [`ChordError::Rejected`] and [`ChordError::StepLimit`] are the numerical
/// failures a shorter continuation step can cure. An error of the problem is
/// returned as [`ChordError::Problem`] at the call that raised it.
pub fn chord_newton<P: ChordProblem + ?Sized>(
    problem: &mut P,
    start: Vec<f64>,
    initial: Option<P::Evaluation>,
    options: &ChordOptions,
) -> ChordResult<P> {
    options.check()?;
    let by_residual = options.measure == ChordMeasure::Residual;
    let at_floor = |measure: f64| options.floor.is_some_and(|floor| measure < floor);
    let met = |measure: f64, rate: Option<f64>| {
        if by_residual {
            measure < options.tolerance
        } else {
            measure <= options.tolerance * rate.map_or(1.0, |theta| 1.0 - theta)
        }
    };
    let mut x = start;
    let mut at = match initial {
        Some(evaluation) => evaluation,
        None => problem.evaluate(&x).map_err(ChordError::Problem)?,
    };
    let mut ladder = Ladder {
        level: 0,
        levels: problem.levels().max(1),
        held: None,
    };
    // The correction measure is known only once a factor is held.
    let mut measure = if by_residual {
        problem.residual_norm(&at)
    } else {
        f64::MAX
    };
    // Correction already computed at `x` with the factor in use.
    let mut pending: Option<Vec<f64>> = None;
    // Contraction of the last full step with the factor in use.
    let mut rate: Option<f64> = None;
    let mut contraction = None;
    let (mut steps, mut attempts, mut factorizations) = (0usize, 0usize, 0usize);

    let status = loop {
        if !measure.is_finite() {
            return Err(ChordError::NonFinite { steps });
        }
        if (by_residual || pending.is_some()) && met(measure, rate) {
            break ChordStatus::Converged;
        }
        if attempts == options.max_steps {
            if at_floor(measure) {
                break ChordStatus::AtFloor;
            }
            return Err(ChordError::StepLimit { attempts, measure });
        }
        if ladder
            .held
            .as_ref()
            .is_some_and(|held| !problem.fits(&held.factor, &at))
        {
            ladder.release();
        }
        while ladder.held.is_none() {
            pending = None;
            rate = None;
            if ladder.level >= ladder.levels {
                return Err(ChordError::NoJacobian { steps });
            }
            match problem
                .factor(&x, &at, ladder.level)
                .map_err(ChordError::Problem)?
            {
                Some((factor, source)) => {
                    factorizations += 1;
                    ladder.held = Some(Held {
                        factor,
                        source,
                        fresh: source == JacobianSource::Measured,
                    });
                }
                None => ladder.level += 1,
            }
        }
        let Some(held) = ladder.held.as_ref() else {
            return Err(ChordError::NoJacobian { steps });
        };
        let correction = match pending.take() {
            Some(correction) => correction,
            None => checked(problem.correction(&held.factor, &x, &at), x.len())?,
        };
        if !by_residual {
            let size = problem.correction_norm(&correction);
            if !size.is_finite() {
                // A level without a usable direction is left like one without
                // a factor.
                if ladder.can_raise() {
                    ladder.raise();
                    continue;
                }
                return Err(ChordError::NonFinite { steps });
            }
            measure = size;
            if met(measure, rate) {
                break ChordStatus::Converged;
            }
        }

        let learns = problem.learns();
        let mut damping = 1.0;
        let mut after = measure;
        let mut full = f64::INFINITY;
        let mut accepted = None;
        for halving in 0..=options.backtracks {
            if halving > 0 {
                damping *= 0.5;
            }
            let trial: Vec<f64> = x
                .iter()
                .zip(&correction)
                .map(|(x, dx)| x + damping * dx)
                .collect();
            // The correction of a singular or overflowed factor. The problem
            // is not asked about a point that is none.
            if !trial.iter().all(|value| value.is_finite()) {
                continue;
            }
            let admissible = problem.admissible(&x, &trial);
            if !(admissible || learns) {
                continue;
            }
            let there = problem.evaluate(&trial).map_err(ChordError::Problem)?;
            let mut next = None;
            if by_residual {
                after = problem.residual_norm(&there);
            } else if problem.fits(&held.factor, &there) {
                let step = checked(problem.correction(&held.factor, &trial, &there), x.len())?;
                after = problem.correction_norm(&step);
                next = Some(step);
            } else {
                after = f64::INFINITY;
            }
            if halving == 0 && admissible && after.is_finite() {
                full = after / measure;
            }
            if admissible && after < measure {
                accepted = Some((trial, there, next));
                break;
            }
        }
        problem
            .observe(
                &ChordStep {
                    iteration: attempts,
                    level: ladder.level,
                    damping,
                    before: measure,
                    after,
                    accepted: accepted.is_some(),
                },
                &correction,
            )
            .map_err(ChordError::Problem)?;
        attempts += 1;
        let carried = held.source == JacobianSource::Carried;

        let Some((trial, there, next)) = accepted else {
            if carried || ladder.can_raise() {
                ladder.raise();
                continue;
            }
            if ladder.fresh() {
                if at_floor(measure) {
                    break ChordStatus::AtFloor;
                }
                if !learns {
                    return Err(ChordError::Rejected { measure, damping });
                }
            }
            ladder.release();
            continue;
        };

        let theta = after / measure;
        rate = (damping == 1.0).then_some(theta);
        contraction = contraction.or(Some(full));
        let step: Vec<f64> = trial.iter().zip(&x).map(|(new, old)| new - old).collect();
        let before = std::mem::replace(&mut at, there);
        if ladder.can_raise() {
            if after > options.slow_contraction * measure {
                ladder.raise();
            }
        } else if !carried && options.refresh_above.is_some_and(|limit| theta > limit) {
            ladder.release();
        }
        x = trial;
        measure = after;
        steps += 1;
        pending = next;
        let mut updated = false;
        if let Some(held) = ladder.held.as_mut() {
            held.fresh = false;
            if let Some(kind) = options.secant
                && problem.fits(&held.factor, &at)
            {
                updated = problem
                    .secant(kind, &mut held.factor, &step, &before, &at)
                    .map_err(ChordError::Problem)?;
            }
        }
        if updated {
            pending = None;
            rate = None;
        } else if learns {
            ladder.release();
        }
    };
    Ok(ChordSolution {
        x,
        evaluation: at,
        measure,
        status,
        steps,
        attempts,
        factorizations,
        contraction,
        factor: ladder.held.map(|held| held.factor),
    })
}

/// A correction of the right length.
fn checked<E>(correction: Result<Vec<f64>, E>, expected: usize) -> Result<Vec<f64>, ChordError<E>> {
    let correction = correction.map_err(ChordError::Problem)?;
    if correction.len() == expected {
        Ok(correction)
    } else {
        Err(ChordError::Dimension {
            got: correction.len(),
            expected,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::secant::{SecantOutcome, update_symmetric};

    type Solved = Result<ChordSolution<[f64; 2], [f64; 4]>, ChordError<&'static str>>;

    /// `x² + y² = 4` and `x y = 1`, whose root in the first quadrant below
    /// the diagonal is `((√6 + √2)/2, (√6 − √2)/2)`.
    struct Circle {
        /// Relative error of the Jacobian of each level. `None` is a level
        /// without a factor. An error of `e` contracts by `e / (1 + e)`.
        errors: Vec<Option<f64>>,
        carried_first: bool,
        rows: [f64; 2],
        /// Size of a pseudo-random error of the residual.
        noise: f64,
        evaluations: usize,
        built: Vec<usize>,
    }

    impl Circle {
        fn new(errors: &[Option<f64>]) -> Self {
            Self {
                errors: errors.to_vec(),
                carried_first: false,
                rows: [1.0, 1.0],
                noise: 0.0,
                evaluations: 0,
                built: Vec::new(),
            }
        }

        fn root() -> [f64; 2] {
            let (a, b) = (6.0_f64.sqrt(), 2.0_f64.sqrt());
            [(a + b) / 2.0, (a - b) / 2.0]
        }

        fn error(x: &[f64]) -> f64 {
            (x[0] - Self::root()[0]).hypot(x[1] - Self::root()[1])
        }

        fn solve(&mut self, options: &ChordOptions) -> Solved {
            chord_newton(self, vec![1.9, 0.5], None, options)
        }
    }

    /// `-A^{-1} b` for a row-major 2 x 2 matrix.
    fn solve2(a: &[f64; 4], b: &[f64; 2]) -> Vec<f64> {
        let det = a[0] * a[3] - a[1] * a[2];
        vec![
            -(a[3] * b[0] - a[1] * b[1]) / det,
            -(a[0] * b[1] - a[2] * b[0]) / det,
        ]
    }

    impl ChordProblem for Circle {
        type Evaluation = [f64; 2];
        type Factor = [f64; 4];
        type Error = &'static str;

        fn evaluate(&mut self, x: &[f64]) -> Result<[f64; 2], Self::Error> {
            self.evaluations += 1;
            let mixed = (x[0].to_bits() ^ x[1].to_bits().rotate_left(17))
                .wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let angle = (mixed >> 11) as f64 / (1u64 << 53) as f64 * std::f64::consts::TAU;
            Ok([
                self.rows[0] * (x[0] * x[0] + x[1] * x[1] - 4.0 + self.noise * angle.cos()),
                self.rows[1] * (x[0] * x[1] - 1.0 + self.noise * angle.sin()),
            ])
        }

        fn residual_norm(&self, at: &[f64; 2]) -> f64 {
            at[0].hypot(at[1])
        }

        fn levels(&self) -> usize {
            self.errors.len()
        }

        fn factor(
            &mut self,
            x: &[f64],
            _: &[f64; 2],
            level: usize,
        ) -> Result<Option<([f64; 4], JacobianSource)>, Self::Error> {
            self.built.push(level);
            let Some(error) = self.errors[level] else {
                return Ok(None);
            };
            let (r, s) = (self.rows, 1.0 + error);
            let factor = [
                r[0] * 2.0 * x[0] * s,
                r[0] * 2.0 * x[1] * s,
                r[1] * x[1] * s,
                r[1] * x[0] * s,
            ];
            let source = if self.carried_first && level == 0 {
                JacobianSource::Carried
            } else {
                JacobianSource::Measured
            };
            Ok(Some((factor, source)))
        }

        fn correction(
            &mut self,
            factor: &[f64; 4],
            _: &[f64],
            at: &[f64; 2],
        ) -> Result<Vec<f64>, Self::Error> {
            Ok(solve2(factor, at))
        }
    }

    #[test]
    fn an_inexact_jacobian_costs_steps_and_not_accuracy() {
        let options = ChordOptions::default().with_tolerance(1e-13);
        let mut attempts = Vec::new();
        for error in [0.0, 0.1, 0.4] {
            let mut problem = Circle::new(&[Some(error)]);
            let solved = problem.solve(&options).expect("a contracting Jacobian");
            assert_eq!(solved.status, ChordStatus::Converged);
            assert_eq!(solved.factorizations, 1);
            assert_eq!(problem.evaluations, 1 + solved.steps);
            assert!(Circle::error(&solved.x) < 1e-13, "error {error}");
            attempts.push(solved.attempts);
        }
        assert!(attempts.is_sorted(), "{attempts:?}");
    }

    #[test]
    fn the_first_contraction_is_the_relative_error_of_the_jacobian() {
        // Close to the root the nonlinear part of the contraction vanishes
        // and `J = (1 + e) J*` leaves `e / (1 + e)` of the residual.
        let mut problem = Circle::new(&[Some(0.25)]);
        let [x, y] = Circle::root();
        let start = vec![x + 1e-7, y - 1e-7];
        let solved = chord_newton(&mut problem, start, None, &ChordOptions::default())
            .expect("a contracting Jacobian");
        let theta = solved.contraction.expect("a full first step");
        assert!((theta - 0.2).abs() < 1e-6, "contraction {theta}");
    }

    #[test]
    fn the_first_contraction_belongs_to_the_starting_point() {
        // Newton for `atan x = 0` overshoots from 3/2 and takes half a step.
        struct Arctangent {
            admits: fn(f64) -> bool,
        }
        impl ChordProblem for Arctangent {
            type Evaluation = f64;
            type Factor = f64;
            type Error = &'static str;
            fn evaluate(&mut self, x: &[f64]) -> Result<f64, Self::Error> {
                Ok(x[0].atan())
            }
            fn residual_norm(&self, at: &f64) -> f64 {
                at.abs()
            }
            fn factor(
                &mut self,
                x: &[f64],
                _: &f64,
                _: usize,
            ) -> Result<Option<(f64, JacobianSource)>, Self::Error> {
                Ok(Some((1.0 / (1.0 + x[0] * x[0]), JacobianSource::Measured)))
            }
            fn correction(
                &mut self,
                j: &f64,
                _: &[f64],
                at: &f64,
            ) -> Result<Vec<f64>, Self::Error> {
                Ok(vec![-at / j])
            }
            fn admissible(&mut self, _: &[f64], trial: &[f64]) -> bool {
                (self.admits)(trial[0])
            }
        }
        let first = |start: f64, admits: fn(f64) -> bool| {
            let options = ChordOptions::default().with_refresh_above(0.05);
            chord_newton(&mut Arctangent { admits }, vec![start], None, &options)
                .expect("the root")
                .contraction
        };
        let start = 1.5_f64;
        let full = start - start.atan() * (1.0 + start * start);
        let expected = full.atan().abs() / start.atan();
        assert!(expected > 1.0);
        assert_eq!(first(start, |_| true), Some(expected));
        assert_eq!(first(start, |x| x > -1.0), Some(f64::INFINITY));
        assert_eq!(first(0.0, |_| true), None);
    }

    #[test]
    fn slow_and_missing_levels_are_left_for_the_next_one() {
        // A Jacobian four times too large contracts by 3/4 only.
        let mut problem = Circle::new(&[None, Some(3.0), Some(0.0)]);
        let solved = problem
            .solve(&ChordOptions::default().with_tolerance(1e-13))
            .expect("an exact last level");
        assert_eq!(problem.built, [0, 1, 2]);
        assert_eq!(solved.factorizations, 2);
        assert!(Circle::error(&solved.x) < 1e-13);
    }

    #[test]
    fn a_rejected_carried_factor_is_not_asked_for_again() {
        // The carried Jacobian has the wrong sign: every trial is worse.
        let mut problem = Circle::new(&[Some(-2.0), Some(0.0)]);
        problem.carried_first = true;
        let options = ChordOptions::default();
        let solved = problem.solve(&options).expect("a measured second level");
        assert_eq!(problem.built, [0, 1]);
        assert_eq!(solved.attempts, solved.steps + 1);
        assert_eq!(
            problem.evaluations,
            1 + (options.backtracks + 1) + solved.steps
        );
    }

    #[test]
    fn a_carried_factor_that_contracts_is_never_replaced() {
        let mut problem = Circle::new(&[Some(0.1), Some(0.0)]);
        problem.carried_first = true;
        let solved = problem
            .solve(&ChordOptions::default().with_tolerance(1e-13))
            .expect("a contracting carried factor");
        assert_eq!(problem.built, [0]);
        assert!(Circle::error(&solved.x) < 1e-13);
    }

    #[test]
    fn a_carried_factor_without_a_better_one_is_kept_while_it_contracts() {
        // An error of 3/2 contracts by 3/5, slower than `slow_contraction`.
        for options in [
            ChordOptions::default(),
            ChordOptions::default().with_refresh_above(0.3),
        ] {
            let mut problem = Circle::new(&[Some(1.5)]);
            problem.carried_first = true;
            let solved = problem.solve(&options).expect("a contracting factor");
            assert_eq!(problem.built, [0]);
            assert!(Circle::error(&solved.x) < options.tolerance);
        }
    }

    #[test]
    fn only_the_last_level_is_measured_again_at_a_slow_contraction() {
        // An error of 1/2 contracts by 1/3: too slow to keep the factor of
        // the last level, fast enough to stay on a cheaper one.
        let options = ChordOptions::default().with_refresh_above(0.2);
        let mut cheap = Circle::new(&[Some(0.5), Some(0.0)]);
        cheap.solve(&options).expect("a contracting first level");
        assert_eq!(cheap.built, [0]);
        let mut last = Circle::new(&[Some(0.5)]);
        let solved = last.solve(&options).expect("the refreshed factor");
        assert_eq!(solved.factorizations, solved.steps);
    }

    #[test]
    fn a_noisy_residual_stops_at_its_floor() {
        let noise = 1e-6;
        let options = ChordOptions::default().with_tolerance(1e-9);
        let mut problem = Circle::new(&[Some(0.0)]);
        problem.noise = noise;
        let refusal = problem.solve(&options).expect_err("no floor given");
        assert!(
            matches!(refusal, ChordError::Rejected { measure, .. } if measure < 3.0 * noise),
            "{refusal:?}"
        );
        let mut problem = Circle::new(&[Some(0.0)]);
        problem.noise = noise;
        let solved = problem
            .solve(&options.with_floor(3.0 * noise))
            .expect("a floor above the noise");
        assert_eq!(solved.status, ChordStatus::AtFloor);
        assert!(solved.measure >= options.tolerance);
        // The inverse Jacobian at the root has norm below one.
        assert!(Circle::error(&solved.x) < 3.0 * noise);
    }

    #[test]
    fn the_correction_measure_does_not_see_the_scale_of_the_equations() {
        let options = ChordOptions::default()
            .with_measure(ChordMeasure::Correction)
            .with_tolerance(1e-9);
        let mut plain = Circle::new(&[Some(0.3)]);
        let reference = plain.solve(&options).expect("a contracting Jacobian");
        assert!(Circle::error(&reference.x) <= options.tolerance);
        // Powers of two scale the equations without a rounding.
        let mut scaled = Circle::new(&[Some(0.3)]);
        scaled.rows = [2.0_f64.powi(40), 2.0_f64.powi(-40)];
        let solved = scaled.solve(&options).expect("the same iteration");
        assert_eq!(solved.x, reference.x);
        assert_eq!(solved.measure.to_bits(), reference.measure.to_bits());
        assert_eq!(scaled.evaluations, plain.evaluations);
    }

    #[test]
    fn a_factor_kept_at_a_slow_contraction_can_be_measured_again() {
        let slow = ChordOptions::default().with_max_steps(200);
        let start = || vec![4.0, 0.2];
        let mut kept = Circle::new(&[Some(0.0)]);
        let one = chord_newton(&mut kept, start(), None, &slow).expect("the kept factor");
        let mut fresh = Circle::new(&[Some(0.0)]);
        let more = chord_newton(&mut fresh, start(), None, &slow.with_refresh_above(0.3))
            .expect("the refreshed factor");
        assert!(more.factorizations > one.factorizations);
        assert!(more.attempts < one.attempts);
        assert!(Circle::error(&more.x) < 1e-9);
    }

    #[test]
    fn limits_and_bad_input_are_typed() {
        let mut problem = Circle::new(&[Some(0.4)]);
        let refusal = problem
            .solve(&ChordOptions::default().with_max_steps(2))
            .err();
        assert!(
            matches!(refusal, Some(ChordError::StepLimit { attempts: 2, .. })),
            "{refusal:?}"
        );
        let mut problem = Circle::new(&[None]);
        assert_eq!(
            problem.solve(&ChordOptions::default()).err(),
            Some(ChordError::NoJacobian { steps: 0 })
        );
        let mut problem = Circle::new(&[Some(0.0)]);
        problem.noise = f64::NAN;
        assert_eq!(
            problem.solve(&ChordOptions::default()).err(),
            Some(ChordError::NonFinite { steps: 0 })
        );
        for options in [
            ChordOptions::default().with_tolerance(0.0),
            ChordOptions::default().with_tolerance(f64::NAN),
            ChordOptions::default().with_floor(-1.0),
            ChordOptions::default().with_slow_contraction(0.0),
            ChordOptions::default().with_refresh_above(1.0),
        ] {
            let refusal = Circle::new(&[Some(0.0)]).solve(&options).err();
            assert!(
                matches!(refusal, Some(ChordError::InvalidOption { .. })),
                "{options:?}"
            );
        }
    }

    /// `ln x = 0`, which exists for positive `x` only.
    struct Logarithm {
        evaluations: usize,
    }

    impl ChordProblem for Logarithm {
        type Evaluation = f64;
        type Factor = f64;
        type Error = &'static str;

        fn evaluate(&mut self, x: &[f64]) -> Result<f64, Self::Error> {
            self.evaluations += 1;
            if x[0] > 0.0 {
                Ok(x[0].ln())
            } else {
                Err("evaluated outside the domain")
            }
        }

        fn residual_norm(&self, at: &f64) -> f64 {
            at.abs()
        }

        fn factor(
            &mut self,
            x: &[f64],
            _: &f64,
            _: usize,
        ) -> Result<Option<(f64, JacobianSource)>, Self::Error> {
            Ok(Some((1.0 / x[0], JacobianSource::Measured)))
        }

        fn correction(&mut self, j: &f64, _: &[f64], at: &f64) -> Result<Vec<f64>, Self::Error> {
            Ok(vec![-at / j])
        }

        fn admissible(&mut self, _: &[f64], trial: &[f64]) -> bool {
            trial[0] > 0.0
        }
    }

    #[test]
    fn an_inadmissible_trial_is_damped_without_an_evaluation() {
        // The first full step from 3 ends at 3 (1 - ln 3) = -0.30, half of it
        // at 1.35. A fresh derivative takes every later step undamped.
        let mut problem = Logarithm { evaluations: 0 };
        let options = ChordOptions::default()
            .with_tolerance(1e-14)
            .with_refresh_above(1e-15);
        let solved = chord_newton(&mut problem, vec![3.0], None, &options).expect("the root");
        assert!((solved.x[0] - 1.0).abs() < 1e-14);
        assert_eq!(solved.steps, solved.attempts);
        assert_eq!(problem.evaluations, 1 + solved.steps);
    }

    /// `x = 2` with a given slope per level, which must not be evaluated at a
    /// point that is not finite.
    struct Line {
        slopes: Vec<f64>,
        asked: Vec<usize>,
    }

    impl ChordProblem for Line {
        type Evaluation = f64;
        type Factor = f64;
        type Error = &'static str;

        fn evaluate(&mut self, x: &[f64]) -> Result<f64, Self::Error> {
            if x[0].is_finite() {
                Ok(x[0] - 2.0)
            } else {
                Err("evaluated at a point that is not finite")
            }
        }

        fn residual_norm(&self, at: &f64) -> f64 {
            at.abs()
        }

        fn levels(&self) -> usize {
            self.slopes.len()
        }

        fn factor(
            &mut self,
            _: &[f64],
            _: &f64,
            level: usize,
        ) -> Result<Option<(f64, JacobianSource)>, Self::Error> {
            self.asked.push(level);
            Ok(Some((self.slopes[level], JacobianSource::Measured)))
        }

        fn correction(&mut self, j: &f64, _: &[f64], at: &f64) -> Result<Vec<f64>, Self::Error> {
            Ok(vec![-at / j])
        }

        fn admissible(&mut self, _: &[f64], trial: &[f64]) -> bool {
            assert!(trial[0].is_finite(), "asked about {}", trial[0]);
            true
        }
    }

    #[test]
    fn a_correction_that_is_not_finite_is_never_evaluated() {
        for measure in [ChordMeasure::Residual, ChordMeasure::Correction] {
            let options = ChordOptions::default().with_measure(measure);
            let run = |slopes: &[f64]| {
                let mut problem = Line {
                    slopes: slopes.to_vec(),
                    asked: Vec::new(),
                };
                let solved = chord_newton(&mut problem, vec![1.0], None, &options);
                (solved, problem.asked)
            };
            for bad in [0.0, f64::NAN] {
                // The next level is asked for a direction.
                let (solved, asked) = run(&[bad, 1.0]);
                assert_eq!(solved.expect("an exact second level").x, [2.0]);
                assert_eq!(asked, [0, 1]);
                let refusal = run(&[bad]).0.err();
                let expected = match measure {
                    ChordMeasure::Residual => ChordError::Rejected {
                        measure: 1.0,
                        damping: 0.125,
                    },
                    ChordMeasure::Correction => ChordError::NonFinite { steps: 0 },
                };
                assert_eq!(refusal, Some(expected), "slope {bad}, {measure:?}");
            }
        }
    }

    /// Gradient of `(x² − 1)²/4 + x y/2 + y²`, stationary at
    /// `x = 3/(2√2)`, `y = −x/4`.
    struct Quartic {
        learns: bool,
        /// Evaluations after which the Jacobian has the right sign.
        learnt_after: usize,
        evaluations: usize,
    }

    impl ChordProblem for Quartic {
        type Evaluation = [f64; 2];
        type Factor = Vec<f64>;
        type Error = &'static str;

        fn evaluate(&mut self, x: &[f64]) -> Result<[f64; 2], Self::Error> {
            self.evaluations += 1;
            Ok([x[0].powi(3) - x[0] + 0.5 * x[1], 0.5 * x[0] + 2.0 * x[1]])
        }

        fn residual_norm(&self, at: &[f64; 2]) -> f64 {
            at[0].abs().max(at[1].abs())
        }

        fn factor(
            &mut self,
            x: &[f64],
            _: &[f64; 2],
            _: usize,
        ) -> Result<Option<(Vec<f64>, JacobianSource)>, Self::Error> {
            let sign = if self.evaluations > self.learnt_after {
                1.0
            } else {
                -1.0
            };
            // The diagonal is off by a third, the coupling is missing.
            let model = vec![sign * 4.0 * x[0] * x[0], 0.0, 0.0, sign * 3.0];
            Ok(Some((model, JacobianSource::Measured)))
        }

        fn correction(
            &mut self,
            b: &Vec<f64>,
            _: &[f64],
            at: &[f64; 2],
        ) -> Result<Vec<f64>, Self::Error> {
            Ok(solve2(&[b[0], b[1], b[2], b[3]], at))
        }

        fn secant(
            &mut self,
            kind: SecantKind,
            b: &mut Vec<f64>,
            step: &[f64],
            before: &[f64; 2],
            after: &[f64; 2],
        ) -> Result<bool, Self::Error> {
            let change = [after[0] - before[0], after[1] - before[1]];
            match update_symmetric(kind, b, 2, step, &change) {
                Ok(SecantOutcome::Applied) => Ok(true),
                Ok(_) => Ok(false),
                Err(_) => Err("secant update"),
            }
        }

        fn learns(&self) -> bool {
            self.learns
        }
    }

    fn quartic(options: &ChordOptions) -> ChordSolution<[f64; 2], Vec<f64>> {
        let mut problem = Quartic {
            learns: false,
            learnt_after: 0,
            evaluations: 0,
        };
        chord_newton(&mut problem, vec![1.2, -0.3], None, options).expect("the minimum")
    }

    #[test]
    fn secant_updates_restore_superlinear_convergence() {
        let options = ChordOptions::default()
            .with_tolerance(1e-13)
            .with_max_steps(200);
        let plain = quartic(&options);
        let updated = quartic(&options.with_secant(SecantKind::Bofill));
        let root = 3.0 / (2.0 * 2.0_f64.sqrt());
        for solved in [&plain, &updated] {
            assert!((solved.x[0] - root).abs() < 1e-13);
            assert!((solved.x[1] + 0.25 * root).abs() < 1e-13);
            assert_eq!(solved.factorizations, 1);
        }
        assert!(
            2 * updated.attempts < plain.attempts,
            "{} against {}",
            updated.attempts,
            plain.attempts
        );
    }

    #[test]
    fn a_learning_evaluator_is_asked_again_after_a_rejection() {
        let run = |learns| {
            let mut problem = Quartic {
                learns,
                learnt_after: 5,
                evaluations: 0,
            };
            chord_newton(
                &mut problem,
                vec![1.2, -0.3],
                None,
                &ChordOptions::default(),
            )
        };
        assert!(matches!(run(false), Err(ChordError::Rejected { .. })));
        let solved = run(true).expect("the learnt Jacobian");
        // A factor without secant updates is measured at every step.
        assert_eq!(solved.factorizations, solved.attempts);
        assert!((solved.x[0] - 3.0 / (2.0 * 2.0_f64.sqrt())).abs() < 1e-9);
    }

    /// `x² = 2` on `x > 1.3`, with the slope through the two evaluated points
    /// nearest to `x`. One point alone has the slope 1/10, which is far too
    /// small.
    struct Fitted {
        learns: bool,
        seen: Vec<(f64, f64)>,
    }

    impl ChordProblem for Fitted {
        type Evaluation = f64;
        type Factor = f64;
        type Error = &'static str;

        fn evaluate(&mut self, x: &[f64]) -> Result<f64, Self::Error> {
            let residual = x[0] * x[0] - 2.0;
            self.seen.push((x[0], residual));
            Ok(residual)
        }

        fn residual_norm(&self, at: &f64) -> f64 {
            at.abs()
        }

        fn factor(
            &mut self,
            x: &[f64],
            _: &f64,
            _: usize,
        ) -> Result<Option<(f64, JacobianSource)>, Self::Error> {
            let distance = |point: &(f64, f64)| (point.0 - x[0]).abs();
            self.seen
                .sort_by(|a, b| distance(a).total_cmp(&distance(b)));
            let slope = match self.seen[..] {
                [a, b, ..] => (b.1 - a.1) / (b.0 - a.0),
                _ => 0.1,
            };
            Ok(Some((slope, JacobianSource::Measured)))
        }

        fn correction(&mut self, j: &f64, _: &[f64], at: &f64) -> Result<Vec<f64>, Self::Error> {
            Ok(vec![-at / j])
        }

        fn admissible(&mut self, _: &[f64], trial: &[f64]) -> bool {
            trial[0] > 1.3
        }

        fn learns(&self) -> bool {
            self.learns
        }
    }

    #[test]
    fn a_learning_evaluator_sees_the_refused_trials() {
        // The first correction from 1.5 is -2.5, and even an eighth of it
        // leaves the domain.
        let run = |learns| {
            let mut problem = Fitted {
                learns,
                seen: Vec::new(),
            };
            let solved = chord_newton(&mut problem, vec![1.5], None, &ChordOptions::default());
            (solved, problem.seen)
        };
        let (refusal, seen) = run(false);
        assert_eq!(
            refusal.err(),
            Some(ChordError::Rejected {
                measure: 0.25,
                damping: 0.125
            })
        );
        assert_eq!(seen.len(), 1);
        let (solved, seen) = run(true);
        let solved = solved.expect("the slope through the refused trials");
        assert!((solved.x[0] - std::f64::consts::SQRT_2).abs() < 1e-10);
        assert_eq!(solved.attempts, solved.steps + 1);
        assert_eq!(seen.len(), 1 + 4 + solved.steps);
    }
}
