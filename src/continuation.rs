//! Natural-parameter continuation of a solution branch.
//!
//! [`continue_natural`] follows the solution `x(λ)` of `F(x, λ) = 0` over a
//! list of parameter values, the stations. The branch predicts `x` at the new
//! `λ` from the current point and corrects it there. The driver owns the step
//! lengths, the shortening after a failed corrector and the accuracy asked of
//! the points on the way.
//!
//! # When this is the right scheme
//!
//! Between two folds a branch is a function of the parameter, and the caller
//! wants it at given parameters: a temperature grid, a list of fields. The
//! corrector is then an ordinary solve at fixed `λ`. It keeps its own
//! discretization, its constraint borders and its symmetric Jacobian, none of
//! which survives bordering with an arclength equation unchanged. At a fold
//! `F_x` is singular and `x(λ)` ends. No step length passes it, and the
//! driver reports [`ContinuationError::Stalled`] there. Following the curve
//! through a fold takes the arclength as the parameter (Keller 1983;
//! Allgower and Georg 2003, Chapters 2 and 6).
//!
//! # Step length
//!
//! [`StepControl::Stations`] tries the whole way to the next station. It fits
//! stations that lie within the reach of the corrector, where a failure is
//! the exception.
//!
//! [`StepControl::Contraction`] chooses the step from an error model
//! (Deuflhard 2011, Section 5.1). Let `ω` be the affine covariant Lipschitz
//! constant of `F_x`, `x̂` the predicted point and `e = ω ‖x̂ - x(λ)‖`. The
//! first Newton correction `Δ₀` and the next one from the same factor, `Δ₁`,
//! obey
//!
//! ```text
//! ω ‖Δ₀‖ <= e + e²/2,        Θ₀ = ‖Δ₁‖ / ‖Δ₀‖ <= ω ‖Δ₀‖ / 2,
//! ```
//!
//! so `e >= g(Θ₀)` with `g(Θ) = √(1 + 4Θ) - 1`. A predictor of order `p` has
//! `e = ω η |Δλ|ᵖ`, which makes `(g(Θ̄) / g(Θ₀))^(1/p)` the factor from a step
//! with the contraction `Θ₀` to one with the contraction `Θ̄`. The iteration
//! converges for `ω ‖Δ₀‖ <= 1/2`, which implies `Θ₀ <= 1/4` and makes 1/4 the
//! usual target. The order is 1 for the previous point as the prediction and 2
//! for a tangent or a secant. A factor that is itself inexact puts a floor
//! under `Θ₀` that no step length removes; use [`StepControl::Stations`] with
//! it.
//!
//! # Accuracy on the way
//!
//! A point before the last station only carries the next predictor. Its
//! corrector error adds to a predictor error that is larger by orders of
//! magnitude, so [`Leg::tolerance_scale`](crate::continuation::Leg::tolerance_scale)
//! loosens the corrector there.
//!
//! References:
//! - P. Deuflhard, *Newton Methods for Nonlinear Problems*, Springer, 2011,
//!   <https://doi.org/10.1007/978-3-642-23899-4>.
//! - E. L. Allgower and K. Georg, *Introduction to Numerical Continuation
//!   Methods*, SIAM, 2003, <https://doi.org/10.1137/1.9780898719154>.
//! - H. B. Keller, *The Bordering Algorithm and Path Following Near Singular
//!   Points of Higher Nullity*, SIAM J. Sci. Stat. Comput. 4 (1983) 573--582,
//!   <https://doi.org/10.1137/0904039>.
//!
//! The root of `x³ + x = λ` at `λ = 10`, from the trivial one at `λ = 0`:
//!
//! ```
//! use rgmin::continuation::{Advance, Leg, NaturalBranch, NaturalOptions, continue_natural};
//!
//! struct Cubic;
//! impl NaturalBranch for Cubic {
//!     type Point = f64;
//!     type Error = String;
//!     fn advance(&mut self, from: &f64, leg: &Leg) -> Result<Advance<f64, String>, String> {
//!         // Predict along the tangent dx/dλ = 1 / (3x² + 1), then correct.
//!         let mut x = from + (leg.to - leg.from) / (3.0 * from * from + 1.0);
//!         for _ in 0..8 {
//!             let step = (x * x * x + x - leg.to) / (3.0 * x * x + 1.0);
//!             x -= step;
//!             if step.abs() < 1e-12 * leg.tolerance_scale {
//!                 return Ok(Advance::Reached { point: x, contraction: None });
//!             }
//!         }
//!         Ok(Advance::Shorten { cause: "no convergence".into(), contraction: None })
//!     }
//! }
//!
//! let path = continue_natural(&mut Cubic, 0.0, 0.0, &[2.0, 10.0], &NaturalOptions::default())
//!     .unwrap();
//! assert!((path.point - 2.0).abs() < 1e-12);
//! ```

use thiserror::Error;

/// One attempted step of the parameter.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Leg {
    /// Parameter of the current point.
    pub from: f64,
    /// Parameter to correct at.
    pub to: f64,
    /// Whether `to` is one of the stations. A shortened step ends between
    /// two of them.
    pub on_station: bool,
    /// Whether `to` is the last station. A list that repeats its last value
    /// ends at the first of the equal stations.
    pub last: bool,
    /// Factor on the corrector tolerance at `to`: 1 at the last station and
    /// [`NaturalOptions::loosen`] before it.
    pub tolerance_scale: f64,
}

/// Outcome of one attempted step.
#[derive(Clone, Debug, PartialEq)]
pub enum Advance<T, E> {
    /// The corrector converged.
    Reached {
        /// The solution at [`Leg::to`].
        point: T,
        /// First contraction `Θ₀` of the corrector, for
        /// [`StepControl::Contraction`]. `None` when it took no step or does
        /// not measure it, which lets the next step grow the most.
        contraction: Option<f64>,
    },
    /// The corrector failed in a way that a shorter step can cure.
    Shorten {
        /// Why. The last cause is part of [`ContinuationError::Stalled`].
        cause: E,
        /// First contraction `Θ₀`, when the corrector got that far.
        contraction: Option<f64>,
    },
}

/// A solution branch as [`continue_natural`] sees it.
pub trait NaturalBranch {
    /// A solution with whatever the next prediction needs, for example its
    /// tangent and its discretization.
    type Point;
    /// Failure of the branch.
    type Error;

    /// Predict the solution at `leg.to` from the one at `leg.from` and correct
    /// it there.
    ///
    /// # Errors
    ///
    /// An `Err` ends the continuation. It is for failures that no shorter
    /// step cures, such as a refused evaluation or a point that has left the
    /// branch. A corrector that did not converge returns
    /// [`Advance::Shorten`].
    fn advance(
        &mut self,
        from: &Self::Point,
        leg: &Leg,
    ) -> Result<Advance<Self::Point, Self::Error>, Self::Error>;
}

/// How [`continue_natural`] chooses the length of the next step.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum StepControl {
    /// The whole way to the next station.
    #[default]
    Stations,
    /// Aim for the first contraction `target` with a predictor of the given
    /// order: 1 for the previous point, 2 for a tangent or a secant.
    Contraction {
        /// Order `p` of the predictor error in the step length.
        order: u32,
        /// Contraction `Θ̄` to aim for, below one half.
        target: f64,
    },
}

/// Smallest factor on a step that one failure or one slow corrector applies.
const LARGEST_CUT: f64 = 0.1;

/// Controls of [`continue_natural`]. Chain the `with_*` setters after
/// `default()`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct NaturalOptions {
    /// Length of the first step. `None` tries the whole way to the first
    /// station.
    pub first_step: Option<f64>,
    /// Choice of the later steps.
    pub control: StepControl,
    /// Factor on a step whose corrector failed. A measured contraction can
    /// shorten it further, down to one tenth. The default is one half.
    pub cut: f64,
    /// Largest factor from one step to the next under
    /// [`StepControl::Contraction`]. The default is 2.
    pub max_growth: f64,
    /// Factor on the corrector tolerance before the last station. The default
    /// is 10.
    pub loosen: f64,
    /// Smallest step, relative to the larger of the two parameters it lies
    /// between. The default is `1e-8`.
    pub min_step: f64,
    /// Attempted steps before the continuation gives up. The default is 200.
    pub max_steps: usize,
}

impl Default for NaturalOptions {
    fn default() -> Self {
        Self {
            first_step: None,
            control: StepControl::Stations,
            cut: 0.5,
            max_growth: 2.0,
            loosen: 10.0,
            min_step: 1e-8,
            max_steps: 200,
        }
    }
}

with_setters!(NaturalOptions {
    with_first_step => first_step: opt f64,
    with_control => control: val StepControl,
    with_cut => cut: val f64,
    with_max_growth => max_growth: val f64,
    with_loosen => loosen: val f64,
    with_min_step => min_step: val f64,
    with_max_steps => max_steps: val usize,
});

impl NaturalOptions {
    fn check<E>(&self) -> Result<(), ContinuationError<E>> {
        let refuse = |what| Err(ContinuationError::InvalidOption { what });
        let positive = |v: f64| v.is_finite() && v > 0.0;
        if self.first_step.is_some_and(|h| !positive(h)) {
            return refuse("first_step must be finite and positive");
        }
        if let StepControl::Contraction { order, target } = self.control
            && (order == 0 || !(target > 0.0 && target < 0.5))
        {
            return refuse("contraction control needs an order and a target in (0, 1/2)");
        }
        if !(self.cut >= LARGEST_CUT && self.cut < 1.0) {
            return refuse("cut must be in [0.1, 1)");
        }
        if !(self.max_growth.is_finite() && self.max_growth >= 1.0) {
            return refuse("max_growth must be finite and at least 1");
        }
        if !(self.loosen.is_finite() && self.loosen >= 1.0) {
            return refuse("loosen must be finite and at least 1");
        }
        if !positive(self.min_step) {
            return refuse("min_step must be finite and positive");
        }
        Ok(())
    }
}

/// Record of one attempted step.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct NaturalStep {
    /// The step.
    pub leg: Leg,
    /// Whether the corrector converged.
    pub accepted: bool,
    /// Its first contraction, when measured.
    pub contraction: Option<f64>,
}

/// Result of [`continue_natural`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct NaturalPath<T> {
    /// The solution at the last station.
    pub point: T,
    /// Every attempted step in order.
    pub steps: Vec<NaturalStep>,
}

/// A continuation that did not reach its last station.
#[derive(Clone, Debug, PartialEq, Error)]
#[non_exhaustive]
pub enum ContinuationError<E> {
    /// The branch refused to continue.
    #[error("the branch refused to continue")]
    Branch(E),
    /// An option is outside its range.
    #[error("continuation options: {what}")]
    InvalidOption {
        /// What was refused.
        what: &'static str,
    },
    /// The stations do not run away from the start in one direction.
    #[error("station {index} does not continue away from the start")]
    Stations {
        /// Position of the first offending station.
        index: usize,
    },
    /// The step fell below [`NaturalOptions::min_step`]. A fold of the branch
    /// ends this way.
    #[error("the continuation stalled at the parameter {at}")]
    Stalled {
        /// Parameter of the last accepted point.
        at: f64,
        /// The next step length, which was refused.
        step: f64,
        /// Cause of the last failure.
        cause: E,
    },
    /// The step limit ran out.
    #[error("{attempts} continuation steps ended at the parameter {at}")]
    StepLimit {
        /// Attempted steps.
        attempts: usize,
        /// Parameter of the last accepted point.
        at: f64,
    },
}

/// Factor from a step whose corrector contracted by `theta` first to one that
/// contracts by `target`, for a predictor of order `order`.
///
/// This is `(g(target) / g(theta))^(1/order)` with `g(Θ) = √(1 + 4Θ) - 1`, as
/// derived in the [module documentation](self). A `theta` of zero returns
/// infinity and an infinite one returns zero. The caller bounds the factor.
///
/// ```
/// // The corrector contracted as wanted: keep the step.
/// assert_eq!(rgmin::continuation::contraction_step_factor(0.25, 0.25, 2), 1.0);
/// ```
pub fn contraction_step_factor(theta: f64, target: f64, order: u32) -> f64 {
    // √(1 + 4Θ) - 1 without the cancellation at small Θ, over 4. The root is
    // taken of 1/4 + Θ, which is finite for every finite Θ.
    let g = |theta: f64| {
        if theta == f64::INFINITY {
            theta
        } else {
            theta / (2.0 * (0.25 + theta).sqrt() + 1.0)
        }
    };
    rgsafemath_core::pow_certified(g(target) / g(theta), 1.0 / f64::from(order))
}

/// Increment of the parameter as a solution past a pitchfork or Hopf point
/// sees it.
///
/// Past a simple branch point at `branch`, the components that break the
/// symmetry grow as `u = √(λ - branch)` and are odd in `u` (Crandall and
/// Rabinowitz 1971, <https://doi.org/10.1016/0022-1236(71)90015-2>). The
/// tangent predictor of such a component is linear in `u` rather than in `λ`:
/// `dx/dλ` times the returned `2 u₀ (u₁ - u₀)`. A step linear in `λ` is too
/// long by the factor `(u₁ + u₀) / (2 u₀)`. The parameters may lie on either
/// side of `branch`, both on the same one.
///
/// ```
/// use rgmin::continuation::square_root_increment;
/// // x = √λ from 1 to 4, with dx/dλ = 1/2 at λ = 1.
/// assert_eq!(1.0 + 0.5 * square_root_increment(1.0, 4.0, 0.0), 2.0);
/// ```
pub fn square_root_increment(from: f64, to: f64, branch: f64) -> f64 {
    let u0 = (from - branch).abs().sqrt();
    let u1 = (to - branch).abs().sqrt();
    (2.0 * u0 * (u1 - u0)).copysign(to - from)
}

/// Follow a branch from `start`, its solution at the parameter `at`, through
/// `stations` in order.
///
/// The stations run away from `at` in one direction, up or down. One that
/// equals the current parameter is passed without a step. The
/// [module documentation](self) describes the choice of the steps.
///
/// # Errors
///
/// [`ContinuationError::Stalled`] and [`ContinuationError::StepLimit`] say
/// where the branch could not be followed further. An error of the branch is
/// returned as [`ContinuationError::Branch`] at once.
pub fn continue_natural<B: NaturalBranch + ?Sized>(
    branch: &mut B,
    start: B::Point,
    at: f64,
    stations: &[f64],
    options: &NaturalOptions,
) -> Result<NaturalPath<B::Point>, ContinuationError<B::Error>> {
    options.check()?;
    check_stations(at, stations)?;
    let mut at = at;
    let mut point = start;
    let mut steps = Vec::new();
    // Length proposed for the next step. `None` is the whole way.
    let mut proposed = options.first_step;
    for (index, &station) in stations.iter().enumerate() {
        while at != station {
            if steps.len() == options.max_steps {
                return Err(ContinuationError::StepLimit {
                    attempts: steps.len(),
                    at,
                });
            }
            let remaining = station - at;
            let short = proposed.filter(|step| *step < remaining.abs());
            let (to, length) = match short {
                Some(step) => (at + step.copysign(remaining), step),
                None => (station, remaining.abs()),
            };
            let on_station = short.is_none();
            let last = on_station && stations[index + 1..].iter().all(|later| *later == station);
            let leg = Leg {
                from: at,
                to,
                on_station,
                last,
                tolerance_scale: if last { 1.0 } else { options.loosen },
            };
            let outcome = branch
                .advance(&point, &leg)
                .map_err(ContinuationError::Branch)?;
            let (accepted, contraction) = match &outcome {
                Advance::Reached { contraction, .. } => (true, *contraction),
                Advance::Shorten { contraction, .. } => (false, *contraction),
            };
            steps.push(NaturalStep {
                leg,
                accepted,
                contraction,
            });
            let factor = match (options.control, contraction) {
                (StepControl::Contraction { order, target }, Some(theta)) if theta >= 0.0 => {
                    Some(contraction_step_factor(theta, target, order))
                }
                _ => None,
            };
            match outcome {
                Advance::Reached { point: next, .. } => {
                    point = next;
                    at = to;
                    proposed = match options.control {
                        StepControl::Stations => None,
                        StepControl::Contraction { .. } => {
                            let factor = factor.unwrap_or(f64::INFINITY);
                            let next = length * factor.clamp(LARGEST_CUT, options.max_growth);
                            // A station cut this step short. The length
                            // proposed before it stands, unless the measured
                            // contraction asks for a shorter one.
                            Some(match proposed {
                                Some(step) if on_station => next.max(step.min(length * factor)),
                                _ => next,
                            })
                        }
                    };
                }
                Advance::Shorten { cause, .. } => {
                    let factor = factor.unwrap_or(options.cut);
                    let next = length * factor.clamp(LARGEST_CUT, options.cut);
                    if next <= options.min_step * at.abs().max(station.abs()) || at + next == at {
                        return Err(ContinuationError::Stalled {
                            at,
                            step: next,
                            cause,
                        });
                    }
                    proposed = Some(next);
                }
            }
        }
    }
    Ok(NaturalPath { point, steps })
}

fn check_stations<E>(at: f64, stations: &[f64]) -> Result<(), ContinuationError<E>> {
    if !at.is_finite() {
        return Err(ContinuationError::InvalidOption {
            what: "the start parameter must be finite",
        });
    }
    let mut previous = at;
    let (mut up, mut down) = (false, false);
    for (index, &station) in stations.iter().enumerate() {
        up |= station > previous;
        down |= station < previous;
        if !station.is_finite() || (up && down) {
            return Err(ContinuationError::Stations { index });
        }
        previous = station;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chord::{
        ChordError, ChordMeasure, ChordOptions, ChordProblem, JacobianSource, chord_newton,
    };

    /// A corrector that converges for steps up to `reach` and records what it
    /// was asked.
    struct Reach {
        reach: f64,
        legs: Vec<Leg>,
    }

    impl NaturalBranch for Reach {
        type Point = f64;
        type Error = &'static str;

        fn advance(
            &mut self,
            from: &f64,
            leg: &Leg,
        ) -> Result<Advance<f64, Self::Error>, Self::Error> {
            assert_eq!(*from, leg.from);
            self.legs.push(*leg);
            Ok(if (leg.to - leg.from).abs() <= self.reach {
                Advance::Reached {
                    point: leg.to,
                    contraction: None,
                }
            } else {
                Advance::Shorten {
                    cause: "too far",
                    contraction: None,
                }
            })
        }
    }

    fn walk(
        reach: f64,
        at: f64,
        stations: &[f64],
        options: &NaturalOptions,
    ) -> (
        Result<NaturalPath<f64>, ContinuationError<&'static str>>,
        Vec<Leg>,
    ) {
        let mut branch = Reach {
            reach,
            legs: Vec::new(),
        };
        let path = continue_natural(&mut branch, at, at, stations, options);
        (path, branch.legs)
    }

    #[test]
    fn a_failed_step_is_halved_and_the_rest_is_tried_again_whole() {
        let options = NaturalOptions::default();
        let (path, legs) = walk(0.3, 0.0, &[1.0], &options);
        let path = path.expect("the station is reachable");
        assert_eq!(path.point, 1.0);
        let tried: Vec<(f64, f64)> = legs.iter().map(|leg| (leg.from, leg.to)).collect();
        // From 0: 1, 1/2, 1/4. From 1/4: 3/4 left, 3/8, 3/16. From 7/16: 9/16
        // left, 9/32. From 23/32: 9/32 left.
        assert_eq!(
            tried,
            [
                (0.0, 1.0),
                (0.0, 0.5),
                (0.0, 0.25),
                (0.25, 1.0),
                (0.25, 0.625),
                (0.25, 0.4375),
                (0.4375, 1.0),
                (0.4375, 0.71875),
                (0.71875, 1.0),
            ]
        );
        let recorded: Vec<Leg> = path.steps.iter().map(|step| step.leg).collect();
        assert_eq!(recorded, legs);
        // The mirrored walk takes the mirrored steps.
        let (mirrored, down) = walk(0.3, 0.0, &[-1.0], &options);
        assert_eq!(mirrored.expect("the mirrored station").point, -1.0);
        assert!(
            legs.iter()
                .zip(&down)
                .all(|(a, b)| a.from == -b.from && a.to == -b.to)
        );
        assert_eq!(legs.len(), down.len());
    }

    #[test]
    fn only_the_last_station_is_asked_for_the_full_accuracy() {
        let options = NaturalOptions::default().with_loosen(30.0);
        let (path, legs) = walk(0.6, 0.0, &[0.5, 1.5], &options);
        path.expect("both stations are reachable");
        let asked: Vec<(f64, bool, bool, f64)> = legs
            .iter()
            .map(|leg| (leg.to, leg.on_station, leg.last, leg.tolerance_scale))
            .collect();
        assert_eq!(
            asked,
            [
                (0.5, true, false, 30.0),
                (1.5, true, true, 1.0),
                (1.0, false, false, 30.0),
                (1.5, true, true, 1.0),
            ]
        );
    }

    #[test]
    fn a_station_at_the_current_parameter_takes_no_step() {
        let options = NaturalOptions::default();
        let (path, legs) = walk(1.0, 2.0, &[2.0, 3.0, 3.0], &options);
        assert_eq!(path.expect("one step").point, 3.0);
        assert_eq!(legs.len(), 1);
        // No step follows, so this one is asked for the full accuracy.
        assert!(legs[0].last);
        assert_eq!(legs[0].tolerance_scale, 1.0);
        let (path, legs) = walk(1.0, 2.0, &[], &options);
        assert_eq!(path.expect("no step").point, 2.0);
        assert!(legs.is_empty());
    }

    #[test]
    fn limits_and_bad_input_are_typed() {
        let options = NaturalOptions::default();
        let (path, legs) = walk(0.0, 1.0, &[2.0], &options.with_min_step(0.1));
        // 1/2 and 1/4 are longer than a tenth of 2, 1/8 is not.
        assert_eq!(legs.len(), 3);
        assert_eq!(
            path,
            Err(ContinuationError::Stalled {
                at: 1.0,
                step: 0.125,
                cause: "too far"
            })
        );
        let (path, _) = walk(0.1, 0.0, &[10.0], &options.with_max_steps(7));
        assert!(
            matches!(path, Err(ContinuationError::StepLimit { attempts: 7, .. })),
            "{path:?}"
        );
        for (stations, index) in [
            (&[1.0, 0.5][..], 1),
            (&[-1.0, 0.5][..], 1),
            (&[1e-200, 0.0][..], 1),
            (&[f64::NAN][..], 0),
            (&[1.0, f64::INFINITY][..], 1),
        ] {
            let (path, legs) = walk(1.0, 0.0, stations, &options);
            assert_eq!(path, Err(ContinuationError::Stations { index }));
            assert!(legs.is_empty());
        }
        for options in [
            options.with_first_step(0.0),
            options.with_cut(1.0),
            options.with_max_growth(0.5),
            options.with_loosen(0.1),
            options.with_min_step(f64::NAN),
            options.with_control(StepControl::Contraction {
                order: 0,
                target: 0.25,
            }),
            options.with_control(StepControl::Contraction {
                order: 2,
                target: 0.5,
            }),
        ] {
            let (path, _) = walk(1.0, 0.0, &[1.0], &options);
            assert!(
                matches!(path, Err(ContinuationError::InvalidOption { .. })),
                "{options:?}"
            );
        }
    }

    /// `a x³ + x = λ`, monotone for `a >= 0` and with folds for `a < 0`.
    struct Cubic {
        a: f64,
        lambda: f64,
    }

    impl Cubic {
        fn new(a: f64) -> Self {
            Self { a, lambda: 0.0 }
        }

        fn slope(&self, x: f64) -> f64 {
            3.0 * self.a * x * x + 1.0
        }

        /// The real root for `a > 0`.
        fn root(&self, lambda: f64) -> f64 {
            let q = 0.5 * lambda / self.a;
            let s = (q * q + (3.0 * self.a).powi(-3)).sqrt();
            // The larger term has no cancellation, and the product of the two
            // cube roots is -1/(3a).
            let u = (q.abs() + s).cbrt().copysign(q);
            u - 1.0 / (3.0 * self.a * u)
        }
    }

    impl ChordProblem for Cubic {
        type Evaluation = f64;
        type Factor = f64;
        type Error = &'static str;

        fn evaluate(&mut self, x: &[f64]) -> Result<f64, Self::Error> {
            Ok(self.a * x[0].powi(3) + x[0] - self.lambda)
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
            Ok(Some((self.slope(x[0]), JacobianSource::Measured)))
        }

        fn correction(&mut self, j: &f64, _: &[f64], at: &f64) -> Result<Vec<f64>, Self::Error> {
            Ok(vec![-at / j])
        }
    }

    impl NaturalBranch for Cubic {
        type Point = f64;
        type Error = ChordError<&'static str>;

        fn advance(
            &mut self,
            from: &f64,
            leg: &Leg,
        ) -> Result<Advance<f64, Self::Error>, Self::Error> {
            self.lambda = leg.to;
            let start = vec![from + (leg.to - leg.from) / self.slope(*from)];
            let options = ChordOptions::default()
                .with_measure(ChordMeasure::Correction)
                .with_tolerance(1e-12 * leg.tolerance_scale)
                .with_backtracks(0);
            match chord_newton(self, start, None, &options) {
                Ok(solved) => Ok(Advance::Reached {
                    point: solved.x[0],
                    contraction: solved.contraction,
                }),
                Err(cause @ ChordError::Problem(_)) => Err(cause),
                Err(cause) => Ok(Advance::Shorten {
                    cause,
                    contraction: None,
                }),
            }
        }
    }

    #[test]
    fn the_branch_ends_at_the_closed_form_root() {
        for control in [
            StepControl::Stations,
            StepControl::Contraction {
                order: 2,
                target: 0.25,
            },
        ] {
            let mut cubic = Cubic::new(1.0);
            let start = cubic.root(-30.0);
            let options = NaturalOptions::default()
                .with_control(control)
                .with_first_step(1.0);
            let path = continue_natural(&mut cubic, start, -30.0, &[-1.0, 2.0, 30.0], &options)
                .expect("a branch without folds");
            assert!((path.point - cubic.root(30.0)).abs() < 1e-12, "{control:?}");
            for station in [-1.0, 2.0, 30.0] {
                assert!(path.steps.iter().any(|s| s.accepted && s.leg.to == station));
            }
        }
    }

    #[test]
    fn the_first_contraction_of_a_square_root_has_the_model_value() {
        // For x² = λ from the previous root √λ₀ the first correction is
        // (λ₁ - λ₀) / (2√λ₀) and the next one is smaller by
        // |λ₁ - λ₀| / (4λ₀), so the model step to Θ = 1/4 is about λ₀.
        let (from, to) = (4.0_f64, 5.0_f64);
        let x0 = from.sqrt();
        let first = (to - from) / (2.0 * x0);
        let second = -((x0 + first).powi(2) - to) / (2.0 * x0);
        let theta = (second / first).abs();
        assert!((theta - (to - from) / (4.0 * from)).abs() < 1e-15);
        // The exact distance e = ω |x̂ - x| with ω = 1/x₀ is never below the
        // estimate g(Θ₀).
        let e = (to.sqrt() - x0) / x0;
        assert!(e >= (1.0 + 4.0 * theta).sqrt() - 1.0 - 1e-15);
        // Here the bound is an equality: the solution moves away from x̂.
        assert!((e - ((1.0 + 4.0 * theta).sqrt() - 1.0)).abs() < 1e-14);
        // The order takes the root of the factor.
        let one = contraction_step_factor(theta, 0.25, 1);
        let two = contraction_step_factor(theta, 0.25, 2);
        assert!((two * two - one).abs() < 1e-14 * one);
        assert!((one - (2.0_f64.sqrt() - 1.0) / e).abs() < 1e-13);
    }

    #[test]
    fn a_corrector_that_blows_up_shortens_the_step_the_most() {
        assert_eq!(contraction_step_factor(f64::INFINITY, 0.25, 2), 0.0);
        assert_eq!(contraction_step_factor(0.0, 0.25, 2), f64::INFINITY);
        let huge = contraction_step_factor(f64::MAX, 0.25, 1);
        // g(Θ) = 2√Θ for a large Θ.
        let expected = (2.0_f64.sqrt() - 1.0) / (2.0 * f64::MAX.sqrt());
        assert!((huge / expected - 1.0).abs() < 1e-14, "{huge:e}");

        struct BlowsUp(f64, Vec<f64>);
        impl NaturalBranch for BlowsUp {
            type Point = ();
            type Error = &'static str;
            fn advance(
                &mut self,
                (): &(),
                leg: &Leg,
            ) -> Result<Advance<(), Self::Error>, Self::Error> {
                self.1.push(leg.to);
                Ok(Advance::Shorten {
                    cause: "no convergence",
                    contraction: Some(self.0),
                })
            }
        }
        let options =
            NaturalOptions::default()
                .with_min_step(2e-3)
                .with_control(StepControl::Contraction {
                    order: 2,
                    target: 0.25,
                });
        for theta in [f64::MAX, f64::INFINITY] {
            let mut branch = BlowsUp(theta, Vec::new());
            let refusal = continue_natural(&mut branch, (), 0.0, &[1.0], &options);
            assert!(
                matches!(refusal, Err(ContinuationError::Stalled { at: 0.0, .. })),
                "{refusal:?}"
            );
            // Each step is a tenth of the one before it.
            assert_eq!(branch.1.len(), 3);
            for (k, to) in branch.1.iter().enumerate() {
                assert!((to * 10.0_f64.powi(k as i32) - 1.0).abs() < 1e-14);
            }
        }
    }

    /// `ln x = λ`. The contraction depends on the step length alone, so a
    /// step control has one fixed point along the whole branch.
    struct Exponential {
        tangent: bool,
        lambda: f64,
        scale: f64,
    }

    impl ChordProblem for Exponential {
        type Evaluation = f64;
        type Factor = f64;
        type Error = &'static str;

        fn evaluate(&mut self, x: &[f64]) -> Result<f64, Self::Error> {
            Ok(x[0].ln() - self.lambda)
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

        fn correction_norm(&self, correction: &[f64]) -> f64 {
            correction[0].abs() / self.scale
        }
    }

    impl NaturalBranch for Exponential {
        type Point = f64;
        type Error = ChordError<&'static str>;

        fn advance(
            &mut self,
            from: &f64,
            leg: &Leg,
        ) -> Result<Advance<f64, Self::Error>, Self::Error> {
            let step = if self.tangent { leg.to - leg.from } else { 0.0 };
            self.lambda = leg.to;
            self.scale = from * (1.0 + step);
            let options = ChordOptions::default()
                .with_measure(ChordMeasure::Correction)
                .with_tolerance(1e-13 * leg.tolerance_scale);
            let solved = chord_newton(self, vec![self.scale], None, &options)?;
            Ok(Advance::Reached {
                point: solved.x[0],
                contraction: solved.contraction,
            })
        }
    }

    #[test]
    fn contraction_control_settles_on_its_target_for_both_predictor_orders() {
        for (tangent, order) in [(false, 1), (true, 2)] {
            let mut branch = Exponential {
                tangent,
                lambda: 0.0,
                scale: 1.0,
            };
            let options = NaturalOptions::default()
                .with_control(StepControl::Contraction {
                    order,
                    target: 0.25,
                })
                .with_first_step(0.01);
            let path = continue_natural(&mut branch, 1.0, 0.0, &[40.0], &options)
                .expect("a branch without folds");
            assert!((path.point / 40.0_f64.exp() - 1.0).abs() < 1e-12);
            assert!(path.steps.iter().all(|step| step.accepted));
            let theta = |step: &NaturalStep| step.contraction.expect("a measured contraction");
            // The first contraction is about 1/200 for the previous point as
            // the prediction and 1e-5 for the tangent.
            assert!(theta(&path.steps[0]) < 0.01);
            // The largest growth needs eight doublings, the approach to the
            // fixed point a few steps more. The last step is cut by the
            // station.
            let settled = &path.steps[16..path.steps.len() - 1];
            assert!(settled.len() > 5, "{}", path.steps.len());
            for step in settled {
                assert!((theta(step) - 0.25).abs() < 1e-3, "order {order}: {step:?}");
            }
        }
    }

    #[test]
    fn a_step_cut_by_a_station_does_not_shorten_the_next_one() {
        let options = NaturalOptions::default()
            .with_control(StepControl::Contraction {
                order: 2,
                target: 0.25,
            })
            .with_first_step(1.0)
            .with_max_growth(1.0);
        let (path, legs) = walk(f64::INFINITY, 0.0, &[1.0625, 5.0], &options);
        path.expect("no corrector fails");
        let taken: Vec<f64> = legs.iter().map(|leg| leg.to).collect();
        assert_eq!(taken[..3], [1.0, 1.0625, 2.0625]);
    }

    #[test]
    fn a_step_cut_by_a_station_still_reports_a_harder_branch() {
        /// The error model of the module with a predictor of order 2, where
        /// the length with the contraction 1/4 depends on the start of a leg.
        struct Model(fn(f64) -> f64, Vec<f64>);
        impl NaturalBranch for Model {
            type Point = ();
            type Error = &'static str;
            fn advance(
                &mut self,
                (): &(),
                leg: &Leg,
            ) -> Result<Advance<(), Self::Error>, Self::Error> {
                let length = leg.to - leg.from;
                self.1.push(length);
                let e = (2.0_f64.sqrt() - 1.0) * (length / (self.0)(leg.from)).powi(2);
                Ok(Advance::Reached {
                    point: (),
                    contraction: Some(e * (2.0 + e) / 4.0),
                })
            }
        }
        let options = NaturalOptions::default()
            .with_control(StepControl::Contraction {
                order: 2,
                target: 0.25,
            })
            .with_first_step(0.5);
        let third = |wanted: fn(f64) -> f64| {
            let mut branch = Model(wanted, Vec::new());
            continue_natural(&mut branch, (), 0.0, &[0.5625, 2.0], &options)
                .expect("no corrector fails");
            assert_eq!(branch.1[..2], [0.5, 0.0625]);
            branch.1[2]
        };
        // The leg of 1/16 confirms the length of 1/2, or corrects it to 3/32.
        assert!((third(|_| 0.5) - 0.5).abs() < 1e-12);
        let harder = third(|from| if from < 0.5 { 0.5 } else { 0.09375 });
        assert!((harder - 0.09375).abs() < 1e-12, "{harder}");
    }

    #[test]
    fn a_fold_stalls_the_continuation_and_names_its_place() {
        // -x³ + x = λ: the branch through the origin folds at 2/(3√3).
        let mut cubic = Cubic::new(-1.0);
        let fold = 2.0 / (3.0 * 3.0_f64.sqrt());
        let refusal = continue_natural(
            &mut cubic,
            0.0,
            0.0,
            &[0.5],
            &NaturalOptions::default()
                .with_min_step(1e-6)
                .with_max_steps(1000),
        )
        .expect_err("no solution past the fold on this branch");
        match refusal {
            ContinuationError::Stalled { at, .. } => {
                assert!(at < fold && fold - at < 1e-3, "{at} against {fold}");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_refusal_of_the_branch_is_returned_at_once() {
        struct Refuses(usize);
        impl NaturalBranch for Refuses {
            type Point = ();
            type Error = &'static str;
            fn advance(
                &mut self,
                (): &(),
                _: &Leg,
            ) -> Result<Advance<(), Self::Error>, Self::Error> {
                self.0 += 1;
                Err("left the branch")
            }
        }
        let mut branch = Refuses(0);
        let path = continue_natural(&mut branch, (), 0.0, &[1.0], &NaturalOptions::default());
        assert_eq!(path, Err(ContinuationError::Branch("left the branch")));
        assert_eq!(branch.0, 1);
    }

    #[test]
    fn the_square_root_increment_is_exact_for_a_pitchfork_amplitude() {
        // x = √(λ - 2) above the branch point and √(2 - λ) below it.
        for (from, to) in [
            (2.5_f64, 3.0),
            (3.0, 2.25),
            (1.5, 1.0),
            (1.0, 1.75),
            (6.0, 6.5),
        ] {
            let side = (from - 2.0_f64).signum();
            let amplitude = |at: f64| (side * (at - 2.0)).sqrt();
            let slope = side / (2.0 * amplitude(from));
            let predicted = amplitude(from) + slope * square_root_increment(from, to, 2.0);
            assert!(
                (predicted - amplitude(to)).abs() < 1e-15,
                "{from} -> {to}: {predicted} against {}",
                amplitude(to)
            );
        }
        // Far from the branch point it is the plain increment.
        let far = square_root_increment(1e8, 1e8 + 1.0, 0.0);
        assert!((far - 1.0).abs() < 1e-7);
    }
}
