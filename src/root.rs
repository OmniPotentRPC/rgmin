//! Bracketed scalar roots.
//!
//! Bisection keeps a sign change of a continuous function inside the
//! bracket at every step, so it cannot leave the bracket or skip a root
//! the caller has isolated. It stops when the bracket has no floating-point
//! number strictly between its ends, or at an exact zero.
//!
//! [`brent`](crate::root::brent) mixes inverse quadratic interpolation with
//! bisection. The steps are those of Brent, The Computer Journal 14, 422 (1971),
//! <https://doi.org/10.1093/comjnl/14.4.422>, which is the root finder
//! of Brent, Algorithms for Minimization without Derivatives, chapter 4
//! (1973). A bisection is forced often enough that the search stays
//! inside the bracket and needs at most about the square of the evaluations
//! of a bisection.
//!
//! [`bisect_predicate`](crate::root::bisect_predicate) takes a yes/no question
//! in place of a function, such as whether a solve converges at `x`.
//!
//! The other two look for a change of sign. Across a pole such a change is
//! not a root: a caller whose function has poles tests `|f|` at the point that
//! comes back.

use thiserror::Error;

/// A bracketed root that could not be found.
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum RootError<E> {
    /// The ends are not finite and ordered.
    #[error("the bracket [{lower}, {upper}] is not a finite ordered interval")]
    InvalidBracket {
        /// Left end.
        lower: f64,
        /// Right end.
        upper: f64,
    },
    /// The function has the same strict sign at both ends.
    #[error("f({lower}) = {f_lower} and f({upper}) = {f_upper} do not bracket a root")]
    NotBracketed {
        /// Left end.
        lower: f64,
        /// Right end.
        upper: f64,
        /// Function value at the left end.
        f_lower: f64,
        /// Function value at the right end.
        f_upper: f64,
    },
    /// The function returned NaN or an infinity.
    #[error("the function is not finite at {at}")]
    NonFinite {
        /// Argument of the non-finite value.
        at: f64,
    },
    /// The relative and absolute tolerances do not define a positive finite tolerance.
    #[error("rtol = {rtol} and atol = {atol} do not define a positive finite tolerance")]
    InvalidTolerance {
        /// Relative tolerance.
        rtol: f64,
        /// Absolute tolerance.
        atol: f64,
    },
    /// `limit` evaluations were used and the sign change is still inside the bracket.
    #[error("the evaluation limit was reached on [{lower}, {upper}]")]
    Limit {
        /// Left end of the last bracket that still holds a sign change.
        lower: f64,
        /// Right end of that bracket.
        upper: f64,
    },
    /// The question got the same answer at both ends, or the two answers are
    /// the other way round.
    #[error(
        "the predicate is {answer} at the end {at}, where the bracket needs the opposite answer"
    )]
    UnexpectedAnswer {
        /// The end.
        at: f64,
        /// What the predicate answered there.
        answer: bool,
    },
    /// The ends have no geometric mean: one is zero, or their signs differ.
    #[error("{lower} and {upper} have no geometric mean between them")]
    NoGeometricMean {
        /// Left end.
        lower: f64,
        /// Right end.
        upper: f64,
    },
    /// The caller's evaluator failed.
    #[error("the evaluator failed")]
    Evaluator(E),
}

/// A root of `f` in `[lower, upper]`, where `f` changes sign.
///
/// The returned point is an exact zero, or an end of the final bracket of
/// adjacent floating-point numbers, the one with the smaller `|f|`.
pub fn bisect<E, F>(mut f: F, lower: f64, upper: f64) -> Result<f64, RootError<E>>
where
    F: FnMut(f64) -> Result<f64, E>,
{
    if !(lower.is_finite() && upper.is_finite() && lower < upper) {
        return Err(RootError::InvalidBracket { lower, upper });
    }
    let mut eval = |x: f64| -> Result<f64, RootError<E>> {
        let value = f(x).map_err(RootError::Evaluator)?;
        if value.is_finite() {
            Ok(value)
        } else {
            Err(RootError::NonFinite { at: x })
        }
    };
    let (mut lo, mut hi) = (lower, upper);
    let (mut f_lo, f_hi) = (eval(lo)?, eval(hi)?);
    if f_lo == 0.0 {
        return Ok(lo);
    }
    if f_hi == 0.0 {
        return Ok(hi);
    }
    if f_lo.is_sign_positive() == f_hi.is_sign_positive() {
        return Err(RootError::NotBracketed {
            lower,
            upper,
            f_lower: f_lo,
            f_upper: f_hi,
        });
    }
    let mut f_hi = f_hi;
    loop {
        let mid = lo.midpoint(hi);
        if !(mid > lo && mid < hi) {
            return Ok(if f_lo.abs() <= f_hi.abs() { lo } else { hi });
        }
        let f_mid = eval(mid)?;
        if f_mid == 0.0 {
            return Ok(mid);
        }
        if f_mid.is_sign_positive() == f_lo.is_sign_positive() {
            lo = mid;
            f_lo = f_mid;
        } else {
            hi = mid;
            f_hi = f_mid;
        }
    }
}

/// Where [`bisect_predicate`] asks next.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Midpoint {
    /// Half the sum of the ends.
    #[default]
    Arithmetic,
    /// The geometric mean, which halves the ratio of the ends in place of
    /// their distance. Both ends need the same sign.
    Geometric,
}

/// Controls of [`bisect_predicate`].
///
/// Non-exhaustive: start from [`Default::default`] and chain the `with_*`
/// setters. The default asks at both ends and goes on to neighbouring
/// floating-point numbers.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct PredicateOptions {
    /// Where to ask next.
    pub midpoint: Midpoint,
    /// Part of the larger end, in magnitude, that the bracket may stay wide.
    pub rtol: f64,
    /// Width that the bracket may keep beside `rtol`.
    pub atol: f64,
    /// Halvings after which the search ends with the bracket it has.
    pub max_halvings: Option<usize>,
    /// Ask at the two ends first. Without it the caller's word is taken for
    /// both, for a question that is costly or undefined there.
    pub check_ends: bool,
}

impl Default for PredicateOptions {
    fn default() -> Self {
        Self {
            midpoint: Midpoint::Arithmetic,
            rtol: 0.0,
            atol: 0.0,
            max_halvings: None,
            check_ends: true,
        }
    }
}

with_setters!(PredicateOptions {
    with_midpoint => midpoint: val Midpoint,
    with_rtol => rtol: val f64,
    with_atol => atol: val f64,
    with_max_halvings => max_halvings: opt usize,
    with_check_ends => check_ends: val bool,
});

/// Why [`bisect_predicate`] stopped.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PredicateStop {
    /// No floating-point number lies between the ends.
    Adjacent,
    /// The width is within the tolerances.
    Tolerance,
    /// [`PredicateOptions::max_halvings`] was used up.
    Halvings,
}

/// The two sides of a change from yes to no.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct PredicateBracket {
    /// The last place that answered yes.
    pub holds: f64,
    /// The last place that answered no.
    pub fails: f64,
    /// Halvings done, each one question.
    pub halvings: usize,
    /// Why the search stopped.
    pub stop: PredicateStop,
}

/// The place between `holds_at` and `fails_at` where the answer of
/// `predicate` goes from yes to no. The ends may have either order.
///
/// Both sides of the change come back, so the caller picks the one that is
/// safe. With several changes in the bracket the search finds one of them.
/// A closure can keep what it computed at the last yes, and an error from it
/// ends the search at once.
///
/// ```
/// use rgmin::root::{Midpoint, PredicateOptions, bisect_predicate};
///
/// let options = PredicateOptions::default()
///     .with_midpoint(Midpoint::Geometric)
///     .with_rtol(1e-3);
/// let fits = |x: f64| Ok::<_, std::convert::Infallible>(x * x < 2e-12);
/// let edge = bisect_predicate(fits, 1e-12, 1.0, &options)?;
/// assert!(edge.holds < 2e-12_f64.sqrt() && edge.fails >= 2e-12_f64.sqrt());
/// # Ok::<(), rgmin::root::RootError<std::convert::Infallible>>(())
/// ```
///
/// # Errors
///
/// [`RootError::InvalidBracket`] when an end is not finite or the ends
/// coincide, [`RootError::InvalidTolerance`] when a tolerance is negative or
/// not finite, [`RootError::NoGeometricMean`] when [`Midpoint::Geometric`]
/// meets a zero end or ends of two signs, [`RootError::UnexpectedAnswer`]
/// when a checked end does not answer as given, and [`RootError::Evaluator`]
/// when `predicate` returns the caller's error.
pub fn bisect_predicate<E, F>(
    mut predicate: F,
    holds_at: f64,
    fails_at: f64,
    options: &PredicateOptions,
) -> Result<PredicateBracket, RootError<E>>
where
    F: FnMut(f64) -> Result<bool, E>,
{
    let PredicateOptions {
        midpoint,
        rtol,
        atol,
        max_halvings,
        check_ends,
    } = *options;
    let (lower, upper) = (holds_at.min(fails_at), holds_at.max(fails_at));
    if !(holds_at.is_finite() && fails_at.is_finite() && lower < upper) {
        return Err(RootError::InvalidBracket {
            lower: holds_at,
            upper: fails_at,
        });
    }
    if !(rtol.is_finite() && atol.is_finite() && rtol >= 0.0 && atol >= 0.0) {
        return Err(RootError::InvalidTolerance { rtol, atol });
    }
    if midpoint == Midpoint::Geometric && !(lower > 0.0 || upper < 0.0) {
        return Err(RootError::NoGeometricMean { lower, upper });
    }
    if check_ends {
        for (at, expected) in [(holds_at, true), (fails_at, false)] {
            let answer = predicate(at).map_err(RootError::Evaluator)?;
            if answer != expected {
                return Err(RootError::UnexpectedAnswer { at, answer });
            }
        }
    }
    let (mut holds, mut fails) = (holds_at, fails_at);
    let mut halvings = 0;
    let stop = loop {
        let Some(middle) = between(holds, fails, midpoint) else {
            break PredicateStop::Adjacent;
        };
        if (fails - holds).abs() <= rtol * holds.abs().max(fails.abs()) + atol {
            break PredicateStop::Tolerance;
        }
        if max_halvings.is_some_and(|most| halvings >= most) {
            break PredicateStop::Halvings;
        }
        halvings += 1;
        if predicate(middle).map_err(RootError::Evaluator)? {
            holds = middle;
        } else {
            fails = middle;
        }
    };
    Ok(PredicateBracket {
        holds,
        fails,
        halvings,
        stop,
    })
}

/// A number strictly between `a` and `b`, or `None` when they are neighbours.
fn between(a: f64, b: f64, midpoint: Midpoint) -> Option<f64> {
    let (lower, upper) = (a.min(b), a.max(b));
    let inside = |x: &f64| *x > lower && *x < upper;
    let geometric = (midpoint == Midpoint::Geometric)
        .then(|| (lower.abs().sqrt() * upper.abs().sqrt()).copysign(lower));
    // A geometric mean of close ends can round onto one of them while a number
    // is left between them.
    geometric
        .filter(inside)
        .or_else(|| Some(lower.midpoint(upper)).filter(inside))
}

/// A root of `f` between `lower` and `upper` by Brent's method. The ends may
/// have either order.
///
/// `rtol` and `atol` are the relative and absolute parts of the paper's
/// tolerance, `rtol * |b| + atol` at a point `b`. The procedure stops at an
/// exact zero, or when half the bracket is within that tolerance. The point
/// that comes back is then within twice the tolerance of a change of sign, and
/// next to a pole `|f|` is large there.
///
/// `limit` is the maximum number of calls to `f`. Section 2 of the 1971 paper
/// bounds that number by about the square of `log2((upper - lower) / delta)`,
/// where `delta` is the smallest tolerance on the bracket. An `rtol` below
/// [`f64::EPSILON`] with a small `atol` asks for less than the distance of two
/// neighbouring numbers, and the search can then only end at the limit.
///
/// # Errors
///
/// [`RootError::InvalidBracket`] when an end is not finite, the ends
/// coincide, or their distance is above the largest `f64`,
/// [`RootError::InvalidTolerance`] when the tolerances are not
/// finite and positive, [`RootError::NotBracketed`] when the ends have
/// the same strict sign, [`RootError::NonFinite`] when a value is not
/// finite, as it is where an argument hits a pole, [`RootError::Limit`] with
/// the last sign-changing bracket when `limit` calls are not enough,
/// and [`RootError::Evaluator`] when `f` returns the caller's error.
pub fn brent<E, F>(
    mut f: F,
    lower: f64,
    upper: f64,
    rtol: f64,
    atol: f64,
    limit: usize,
) -> Result<f64, RootError<E>>
where
    F: FnMut(f64) -> Result<f64, E>,
{
    // The 1971 procedure labels the ends and does not sort them. Sorting
    // would change the first interpolation, so either order is a bracket.
    // The steps are differences of points in the bracket. They are finite when
    // the width is, and the width is not when an end is not.
    let width = upper - lower;
    if !width.is_finite() || width == 0.0 {
        return Err(RootError::InvalidBracket { lower, upper });
    }
    if !(rtol.is_finite() && atol.is_finite() && rtol >= 0.0 && atol >= 0.0 && rtol + atol > 0.0) {
        return Err(RootError::InvalidTolerance { rtol, atol });
    }
    let mut calls = 0usize;
    let mut eval = |x: f64, ends: (f64, f64)| -> Result<f64, RootError<E>> {
        if calls == limit {
            return Err(RootError::Limit {
                lower: ends.0.min(ends.1),
                upper: ends.0.max(ends.1),
            });
        }
        calls += 1;
        let value = f(x).map_err(RootError::Evaluator)?;
        if value.is_finite() {
            Ok(value)
        } else {
            Err(RootError::NonFinite { at: x })
        }
    };
    let mut a = lower;
    let mut b = upper;
    let mut fa = eval(a, (lower, upper))?;
    let mut fb = eval(b, (lower, upper))?;
    if fa == 0.0 {
        return Ok(a);
    }
    if fb == 0.0 {
        return Ok(b);
    }
    if same_sign(fa, fb) {
        return Err(RootError::NotBracketed {
            lower,
            upper,
            f_lower: fa,
            f_upper: fb,
        });
    }
    let mut c = a;
    let mut fc = fa;
    let mut d = width;
    let mut e = d;
    loop {
        if same_sign(fb, fc) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            let (previous, previous_value) = (b, fb);
            a = previous;
            b = c;
            c = previous;
            fa = previous_value;
            fb = fc;
            fc = previous_value;
        }
        let tol = rtol * b.abs() + atol;
        let m = 0.5 * (c - b);
        if m.abs() <= tol || fb == 0.0 {
            return Ok(b);
        }
        if e.abs() >= tol && fa.abs() > fb.abs() {
            let ratio = fb / fa;
            let (mut p, mut q) = if a == c {
                (2.0 * m * ratio, 1.0 - ratio)
            } else {
                let q_ratio = fa / fc;
                let r = fb / fc;
                (
                    ratio * (2.0 * m * q_ratio * (q_ratio - r) - (b - a) * (r - 1.0)),
                    (q_ratio - 1.0) * (r - 1.0) * (ratio - 1.0),
                )
            };
            if p > 0.0 {
                q = -q;
            } else {
                p = -p;
            }
            if 2.0 * p < (3.0 * m * q - (tol * q).abs()).min((e * q).abs()) {
                e = d;
                d = p / q;
            } else {
                d = m;
                e = m;
            }
        } else {
            d = m;
            e = m;
        }
        a = b;
        fa = fb;
        if d.abs() > tol {
            b += d;
        } else if m > 0.0 {
            b += tol;
        } else {
            b -= tol;
        }
        fb = eval(b, (a, c))?;
    }
}

fn same_sign(left: f64, right: f64) -> bool {
    (left > 0.0 && right > 0.0) || (left < 0.0 && right < 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bisection_reaches_adjacent_floats() -> Result<(), RootError<()>> {
        let root = bisect(|x: f64| Ok::<f64, ()>(x * x - 2.0), 0.0, 2.0)?;
        let next = f64::from_bits(root.to_bits() + 1);
        let previous = f64::from_bits(root.to_bits() - 1);
        let exact = std::f64::consts::SQRT_2;
        assert!(previous <= exact && exact <= next, "root {root}");
        Ok(())
    }

    #[test]
    fn exact_zero_at_an_end_is_returned() -> Result<(), RootError<()>> {
        assert_eq!(bisect(|x: f64| Ok::<f64, ()>(x), 0.0, 1.0)?, 0.0);
        assert_eq!(bisect(|x: f64| Ok::<f64, ()>(x - 1.0), 0.0, 1.0)?, 1.0);
        Ok(())
    }

    #[test]
    fn extreme_brackets_do_not_overflow() -> Result<(), RootError<()>> {
        assert_eq!(bisect(|x: f64| Ok::<f64, ()>(x), -f64::MAX, f64::MAX)?, 0.0);
        let root = bisect(|x: f64| Ok::<f64, ()>(0.5 * x - 5e307), -f64::MAX, f64::MAX)?;
        let next = f64::from_bits(root.to_bits() + 1);
        let previous = f64::from_bits(root.to_bits() - 1);
        assert!(previous <= 1e308 && 1e308 <= next, "root {root}");
        Ok(())
    }

    #[test]
    fn refusals_are_typed() {
        assert!(matches!(
            bisect(|x: f64| Ok::<f64, ()>(x * x + 1.0), -1.0, 1.0),
            Err(RootError::NotBracketed { .. })
        ));
        assert!(matches!(
            bisect(|x: f64| Ok::<f64, ()>(x), 1.0, 0.0),
            Err(RootError::InvalidBracket { .. })
        ));
        assert!(matches!(
            bisect(
                |x: f64| Ok::<f64, ()>(if x > 0.5 { f64::NAN } else { x - 0.75 }),
                0.0,
                1.0
            ),
            Err(RootError::NonFinite { .. })
        ));
        assert!(matches!(
            bisect(|_: f64| Err::<f64, u8>(7), 0.0, 1.0),
            Err(RootError::Evaluator(7))
        ));
    }

    fn below(edge: f64) -> impl FnMut(f64) -> Result<bool, ()> {
        move |x| Ok(x < edge)
    }

    #[test]
    fn a_question_is_answered_to_neighbouring_numbers_from_either_side() {
        let edge = 0.3;
        for midpoint in [Midpoint::Arithmetic, Midpoint::Geometric] {
            let options = PredicateOptions::default().with_midpoint(midpoint);
            let found = bisect_predicate(below(edge), 1e-9, 7.0, &options).expect("a change");
            assert_eq!(found.stop, PredicateStop::Adjacent);
            assert_eq!((found.holds.next_up(), found.fails), (edge, edge));

            let above = |x: f64| Ok::<_, ()>(x >= edge);
            let found = bisect_predicate(above, 7.0, 1e-9, &options).expect("a change");
            assert_eq!((found.holds, found.fails.next_up()), (edge, edge));

            let mirrored = |x: f64| Ok::<_, ()>(-x < edge);
            let found = bisect_predicate(mirrored, -1e-9, -7.0, &options).expect("a change");
            assert_eq!((found.holds.next_down(), found.fails), (-edge, -edge));
        }
    }

    #[test]
    fn a_geometric_midpoint_halves_the_ratio() {
        let mut asked = Vec::new();
        let options = PredicateOptions::default()
            .with_midpoint(Midpoint::Geometric)
            .with_check_ends(false)
            .with_max_halvings(3);
        let found = bisect_predicate(
            |x: f64| {
                asked.push(x);
                Ok::<_, ()>(x < 5.0)
            },
            1e-8,
            1e8,
            &options,
        )
        .expect("a change");
        for (x, exact) in asked.iter().zip([1.0, 1e4, 1e2]) {
            assert!((x - exact).abs() <= 4.0 * f64::EPSILON * exact, "{asked:?}");
        }
        assert_eq!((found.halvings, found.stop), (3, PredicateStop::Halvings));
        assert_eq!((found.holds, found.fails), (asked[0], asked[2]));

        let wide = options.with_max_halvings(None);
        for (from, to, edge) in [(5e-324, f64::MAX, 3e200), (1e-300, 1e-200, 2e-250)] {
            let found = bisect_predicate(below(edge), from, to, &wide).expect("a change");
            assert_eq!(found.fails, edge);
            assert!(found.halvings < 80, "{found:?}");
        }
    }

    #[test]
    fn a_search_ends_at_its_tolerance() {
        let options = PredicateOptions::default().with_atol(1e-3);
        let found = bisect_predicate(below(0.3), 0.0, 1.0, &options).expect("a change");
        assert_eq!((found.halvings, found.stop), (10, PredicateStop::Tolerance));
        let options = PredicateOptions::default().with_rtol(1e-3);
        let found = bisect_predicate(below(300.0), 0.0, 1024.0, &options).expect("a change");
        assert!(found.fails - found.holds <= 1e-3 * found.fails);
        assert_eq!(found.stop, PredicateStop::Tolerance);
    }

    #[test]
    fn unchecked_ends_are_not_asked() {
        let options = PredicateOptions::default().with_check_ends(false);
        let inside = |x: f64| {
            if x > 0.0 && x < 1.0 {
                Ok(x < 0.3)
            } else {
                Err(x)
            }
        };
        let found = bisect_predicate(inside, 0.0, 1.0, &options).expect("a change");
        assert_eq!(found.fails, 0.3);
        let refused = bisect_predicate(inside, 0.0, 1.0, &options.with_check_ends(true));
        assert_eq!(refused, Err(RootError::Evaluator(0.0)));
    }

    #[test]
    fn questions_without_a_change_are_refused() {
        let options = PredicateOptions::default();
        let ask = |edge: f64, from: f64, to: f64, options: &PredicateOptions| {
            bisect_predicate(below(edge), from, to, options).expect_err("refused")
        };
        let unexpected = |at, answer| RootError::UnexpectedAnswer { at, answer };
        assert_eq!(ask(2.0, 0.0, 1.0, &options), unexpected(1.0, true));
        assert_eq!(ask(-1.0, 0.0, 1.0, &options), unexpected(0.0, false));
        assert_eq!(ask(0.5, 1.0, 0.0, &options), unexpected(1.0, false));
        for (from, to) in [(1.0, 1.0), (f64::NAN, 1.0), (0.0, f64::INFINITY)] {
            let error = ask(0.5, from, to, &options);
            assert!(matches!(error, RootError::InvalidBracket { .. }));
        }
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            for options in [options.with_rtol(bad), options.with_atol(bad)] {
                let error = ask(0.5, 0.0, 1.0, &options);
                assert!(matches!(error, RootError::InvalidTolerance { .. }));
            }
        }
        let geometric = options.with_midpoint(Midpoint::Geometric);
        for (from, to) in [(0.0, 1.0), (-1.0, 1.0), (-1.0, 0.0)] {
            let error = ask(0.5, from, to, &geometric);
            assert!(matches!(error, RootError::NoGeometricMean { .. }));
        }
    }

    /// Evaluations that section 2 of the 1971 paper allows, the square of
    /// `log2((upper - lower) / delta)`. The tolerance depends on the point, and
    /// section 6 takes its least value on the bracket for `delta`.
    fn paper_bound(lower: f64, upper: f64, rtol: f64, atol: f64) -> usize {
        let nearest = if lower <= 0.0 && upper >= 0.0 {
            0.0
        } else {
            lower.abs().min(upper.abs())
        };
        let bisections = ((upper - lower) / (rtol * nearest + atol)).log2();
        bisections.powi(2).ceil() as usize
    }

    /// A root of odd order is flat for interpolation: the line through two of
    /// its points gains a fixed factor only.
    #[test]
    fn the_root_is_found_inside_the_bracket_and_the_paper_bound() {
        let (rtol, atol) = (1e-12, 1e-12);
        for order in [1, 3, 9, 19] {
            for step in 0..24 {
                let target = 0.05 + 0.9 * (step as f64 / 23.0);
                let lower = if step % 2 == 0 { 0.0 } else { -0.4 };
                let upper = 1.2;
                let bound = paper_bound(lower, upper, rtol, atol);
                for (from, to) in [(lower, upper), (upper, lower)] {
                    let root = brent(
                        |x: f64| {
                            assert!((lower..=upper).contains(&x), "{x} is outside");
                            Ok::<f64, ()>((x - target).powi(order))
                        },
                        from,
                        to,
                        rtol,
                        atol,
                        bound,
                    )
                    .unwrap_or_else(|error| panic!("order {order}, {target}: {error}"));
                    let gap = (root - target).abs();
                    assert!(gap <= 2.0 * (rtol * root.abs() + atol), "{gap:e}");
                }
            }
        }
    }

    #[test]
    fn both_methods_find_the_same_root() -> Result<(), RootError<()>> {
        let f = |x: f64| Ok::<f64, ()>(x.cos() - x);
        let mut calls = 0;
        let quick = brent(
            |x| {
                calls += 1;
                f(x)
            },
            0.0,
            1.0,
            f64::EPSILON,
            f64::EPSILON,
            100,
        )?;
        let slow = bisect(f, 0.0, 1.0)?;
        assert!((quick - slow).abs() <= 4.0 * f64::EPSILON);
        assert!(calls <= 12, "{calls} evaluations, a bisection needs 53");
        Ok(())
    }

    #[test]
    fn a_flat_zero_is_a_root_and_a_jump_is_located() -> Result<(), RootError<()>> {
        let tolerance = 1e-14;
        let bound = paper_bound(0.0, 1.0, 0.0, tolerance);
        let plateau = |x: f64| {
            Ok::<f64, ()>(if x < 0.25 {
                -1.0
            } else if x > 0.75 {
                1.0
            } else {
                0.0
            })
        };
        let root = brent(plateau, 0.0, 1.0, 0.0, tolerance, bound)?;
        assert!((0.25..=0.75).contains(&root));

        let jump = |x: f64| Ok::<f64, ()>(if x < 0.3 { -1.0 } else { 1.0 });
        let at = brent(jump, 0.0, 1.0, 0.0, tolerance, bound)?;
        assert!((at - 0.3).abs() <= 2.0 * tolerance, "{at}");
        Ok(())
    }

    #[test]
    fn a_pole_that_is_hit_is_refused() {
        let pole = |x: f64| Ok::<f64, ()>(1.0 / (x - 0.5));
        assert_eq!(
            brent(pole, 0.0, 1.0, 1e-12, 1e-12, 40),
            Err(RootError::NonFinite { at: 0.5 })
        );
    }

    /// The pole of the tangent lies between two floating-point numbers.
    #[test]
    fn a_pole_that_is_missed_comes_back_with_a_large_value() -> Result<(), RootError<()>> {
        let (rtol, atol) = (1e-12, 1e-12);
        let bound = paper_bound(1.0, 2.0, rtol, atol);
        let at = brent(|x: f64| Ok::<f64, ()>(x.tan()), 1.0, 2.0, rtol, atol, bound)?;
        let reach = 2.0 * (rtol * at + atol);
        assert!((at - std::f64::consts::FRAC_PI_2).abs() <= reach, "{at}");
        assert!(at.tan().abs() >= 0.5 / reach, "{:e}", at.tan());
        Ok(())
    }

    #[test]
    fn brent_refuses_what_it_cannot_search() {
        let line = |x: f64| Ok::<f64, ()>(x - 0.3);
        let find = |lower, upper, rtol, atol, limit| brent(line, lower, upper, rtol, atol, limit);
        for (lower, upper) in [
            (0.0, 0.0),
            (f64::NAN, 1.0),
            (0.0, f64::INFINITY),
            (-f64::MAX, f64::MAX),
        ] {
            assert!(
                matches!(
                    find(lower, upper, 1e-12, 1e-12, 20),
                    Err(RootError::InvalidBracket { .. })
                ),
                "[{lower}, {upper}]"
            );
        }
        for (rtol, atol) in [
            (f64::NAN, 1e-12),
            (0.0, 0.0),
            (-1e-12, 1e-6),
            (0.0, f64::INFINITY),
        ] {
            assert!(
                matches!(
                    find(0.0, 1.0, rtol, atol, 20),
                    Err(RootError::InvalidTolerance { .. })
                ),
                "{rtol}, {atol}"
            );
        }
        assert!(matches!(
            find(0.5, 1.0, 1e-12, 1e-12, 20),
            Err(RootError::NotBracketed { .. })
        ));
        assert_eq!(
            find(1.0, 0.0, 1e-12, 1e-12, 2),
            Err(RootError::Limit {
                lower: 0.0,
                upper: 1.0
            })
        );
        assert_eq!(
            brent(|_: f64| Err::<f64, u8>(7), 0.0, 1.0, 1e-12, 1e-12, 20),
            Err(RootError::Evaluator(7))
        );
    }
}
