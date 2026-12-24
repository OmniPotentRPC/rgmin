//! How a session takes a proposed direction.

use std::cmp::Ordering;
use std::collections::VecDeque;

use eindir_core::DifferentiableObjective;
use ndarray::Array1;

use crate::control::Control;
use crate::manifold::{Manifold, ManifoldKind};
use crate::step::{apply_caps, cap_displacement_atom, clip_owned, finite, l2, max_atom_motion};

pub(crate) const ENERGY_RISE: f64 = 1.0e-8;
const WINDOW: usize = 5;
/// Shrink passes after the first retraction. Each must cut the overshoot.
const SHRINK_PASSES: usize = 8;
/// Halvings of the proposed step before the steepest-descent fallback.
pub(crate) const HALVINGS: usize = 10;
/// Length of the steepest-descent fallback relative to the gradient.
pub(crate) const FALLBACK_STEP: f64 = 0.1;

/// eOn `lbfgs_accept`. Default takes the clipped step (one oracle).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Accept {
    /// Take the maxmove-clipped step. One oracle at the new point.
    #[default]
    None,
    /// Refuse a rise versus the previous energy (up to 10 halvings).
    Energy,
    /// Grippo–Lampariello–Lucidi window of the last five accepted values.
    Nonmonotone,
    /// Take the clipped quasi-Newton step with no line search: one oracle
    /// at the new point, on every method. For a force that is not the
    /// gradient of the reported value (a projected NEB force), where an
    /// energy test says nothing.
    Step,
}

/// Retract the tangent `step` at `pos` on a curved kind, inside the cap.
///
/// The step is capped first. A retraction that moves farther than the cap
/// shrinks the step by cap over motion and retracts again. `None` when a
/// pass does not cut the overshoot, or when the box clip would move the
/// point off the set. Returns the point and the tangent step it took.
pub(crate) fn retract_within_cap<O>(
    obj: &O,
    pos: &Array1<f64>,
    step: &Array1<f64>,
    atom_maxmove: Option<f64>,
    maxmove: Option<f64>,
    manifold: &ManifoldKind,
) -> Option<(Array1<f64>, Array1<f64>)>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    retract_within_bounds(obj.bounds(), pos, step, atom_maxmove, maxmove, manifold)
}

/// [`retract_within_cap`] against the box itself.
pub(crate) fn retract_within_bounds(
    bounds: &eindir_core::Bounds<f64>,
    pos: &Array1<f64>,
    step: &Array1<f64>,
    atom_maxmove: Option<f64>,
    maxmove: Option<f64>,
    manifold: &ManifoldKind,
) -> Option<(Array1<f64>, Array1<f64>)> {
    // A cap binds only when it is positive and finite. `Some(c)` with
    // `c <= 0`, NaN, or infinity is no cap, matching `scale_step`: a
    // non-positive length must not reverse or refuse the step.
    let binds = |cap: f64| cap > 0.0 && cap.is_finite();
    let atom = atom_maxmove.filter(|cap| binds(*cap));
    let euclid = maxmove.filter(|cap| binds(*cap));
    let mut step = match (atom, euclid) {
        (Some(cap), _) => cap_displacement_atom(step, cap),
        (None, Some(cap)) => {
            let norm = l2(step);
            if norm > cap && norm > 0.0 {
                step * (cap / norm)
            } else {
                step.clone()
            }
        }
        (None, None) => step.clone(),
    };
    let cap = atom.or(euclid);
    let mut trial = manifold.retract(pos, &step);
    if let Some(cap) = cap {
        let mut excess = f64::INFINITY;
        let mut passes = 0;
        loop {
            let moved = if atom.is_some() {
                max_atom_motion(pos, &trial)
            } else {
                crate::vecops::nrm2_diff(trial.view(), pos.view())
            };
            if moved <= cap {
                break;
            }
            let over = moved - cap;
            if over.partial_cmp(&excess) != Some(Ordering::Less) || passes == SHRINK_PASSES {
                return None;
            }
            excess = over;
            passes += 1;
            step *= cap / moved;
            trial = manifold.retract(pos, &step);
        }
    }
    let inside = (trial.iter().zip(&bounds.low).zip(&bounds.high))
        .all(|((&t, &lo), &hi)| t.max(lo).min(hi) == t);
    if !inside {
        return None;
    }
    Some((trial, step))
}

/// The point `accept_step` evaluates for `dir * alpha`. A flat kind
/// retracts, caps the chord and clips. A curved kind takes the step onto
/// the tangent space at `pos` and uses [`retract_within_cap`], and `None`
/// refuses the trial before any oracle.
///
/// `prepared` is set for the nonlinear CG probe. That displacement is
/// already the tangent vector its Newton length was measured in, so the
/// trial applies [`Manifold::to_tangent`], the same map. [`Manifold::project`]
/// on the Poincare ball divides a tangent vector by the squared conformal
/// factor, and a product does the same on a Poincare factor. Applying it
/// again would shrink the step. The line search leaves `prepared` false
/// and still calls `project`, so an unset probe stays bit for bit.
fn trial_point<O>(
    obj: &O,
    pos: &Array1<f64>,
    dir: &Array1<f64>,
    alpha: f64,
    control: &Control,
    atom_maxmove: Option<f64>,
    manifold: &ManifoldKind,
    prepared: bool,
) -> Option<Array1<f64>>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let step = dir * alpha;
    if !manifold.is_flat() {
        let tangent = if prepared {
            manifold.to_tangent(pos, &step)
        } else {
            manifold.project(pos, &step)
        };
        return retract_within_cap(
            obj,
            pos,
            &tangent,
            atom_maxmove,
            control.maxmove_cap(),
            manifold,
        )
        .map(|(trial, _)| trial);
    }
    let mut trial = manifold.retract(pos, &step);
    let atom_cap = atom_maxmove.filter(|cap| *cap > 0.0 && cap.is_finite());
    apply_caps(pos, &mut trial, atom_cap, control.maxmove_cap());
    Some(clip_owned(obj.bounds(), trial))
}

pub(crate) fn push_energy(hist: &mut VecDeque<f64>, energy: f64) {
    hist.push_back(energy);
    while hist.len() > WINDOW {
        hist.pop_front();
    }
}

/// Outcome of the one trial of [`Accept::None`].
pub(crate) enum Trial {
    /// Point, value and gradient of the evaluated trial.
    Accepted(Array1<f64>, f64, Array1<f64>),
    /// A curved kind found no trial inside the box and the cap. No oracle
    /// call was made.
    OffManifold,
    /// The oracle returned a non-finite value or gradient at the trial.
    NonFinite,
}

/// Take `dir` once, as [`Accept::None`] does, and say why a trial failed.
pub(crate) fn single_trial<O>(
    obj: &O,
    pos: &Array1<f64>,
    dir: &Array1<f64>,
    control: &Control,
    e_hist: &mut VecDeque<f64>,
    atom_maxmove: Option<f64>,
    manifold: &ManifoldKind,
    prepared: bool,
) -> Trial
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let Some(trial) = trial_point(
        obj,
        pos,
        dir,
        1.0,
        control,
        atom_maxmove,
        manifold,
        prepared,
    ) else {
        return Trial::OffManifold;
    };
    let (ft, gt) = obj.value_and_gradient(trial.view());
    if !ft.is_finite() || gt.iter().any(|g| !g.is_finite()) {
        return Trial::NonFinite;
    }
    push_energy(e_hist, ft);
    Trial::Accepted(trial, ft, gt)
}

/// Whether a trial nearer to `pos` has a finite answer, after the one of
/// [`single_trial`] had none.
///
/// The step that trial took is halved, so every point asked about is
/// inside the cap and the box and on the set. The search ends at a step
/// that does not change `pos`, the shortest these coordinates can name.
pub(crate) fn shorter_trial_answers<O>(
    obj: &O,
    pos: &Array1<f64>,
    dir: &Array1<f64>,
    control: &Control,
    atom_maxmove: Option<f64>,
    manifold: &ManifoldKind,
) -> bool
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let trial = |step: &Array1<f64>, prepared: bool| {
        trial_point(
            obj,
            pos,
            step,
            1.0,
            control,
            atom_maxmove,
            manifold,
            prepared,
        )
    };
    let taken = if manifold.is_flat() {
        trial(dir, false).map(|point| point - pos)
    } else {
        let tangent = manifold.project(pos, dir);
        let cap = control.maxmove_cap();
        retract_within_cap(obj, pos, &tangent, atom_maxmove, cap, manifold).map(|(_, step)| step)
    };
    // Halving ends only on a finite step.
    let Some(mut step) = taken.filter(|step| step.iter().all(|v| v.is_finite())) else {
        return false;
    };
    loop {
        step *= 0.5;
        if pos + &step == *pos {
            return false;
        }
        // The step is tangent, as the trial that took it left it.
        if let Some(point) = trial(&step, true) {
            let (f, g) = obj.value_and_gradient(point.view());
            if finite(f, g.view()) {
                return true;
            }
        }
    }
}

/// The policy a session applies to each trial step, with the energy
/// history that the nonmonotone test reads and every accepted step extends.
pub(crate) struct Acceptance<'a> {
    pub(crate) control: &'a Control,
    pub(crate) accept: Accept,
    pub(crate) e_hist: &'a mut VecDeque<f64>,
    pub(crate) atom_maxmove: Option<f64>,
    pub(crate) manifold: &'a ManifoldKind,
}

/// Apply `dir` under `accept`. Each trial is one `value_and_gradient`.
///
/// The last flag is true when every evaluated trial was not finite.
/// The returned point is then the start.
pub(crate) fn accept_step<O>(
    obj: &O,
    pos: &Array1<f64>,
    value: f64,
    grad: &Array1<f64>,
    dir: &Array1<f64>,
    acceptance: Acceptance<'_>,
) -> (Array1<f64>, f64, Array1<f64>, bool, bool)
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let Acceptance {
        control,
        accept,
        e_hist,
        atom_maxmove,
        manifold,
    } = acceptance;
    let (point, f, g, moved, _, non_finite) = accept_step_with_fallback(
        obj,
        pos,
        value,
        grad,
        dir,
        control,
        accept,
        e_hist,
        atom_maxmove,
        manifold,
        true,
        false,
    );
    (point, f, g, moved, non_finite)
}

/// Accept a direction with an optional steepest-descent fallback.
/// A constrained direction must keep the fallback disabled because it
/// cannot inherit the proposed direction's feasible set.
///
/// `prepared` marks the CG probe displacement. Its trials use
/// [`Manifold::to_tangent`]. The steepest fallback is a gradient, so
/// that trial still uses [`Manifold::project`].
///
/// The returned fallback flag is true only when the accepted point is
/// the steepest fallback of length [`FALLBACK_STEP`], not a trial along
/// `dir`. The last flag is true when every evaluated trial was not
/// finite. A finite trial that fails the decrease test leaves it false:
/// the caller stays put without treating that as a missing value.
pub(crate) fn accept_step_with_fallback<O>(
    obj: &O,
    pos: &Array1<f64>,
    value: f64,
    grad: &Array1<f64>,
    dir: &Array1<f64>,
    control: &Control,
    accept: Accept,
    e_hist: &mut VecDeque<f64>,
    atom_maxmove: Option<f64>,
    manifold: &ManifoldKind,
    allow_gradient_fallback: bool,
    prepared: bool,
) -> (Array1<f64>, f64, Array1<f64>, bool, bool, bool)
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    match accept {
        Accept::None | Accept::Step => {
            match single_trial(
                obj,
                pos,
                dir,
                control,
                e_hist,
                atom_maxmove,
                manifold,
                prepared,
            ) {
                Trial::Accepted(trial, ft, gt) => (trial, ft, gt, true, false, false),
                // Off the set, nothing was evaluated. A non-finite answer
                // was evaluated and is the only trial this policy takes.
                Trial::OffManifold => (pos.clone(), value, grad.clone(), false, false, false),
                Trial::NonFinite => (pos.clone(), value, grad.clone(), false, false, true),
            }
        }
        Accept::Energy | Accept::Nonmonotone => {
            let mut ref_e = value;
            if accept == Accept::Nonmonotone
                && let Some(m) = e_hist.iter().copied().reduce(f64::max)
            {
                ref_e = m;
            }
            // The strict policy tolerates a 1e-8 absolute rise; ftol_rel
            // widens that to a slack relative to the reference energy.
            let rise = ENERGY_RISE.max(control.ftol_slack(ref_e));
            let mut alpha = 1.0;
            let mut saw_finite = false;
            let mut saw_non_finite = false;
            for _ in 0..HALVINGS {
                if let Some(trial) = trial_point(
                    obj,
                    pos,
                    dir,
                    alpha,
                    control,
                    atom_maxmove,
                    manifold,
                    prepared,
                ) {
                    let (ft, gt) = obj.value_and_gradient(trial.view());
                    if finite(ft, gt.view()) && ft - ref_e <= rise {
                        push_energy(e_hist, ft);
                        return (trial, ft, gt, true, false, false);
                    }
                    if finite(ft, gt.view()) {
                        saw_finite = true;
                    } else {
                        saw_non_finite = true;
                    }
                }
                alpha *= 0.5;
            }
            // A gradient fallback need not satisfy a constrained model's
            // trust radius or linear equalities.
            let every_trial_missing = saw_non_finite && !saw_finite;
            if !allow_gradient_fallback {
                return (
                    pos.clone(),
                    value,
                    grad.clone(),
                    false,
                    false,
                    every_trial_missing,
                );
            }
            // The fallback faces the same test it exists to satisfy. It
            // was returned as moved unconditionally, so after refusing ten
            // scaled steps the policy could accept an uphill steepest step
            // it never measured -- a silent exception to the rule the
            // caller chose. A fallback that also fails reports unmoved,
            // and the caller's stall machinery owns what happens next.
            let sd = grad.mapv(|g| -g);
            let Some(trial) = trial_point(
                obj,
                pos,
                &sd,
                FALLBACK_STEP,
                control,
                atom_maxmove,
                manifold,
                false,
            ) else {
                return (
                    pos.clone(),
                    value,
                    grad.clone(),
                    false,
                    false,
                    every_trial_missing,
                );
            };
            let (ft, gt) = obj.value_and_gradient(trial.view());
            if finite(ft, gt.view()) && ft - ref_e <= rise {
                push_energy(e_hist, ft);
                return (trial, ft, gt, true, true, false);
            }
            let fallback_finite = finite(ft, gt.view());
            (
                pos.clone(),
                value,
                grad.clone(),
                false,
                false,
                saw_non_finite && !saw_finite && !fallback_finite,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eindir_core::{Bounds, DifferentiableObjective, Gradient, Objective};
    use ndarray::{ArrayView1, array};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountQuad {
        evals: AtomicUsize,
    }

    impl Objective<f64> for CountQuad {
        fn dim(&self) -> usize {
            1
        }
        fn bounds(&self) -> &Bounds<f64> {
            use std::sync::OnceLock;
            static B: OnceLock<Bounds<f64>> = OnceLock::new();
            B.get_or_init(|| Bounds::new(array![-1e6], array![1e6], 0.0))
        }
        fn eval(&self, x: ArrayView1<f64>) -> f64 {
            self.evals.fetch_add(1, Ordering::Relaxed);
            x[0] * x[0]
        }
    }
    impl Gradient<f64> for CountQuad {
        fn dim(&self) -> usize {
            1
        }
        fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
            array![2.0 * x[0]]
        }
    }
    impl DifferentiableObjective<f64> for CountQuad {
        fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
            (self.eval(x), self.grad(x))
        }
    }

    fn ctrl() -> Control {
        Control {
            maxiter: 1,
            gtol: 1e-12,
            istep: 1.0,
            maxmove: None,
            ..Default::default()
        }
    }

    #[test]
    fn accept_none_is_one_oracle() {
        let obj = CountQuad {
            evals: AtomicUsize::new(0),
        };
        let pos = array![1.0];
        let dir = array![1.0];
        let g = array![2.0];
        let mut hist = VecDeque::new();
        let (x, f, _, moved, non_finite) = accept_step(
            &obj,
            &pos,
            1.0,
            &g,
            &dir,
            Acceptance {
                control: &ctrl(),
                accept: Accept::None,
                e_hist: &mut hist,
                atom_maxmove: None,
                manifold: &ManifoldKind::Euclidean,
            },
        );
        assert!(moved);
        assert!(!non_finite);
        assert!((x[0] - 2.0).abs() < 1e-15);
        assert!((f - 4.0).abs() < 1e-15);
        assert_eq!(obj.evals.load(Ordering::Relaxed), 1);
    }

    struct NanQuad;

    impl Objective<f64> for NanQuad {
        fn dim(&self) -> usize {
            1
        }
        fn bounds(&self) -> &Bounds<f64> {
            use std::sync::OnceLock;
            static B: OnceLock<Bounds<f64>> = OnceLock::new();
            B.get_or_init(|| Bounds::new(array![-1e6], array![1e6], 0.0))
        }
        fn eval(&self, _x: ArrayView1<f64>) -> f64 {
            f64::INFINITY
        }
    }
    impl Gradient<f64> for NanQuad {
        fn dim(&self) -> usize {
            1
        }
        fn grad(&self, _x: ArrayView1<f64>) -> Array1<f64> {
            array![f64::NAN]
        }
    }
    impl DifferentiableObjective<f64> for NanQuad {
        fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
            (self.eval(x), self.grad(x))
        }
    }

    #[test]
    fn accept_none_refuses_a_non_finite_oracle() {
        let pos = array![1.0];
        let dir = array![1.0];
        let g = array![2.0];
        let mut hist = VecDeque::new();
        let (x, f, _, moved, non_finite) = accept_step(
            &NanQuad,
            &pos,
            1.0,
            &g,
            &dir,
            Acceptance {
                control: &ctrl(),
                accept: Accept::None,
                e_hist: &mut hist,
                atom_maxmove: None,
                manifold: &ManifoldKind::Euclidean,
            },
        );
        assert!(!moved);
        assert!(non_finite);
        assert!((x[0] - 1.0).abs() < 1e-15);
        assert!((f - 1.0).abs() < 1e-15);
    }

    #[test]
    fn accept_energy_uphill_does_not_take_ten_steepest_retries() {
        let obj = CountQuad {
            evals: AtomicUsize::new(0),
        };
        let pos = array![1.0];
        let dir = array![1.0];
        let g = array![2.0];
        let mut hist = VecDeque::new();
        let _ = accept_step(
            &obj,
            &pos,
            1.0,
            &g,
            &dir,
            Acceptance {
                control: &ctrl(),
                accept: Accept::Energy,
                e_hist: &mut hist,
                atom_maxmove: None,
                manifold: &ManifoldKind::Euclidean,
            },
        );
        // 10 rejected halvings + one short steepest fallback.
        assert_eq!(obj.evals.load(Ordering::Relaxed), 11);
    }

    #[test]
    fn ftol_rel_admits_a_rise_inside_the_slack() {
        // From x = 1 (f = 1) the unit step lands on x = 2 (f = 4), a rise
        // of 3. A slack of 2 * (|1| + 1) = 4 covers it at the first trial.
        let obj = CountQuad {
            evals: AtomicUsize::new(0),
        };
        let pos = array![1.0];
        let dir = array![1.0];
        let g = array![2.0];
        let mut hist = VecDeque::new();
        let mut c = ctrl();
        c.ftol_rel = Some(2.0);
        let (x, f, _, moved, non_finite) = accept_step(
            &obj,
            &pos,
            1.0,
            &g,
            &dir,
            Acceptance {
                control: &c,
                accept: Accept::Energy,
                e_hist: &mut hist,
                atom_maxmove: None,
                manifold: &ManifoldKind::Euclidean,
            },
        );
        assert!(moved);
        assert!(!non_finite);
        assert!((x[0] - 2.0).abs() < 1e-15);
        assert!((f - 4.0).abs() < 1e-15);
        assert_eq!(obj.evals.load(Ordering::Relaxed), 1);
        // A slack of 1 * (|1| + 1) = 2 refuses the rise of 3 and halves:
        // x = 1.5 gives f = 2.25, a rise of 1.25, inside the slack.
        let obj = CountQuad {
            evals: AtomicUsize::new(0),
        };
        c.ftol_rel = Some(1.0);
        let (x, _, _, moved, _) = accept_step(
            &obj,
            &pos,
            1.0,
            &g,
            &dir,
            Acceptance {
                control: &c,
                accept: Accept::Energy,
                e_hist: &mut hist,
                atom_maxmove: None,
                manifold: &ManifoldKind::Euclidean,
            },
        );
        assert!(moved);
        assert!((x[0] - 1.5).abs() < 1e-15, "x {}", x[0]);
        assert_eq!(obj.evals.load(Ordering::Relaxed), 2);
    }

    /// A linear objective inside an explicit box.
    struct Boxed {
        bounds: Bounds<f64>,
        evals: AtomicUsize,
    }

    impl Boxed {
        fn new(lo: Array1<f64>, hi: Array1<f64>) -> Self {
            Self {
                bounds: Bounds::new(lo, hi, 0.0),
                evals: AtomicUsize::new(0),
            }
        }
    }

    impl Objective<f64> for Boxed {
        fn dim(&self) -> usize {
            self.bounds.dims
        }
        fn bounds(&self) -> &Bounds<f64> {
            &self.bounds
        }
        fn eval(&self, x: ArrayView1<f64>) -> f64 {
            self.evals.fetch_add(1, Ordering::Relaxed);
            x.sum()
        }
    }
    impl Gradient<f64> for Boxed {
        fn dim(&self) -> usize {
            self.bounds.dims
        }
        fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
            Array1::ones(x.len())
        }
    }
    impl DifferentiableObjective<f64> for Boxed {
        fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
            (self.eval(x), self.grad(x))
        }
    }

    #[test]
    fn flat_kinds_keep_retract_then_cap_then_clip() {
        let kinds = [
            (ManifoldKind::Euclidean, 6),
            (ManifoldKind::RigidQuotient, 6),
            (ManifoldKind::MwRigid, 6),
            (ManifoldKind::Symmetric, 4),
            (ManifoldKind::SkewSymmetric, 4),
            (ManifoldKind::euclidean_complex(2), 4),
            (ManifoldKind::centered_matrix(2, 2, false), 4),
            (ManifoldKind::constant(4), 4),
        ];
        for (kind, n) in kinds {
            assert!(kind.is_flat(), "{kind:?}");
            let wave = |k: usize, f: f64| Array1::from_shape_fn(n, |i| ((i + k) as f64 * f).sin());
            let obj = Boxed::new(Array1::from_elem(n, -0.6), Array1::from_elem(n, 0.6));
            for k in 0..5 {
                let pos = wave(k, 0.7) * 0.5;
                let dir = wave(k, 1.3);
                for (atom, maxmove) in [(None, None), (None, Some(0.05)), (Some(0.05), None)] {
                    let control = Control { maxmove, ..ctrl() };
                    let step = &dir * 0.5;
                    let mut expect = kind.retract(&pos, &step);
                    apply_caps(&pos, &mut expect, atom, maxmove);
                    let expect = obj.bounds().clip(expect.view());
                    let got =
                        trial_point(&obj, &pos, &dir, 0.5, &control, atom, &kind, false).unwrap();
                    assert_eq!(got, expect, "{kind:?} k={k} atom={atom:?} cap={maxmove:?}");
                }
            }
        }
    }

    #[test]
    fn a_box_that_cuts_the_sphere_refuses_the_trial_unevaluated() {
        let obj = Boxed::new(array![-2.0, -0.01, -2.0], array![2.0, 2.0, 2.0]);
        let pos = array![1.0, 0.0, 0.0];
        let dir = array![0.0, -0.05, 0.0];
        assert!(
            trial_point(
                &obj,
                &pos,
                &dir,
                1.0,
                &ctrl(),
                None,
                &ManifoldKind::Sphere,
                false
            )
            .is_none()
        );
        let mut hist = VecDeque::new();
        let (x, _, _, moved, _) = accept_step(
            &obj,
            &pos,
            1.0,
            &array![1.0, 1.0, 1.0],
            &dir,
            Acceptance {
                control: &ctrl(),
                accept: Accept::None,
                e_hist: &mut hist,
                atom_maxmove: None,
                manifold: &ManifoldKind::Sphere,
            },
        );
        assert!(!moved);
        assert_eq!(x, pos);
        assert_eq!(obj.evals.load(Ordering::Relaxed), 0);
    }
}
