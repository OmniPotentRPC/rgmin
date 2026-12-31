//! Persistent solver session. One [`Solver::step`] is one outer iteration.

mod chart;
mod constrained;
#[cfg(test)]
mod defects;
pub(crate) mod drive;
pub(crate) mod field;

use crate::vecops::Dot2;
use std::collections::VecDeque;
use std::sync::Arc;

use eindir_core::{DifferentiableObjective, Objective};
use ndarray::{Array1, Array2, ArrayView1};
use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::accept::{
    Accept, Acceptance, Trial, accept_step, accept_step_with_fallback, retract_within_cap,
    shorter_trial_answers, single_trial,
};
use crate::adam::{adam_direction, scale_to_unit_atom};
use crate::bb::bb_direction;
use crate::control::{Control, StopNorm};
use crate::diis::{DiisState, gdiis_point};
use crate::error::{Error, Result};
use crate::fire::{
    Fire2Extras, FireConfig, FireKind, FireMix, FirePreparation, FirePreset, FireState, FireTrace,
    FireVariant, fire_abc_clipped, fire_after_v1_metric, fire_clip_components,
    fire_displacement_into, fire_displacement_metric, fire_move_clipped, fire_prepare_v2,
    fire_rescale_velocity, fire2_displacement_metric, guenole2020,
};
use crate::gpmin::{GpMin, GpMinConfig};
use crate::gromacs::{
    GROMACS_LBFGS_LINESEARCH_MAXITER, GROMACS_LBFGS_MINSTEP_CHARACTERISTIC, GROMACS_LBFGS_REAL_EPS,
    GROMACS_LBFGS_STEP_REDUCTION, GromacsCg, GromacsCgConfig, GromacsLbfgs, GromacsLbfgsConfig,
    GromacsSteep, GromacsSteepConfig,
};
use crate::holonomic::DistanceConstraints;
use crate::hvp::{
    FiniteDifference, HessianVector, HostAction, HostOracle, NewtonCgRequest, StepAction,
    StepOracle, TryHessianVector, newton_cg_step, sym_eig_jacobi,
};
use crate::lbfgs::{GradNorm, Lbfgs, LbfgsStep};
use crate::level_set::{LevelSetConstraint, project_tangent, retract_to_level_set_fallible};
use crate::lindh::LindhSpec;
use crate::linesearch::{LineSearch, LineSearchOptions};
use crate::lowest_mode::ApplyHessian;
use crate::manifold::{Manifold, ManifoldKind};
use crate::method::Method;
use crate::newton::{HessianObjective, NewtonKind, rfo_direction, shifted_newton};
use crate::nlcg::{Conjugacy, ConjugacyContext, Restart};
use crate::precon::{
    ExpParams, FfParams, FfTerms, Ghost, LindhParams, Neighbours, PreconSpec, Slot,
};
use crate::pso::{Particle, RNG_SEED, random_velocity, update_swarm};
use crate::qn::{
    bfgs_accepts_pair, bfgs_inverse_update, sr_trust_direction, sr_trust_limits,
    sr1_hessian_update, sr2_hessian_update,
};
use crate::qn_step::QnStep;
use crate::quickmin::{
    QuickMinOptions, QuickMinSession, QuickMinState, quickmin_rescale_velocity,
    quickmin_session_step,
};
use crate::report::{Report, Status, StopReason};
use crate::rigid::{RigidMode, RigidRequest, RigidWorkspace, project_out_rigid};
use crate::stationary::{PathSettings, SolverIdentity, StationaryError, StationaryPoint};
use crate::step::{
    Taken, apply_caps, cap_alpha, cap_displacement_atom, clip_owned, l2, max_atom_displacement,
    nlcg_opening_alpha, qn_istep, scale_displacement_to_atom_cap, take_step_with_options,
};
use crate::stop::{Counted, StopRules, bounded_step_moved};
use crate::trust::{
    accept_ratio, burdakov_radius, dogleg_direction, predicted_reduction, reduction_ratio,
    update_radius,
};

/// The session's line search until [`Solver::set_linesearch`]: strong
/// Wolfe with `c1 = 1e-4`, `c2 = 0.9`. On the atomistic benchmark it
/// takes the quasi-Newton unit step at about 1.1 oracle calls per
/// iteration where Brent's exact search spends about 25.
const SESSION_LINESEARCH: LineSearch = LineSearch::Wolfe {
    c1: 1e-4,
    c2: 0.9,
    maxiter: 20,
};

/// Default strong-Wolfe line search for [`Method::GromacsCg`], using the
/// Nocedal-Wright conjugate-gradient curvature parameter `c2 = 0.1` so
/// cubic interpolation zooms close to the 1D directional stationary point
/// before computing the Polak-Ribiere multiplier.
///
/// This pairs the GROMACS-style `do_cg` direction update (`nstcgsteep`,
/// `|beta| <= 5`, steepest-descent fallback) with `rgmin`'s strong-Wolfe
/// line search rather than GROMACS's golden-section/cubic-secant line
/// search.
const GROMACS_CG_LINESEARCH: LineSearch = LineSearch::Wolfe {
    c1: crate::gromacs::GROMACS_CG_WOLFE_C1,
    c2: crate::gromacs::GROMACS_CG_WOLFE_C2,
    maxiter: crate::gromacs::GROMACS_CG_WOLFE_MAXITER,
};

/// Index of the smallest value, or `None` when one is not finite.
fn lowest(values: impl Iterator<Item = f64>) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for (i, value) in values.enumerate() {
        if !value.is_finite() {
            return None;
        }
        if best.is_none_or(|(_, least)| value < least) {
            best = Some((i, value));
        }
    }
    best.map(|(i, _)| i)
}

/// Whether a factorization shows that no eigenvalue of `h` is below `-tol`.
/// `false` says nothing about them.
///
/// It takes the inertia of `h` with half of `tol` added to the diagonal. The
/// other half covers the backward error of the factorization.
fn no_eigenvalue_below(h: &Array2<f64>, tol: f64) -> bool {
    let n = h.nrows();
    let mut shifted: Vec<f64> = h
        .indexed_iter()
        .map(|((i, j), &v)| 0.5 * v + 0.5 * h[(j, i)])
        .collect();
    for i in 0..n {
        shifted[i * n + i] += 0.5 * tol;
    }
    crate::ldl_inertia_with_backward_bound(&shifted, n)
        .is_ok_and(|found| found.positive == n && found.backward_error < 0.5 * tol)
}

fn validate_fire_config(config: &FireConfig) -> Result<()> {
    // A negative C `int` widened to `size_t` lands above `isize::MAX`. It
    // would read as a delay no run reaches, so refuse it instead.
    if isize::try_from(config.n_min).is_err() {
        return Err(Error::InvalidControl {
            what: "fire config n_min must not exceed the largest signed size",
        });
    }
    if !config.dt.is_finite() || config.dt <= 0.0 {
        return Err(Error::InvalidControl {
            what: "fire config dt must be finite and positive",
        });
    }
    if !config.dt_max.is_finite() || config.dt_max <= 0.0 {
        return Err(Error::InvalidControl {
            what: "fire config dt_max must be finite and positive",
        });
    }
    if config.dt > config.dt_max {
        return Err(Error::InvalidControl {
            what: "fire config dt must not exceed dt_max",
        });
    }
    if let Some(floor) = config.dt_min
        && !(floor.is_finite() && floor > 0.0 && floor <= config.dt)
    {
        return Err(Error::InvalidControl {
            what: "fire config dt_min must be finite, positive and at most dt",
        });
    }
    if !config.f_inc.is_finite() || config.f_inc <= 1.0 {
        return Err(Error::InvalidControl {
            what: "fire config f_inc must be finite and > 1",
        });
    }
    // Ordered comparisons are false for NaN, and infinities sit outside
    // (0, 1), so this rejects non-finite values as well as the closed
    // endpoints. `x <= 0 || x >= 1` would accept NaN.
    if !(0.0 < config.f_dec && config.f_dec < 1.0) {
        return Err(Error::InvalidControl {
            what: "fire config f_dec must be finite and in (0, 1)",
        });
    }
    // [0, 1). Zero is LAMMPS min_modify alpha0 0. The mix multiplies by
    // alpha, and a reset writes alpha_start back, so zero does not grow.
    // `alpha < 0.0 || alpha >= 1.0` would accept NaN.
    if !(0.0..1.0).contains(&config.alpha) {
        return Err(Error::InvalidControl {
            what: "fire config alpha must be finite and in [0, 1)",
        });
    }
    if !(0.0 < config.f_alpha && config.f_alpha < 1.0) {
        return Err(Error::InvalidControl {
            what: "fire config f_alpha must be finite and in (0, 1)",
        });
    }
    Ok(())
}

#[derive(Clone)]
struct GromacsLbfgsPoint {
    alpha: f64,
    value: f64,
    gradient: Array1<f64>,
    force: Array1<f64>,
    derivative: f64,
    coords: Array1<f64>,
}

/// Why a capped trial did not move.
enum CappedMiss {
    /// The quasi-Newton trial was non-finite. Try the force once.
    Retry,
    /// Stop and restore the pairs.
    Stop(Error),
    /// The level-set tangent of the capped step is zero. Keep the pairs
    /// and the current point; it is already on the set.
    LevelStay,
}

/// Smallest initial trust radius. The constrained stepper reads this.
const RADIUS_START: f64 = 1e-8;
/// Largest trust-radius growth, in units of the current radius, with no `maxmove`.
const RADIUS_GROWTH: f64 = 8.0;
/// Saddle-escape kicks from one stationary point.
const SADDLE_KICKS: u8 = 4;

/// `P^{-1} v` when a geometry metric is installed, otherwise `v`.
///
/// A failed solve is an error. Substituting `v` would mix `P^{-1} g` and
/// `g` inside one CG recurrence or one FIRE mix.
fn metric_vector(precon: &Option<Slot>, v: &Array1<f64>) -> Result<Array1<f64>> {
    match precon {
        None => Ok(v.clone()),
        Some(state) => {
            let p = state.metric().ok_or(Error::Precon {
                what: "metric is not assembled",
            })?;
            p.solve(v.view()).ok_or(Error::Precon {
                what: "linear solve failed",
            })
        }
    }
}

/// [`metric_vector`], then zero every frozen coordinate.
///
/// A preconditioner spreads a force on a free coordinate into a frozen
/// one. The frozen slot is not a degree of freedom, so the direction
/// that CG, FIRE and the ODE step follow is zero there.
fn preconditioned(
    precon: &Option<Slot>,
    frozen: Option<&[u8]>,
    v: &Array1<f64>,
) -> Result<Array1<f64>> {
    let mut z = metric_vector(precon, v)?;
    if let Some(mask) = crate::frozen::FrozenMask::new(frozen, z.len()) {
        mask.clear(&mut z);
    }
    Ok(z)
}

/// rgmin FIRE displacement.
///
/// With `metric_kick`, FIRE 2.0 and a geometry metric kick and mix along
/// `steepest` (`P^{-1} F`). Otherwise the kick and the mix use the raw
/// force, which is the default. FIRE 1.0 keeps the raw kick either way.
/// With no metric the raw integrator is unchanged.
fn fire_default_displacement(
    state: &mut FireState,
    precon: &Option<Slot>,
    raw: &Array1<f64>,
    steepest: &Array1<f64>,
    metric_kick: bool,
) -> Array1<f64> {
    if metric_kick && precon.is_some() && matches!(state.kind, FireKind::V2) {
        fire_displacement_metric(state, raw, steepest, |vel| {
            fire_mix(precon, vel, raw, steepest)
        })
    } else {
        let mut dx = Array1::zeros(state.vel.len());
        fire_displacement_into(state, raw, &mut dx);
        dx
    }
}

/// Remove rigid motion at the anchor stored on `ws`.
#[allow(clippy::too_many_arguments)]
fn eckart(
    ws: &mut RigidWorkspace,
    mode: RigidMode,
    masses: Option<&[f64]>,
    frozen: Option<&[u8]>,
    weighted: bool,
    metric: bool,
    pbc: [bool; 3],
    broken_translation: [bool; 3],
    broken_rotation: [bool; 3],
    v: &mut Array1<f64>,
) {
    if mode == RigidMode::Off {
        return;
    }
    let Some(vs) = v.as_slice_mut() else {
        return;
    };
    // A refused mass table leaves `v` unchanged. Unit mass is not a fallback.
    let _ = ws.project_at_anchor(
        vs,
        masses,
        frozen,
        weighted,
        metric,
        mode,
        pbc,
        broken_translation,
        broken_rotation,
    );
}

/// What a first-order step removes from its force, the metric image of
/// the force and its velocity: the rigid motion at the stored anchor.
struct RigidRemoval<'a> {
    mode: RigidMode,
    masses: Option<&'a [f64]>,
    frozen: Option<&'a [u8]>,
    weighted: bool,
    force_metric: bool,
    velocity_metric: bool,
    pbc: [bool; 3],
    broken_translation: [bool; 3],
    broken_rotation: [bool; 3],
}

impl RigidRemoval<'_> {
    fn project(&self, ws: &mut RigidWorkspace, metric: bool, v: &mut Array1<f64>) {
        eckart(
            ws,
            self.mode,
            self.masses,
            self.frozen,
            self.weighted,
            metric,
            self.pbc,
            self.broken_translation,
            self.broken_rotation,
            v,
        );
    }

    /// `v` is a force, or its image under the preconditioner.
    fn force(&self, ws: &mut RigidWorkspace, v: &mut Array1<f64>) {
        self.project(ws, self.force_metric, v);
    }

    /// `v` is a velocity.
    fn velocity(&self, ws: &mut RigidWorkspace, v: &mut Array1<f64>) {
        self.project(ws, self.velocity_metric, v);
    }
}

/// Puts a taken [`RigidWorkspace`] back if a stepper returns early.
struct WsHold<'a> {
    slot: &'a mut RigidWorkspace,
    ws: RigidWorkspace,
}

impl<'a> WsHold<'a> {
    fn take(slot: &'a mut RigidWorkspace) -> Self {
        let mut hold = WsHold {
            slot,
            ws: RigidWorkspace::new(),
        };
        std::mem::swap(hold.slot, &mut hold.ws);
        hold
    }
}

impl Drop for WsHold<'_> {
    fn drop(&mut self) {
        std::mem::swap(self.slot, &mut self.ws);
    }
}

/// Steepest direction in the metric, `-z`, with the `Accept::Step` scale.
fn nlcg_steepest(z: &Array1<f64>, accept: Accept, istep: f64) -> Array1<f64> {
    if accept == Accept::Step {
        z.mapv(|v| -v * istep)
    } else {
        z.mapv(|v| -v)
    }
}

/// True when `dir` is a strict descent direction for `grad`.
///
/// A flat kind uses the ambient product. A curved kind uses
/// [`Manifold::inner`] at `x`, which is the directional derivative when
/// `grad` is the Riemannian gradient.
fn metric_downhill(
    manifold: &ManifoldKind,
    x: &Array1<f64>,
    grad: &Array1<f64>,
    dir: &Array1<f64>,
) -> bool {
    let slope = if manifold.is_flat() {
        crate::vecops::dot(grad.view(), dir.view())
    } else {
        manifold.inner(x, grad, dir)
    };
    slope.partial_cmp(&0.0) == Some(std::cmp::Ordering::Less)
}

/// Replace `dir` with its tangent projection on a curved kind.
///
/// [`Manifold::to_tangent`] is that projection. On the Poincare ball it is
/// the identity: [`Manifold::project`] there rescales a Euclidean gradient
/// and is not the projection of a search direction. A flat kind is left
/// unchanged, so the Euclidean probe keeps the stored direction.
fn project_search_direction(manifold: &ManifoldKind, x: &Array1<f64>, dir: &mut Array1<f64>) {
    if !manifold.is_flat() {
        *dir = manifold.to_tangent(x, dir);
    }
}

/// Derivative of `t -> retract(x, t * unit)` at `t`, as a tangent vector.
///
/// Two Richardson steps on a central difference.
/// `unit` has length 1 in the manifold metric, and the retraction parameter
/// is that metric length, so the width stays between `1e-4` and `1e-2`
/// times [`Manifold::norm`] of `unit`.
/// An embedding length such as `1e-4 * ||point||_2` leaves the linear
/// regime when the point is far from the origin.
/// The width is at least `1e-4` metric lengths, so a probe of `1e-6` does
/// not lose the slope to cancellation, and the `h^2` and `h^4` terms
/// cancel.
///
/// Retract applies the sheet map from the
/// [hyperboloid module docs](crate::manifold::hyperbolic).
/// The velocity is the derivative of the exponential image,
/// `n sinh(n t) x + cosh(n t) u`, with `n` the metric norm of `u`.
/// The probe reads the gradient on that image, so the slope and the
/// velocity share one parameter.
///
/// This is the transport of `unit` along the retraction: the metric product
/// of the probe gradient with it is the slope of the pulled-back cost.
fn retraction_velocity(
    manifold: &ManifoldKind,
    x: &Array1<f64>,
    unit: &Array1<f64>,
    point: &Array1<f64>,
    t: f64,
) -> Array1<f64> {
    if let ManifoldKind::Hyperbolic = manifold {
        let n_u = manifold.norm(x, unit).max(1e-16);
        let s = t * n_u;
        // `d/dt (cosh(n t) x + (sinh(n t) / n) u)` is already Minkowski-
        // orthogonal to `point`; re-projecting via `to_tangent(point, &vel)`
        // amplifies `O(e^{2 rho} eps)` rounding in `<point, vel>_L` by
        // `point` into `O(e^{3 rho} eps)` velocity noise at large radius.
        return x * (n_u * s.sinh()) + unit * s.cosh();
    }
    let at = |s: f64| manifold.retract(x, &(unit * s));
    let diff = |eps: f64| (&at(t + eps) - &at(t - eps)) / (2.0 * eps);
    let metric = manifold.norm(x, unit).max(1e-16);
    let eps = (t.abs() * 0.25).clamp(1e-4 * metric, 1e-2 * metric);
    let coarse = diff(eps);
    let mid = diff(eps * 0.5);
    let fine = diff(eps * 0.25);
    let cancel = |wide: &Array1<f64>, narrow: &Array1<f64>, factor: f64| {
        (narrow * factor - wide) / (factor - 1.0)
    };
    let once_coarse = cancel(&coarse, &mid, 4.0);
    let once_fine = cancel(&mid, &fine, 4.0);
    let velocity = cancel(&once_coarse, &once_fine, 16.0);
    manifold.to_tangent(point, &velocity)
}

/// Exponential image of `t * unit` on the hyperboloid.
///
/// The function returns the unscaled image
/// `x * cosh(s) + unit * (sinh(s) / n)` and does not sheet-map it.
/// Retract applies the sheet map from the
/// [hyperboloid module docs](crate::manifold::hyperbolic).
/// The secant reads the unscaled image, so the gradient and the velocity
/// belong to the same parameter.
fn hyperbolic_exponential(x: &Array1<f64>, unit: &Array1<f64>, t: f64) -> Option<Array1<f64>> {
    if x.len() != unit.len() || x.len() < 2 || !t.is_finite() {
        return None;
    }
    let n_u = ManifoldKind::Hyperbolic.norm(x, unit);
    if !(n_u > 0.0 && n_u.is_finite()) {
        return None;
    }
    let s = t * n_u;
    Some(x * s.cosh() + unit * (s.sinh() / n_u))
}

/// One-dimensional Newton step along `dir`.
///
/// One gradient at `probe` along the unit search direction gives the
/// directional curvature. On a flat kind the unit direction is
/// Euclidean and both slopes are ambient products, including a box
/// clip of the probe. On a curved kind the direction and the probe are
/// projected onto the tangent space, the unit direction has length 1 in
/// [`Manifold::inner`], and both slopes are that product. The slope at
/// the current point pairs the Riemannian gradient with the unit
/// direction. The probe slope pairs the probe's Riemannian gradient
/// with the retraction velocity. Sphere and Stiefel use the induced
/// Euclidean metric. SPD uses `tr(X^{-1} U X^{-1} V)`, the hyperboloid
/// the Minkowski product, the Poincare ball `lambda^2 u.v`, and the
/// doubly stochastic and symmetric multinomials `sum u_i v_i / x_i`.
/// The step length is `slope / curvature` when that curvature is
/// positive and finite, and `fallback` otherwise. A fallback that is
/// not positive and finite uses the norm of the direction.
/// Sheppard, Terrell, and Henkelman, J. Chem. Phys. 128, 134106 (2008),
/// <https://doi.org/10.1063/1.2841941>.
/// [`crate::minimize_eon_cg`] takes this probe inside
/// `ConjugateGradients::single_step`. Caps on the returned displacement
/// are applied by the caller, including when the curvature is positive.
fn cg_secant_step<O>(
    obj: &O,
    x: &Array1<f64>,
    grad: &Array1<f64>,
    ambient_x: Option<&Array1<f64>>,
    dir: &Array1<f64>,
    probe: f64,
    fallback: f64,
    manifold: &ManifoldKind,
) -> Array1<f64>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    if manifold.is_flat() {
        cg_secant_step_flat(obj, x, grad, dir, probe, fallback, manifold)
    } else {
        cg_secant_step_curved(obj, x, grad, ambient_x, dir, probe, fallback, manifold)
    }
}

/// Euclidean secant. Ambient products with the Euclidean unit direction,
/// so a flat probe stays bit for bit with the previous formula, box clip
/// included.
fn cg_secant_step_flat<O>(
    obj: &O,
    x: &Array1<f64>,
    grad: &Array1<f64>,
    dir: &Array1<f64>,
    probe: f64,
    fallback: f64,
    manifold: &ManifoldKind,
) -> Array1<f64>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let norm = l2(dir);
    if !(norm > 0.0 && norm.is_finite()) {
        return dir.clone();
    }
    let unit = dir / norm;
    let slope = -crate::vecops::dot(grad.view(), unit.view());
    let mut length = if fallback.is_finite() && fallback > 0.0 {
        fallback
    } else {
        norm
    };
    let probe_step = &unit * probe;
    let point = clip_owned(obj.bounds(), x + &probe_step);
    let along = crate::vecops::dot((&point - x).view(), unit.view());
    if along > 0.0 && along.is_finite() && slope.is_finite() && slope > 0.0 {
        let (_, ambient) = obj.value_and_gradient(point.view());
        if ambient.iter().all(|g| g.is_finite()) {
            let probed = manifold.egrad2rgrad(&point, &ambient);
            if probed.iter().all(|g| g.is_finite()) {
                let curvature = (slope + crate::vecops::dot(probed.view(), unit.view())) / along;
                let newton = slope / curvature;
                if curvature > 0.0 && curvature.is_finite() && newton.is_finite() && newton > 0.0 {
                    length = newton;
                }
            }
        }
    }
    length * unit
}

/// Metric secant. `grad` is already the Riemannian gradient.
fn cg_secant_step_curved<O>(
    obj: &O,
    x: &Array1<f64>,
    grad: &Array1<f64>,
    ambient_x: Option<&Array1<f64>>,
    dir: &Array1<f64>,
    probe: f64,
    fallback: f64,
    manifold: &ManifoldKind,
) -> Array1<f64>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let tangent = manifold.to_tangent(x, dir);
    let norm = manifold.norm(x, &tangent);
    if !(norm > 0.0 && norm.is_finite()) {
        return tangent;
    }
    let unit = &tangent / norm;
    let mut length = if fallback.is_finite() && fallback > 0.0 {
        fallback
    } else {
        norm
    };
    let probe_step = manifold.to_tangent(x, &(&unit * probe));
    let Some((retracted, _)) = retract_within_cap(obj, x, &probe_step, None, None, manifold) else {
        return length * &unit;
    };
    // The gradient is read on the exponential image. Its derivative is
    // the velocity below. The image is used only when it stays inside the
    // box the retraction already accepted.
    let point = if let ManifoldKind::Hyperbolic = manifold {
        hyperbolic_exponential(x, &unit, probe)
            .filter(|image| {
                let bounds = obj.bounds();
                image
                    .iter()
                    .zip(&bounds.low)
                    .zip(&bounds.high)
                    .all(|((&t, &lo), &hi)| t.max(lo).min(hi) == t)
            })
            .unwrap_or(retracted)
    } else {
        retracted
    };
    // On the hyperboloid `<egrad2rgrad(p, e), v>_L = <e, v>_euclid` for
    // tangent `v`. Evaluating the ambient differential directly avoids
    // amplifying `e` by `O(e^{2 rho})` in `egrad2rgrad` and cancelling
    // `O(e^{3 rho})` terms inside `minkowski`.
    let slope = if let (ManifoldKind::Hyperbolic, Some(egrad)) = (manifold, ambient_x) {
        -crate::vecops::dot(egrad.view(), unit.view())
    } else {
        -manifold.inner(x, grad, &unit)
    };
    if slope.is_finite() && slope > 0.0 {
        let (_, ambient) = obj.value_and_gradient(point.view());
        if ambient.iter().all(|g| g.is_finite()) {
            let velocity = retraction_velocity(manifold, x, &unit, &point, probe);
            let speed = if let ManifoldKind::Hyperbolic = manifold {
                Some(crate::vecops::dot(ambient.view(), velocity.view()))
            } else {
                let probed = manifold.egrad2rgrad(&point, &ambient);
                if probed.iter().all(|g| g.is_finite()) {
                    Some(manifold.inner(&point, &probed, &velocity))
                } else {
                    None
                }
            };
            if let Some(speed) = speed {
                let curvature = (slope + speed) / probe;
                let newton = slope / curvature;
                if speed.is_finite()
                    && curvature > 0.0
                    && curvature.is_finite()
                    && newton.is_finite()
                    && newton > 0.0
                {
                    length = newton;
                }
            }
        }
    }
    length * &unit
}

/// Multiplier of `dir` that best matches the accepted displacement.
///
/// [`nlcg_opening_alpha`] reads the previous step as that multiplier,
/// not as a Euclidean length. A step that did not move, or whose
/// displacement has no positive component along `dir`, stores 0.
fn accepted_multiplier(dir: &Array1<f64>, disp: &Array1<f64>, moved: bool) -> f64 {
    if !moved {
        return 0.0;
    }
    let denom = crate::vecops::dot(dir.view(), dir.view());
    if !(denom > 0.0 && denom.is_finite()) {
        return 0.0;
    }
    let alpha = crate::vecops::dot(disp.view(), dir.view()) / denom;
    if alpha.is_finite() && alpha > 0.0 {
        alpha
    } else {
        0.0
    }
}

/// Session nonlinear CG with the secant probe. The stored direction
/// scale is 1, so a coefficient that reads `d` sees `-z + β d`.
#[allow(clippy::too_many_arguments)]
fn nlcg_with_probe<O>(
    obj: &O,
    x: &mut Array1<f64>,
    value: &mut f64,
    grad: &mut Array1<f64>,
    ambient_x: Option<&Array1<f64>>,
    precon: &Option<Slot>,
    frozen: Option<&[u8]>,
    metric_epoch: u64,
    accept: Accept,
    istep: f64,
    probe: f64,
    atom_maxmove: Option<f64>,
    euclid_cap: Option<f64>,
    control: &Control,
    e_hist: &mut VecDeque<f64>,
    manifold: &ManifoldKind,
    level_set: bool,
    conjugacy: &Conjugacy,
    restart: Restart,
    dir: &mut Array1<f64>,
    g_old: &mut Array1<f64>,
    z_old: &mut Array1<f64>,
    d_old: &mut Array1<f64>,
    initialized: &mut bool,
    z_epoch: &mut u64,
    prev_alpha: &mut f64,
    prev_gd: &mut f64,
    fallbacks: &mut u64,
) -> Result<bool>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    let snap_dir = dir.clone();
    let snap_g = g_old.clone();
    let snap_z = z_old.clone();
    let snap_d = d_old.clone();
    let snap_init = *initialized;
    let snap_epoch = *z_epoch;
    let snap_alpha = *prev_alpha;
    let snap_gd = *prev_gd;
    let snap_falls = *fallbacks;
    let z_now = preconditioned(precon, frozen, grad)?;
    if !*initialized || *z_epoch != metric_epoch {
        if *initialized {
            *prev_alpha = 0.0;
            *prev_gd = 0.0;
        }
        *dir = z_now.mapv(|z| -z);
        *g_old = grad.clone();
        *z_old = z_now.clone();
        *d_old = dir.clone();
        *z_epoch = metric_epoch;
        *initialized = true;
    }
    project_search_direction(manifold, x, dir);
    // An uphill conjugate direction is not the displacement. The step
    // is steepest descent at this point, and the coefficient that
    // follows is zero. g_old and z_old have to match that point: a
    // caller may have moved x since they were stored. On a curved kind
    // the test and the replacement use the Riemannian gradient.
    let mut restarted = false;
    if !metric_downhill(manifold, x, grad, dir) {
        *fallbacks += 1;
        *dir = z_now.mapv(|z| -z);
        project_search_direction(manifold, x, dir);
        g_old.assign(grad);
        z_old.assign(&z_now);
        d_old.assign(dir);
        restarted = true;
    }
    let dir_used = dir.clone();
    let gd_used = if manifold.is_flat() {
        crate::vecops::dot(grad.view(), dir.view())
    } else {
        manifold.inner(x, grad, dir)
    };
    // The coefficient of the unit direction. On a flat kind that unit
    // has Euclidean length 1, so a per-atom cap here is the Euclidean
    // length of the whole step, not the longest-atom clip applied later
    // to the trial. A curved kind multiplies the same coefficient by
    // the metric unit, and the trial clip still runs.
    let fallback = atom_maxmove
        .filter(|cap| cap.is_finite() && *cap > 0.0)
        .or(euclid_cap)
        .unwrap_or(istep * l2(dir));
    let mut step_dir = cg_secant_step(obj, x, grad, ambient_x, dir, probe, fallback, manifold);
    if level_set {
        step_dir = project_tangent(grad.view(), &step_dir)?;
    }
    let x_before = x.clone();
    let (npos, nval, ngrad, moved, steepest_fallback, trial_missing) = accept_step_with_fallback(
        obj,
        x,
        *value,
        grad,
        &step_dir,
        control,
        accept,
        e_hist,
        atom_maxmove,
        manifold,
        true,
        true,
    );
    // The energy policy can accept -grad after refusing the probed ray.
    // That displacement is not d_old, so the next coefficient is zero.
    if steepest_fallback {
        restarted = true;
    }
    // Every trial on this probe was not finite. The direction built above
    // belongs to the point the step started from, so it is put back.
    if trial_missing {
        *dir = snap_dir;
        g_old.assign(&snap_g);
        z_old.assign(&snap_z);
        d_old.assign(&snap_d);
        *initialized = snap_init;
        *z_epoch = snap_epoch;
        *prev_alpha = snap_alpha;
        *prev_gd = snap_gd;
        *fallbacks = snap_falls;
        return Err(crate::step::non_finite());
    }
    *x = npos;
    *value = nval;
    // The caller converts the stored oracle gradient once, after this
    // function returns. The coefficient needs the Riemannian gradient
    // now: the oracle gradient is the ambient derivative. A flat kind
    // keeps that ambient vector, which is its Riemannian gradient.
    let grad_for_dir = if moved && !manifold.is_flat() {
        manifold.egrad2rgrad(x, &ngrad)
    } else {
        ngrad.clone()
    };
    *grad = ngrad;
    if moved {
        let z_new = preconditioned(precon, frozen, &grad_for_dir)?;
        let ctx = ConjugacyContext {
            current_gradient: grad_for_dir.view(),
            previous_gradient: g_old.view(),
            previous_direction: d_old.view(),
        };
        let mut beta = if restarted || *z_epoch != metric_epoch {
            0.0
        } else {
            conjugacy.beta_metric(&ctx, z_new.view(), z_old.view())
        };
        if !restarted
            && restart.should_restart_metric(
                grad_for_dir.view(),
                z_new.view(),
                g_old.view(),
                z_old.view(),
            )
        {
            beta = 0.0;
        }
        *dir = Array1::from_iter(z_new.iter().zip(d_old.iter()).map(|(z, d)| -z + beta * d));
        project_search_direction(manifold, x, dir);
        if !metric_downhill(manifold, x, &grad_for_dir, dir) {
            *fallbacks += 1;
            *dir = z_new.mapv(|z| -z);
            project_search_direction(manifold, x, dir);
        }
        // g_old, z_old, and d_old describe the step that will leave this
        // point. After a restart that step is -P^{-1} g, not the conjugate
        // direction the probe refused. On a curved kind g is Riemannian.
        g_old.assign(&grad_for_dir);
        z_old.assign(&z_new);
        d_old.assign(dir);
        *z_epoch = metric_epoch;
    } else {
        // The same conjugate direction would be probed and refused again.
        let z_new = preconditioned(precon, frozen, &grad_for_dir)?;
        *dir = z_new.mapv(|z| -z);
        project_search_direction(manifold, x, dir);
        g_old.assign(&grad_for_dir);
        z_old.assign(&z_new);
        d_old.assign(dir);
        *z_epoch = metric_epoch;
    }
    if accept != Accept::Step {
        *prev_alpha = accepted_multiplier(&dir_used, &(&*x - &x_before), moved);
        *prev_gd = gd_used;
    }
    Ok(!moved && *dir == dir_used)
}

/// P-norms for the FIRE mix: `sqrt(v^T P v)` and `sqrt(F · P^{-1} F)`.
fn fire_mix(
    precon: &Option<Slot>,
    vel: &Array1<f64>,
    raw: &Array1<f64>,
    steepest: &Array1<f64>,
) -> Option<FireMix> {
    let p = precon.as_ref().and_then(Slot::metric)?;
    let pv = p.apply(vel.view());
    let vel_n = vel.dot2(&pv).max(0.0).sqrt();
    let dir_n = raw.dot2(steepest).max(0.0).sqrt();
    Some(FireMix {
        vel: vel_n,
        direction: dir_n,
    })
}

/// Dogleg model on a curved kind. The sphere form keeps its work vectors
/// `H x` and `H^T x`, and other kinds keep the tangent basis `Z`.
#[derive(Default)]
struct TangentModel {
    model: Array2<f64>,
    hx: Array1<f64>,
    htx: Array1<f64>,
    basis: Array2<f64>,
}

/// Long-lived solver. Algorithm memory lives here; `x` stays with the caller.
///
/// A value or a gradient that is not finite is
/// [`Error::Oracle`] with the text `oracle: non-finite value or gradient`.
/// The error is returned before that step is kept, and `x` stays at the
/// last finite point.
///
/// A line search that can shorten a trial keeps that ability. A trial
/// that is rejected, and a shorter finite trial that replaces it, is not
/// this error. The error is the point that would be kept, or every trial
/// the step evaluated, having no finite value and gradient.
///
/// These methods shorten inside the step. Steepest descent, BFGS, Adam,
/// the conjugacy methods, DIIS and Riemannian CG line-search. L-BFGS
/// line-searches when its step is not the default eOn cap and not the
/// Hessian direction of [`Self::step_hess`]. FIRE and FIRE 2.0 halve a
/// flat trial. The default L-BFGS step retries a non-finite quasi-Newton
/// trial once along the force. GROMACS CG retries a failed search along
/// the steepest direction before it reports the error. Barzilai-Borwein
/// takes one step under [`Accept::None`] and [`Accept::Step`]; when that
/// step has no value the start stays if some shorter displacement along
/// the same direction does, and the error is returned only when none does.
/// [`Accept::Energy`] and [`Accept::Nonmonotone`] halve and may take one
/// steepest step. A search of theirs whose every trial is not finite stays
/// a refusal, not this error.
///
/// These methods take the one trial they would keep, and return the error
/// when it is not finite. Newton, RFO and dogleg. SR1 and SR2 under
/// [`Accept::None`] (under the other policies the radius shrinks and the
/// step is not taken). The Hessian direction of L-BFGS. Newton-CG and
/// Newton-PCG, including a non-finite finite-difference product. Quick-min
/// and ODE12r, which do not shorten inside the step. The particle swarm.
/// [`Accept::Step`] refuses a non-finite trial and reports the last finite
/// point. That refusal is not this error.
pub struct Solver {
    dim: usize,
    /// Method passed to [`Self::new`]. The path it takes also depends on
    /// the settings [`Self::path_settings`] copies.
    method: Method,
    control: Control,
    linesearch: LineSearch,
    line_options: LineSearchOptions,
    /// Inverse-Hessian scale for a fresh BFGS matrix. `None` keeps `I`.
    bfgs_h0: Option<f64>,
    /// ASE's line search in place of Wolfe. `None` keeps rgmin's search.
    ase_search: Option<crate::linesearch::ase::AseSearch>,
    istep: f64,
    steps: usize,
    qn_step: QnStep,
    accept: Accept,
    e_hist: VecDeque<f64>,
    /// Per-atom cap in force. `None` is no per-atom cap.
    atom_maxmove: Option<f64>,
    /// Finite value last passed to [`Self::set_atom_maxmove`], including a
    /// non-positive one. The ASE line search reads it as `maxstep`.
    atom_maxmove_request: Option<f64>,
    /// `set_atom_maxmove` has been called. The default cap is then left alone.
    atom_maxmove_set: bool,
    project_rigid: bool,
    /// `Auto` until a host declares a molecule. See [`Self::removal_mode`].
    rigid_mode: RigidMode,
    /// Periodic axes, masses, a freeze, a field, or an explicit mode.
    rigid_declared: bool,
    /// `set_project_rigid(false)` / `set_rigid_mode(Off)` on a Euclidean session.
    rigid_forced_off: bool,
    /// The rigid settings before periodic axes declared the molecule.
    /// Clearing the axes puts them back; any other declaration drops them.
    rigid_before_pbc: Option<(RigidMode, bool, bool, bool)>,
    /// Periodic axes. Any true axis drops rotations under Auto.
    pbc: [bool; 3],
    /// Translations the host says are not symmetries.
    broken_translation: [bool; 3],
    /// Rotations the host says are not symmetries.
    broken_rotation: [bool; 3],
    /// Unit axis kept when periodicity drops the coordinate rotations.
    rigid_axis: Option<[f64; 3]>,
    /// Length `3N`. Nonzero freezes that coordinate.
    frozen: Option<Vec<u8>>,
    /// Cartesian mass inner product. Not the `MwRigid` chart.
    mass_metric: bool,
    /// `x` stores `q_i = sqrt(m_i) x_i`.
    mass_weighted_coords: bool,
    rigid_ws: RigidWorkspace,
    /// Sella `proj_rot`: false under PBC. Rotation is not a symmetry of the cell.
    periodic: bool,
    manifold: ManifoldKind,
    /// Per-atom masses for [`ManifoldKind::MwRigid`]. Length N, not 3N.
    masses: Option<Array1<f64>>,
    /// Optional Gr(n,p) shape for the Grassmann selector.
    factor_shape: Option<(usize, usize)>,
    /// Scales `d` of the metric chart `z = d * x` of a weighted product.
    chart: Option<Arc<Array1<f64>>>,
    /// Natural point last written back from the chart, and its chart point.
    chart_seen: Option<(Array1<f64>, Array1<f64>)>,
    #[cfg(feature = "highs")]
    highs: bool,
    #[cfg(feature = "highs")]
    highs_options: crate::HighsOptions,
    #[cfg(feature = "highs")]
    highs_timeouts: usize,
    #[cfg(feature = "highs")]
    box_lo: Option<Vec<f64>>,
    #[cfg(feature = "highs")]
    box_hi: Option<Vec<f64>>,
    #[cfg(feature = "highs")]
    highs_trust: Option<f64>,
    #[cfg(feature = "highs")]
    equalities: Vec<(Vec<(usize, f64)>, f64)>,
    last_pos: Option<Array1<f64>>,
    // A rejected dogleg trial changes the radius but leaves the centre intact.
    dogleg_retry: Option<Box<Array2<f64>>>,
    last_value: f64,
    last_grad: Array1<f64>,
    last_egrad: Array1<f64>,
    last_step_moved: bool,
    /// Unlimited L-BFGS plateau. Unused by every other method, and unused
    /// when the iteration budget is positive.
    lbfgs_plateau: crate::lbfgs_plateau::RepeatedAcceptedStep,
    /// Set by a step that took no move and changed no state, so the next
    /// step repeats it. Read and cleared by `note_strict_stall`.
    unmoved_fixed: bool,
    /// Objective gradients. A finite-difference product is an
    /// [`Self::hvp_calls`] entry, not a gradient.
    gradient_calls: usize,
    /// Analytic or finite-difference Hessian-vector products.
    hvp_calls: usize,
    /// Objective evaluations of every step, counted at the objective.
    evals: usize,
    /// [`Control::etol`] and [`Control::max_evals`], with the energy of the
    /// last accepted point.
    stops: StopRules,
    /// Negative-curvature kicks already taken in this solve.
    saddle_kicks: u8,
    /// Whether geometry L-BFGS needs a finite-difference stiffness probe.
    geometry_lbfgs_stiff: Option<bool>,
    /// Capped Cartesian L-BFGS takes the geometry step. `None` leaves
    /// a Wolfe session with an explicit per-atom cap on it.
    geometry_step: Option<bool>,
    /// Geometry metric. `None` leaves every method unchanged.
    precon: Option<Slot>,
    /// Optional worker-thread setting propagated to geometry preconditioners.
    precon_threads: Option<usize>,
    /// Bumped when `P` is installed, cleared, or rebuilt.
    metric_epoch: u64,
    /// Times NLCG replaced a non-descent direction with steepest descent.
    nlcg_descent_fallbacks: u64,
    /// Secant probe length for session nonlinear CG. `None` line-searches.
    cg_probe: Option<f64>,
    /// First-step scale used by the constrained stepper. Off unless the C API asks.
    unit_first_step: bool,
    /// The constrained acceptance test refused the previous step.
    refused: bool,
    /// Dogleg model on a curved kind, rewritten in place at each step.
    tangent: TangentModel,
    /// Norm compared with [`Control::gtol`]. Starts as [`Control::stop_norm`].
    stop_norm: StopNorm,
    /// First cell coordinate and the cell cap of [`Self::set_cell_block`].
    cell_block: Option<(usize, f64)>,
    /// Holonomic distance constraints. `None` is the unconstrained step.
    constraints: Option<Arc<DistanceConstraints>>,
    /// Optional level-set constraint \(g(x) = c\).
    level_set: Option<LevelSetConstraint>,
    /// [`Self::run`] skips the coordinate copy on intermediate reports.
    brief: bool,
    /// Optional trace of the eOn fill step.
    eon_log: Option<Vec<drive::EonFeat>>,
    /// Whether per-step FIRE tracing is active.
    fire_trace_on: bool,
    /// FIRE 2.0 kicks along `P^{-1} F` when a geometry metric is installed.
    /// Off by default, so the kick stays the raw force.
    fire_metric_kick: bool,
    /// Recorded per-step trace of a FIRE session.
    fire_trace: Vec<FireTrace>,
    /// Ratio test on a capped two-loop fill. Off by default.
    trust: bool,
    trust_delta: f64,
    trust_max: f64,
    /// Starting Burdakov radius. Zero leaves that radius off.
    lbfgs_burdakov_init: f64,
    /// Current Burdakov radius.
    lbfgs_burdakov: f64,
    scratch: Array1<f64>,
    scratch_b: Array1<f64>,
    saved_x: Array1<f64>,
    /// `Some` when the exponential preconditioner is the installed metric.
    exp: Option<()>,
    lindh_spec: Option<LindhSpec>,
    lindh_mu: Option<f64>,
    /// SR1/SR2 trust radius. The matrix itself lives on [`Inner`].
    sr_radius: f64,
    /// Published FIRE 2.0 schedule. `None` is the rgmin integrator.
    fire2: Option<Fire2Extras>,
    /// Quick-min, ODE12r, or DIIS. [`Inner`] stays a method the constraint
    /// stepper already matches; this overlay runs instead of that arm.
    overlay: Overlay,
    /// Objective bounds noted at the start of a step, for the box norm.
    bound_low: Option<Array1<f64>>,
    bound_high: Option<Array1<f64>>,
    inner: Inner,
}

/// Methods added after the constraint stepper's match was written.
enum Overlay {
    None,
    QuickMin(Box<QuickMinState>, Box<QuickMinSession>),
    Ode12r(Box<crate::ode12r::Ode12rState>),
    MdMin(Box<crate::mdmin::MdMinState>),
    Diis(Box<DiisState>),
    GromacsSteep(Box<GromacsSteep>),
    GpMin(Option<Box<GpMin>>),
    GromacsCg(Box<GromacsCg>),
    Rcg(Box<crate::rcg::RcgMemory>),
    GromacsLbfgs(Box<GromacsLbfgs>),
}

#[allow(clippy::large_enum_variant)]
enum Inner {
    Lbfgs(Lbfgs),
    Nlcg {
        conjugacy: Conjugacy,
        restart: Restart,
        dir: Array1<f64>,
        g_old: Array1<f64>,
        /// `P^{-1} g` at the previous accepted point. Equals `g_old` when
        /// no geometry metric is installed.
        z_old: Array1<f64>,
        d_old: Array1<f64>,
        initialized: bool,
        /// `metric_epoch` at the moment `z_old` and `dir` were formed.
        z_epoch: u64,
        /// Accepted line-search step `α_{k-1}`. Zero before the first move.
        prev_alpha: f64,
        /// `g_{k-1} · d_{k-1}` for Nocedal-Wright equation 3.60.
        prev_gd: f64,
    },
    /// `fresh`: no secant pair has reached the matrix since construction,
    /// `forget`, or a refused constrained step.
    Bfgs {
        h: Array2<f64>,
        fresh: bool,
    },
    Sr1 {
        h: Array2<f64>,
        fresh: bool,
    },
    Sr2 {
        b: Array2<f64>,
        fresh: bool,
    },
    Adam {
        m: Array1<f64>,
        v: Array1<f64>,
        b1p: f64,
        b2p: f64,
        beta1: f64,
        beta2: f64,
        eps: f64,
    },
    Steepest,
    Pso {
        n_particles: usize,
        inertia: f64,
        c1: f64,
        c2: f64,
        swarm: Option<PsoState>,
    },
    Newton {
        kind: NewtonKind,
    },
    Fire(FireState),
    Bb {
        prev_s: Option<Array1<f64>>,
        prev_y: Option<Array1<f64>>,
    },
    Dogleg {
        radius: f64,
    },
    NewtonCg {
        radius: f64,
    },
    NewtonPcg {
        radius: f64,
    },
}

#[derive(Clone)]
struct PsoState {
    swarm: Vec<Particle>,
    gbest_position: Array1<f64>,
    gbest_value: f64,
    rng: StdRng,
}

fn max_atom_norm_stable(g: ArrayView1<f64>) -> f64 {
    let mut worst = 0.0_f64;
    let mut i = 0;
    while i < g.len() {
        let end = (i + 3).min(g.len());
        let mut atom = [0.0_f64; 3];
        for k in i..end {
            if !g[k].is_finite() {
                return f64::INFINITY;
            }
            atom[k - i] = g[k];
        }
        let norm = crate::vecops::nrm2_scaled(&atom[..end - i]);
        worst = worst.max(norm);
        i = end;
    }
    worst
}

/// ASE `BFGSLineSearch.update` accepts a pair only when the step length
/// is positive and the absolute directional derivative along the search
/// direction fell. `no_update` is a separate skip. The curvature guard
/// in `bfgs_inverse_update` still applies afterwards.
fn ase_bfgs_pair_allowed(
    alpha: f64,
    gradient: ArrayView1<'_, f64>,
    previous: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
) -> bool {
    // Python `(alpha_k or 0) > 0` is false for None, NaN, and a
    // nonpositive length. NaN is unordered, so it is not a positive step.
    if alpha.is_nan() || alpha <= 0.0 {
        return false;
    }
    let slope = crate::vecops::dot(gradient, direction).abs();
    let previous_slope = crate::vecops::dot(previous, direction).abs();
    slope - previous_slope < 0.0
}

impl Solver {
    /// Fresh session for `method` in dimension `dim`.
    pub fn new(method: Method, control: Control, dim: usize) -> Self {
        let istep = control.istep;
        let stop_norm = if matches!(
            method,
            Method::GromacsSteep | Method::GromacsCg | Method::GromacsLbfgs
        ) {
            StopNorm::MaxAtom
        } else {
            control.stop_norm
        };
        let linesearch = if matches!(method, Method::GromacsCg) {
            GROMACS_CG_LINESEARCH
        } else {
            SESSION_LINESEARCH
        };
        let line_options = if matches!(method, Method::GromacsCg) {
            // Match GROMACS `do_cg` (`src/gromacs/mdrun/minimize.cpp`, v2025.4
            // lines 1665-1672): accept `f < value + sqrt(GMX_REAL_EPS) * |value|`
            // when the directional derivative stays negative (`gpc < 0`).
            LineSearchOptions::default().with_downhill_rise_tolerance(f64::EPSILON.sqrt())
        } else {
            LineSearchOptions::default()
        };
        let inner = Inner::from_method(&method, dim, istep);
        let mut solver = Self {
            dim,
            method: method.clone(),
            control,
            linesearch,
            line_options,
            bfgs_h0: None,
            ase_search: None,
            istep,
            steps: 0,
            qn_step: QnStep::TwoLoop,
            accept: Accept::None,
            e_hist: VecDeque::new(),
            atom_maxmove: None,
            atom_maxmove_request: None,
            atom_maxmove_set: false,
            project_rigid: false,
            rigid_mode: RigidMode::Auto,
            rigid_declared: false,
            rigid_forced_off: false,
            rigid_before_pbc: None,
            pbc: [false; 3],
            broken_translation: [false; 3],
            broken_rotation: [false; 3],
            rigid_axis: None,
            frozen: None,
            mass_metric: false,
            mass_weighted_coords: false,
            rigid_ws: RigidWorkspace::new(),
            periodic: false,
            manifold: ManifoldKind::Euclidean,
            masses: None,
            factor_shape: None,
            chart: None,
            chart_seen: None,
            #[cfg(feature = "highs")]
            highs: false,
            #[cfg(feature = "highs")]
            highs_options: crate::HighsOptions::default(),
            #[cfg(feature = "highs")]
            highs_timeouts: 0,
            #[cfg(feature = "highs")]
            box_lo: None,
            #[cfg(feature = "highs")]
            box_hi: None,
            #[cfg(feature = "highs")]
            highs_trust: None,
            #[cfg(feature = "highs")]
            equalities: Vec::new(),
            last_pos: None,
            dogleg_retry: None,
            last_value: 0.0,
            last_grad: Array1::zeros(dim),
            last_egrad: Array1::zeros(0),
            last_step_moved: false,
            lbfgs_plateau: crate::lbfgs_plateau::RepeatedAcceptedStep::new(),
            unmoved_fixed: false,
            gradient_calls: 0,
            hvp_calls: 0,
            evals: 0,
            stops: StopRules::new(),
            saddle_kicks: 0,
            geometry_lbfgs_stiff: None,
            geometry_step: None,
            precon: None,
            precon_threads: None,
            metric_epoch: 0,
            nlcg_descent_fallbacks: 0,
            cg_probe: None,
            unit_first_step: false,
            refused: false,
            tangent: TangentModel::default(),
            stop_norm,
            cell_block: None,
            constraints: None,
            level_set: None,
            brief: false,
            eon_log: None,
            fire_trace_on: false,
            fire_metric_kick: false,
            fire_trace: Vec::new(),
            trust: false,
            trust_delta: 0.0,
            trust_max: 0.0,
            lbfgs_burdakov_init: 0.0,
            lbfgs_burdakov: 0.0,
            scratch: Array1::zeros(dim),
            scratch_b: Array1::zeros(dim),
            saved_x: Array1::zeros(dim),
            exp: None,
            lindh_spec: None,
            lindh_mu: None,
            sr_radius: 0.0,
            fire2: None,
            overlay: Overlay::None,
            bound_low: None,
            bound_high: None,
            inner,
        };
        solver.overlay = match &method {
            Method::QuickMin => Overlay::QuickMin(
                Box::new(QuickMinState::new(dim, istep)),
                Box::new(QuickMinSession::new(istep)),
            ),
            Method::Ode12r => Overlay::Ode12r(Box::new(crate::ode12r::Ode12rState::new(istep))),
            Method::MdMin => Overlay::MdMin(Box::new(crate::mdmin::MdMinState::new(dim, istep))),
            Method::Diis { memory } => Overlay::Diis(Box::new(DiisState::new(*memory))),
            Method::GromacsSteep => Overlay::GromacsSteep(Box::new(GromacsSteep::new(istep))),
            Method::GpMin => {
                let state = match GpMin::new(GpMinConfig::default(), dim) {
                    Ok(gp) => Some(Box::new(gp)),
                    Err(_) => None,
                };
                Overlay::GpMin(state)
            }
            Method::GromacsCg => Overlay::GromacsCg(Box::default()),
            Method::Rcg { beta, transport } => Overlay::Rcg(Box::new(crate::rcg::RcgMemory::new(
                *beta, *transport, istep,
            ))),
            Method::GromacsLbfgs => Overlay::GromacsLbfgs(Box::new(GromacsLbfgs::new(dim))),
            _ => Overlay::None,
        };
        if matches!(method, Method::Rcg { .. }) {
            // The session default c2 is 0.9, a quasi-Newton value. Fletcher
            // Reeves on a manifold needs c2 below one half.
            solver.linesearch = LineSearch::wolfe(
                crate::rcg::RCG_WOLFE_C1,
                crate::rcg::RCG_WOLFE_C2,
                crate::rcg::RCG_WOLFE_MAX_ITER,
            );
        }
        solver.apply_default_atom_cap();
        solver.sync_mdmin_cap();
        solver
    }

    /// [`Method::installs_default_atom_cap`] for the arm this session runs.
    fn installs_default_atom_cap(&self) -> bool {
        if matches!(&self.overlay, Overlay::Rcg(_)) {
            return false;
        }
        match &self.inner {
            Inner::Bfgs { .. } => Method::Bfgs.installs_default_atom_cap(),
            Inner::Dogleg { .. } => Method::Dogleg.installs_default_atom_cap(),
            Inner::Fire(state) => Method::Fire { kind: state.kind }.installs_default_atom_cap(),
            Inner::Steepest if matches!(&self.overlay, Overlay::GromacsSteep(_)) => false,
            Inner::Steepest if matches!(&self.overlay, Overlay::GromacsLbfgs(_)) => false,
            Inner::Nlcg { .. } if matches!(&self.overlay, Overlay::GromacsCg(_)) => false,
            // The remaining arms install the cap. A method added to the
            // exception list in [`Method::installs_default_atom_cap`]
            // needs an arm here.
            _ => true,
        }
    }

    /// Install [`crate::DEFAULT_ATOM_MAXMOVE`] on a Cartesian session whose
    /// method has no step control of its own, when the caller has set
    /// neither a per-atom cap nor a positive Euclidean cap.
    ///
    /// BFGS, dogleg, Newton-CG, FIRE 2.0 and Riemannian CG leave the
    /// default off. Dogleg would
    /// otherwise clip the trust step and feed that shorter length to
    /// the radius update, so a step on the trust boundary looks
    /// interior and the radius stays put.
    fn apply_default_atom_cap(&mut self) {
        if self.atom_maxmove_set {
            return;
        }
        // A negative Euclidean cap is the caller's request for no cap at
        // all, including this default. Zero was stored as `None` and keeps it.
        self.atom_maxmove = if matches!(self.control.maxmove, Some(cap) if cap < 0.0) {
            None
        } else if self.installs_default_atom_cap() && self.manifold.retract_is_translation() {
            crate::step::implicit_atom_cap(&self.control)
        } else {
            None
        };
        if self.steps == 0 {
            self.reset_sr_radius();
        }
        self.sync_mdmin_cap();
    }

    /// Family used by [`crate::select_precon`] when the caller asks for auto.
    ///
    /// FIRE is the identity. Nonlinear CG is the metric rule. Every
    /// other method is the quasi-Newton rule, which installs `P^{-1}`
    /// as `H0` when the geometry asks for a matrix.
    #[must_use]
    pub fn optimizer_family(&self) -> crate::OptimizerFamily {
        if matches!(&self.overlay, Overlay::Ode12r(_)) || matches!(self.inner, Inner::Fire(_)) {
            crate::OptimizerFamily::Fire
        } else if matches!(self.inner, Inner::Nlcg { .. })
            || matches!(&self.overlay, Overlay::Rcg(_))
        {
            crate::OptimizerFamily::Cg
        } else {
            crate::OptimizerFamily::QuasiNewton
        }
    }

    /// Method this session was built with.
    pub fn method(&self) -> &Method {
        &self.method
    }

    /// Settings that decide the accepted path, copied from this session.
    ///
    /// [`PathSettings::control`] carries the stop norm the session compares,
    /// including a norm set after construction. [`PathSettings`] names the
    /// settings of a session it has no field for.
    pub fn path_settings(&self) -> PathSettings {
        let mut control = self.control.clone();
        control.stop_norm = self.stop_norm;
        PathSettings {
            control,
            linesearch: self.linesearch,
            line_options: self.line_options,
            atom_maxmove: self.atom_maxmove,
            qn_step: self.qn_step,
            accept: self.accept,
            rigid_mode: self.rigid_mode,
            project_rigid: self.project_rigid,
            frozen: self.frozen.clone(),
            pbc: self.pbc,
            manifold: self.manifold.clone(),
        }
    }

    /// Method and path settings of this session.
    pub fn solver_identity(&self) -> SolverIdentity {
        SolverIdentity::new(self.method.clone(), self.path_settings())
    }

    /// Record of the point in `report`, with this session as its solver.
    ///
    /// The value, point, gradient, stop and evaluation count come from
    /// `report`, and the objective is not evaluated. The spectrum starts as
    /// not computed; [`StationaryPoint::with_lowest_mode`] and
    /// [`StationaryPoint::with_shifted_certificate`] add what the caller
    /// computed at that point.
    pub fn stationary_point(
        &self,
        report: &Report,
    ) -> std::result::Result<StationaryPoint, StationaryError> {
        StationaryPoint::from_report(report, self.solver_identity())
    }

    /// Set the worker-thread count used by installed geometry preconditioners.
    ///
    /// `1` (the default) runs preconditioner assembly and PCG serially.
    /// `0` returns [`Error::Precon`].
    pub fn set_threads(&mut self, threads: usize) -> Result<()> {
        if threads == 0 {
            return Err(Error::Precon {
                what: "thread count is zero",
            });
        }
        self.precon_threads = Some(threads);
        if let Some(slot) = &mut self.precon {
            slot.set_threads(Some(threads))?;
            let matrix = slot.metric().cloned();
            #[cfg(feature = "descriptor")]
            let scaled = matches!(slot, Slot::Descriptor(_));
            if let Inner::Lbfgs(solver) = &mut self.inner {
                #[cfg(feature = "descriptor")]
                if scaled {
                    solver.set_h0_scaled(matrix);
                    return Ok(());
                }
                solver.set_h0(matrix);
            }
        }
        Ok(())
    }

    /// Configured preconditioner worker-thread count (`1` when unset).
    #[must_use]
    pub fn threads(&self) -> usize {
        if let Some(t) = self.precon_threads {
            return t;
        }
        1
    }

    /// Install one geometry preconditioner.
    ///
    /// L-BFGS takes \(H_0 = P^{-1}\). FIRE and nonlinear CG take `P`
    /// as the metric. An index outside `0..dim/3` fails here.
    /// [`ExpParams::mu`] `None`, and the same field on Lindh and FF,
    /// defers the energy scale to the next [`Self::step`].
    pub fn set_precon(&mut self, spec: PreconSpec<'_>) -> Result<()> {
        let slot = match spec {
            PreconSpec::Exp {
                positions,
                neighbours,
                params,
            } => {
                self.require_precon_dim(positions.len())?;
                let mut eff = params.clone();
                if eff.threads.is_none() {
                    eff.threads = self.precon_threads;
                }
                Slot::Exp(crate::precon::ExpState::new(positions, neighbours, &eff)?)
            }
            PreconSpec::Lindh {
                positions,
                z,
                ghosts,
                params,
            } => {
                self.require_precon_dim(positions.len())?;
                let mut eff = params.clone();
                if eff.threads.is_none() {
                    eff.threads = self.precon_threads;
                }
                Slot::Lindh(crate::precon::LindhState::new(positions, z, ghosts, &eff)?)
            }
            PreconSpec::Ff {
                positions,
                terms,
                params,
            } => {
                self.require_precon_dim(positions.len())?;
                let mut eff = params.clone();
                if eff.threads.is_none() {
                    eff.threads = self.precon_threads;
                }
                Slot::Ff(crate::precon::FfState::new(positions, terms, &eff)?)
            }
            #[cfg(feature = "descriptor")]
            PreconSpec::Descriptor {
                descriptor,
                positions,
                atomic_numbers,
                cell,
                params,
            } => {
                self.require_precon_dim(positions.len())?;
                let mut state = crate::precon::DescriptorState::new(
                    descriptor,
                    positions,
                    atomic_numbers,
                    cell,
                    params,
                )?;
                if let Some(t) = self.precon_threads {
                    state.set_threads(Some(t))?;
                }
                Slot::Descriptor(state)
            }
            #[cfg(feature = "descriptor")]
            PreconSpec::DescriptorBand {
                descriptor,
                positions,
                images,
                atomic_numbers,
                cell,
                params,
            } => {
                self.require_precon_dim(positions.len())?;
                let mut state = crate::precon::DescriptorState::for_images(
                    descriptor,
                    positions,
                    images,
                    atomic_numbers,
                    cell,
                    params,
                )?;
                if let Some(t) = self.precon_threads {
                    state.set_threads(Some(t))?;
                }
                Slot::Descriptor(state)
            }
        };
        self.install_slot(slot);
        Ok(())
    }

    fn require_precon_dim(&self, got: usize) -> Result<()> {
        if got != self.dim {
            return Err(Error::Dim { got, dim: self.dim });
        }
        Ok(())
    }

    fn install_slot(&mut self, slot: Slot) {
        let is_exp = matches!(&slot, Slot::Exp(_));
        #[cfg(feature = "descriptor")]
        let is_descriptor = matches!(&slot, Slot::Descriptor(_));
        let matrix = slot.metric().cloned();
        self.precon = Some(slot);
        self.exp = if is_exp { Some(()) } else { None };
        self.metric_epoch = self.metric_epoch.wrapping_add(1);
        if let Inner::Lbfgs(solver) = &mut self.inner {
            #[cfg(feature = "descriptor")]
            if is_descriptor {
                solver.set_h0_scaled(matrix);
                return;
            }
            solver.set_h0(matrix);
        }
    }

    /// Install the exponential preconditioner at `positions`.
    ///
    /// `positions` has length [`Self::dim`] and is `3 N` coordinates in
    /// C order. See [`Self::set_precon`].
    pub fn set_exp(
        &mut self,
        positions: ArrayView1<f64>,
        neighbours: &Neighbours,
        params: &ExpParams,
    ) -> Result<()> {
        self.set_precon(PreconSpec::Exp {
            positions,
            neighbours,
            params,
        })
    }

    /// Install the Lindh model Hessian at `positions`.
    ///
    /// `z` has one atomic number per free atom. `ghosts` are frozen
    /// atoms. The matrix is held until the largest atomic move exceeds
    /// half the nearest-neighbour distance, the same rule as
    /// [`Self::set_exp`].
    pub fn set_lindh(
        &mut self,
        positions: ArrayView1<f64>,
        z: &[i32],
        ghosts: &[Ghost],
        params: &LindhParams,
    ) -> Result<()> {
        self.set_precon(PreconSpec::Lindh {
            positions,
            z,
            ghosts,
            params,
        })
    }

    /// Install the bonded metric at `positions`.
    ///
    /// The terms are harmonic bonds and angles, Morse bonds, and
    /// harmonic torsions. Unit force constants are a geometric metric.
    /// The hold rule is the one used by [`Self::set_exp`].
    pub fn set_ff(
        &mut self,
        positions: ArrayView1<f64>,
        terms: FfTerms<'_>,
        params: &FfParams,
    ) -> Result<()> {
        self.set_precon(PreconSpec::Ff {
            positions,
            terms,
            params,
        })
    }

    /// Install a scale-normalized Riemannian descriptor pullback metric
    /// \(P(x) = J(x)^\top J(x) + \lambda_{\mathrm{eff}} I_{3N}\) at `positions`.
    ///
    /// Requires the `descriptor` feature (`rgdesc-core`). Rebuilds whenever the
    /// largest atomic move exceeds `0.5 * params.rebuild_radius`.
    #[cfg(feature = "descriptor")]
    pub fn set_descriptor(
        &mut self,
        descriptor: std::sync::Arc<dyn rgdesc_core::Descriptor>,
        positions: ArrayView1<f64>,
        atomic_numbers: Option<Vec<u32>>,
        cell: rgdesc_core::CellSpec,
        params: &crate::precon::DescriptorParams,
    ) -> Result<()> {
        self.set_precon(PreconSpec::Descriptor {
            descriptor,
            positions,
            atomic_numbers,
            cell,
            params,
        })
    }

    /// Install a neighbour list whose geometry arrives on the next step.
    #[cfg(feature = "capi")]
    pub(crate) fn set_exp_deferred(&mut self, mut state: crate::precon::ExpState) {
        if state.threads().is_none()
            && let Some(t) = self.precon_threads
        {
            let _ = state.set_threads(Some(t));
        }
        self.install_slot(Slot::Exp(state));
    }

    /// Install a Lindh list whose geometry arrives on the next step.
    #[cfg(feature = "capi")]
    pub(crate) fn set_lindh_deferred(&mut self, mut state: crate::precon::LindhState) {
        if state.threads().is_none()
            && let Some(t) = self.precon_threads
        {
            let _ = state.set_threads(Some(t));
        }
        self.install_slot(Slot::Lindh(state));
    }

    /// Install an FF list whose geometry arrives on the next step.
    #[cfg(feature = "capi")]
    pub(crate) fn set_ff_deferred(&mut self, mut state: crate::precon::FfState) {
        if state.threads().is_none()
            && let Some(t) = self.precon_threads
        {
            let _ = state.set_threads(Some(t));
        }
        self.install_slot(Slot::Ff(state));
    }

    /// Drop the installed geometry preconditioner.
    pub fn clear_precon(&mut self) {
        self.precon = None;
        self.exp = None;
        self.metric_epoch = self.metric_epoch.wrapping_add(1);
        if let Inner::Lbfgs(solver) = &mut self.inner {
            solver.set_h0(None);
        }
    }

    /// Times nonlinear CG replaced a non-descent direction with `-P^{-1} g`
    /// (or `-g` when no metric is installed).
    #[must_use]
    pub fn nlcg_descent_fallbacks(&self) -> u64 {
        self.nlcg_descent_fallbacks
    }

    /// Energy scale of the installed geometry preconditioner, after
    /// estimation. `None` when no preconditioner is installed or the
    /// scale has not been estimated yet.
    #[must_use]
    pub fn precon_scale(&self) -> Option<f64> {
        self.precon.as_ref().and_then(Slot::scale)
    }

    /// Whether the installed Exp metric still applies at `positions`.
    ///
    /// False when no exponential metric is installed, or when the
    /// preconditioner's rebuild rule wants a new assembly and a new `μ`.
    #[must_use]
    pub fn exp_holds(&self, positions: ArrayView1<f64>) -> bool {
        match &self.precon {
            Some(Slot::Exp(state)) => state.hold(positions),
            _ => false,
        }
    }

    fn refresh_exp<O>(&mut self, obj: &O, x: &Array1<f64>, grad: &Array1<f64>) -> Result<()>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        if self.precon.is_none() {
            return Ok(());
        }
        let grad_fn = |p: ArrayView1<f64>| obj.grad(p);
        let mut rebuilt = false;
        if let Some(state) = &mut self.precon {
            rebuilt = state.refresh(x.view(), grad, grad_fn)?;
        }
        if rebuilt {
            self.metric_epoch = self.metric_epoch.wrapping_add(1);
        }
        let matrix = self.precon.as_ref().and_then(|s| s.metric().cloned());
        #[cfg(feature = "descriptor")]
        let is_descriptor = matches!(self.precon.as_ref(), Some(Slot::Descriptor(_)));
        if let Inner::Lbfgs(solver) = &mut self.inner {
            #[cfg(feature = "descriptor")]
            if is_descriptor {
                solver.set_h0_scaled(matrix);
                return Ok(());
            }
            solver.set_h0(matrix);
        }
        Ok(())
    }

    /// eOn `lbfgs_step`. Newton / RFO need a Hessian on [`Self::step_hess`].
    pub fn set_qn_step(&mut self, step: QnStep) {
        self.qn_step = step;
    }

    /// eOn `lbfgs_accept`. Default is take the clipped step.
    pub fn set_accept(&mut self, accept: Accept) {
        self.accept = accept;
    }

    /// Line search for the line-searched arms on the next [`Self::step`].
    /// A Euclidean session reads it on steepest descent, NLCG, BFGS, Adam,
    /// DIIS, and L-BFGS after [`LbfgsStep::Wolfe`], unless the acceptance
    /// is [`Accept::Step`]. The sphere and Stiefel L-BFGS arm reads it
    /// under [`Accept::Energy`] or [`Accept::Nonmonotone`], and so does the
    /// constrained L-BFGS search. The default eOn L-BFGS step and the
    /// other methods ignore it. Default is strong Wolfe (`c1 = 1e-4`,
    /// `c2 = 0.9`, 20 trials), not [`LineSearch::default`] (Brent).
    pub fn set_linesearch(&mut self, linesearch: LineSearch) {
        self.linesearch = linesearch;
    }

    /// Secant line step for unconstrained session nonlinear CG.
    ///
    /// A positive finite `length` costs one extra gradient per step, at
    /// that distance along the unit search direction. The step is the
    /// one-dimensional Newton step from the two directional derivatives
    /// (Sheppard, Terrell, and Henkelman, J. Chem. Phys. 128, 134106
    /// (2008), <https://doi.org/10.1063/1.2841941>; the same probe as
    /// [`crate::minimize_eon_cg`]). The unit direction has length 1 in
    /// the manifold metric. On a curved session the direction and the
    /// probe are projected onto the tangent space, both gradients are
    /// Riemannian, and each slope is the metric inner product of that
    /// gradient with the retraction velocity. Sphere and Stiefel use the
    /// induced Euclidean metric. After an accepted step the next
    /// direction is `-z + β d` with `z` the preconditioned Riemannian
    /// gradient, and the downhill test uses the same metric.
    ///
    /// A positive curvature does not skip the session caps. The trial is
    /// still clipped by the per-atom cap, or else by the Euclidean cap.
    /// For `f = x^2 / 2` at `x = 1` with probe `1e-6`, the Newton length
    /// is 1. The default per-atom cap of 0.2 leaves the point at 0.8.
    /// Clearing both caps leaves it at 0.
    ///
    /// Curvature that is not positive and finite takes a positive finite
    /// per-atom cap as the coefficient of that unit direction, then the
    /// Euclidean `maxmove` cap, then `istep` times the Euclidean length
    /// of the direction. When that length is not positive and finite,
    /// the step uses the norm of the direction. On a flat kind the unit
    /// direction has Euclidean length 1, so the coefficient is the
    /// Euclidean length of the whole step. That is not the largest-atom
    /// scaling of the trial clip: a step spread across several atoms
    /// moves each atom by less than the cap, while the clip limits the
    /// longest atom (coordinates in threes, leftover coordinates as one
    /// radius). The stored direction drops `istep` and is
    /// `-P^{-1} g + β d`, so Hager and Zhang, Hestenes and Stiefel, and
    /// Dai and Yuan keep the angle of an unscaled direction. A direction
    /// that is not strictly downhill, or a trial the acceptance policy
    /// replaces with the steepest fallback, restarts from unscaled
    /// steepest descent in the installed metric: the next coefficient is
    /// zero, and the stored gradient and direction describe that step.
    ///
    /// A length of zero clears the probe and returns `true`. A negative,
    /// NaN, or infinite length is rejected, leaves any installed probe
    /// in place, and returns `false`. The default is cleared, and that
    /// path is the line search. GROMACS CG, Riemannian CG, and a
    /// constrained session ignore the length. This setter stores it and
    /// other methods do not read it. The C++ `SolverConfig` option and
    /// both Python bindings reject a method that is not nonlinear CG.
    #[must_use]
    pub fn set_cg_probe(&mut self, length: f64) -> bool {
        if length == 0.0 {
            self.cg_probe = None;
            return true;
        }
        if length > 0.0 && length.is_finite() {
            self.cg_probe = Some(length);
            return true;
        }
        false
    }

    /// Set the relative value window of the session's Euclidean line searches.
    /// It replaces the default four-epsilon window under every [`Accept`]
    /// policy and leaves a downhill-rise tolerance already on the session
    /// in place. Manifold searches keep their own acceptance, and the
    /// [`Accept::Energy`] / [`Accept::Nonmonotone`] backtracking of a
    /// step that is not line-searched keeps its absolute `1e-8` rise.
    /// Invalid values leave the session unchanged. Zero permits no rise
    /// through this window.
    pub fn set_objective_roundoff(&mut self, relative: f64) -> bool {
        self.line_options.set_objective_roundoff(relative)
    }

    /// Initial inverse-Hessian scale.
    ///
    /// On L-BFGS this is the fixed scale of [`Self::set_lbfgs_fixed_h0`].
    /// On BFGS it replaces the fresh inverse Hessian with `h0 I`, and
    /// [`Self::forget`] or a refused constrained step restores that
    /// scale. A BFGS matrix that has already been updated keeps its
    /// pairs until then. Other
    /// methods return an error. `h0` must be finite and positive.
    /// Leaving this unset keeps the identity BFGS matrix and the
    /// Nocedal-Wright L-BFGS scale.
    pub fn set_fixed_h0(&mut self, h0: f64) -> Result<()> {
        if !(h0.is_finite() && h0 > 0.0) {
            return Err(Error::InvalidControl {
                what: "h0 must be finite and positive",
            });
        }
        match &mut self.inner {
            Inner::Lbfgs(solver) => {
                solver.fixed_h0 = Some(h0);
                Ok(())
            }
            Inner::Bfgs { h, fresh } => {
                self.bfgs_h0 = Some(h0);
                if *fresh {
                    *h = Array2::<f64>::eye(self.dim) * h0;
                }
                Ok(())
            }
            _ => Err(Error::InvalidControl {
                what: "h0 requires a BFGS or L-BFGS session",
            }),
        }
    }

    /// Run the line search of ASE 3.29 on this BFGS or L-BFGS session.
    ///
    /// The search is `ase.utils.linesearch.LineSearch` as ASE's
    /// `BFGSLineSearch` and `LBFGSLineSearch` call it: it opens at the
    /// unit step, the per-atom cap limits each increment from the
    /// previous trial rather than the whole step, trials stay in
    /// `[1e-8, stpmax]`, and it ends only on ASE's strong-Wolfe test or
    /// one of its warnings. An opening step above `stpmax`, a spent
    /// evaluation budget or a non-finite trial fails the search; there
    /// is no fallback point. The step then leaves `x` where it was and
    /// reports [`StopReason::LineSearchFailed`].
    ///
    /// `c1`, `c2` and the budget are those of the session's
    /// [`LineSearch::Wolfe`]. A step refuses another line-search kind,
    /// [`Accept::Step`], a manifold, constraints, an overlay, a Euclidean
    /// `maxmove`, and on L-BFGS any step but [`LbfgsStep::Wolfe`].
    /// On L-BFGS this call selects that plain Wolfe step and turns the
    /// geometry step off, the same choice the C++ `SolverConfig` apply
    /// path makes for `linesearch="ase"`, so a default L-BFGS session
    /// can step.
    /// The per-atom cap is ASE's `maxstep`: a positive value limits each
    /// increment, and a negative finite value scales and can reverse it,
    /// as ASE does. Zero scales the first increment to zero and then
    /// stops. ASE would scale the next zero increment by `0/0` and
    /// evaluate that non-finite coordinate, and this search does not.
    /// `stpmax` must not be NaN. Any other value is used as ASE uses it, so one below
    /// 1 fails every search. Other methods return an error. Without this
    /// call the session keeps rgmin's own search.
    pub fn set_ase_linesearch(&mut self, stpmax: f64) -> Result<()> {
        if stpmax.is_nan() {
            return Err(Error::InvalidControl {
                what: "ASE stpmax must not be NaN",
            });
        }
        if !matches!(self.inner, Inner::Bfgs { .. } | Inner::Lbfgs(_)) {
            return Err(Error::InvalidControl {
                what: "the ASE line search requires a BFGS or L-BFGS session",
            });
        }
        if matches!(self.inner, Inner::Lbfgs(_)) {
            self.set_lbfgs_step(LbfgsStep::Wolfe)?;
            self.set_geometry_step(false);
        }
        self.ase_search = Some(crate::linesearch::ase::AseSearch { stpmax });
        Ok(())
    }

    /// Refuse a step on which ASE's line search would not run.
    fn check_ase_search(&self) -> Result<()> {
        if self.ase_search.is_none() {
            return Ok(());
        }
        let refuse = |what| Err(Error::InvalidControl { what });
        if !matches!(self.linesearch, LineSearch::Wolfe { .. }) {
            return refuse("the ASE line search takes c1, c2 and its budget from a Wolfe search");
        }
        #[cfg(feature = "highs")]
        let equalities = !self.equalities.is_empty();
        #[cfg(not(feature = "highs"))]
        let equalities = false;
        if self.accept == Accept::Step
            || self.manifold != ManifoldKind::Euclidean
            || self.level_set.is_some()
            || self.constraints.is_some()
            || equalities
            || !matches!(&self.overlay, Overlay::None)
            || self.has_coordinate_box()
        {
            return refuse(
                "the ASE line search runs only on an unconstrained Euclidean session \
                 with energy acceptance",
            );
        }
        if self.control.maxmove_cap().is_some() {
            return refuse(
                "the ASE line search limits increments by the per-atom cap, not maxmove",
            );
        }
        if matches!(self.inner, Inner::Lbfgs(_))
            && (!matches!(self.lbfgs_step(), LbfgsStep::Wolfe)
                || self.geometry_step == Some(true)
                || self.use_lbfgs_burdakov())
        {
            return refuse("the ASE line search on L-BFGS requires the plain Wolfe step");
        }
        Ok(())
    }

    /// The configured line search.
    pub fn linesearch(&self) -> LineSearch {
        self.linesearch
    }

    /// Dimension of the session's coordinate vector.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Gradient evaluations charged to this session.
    ///
    /// A forward-difference Hessian-vector product costs one gradient
    /// inside the product and is counted by [`Self::hvp_calls`], not
    /// here. Both counters accumulate for the life of the session.
    /// [`Self::forget`] does not clear them.
    pub fn gradient_calls(&self) -> usize {
        self.gradient_calls
    }

    /// Hessian-vector products charged to this session.
    ///
    /// An analytic product is one call. A finite-difference product is
    /// one extra gradient and is still one product here, so a harness
    /// can charge `gradient_calls + hvp_calls` force evaluations on
    /// this path and `n` force evaluations per dense Hessian elsewhere.
    pub fn hvp_calls(&self) -> usize {
        self.hvp_calls
    }

    /// Euclidean cap applied on the next [`Self::step`].
    ///
    /// A positive finite value is the step limit and the per-atom default
    /// stays off, unless [`Self::set_atom_maxmove`] was called. Zero and
    /// NaN keep the defaults. A negative or infinite value turns every cap
    /// off, the per-atom cap included whether it is the default or one set
    /// by [`Self::set_atom_maxmove`]. An L-BFGS session that steps with the
    /// eOn cap returns to [`crate::EON_MAX_MOVE`].
    pub fn set_maxmove(&mut self, maxmove: f64) {
        // A negative or infinite value is stored so that the per-atom
        // default stays off; every length read takes only a positive
        // finite cap. NaN is not a length and keeps the defaults.
        self.control.maxmove = if maxmove == 0.0 || maxmove.is_nan() {
            None
        } else {
            Some(maxmove)
        };
        let off = self
            .control
            .maxmove
            .is_some_and(|cap| cap < 0.0 || cap.is_infinite());
        if off {
            self.atom_maxmove_set = false;
        }
        self.apply_default_atom_cap();
        if off && let Inner::Lbfgs(solver) = &mut self.inner {
            match &mut solver.step {
                LbfgsStep::Capped { max_atom } | LbfgsStep::Scaled { max_atom } => {
                    *max_atom = crate::EON_MAX_MOVE;
                }
                LbfgsStep::Wolfe => {}
            }
        }
    }

    /// Per-atom length of the eOn or scaled L-BFGS step.
    ///
    /// Infinity is no limit. A cleared [`Self::set_atom_maxmove`] stores that,
    /// and a negative or infinite Euclidean cap does the same when the
    /// setter was never called. A session that never called the setter
    /// keeps the length stored on the step, which is the eOn default.
    fn motion_cap(&self) -> Result<f64> {
        match self.lbfgs_step() {
            LbfgsStep::Capped { max_atom } | LbfgsStep::Scaled { max_atom }
                if max_atom > 0.0 && !max_atom.is_nan() =>
            {
                if !self.atom_maxmove_set
                    && matches!(self.control.maxmove, Some(cap) if cap < 0.0 || cap.is_infinite())
                {
                    Ok(f64::INFINITY)
                } else {
                    Ok(max_atom)
                }
            }
            _ => Err(Error::LbfgsCap {
                what: "the cap is not positive",
            }),
        }
    }

    /// The unclipped trial leaves the wide box [`Oracle::unbounded`] builds.
    ///
    /// A tighter objective end still clips onto its wall. A session
    /// coordinate box clips as well, so that case is not a refusal.
    fn crosses_objective_box(
        coordinate_box: bool,
        low: ArrayView1<f64>,
        high: ArrayView1<f64>,
        trial: ArrayView1<f64>,
    ) -> bool {
        if coordinate_box {
            return false;
        }
        // An end is wide when it is at or beyond the box `Oracle::unbounded`
        // builds, or when that side has no finite end. A trial strictly
        // past a wide finite end, and a non-finite trial on a wide side,
        // would otherwise be accepted on the wall.
        let past_wide = |t: f64, end: f64, low_side: bool| {
            let wide = if low_side {
                (end.is_infinite() && end.is_sign_negative()) || end <= crate::oracle::UNBOUNDED_LO
            } else {
                (end.is_infinite() && end.is_sign_positive()) || end >= crate::oracle::UNBOUNDED_HI
            };
            if !wide {
                return false;
            }
            if !t.is_finite() {
                return true;
            }
            if !end.is_finite() {
                return false;
            }
            if low_side { t < end } else { t > end }
        };
        trial
            .iter()
            .zip(low.iter())
            .zip(high.iter())
            .any(|((&t, &lo), &hi)| past_wide(t, lo, true) || past_wide(t, hi, false))
    }

    /// eOn `maxAtomMotionAppliedV`. Preferred over the Euclidean cap.
    ///
    /// A fresh Cartesian session holds [`crate::DEFAULT_ATOM_MAXMOVE`]
    /// when `Method::installs_default_atom_cap` is set. BFGS, dogleg,
    /// and FIRE 2.0 start without that cap. A positive `maxmove`
    /// replaces the value in force. A non-positive or non-finite value
    /// clears the cap. A cleared cap is no cap: an L-BFGS session does
    /// not put the default eOn length back. A session that never calls
    /// this keeps that default. The ASE line search still reads a finite
    /// non-positive value as ASE's `maxstep`. FIRE, FIRE 2.0 and
    /// quick-min refuse a trial that leaves the wide box an unbounded
    /// objective uses. A tighter objective box still clips, and a
    /// coordinate box set on the session still clips.
    pub fn set_atom_maxmove(&mut self, maxmove: f64) {
        self.atom_maxmove_set = true;
        self.atom_maxmove_request = Some(maxmove).filter(|cap| cap.is_finite());
        self.atom_maxmove = self
            .atom_maxmove_request
            .filter(|cap| crate::step::binding(*cap));
        if let Inner::Lbfgs(solver) = &mut self.inner {
            // None is a cleared cap. Infinity is no length limit.
            let cap = self.atom_maxmove.unwrap_or(f64::INFINITY);
            match &mut solver.step {
                LbfgsStep::Capped { max_atom } | LbfgsStep::Scaled { max_atom } => {
                    *max_atom = cap;
                }
                LbfgsStep::Wolfe => {}
            }
        }
        if self.steps == 0 {
            self.reset_sr_radius();
        }
        self.sync_mdmin_cap();
    }

    /// Copy the session per-atom cap onto an MDMin stepper. `None` leaves
    /// that displacement unscaled.
    fn sync_mdmin_cap(&mut self) {
        if let Overlay::MdMin(state) = &mut self.overlay {
            state.maxstep = self.atom_maxmove;
        }
    }

    /// ASE 3.29 ODE12r: `rtol` and the extrapolate-3 step length. The
    /// opening step is then taken from the force infinity norm. A
    /// non-positive or non-finite `rtol` is refused, and so is a session
    /// that is not ODE12r.
    pub fn configure_ode12r_ase(&mut self, rtol: f64) -> Result<()> {
        if !(rtol.is_finite() && rtol > 0.0) {
            return Err(Error::Ode12r {
                what: "rtol must be finite and positive",
            });
        }
        match &mut self.overlay {
            Overlay::Ode12r(state) => {
                let applied = state.configure_ase(rtol);
                if applied {
                    Ok(())
                } else {
                    Err(Error::Ode12r {
                        what: "rtol must be finite and positive",
                    })
                }
            }
            _ => Err(Error::Ode12r {
                what: "ASE settings apply to an ODE12r session",
            }),
        }
    }

    /// Per-atom cap a line search should apply.
    ///
    /// Every method but the ASE search treats a non-positive request as
    /// no cap. That search is ASE's `maxstep` and scales the request.
    fn search_atom_cap(&self) -> Option<f64> {
        if self.ase_search.is_some() && self.atom_maxmove_set {
            self.atom_maxmove_request.filter(|cap| cap.is_finite())
        } else {
            self.atom_maxmove
        }
    }

    /// Capped Cartesian L-BFGS takes the geometry step: eOn's L-BFGS
    /// with a finite-difference or `sy/yy` initial inverse curvature, a
    /// reset on negative curvature, on a step past the per-atom cap or
    /// against the force, and an energy test with at most ten halvings.
    /// Off, the per-atom cap only clips the two-loop trial and the NEB
    /// guards of [`Self::set_lbfgs_neb_guards`] apply. Needs [`Self::set_atom_maxmove`].
    /// Unset, a Wolfe session with an explicit per-atom cap takes this
    /// step; off keeps its strong Wolfe search under the cap.
    /// [`Self::set_lbfgs_step`] unsets it.
    pub fn set_geometry_step(&mut self, on: bool) {
        self.geometry_step = Some(on);
    }

    /// eOn `lbfgs_project_rigid`.
    ///
    /// Nonzero selects [`RigidMode::Auto`] and declares a molecule, so a
    /// host that also set the axis mask drops rotations on a cell. Zero
    /// forces the Euclidean path off. A quotient manifold still projects.
    pub fn set_project_rigid(&mut self, enabled: bool) {
        self.set_rigid_mode(if enabled {
            RigidMode::Auto
        } else {
            RigidMode::Off
        });
    }

    /// `Off`, `Auto`, `Translation`, or `TranslationRotation`.
    ///
    /// `Auto` declares a molecule: translation and rotation when no axis is
    /// periodic, translation on the periodic axes otherwise. Frozen
    /// coordinates keep the combinations that do not move them. Broken
    /// axes are a host mask, not a field vector.
    /// A bare Euclidean session stays off until something declares it.
    pub fn set_rigid_mode(&mut self, mode: RigidMode) {
        self.rigid_before_pbc = None;
        self.rigid_mode = mode;
        self.project_rigid = mode != RigidMode::Off;
        if mode == RigidMode::Off {
            self.rigid_forced_off = true;
            self.rigid_declared = false;
        } else {
            self.rigid_forced_off = false;
            self.rigid_declared = true;
        }
    }

    /// Cartesian mass inner product `sum m_i u_i · v_i`.
    ///
    /// Turns the mass-weighted chart off. A raw force should leave this false.
    pub fn set_rigid_mass_metric(&mut self, enabled: bool) {
        self.mass_metric = enabled;
        if enabled {
            self.mass_weighted_coords = false;
        }
    }

    /// Coordinates are `q_i = sqrt(m_i) x_i`. The metric is Euclidean.
    ///
    /// Turns the Cartesian mass metric off. The two switches are not both on.
    pub fn set_rigid_mass_weighted(&mut self, enabled: bool) {
        self.mass_weighted_coords = enabled;
        if enabled {
            self.mass_metric = false;
            self.declare_molecule();
        }
    }

    /// Periodic axes. Any true axis drops rotations and keeps only those
    /// translations. This replaces the single bit from [`Self::set_periodic`].
    /// Clearing every axis undoes a declaration the axes alone made.
    pub fn set_pbc_axes(&mut self, x: bool, y: bool, z: bool) {
        self.pbc = [x, y, z];
        self.periodic = x || y || z;
        if self.periodic {
            let before = self.rigid_before_pbc.or_else(|| {
                (!self.rigid_declared).then_some((
                    self.rigid_mode,
                    self.project_rigid,
                    self.rigid_declared,
                    self.rigid_forced_off,
                ))
            });
            self.declare_molecule();
            self.rigid_before_pbc = before;
        } else if let Some((mode, project, declared, forced_off)) = self.rigid_before_pbc.take() {
            self.rigid_mode = mode;
            self.project_rigid = project;
            self.rigid_declared = declared;
            self.rigid_forced_off = forced_off;
        }
    }

    /// Length `3N`. A nonzero byte freezes that coordinate. The step
    /// leaves its bits unchanged, and a stop scores the other
    /// coordinates only. The basis is the rigid combinations that are
    /// already zero there. Empty clears the mask.
    pub fn set_frozen(&mut self, frozen: &[u8]) {
        if self.frozen.as_deref().unwrap_or_default() != frozen
            && let Inner::Pso { swarm, .. } = &mut self.inner
        {
            // Particles have no velocity along a frozen coordinate, so a
            // swarm that outlives its mask would never search a freed one.
            *swarm = None;
        }
        if frozen.is_empty() {
            self.frozen = None;
            return;
        }
        self.frozen = Some(frozen.to_vec());
        self.declare_molecule();
    }

    /// Active mask for a vector of length `n`. The chart of a weighted
    /// product rescales each coordinate by itself, so the same bytes name
    /// the frozen coordinates there.
    fn frozen_mask(&self, n: usize) -> Option<crate::frozen::FrozenMask<'_>> {
        crate::frozen::FrozenMask::new(self.frozen.as_deref(), n)
    }

    /// Whether coordinate `k` is frozen.
    fn frozen_slot(&self, k: usize) -> bool {
        crate::frozen::FrozenMask::holds(self.frozen.as_deref(), k)
    }

    /// Put the frozen bits of `origin` back on `x`, the report and the cache.
    ///
    /// A retraction and a rounding error both write a frozen coordinate.
    /// The caller handed those bits in, and the next step reads them from
    /// the cache, so both copies keep them.
    fn pin_frozen(&mut self, origin: &Array1<f64>, x: &mut Array1<f64>, report: &mut Report) {
        if self.frozen_mask(origin.len()).is_none() {
            return;
        }
        let Some(bytes) = self.frozen.clone() else {
            return;
        };
        let Some(mask) = crate::frozen::FrozenMask::new(Some(&bytes), origin.len()) else {
            return;
        };
        mask.restore(origin, x);
        mask.restore(origin, &mut report.coords);
        if let Some(pos) = &mut self.last_pos {
            mask.restore(origin, pos);
        }
    }

    /// Axes that are not symmetries. The library does not infer them
    /// from a force or a field. Any set bit declares a molecule.
    pub fn set_broken_axes(
        &mut self,
        trans_x: bool,
        trans_y: bool,
        trans_z: bool,
        rot_x: bool,
        rot_y: bool,
        rot_z: bool,
    ) {
        self.broken_translation = [trans_x, trans_y, trans_z];
        self.broken_rotation = [rot_x, rot_y, rot_z];
        if trans_x || trans_y || trans_z || rot_x || rot_y || rot_z {
            self.declare_molecule();
        }
    }

    /// Rotation about `(x, y, z)` that stays a rigid motion when a periodic
    /// cell has dropped the coordinate rotations. A wire along `(1, 1, 1)`
    /// is that axis. A zero or non-finite vector clears it.
    pub fn set_rigid_rotation_axis(&mut self, x: f64, y: f64, z: f64) {
        let axis = [x, y, z];
        let n = crate::vecops::nrm2_scaled(&axis);
        self.rigid_axis = (n > 0.0 && n.is_finite()).then_some(axis);
        self.rigid_ws.set_kept_rotation(self.rigid_axis);
        if self.rigid_axis.is_some() {
            self.declare_molecule();
        }
    }

    fn declare_molecule(&mut self) {
        self.rigid_before_pbc = None;
        self.rigid_declared = true;
        self.rigid_forced_off = false;
        if self.rigid_mode == RigidMode::Off {
            self.rigid_mode = RigidMode::Auto;
        }
        self.project_rigid = true;
    }

    /// Periodic cell. Sella leaves `proj_rot` off; the quotient is \(R^{3N}/T(3)\).
    ///
    /// Nonzero is [`Self::set_pbc_axes`]`(true, true, true)` and declares
    /// the molecule. Zero clears the three axes and undoes that
    /// declaration unless something else declared the molecule since.
    pub fn set_periodic(&mut self, periodic: bool) {
        self.set_pbc_axes(periodic, periodic, periodic);
    }

    /// Embedded manifold for project / retract / transport.
    ///
    /// A [`ManifoldKind::Product`] with a weight other than one steps in
    /// its metric chart, [`crate::manifold::ProductManifold::chart`]. Points,
    /// gradients and reports stay in the coordinates of the factors; the
    /// chart only changes the inner product every method measures in to the
    /// weighted product metric. Settings that read raw coordinates as atoms
    /// or boxes (the exponential preconditioner, the Lindh model, rigid
    /// projection of the whole vector, the HiGHS box) refuse such a product
    /// with [`Error::ProductChart`]. Steps refuse a product with a
    /// [`crate::manifold::TangentMetric`] with
    /// [`Error::ProductTangentMetric`]; [`crate::rtr::minimize_rtr`] runs
    /// in its metric.
    pub fn set_manifold(&mut self, kind: ManifoldKind) {
        let kind = match (kind, self.factor_shape) {
            (ManifoldKind::Grassmann, Some((n, p))) => ManifoldKind::GrassmannP { n, p },
            (other, _) => other,
        };
        let (kind, chart) = chart::chart_form(kind);
        if kind != self.manifold || chart != self.chart {
            self.forget();
            self.tangent = TangentModel::default();
            self.chart_seen = None;
        }
        self.manifold = kind;
        self.chart = chart;
        self.apply_default_atom_cap();
    }

    /// Weighted product of `factors`, \(g = \sum_i w_i g_i\).
    /// See [`crate::manifold::ProductManifold::new`] and
    /// [`Self::set_manifold`].
    pub fn set_product<I>(&mut self, factors: I) -> Result<()>
    where
        I: IntoIterator<Item = crate::manifold::ProductFactor>,
    {
        self.set_manifold(ManifoldKind::product(factors)?);
        Ok(())
    }

    /// `count` copies of `factor`, each of packed length `block`, with
    /// unit weights. manopt `powermanifold`. Returns `false`, keeping the
    /// manifold, when `factor` does not fit `block`. MwRigid copies read
    /// [`Self::set_masses`] as one molecule reused on every copy or as
    /// every copy's masses in order. Any other non-empty table is an error.
    pub fn set_power(&mut self, factor: ManifoldKind, block: usize, count: usize) -> bool {
        match ManifoldKind::power(factor, block, count) {
            Ok(kind) => {
                self.set_manifold(kind);
                true
            }
            Err(_) => false,
        }
    }

    /// Stiefel \(\mathrm{St}(n,p)\). `p = 1` is the sphere packing.
    /// `p > 1` is column-major, length `n*p`.
    pub fn set_stiefel(&mut self, n: usize, p: usize) {
        self.set_manifold(ManifoldKind::stiefel(n, p));
    }

    /// Real Grassmann `Gr(n,p)`, packed column-major.
    pub fn set_grassmann(&mut self, n: usize, p: usize) {
        self.set_manifold(ManifoldKind::GrassmannP { n, p });
    }

    /// Oblique \(\mathrm{OB}(n,m)\): product of `m` unit spheres in `R^n`.
    /// Packed column-major, length `n*m`.
    pub fn set_oblique(&mut self, n: usize, m: usize) {
        self.set_manifold(ManifoldKind::Oblique { n, m });
    }

    /// Product of `n` unit-modulus complex numbers. Packed length `2 n`.
    pub fn set_complex_circle(&mut self, n: usize) {
        self.set_manifold(ManifoldKind::ComplexCircle { n });
    }

    /// Complex Euclidean \(\mathbb{C}^n\). Packed interleaved, length `2 n`.
    pub fn set_euclidean_complex(&mut self, n: usize) {
        self.set_manifold(ManifoldKind::EuclideanComplex { n });
    }

    /// Singleton of packed length `n`. manopt `constantfactory`.
    pub fn set_constant(&mut self, n: usize) {
        self.set_manifold(ManifoldKind::Constant { n });
    }

    /// Doubly-stochastic n-by-n, packed length `n^2`.
    /// manopt `multinomialdoublystochasticfactory`.
    pub fn set_multinomial_ds(&mut self, n: usize) {
        self.set_manifold(ManifoldKind::MultinomialDoublyStochastic { n });
    }

    /// Symmetric doubly-stochastic n-by-n, packed length `n^2`.
    /// manopt `multinomialsymmetricfactory`.
    pub fn set_multinomial_sym(&mut self, n: usize) {
        self.set_manifold(ManifoldKind::MultinomialSymmetric { n });
    }

    /// Complex unit sphere in \(\mathbb{C}^n\). Packed interleaved,
    /// length `2 n`. manopt `spherecomplexfactory`.
    pub fn set_sphere_complex(&mut self, n: usize) {
        self.set_manifold(ManifoldKind::SphereComplex { n });
    }

    /// Positive orthant of packed length `n`. manopt `positivefactory`.
    pub fn set_positive(&mut self, n: usize) {
        self.set_manifold(ManifoldKind::Positive { n });
    }

    /// Centered `m x n` matrices, packed row-major `m n`.
    /// manopt `centeredmatrixfactory`. `rows = false` centers
    /// columns (`X 1 = 0`).
    pub fn set_centered_matrix(&mut self, m: usize, n: usize, rows: bool) {
        self.set_manifold(ManifoldKind::CenteredMatrix { m, n, rows });
    }

    /// Set Gr(n,p); a zero dimension clears the optional factor shape.
    pub fn set_factor_shape(&mut self, n: usize, p: usize) {
        let next = if n == 0 || p == 0 { None } else { Some((n, p)) };
        if next != self.factor_shape {
            self.forget();
        }
        self.factor_shape = next;
        if matches!(
            self.manifold,
            ManifoldKind::Grassmann | ManifoldKind::GrassmannP { .. }
        ) {
            self.manifold = match next {
                Some((n, p)) => ManifoldKind::GrassmannP { n, p },
                None => ManifoldKind::Grassmann,
            };
        }
    }

    /// Complex unitary U(n), packed interleaved row-major.
    pub fn set_unitary(&mut self, n: usize) {
        self.set_manifold(ManifoldKind::unitary(n));
    }

    /// Per-atom masses for [`ManifoldKind::MwRigid`] (Page–McIver / Eckart).
    ///
    /// Empty clears them (unit mass). A product of [`ManifoldKind::MwRigid`]
    /// factors accepts one molecule reused on every factor of that atom
    /// count, or the masses of every factor in order. Any other non-empty
    /// table is [`Error::MassCount`] and the stored table stays as it was.
    /// A session with no `MwRigid` factor accepts one mass per atom of the
    /// whole vector.
    ///
    /// The count belongs to the manifold, so set the manifold first. When a
    /// later manifold needs another count, a step returns
    /// [`Error::MassCount`] until a fitting or an empty table is set.
    pub fn set_masses(&mut self, masses: Array1<f64>) -> Result<()> {
        if masses.is_empty() {
            self.masses = None;
            return Ok(());
        }
        if !self.masses_fit(masses.len()) {
            return Err(Error::MassCount {
                got: masses.len(),
                dim: self.dim,
            });
        }
        self.masses = Some(masses);
        Ok(())
    }

    /// `true` when `n_mass` is one mass per atom for this session.
    fn masses_fit(&self, n_mass: usize) -> bool {
        match &self.manifold {
            ManifoldKind::Product(product) => {
                let atoms: Vec<usize> = product
                    .kinds()
                    .filter(|(kind, _)| matches!(kind, ManifoldKind::MwRigid))
                    .map(|(_, range)| range.len() / 3)
                    .collect();
                if atoms.is_empty() {
                    return n_mass.checked_mul(3) == Some(self.dim);
                }
                let total = atoms.iter().sum::<usize>();
                n_mass == total || atoms.iter().all(|count| *count == n_mass)
            }
            _ => n_mass.checked_mul(3) == Some(self.dim),
        }
    }

    /// Al-Baali extra-updates on the newest L-BFGS pair. No effect: a
    /// replayed newest pair leaves the BFGS map unchanged (see
    /// [`Lbfgs::extra_updates`]).
    pub fn set_extra_updates(&mut self, extra: usize) {
        if let Inner::Lbfgs(solver) = &mut self.inner {
            solver.extra_updates = extra;
        }
    }

    /// Li-Fukushima cautious pair filter. `eps <= 0` disables it.
    pub fn set_cautious(&mut self, eps: f64, alpha: f64) {
        if let Inner::Lbfgs(solver) = &mut self.inner {
            solver.cautious_eps = eps;
            solver.cautious_alpha = alpha;
        }
    }

    /// Enable the opt-in direct NEB guards and empty-memory scale 0.01.
    /// Other methods ignore this setting. Disabling restores scale one.
    pub fn set_lbfgs_neb_guards(&mut self, enabled: bool) {
        if let Inner::Lbfgs(solver) = &mut self.inner {
            if solver.curvature_reset != enabled {
                solver.forget();
            }
            solver.distance_reset = enabled;
            solver.angle_reset = enabled;
            solver.curvature_reset = enabled;
            solver.inverse_curvature = if enabled { 0.01 } else { 1.0 };
        }
    }

    /// HiGHS feasible-set step. No-op unless this build has `highs`.
    pub fn set_highs(&mut self, enabled: bool) {
        #[cfg(not(feature = "highs"))]
        let _ = enabled;
        #[cfg(feature = "highs")]
        {
            self.highs = enabled;
            if let Inner::Lbfgs(solver) = &mut self.inner {
                solver.highs_options = self.highs_options;
                solver.highs = if enabled {
                    Some(crate::HighsStep {
                        trust: self
                            .highs_trust
                            .or(self.atom_maxmove)
                            .or(self.control.maxmove_cap()),
                        lo: None,
                        hi: None,
                        equalities: self.equalities.clone(),
                        center_axes: None,
                    })
                } else {
                    None
                };
            }
        }
    }

    /// Select a HiGHS engine. Returns false when the feature is absent.
    pub fn set_highs_solver(&mut self, solver: crate::HighsSolverKind) -> bool {
        #[cfg(feature = "highs")]
        {
            self.highs_options.solver = solver;
            self.set_highs(self.highs);
            true
        }
        #[cfg(not(feature = "highs"))]
        {
            let _ = solver;
            false
        }
    }

    /// Select a HiGHS crossover policy. Returns false when the feature is absent.
    pub fn set_highs_crossover(&mut self, crossover: crate::HighsCrossover) -> bool {
        #[cfg(feature = "highs")]
        {
            self.highs_options.crossover = crossover;
            self.set_highs(self.highs);
            true
        }
        #[cfg(not(feature = "highs"))]
        {
            let _ = crossover;
            false
        }
    }

    /// Seconds one HiGHS solve may run, or `None` to keep each solve's
    /// default.
    ///
    /// Left as `None`, the L-BFGS projection QP has no wall-clock limit and
    /// stops on a fixed iteration budget, and the feasible step QP, Hessian
    /// or not, stops after 1.0 s. A value adds a wall-clock limit to the
    /// projection QP and replaces the feasible step limit.
    ///
    /// Returns false, and leaves the limit as it was, when this build has no
    /// `highs` feature or `seconds` is not a finite positive number. A solve
    /// that reaches the limit is counted in [`Self::highs_timeouts`] when
    /// the step can go on without it, and is [`Error::HighsTimedOut`] when
    /// it cannot. A projection QP that uses up its iteration budget is
    /// [`Error::HighsIterationLimit`].
    pub fn set_highs_time_limit(&mut self, seconds: Option<f64>) -> bool {
        #[cfg(feature = "highs")]
        {
            if seconds.is_some_and(|limit| !limit.is_finite() || limit <= 0.0) {
                return false;
            }
            self.highs_options.time_limit = seconds;
            self.set_highs(self.highs);
            true
        }
        #[cfg(not(feature = "highs"))]
        {
            let _ = seconds;
            false
        }
    }

    /// Hessian steps whose HiGHS solve reached its time limit.
    ///
    /// Each one fell back to the shifted Newton, RFO or L-BFGS step the
    /// session takes without HiGHS, so the direction did not come from the
    /// bounded QP. The acceptance rule still applies its own step cap.
    /// Always zero in a build without `highs`.
    #[must_use]
    pub fn highs_timeouts(&self) -> usize {
        #[cfg(feature = "highs")]
        {
            self.highs_timeouts
        }
        #[cfg(not(feature = "highs"))]
        {
            0
        }
    }

    /// Set or clear a host callback. Returns false when HiGHS is absent.
    pub fn set_highs_callback(&mut self, callback: Option<crate::HighsCallback>) -> bool {
        #[cfg(feature = "highs")]
        {
            self.highs_options.callback = callback;
            self.set_highs(self.highs);
            true
        }
        #[cfg(not(feature = "highs"))]
        {
            let _ = callback;
            false
        }
    }

    /// Per-coordinate box. Empty or missing sides are unbounded; length one broadcasts.
    /// Bounds are enforced when HiGHS constraints are enabled.
    pub fn set_box(&mut self, lo: Option<Vec<f64>>, hi: Option<Vec<f64>>) -> bool {
        #[cfg(not(feature = "highs"))]
        {
            let _ = (lo, hi);
            false
        }
        #[cfg(feature = "highs")]
        {
            self.box_lo = lo;
            self.box_hi = hi;
            true
        }
    }

    /// L-infinity trust radius on the constrained model step.
    /// Non-positive or non-finite radii disable the radius.
    pub fn set_trust(&mut self, radius: f64) -> bool {
        #[cfg(not(feature = "highs"))]
        {
            let _ = radius;
            false
        }
        #[cfg(feature = "highs")]
        {
            self.highs_trust = (radius > 0.0 && radius.is_finite()).then_some(radius);
            self.set_highs(self.highs);
            true
        }
    }

    /// Alias for [`Self::set_trust`], with the same radius and feature contract.
    pub fn set_highs_trust(&mut self, radius: f64) -> bool {
        self.set_trust(radius)
    }

    /// Append a sparse linear equality on the model and accepted displacement.
    /// A line search or retraction that violates a row returns `Error::Highs`,
    /// restores the starting point, and clears method memory. The residual
    /// tolerance is 1e-7 in row units plus floating-point summation error.
    /// Reject non-finite coefficients and indices outside the session dimension.
    pub fn add_equality(&mut self, coefficients: Vec<(usize, f64)>, rhs: f64) -> bool {
        #[cfg(not(feature = "highs"))]
        {
            let _ = (coefficients, rhs);
            false
        }
        #[cfg(feature = "highs")]
        {
            if !rhs.is_finite()
                || coefficients
                    .iter()
                    .any(|(k, a)| *k >= self.dim || !a.is_finite())
            {
                return false;
            }
            self.equalities.push((coefficients, rhs));
            self.set_highs(self.highs);
            true
        }
    }

    /// Remove every model-step equality.
    pub fn clear_equalities(&mut self) -> bool {
        #[cfg(not(feature = "highs"))]
        {
            false
        }
        #[cfg(feature = "highs")]
        {
            self.equalities.clear();
            self.set_highs(self.highs);
            true
        }
    }

    fn has_equalities(&self) -> bool {
        #[cfg(feature = "highs")]
        {
            !self.equalities.is_empty()
        }
        #[cfg(not(feature = "highs"))]
        {
            false
        }
    }

    fn has_coordinate_box(&self) -> bool {
        #[cfg(feature = "highs")]
        {
            self.highs && (self.box_lo.is_some() || self.box_hi.is_some())
        }
        #[cfg(not(feature = "highs"))]
        {
            false
        }
    }

    /// Whether [`Self::step`] and [`Self::step_hess`] project onto the
    /// session box. Distance constraints and Newton-CG never read it.
    #[cfg(feature = "highs")]
    fn boxes_steps(&self) -> bool {
        self.has_coordinate_box()
            && self.constraints.is_none()
            && !matches!(self.inner, Inner::NewtonCg { .. } | Inner::NewtonPcg { .. })
    }

    /// The box a step on a `dim`-coordinate objective with `bounds` keeps
    /// its iterate in: `bounds` met with the session box where a step
    /// projects onto it. Movement is read against this box, so a
    /// projection is no move.
    fn step_bounds<'b>(
        &self,
        bounds: &'b eindir_core::Bounds<f64>,
        dim: usize,
    ) -> Result<std::borrow::Cow<'b, eindir_core::Bounds<f64>>> {
        #[cfg(feature = "highs")]
        if self.boxes_steps() {
            return crate::box_objective::session_box(
                bounds,
                dim,
                self.box_lo.as_deref(),
                self.box_hi.as_deref(),
            )
            .map(std::borrow::Cow::Owned);
        }
        #[cfg(not(feature = "highs"))]
        let _ = dim;
        Ok(std::borrow::Cow::Borrowed(bounds))
    }

    fn note_bounds(&mut self, bounds: &eindir_core::Bounds<f64>) {
        if self.box_stationarity() {
            self.bound_low = Some(bounds.low.clone());
            self.bound_high = Some(bounds.high.clone());
        }
    }

    fn box_stationarity(&self) -> bool {
        self.has_coordinate_box()
            && self.manifold == ManifoldKind::Euclidean
            && self.removal_mode() == RigidMode::Off
            && !self.has_equalities()
    }

    /// Stationarity of `grad` at `x`, in [`Self::stop_norm`].
    ///
    /// A Euclidean session with a coordinate box and no other constraint
    /// measures the projected gradient `grad.clamp(x - hi, x - lo)`.
    fn stationarity_norm(&self, x: &Array1<f64>, grad: &Array1<f64>) -> f64 {
        self.stationarity_norm_in(x, grad, self.bound_low.as_ref(), self.bound_high.as_ref())
    }

    fn stationarity_norm_in(
        &self,
        x: &Array1<f64>,
        grad: &Array1<f64>,
        bound_low: Option<&Array1<f64>>,
        bound_high: Option<&Array1<f64>>,
    ) -> f64 {
        let gromacs_max_atom = matches!(
            self.overlay,
            Overlay::GromacsSteep(_) | Overlay::GromacsCg(_) | Overlay::GromacsLbfgs(_)
        ) && self.stop_norm == StopNorm::MaxAtom;
        // A frozen coordinate is not part of the stop. Score a copy with
        // those slots zero.
        let mask = self.frozen_mask(grad.len());
        let stored;
        let grad = if let Some(mask) = &mask {
            let mut cleared = grad.clone();
            mask.clear(&mut cleared);
            stored = cleared;
            &stored
        } else {
            grad
        };
        let score = |g: ArrayView1<f64>| {
            if gromacs_max_atom {
                max_atom_norm_stable(g)
            } else {
                self.stop_norm_of(g)
            }
        };
        if self.box_stationarity()
            && let (Some(lo), Some(hi)) = (bound_low, bound_high)
        {
            let mut projected = Array1::zeros(x.len());
            for k in 0..x.len() {
                let lo_k = lo.get(k).copied().unwrap_or(f64::NEG_INFINITY);
                let hi_k = hi.get(k).copied().unwrap_or(f64::INFINITY);
                if !(x[k].is_finite() && grad[k].is_finite() && lo_k <= x[k] && x[k] <= hi_k) {
                    return f64::INFINITY;
                }
                // Distance clipping retains gradients smaller than an ulp of x.
                projected[k] = grad[k].clamp(x[k] - hi_k, x[k] - lo_k);
            }
            if let Some(mask) = &mask {
                mask.clear(&mut projected);
            }
            return score(projected.view());
        }
        score(grad.view())
    }

    fn noted_free_len(&self) -> usize {
        if self.box_stationarity()
            && let (Some(lo), Some(hi)) = (&self.bound_low, &self.bound_high)
        {
            let n = self.dim.min(lo.len()).min(hi.len());
            return (0..n)
                .filter(|&k| hi[k] > lo[k] && !self.frozen_slot(k))
                .count();
        }
        (0..self.dim).filter(|&k| !self.frozen_slot(k)).count()
    }

    fn finish(
        &self,
        value: f64,
        x: &Array1<f64>,
        grad: &Array1<f64>,
        grad_norm: f64,
        status: crate::report::Status,
    ) -> Report {
        Report {
            value,
            coords: if self.brief {
                Array1::zeros(0)
            } else {
                x.clone()
            },
            steps: self.steps,
            grad_norm,
            stop_norm: self.stop_norm,
            grad: Some(grad.clone()),
            status,
            reason: None,
            evals: self.evals,
            converged: self.control.converged(grad_norm),
        }
    }

    fn report(&self, value: f64, x: &Array1<f64>, grad: &Array1<f64>) -> Report {
        let grad_norm = self.stationarity_norm(x, grad);
        let status = self.control.classify(grad_norm, self.noted_free_len());
        self.finish(value, x, grad, grad_norm, status)
    }

    /// Coordinates the stationarity measure runs over.
    ///
    /// A coordinate box drops entries whose bounds have no width. Every
    /// other path uses the length of the horizontal or projected gradient,
    /// which is the session dimension.
    pub(crate) fn free_len(&self, bounds: &eindir_core::Bounds<f64>) -> usize {
        if self.has_coordinate_box()
            && self.manifold == ManifoldKind::Euclidean
            && self.removal_mode() == RigidMode::Off
            && !self.has_equalities()
        {
            let n = self.dim.min(bounds.low.len()).min(bounds.high.len());
            return (0..n)
                .filter(|&k| bounds.high[k] > bounds.low[k] && !self.frozen_slot(k))
                .count();
        }
        (0..self.dim).filter(|&k| !self.frozen_slot(k)).count()
    }

    /// Active Eckart mode. Quotient manifolds project even when the
    /// Euclidean flag is off. A bare Euclidean session does not.
    fn removal_mode(&self) -> RigidMode {
        let quotient = matches!(
            self.manifold,
            ManifoldKind::RigidQuotient | ManifoldKind::MwRigid
        );
        if quotient {
            if self.rigid_mode == RigidMode::Off {
                RigidMode::Auto
            } else {
                self.rigid_mode
            }
        } else if self.rigid_forced_off || !self.rigid_declared {
            RigidMode::Off
        } else {
            self.rigid_mode
        }
    }

    /// `MwRigid` stores `q = sqrt(m) x`. That chart uses the Euclidean product.
    fn chart_weighted(&self) -> bool {
        self.mass_weighted_coords || matches!(self.manifold, ManifoldKind::MwRigid)
    }

    /// Cartesian force. The mass metric is not this switch.
    fn force_metric(&self) -> bool {
        self.mass_metric && !self.chart_weighted()
    }

    /// FIRE velocity. Momentum is `m v` on raw Cartesians.
    fn velocity_metric(&self) -> bool {
        !self.chart_weighted() && (self.mass_metric || self.masses.is_some())
    }

    /// The rigid motions this session removes at `pos`.
    fn rigid_request<'a>(&'a self, pos: &'a [f64]) -> RigidRequest<'a> {
        RigidRequest {
            pos,
            masses: self.masses.as_ref().and_then(|m| m.as_slice()),
            mass_weighted_coords: self.chart_weighted(),
            mass_metric: self.force_metric(),
            mode: self.removal_mode(),
            pbc: self.pbc,
            frozen: self.frozen.as_deref(),
            broken_translation: self.broken_translation,
            broken_rotation: self.broken_rotation,
        }
    }

    /// With [`Self::set_project_rigid`] the rigid motions leave the
    /// displacement `dir` at `x`, except those that the mask, the axes or
    /// the mode keep: a translation of a slab moves its frozen atoms.
    fn remove_rigid(&self, dir: &mut Array1<f64>, x: &Array1<f64>) {
        if let (true, Some(pos)) = (self.project_rigid, x.as_slice()) {
            // A refused mass table leaves `dir` unchanged. Unit mass is not a
            // fallback.
            let _ = project_out_rigid(dir, &self.rigid_request(pos), self.rigid_axis);
        }
    }

    /// [`Self::remove_rigid`]. True when more than rounding left the
    /// direction.
    fn strip_rigid(&self, dir: &mut Array1<f64>, x: &Array1<f64>) -> bool {
        if !self.project_rigid {
            return false;
        }
        let before = dir.clone();
        self.remove_rigid(dir, x);
        l2(&(&before - &*dir)) > 1e-12 * l2(&before)
    }

    fn anchor_and_project_into(&self, ws: &mut RigidWorkspace, x: &[f64], v: &mut [f64]) {
        let mode = self.removal_mode();
        if mode == RigidMode::Off || v.len() != x.len() {
            return;
        }
        let metric = self.force_metric();
        let weighted = self.chart_weighted();
        let pbc = self.pbc;
        let broken_t = self.broken_translation;
        let broken_r = self.broken_rotation;
        ws.set_kept_rotation(self.rigid_axis);
        ws.set_anchor(x);
        let masses = self.masses.as_ref().and_then(|m| m.as_slice());
        let frozen = self.frozen.as_deref();
        // A refused mass table leaves `v` unchanged. Unit mass is not a fallback.
        let _ = ws.project_at_anchor(
            v, masses, frozen, weighted, metric, mode, pbc, broken_t, broken_r,
        );
    }

    fn kill_at_into(&self, ws: &mut RigidWorkspace, x: &Array1<f64>, v: &mut Array1<f64>) {
        let Some(xs) = x.as_slice() else {
            return;
        };
        let Some(vs) = v.as_slice_mut() else {
            return;
        };
        self.anchor_and_project_into(ws, xs, vs);
    }

    /// Remove the rigid motion of `v` at the geometry `x`.
    fn kill_at(&mut self, x: &Array1<f64>, v: &mut Array1<f64>) {
        let mut ws = std::mem::take(&mut self.rigid_ws);
        self.kill_at_into(&mut ws, x, v);
        self.rigid_ws = ws;
    }

    fn check_manifold(&self, n: usize) -> Result<()> {
        if self.manifold.required_dim(n).is_err() {
            return Err(Error::ManifoldDim {
                kind: self.manifold.as_str(),
                got: n,
            });
        }
        // The manifold can have changed since the table was stored.
        if let Some(masses) = &self.masses
            && !self.masses_fit(masses.len())
        {
            return Err(Error::MassCount {
                got: masses.len(),
                dim: self.dim,
            });
        }
        self.refuse_tangent_metric()
    }

    fn refuse_tangent_metric(&self) -> Result<()> {
        match &self.manifold {
            ManifoldKind::Product(product) => product
                .tangent_metric_factor()
                .map_or(Ok(()), |index| Err(Error::ProductTangentMetric { index })),
            _ => Ok(()),
        }
    }

    /// Tangent projection. Periodic cells drop rotation (Sella `proj_rot`).
    fn project_vec(&mut self, x: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
        let mut ws = std::mem::take(&mut self.rigid_ws);
        let w = self.project_vec_into(&mut ws, x, v);
        self.rigid_ws = ws;
        w
    }

    fn project_vec_into(
        &self,
        ws: &mut RigidWorkspace,
        x: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Array1<f64> {
        self.session_vec_into(ws, x, v, |m, x, v| m.project(x, v))
    }

    /// [`Self::project_vec_into`] with [`Manifold::to_tangent`] in place of
    /// [`Manifold::project`], for a vector that is not a gradient.
    fn tangent_vec_into(
        &self,
        ws: &mut RigidWorkspace,
        x: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Array1<f64> {
        self.session_vec_into(ws, x, v, |m, x, v| m.to_tangent(x, v))
    }

    fn session_vec_into(
        &self,
        ws: &mut RigidWorkspace,
        x: &Array1<f64>,
        v: &Array1<f64>,
        map: impl Fn(&dyn Manifold, &Array1<f64>, &Array1<f64>) -> Array1<f64>,
    ) -> Array1<f64> {
        let mut w = match &self.manifold {
            ManifoldKind::MwRigid | ManifoldKind::RigidQuotient => v.clone(),
            ManifoldKind::Product(product) if product.has_rigid() => {
                let mut w = map(&**product, x, v);
                self.project_rigid_blocks(product, x, v, &mut w);
                w
            }
            other => map(other, x, v),
        };
        self.kill_at_into(ws, x, &mut w);
        if let Some(mask) = self.frozen_mask(w.len()) {
            mask.clear(&mut w);
        }
        w
    }

    /// Dogleg model on a curved kind, for the tangent projection `P` at `x`.
    ///
    /// On the sphere `P = I - x x^T` and `(I - P)^T (I - P) = (x.x) x x^T`,
    /// so the model `P^T H P + (I - P)^T (I - P)` is
    /// `H - x (H^T x)^T - (H x) x^T + (x^T H x + x.x) x x^T`.
    /// That form costs O(n^2) and writes into `tangent` without building
    /// `P` or allocating. On the unit sphere `P` is the orthogonal
    /// projection and the second term is the identity on `span{x}`, so a
    /// tangent gradient gives tangent Newton and Cauchy points.
    ///
    /// The projection of another kind can be oblique, as the Fisher
    /// projection of the multinomial kinds is. The Newton point of the
    /// ambient form then leaves the tangent space. Those kinds keep an
    /// orthonormal basis `Z` of the tangent space and the model `Z^T H Z`,
    /// which stays symmetric for the LDLT solve.
    fn fill_tangent_model(&mut self, x: &Array1<f64>, hess: &Array2<f64>) {
        let n = x.len();
        if self.manifold != ManifoldKind::Sphere {
            let z = self.tangent_basis(x);
            self.tangent.model = z.t().dot2(hess).dot2(&z);
            self.tangent.basis = z;
            return;
        }
        let tm = &mut self.tangent;
        // Another kind leaves `Z^T H Z` in `model` and no work vectors.
        if tm.model.dim() != (n, n) || tm.hx.len() != n {
            tm.model = Array2::zeros((n, n));
            tm.hx = Array1::zeros(n);
            tm.htx = Array1::zeros(n);
        }
        let mut scale = crate::vecops::Acc::new();
        for i in 0..n {
            let (mut a, mut b) = (crate::vecops::Acc::new(), crate::vecops::Acc::new());
            for j in 0..n {
                a.add_prod(hess[[i, j]], x[j]);
                b.add_prod(hess[[j, i]], x[j]);
            }
            let (a, b) = (a.value(), b.value());
            tm.hx[i] = a;
            tm.htx[i] = b;
            scale.add_prod(x[i], a + x[i]);
        }
        let scale = scale.value();
        for i in 0..n {
            for j in 0..n {
                tm.model[[i, j]] =
                    hess[[i, j]] - x[i] * tm.htx[j] - tm.hx[i] * x[j] + scale * x[i] * x[j];
            }
        }
    }

    /// The columns `P e_j` of the tangent projection at `x`.
    fn projection_columns(&self, x: &Array1<f64>) -> Array2<f64> {
        let n = x.len();
        let mut p = Array2::<f64>::zeros((n, n));
        let mut e = Array1::<f64>::zeros(n);
        for j in 0..n {
            e[j] = 1.0;
            p.column_mut(j).assign(&self.manifold.project(x, &e));
            e[j] = 0.0;
        }
        p
    }

    /// Orthonormal basis of the range of the tangent projection at `x`, by
    /// Gram-Schmidt with column pivoting on its columns. A projection has
    /// no nonzero singular value below one, so the basis stops at the first
    /// remainder no longer than `RANK` times the longest column.
    fn tangent_basis(&self, x: &Array1<f64>) -> Array2<f64> {
        const RANK: f64 = 1e-8;
        let mut cols = self.projection_columns(x);
        let n = x.len();
        let longest_col = (0..n)
            .map(|j| cols.column(j).dot2(&cols.column(j)).sqrt())
            .fold(0.0, f64::max);
        let floor = RANK * longest_col;
        let mut left: Vec<usize> = (0..n).collect();
        let mut basis: Vec<Array1<f64>> = Vec::with_capacity(n);
        while !left.is_empty() {
            let (mut pos, mut longest) = (0, -1.0);
            for (i, &j) in left.iter().enumerate() {
                let len = cols.column(j).dot2(&cols.column(j)).sqrt();
                if len > longest {
                    (pos, longest) = (i, len);
                }
            }
            if longest <= floor {
                break;
            }
            let mut q = cols.column(left.remove(pos)).to_owned();
            for b in &basis {
                let c = b.dot2(&q);
                q.scaled_add(-c, b);
            }
            let len = l2(&q);
            q.mapv_inplace(|v| v / len);
            for &j in &left {
                let mut col = cols.column_mut(j);
                let c = q.dot2(&col);
                col.scaled_add(-c, &q);
            }
            basis.push(q);
        }
        let mut z = Array2::<f64>::zeros((n, basis.len()));
        for (k, b) in basis.iter().enumerate() {
            z.column_mut(k).assign(b);
        }
        z
    }

    /// Dogleg point at `x` within `radius`. A curved kind other than the
    /// sphere runs the dogleg on `Z^T H Z` and `Z^T g` and maps the point
    /// back with `Z`, so the Newton and Cauchy points are tangent and the
    /// radius bounds `|Z u| = |u|`.
    fn dogleg_point(
        &mut self,
        x: &Array1<f64>,
        hess: &Array2<f64>,
        grad: &Array1<f64>,
        radius: f64,
    ) -> Array1<f64> {
        if self.manifold.is_flat() {
            return dogleg_direction(hess, grad, radius);
        }
        self.fill_tangent_model(x, hess);
        let tm = &self.tangent;
        if self.manifold == ManifoldKind::Sphere {
            return dogleg_direction(&tm.model, grad, radius);
        }
        let u = dogleg_direction(&tm.model, &tm.basis.t().dot2(grad), radius);
        tm.basis.dot2(&u)
    }

    /// Predicted reduction of the taken step `p` on the model of
    /// [`Self::dogleg_point`]. With `Q = Z Z^T` the basis model is
    /// `Q H Q + (I - Q)` in ambient form, so the normal part of `p` enters
    /// with the identity, as on the sphere.
    fn dogleg_pred(&self, hess: &Array2<f64>, grad: &Array1<f64>, p: &Array1<f64>) -> f64 {
        if self.manifold.is_flat() {
            return predicted_reduction(hess, grad, p);
        }
        let tm = &self.tangent;
        if self.manifold == ManifoldKind::Sphere {
            return predicted_reduction(&tm.model, grad, p);
        }
        let u = tm.basis.t().dot2(p);
        let normal = p.dot2(p) - u.dot2(&u);
        -grad.dot2(p) - 0.5 * (u.dot2(&tm.model.dot2(&u)) + normal)
    }

    fn horizontal_grad_into(
        &self,
        ws: &mut RigidWorkspace,
        x: &Array1<f64>,
        grad: &Array1<f64>,
    ) -> Array1<f64> {
        // A force on a frozen coordinate is not a Riemannian force. Clear
        // it before the manifold map so it cannot leak into a free
        // component. The projected result stays as the map wrote it: a
        // second clear would drop the tangent part a free force needs.
        let stored;
        let grad = if let Some(mask) = self.frozen_mask(grad.len()) {
            let mut cleared = grad.clone();
            mask.clear(&mut cleared);
            stored = cleared;
            &stored
        } else {
            grad
        };
        let mut g = match &self.manifold {
            ManifoldKind::MwRigid | ManifoldKind::RigidQuotient => grad.clone(),
            ManifoldKind::Product(product) if product.has_rigid() => {
                let mut g = product.egrad2rgrad(x, grad);
                self.project_rigid_blocks(product, x, grad, &mut g);
                g
            }
            other => other.egrad2rgrad(x, grad),
        };
        self.kill_at_into(ws, x, &mut g);
        g
    }

    fn horizontal_grad(&mut self, x: &Array1<f64>, grad: &Array1<f64>) -> Array1<f64> {
        let mut ws = std::mem::take(&mut self.rigid_ws);
        let g = self.horizontal_grad_into(&mut ws, x, grad);
        self.rigid_ws = ws;
        g
    }

    /// [`Self::horizontal_grad`], then the bond tangent of a constraint set.
    ///
    /// Riemannian CG steps on the manifold cut by the set, so its stops and
    /// its report measure the gradient there. The step converts the
    /// Euclidean gradient once, in [`field::ProjectedField`] cut by the same
    /// set; this projected gradient is not that input.
    /// Every other method reads the horizontal gradient, as it did.
    fn tangent_grad(&mut self, x: &Array1<f64>, raw: &Array1<f64>) -> Result<Array1<f64>> {
        let horizontal = self.horizontal_grad(x, raw);
        if !matches!(&self.overlay, Overlay::Rcg(_)) {
            return Ok(horizontal);
        }
        let Some(set) = self.constraints.clone() else {
            return Ok(horizontal);
        };
        let field = field::ProjectedField::new(self);
        let bonded = crate::rcg::BondedManifold::new(&field, &set);
        let cut = bonded.cut_gradient(x, horizontal);
        match crate::rcg::Failures::take(&bonded) {
            Some(failure) => Err(failure),
            None => Ok(cut),
        }
    }

    /// Place a fresh start in the objective's box, and for Riemannian CG
    /// on the manifold and its bonds, as a step and a zero-budget
    /// assessment both read it.
    ///
    /// A coordinate clip is the projection onto the manifold cut by the
    /// box only when the manifold fills the ambient coordinates. Every
    /// other Riemannian CG start is retracted onto the set. If that point
    /// lies outside the box it is pulled back along the tangent and
    /// retracted again, so the caller's `x` stays on the manifold. The
    /// bonds are entered last, and a bonded start outside the box is
    /// refused as well, since entering the box again could break a bond.
    /// A start with no such point in the box is [`Error::OffManifold`], and
    /// `x` is left as it was.
    fn enter_start(&self, bounds: &eindir_core::Bounds<f64>, x: &mut Array1<f64>) -> Result<()> {
        let rcg = matches!(&self.overlay, Overlay::Rcg(_));
        let off = || Error::OffManifold {
            kind: self.manifold.as_str(),
        };
        let mut entered = if rcg && !self.manifold.coordinate_clip_stays_on_set() {
            let field = field::ProjectedField::new(self);
            crate::rcg::land_in_box(&field, x, bounds).ok_or_else(off)?
        } else {
            bounds.clip(x.view())
        };
        self.rcg_enter_bonds(&mut entered)?;
        if rcg && !crate::rcg::closed_in_box(bounds, &entered) {
            return Err(off());
        }
        *x = entered;
        Ok(())
    }

    /// Put a Riemannian CG start that misses its bonds on them, by the
    /// bonded retraction of a zero step, so a stop measured there holds
    /// for a point that keeps every bond. The other methods enter the set
    /// in their constraint stepper. On an error `x` is left as it was.
    fn rcg_enter_bonds(&self, x: &mut Array1<f64>) -> Result<()> {
        if !matches!(&self.overlay, Overlay::Rcg(_)) {
            return Ok(());
        }
        let Some(set) = self.constraints.as_deref() else {
            return Ok(());
        };
        if set.excess(x.view()) <= 1.0 {
            return Ok(());
        }
        let field = field::ProjectedField::new(self);
        let bonded = crate::rcg::BondedManifold::new(&field, set);
        let entered = bonded.retract(x, &Array1::zeros(x.len()));
        if let Some(failure) = crate::rcg::Failures::take(&bonded) {
            return Err(failure);
        }
        *x = entered;
        Ok(())
    }

    /// Vector transport. Quotient manifolds project at the arrival point.
    fn transport_vec(
        &mut self,
        x_from: &Array1<f64>,
        x_to: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Array1<f64> {
        let mut ws = std::mem::take(&mut self.rigid_ws);
        let w = self.transport_vec_into(&mut ws, x_from, x_to, v);
        self.rigid_ws = ws;
        w
    }

    fn transport_vec_into(
        &self,
        ws: &mut RigidWorkspace,
        x_from: &Array1<f64>,
        x_to: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Array1<f64> {
        match &self.manifold {
            ManifoldKind::RigidQuotient | ManifoldKind::MwRigid => {
                self.project_vec_into(ws, x_to, v)
            }
            ManifoldKind::Product(product) if product.has_rigid() => {
                let mut w = product.transport(x_from, x_to, v);
                self.project_rigid_blocks(product, x_to, v, &mut w);
                w
            }
            other => other.transport(x_from, x_to, v),
        }
    }

    /// Move every stored L-BFGS pair from `from` to `to`. A flat manifold
    /// has the identity transport, so the copy is skipped. A point that
    /// did not move leaves the pairs where they are.
    fn transport_stored_pairs(&mut self, from: &Array1<f64>, to: &Array1<f64>) {
        if self.manifold.is_flat() || from.len() != to.len() {
            return;
        }
        if from.iter().zip(to.iter()).all(|(a, b)| a == b) {
            return;
        }
        let pairs = match &self.inner {
            Inner::Lbfgs(solver) => solver.copied_pairs(),
            _ => return,
        };
        if pairs.is_empty() {
            return;
        }
        let moved = pairs
            .into_iter()
            .map(|(s, y)| {
                (
                    self.transport_vec(from, to, &s),
                    self.transport_vec(from, to, &y),
                )
            })
            .collect();
        if let Inner::Lbfgs(solver) = &mut self.inner {
            solver.replace_pairs(moved);
        }
    }

    fn project_level_set_vec(&self, grad: &Array1<f64>, v: &Array1<f64>) -> Result<Array1<f64>> {
        if self.level_set.is_none() {
            return Ok(v.clone());
        }
        project_tangent(grad.view(), v)
    }

    fn project_level_set_pair(
        &self,
        grad: &Array1<f64>,
        s: &mut Array1<f64>,
        y: &mut Array1<f64>,
    ) -> Result<()> {
        if self.level_set.is_none() {
            return Ok(());
        }
        *s = project_tangent(grad.view(), s)?;
        *y = project_tangent(grad.view(), y)?;
        Ok(())
    }

    fn retract_level_set_here<O>(
        &mut self,
        obj: &O,
        x: &mut Array1<f64>,
        value: &mut f64,
        grad: &mut Array1<f64>,
    ) -> Result<()>
    where
        O: StepOracle + ?Sized,
    {
        let Some(cfg) = self.level_set else {
            return Ok(());
        };
        let retracted =
            retract_to_level_set_fallible(cfg, x, |point| obj.step_value_and_gradient(point))?;
        let moved = retracted
            .point
            .iter()
            .zip(x.iter())
            .any(|(a, b)| a.to_bits() != b.to_bits());
        if moved && let Overlay::Rcg(memory) = &mut self.overlay {
            // The held gradient and direction belong to the point before
            // the retraction, and the next conjugacy test would mix them
            // with a gradient from the new point.
            memory.reset();
        }
        *x = retracted.point;
        *value = retracted.value;
        *grad = retracted.gradient;
        Ok(())
    }

    fn retract_level_set_start<O>(&mut self, obj: &O, x: &mut Array1<f64>) -> Result<()>
    where
        O: StepOracle + ?Sized,
    {
        if self.level_set.is_none() {
            return Ok(());
        }
        let had = x.clone();
        let mut value = 0.0;
        let mut grad = Array1::zeros(x.len());
        self.retract_level_set_here(obj, x, &mut value, &mut grad)?;
        if x.iter()
            .zip(had.iter())
            .any(|(a, b)| a.to_bits() != b.to_bits())
        {
            self.forget_point();
            self.rebase_gromacs_lbfgs();
            self.remember(x, value, &grad);
        }
        Ok(())
    }

    /// Pull `x` onto the level set after a step that did not, and rebuild
    /// the report from that point. A no-op when no level set is set, and
    /// when the step already landed inside the tolerance, so an unset
    /// session keeps the bytes of the path that produced `report`.
    fn finish_level_set<O>(
        &mut self,
        obj: &O,
        x: &mut Array1<f64>,
        report: &mut Report,
    ) -> Result<()>
    where
        O: StepOracle + ?Sized,
    {
        if self.level_set.is_none() {
            return Ok(());
        }
        let before = x.clone();
        let mut value = 0.0;
        let mut grad = Array1::zeros(x.len());
        self.retract_level_set_here(obj, x, &mut value, &mut grad)?;
        if x.iter()
            .zip(before.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits())
        {
            return Ok(());
        }
        grad = self.tangent_grad(x, &grad)?;
        self.rebase_gromacs_lbfgs();
        self.remember(x, value, &grad);
        let grad_norm = self.stationarity_norm(x, &grad);
        let status = self.control.classify(grad_norm, self.noted_free_len());
        report.value = value;
        if !self.brief {
            report.coords = x.clone();
        }
        report.grad_norm = grad_norm;
        report.grad = Some(grad);
        *report = report
            .clone()
            .with_status(status)
            .with_converged(self.control.converged(grad_norm));
        Ok(())
    }

    /// Report the current point when the tangent step vanished.
    fn level_set_stay<O>(&mut self, obj: &O, x: &mut Array1<f64>) -> Result<Report>
    where
        O: StepOracle + ?Sized,
    {
        let (value, raw) = obj.step_value_and_gradient(x.view())?;
        if !crate::step::finite(value, raw.view()) {
            return Err(Error::LevelSet {
                what: "non-finite value or gradient during level-set retraction",
            });
        }
        let grad = self.tangent_grad(x, &raw)?;
        self.remember(x, value, &grad);
        self.steps += 1;
        Ok(self.report(value, x, &grad))
    }

    /// Project `step` onto the level-set tangent. `None` is a zero tangent
    /// step. The input is returned unchanged when no level set is set.
    fn tangent_displacement(
        &self,
        grad: &Array1<f64>,
        step: Array1<f64>,
    ) -> Result<Option<Array1<f64>>> {
        if self.level_set.is_none() {
            return Ok(Some(step));
        }
        let step = project_tangent(grad.view(), &step)?;
        let motion = max_atom_displacement(&step);
        if !(motion.is_finite() && motion > 0.0) {
            return Ok(None);
        }
        Ok(Some(step))
    }

    /// Riemannian L-BFGS pair at `x`: `s = T(x - old)`, `y = g - T(g_old)`.
    fn lbfgs_sy(
        &mut self,
        old: &Array1<f64>,
        x: &Array1<f64>,
        gold: &Array1<f64>,
        grad: &Array1<f64>,
    ) -> (Array1<f64>, Array1<f64>) {
        let mut s = self.transport_vec(old, x, &(x - old));
        let mut y = grad - &self.transport_vec(old, x, gold);
        self.kill_at(x, &mut s);
        self.kill_at(x, &mut y);
        (s, y)
    }

    /// True when `x` is the iterate this session last evaluated, up to
    /// a host's round trip of the coordinates.
    ///
    /// The test is relative, `|a - b| <= 4 eps max(|a|, |b|) + 1e-15`: a
    /// host that copies positions through its own storage (eOn's
    /// `Matter`, rgsaddle's band resync) can return a coordinate of
    /// 30 Angstrom a few ulps (3.6e-15 each) away, which an absolute
    /// 1e-15 test reads as a new geometry and pays a force call for.
    fn same_last_x(&self, x: &Array1<f64>) -> bool {
        match &self.last_pos {
            Some(p) if p.len() == x.len() => p
                .iter()
                .zip(x.iter())
                .all(|(a, b)| (*a - *b).abs() <= 4.0 * f64::EPSILON * a.abs().max(b.abs()) + 1e-15),
            _ => false,
        }
    }

    fn forget_point(&mut self) {
        self.last_pos = None;
        self.dogleg_retry = None;
    }

    fn plain_dogleg(&self) -> bool {
        matches!(self.inner, Inner::Dogleg { .. })
            && self.manifold == ManifoldKind::Euclidean
            && self.chart.is_none()
            && self.frozen.is_none()
            && self.constraints.is_none()
            && self.level_set.is_none()
            && !self.has_equalities()
            && !self.has_coordinate_box()
            && self.cell_layout().is_none()
    }

    fn remember(&mut self, x: &Array1<f64>, value: f64, grad: &Array1<f64>) {
        self.last_pos = Some(x.clone());
        self.dogleg_retry = None;
        self.last_value = value;
        self.last_grad = grad.clone();
        self.last_egrad = Array1::zeros(0);
    }

    /// FIRE schedule for a FIRE session; a no-op on any other method.
    ///
    /// [`FireVariant::Guenole2020`] replaces the session's FIRE state with
    /// the published FIRE 2.0 ([`crate::fire::fire2_displacement`]) and
    /// Table 1 of Comput. Mater. Sci. 175 (2020) 109584,
    /// DOI 10.1016/j.commatsci.2020.109584, from `dt = Control::istep`;
    /// [`FireVariant::Rgmin`] restores [`FireState::new`] for the kind the
    /// session was built with. Either way the velocity starts at zero.
    ///
    /// On the rgpot benchmark (10 starts, per-atom cap 0.2) the published
    /// schedule halves the force calls of the Pt7 island and the EAM Al
    /// slab and costs 1.5 times as many on LJ38 from random packings,
    /// which is why it is a choice and not the default.
    pub fn set_fire_variant(&mut self, variant: FireVariant) {
        let dim = self.dim;
        let dt0 = self.control.istep;
        let fire = matches!(self.inner, Inner::Fire(_));
        let mut produced = None;
        if let Inner::Fire(state) = &mut self.inner {
            match variant {
                FireVariant::Guenole2020 => {
                    // Table 1 parameters on the state, and the published
                    // integrator (vdfmax) beside it.
                    state.set_preset(FirePreset::Guenole2020);
                    let (_, extras) = guenole2020(dim, state.dt);
                    produced = Some(Some(extras));
                }
                _ => {
                    let kind = state.kind;
                    let mix_pre_kick = state.mix_pre_kick();
                    *state = FireState::new(kind, dim, dt0);
                    state.set_mix_pre_kick(mix_pre_kick);
                    produced = Some(None);
                }
            }
        }
        if let Some(extras) = produced {
            self.fire2 = extras;
            // FIRE 2.0 leaves the implicit cap off. Switching the schedule
            // updates that choice unless the caller already set a cap.
            if fire {
                self.apply_default_atom_cap();
            }
        }
    }

    /// Consecutive non-positive-power limit for the published FIRE 2.0
    /// schedule (`vdfmax`). The step that makes the count exceed
    /// `limit` returns [`Error::FireStalled`] and does not move.
    /// A positive power step, and [`Self::forget`], clear the count.
    /// A session that is not running that schedule ignores the call.
    /// The published schedule starts at 2000. `usize::MAX` does not stop.
    pub fn set_fire_vdfmax(&mut self, limit: usize) {
        if let Some(ext) = &mut self.fire2 {
            ext.n_neg_max = limit;
        }
    }

    /// Split quick-min into an atomic block `[0, at)` and a cell block
    /// `[at, n)`. Each block takes the reference projection on its own
    /// force, so a cell velocity that opposes the stress is zeroed even
    /// when the atoms keep the total power positive.
    pub fn set_quickmin_cell(&mut self, at: usize) -> Result<()> {
        if at == 0 || at >= self.dim {
            return Err(Error::QuickMin {
                what: "cell block must start after the atomic coordinates and before the end",
            });
        }
        match &mut self.overlay {
            Overlay::QuickMin(state, _) => {
                state.cell_at = Some(at);
                Ok(())
            }
            _ => Err(Error::QuickMin {
                what: "cell block requires a quick-min session",
            }),
        }
    }

    /// Turn the FIRE time-step controller on or off. The reference
    /// update is a fixed `dt` ([`crate::quickmin::quickmin_baseline`]).
    /// A session that is not quick-min ignores the call.
    pub fn set_quickmin_adapt(&mut self, enabled: bool) {
        if let Overlay::QuickMin(state, session) = &mut self.overlay {
            state.adapt_dt = enabled;
            session.options.adapt_dt = enabled;
        }
    }

    /// Quick-min options ([`QuickMinOptions`]); a no-op on any other
    /// method. The velocity and `dt` restart from [`Control::istep`];
    /// the cell split stays.
    pub fn set_quickmin_options(&mut self, options: QuickMinOptions) {
        if let Overlay::QuickMin(state, session) = &mut self.overlay {
            session.configure(state, options);
        }
    }

    /// Drop the cached evaluation and keep the method's memory.
    ///
    /// The next [`Self::step`] calls the oracle at its `x` even when `x`
    /// is the iterate this session last evaluated. A host whose oracle
    /// changes between steps calls this after the change: a min-mode
    /// walker returning `g - 2 (g . tau) tau` after refreshing `tau`, or
    /// a band after arming its climbing image. Without it the next step
    /// starts from the gradient of the old objective at the same `x`.
    ///
    /// FIRE velocity, BB and NLCG history, the dense quasi-Newton
    /// matrices and the L-BFGS pairs survive. Each stored pair is a
    /// secant pair of one objective: its `s` and both gradients of its
    /// `y` come from the same step, so the same `tau`, and this method
    /// keeps that true for the next pair by re-evaluating the start under
    /// the new oracle. What a pair no longer matches after the change is
    /// the current curvature: with `R = I - 2 tau tau'` the effective
    /// Hessian is `R H R`, which moves by `O(theta) ||H||` when `tau`
    /// rotates by `theta`. Small rotations between steps keep the memory
    /// useful; after a large one call [`Self::forget`]. The energy kept
    /// for [`Control::etol`] belongs to the old oracle and is dropped.
    pub fn forget_evaluation(&mut self) {
        self.geometry_lbfgs_stiff = None;
        self.forget_point();
        self.stops.reset();
        match &mut self.overlay {
            Overlay::QuickMin(_, session) => session.forget_last(),
            Overlay::GromacsLbfgs(state) => state.mark_rebase(),
            _ => {}
        }
    }

    /// Record `s = x+ - x`, `y = g+ - g` from the caller's previous outer.
    ///
    /// A dimer (or any one-oracle-per-outer walker) cannot answer the
    /// second eval [`Self::step`] would take at the trial point. The
    /// pair that belongs in L-BFGS memory is the one between successive
    /// outers, not a frozen-gradient inner trial (that writes `y = 0`
    /// and wrecks the two-loop).
    ///
    /// On a weighted product `s` is a displacement and `y` a difference of
    /// Euclidean gradients in the factors' coordinates. They enter the
    /// chart as `d * s` and `y / d`. A product with a tangent metric keeps
    /// no pairs.
    pub fn push_pair(&mut self, s: ArrayView1<f64>, y: ArrayView1<f64>) -> bool {
        if s.len() != self.dim || y.len() != self.dim || self.refuse_tangent_metric().is_err() {
            return false;
        }
        let charted = self
            .chart
            .as_ref()
            .filter(|d| d.len() == s.len())
            .map(|d| (&s * &**d, &y / &**d));
        let (s, y) = match &charted {
            Some((s, y)) => (s.view(), y.view()),
            None => (s, y),
        };
        if self.constraints.is_some() {
            let Ok((s, y)) = self.constrained_pair(s, y) else {
                return false;
            };
            return match &mut self.inner {
                Inner::Lbfgs(solver) => solver.push(s, y),
                _ => false,
            };
        }
        match &mut self.inner {
            Inner::Lbfgs(solver) => {
                solver.push(s.to_owned(), y.to_owned());
                true
            }
            _ => false,
        }
    }

    /// Number of accepted L-BFGS curvature pairs retained by the session.
    pub fn pair_count(&self) -> usize {
        if let Overlay::GromacsLbfgs(state) = &self.overlay {
            return state.pair_count();
        }
        match &self.inner {
            Inner::Lbfgs(solver) => solver.len(),
            _ => 0,
        }
    }

    /// Two-loop direction `d = -H g` with no evaluation and no push.
    ///
    /// On a weighted product `g` is a Euclidean gradient in the factors'
    /// coordinates and the direction is a tangent vector there.
    pub fn search_direction(&self, g: ArrayView1<f64>) -> Result<Array1<f64>> {
        if g.len() != self.dim {
            return Err(Error::Dim {
                dim: self.dim,
                got: g.len(),
            });
        }
        self.refuse_tangent_metric()?;
        if let Some(d) = self.chart.as_ref().filter(|d| d.len() == g.len()) {
            let dir = self.search_direction_plain((&g / &**d).view())?;
            return Ok(dir / &**d);
        }
        self.search_direction_plain(g)
    }

    fn search_direction_plain(&self, g: ArrayView1<f64>) -> Result<Array1<f64>> {
        if self.constraints.is_some() {
            return self.constrained_direction(g);
        }
        let dir = match &self.inner {
            // Two-loop only. search_direction would try HiGHS from
            // whatever x the caller did not pass; the dimer waist is
            // the Nocedal pair book, not a boxed QP.
            Inner::Lbfgs(solver) => solver.direction(g),
            _ => g.mapv(|v| -v),
        };
        if dir.iter().any(|v| !v.is_finite()) {
            return Err(Error::Oracle {
                what: "non-finite search direction",
            });
        }
        Ok(dir)
    }

    /// Keep method memory and discard the cached point and acceptance window.
    /// The next step evaluates the current objective at the supplied point
    /// with the initial step scale and the retained curvature information.
    /// The energy kept for [`Control::etol`] is dropped with the cached point.
    pub fn rebase(&mut self) {
        self.istep = self.control.istep;
        self.e_hist.clear();
        self.forget_point();
        self.stops.reset();
        self.lbfgs_burdakov = self.lbfgs_burdakov_init;
        self.lbfgs_plateau = crate::lbfgs_plateau::RepeatedAcceptedStep::new();
        match &mut self.overlay {
            Overlay::QuickMin(_, session) => session.forget_last(),
            Overlay::GromacsLbfgs(state) => state.mark_rebase(),
            _ => {}
        }
    }

    /// Drop method memory. The next step is a cold start from the current `x`.
    /// The energy kept for [`Control::etol`] is dropped with the method memory.
    pub fn forget(&mut self) {
        self.saddle_kicks = 0;
        self.geometry_lbfgs_stiff = None;
        self.istep = self.control.istep;
        self.e_hist.clear();
        self.forget_point();
        self.stops.reset();
        self.lbfgs_burdakov = self.lbfgs_burdakov_init;
        self.lbfgs_plateau = crate::lbfgs_plateau::RepeatedAcceptedStep::new();
        let sr_radius = self.sr_opening_radius();
        match &mut self.inner {
            Inner::Lbfgs(solver) => solver.forget(),
            Inner::Nlcg {
                initialized,
                prev_alpha,
                prev_gd,
                ..
            } => {
                *initialized = false;
                *prev_alpha = 0.0;
                *prev_gd = 0.0;
            }
            Inner::Bfgs { h, fresh } => {
                let scale = self.bfgs_h0;
                *h = Array2::<f64>::eye(self.dim);
                if let Some(scale) = scale {
                    *h *= scale;
                }
                *fresh = true;
            }
            Inner::Sr1 { h, fresh } => {
                *h = Array2::<f64>::eye(self.dim);
                *fresh = true;
            }
            Inner::Sr2 { b, fresh } => {
                *b = Array2::<f64>::eye(self.dim);
                *fresh = true;
            }
            Inner::Adam {
                m,
                v,
                b1p,
                b2p,
                beta1,
                beta2,
                ..
            } => {
                m.fill(0.0);
                v.fill(0.0);
                *b1p = *beta1;
                *b2p = *beta2;
            }
            Inner::Steepest => {}
            Inner::Pso { swarm, .. } => *swarm = None,
            Inner::Newton { .. } => {}
            Inner::Fire(state) => state.reset(),
            Inner::Bb { prev_s, prev_y } => {
                *prev_s = None;
                *prev_y = None;
            }
            Inner::Dogleg { radius } | Inner::NewtonCg { radius } | Inner::NewtonPcg { radius } => {
                *radius = self.control.istep.max(RADIUS_START);
            }
        }
        if matches!(self.inner, Inner::Sr1 { .. } | Inner::Sr2 { .. }) {
            self.sr_radius = sr_radius;
        }
        if let Some(ext) = &mut self.fire2 {
            ext.steps = 0;
            ext.n_neg = 0;
        }
        self.reset_overlay();
    }

    fn step_with_equalities<O, F>(
        &mut self,
        obj: &O,
        x: &mut Array1<f64>,
        step: F,
    ) -> Result<Report>
    where
        O: Objective<f64> + ?Sized,
        F: FnOnce(&mut Self, &O, &mut Array1<f64>) -> Result<Report>,
    {
        #[cfg(feature = "highs")]
        let checkpoint = if self.highs && !self.equalities.is_empty() {
            if x.len() != self.dim || Objective::dim(obj) != self.dim {
                return Err(Error::Dim {
                    got: x.len(),
                    dim: self.dim,
                });
            }
            Some((obj.bounds().clip(x.view()), self.steps))
        } else {
            None
        };
        let result = step(self, obj, x);
        #[cfg(feature = "highs")]
        if let Some((start, steps)) = checkpoint
            && result.is_ok()
        {
            for (row, (coefficients, rhs)) in self.equalities.iter().enumerate() {
                let mut residual = crate::vecops::Acc::from_value(-*rhs);
                let mut magnitude = crate::vecops::Acc::from_value(rhs.abs());
                for &(k, a) in coefficients {
                    residual.add_prod(a, x[k] - start[k]);
                    magnitude.add_prod(a.abs(), x[k].abs() + start[k].abs());
                }
                let (residual, magnitude) = (residual.value(), magnitude.value());
                // The QP tolerance is in row units. The gamma bound also
                // covers subtraction at a large coordinate origin.
                let roundoff = (2.0 * coefficients.len() as f64 + 4.0) * f64::EPSILON;
                let tolerance = crate::lbfgs_qp::EQUALITY_FEASIBILITY_TOLERANCE
                    + roundoff / (1.0 - roundoff) * magnitude;
                if !residual.is_finite() || !tolerance.is_finite() || residual.abs() > tolerance {
                    *x = start;
                    self.steps = steps;
                    self.forget();
                    return Err(Error::Highs(format!(
                        "accepted displacement violates equality {row}: residual {residual} exceeds {tolerance}"
                    )));
                }
            }
        }
        result
    }

    /// The window states how accurate the objective's values are, so it
    /// holds under every acceptance policy, as the default four-epsilon
    /// window it replaces does.
    fn search_options(&self) -> LineSearchOptions {
        if self.manifold == ManifoldKind::Euclidean {
            match self.ase_search {
                Some(search) => self.line_options.with_ase(search),
                None => self.line_options,
            }
        } else {
            LineSearchOptions::default()
        }
    }

    /// A zero iteration budget is the SCG reading. The plateau itself is
    /// `lbfgs_plateau`: this only asks it, and only for L-BFGS. A positive
    /// budget does not ask, so its trajectory is unchanged.
    fn note_repeated_lbfgs_step(&mut self, moved: bool, report: &mut Report) {
        if self.control.maxiter != 0 || !matches!(self.inner, Inner::Lbfgs(_)) {
            return;
        }
        if report.status != Status::Iterating {
            return;
        }
        if self.lbfgs_plateau.observe(
            self.dim,
            moved,
            report.value,
            report.grad_norm,
            self.control.gtol,
            self.search_options().objective_window(),
        ) {
            report.status = Status::StepTolerance;
        }
    }

    /// Reclassify a step that took no move and left its state unchanged,
    /// when strict convergence is on. The next step would repeat it, so the
    /// budget is not worth spending. The step methods that cannot prove
    /// that, a rejected trust region trial among them, never set the flag.
    /// The default leaves the status alone.
    fn note_strict_stall(&mut self, before: &Array1<f64>, x: &Array1<f64>, report: &mut Report) {
        let fixed = std::mem::take(&mut self.unmoved_fixed);
        if self.control.require_convergence
            && fixed
            && report.status == Status::Iterating
            && before.len() == x.len()
            && before
                .iter()
                .zip(x.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        {
            report.status = Status::StepTolerance;
        }
    }

    /// One outer iteration. `x` is the iterate and is overwritten in place.
    ///
    /// With `control.maxiter == 0` an L-BFGS session reports
    /// [`Status::StepTolerance`] once `max(n, 2)` consecutive accepted steps
    /// move `x` while `||g||` stays at or above `gtol`, the value stays
    /// inside the objective roundoff window
    /// ([`Self::set_objective_roundoff`], else four epsilon relative) and
    /// `||g||` inside `sqrt(eps)` relative, both of the first of those
    /// steps. The step that reports it is taken. A caller's own loop reads
    /// it as the end of the fit: the objective cannot resolve the progress
    /// the steps make. A positive `maxiter` never reports it here, and
    /// [`Self::run`] keeps reading a zero `maxiter` as no steps.
    pub fn step<O>(&mut self, obj: &O, x: &mut Array1<f64>) -> Result<Report>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        if let Some(cell) = self.cell_layout() {
            let _cells = crate::cell::enter(Some(cell));
            return self.step_charted(&crate::cell::Unscoped(obj), x);
        }
        self.step_charted(obj, x)
    }

    fn step_charted<O>(&mut self, obj: &O, x: &mut Array1<f64>) -> Result<Report>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        if let Some(d) = self.chart.clone() {
            return self.in_chart(&d, obj, x, |s, obj, z| s.step_plain(obj, z));
        }
        self.step_plain(obj, x)
    }

    fn step_plain<O>(&mut self, obj: &O, x: &mut Array1<f64>) -> Result<Report>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        self.begin_stops()?;
        let counted = self.counting(obj, x);
        let outcome = self.step_counted(&counted, x);
        self.evals += counted.count();
        let (mut report, moved) = outcome?;
        self.last_step_moved = moved;
        self.judge_stops(&mut report, moved, counted.start_value());
        Ok(report)
    }

    fn step_counted<O>(&mut self, obj: &O, x: &mut Array1<f64>) -> Result<(Report, bool)>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        self.retract_level_set_start(obj, x)?;
        self.unmoved_fixed = false;
        let before = x.clone();
        let mut report = self.step_once(obj, x)?;
        self.finish_level_set(obj, x, &mut report)?;
        self.pin_frozen(&before, x, &mut report);
        let bounds = self.step_bounds(obj.bounds(), Objective::dim(obj))?;
        let moved = bounded_step_moved(&bounds, &before, x);
        self.note_repeated_lbfgs_step(moved, &mut report);
        self.note_strict_stall(&before, x, &mut report);
        Ok((report, moved))
    }

    /// Refuse a stop this session's method cannot read.
    fn begin_stops(&self) -> Result<()> {
        self.control.validate()?;
        if matches!(self.inner, Inner::Pso { .. }) {
            crate::stop::refuse_etol(&self.control, "particle swarm")?;
        }
        Ok(())
    }

    /// `obj` behind the evaluation counter. With `etol` set and no energy
    /// recorded yet, the energy at `x` is the cached one when `x` is the
    /// iterate this session last evaluated, since the step will not call
    /// the oracle there. Otherwise the counter keeps the value the step
    /// finds at `x`.
    fn counting<'a, O>(&mut self, obj: &'a O, x: &Array1<f64>) -> Counted<'a, O>
    where
        O: ?Sized,
    {
        let wants_start = self.control.etol.is_some() && self.stops.wants_start();
        if wants_start && self.same_last_x(x) {
            self.stops.seed(Some(self.last_value));
            Counted::new(obj)
        } else if wants_start {
            Counted::watching(obj, x)
        } else {
            Counted::new(obj)
        }
    }

    /// Whether the energy test may read this step. A FIRE integrator that
    /// reset its velocity within its delay has not settled, as the LAMMPS
    /// `delaystep` rule for the damped dynamics minimizers.
    fn energy_settled(&self) -> bool {
        match &self.inner {
            Inner::Fire(state) => state.n_pos > state.n_min,
            _ => true,
        }
    }

    /// Stamp the evaluation count on `report` and apply `etol` and
    /// `max_evals` to a step that is still iterating.
    fn judge_stops(&mut self, report: &mut Report, moved: bool, start_value: Option<f64>) {
        report.evals = self.evals;
        self.stops.seed(start_value);
        let iterating = report.status == Status::Iterating;
        let settled = self.energy_settled();
        let stop = self.stops.after(
            &self.control,
            report.value,
            moved,
            self.evals,
            settled,
            !iterating,
        );
        if let (true, Some(status)) = (iterating, stop) {
            report.status = status;
        }
    }

    /// Objective evaluations of every step this session has taken.
    pub fn evals(&self) -> usize {
        self.evals
    }

    /// Stop when the energy changes by less than `etol` between accepted
    /// steps, the LAMMPS `minimize etol` test of [`Control::etol`]. `None`
    /// turns it off. A negative or non-finite `etol` is
    /// [`Error::InvalidControl`]. Particle swarm has no energy sequence and
    /// answers [`Error::StopUnsupported`]. Either refusal leaves the
    /// session as it was.
    pub fn set_etol(&mut self, etol: Option<f64>) -> Result<()> {
        let control = Control {
            etol,
            ..self.control.clone()
        };
        control.validate()?;
        if matches!(self.inner, Inner::Pso { .. }) {
            crate::stop::refuse_etol(&control, "particle swarm")?;
        }
        self.control.etol = etol;
        Ok(())
    }

    /// Stop once `max_evals` objective evaluations have been made, the
    /// LAMMPS `minimize maxeval` test of [`Control::max_evals`]. `None`
    /// turns it off. Zero is [`Error::InvalidControl`] and leaves the
    /// session as it was. The count is [`Self::evals`], over the life of the
    /// session.
    pub fn set_max_evals(&mut self, max_evals: Option<usize>) -> Result<()> {
        let control = Control {
            max_evals,
            ..self.control.clone()
        };
        control.validate()?;
        self.control.max_evals = max_evals;
        Ok(())
    }

    /// The session box moved the start, so the cached point is gone and a
    /// GROMACS L-BFGS direction formed at the old point is stale.
    #[cfg(feature = "highs")]
    fn forget_clipped_start(&mut self) {
        self.forget_point();
        self.rebase_gromacs_lbfgs();
    }

    /// The session moved `x` after GROMACS L-BFGS formed its direction, so
    /// the next step rebuilds that direction from the retained pairs.
    fn rebase_gromacs_lbfgs(&mut self) {
        if let Overlay::GromacsLbfgs(state) = &mut self.overlay {
            state.mark_rebase();
        }
    }

    /// One iteration, without the unlimited-budget plateau check.
    fn step_once<O>(&mut self, obj: &O, x: &mut Array1<f64>) -> Result<Report>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        self.check_ase_search()?;
        // Riemannian CG retracts through the bond set itself. The
        // constraint stepper's match does not know that overlay.
        if self.constraints.is_some() && !matches!(&self.overlay, Overlay::Rcg(_)) {
            return self.constrained_step(x, |s, x| s.step_constrained(obj, x));
        }
        if matches!(self.inner, Inner::NewtonCg { .. } | Inner::NewtonPcg { .. }) {
            return self.step_newton_cg(obj, x, &FiniteDifference);
        }
        if matches!(self.inner, Inner::Newton { .. } | Inner::Dogleg { .. }) {
            return Err(Error::NeedHessian);
        }
        #[cfg(feature = "highs")]
        {
            if let Inner::Lbfgs(solver) = &mut self.inner {
                solver.coordinate_box = None;
            }
            if self.boxes_steps() {
                let bounded = crate::box_objective::BoxObjective::new(
                    obj,
                    self.box_lo.clone(),
                    self.box_hi.clone(),
                )?;
                if bounded.clip_start(x)? {
                    self.forget_clipped_start();
                }
                if let Inner::Lbfgs(solver) = &mut self.inner {
                    // `StepOracle::bounds` is also in scope on every
                    // differentiable objective. This is the box itself.
                    solver.coordinate_box = Some(eindir_core::Objective::bounds(&bounded).clone());
                }
                return self.step_with_equalities(&bounded, x, Self::step_first_order);
            }
        }
        self.step_with_equalities(obj, x, Self::step_first_order)
    }

    /// Take one second-order step. Dogleg keeps the Hessian across a radius
    /// reduction at an unchanged Cartesian point. Call [`Self::forget_evaluation`]
    /// before a retry if the objective changes at fixed coordinates.
    pub fn step_hess<O>(&mut self, obj: &O, x: &mut Array1<f64>) -> Result<Report>
    where
        O: HessianObjective + ?Sized,
    {
        if let Some(cell) = self.cell_layout() {
            let _cells = crate::cell::enter(Some(cell));
            return self.step_hess_charted(&crate::cell::Unscoped(obj), x);
        }
        self.step_hess_charted(obj, x)
    }

    fn step_hess_charted<O>(&mut self, obj: &O, x: &mut Array1<f64>) -> Result<Report>
    where
        O: HessianObjective + ?Sized,
    {
        if let Some(d) = self.chart.clone() {
            return self.in_chart(&d, obj, x, |s, obj, z| s.step_hess_plain(obj, z));
        }
        self.step_hess_plain(obj, x)
    }

    fn step_hess_plain<O>(&mut self, obj: &O, x: &mut Array1<f64>) -> Result<Report>
    where
        O: HessianObjective + ?Sized,
    {
        self.begin_stops()?;
        let counted = self.counting(obj, x);
        let outcome = self.step_hess_counted(&counted, x);
        self.evals += counted.count();
        let (mut report, moved) = outcome?;
        self.judge_stops(&mut report, moved, counted.start_value());
        Ok(report)
    }

    fn step_hess_counted<O>(&mut self, obj: &O, x: &mut Array1<f64>) -> Result<(Report, bool)>
    where
        O: HessianObjective + ?Sized,
    {
        self.retract_level_set_start(obj, x)?;
        let before = x.clone();
        let mut report = if matches!(self.inner, Inner::NewtonCg { .. } | Inner::NewtonPcg { .. })
            && self.level_set.is_some()
        {
            // This verb has an analytic dense Hessian. Use it for the
            // constrained product instead of estimating one from gradients.
            let hess = obj.hessian(x.view());
            let action = |_: ArrayView1<f64>, v: ArrayView1<f64>| hess.dot2(&v);
            if self.constraints.is_some() {
                self.constrained_step(x, |s, x| s.step_constrained_newton_cg(obj, x, &action))?
            } else {
                self.step_newton_cg(obj, x, &action)?
            }
        } else if self.constraints.is_some() {
            self.constrained_step(x, |s, x| s.step_constrained_hess(obj, x))?
        } else if matches!(self.inner, Inner::NewtonCg { .. } | Inner::NewtonPcg { .. }) {
            // Preserve the unconstrained path when no level set is active.
            self.step_once(obj, x)?
        } else {
            #[cfg(feature = "highs")]
            {
                if let Inner::Lbfgs(solver) = &mut self.inner {
                    solver.coordinate_box = None;
                }
                if self.boxes_steps() {
                    let bounded = crate::box_objective::BoxObjective::new(
                        obj,
                        self.box_lo.clone(),
                        self.box_hi.clone(),
                    )?;
                    if bounded.clip_start(x)? {
                        self.forget_clipped_start();
                    }
                    if let Inner::Lbfgs(solver) = &mut self.inner {
                        solver.coordinate_box =
                            Some(eindir_core::Objective::bounds(&bounded).clone());
                    }
                    self.step_with_equalities(&bounded, x, Self::step_hess_inner)?
                } else {
                    self.step_with_equalities(obj, x, Self::step_hess_inner)?
                }
            }
            #[cfg(not(feature = "highs"))]
            {
                self.step_with_equalities(obj, x, Self::step_hess_inner)?
            }
        };
        self.finish_level_set(obj, x, &mut report)?;
        self.pin_frozen(&before, x, &mut report);
        let bounds = self.step_bounds(obj.bounds(), Objective::dim(obj))?;
        Ok((report, bounded_step_moved(&bounds, &before, x)))
    }

    /// One Steihaug-Toint iteration. `obj` supplies analytic products;
    /// this verb does not build a dense Hessian.
    ///
    /// [`Self::step`] estimates products from gradient calls.
    /// [`Self::step_hess`] does the same unless a level set is active, where
    /// it multiplies the supplied dense Hessian.
    pub fn step_hvp<O>(&mut self, obj: &O, x: &mut Array1<f64>) -> Result<Report>
    where
        O: HessianVector + ?Sized,
    {
        if let Some(cell) = self.cell_layout() {
            let _cells = crate::cell::enter(Some(cell));
            return self.step_hvp_charted(&crate::cell::Unscoped(obj), x);
        }
        self.step_hvp_charted(obj, x)
    }

    fn step_hvp_charted<O>(&mut self, obj: &O, x: &mut Array1<f64>) -> Result<Report>
    where
        O: HessianVector + ?Sized,
    {
        if let Some(d) = self.chart.clone() {
            return self.in_chart(&d, obj, x, |s, obj, z| s.step_hvp_plain(obj, z));
        }
        self.step_hvp_plain(obj, x)
    }

    fn step_hvp_plain<O>(&mut self, obj: &O, x: &mut Array1<f64>) -> Result<Report>
    where
        O: HessianVector + ?Sized,
    {
        if !matches!(self.inner, Inner::NewtonCg { .. } | Inner::NewtonPcg { .. }) {
            return Err(Error::NeedHvp);
        }
        self.begin_stops()?;
        let counted = self.counting(obj, x);
        let outcome = self.step_hvp_counted(&counted, x);
        self.evals += counted.count();
        let (mut report, moved) = outcome?;
        self.judge_stops(&mut report, moved, counted.start_value());
        Ok(report)
    }

    fn step_hvp_counted<O>(&mut self, obj: &O, x: &mut Array1<f64>) -> Result<(Report, bool)>
    where
        O: HessianVector + ?Sized,
    {
        self.retract_level_set_start(obj, x)?;
        let before = x.clone();
        let action = |xv: ArrayView1<f64>, v: ArrayView1<f64>| obj.hessian_vector(xv, v);
        let mut report = if self.constraints.is_some() {
            self.constrained_step(x, |s, x| s.step_constrained_newton_cg(obj, x, &action))?
        } else {
            self.step_newton_cg(obj, x, &action)?
        };
        self.finish_level_set(obj, x, &mut report)?;
        self.pin_frozen(&before, x, &mut report);
        let bounds = self.step_bounds(obj.bounds(), Objective::dim(obj))?;
        Ok((report, bounded_step_moved(&bounds, &before, x)))
    }

    /// [`Self::step_hvp`] on an objective whose callbacks can fail.
    ///
    /// The step is the one [`Self::step_hvp`] takes on the same values,
    /// gradients and products. The first callback error ends the step
    /// as [`Error::Host`], evaluates nothing after it, and leaves `x`
    /// and the session (counters, bounds, trust radius and cached point)
    /// as they were before the step. A trial value the host returns as
    /// non-finite is refused by the ratio test, as on [`Self::step_hvp`].
    ///
    /// # Errors
    ///
    /// The errors of [`Self::step_hvp`], [`Error::Host`], and
    /// [`Error::FallibleUnsupported`] when this session is Newton-CG or
    /// Newton-PCG and a chart or distance constraints are set. Any other
    /// method returns [`Error::NeedHvp`] before those checks.
    pub fn try_step_hvp<O>(&mut self, obj: &O, x: &mut Array1<f64>) -> Result<Report>
    where
        O: TryHessianVector + ?Sized,
    {
        // The same refusal `step_hvp` makes, before a chart or a
        // constraint set, which this entry does not carry.
        if !matches!(self.inner, Inner::NewtonCg { .. } | Inner::NewtonPcg { .. }) {
            return Err(Error::NeedHvp);
        }
        if self.chart.is_some() {
            return Err(Error::FallibleUnsupported { what: "a chart" });
        }
        if self.constraints.is_some() {
            return Err(Error::FallibleUnsupported {
                what: "distance constraints",
            });
        }
        self.begin_stops()?;
        let saved_steps = self.steps;
        let saved_gradient_calls = self.gradient_calls;
        let saved_hvp_calls = self.hvp_calls;
        let saved_evals = self.evals;
        let saved_stops = self.stops.clone();
        let saved_last_pos = self.last_pos.clone();
        let saved_last_value = self.last_value;
        let saved_last_grad = self.last_grad.clone();
        let saved_bound_low = self.bound_low.clone();
        let saved_bound_high = self.bound_high.clone();
        let saved_radius = match &self.inner {
            Inner::NewtonCg { radius } | Inner::NewtonPcg { radius } => Some(*radius),
            _ => None,
        };
        let saved_x = x.clone();
        let oracle = HostOracle(obj);
        let counted = self.counting(&oracle, x);
        let result = (|| {
            self.retract_level_set_start(&counted, x)?;
            let before = x.clone();
            let mut report = self.step_newton_cg(&counted, x, &HostAction(obj))?;
            self.finish_level_set(&counted, x, &mut report)?;
            self.pin_frozen(&before, x, &mut report);
            let bounds = self.step_bounds(counted.bounds(), StepOracle::dim(&counted))?;
            Ok((report, bounded_step_moved(&bounds, &before, x)))
        })();
        match result {
            Err(err @ Error::Host(_)) => {
                self.steps = saved_steps;
                self.gradient_calls = saved_gradient_calls;
                self.hvp_calls = saved_hvp_calls;
                self.evals = saved_evals;
                self.stops = saved_stops;
                self.last_pos = saved_last_pos;
                self.last_value = saved_last_value;
                self.last_grad = saved_last_grad;
                self.bound_low = saved_bound_low;
                self.bound_high = saved_bound_high;
                if let Some(radius) = saved_radius {
                    match &mut self.inner {
                        Inner::NewtonCg { radius: r } | Inner::NewtonPcg { radius: r } => {
                            *r = radius;
                        }
                        _ => {}
                    }
                }
                *x = saved_x;
                Err(err)
            }
            Err(err) => {
                self.evals += counted.count();
                Err(err)
            }
            Ok((mut report, moved)) => {
                self.evals += counted.count();
                self.judge_stops(&mut report, moved, counted.start_value());
                Ok(report)
            }
        }
    }

    fn step_newton_cg<O, A>(&mut self, obj: &O, x: &mut Array1<f64>, action: &A) -> Result<Report>
    where
        O: StepOracle + ?Sized,
        A: StepAction,
    {
        if x.len() != self.dim || self.dim != obj.dim() {
            return Err(Error::Dim {
                got: x.len(),
                dim: self.dim,
            });
        }
        self.check_manifold(x.len())?;
        let (radius, precondition) = match &self.inner {
            Inner::NewtonCg { radius } => (*radius, false),
            Inner::NewtonPcg { radius } => (*radius, true),
            _ => return Err(Error::NeedHvp),
        };
        let bounds = obj.bounds();
        let cached = self.same_last_x(x);
        let pos = if cached {
            x.clone()
        } else {
            bounds.clip(x.view())
        };
        let (value, raw_grad, opening_gradients) = if cached {
            (self.last_value, self.last_grad.clone(), 0)
        } else {
            let (value, raw_grad) = obj.step_value_and_gradient(pos.view())?;
            (value, raw_grad, 1)
        };
        let project_rigid = self.removal_mode() != RigidMode::Off;
        let mut ws = if project_rigid {
            self.rigid_ws.clone()
        } else {
            RigidWorkspace::new()
        };
        // CG sees the horizontal gradient. The forward difference
        // needs the raw gradient, which is what `remember` stores on
        // this path.
        let grad = self.horizontal_grad_into(&mut ws, &pos, &raw_grad);
        let gnorm = self.stationarity_norm_in(&pos, &grad, Some(&bounds.low), Some(&bounds.high));
        if !gnorm.is_finite() {
            self.note_bounds(bounds);
            if !cached {
                *x = pos;
                self.gradient_calls += opening_gradients;
            }
            if project_rigid {
                self.rigid_ws = ws;
            }
            return Err(Error::TrustCollapsed { steps: self.steps });
        }
        if self.control.converged(gnorm) {
            self.note_bounds(bounds);
            if !cached {
                *x = pos;
                self.gradient_calls += opening_gradients;
            }
            if project_rigid {
                self.rigid_ws = ws;
            }
            self.remember(x, value, &raw_grad);
            return Ok(self.finish(
                value,
                x,
                &grad,
                gnorm,
                self.control.classify(gnorm, self.free_len(bounds)),
            ));
        }
        // Same ceiling as dogleg: Euclidean `maxmove` when one is set,
        // otherwise eight times the current radius, and never below it.
        let rmax = self
            .control
            .maxmove_cap()
            .unwrap_or(radius * 8.0)
            .max(radius);
        let taken = newton_cg_step(
            obj,
            &pos,
            value,
            &grad,
            &raw_grad,
            &NewtonCgRequest {
                radius,
                rmax,
                atom_cap: self.atom_maxmove,
                euclid_cap: self.control.maxmove_cap(),
                rigid: pos
                    .as_slice()
                    .filter(|_| project_rigid)
                    .map(|at| self.rigid_request(at)),
                precondition,
                seed: self.steps as u64,
                manifold: (!self.manifold.is_flat()).then(|| self.manifold.clone()),
                frozen: self.frozen_mask(pos.len()).map(|mask| mask.bytes()),
                rotation_axis: self.rigid_axis,
            },
            action,
        )?;
        self.note_bounds(bounds);
        if !cached {
            *x = pos;
        }
        if project_rigid {
            self.rigid_ws = ws;
        }
        self.gradient_calls += opening_gradients + taken.trial_gradients;
        self.hvp_calls += taken.hvps;
        if let Inner::NewtonCg { radius } | Inner::NewtonPcg { radius } = &mut self.inner {
            *radius = taken.radius;
        }
        // A refused trial the energy noise cannot tell from the current
        // point is the noise-floor stop, ahead of the radius floor.
        let energy_noise = taken.refused_below_energy_noise(&self.control);
        if taken.collapsed && !energy_noise {
            // The free-function loop reports the attempt and keeps the
            // previous point when the radius hits the floor.
            self.remember(x, value, &raw_grad);
            self.steps += 1;
            return Err(Error::TrustCollapsed { steps: self.steps });
        }
        let (raw_out, report_grad) = if taken.moved {
            *x = taken.pos;
            let horizontal = self.horizontal_grad(x, &taken.grad);
            (taken.grad, horizontal)
        } else {
            (raw_grad, grad)
        };
        self.remember(x, taken.value, &raw_out);
        self.steps += 1;
        let gnorm = self.stationarity_norm(x, &report_grad);
        let mut status = self.control.classify(gnorm, self.free_len(bounds));
        if energy_noise && status == Status::Iterating {
            status = Status::NoiseFloor;
        }
        Ok(self.finish(taken.value, x, &report_grad, gnorm, status))
    }

    /// `P^{-1} force` when an exponential preconditioner is installed.
    /// Otherwise `h0 * force`, the scalar geometry seed.
    fn geometry_seed_force(&self, force: &Array1<f64>, h0: f64) -> Array1<f64> {
        let mut out = if let Inner::Lbfgs(solver) = &self.inner
            && let Some(pre) = solver.exp_apply(force.view())
        {
            pre
        } else {
            h0 * force
        };
        if let Some(mask) = self.frozen_mask(out.len()) {
            mask.clear(&mut out);
        }
        out
    }

    /// `scale * P^{-1} force` when an exponential preconditioner is installed.
    /// Otherwise `scale * force`.
    fn geometry_scaled_force(&self, force: &Array1<f64>, scale: f64) -> Array1<f64> {
        let mut out = if let Inner::Lbfgs(solver) = &self.inner
            && let Some(pre) = solver.exp_apply(force.view())
        {
            scale * &pre
        } else {
            scale * force
        };
        if let Some(mask) = self.frozen_mask(out.len()) {
            mask.clear(&mut out);
        }
        out
    }

    /// Adaptive Burdakov trust radius for session L-BFGS, starting at
    /// `radius`. A non-positive or non-finite `radius` turns it off,
    /// the default.
    ///
    /// The radius follows Algorithm 1 of Burdakov, Gong, Zikrin, and
    /// Yuan, Math. Program. Comput. 9, 101-134 (2017),
    /// <https://doi.org/10.1007/s12532-016-0109-7>, with their Section 9
    /// constants. The step is a ray truncation along the two-loop
    /// direction, the third L-BFGS variant in their comparison. It does
    /// not solve their trust-region subproblem.
    /// [`Self::set_lbfgs_trust`] is a different opt-in: it scales a long
    /// capped step and scores the Newton model. The two can both be
    /// stored. When this radius is on, the Euclidean L-BFGS step uses
    /// this ray and leaves the capped step and that Newton-model radius
    /// alone.
    ///
    /// With [`Self::set_project_rigid`] the rigid modes leave the
    /// direction first. The ray stops at the Euclidean radius, then at
    /// the per-atom or Euclidean cap. `rho` is the actual over the
    /// predicted energy drop. `rho = 1` when the energy changes by at
    /// most `1e-11 |f|`, so a rise that small is accepted. `rho < 0`
    /// refuses the step: `x` and the pairs stay. `rho < 0.25` sets the
    /// radius to `min(r/4, |s|/2)`. `rho >= 0.75` with `|s| >= 0.8 r`
    /// doubles it. A trial moved by the box or by the rigid projection
    /// is predicted from `-g^T s`. Whenever the radius falls below
    /// `1e-15`, the step keeps the previous point and returns
    /// [`Error::TrustCollapsed`]. When the slope `g^T d` is still NaN
    /// or infinite after the pairs are dropped, the step returns
    /// [`Error::Oracle`]. When it is finite and not negative, the step
    /// returns [`Error::NoDescent`]. Neither moves.
    ///
    /// On Euclidean L-BFGS without HiGHS this replaces [`Self::set_accept`]
    /// and the geometry step of [`Self::set_atom_maxmove`]. Other methods
    /// and manifolds, and the HiGHS step, ignore the radius. `forget` and
    /// `rebase` restore `radius`.
    pub fn set_lbfgs_trust_radius(&mut self, radius: f64) {
        let on = radius > 0.0 && radius.is_finite();
        self.lbfgs_burdakov_init = if on { radius } else { 0.0 };
        self.lbfgs_burdakov = self.lbfgs_burdakov_init;
    }

    /// Current Burdakov radius, or `None` when it is off. A session
    /// whose method, manifold or HiGHS step ignores the radius still
    /// reports the stored value.
    pub fn lbfgs_trust_radius(&self) -> Option<f64> {
        (self.lbfgs_burdakov_init > 0.0).then_some(self.lbfgs_burdakov)
    }

    fn use_lbfgs_burdakov(&self) -> bool {
        // NaN is not `<= 0`, so a non-finite stored radius stays on.
        let on = matches!(
            self.lbfgs_burdakov_init.partial_cmp(&0.0),
            Some(std::cmp::Ordering::Greater) | None
        ) && matches!(self.inner, Inner::Lbfgs(_))
            && matches!(self.manifold, ManifoldKind::Euclidean);
        #[cfg(feature = "highs")]
        let on = on && !self.highs;
        on
    }

    /// Two-loop direction of the stored pairs. `restart` drops them first.
    fn two_loop_direction(&mut self, grad: ArrayView1<f64>, restart: bool) -> Array1<f64> {
        let Inner::Lbfgs(solver) = &mut self.inner else {
            unreachable!("use_lbfgs_burdakov requires L-BFGS")
        };
        if restart {
            solver.forget();
        }
        solver.direction(grad)
    }

    /// One step under [`Self::set_lbfgs_trust_radius`]. One oracle call.
    fn lbfgs_burdakov_step<O>(
        &mut self,
        obj: &O,
        x: &mut Array1<f64>,
        value: f64,
        grad: Array1<f64>,
    ) -> Result<Report>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        let mut dir = self.two_loop_direction(grad.view(), false);
        let mut projected = self.strip_rigid(&mut dir, x);
        let mut gd = grad.dot2(&dir);
        if !gd.is_finite() || gd >= 0.0 {
            dir = self.two_loop_direction(grad.view(), true);
            projected = self.strip_rigid(&mut dir, x);
            gd = grad.dot2(&dir);
        }
        if !gd.is_finite() {
            return Err(Error::Oracle {
                what: "non-finite search direction",
            });
        }
        if gd >= 0.0 {
            return Err(Error::NoDescent { steps: self.steps });
        }
        let mut tau = (self.lbfgs_burdakov / l2(&dir)).min(1.0);
        if let Some(cap) = self.atom_maxmove {
            tau = tau.min(cap / max_atom_displacement(&dir));
        } else if let Some(cap) = self.control.maxmove_cap() {
            tau = tau.min(cap / l2(&dir));
        }
        let raw = &*x + &(tau * &dir);
        let trial = obj.bounds().clip(raw.view());
        let s = &trial - &*x;
        // q(tau d) = tau g^T d + tau^2/2 d^T B d, and d^T B d = -g^T d
        // only for d = -H g.
        let pred = if trial == raw && !projected {
            -gd * (tau - 0.5 * tau * tau)
        } else {
            -grad.dot2(&s)
        };
        let (tval, tgrad) = obj.value_and_gradient(trial.view());
        let ared = value - tval;
        let rho = if !tval.is_finite() || tgrad.iter().any(|g| !g.is_finite()) {
            f64::NEG_INFINITY
        } else if ared.abs() <= 1e-11 * value.abs() {
            1.0
        } else if pred > 0.0 {
            ared / pred
        } else {
            f64::NEG_INFINITY
        };
        self.lbfgs_burdakov = burdakov_radius(self.lbfgs_burdakov, rho, l2(&s));
        self.steps += 1;
        if self.lbfgs_burdakov < 1e-15 {
            self.remember(x, value, &grad);
            return Err(Error::TrustCollapsed { steps: self.steps });
        }
        if rho < 0.0 {
            self.remember(x, value, &grad);
            return Ok(self.report(value, x, &grad));
        }
        *x = trial;
        let new_grad = self.horizontal_grad(x, &tgrad);
        if let Inner::Lbfgs(solver) = &mut self.inner {
            solver.push_pair(s, &new_grad - &grad, Some(l2(&new_grad)));
        }
        self.remember(x, tval, &new_grad);
        Ok(self.report(tval, x, &new_grad))
    }

    /// [`Accept::None`] keeps the one trial it evaluated. A non-finite
    /// answer there is the point it would keep, so it is [`Error::Oracle`].
    /// [`Accept::Step`] refuses that trial and reports the last finite
    /// point. [`Accept::Energy`] and [`Accept::Nonmonotone`] already
    /// refuse it and may try a shorter one, so the same answer stays a
    /// refusal.
    fn missing_oracle_is_error(&self) -> bool {
        matches!(self.accept, Accept::None)
    }

    /// Default Euclidean L-BFGS: the eOn cap, no line search.
    /// [`Self::set_geometry_step`] keeps the geometry algorithm.
    fn use_eon_lbfgs(&self) -> bool {
        // Accept::Step is the one-oracle two-loop clip. The default
        // Accept::None session takes the eOn cap.
        if self.geometry_step == Some(true)
            || self.accept == Accept::Step
            || !matches!(self.lbfgs_step(), LbfgsStep::Capped { .. })
        {
            return false;
        }
        if !matches!(self.manifold, ManifoldKind::Euclidean) {
            return false;
        }
        if !matches!(self.inner, Inner::Lbfgs(_)) || self.constraints.is_some() {
            return false;
        }
        if self.use_lbfgs_burdakov() {
            return false;
        }
        #[cfg(feature = "highs")]
        if self.highs {
            return false;
        }
        true
    }

    fn shape_step(&mut self, x: &Array1<f64>, mut direction: Array1<f64>) -> Array1<f64> {
        if !self.project_rigid && matches!(self.manifold, ManifoldKind::Euclidean) {
            if let Some(mask) = self.frozen_mask(direction.len()) {
                mask.clear(&mut direction);
            }
            return direction;
        }
        self.remove_rigid(&mut direction, x);
        self.project_vec(x, &direction)
    }

    /// Trial point of a capped displacement. `steepest` reports that the
    /// direction had no quasi-Newton length, so a non-finite answer is
    /// not retried.
    fn capped_trial<O>(
        &self,
        obj: &O,
        x: &Array1<f64>,
        step: &Array1<f64>,
        steepest: bool,
    ) -> Result<(Array1<f64>, f64, Array1<f64>)>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        let motion = max_atom_displacement(step);
        if !motion.is_finite() || motion <= 0.0 {
            return Err(Error::LbfgsCap {
                what: "the capped step is zero",
            });
        }
        let trial = crate::step::clip_owned(obj.bounds(), x + step);
        let taken = max_atom_displacement(&(&trial - x));
        if !taken.is_finite() || taken <= 0.0 {
            return Err(Error::OffManifold {
                kind: self.manifold.as_str(),
            });
        }
        let (value, grad) = obj.value_and_gradient(trial.view());
        if !crate::step::finite(value, grad.view()) {
            return Err(if steepest {
                crate::step::non_finite()
            } else {
                Error::Oracle {
                    what: "non-finite quasi-Newton trial",
                }
            });
        }
        Ok((trial, value, grad))
    }

    /// Curvature probe of the first eOn step, clipped to the box.
    /// The quotient uses the displacement that remains inside the box.
    fn eon_fd_seed<O>(&self, obj: &O, x: &Array1<f64>, g: &Array1<f64>) -> crate::lbfgs::EonSeed
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        use crate::lbfgs::{EON_FINITE_DIFFERENCE, EON_INVERSE_CURVATURE, EonSeed};
        let force = g.mapv(|v| -v);
        let norm = l2(&force);
        if !(norm.is_finite() && norm > 0.0) {
            return EonSeed::Scale(EON_INVERSE_CURVATURE);
        }
        let u = &force / norm;
        let raw = x + &(EON_FINITE_DIFFERENCE * &u);
        let probe = crate::step::clip_owned(obj.bounds(), raw);
        let along = (&probe - x).dot2(&u);
        if !(along.is_finite() && along > 0.0) {
            return EonSeed::Scale(EON_INVERSE_CURVATURE);
        }
        let (value, grad) = obj.value_and_gradient(probe.view());
        if !crate::step::finite(value, grad.view()) {
            return EonSeed::Steepest;
        }
        let curvature = (&grad - g).dot2(&u) / along;
        if curvature.is_finite() && curvature > 0.0 {
            EonSeed::Scale(1.0 / curvature)
        } else {
            EonSeed::Steepest
        }
    }

    /// One eOn L-BFGS step. A caller's move since the last step is a
    /// curvature pair. A non-finite quasi-Newton trial is retried once
    /// along `H0` times the force. A second non-finite trial restores the
    /// pairs, the caller's included, and returns [`Error::Oracle`].
    fn eon_lbfgs_step<O>(
        &mut self,
        obj: &O,
        x: &mut Array1<f64>,
        grad: Array1<f64>,
    ) -> Result<Report>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        use crate::lbfgs::{EON_INVERSE_CURVATURE, EonSeed};
        if self.lindh_spec.is_some() {
            let xs: Vec<f64> = x.iter().copied().collect();
            let gs: Vec<f64> = grad.iter().copied().collect();
            self.ensure_lindh(&xs, &gs, |p| obj.grad(ArrayView1::from(p)));
        }
        let cap = self.motion_cap()?;
        let mut txn = match &mut self.inner {
            Inner::Lbfgs(solver) => solver.begin_txn(),
            _ => {
                return Err(Error::LbfgsCap {
                    what: "requires an L-BFGS session",
                });
            }
        };
        if !self.same_last_x(x)
            && let Some(previous) = self.last_pos.as_ref().filter(|p| p.len() == x.len())
        {
            let prev = previous.as_slice().unwrap_or(&[]);
            let xs = x.as_slice().unwrap_or(&[]);
            let gold = self.last_grad.as_slice().unwrap_or(&[]);
            let gnew = grad.as_slice().unwrap_or(&[]);
            if let Inner::Lbfgs(solver) = &mut self.inner {
                solver.store_pos_diff(prev, xs, gold, gnew, &mut txn);
            }
        }
        let wants_fd = match &self.inner {
            Inner::Lbfgs(solver) => solver.eon_wants_fd(),
            _ => false,
        };
        let seed = if wants_fd {
            self.eon_fd_seed(obj, x, &grad)
        } else {
            match &self.inner {
                Inner::Lbfgs(solver) => solver.eon_seed(),
                _ => EonSeed::Scale(EON_INVERSE_CURVATURE),
            }
        };
        let h0 = match seed {
            EonSeed::Scale(h) => h,
            EonSeed::Steepest => EON_INVERSE_CURVATURE,
        };
        let proposed = match self.eon_propose(obj, x, &grad, cap, seed, &mut txn) {
            Ok(point) => point,
            Err(CappedMiss::Retry) => {
                if let Inner::Lbfgs(solver) = &mut self.inner {
                    solver.forget_txn(&mut txn);
                }
                let force = grad.mapv(|v| -v);
                let seeded = match &self.inner {
                    Inner::Lbfgs(solver) => solver
                        .exp_apply(force.view())
                        .unwrap_or_else(|| h0 * &force),
                    _ => h0 * &force,
                };
                let step = self.shape_step(x, cap_displacement_atom(&seeded, cap));
                let step = match self.tangent_displacement(&grad, step) {
                    Ok(Some(step)) => step,
                    Ok(None) => {
                        if let Inner::Lbfgs(solver) = &mut self.inner {
                            solver.rollback_txn(txn);
                        }
                        return self.level_set_stay(obj, x);
                    }
                    Err(err) => {
                        if let Inner::Lbfgs(solver) = &mut self.inner {
                            solver.rollback_txn(txn);
                        }
                        return Err(err);
                    }
                };
                match self.capped_trial(obj, x, &step, true) {
                    Ok(point) => point,
                    Err(err) => {
                        if let Inner::Lbfgs(solver) = &mut self.inner {
                            solver.rollback_txn(txn);
                        }
                        return Err(err);
                    }
                }
            }
            Err(CappedMiss::LevelStay) => {
                if let Inner::Lbfgs(solver) = &mut self.inner {
                    solver.rollback_txn(txn);
                }
                return self.level_set_stay(obj, x);
            }
            Err(CappedMiss::Stop(err)) => {
                if let Inner::Lbfgs(solver) = &mut self.inner {
                    solver.rollback_txn(txn);
                }
                return Err(err);
            }
        };
        let (trial, mut tval, mut tgrad) = proposed;
        let old = x.clone();
        let gold = grad;
        *x = trial;
        if self.level_set.is_some()
            && let Err(err) = self.retract_level_set_here(obj, x, &mut tval, &mut tgrad)
        {
            *x = old;
            if let Inner::Lbfgs(solver) = &mut self.inner {
                solver.rollback_txn(txn);
            }
            return Err(err);
        }
        let grad = self.horizontal_grad(x, &tgrad);
        let stayed = self.level_set.is_some()
            && x.iter()
                .zip(old.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits());
        if stayed {
            if let Inner::Lbfgs(solver) = &mut self.inner {
                solver.rollback_txn(txn);
            }
            self.remember(x, tval, &grad);
            self.steps += 1;
            return Ok(self.report(tval, x, &grad));
        }
        let y_prev = gold.as_slice().unwrap_or(&[]);
        let y_new = grad.as_slice().unwrap_or(&[]);
        let prev = old.as_slice().unwrap_or(&[]);
        let xs = x.as_slice().unwrap_or(&[]);
        if let Inner::Lbfgs(solver) = &mut self.inner {
            solver.store_pos_diff(prev, xs, y_prev, y_new, &mut txn);
            solver.commit_txn(txn);
        }
        self.remember(x, tval, &grad);
        self.steps += 1;
        Ok(self.report(tval, x, &grad))
    }

    /// Euclidean eOn proposal and its trial.
    fn eon_propose<O>(
        &mut self,
        obj: &O,
        x: &Array1<f64>,
        grad: &Array1<f64>,
        cap: f64,
        seed: crate::lbfgs::EonSeed,
        txn: &mut crate::lbfgs::Txn,
    ) -> std::result::Result<(Array1<f64>, f64, Array1<f64>), CappedMiss>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        let take = match &mut self.inner {
            Inner::Lbfgs(solver) => solver.eon_step_from_seed(grad.view(), cap, seed, txn),
            _ => None,
        };
        let Some(take) = take else {
            return Err(CappedMiss::Stop(Error::LbfgsCap {
                what: "the capped step is zero",
            }));
        };
        let step = self.shape_step(x, take.step);
        let step = match self.tangent_displacement(grad, step) {
            Ok(Some(step)) => step,
            Ok(None) => return Err(CappedMiss::LevelStay),
            Err(err) => return Err(CappedMiss::Stop(err)),
        };
        let result = self.capped_trial(obj, x, &step, take.fallback);
        if let Inner::Lbfgs(solver) = &mut self.inner {
            solver.recycle(step);
        }
        match result {
            Ok(point) => Ok(point),
            Err(Error::Oracle {
                what: "non-finite quasi-Newton trial",
            }) => Err(CappedMiss::Retry),
            Err(err) => Err(CappedMiss::Stop(err)),
        }
    }

    /// The geometry step is the explicit flag, or a Wolfe session that
    /// has a per-atom cap. The default eOn cap is not this path.
    fn use_geometry_lbfgs(&self) -> bool {
        // An explicit per-atom cap on a Wolfe session is the geometry
        // step unless the caller turned it off. Accept::Step keeps the
        // one-oracle two-loop. The implicit default cap does not select
        // this path.
        let wolfe_cap = matches!(self.lbfgs_step(), LbfgsStep::Wolfe)
            && self.geometry_step.is_none()
            && self.atom_maxmove_set
            && self.atom_maxmove.is_some()
            && self.accept != Accept::Step
            && self.ase_search.is_none();
        if self.geometry_step != Some(true) && !wolfe_cap {
            return false;
        }
        if self.atom_maxmove.is_none() || !matches!(self.manifold, ManifoldKind::Euclidean) {
            return false;
        }
        if !matches!(self.inner, Inner::Lbfgs(_)) {
            return false;
        }
        #[cfg(feature = "highs")]
        if self.highs {
            return false;
        }
        true
    }

    fn apply_geometry_curvature(
        &mut self,
        sy: f64,
        yy: f64,
        h0: &mut f64,
        force: &Array1<f64>,
        cap: f64,
        forced: &mut Option<Array1<f64>>,
    ) {
        let curvature = if sy.is_finite() && yy.is_finite() && sy != 0.0 {
            yy / sy
        } else {
            -1.0
        };
        if curvature < 0.0 {
            if let Inner::Lbfgs(solver) = &mut self.inner {
                solver.forget();
            }
            *forced = Some(cap_displacement_atom(
                &self.geometry_scaled_force(force, 1000.0),
                cap,
            ));
        } else if sy > 0.0 && yy > 0.0 {
            *h0 = sy / yy;
        }
    }

    /// Capped Cartesian L-BFGS step: severely clipped starts estimate inverse
    /// curvature by finite difference; ordinary starts use `0.1 I`. Later
    /// iterations use `sy/yy`. The finite-difference probe is clipped to the
    /// objective bounds, and the quotient uses the displacement that remains
    /// inside the box. Curvature pairs are reset when curvature is negative,
    /// the uncapped step exceeds the per-atom cap, or the step opposes the
    /// force. Trials use monotone acceptance after a stiffness probe and a
    /// five-value nonmonotone window otherwise, with at most ten halvings
    /// before a short steepest step.
    /// An installed exponential preconditioner replaces that scalar seed:
    /// the two-loop applies `P^{-1}`, and a reset that would have stepped
    /// along `h0` times the force steps along `P^{-1}` times the force.
    /// Those steepest fallbacks use `P^{-1}` as well. A failed solve falls
    /// back to the scalar seed. The cap still limits the displacement.
    fn geometry_lbfgs_step<O>(
        &mut self,
        obj: &O,
        x: &mut Array1<f64>,
        value: f64,
        mut grad: Array1<f64>,
    ) -> Result<Report>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        let cap = self.atom_maxmove.unwrap_or(0.2);
        let nominal_motion = max_atom_displacement(&(self.istep * grad.mapv(|g| -g)));
        let stiff = *self
            .geometry_lbfgs_stiff
            .get_or_insert(nominal_motion >= 64.0 * cap);
        let mut h0 = if stiff { 0.01 } else { 0.1 };
        let mut forced: Option<Array1<f64>> = None;
        let force = grad.mapv(|g| -g);
        let cached = self.same_last_x(x);
        if !cached {
            if let Some(previous) = self.last_pos.clone() {
                let s = &*x - &previous;
                let y = &grad - &self.last_grad;
                let sy = s.dot2(&y);
                let yy = y.dot2(&y);
                self.apply_geometry_curvature(sy, yy, &mut h0, &force, cap, &mut forced);
                if forced.is_none()
                    && let Inner::Lbfgs(solver) = &mut self.inner
                {
                    solver.push_geometry(s, y);
                }
            }
        } else {
            let (have, sy, yy) = match &self.inner {
                Inner::Lbfgs(solver) => (solver.have_curvature, solver.last_sy, solver.last_yy),
                _ => (false, 0.0, 0.0),
            };
            if have {
                self.apply_geometry_curvature(sy, yy, &mut h0, &force, cap, &mut forced);
            }
        }
        if stiff && forced.is_none() && self.steps == 0 {
            let fnorm = l2(&force);
            if fnorm > 0.0 {
                let unit = &force / fnorm;
                // 0.01 is the eOn probe length. Clip before the evaluation:
                // the raw point can lie outside the objective box.
                let raw = &*x + &(0.01 * &unit);
                let probe = obj.bounds().clip(raw.view());
                let along = (&probe - &*x).dot2(&unit);
                let curvature = if along > 0.0 && along.is_finite() {
                    let (_efd, gfd) = obj.value_and_gradient(probe.view());
                    let delta = &gfd - &grad;
                    delta.dot2(&unit) / along
                } else {
                    -1.0
                };
                if curvature > 0.0 && curvature.is_finite() {
                    h0 = 1.0 / curvature;
                } else if let Inner::Lbfgs(solver) = &mut self.inner {
                    solver.forget();
                    forced = Some(cap_displacement_atom(
                        &self.geometry_scaled_force(&force, 1000.0),
                        cap,
                    ));
                }
            }
        }
        let direction = if let Some(dir) = forced {
            dir
        } else {
            let mut direction = match &self.inner {
                Inner::Lbfgs(solver) => solver.direction_h0(grad.view(), h0),
                _ => h0 * &force,
            };
            direction = self.project_vec(x, &direction);
            let motion = max_atom_displacement(&direction);
            if motion >= cap {
                if let Inner::Lbfgs(solver) = &mut self.inner {
                    solver.forget();
                }
                cap_displacement_atom(&self.geometry_seed_force(&force, h0), cap)
            } else {
                let dn = l2(&direction);
                let fnorm = l2(&force);
                if dn > 0.0 && fnorm > 0.0 {
                    let cosine = (direction.dot2(&force) / (dn * fnorm)).clamp(-1.0, 1.0);
                    if cosine < 0.0 {
                        if let Inner::Lbfgs(solver) = &mut self.inner {
                            solver.forget();
                        }
                        direction =
                            cap_displacement_atom(&self.geometry_seed_force(&force, h0), cap);
                    }
                }
                cap_displacement_atom(&direction, cap)
            }
        };
        let reference = if stiff {
            value
        } else {
            self.e_hist
                .iter()
                .copied()
                .fold(value, |largest, candidate| largest.max(candidate))
        };
        let mut alpha = 1.0;
        let mut accepted = false;
        let mut trial = x.clone();
        let mut tval = value;
        let mut tgrad = grad.clone();
        for _ in 0..10 {
            trial = obj.bounds().clip((&*x + alpha * &direction).view());
            let ev = obj.value_and_gradient(trial.view());
            tval = ev.0;
            tgrad = ev.1;
            if tval.is_finite() && tval - reference <= 1.0e-8 {
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            if let Inner::Lbfgs(solver) = &mut self.inner {
                solver.forget();
            }
            let sd = cap_displacement_atom(&self.geometry_scaled_force(&force, 0.1), cap);
            trial = obj.bounds().clip((&*x + &sd).view());
            let ev = obj.value_and_gradient(trial.view());
            tval = ev.0;
            tgrad = ev.1;
        }
        if !stiff {
            self.e_hist.push_back(tval);
            if self.e_hist.len() > 5 {
                self.e_hist.pop_front();
            }
        }
        let old = x.clone();
        let gold = grad.clone();
        *x = trial;
        grad = self.horizontal_grad(x, &tgrad);
        let s = &*x - &old;
        let y = &grad - &gold;
        if let Inner::Lbfgs(solver) = &mut self.inner {
            solver.note_curvature(&s, &y);
            if solver.have_curvature {
                let sy = solver.last_sy;
                let yy = solver.last_yy;
                let curvature = if sy != 0.0 { yy / sy } else { -1.0 };
                if curvature >= 0.0 {
                    solver.push_geometry(s, y);
                }
            }
        }
        self.remember(x, tval, &grad);
        self.steps += 1;
        let gnorm = self.stationarity_norm(x, &grad);
        Ok(self.finish(
            tval,
            x,
            &grad,
            gnorm,
            self.control.classify(gnorm, self.free_len(obj.bounds())),
        ))
    }

    fn saddle_escape_enabled(&self) -> bool {
        #[cfg(feature = "highs")]
        if self.highs {
            return false;
        }
        matches!(self.inner, Inner::Newton { .. } | Inner::Dogleg { .. })
    }

    /// Lowest eigenvector of the `n` by `n` `hess` when its eigenvalue lies
    /// below the stationarity tolerance.
    ///
    /// # Errors
    ///
    /// [`Error::MinimumUnverified`] when the eigenvalues cannot be found.
    fn unstable_mode(&self, hess: &Array2<f64>, n: usize) -> Result<Option<Array1<f64>>> {
        if n == 0 {
            return Ok(None);
        }
        let unverified = |what| Error::MinimumUnverified { what };
        if hess.dim() != (n, n) {
            return Err(unverified("the Hessian has the wrong shape"));
        }
        if hess.iter().any(|v| !v.is_finite()) {
            return Err(unverified("the Hessian is not finite"));
        }
        let fro = crate::vecops::dot_iter(hess.iter().map(|&v| (v, v))).sqrt();
        let tol = self.control.gtol.abs().max(1.0e-6).max(1.0e-8 * fro);
        if !tol.is_finite() {
            return Err(unverified("the norm of the Hessian overflows"));
        }
        let failed = || unverified("the eigenvalue solve of the Hessian failed");
        let (value, vector) = if n <= 160 {
            let (evals, evecs) = sym_eig_jacobi(hess.clone());
            let k = lowest(evals.iter().copied()).ok_or_else(failed)?;
            (evals[k], evecs.column(k).to_owned())
        } else {
            struct Mat<'a>(&'a Array2<f64>);
            impl ApplyHessian for Mat<'_> {
                fn apply_hessian(&self, _x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
                    self.0.dot2(&v)
                }
            }
            let mut seed = Array1::zeros(n);
            for i in 0..n {
                seed[i] = ((i % 11) as f64) - 5.0;
            }
            let ritz = crate::lowest_mode(
                &Mat(hess),
                seed.view(),
                seed.view(),
                &crate::EigenParams {
                    kind: crate::EigensolverKind::Lanczos,
                    krylov: 48.min(n),
                    ..crate::EigenParams::default()
                },
            );
            // A Ritz value is never below the lowest eigenvalue. It can show
            // that a direction is unstable, but not that none is.
            match ritz {
                Ok(found) if found.value < -tol => (found.value, found.vector),
                _ if no_eigenvalue_below(hess, tol) => return Ok(None),
                _ => {
                    let entries: Vec<f64> = hess.iter().copied().collect();
                    let dense = crate::sym_eigh(&entries, n).map_err(|_| failed())?;
                    let k = lowest(dense.values.iter().copied()).ok_or_else(failed)?;
                    let vector = (0..n).map(|row| dense.vectors[row * n + k]).collect();
                    (dense.values[k], vector)
                }
            }
        };
        Ok((value < -tol).then_some(vector))
    }

    /// Move off a converged saddle along the lowest Hessian mode, scaled to
    /// the per-atom cap. Analytic Hessian only; at most four kicks per solve.
    ///
    /// # Errors
    ///
    /// [`Error::MinimumUnverified`] when the check for an unstable direction
    /// fails, or the objective is not finite at the step along it.
    pub(crate) fn leave_saddle<O>(
        &mut self,
        obj: &O,
        x: &mut Array1<f64>,
        value: &mut f64,
        grad: &mut Array1<f64>,
    ) -> Result<()>
    where
        O: HessianObjective + ?Sized,
    {
        loop {
            let gnorm = self.stationarity_norm(x, grad);
            if gnorm > self.control.gtol || self.saddle_kicks >= 4 {
                return Ok(());
            }
            let mut hess = obj.hessian(x.view());
            if let Some(mask) = self.frozen_mask(hess.nrows()) {
                mask.hold_hessian(&mut hess);
            }
            let Some(mut mode) = self.unstable_mode(&hess, x.len())? else {
                return Ok(());
            };
            if let Some(mask) = self.frozen_mask(mode.len()) {
                mask.clear(&mut mode);
                if crate::vecops::nrm2(mode.view()) == 0.0 {
                    return Ok(());
                }
            }
            let cap = self
                .atom_maxmove
                .unwrap_or_else(|| self.control.istep.max(1.0e-8));
            let step = scale_displacement_to_atom_cap(&mode, cap);
            let trial = obj.bounds().clip((&*x + &step).view());
            let (v, g) = obj.value_and_gradient(trial.view());
            if !crate::step::finite(v, g.view()) {
                return Err(Error::MinimumUnverified {
                    what: "the objective is not finite along the unstable direction",
                });
            }
            *x = trial;
            *value = v;
            *grad = self.horizontal_grad(x, &g);
            self.saddle_kicks = self.saddle_kicks.saturating_add(1);
            if let Inner::Dogleg { radius } = &mut self.inner {
                *radius = self.control.istep.max(1.0e-8);
            }
            self.remember(x, *value, grad);
        }
    }

    fn report_or_escape<O>(
        &mut self,
        obj: &O,
        x: &mut Array1<f64>,
        mut value: f64,
        mut grad: Array1<f64>,
    ) -> Result<Report>
    where
        O: HessianObjective + ?Sized,
    {
        if self.saddle_escape_enabled() && self.stationarity_norm(x, &grad) <= self.control.gtol {
            self.leave_saddle(obj, x, &mut value, &mut grad)?;
        }
        let gnorm = self.stationarity_norm(x, &grad);
        Ok(self.finish(
            value,
            x,
            &grad,
            gnorm,
            self.control.classify(gnorm, self.free_len(obj.bounds())),
        ))
    }

    fn step_hess_inner<O>(&mut self, obj: &O, x: &mut Array1<f64>) -> Result<Report>
    where
        O: HessianObjective + ?Sized,
    {
        if x.len() != self.dim || self.dim != Objective::dim(obj) {
            return Err(Error::Dim {
                got: x.len(),
                dim: self.dim,
            });
        }
        self.check_manifold(x.len())?;
        self.note_bounds(obj.bounds());
        let newton_kind = match &self.inner {
            Inner::Newton { kind } => Some(*kind),
            Inner::Lbfgs(_) => match self.qn_step {
                QnStep::Newton => Some(NewtonKind::Shifted),
                QnStep::Rfo => Some(NewtonKind::Rfo),
                QnStep::TwoLoop => None,
            },
            Inner::Dogleg { .. } => None,
            // A missed early return must not fall through to `obj.hessian`.
            Inner::NewtonCg { .. } | Inner::NewtonPcg { .. } => {
                return self.step_newton_cg(obj, x, &FiniteDifference);
            }
            _ => return self.step_first_order(obj, x),
        };
        let retry = self.dogleg_retry.take();
        let cached = if retry.is_some() {
            self.plain_dogleg()
                && self.last_pos.as_ref().is_some_and(|p| {
                    p.len() == x.len()
                        && p.iter()
                            .zip(x.iter())
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                })
        } else {
            self.same_last_x(x)
        };
        if !cached {
            *x = obj.bounds().clip(x.view());
        }
        let (mut value, mut grad) = if cached {
            (self.last_value, self.last_grad.clone())
        } else {
            obj.value_and_gradient(x.view())
        };
        grad = self.horizontal_grad(x, &grad);
        if !cached
            && !self.manifold.is_flat()
            && let Some(previous) = self.last_pos.clone()
        {
            self.transport_stored_pairs(&previous, x);
        }
        let gnorm = self.stationarity_norm(x, &grad);
        if self
            .control
            .halt(gnorm, self.free_len(obj.bounds()))
            .is_some()
        {
            return self.report_or_escape(obj, x, value, grad);
        }
        let mut hess = match retry {
            Some(hess) if cached => *hess,
            _ => obj.hessian(x.view()),
        };
        if let Some(mask) = self.frozen_mask(hess.nrows()) {
            mask.hold_hessian(&mut hess);
        }
        if matches!(self.inner, Inner::Dogleg { .. }) {
            return self.step_dogleg(obj, x, value, grad, hess);
        }
        #[cfg(feature = "highs")]
        if self.highs {
            let center: Option<(usize, usize)> = None;
            let feasible = if self.has_coordinate_box()
                || self.highs_trust.is_some()
                || !self.equalities.is_empty()
            {
                let mut model_hess = hess.clone();
                if newton_kind == Some(NewtonKind::Rfo) {
                    let (_, shift) = crate::sella_step::rfo_step_and_shift(&hess, &grad, 0, 1.0);
                    for k in 0..self.dim {
                        model_hess[(k, k)] -= shift;
                    }
                }
                Ok(crate::lbfgs_qp::highs_feasible_step_boxed(
                    None,
                    Some(&model_hess),
                    &grad,
                    self.atom_maxmove,
                    self.highs_trust.or(self.control.maxmove_cap()),
                    center,
                    self.has_coordinate_box().then(|| (x.view(), obj.bounds())),
                    &self.equalities,
                    &self.highs_options,
                )?)
            } else {
                crate::lbfgs_qp::highs_feasible_step_with_options(
                    None,
                    Some(&hess),
                    &grad,
                    self.atom_maxmove,
                    self.control.maxmove_cap(),
                    center,
                    &self.highs_options,
                )
            };
            let feasible = match feasible {
                Err(Error::HighsTimedOut { .. }) => {
                    self.highs_timeouts += 1;
                    None
                }
                other => other.ok(),
            };
            if let Some(mut dir) = feasible {
                if let Some(mask) = self.frozen_mask(dir.len()) {
                    mask.clear(&mut dir);
                }
                let old = x.clone();
                let gold = grad.clone();
                let allow_gradient_fallback = !self.has_coordinate_box()
                    && self.highs_trust.is_none()
                    && self.equalities.is_empty();
                let (npos, nval, ngrad, moved, _, trial_missing) =
                    crate::accept::accept_step_with_fallback(
                        obj,
                        x,
                        value,
                        &gold,
                        &dir,
                        &self.control,
                        self.accept,
                        &mut self.e_hist,
                        None,
                        &self.manifold,
                        allow_gradient_fallback,
                        false,
                    );
                if trial_missing {
                    return Err(crate::step::non_finite());
                }
                if moved {
                    *x = npos;
                    value = nval;
                    grad = ngrad;
                }
                grad = self.horizontal_grad(x, &grad);
                self.remember(x, value, &grad);
                if !self.manifold.is_flat() {
                    self.transport_stored_pairs(&old, x);
                }
                let pair = if x.iter().zip(old.iter()).any(|(a, b)| a != b) {
                    let (s, y) = self.lbfgs_sy(&old, x, &gold, &grad);
                    Some((s, y, l2(&grad)))
                } else {
                    None
                };
                if let (Inner::Lbfgs(solver), Some((s, y, gn))) = (&mut self.inner, pair) {
                    solver.push_pair(s, y, Some(gn));
                }
                self.steps += 1;
                return self.report_or_escape(obj, x, value, grad);
            }
        }
        let mut dir = if let Some(kind) = newton_kind {
            match kind {
                NewtonKind::Shifted => shifted_newton(&hess, &grad),
                NewtonKind::Rfo => rfo_direction(&hess, &grad),
            }
        } else if let Inner::Lbfgs(solver) = &self.inner {
            solver.direction_with_precon(grad.view(), Some(&hess))
        } else {
            return self.step_first_order(obj, x);
        };
        dir = self.project_vec(x, &dir);
        let old = x.clone();
        let gold = grad.clone();
        let (npos, nval, ngrad, moved, trial_missing) = accept_step(
            obj,
            x,
            value,
            &gold,
            &dir,
            Acceptance {
                control: &self.control,
                accept: self.accept,
                e_hist: &mut self.e_hist,
                atom_maxmove: self.atom_maxmove,
                manifold: &self.manifold,
            },
        );
        // Newton, RFO and the Hessian L-BFGS direction take this one trial.
        // A non-finite answer is not kept, and the radius and pairs stay.
        if trial_missing {
            return Err(crate::step::non_finite());
        }
        if moved {
            *x = npos;
            value = nval;
            grad = ngrad;
        }
        grad = self.horizontal_grad(x, &grad);
        self.remember(x, value, &grad);
        if !self.manifold.is_flat() {
            self.transport_stored_pairs(&old, x);
        }
        let pair = if x.iter().zip(old.iter()).any(|(a, b)| a != b) {
            let (s, y) = self.lbfgs_sy(&old, x, &gold, &grad);
            Some((s, y, l2(&grad)))
        } else {
            None
        };
        if let (Inner::Lbfgs(solver), Some((s, y, gn))) = (&mut self.inner, pair) {
            solver.push_pair(s, y, Some(gn));
        }
        self.steps += 1;
        self.report_or_escape(obj, x, value, grad)
    }

    /// One GROMACS `integrator = steep` trial.
    fn gromacs_steep_step<O>(
        &mut self,
        obj: &O,
        x: &mut Array1<f64>,
        value: f64,
        grad: Array1<f64>,
    ) -> Result<Report>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        let mut overlay = std::mem::replace(&mut self.overlay, Overlay::None);
        let result = match &mut overlay {
            Overlay::GromacsSteep(state) => {
                let mut displacement = state.displacement(grad.view());
                displacement = self.project_vec(x, &displacement);
                let trial = if self.manifold.is_flat() {
                    let mut trial = self.manifold.retract(x, &displacement);
                    apply_caps(x, &mut trial, self.atom_maxmove, self.control.maxmove_cap());
                    obj.bounds().clip(trial.view())
                } else {
                    match retract_within_cap(
                        obj,
                        x,
                        &displacement,
                        self.atom_maxmove,
                        self.control.maxmove_cap(),
                        &self.manifold,
                    ) {
                        Some((trial, _)) => trial,
                        None => x.clone(),
                    }
                };
                if trial == *x {
                    let norm = self.stationarity_norm(x, &grad);
                    self.remember(x, value, &grad);
                    Ok(self.finish(value, x, &grad, norm, Status::MachinePrecision))
                } else {
                    let (trial_value, trial_raw) = obj.value_and_gradient(trial.view());
                    if !trial_value.is_finite() || trial_raw.iter().any(|g| !g.is_finite()) {
                        Err(Error::Oracle {
                            what: "non-finite value or gradient",
                        })
                    } else if state.update(value, trial_value) {
                        *x = trial;
                        let trial_grad = self.horizontal_grad(x, &trial_raw);
                        let norm = self.stationarity_norm(x, &trial_grad);
                        self.remember(x, trial_value, &trial_grad);
                        self.steps += 1;
                        Ok(self.finish(
                            trial_value,
                            x,
                            &trial_grad,
                            norm,
                            self.control.classify(norm, self.free_len(obj.bounds())),
                        ))
                    } else {
                        let norm = self.stationarity_norm(x, &grad);
                        self.remember(x, value, &grad);
                        self.steps += 1;
                        Ok(self.finish(value, x, &grad, norm, Status::Iterating))
                    }
                }
            }
            _ => unreachable!("GROMACS steep overlay"),
        };
        self.overlay = overlay;
        result
    }

    fn gpmin_step<O>(
        &mut self,
        obj: &O,
        x: &mut Array1<f64>,
        value: f64,
        grad: Array1<f64>,
    ) -> Result<Report>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        if !self.manifold.is_flat() {
            return Err(Error::GpMin {
                what: "GPMin requires a flat Euclidean coordinate space",
            });
        }
        let mut overlay = std::mem::replace(&mut self.overlay, Overlay::None);
        let result = match &mut overlay {
            Overlay::GpMin(Some(state)) => {
                let atom_cap = self.atom_maxmove;
                let euclid_cap = self.control.maxmove_cap();
                let gtol = self.control.gtol;
                let gnorm0 = self.stationarity_norm(x, &grad);
                let outcome = state.step_from_evaluated(
                    x,
                    value,
                    &grad,
                    gnorm0,
                    atom_cap,
                    euclid_cap,
                    gtol,
                    |trial| {
                        let clipped = obj.bounds().clip(trial.view());
                        let (trial_val, trial_raw) = obj.value_and_gradient(clipped.view());
                        if !trial_val.is_finite() || trial_raw.iter().any(|g| !g.is_finite()) {
                            return Err(Error::Oracle {
                                what: "non-finite value or gradient",
                            });
                        }
                        let trial_grad = self.horizontal_grad(&clipped, &trial_raw);
                        let trial_norm = self.stationarity_norm(&clipped, &trial_grad);
                        Ok((trial_val, trial_grad, trial_norm))
                    },
                );
                match outcome {
                    Ok(out) => {
                        *x = obj.bounds().clip(out.x.view());
                        self.remember(x, out.value, &out.grad);
                        self.steps += 1;
                        let status =
                            if out.stalled_machine && !self.control.converged(out.grad_norm) {
                                Status::MachinePrecision
                            } else {
                                self.control
                                    .classify(out.grad_norm, self.free_len(obj.bounds()))
                            };
                        Ok(self.finish(out.value, x, &out.grad, out.grad_norm, status))
                    }
                    Err(err) => Err(err),
                }
            }
            Overlay::GpMin(None) => Err(Error::GpMin {
                what: "dimension must be positive",
            }),
            _ => unreachable!("GPMin overlay"),
        };
        self.overlay = overlay;
        result
    }

    fn gromacs_lbfgs_trial<O>(
        &mut self,
        obj: &O,
        origin: &Array1<f64>,
        direction: ArrayView1<'_, f64>,
        alpha: f64,
    ) -> Result<GromacsLbfgsPoint>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        let displacement = direction.mapv(|component| alpha * component);
        let retracted = self.manifold.retract(origin, &displacement);
        let coords = obj.bounds().clip(retracted.view());
        let (value, raw_gradient) = obj.value_and_gradient(coords.view());
        let gradient = self.horizontal_grad(&coords, &raw_gradient);
        if !value.is_finite() || gradient.iter().any(|component| !component.is_finite()) {
            return Err(Error::Oracle {
                what: "non-finite value or gradient",
            });
        }
        let force = self.project_vec(&coords, &gradient.mapv(|component| -component));
        let derivative = crate::vecops::dot(gradient.view(), direction);
        Ok(GromacsLbfgsPoint {
            alpha,
            value,
            gradient,
            force,
            derivative,
            coords,
        })
    }

    /// One GROMACS 2025.4 `integrator = l-bfgs` iteration.
    ///
    /// The bracket keeps the directional derivatives of the opening A and
    /// C points. `do_lbfgs` computes `gpa` and `gpc` once and keeps
    /// interpolating with them after either endpoint is replaced
    /// (`minimize.cpp` lines 2343-2561).
    fn gromacs_lbfgs_step<O>(
        &mut self,
        obj: &O,
        x: &mut Array1<f64>,
        value: f64,
        grad: Array1<f64>,
    ) -> Result<Report>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        let mut state = match std::mem::replace(&mut self.overlay, Overlay::None) {
            Overlay::GromacsLbfgs(state) => state,
            other => {
                self.overlay = other;
                unreachable!("GROMACS L-BFGS overlay");
            }
        };
        let result = self.gromacs_lbfgs_step_held(obj, x, value, grad, &mut state);
        self.overlay = Overlay::GromacsLbfgs(state);
        result
    }

    fn gromacs_lbfgs_step_held<O>(
        &mut self,
        obj: &O,
        x: &mut Array1<f64>,
        value: f64,
        grad: Array1<f64>,
        state: &mut Box<GromacsLbfgs>,
    ) -> Result<Report>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        // Stationarity reads the overlay. Put the state back for that
        // read, then take it out again so the rest of the step can
        // mutate it without aliasing `self`.
        let norm_of = |solver: &mut Self,
                       state: &mut Box<GromacsLbfgs>,
                       at: &Array1<f64>,
                       g: &Array1<f64>| {
            let held = std::mem::replace(state, Box::new(GromacsLbfgs::new(solver.dim)));
            solver.overlay = Overlay::GromacsLbfgs(held);
            let norm = solver.stationarity_norm(at, g);
            if let Overlay::GromacsLbfgs(held) =
                std::mem::replace(&mut solver.overlay, Overlay::None)
            {
                *state = held;
            }
            norm
        };

        // The horizontal gradient is already zero on a frozen coordinate,
        // and `project_vec` clears one that a rigid mode would write back.
        // The direction, the stored pairs and the curvature therefore
        // carry no frozen component. GROMACS writes zero into the stored
        // search direction there (`minimize.cpp` 2023.3, lines 2205-2216
        // and 2654-2663).
        let force = self.project_vec(x, &grad.mapv(|component| -component));
        let force_norm = crate::gromacs::euclidean_norm_stable(force.view());
        state.initialize(force.view(), force_norm)?;
        let projected_direction = self.project_vec(x, &state.direction().to_owned());
        state.set_direction(projected_direction);
        let direction = state.direction().to_owned();

        if !(self.control.istep.is_finite() && self.control.istep > 0.0) {
            return Err(Error::GromacsLbfgs {
                what: "emstep must be finite and positive",
            });
        }

        let mut relative_direction_square = crate::vecops::Acc::new();
        for (&coordinate, &component) in x.iter().zip(direction.iter()) {
            let scale = coordinate.abs().max(GROMACS_LBFGS_MINSTEP_CHARACTERISTIC);
            let relative = component / scale;
            relative_direction_square.add_prod(relative, relative);
        }
        let relative_direction_square = relative_direction_square.value();
        let count = direction.len() as f64;
        let rms_relative_direction = if count > 0.0 {
            (relative_direction_square / count).sqrt()
        } else {
            0.0
        };
        let minimum_step = if rms_relative_direction > 0.0 {
            GROMACS_LBFGS_REAL_EPS / rms_relative_direction
        } else {
            f64::INFINITY
        };
        if state.step_size() < minimum_step {
            let norm = norm_of(self, state, x, &grad);
            self.remember(x, value, &grad);
            // `finish` also reads the overlay for nothing but the stored
            // norm, which was measured with the overlay in place.
            self.overlay = Overlay::GromacsLbfgs(std::mem::replace(
                state,
                Box::new(GromacsLbfgs::new(self.dim)),
            ));
            let report = self.finish(value, x, &grad, norm, Status::MachinePrecision);
            if let Overlay::GromacsLbfgs(held) = std::mem::replace(&mut self.overlay, Overlay::None)
            {
                *state = held;
            }
            return Ok(report);
        }

        let origin = x.clone();
        let mut opening = state.step_size();
        loop {
            let alpha = opening;
            let mut maximum_positive_displacement = 0.0_f64;
            for &component in &direction {
                maximum_positive_displacement =
                    maximum_positive_displacement.max(alpha * component);
            }
            if maximum_positive_displacement <= self.control.istep {
                break;
            }
            opening *= GROMACS_LBFGS_STEP_REDUCTION;
            if !opening.is_finite() {
                return Err(Error::GromacsLbfgs {
                    what: "emstep reduction produced a non-finite line step",
                });
            }
        }

        let mut a = GromacsLbfgsPoint {
            alpha: 0.0,
            value,
            gradient: grad.clone(),
            force: force.clone(),
            derivative: crate::vecops::dot(grad.view(), direction.view()),
            coords: origin.clone(),
        };
        let mut c = self.gromacs_lbfgs_trial(obj, &origin, direction.view(), opening)?;
        let accepted_energy_rise = crate::gromacs::gromacs_lbfgs_energy_rise(a.value);
        let found_lower =
            c.value < a.value || (c.derivative < 0.0 && c.value < a.value + accepted_energy_rise);

        let accepted = if found_lower {
            c
        } else {
            let original_value = value;
            // `do_lbfgs` computes gpa and gpc once and keeps interpolating
            // with them after either endpoint is replaced.
            let opening_a_derivative = a.derivative;
            let opening_c_derivative = c.derivative;
            let mut line_trials = 0;
            let last_b = loop {
                let mut b_alpha = if opening_a_derivative < 0.0 && opening_c_derivative > 0.0 {
                    a.alpha
                        + opening_a_derivative * (a.alpha - c.alpha)
                            / (opening_c_derivative - opening_a_derivative)
                } else {
                    0.5 * (a.alpha + c.alpha)
                };
                if b_alpha <= a.alpha || b_alpha >= c.alpha {
                    b_alpha = 0.5 * (a.alpha + c.alpha);
                }
                let b = self.gromacs_lbfgs_trial(obj, &origin, direction.view(), b_alpha)?;
                let last = b.clone();
                line_trials += 1;
                let keep_searching = if b.derivative > 0.0 {
                    c = b;
                    c.value > a.value
                } else {
                    a = b;
                    a.value > c.value
                };
                if !keep_searching || line_trials >= GROMACS_LBFGS_LINESEARCH_MAXITER {
                    break last;
                }
            };
            if (last_b.value - original_value).abs() < GROMACS_LBFGS_REAL_EPS
                || line_trials >= GROMACS_LBFGS_LINESEARCH_MAXITER
            {
                if state.pair_count() == 0 || !(force_norm.is_finite() && force_norm > 0.0) {
                    let norm = norm_of(self, state, x, &grad);
                    self.remember(x, value, &grad);
                    self.overlay = Overlay::GromacsLbfgs(std::mem::replace(
                        state,
                        Box::new(GromacsLbfgs::new(self.dim)),
                    ));
                    let report = self.finish(value, x, &grad, norm, Status::MachinePrecision);
                    if let Overlay::GromacsLbfgs(held) =
                        std::mem::replace(&mut self.overlay, Overlay::None)
                    {
                        *state = held;
                    }
                    return Ok(report);
                }
                state.restart_steepest(force.view(), force_norm);
                self.steps += 1;
                let norm = norm_of(self, state, x, &grad);
                self.remember(x, value, &grad);
                self.overlay = Overlay::GromacsLbfgs(std::mem::replace(
                    state,
                    Box::new(GromacsLbfgs::new(self.dim)),
                ));
                let report = self.finish(value, x, &grad, norm, Status::Iterating);
                if let Overlay::GromacsLbfgs(held) =
                    std::mem::replace(&mut self.overlay, Overlay::None)
                {
                    *state = held;
                }
                return Ok(report);
            }
            if c.value < a.value { c } else { a }
        };

        state.accept(
            force.view(),
            accepted.force.view(),
            &accepted.coords - &origin,
        )?;
        let next_direction = self.project_vec(&accepted.coords, &state.direction().to_owned());
        state.set_direction(next_direction);
        *x = accepted.coords;
        self.steps += 1;
        let grad_norm = norm_of(self, state, x, &accepted.gradient);
        let status = self
            .control
            .classify(grad_norm, self.free_len(obj.bounds()));
        self.remember(x, accepted.value, &accepted.gradient);
        self.overlay = Overlay::GromacsLbfgs(std::mem::replace(
            state,
            Box::new(GromacsLbfgs::new(self.dim)),
        ));
        let report = self.finish(accepted.value, x, &accepted.gradient, grad_norm, status);
        if let Overlay::GromacsLbfgs(held) = std::mem::replace(&mut self.overlay, Overlay::None) {
            *state = held;
        }
        Ok(report)
    }

    /// One GROMACS `integrator = cg` iteration.
    fn gromacs_cg_step<O>(
        &mut self,
        obj: &O,
        x: &mut Array1<f64>,
        value: f64,
        grad: Array1<f64>,
    ) -> Result<Report>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        struct FiniteProbe<'a, T: ?Sized> {
            inner: &'a T,
            saw_finite_trial: std::sync::atomic::AtomicBool,
            saw_non_finite_trial: std::sync::atomic::AtomicBool,
        }

        impl<T> Objective<f64> for FiniteProbe<'_, T>
        where
            T: Objective<f64> + ?Sized,
        {
            fn dim(&self) -> usize {
                Objective::dim(self.inner)
            }

            fn bounds(&self) -> &eindir_core::Bounds<f64> {
                self.inner.bounds()
            }

            fn eval(&self, point: ArrayView1<f64>) -> f64 {
                let f = self.inner.eval(point);
                if f.is_finite() {
                    self.saw_finite_trial
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                } else {
                    self.saw_non_finite_trial
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                }
                f
            }
        }

        impl<T> eindir_core::Gradient<f64> for FiniteProbe<'_, T>
        where
            T: DifferentiableObjective<f64> + ?Sized,
        {
            fn dim(&self) -> usize {
                eindir_core::Gradient::dim(self.inner)
            }

            fn grad(&self, point: ArrayView1<f64>) -> Array1<f64> {
                let g = self.inner.grad(point);
                if g.iter().all(|v| v.is_finite()) {
                    self.saw_finite_trial
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                } else {
                    self.saw_non_finite_trial
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                }
                g
            }
        }

        impl<T> DifferentiableObjective<f64> for FiniteProbe<'_, T>
        where
            T: DifferentiableObjective<f64> + ?Sized,
        {
            fn value_and_gradient(&self, point: ArrayView1<f64>) -> (f64, Array1<f64>) {
                let (f, g) = self.inner.value_and_gradient(point);
                if f.is_finite() && g.iter().all(|v| v.is_finite()) {
                    self.saw_finite_trial
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                } else {
                    self.saw_non_finite_trial
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                }
                (f, g)
            }
        }

        let mut cg_state = match &self.overlay {
            Overlay::GromacsCg(state) => **state,
            _ => unreachable!("GROMACS cg overlay"),
        };
        self.refresh_exp(obj, x, &grad)?;
        let z_now = preconditioned(&self.precon, self.frozen.as_deref(), &grad)?;
        let mut dir_vec = {
            let Inner::Nlcg {
                dir,
                g_old,
                z_old,
                d_old,
                initialized,
                z_epoch,
                prev_alpha,
                prev_gd,
                ..
            } = &mut self.inner
            else {
                unreachable!("GROMACS cg uses Inner::Nlcg");
            };
            if !*initialized || *z_epoch != self.metric_epoch {
                if *initialized {
                    *prev_alpha = 0.0;
                    *prev_gd = 0.0;
                }
                *dir = nlcg_steepest(&z_now, self.accept, 1.0);
                *g_old = grad.clone();
                *z_old = z_now.clone();
                *d_old = dir.clone();
                *z_epoch = self.metric_epoch;
                *initialized = true;
                cg_state.note_direction(0.0);
            }
            dir.clone()
        };
        dir_vec = self.project_vec(x, &dir_vec);
        if self.level_set.is_some() {
            dir_vec = project_tangent(grad.view(), &dir_vec)?;
        }
        let (mut unit_dir, _) = crate::gromacs::unit_direction_stable(dir_vec.view());
        let mut gd_unit = crate::vecops::dot(grad.view(), unit_dir.view());
        if gd_unit.partial_cmp(&0.0) != Some(std::cmp::Ordering::Less) {
            self.nlcg_descent_fallbacks += 1;
            let mut steepest = nlcg_steepest(&z_now, self.accept, 1.0);
            steepest = self.project_vec(x, &steepest);
            if self.level_set.is_some() {
                steepest = project_tangent(grad.view(), &steepest)?;
            }
            dir_vec = steepest;
            cg_state.note_direction(0.0);
            if let Inner::Nlcg {
                dir,
                d_old,
                prev_alpha,
                prev_gd,
                ..
            } = &mut self.inner
            {
                *dir = dir_vec.clone();
                *d_old = dir_vec.clone();
                *prev_alpha = 0.0;
                *prev_gd = 0.0;
            }
            (unit_dir, _) = crate::gromacs::unit_direction_stable(dir_vec.view());
            gd_unit = crate::vecops::dot(grad.view(), unit_dir.view());
        } else if let Inner::Nlcg { dir, .. } = &mut self.inner {
            *dir = dir_vec.clone();
        }
        let (prev_alpha_val, prev_gd_val) = match &self.inner {
            Inner::Nlcg {
                prev_alpha,
                prev_gd,
                ..
            } => (*prev_alpha, *prev_gd),
            _ => (0.0, 0.0),
        };
        let cap = cap_alpha(unit_dir.view(), &self.control, self.atom_maxmove);
        let first = self.control.istep;
        let alpha0 = if self.accept == Accept::Step {
            self.istep
        } else {
            nlcg_opening_alpha(prev_alpha_val, prev_gd_val, gd_unit, cap, first)
        };
        let opening_disp = unit_dir.mapv(|u| alpha0 * u);
        let opening_trial = if self.manifold.is_flat() {
            let mut trial = self.manifold.retract(x, &opening_disp);
            apply_caps(x, &mut trial, self.atom_maxmove, self.control.maxmove_cap());
            obj.bounds().clip(trial.view())
        } else {
            match retract_within_cap(
                obj,
                x,
                &opening_disp,
                self.atom_maxmove,
                self.control.maxmove_cap(),
                &self.manifold,
            ) {
                Some((trial, _)) => trial,
                None => x.clone(),
            }
        };
        let opening_rounds_away = opening_trial == *x;
        if opening_rounds_away && cg_state.is_steepest_direction() {
            self.overlay = Overlay::GromacsCg(Box::new(cg_state));
            let norm = self.stationarity_norm(x, &grad);
            self.remember(x, value, &grad);
            return Ok(self.finish(value, x, &grad, norm, Status::MachinePrecision));
        }
        let line_options = self.search_options();
        let probe = FiniteProbe {
            inner: obj,
            saw_finite_trial: std::sync::atomic::AtomicBool::new(false),
            saw_non_finite_trial: std::sync::atomic::AtomicBool::new(false),
        };
        let mut t = if opening_rounds_away {
            Taken {
                x: x.clone(),
                f: value,
                g: grad.clone(),
                alpha: 0.0,
                moved: false,
                energy_noise: false,
                line_stop: None,
                line_failed: false,
                no_update: false,
                non_finite: false,
            }
        } else {
            take_session_step(
                &probe,
                x,
                value,
                &grad,
                unit_dir.view(),
                alpha0,
                self.linesearch,
                &self.control,
                self.atom_maxmove,
                self.accept,
                &mut self.e_hist,
                &self.manifold,
                self.level_set,
                alpha0,
                line_options,
            )?
        };
        if !t.moved && !cg_state.is_steepest_direction() {
            // GROMACS retries a stalled conjugate step with `beta = 0; continue;`,
            // which spends a loop index, unlike the `gpa > 0` restart.
            cg_state.advance();
            let mut steepest = nlcg_steepest(&z_now, self.accept, 1.0);
            steepest = self.project_vec(x, &steepest);
            if self.level_set.is_some() {
                steepest = project_tangent(grad.view(), &steepest)?;
            }
            dir_vec = steepest;
            cg_state.note_direction(0.0);
            if let Inner::Nlcg {
                dir,
                d_old,
                prev_alpha,
                prev_gd,
                ..
            } = &mut self.inner
            {
                *dir = dir_vec.clone();
                *d_old = dir_vec.clone();
                *prev_alpha = 0.0;
                *prev_gd = 0.0;
            }
            (unit_dir, _) = crate::gromacs::unit_direction_stable(dir_vec.view());
            gd_unit = crate::vecops::dot(grad.view(), unit_dir.view());
            let retry_cap = cap_alpha(unit_dir.view(), &self.control, self.atom_maxmove);
            let retry_alpha0 = if self.accept == Accept::Step {
                self.istep
            } else {
                first.min(retry_cap)
            };
            let retry_disp = unit_dir.mapv(|u| retry_alpha0 * u);
            let retry_trial = if self.manifold.is_flat() {
                let mut trial = self.manifold.retract(x, &retry_disp);
                apply_caps(x, &mut trial, self.atom_maxmove, self.control.maxmove_cap());
                obj.bounds().clip(trial.view())
            } else {
                match retract_within_cap(
                    obj,
                    x,
                    &retry_disp,
                    self.atom_maxmove,
                    self.control.maxmove_cap(),
                    &self.manifold,
                ) {
                    Some((trial, _)) => trial,
                    None => x.clone(),
                }
            };
            if retry_trial != *x {
                t = take_session_step(
                    &probe,
                    x,
                    value,
                    &grad,
                    unit_dir.view(),
                    retry_alpha0,
                    self.linesearch,
                    &self.control,
                    self.atom_maxmove,
                    self.accept,
                    &mut self.e_hist,
                    &self.manifold,
                    self.level_set,
                    retry_alpha0,
                    line_options,
                )?;
            }
        }
        if !t.moved {
            self.overlay = Overlay::GromacsCg(Box::new(cg_state));
            if !probe
                .saw_finite_trial
                .load(std::sync::atomic::Ordering::Relaxed)
                && probe
                    .saw_non_finite_trial
                    .load(std::sync::atomic::Ordering::Relaxed)
            {
                return Err(Error::Oracle {
                    what: "non-finite value or gradient",
                });
            }
            let norm = self.stationarity_norm(x, &grad);
            self.remember(x, value, &grad);
            self.steps += 1;
            let status = if t.energy_noise {
                Status::NoiseFloor
            } else {
                Status::MachinePrecision
            };
            return Ok(self.finish(value, x, &grad, norm, status));
        }
        *x = t.x;
        let mut new_value = t.f;
        let mut new_grad = self.horizontal_grad(x, &t.g);
        if self.level_set.is_some() {
            self.retract_level_set_here(obj, x, &mut new_value, &mut new_grad)?;
            new_grad = self.horizontal_grad(x, &new_grad);
        }
        self.steps += 1;
        let z_new = preconditioned(&self.precon, self.frozen.as_deref(), &new_grad)?;
        if let Inner::Nlcg {
            conjugacy,
            restart,
            dir,
            g_old,
            z_old,
            d_old,
            z_epoch,
            prev_alpha,
            prev_gd,
            ..
        } = &mut self.inner
        {
            let ctx = ConjugacyContext {
                current_gradient: new_grad.view(),
                previous_gradient: g_old.view(),
                previous_direction: d_old.view(),
            };
            let raw_beta = if *z_epoch != self.metric_epoch {
                0.0
            } else {
                conjugacy.beta_metric(&ctx, z_new.view(), z_old.view())
            };
            let mut beta = cg_state.filter_beta(raw_beta);
            if restart.should_restart_metric(
                new_grad.view(),
                z_new.view(),
                g_old.view(),
                z_old.view(),
            ) {
                beta = 0.0;
            }
            // `d_old` is the unscaled direction (`nlcg_steepest(..., 1.0)`,
            // then the same combination). `Accept::Step` applies `istep`
            // when it walks the unit direction, so scaling only `-z` here
            // would inflate `beta` by `1/istep`.
            *dir = Array1::from_iter(z_new.iter().zip(d_old.iter()).map(|(z, d)| -z + beta * d));
            let gd = crate::vecops::dot(new_grad.view(), dir.view());
            if gd.partial_cmp(&0.0) != Some(std::cmp::Ordering::Less) {
                self.nlcg_descent_fallbacks += 1;
                *dir = nlcg_steepest(&z_new, self.accept, 1.0);
                beta = 0.0;
            }
            cg_state.note_direction(beta);
            cg_state.advance();
            g_old.assign(&new_grad);
            z_old.assign(&z_new);
            d_old.assign(dir);
            *z_epoch = self.metric_epoch;
            if self.accept != Accept::Step {
                *prev_alpha = t.alpha;
                *prev_gd = gd_unit;
            }
        }
        self.overlay = Overlay::GromacsCg(Box::new(cg_state));
        self.remember(x, new_value, &new_grad);
        let grad_norm = self.stationarity_norm(x, &new_grad);
        let mut status = self
            .control
            .classify(grad_norm, self.free_len(obj.bounds()));
        if t.energy_noise && status == Status::Iterating {
            status = Status::NoiseFloor;
        }
        Ok(self.finish(new_value, x, &new_grad, grad_norm, status))
    }

    fn step_dogleg<O>(
        &mut self,
        obj: &O,
        x: &mut Array1<f64>,
        value: f64,
        grad: Array1<f64>,
        hess: Array2<f64>,
    ) -> Result<Report>
    where
        O: HessianObjective + ?Sized,
    {
        let radius = match &self.inner {
            Inner::Dogleg { radius } => *radius,
            _ => self.control.istep.max(1e-8),
        };
        // Nocedal and Wright, algorithm 4.1: grow Δ only when the trust
        // step meets the boundary, and only up to a Euclidean Δ_max.
        // A per-atom cap is a different norm. Using it as Δ_max (the
        // 0.4.1 default of 0.2, and every tuned Morse row) lets Δ climb
        // from the initial radius to that cap and then stop, so a
        // 768-coordinate step stays inside a Euclidean ball of radius
        // 0.2. Feeding the clipped length to the boundary test does the
        // same once the cap binds: the trust step is on the sphere, but
        // the shorter trial looks interior, so Δ does not grow.
        // Δ_max is the Euclidean `maxmove` when one is set, otherwise
        // eight times the current radius. The cap still limits the trial.
        let rmax = self
            .control
            .maxmove_cap()
            .unwrap_or(radius * 8.0)
            .max(radius);
        // A curved kind steps in the tangent space. The dogleg point is
        // tangent, the trial is the retracted tangent step, and the ratio
        // compares the energy there with the tangent model.
        let curved = !self.manifold.is_flat();
        let mut dir = self.dogleg_point(x, &hess, &grad, radius);
        self.kill_at(x, &mut dir);
        if let Some(mask) = self.frozen_mask(dir.len()) {
            mask.clear(&mut dir);
        }
        if curved {
            self.manifold.project_in_place(x, &mut dir);
        }
        let trust_norm = l2(&dir);
        let (trial, p) = if curved {
            let fitted = retract_within_cap(
                obj,
                x,
                &dir,
                self.atom_maxmove,
                self.control.maxmove_cap(),
                &self.manifold,
            );
            let Some(pair) = fitted else {
                // Refused before any oracle: a failed trust step.
                if let Inner::Dogleg { radius } = &mut self.inner {
                    *radius = update_radius(*radius, -1.0, trust_norm, rmax);
                }
                self.remember(x, value, &grad);
                self.steps += 1;
                return self.report_or_escape(obj, x, value, grad);
            };
            pair
        } else {
            let mut trial = &*x + &dir;
            apply_caps(x, &mut trial, self.atom_maxmove, self.control.maxmove_cap());
            trial = obj.bounds().clip(trial.view());
            let p = &trial - &*x;
            (trial, p)
        };
        let taken = l2(&p);
        let (ft, gt) = obj.value_and_gradient(trial.view());
        // One trial. A non-finite answer is not a refused ratio: the radius
        // stays, and the step is not counted.
        if !crate::step::finite(ft, gt.view()) {
            return Err(crate::step::non_finite());
        }
        let pred = self.dogleg_pred(&hess, &grad, &p);
        let rho = reduction_ratio(value - ft, pred);
        // No displacement cap: the boundary length is the step after the
        // box clip, as before. With a cap, the dogleg length is the one
        // algorithm 4.1 tests against Δ.
        let boundary_norm = if self.atom_maxmove.is_some() || self.control.maxmove_cap().is_some() {
            trust_norm
        } else {
            taken
        };
        if let Inner::Dogleg { radius } = &mut self.inner {
            *radius = update_radius(*radius, rho, boundary_norm, rmax);
        }
        if accept_ratio(rho) {
            *x = trial;
            self.remember(x, ft, &gt);
            self.steps += 1;
            self.report_or_escape(obj, x, ft, gt)
        } else {
            self.remember(x, value, &grad);
            if self.plain_dogleg() {
                self.dogleg_retry = Some(Box::new(hess));
            }
            self.steps += 1;
            self.report_or_escape(obj, x, value, grad)
        }
    }

    fn step_first_order<O>(&mut self, obj: &O, x: &mut Array1<f64>) -> Result<Report>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        if x.len() != self.dim || self.dim != Objective::dim(obj) {
            return Err(Error::Dim {
                got: x.len(),
                dim: self.dim,
            });
        }
        self.check_manifold(x.len())?;
        self.note_bounds(obj.bounds());
        let cached = self.same_last_x(x);
        let rcg = matches!(&self.overlay, Overlay::Rcg(_));
        let externally_moved = !cached && self.last_pos.is_some();
        if !cached {
            if x.iter().any(|v| !v.is_finite()) {
                return Err(crate::step::non_finite());
            }
            self.enter_start(obj.bounds(), x)?;
        }

        if let Inner::Pso { .. } = &self.inner {
            return self.step_pso(obj, x);
        }
        // `remember` stores the projected gradient. On a manifold where
        // `egrad2rgrad` is not a projection, a later step that converted
        // that cache again would change the direction. Riemannian CG reads
        // the Euclidean gradient and converts it once.
        let (mut value, mut grad) = if cached && !rcg {
            (self.last_value, self.last_grad.clone())
        } else {
            obj.value_and_gradient(x.view())
        };
        // An empty array, not an `Option`: a conditionally built `Option` that
        // most methods drop unmoved at the end of this long function left
        // optimized code testing a slot no path had written, which memcheck
        // reports as an uninitialised jump.
        let rcg_egrad = if rcg { grad.clone() } else { Array1::zeros(0) };
        let probe_egrad = if self.cg_probe.is_some()
            && matches!(self.manifold, ManifoldKind::Hyperbolic)
            && self.frozen.is_none()
            && self.removal_mode() == RigidMode::Off
        {
            if !cached || rcg {
                grad.clone()
            } else if self.last_egrad.len() == x.len() {
                self.last_egrad.clone()
            } else {
                Array1::zeros(0)
            }
        } else {
            Array1::zeros(0)
        };
        grad = self.tangent_grad(x, &grad)?;
        if !value.is_finite() || grad.iter().any(|g| !g.is_finite()) {
            return Err(Error::Oracle {
                what: "non-finite value or gradient",
            });
        }
        if externally_moved && let Overlay::GromacsLbfgs(state) = &mut self.overlay {
            state.mark_rebase();
        }
        let gnorm = self.stationarity_norm(x, &grad);
        let eon = self.use_eon_lbfgs();
        // A caller that moved the iterate between steps measured the
        // gradient at both ends, so the displacement is a secant of the
        // retained inverse Hessian. The eOn step records it in the
        // transaction a refused trial rolls back.
        if !cached
            && !eon
            && self.manifold.retract_is_translation()
            && let Some(previous) = self.last_pos.clone().filter(|p| p.len() == x.len())
        {
            let last_grad = self.last_grad.clone();
            let (s, y) = self.lbfgs_sy(&previous, x, &last_grad, &grad);
            if let Inner::Lbfgs(solver) = &mut self.inner {
                solver.push_pair(s, y, Some(gnorm));
            }
        }
        if let Some(status) = self.control.halt(gnorm, self.free_len(obj.bounds())) {
            return Ok(self.finish(value, x, &grad, gnorm, status));
        }
        if matches!(&self.overlay, Overlay::GromacsSteep(_)) {
            return self.gromacs_steep_step(obj, x, value, grad);
        }
        if matches!(&self.overlay, Overlay::GpMin(_)) {
            return self.gpmin_step(obj, x, value, grad);
        }
        if matches!(&self.overlay, Overlay::GromacsCg(_)) {
            return self.gromacs_cg_step(obj, x, value, grad);
        }
        if matches!(&self.overlay, Overlay::GromacsLbfgs(_)) {
            return self.gromacs_lbfgs_step(obj, x, value, grad);
        }
        self.refresh_exp(obj, x, &grad)?;

        if self.use_lbfgs_burdakov() {
            return self.lbfgs_burdakov_step(obj, x, value, grad);
        }
        if eon {
            return self.eon_lbfgs_step(obj, x, grad);
        }
        if self.use_geometry_lbfgs() {
            return self.geometry_lbfgs_step(obj, x, value, grad);
        }
        if self.use_scaled_lbfgs() {
            return self.scaled_lbfgs_step(obj, x, value, grad);
        }

        if matches!(self.manifold, ManifoldKind::Sphere | ManifoldKind::Stiefel)
            && matches!(self.inner, Inner::Lbfgs(_))
            && matches!(self.accept, Accept::Energy | Accept::Nonmonotone)
        {
            if !cached && let Some(previous) = self.last_pos.clone() {
                let last_grad = self.last_grad.clone();
                let (s, y) = self.lbfgs_sy(&previous, x, &last_grad, &grad);
                let manifold = self.manifold.clone();
                if let Inner::Lbfgs(solver) = &mut self.inner {
                    solver.transport(|v| manifold.transport(&previous, x, v));
                    solver.push_pair(s, y, Some(l2(&grad)));
                }
            }
            if let Inner::Lbfgs(solver) = &mut self.inner {
                let (point, f, g) = crate::sphere_lbfgs::step(
                    obj,
                    x,
                    value,
                    &grad,
                    solver,
                    self.linesearch,
                    &self.control,
                    self.atom_maxmove,
                )?;
                *x = point;
                value = f;
                grad = g;
            }
            self.remember(x, value, &grad);
            self.steps += 1;
            return Ok(self.finish(
                value,
                x,
                &grad,
                self.stationarity_norm(x, &grad),
                self.control.classify(
                    self.stationarity_norm(x, &grad),
                    self.free_len(obj.bounds()),
                ),
            ));
        }

        if !cached
            && !self.manifold.is_flat()
            && let Some(previous) = self.last_pos.clone()
        {
            self.transport_stored_pairs(&previous, x);
        }

        let raw_gradient = match self.inner {
            Inner::Steepest
            | Inner::Bfgs { .. }
            | Inner::Sr1 { .. }
            | Inner::Sr2 { .. }
            | Inner::Bb { .. } => true,
            Inner::Nlcg { .. } => self.precon.is_none(),
            _ => false,
        };
        if self.unit_first_step
            && raw_gradient
            && self.accept != Accept::None
            && self.last_pos.is_none()
        {
            self.istep = self.control.istep.min(1.0 / l2(&grad));
        }

        let line_options = self.search_options();
        let start = x.clone();
        let gold = grad.clone();
        // Accept::Step: the two-loop direction goes through accept_step
        // like the BB arm and the Hessian path in step_hess, one oracle
        // call and the clipped step with no energy test. The oracle value
        // of a projected NEB force is not the potential of the gradient it
        // returns, so a decrease test there says nothing. Every other
        // Accept keeps the line-searched step_objective path.
        let guarded_direction = if self.accept == Accept::Step {
            match &mut self.inner {
                Inner::Lbfgs(solver)
                    if solver.distance_reset || solver.angle_reset || solver.curvature_reset =>
                {
                    Some(solver.guarded_direction(grad.view(), self.atom_maxmove))
                }
                _ => None,
            }
        } else {
            None
        };
        #[cfg(feature = "highs")]
        let constrained_direction =
            if self.highs && (self.highs_trust.is_some() || !self.equalities.is_empty()) {
                if let Inner::Lbfgs(solver) = &self.inner {
                    let direction = guarded_direction
                        .clone()
                        .unwrap_or_else(|| solver.direction(grad.view()));
                    let center: Option<(usize, usize)> = None;
                    Some(crate::lbfgs_qp::highs_feasible_step_boxed(
                        Some(&direction),
                        None,
                        &grad,
                        self.atom_maxmove,
                        self.highs_trust.or(self.control.maxmove_cap()),
                        center,
                        self.has_coordinate_box().then(|| (x.view(), obj.bounds())),
                        &self.equalities,
                        &self.highs_options,
                    )?)
                } else {
                    None
                }
            } else {
                None
            };
        #[cfg(not(feature = "highs"))]
        let constrained_direction: Option<Array1<f64>> = None;
        let lbfgs_direct = match (&self.inner, self.accept) {
            (Inner::Lbfgs(solver), Accept::Step) => {
                let dir = constrained_direction.clone().unwrap_or_else(|| {
                    guarded_direction
                        .clone()
                        .unwrap_or_else(|| solver.direction(grad.view()))
                });
                #[cfg(feature = "highs")]
                let dir = if let Some(bounds) = &solver.coordinate_box {
                    // The model QP already enforces its box and equalities.
                    if constrained_direction.is_some() {
                        dir
                    } else {
                        crate::box_objective::project_direction(bounds, x.view(), grad.view(), dir)
                    }
                } else {
                    dir
                };
                Some(dir)
            }
            _ => None,
        };
        // On a curved kind the line search would probe the chord, off the
        // set. Accept::None takes one retracted trial of the two-loop step.
        // So does a product with rigid factors: its horizontal gradient is
        // the mass-metric projection, whose slope along a step is not the
        // directional derivative the line search measures at its trials.
        let rigid_product =
            matches!(&self.manifold, ManifoldKind::Product(product) if product.has_rigid());
        let lbfgs_single = lbfgs_direct.is_none()
            && self.accept == Accept::None
            && (!self.manifold.is_flat() || rigid_product)
            && matches!(self.inner, Inner::Lbfgs(_));
        let lbfgs_line_searched =
            lbfgs_direct.is_none() && !lbfgs_single && matches!(self.inner, Inner::Lbfgs(_));
        let on_set = lbfgs_single;
        if lbfgs_single {
            let mut dir = match &self.inner {
                Inner::Lbfgs(solver) => solver.search_direction(x.view(), grad.view())?,
                _ => unreachable!(),
            };
            dir = self.project_level_set_vec(&grad, &dir)?;
            match single_trial(
                obj,
                x,
                &dir,
                &self.control,
                &mut self.e_hist,
                self.atom_maxmove,
                &self.manifold,
                false,
            ) {
                Trial::Accepted(npos, nval, ngrad) => {
                    *x = npos;
                    value = nval;
                    grad = ngrad;
                }
                Trial::OffManifold => {
                    return Err(Error::OffManifold {
                        kind: self.manifold.as_str(),
                    });
                }
                Trial::NonFinite => return Err(crate::step::non_finite()),
            }
        }
        if let Some(mut dir) = lbfgs_direct {
            dir = self.project_vec(x, &dir);
            dir = self.project_level_set_vec(&grad, &dir)?;
            let (npos, nval, ngrad, moved, _trial_missing) = accept_step(
                obj,
                x,
                value,
                &gold,
                &dir,
                Acceptance {
                    control: &self.control,
                    accept: self.accept,
                    e_hist: &mut self.e_hist,
                    atom_maxmove: self.atom_maxmove,
                    manifold: &self.manifold,
                },
            );
            // Accept::Step refuses the non-finite trial and keeps the
            // last finite point. The refusal is not an error.
            if moved {
                *x = npos;
                value = nval;
                grad = ngrad;
            }
        }
        #[cfg(feature = "highs")]
        let boxed = self.has_coordinate_box();
        let mut energy_stall = false;
        let mut line_stop = None;
        let mut line_failed = false;
        let mut sr_secant: Option<(Array1<f64>, Array1<f64>)> = None;
        let diis_alpha = self.istep;
        let diis_atom_cap = self.atom_maxmove;
        let diis_euclidean_cap = self.control.maxmove_cap();
        // Copied before the rigid workspace is taken out of `self`.
        let search_atom_cap = self.search_atom_cap();
        if matches!(&self.inner, Inner::Sr1 { .. } | Inner::Sr2 { .. }) {
            self.sr_trust_attempt(obj, x, &mut value, &mut grad, &start, &gold, &mut sr_secant)?;
        }
        // The rigid projector for the trial directions: the workspace is
        // taken out of the session for the step so that the closure and
        // the stepper borrow disjoint fields, and returns when the hold
        // drops.
        // On a curved manifold the spectral pair is the transported
        // displacement and the transported gradient difference. It is
        // formed after the tangent gradient, because the raw oracle
        // gradient is not yet horizontal. A flat manifold keeps the
        // ambient difference and does not pay for a transport.
        let mut bb_from: Option<(Array1<f64>, Array1<f64>)> = None;
        if !matches!(&self.overlay, Overlay::None) {
            self.overlay_apply(
                obj,
                x,
                &mut value,
                &mut grad,
                &mut energy_stall,
                line_options,
                diis_alpha,
                diis_atom_cap,
                diis_euclidean_cap,
                rcg_egrad,
            )?;
        } else {
            let mut fire2_local = self.fire2.clone();
            let mut stalled = false;
            let rigid = RigidRemoval {
                mode: self.removal_mode(),
                masses: self.masses.as_ref().and_then(|m| m.as_slice()),
                frozen: self.frozen.as_deref(),
                weighted: self.chart_weighted(),
                force_metric: self.force_metric(),
                velocity_metric: self.velocity_metric(),
                pbc: self.pbc,
                broken_translation: self.broken_translation,
                broken_rotation: self.broken_rotation,
            };
            let level_set_on = self.level_set.is_some();
            let cg_probe = self.cg_probe;
            let missing_is_error = self.missing_oracle_is_error();
            let mut hold = WsHold::take(&mut self.rigid_ws);
            if rigid.mode != RigidMode::Off
                && let Some(xs) = x.as_slice()
            {
                hold.ws.set_anchor(xs);
            }
            match &mut self.inner {
                Inner::Lbfgs(_) if !lbfgs_line_searched => {}
                Inner::Lbfgs(solver) => {
                    let mut project = |d: &mut Array1<f64>| {
                        rigid.force(&mut hold.ws, d);
                    };
                    let outcome = solver.step_objective_with_direction(
                        obj,
                        x,
                        &mut value,
                        &mut grad,
                        &mut self.istep,
                        self.linesearch,
                        &self.control,
                        search_atom_cap,
                        constrained_direction,
                        false,
                        line_options,
                        &mut project,
                    );
                    energy_stall = outcome.energy_noise;
                    line_stop = outcome.line_stop;
                    line_failed = outcome.line_failed;
                }
                Inner::Steepest => {
                    let dir = grad.mapv(|g| -g);
                    let t = take_session_step(
                        obj,
                        x,
                        value,
                        &grad,
                        dir.view(),
                        self.istep,
                        self.linesearch,
                        &self.control,
                        self.atom_maxmove,
                        self.accept,
                        &mut self.e_hist,
                        &self.manifold,
                        self.level_set,
                        self.istep,
                        line_options,
                    )?;
                    if t.non_finite && missing_is_error {
                        return Err(crate::step::non_finite());
                    }
                    energy_stall = t.energy_noise;
                    let istep_before = self.istep;
                    *x = t.x;
                    value = t.f;
                    grad = t.g;
                    if self.accept != Accept::Step {
                        self.istep = qn_istep(&self.control);
                    }
                    self.unmoved_fixed = !t.moved && self.istep == istep_before;
                }
                Inner::Nlcg {
                    conjugacy,
                    restart,
                    dir,
                    g_old,
                    z_old,
                    d_old,
                    initialized,
                    z_epoch,
                    prev_alpha,
                    prev_gd,
                } => 'nlcg: {
                    if let Some(probe) = cg_probe {
                        let ambient_x = if probe_egrad.len() == x.len() {
                            Some(&probe_egrad)
                        } else {
                            None
                        };
                        self.unmoved_fixed = nlcg_with_probe(
                            obj,
                            x,
                            &mut value,
                            &mut grad,
                            ambient_x,
                            &self.precon,
                            self.frozen.as_deref(),
                            self.metric_epoch,
                            self.accept,
                            self.istep,
                            probe,
                            self.atom_maxmove,
                            self.control.maxmove_cap(),
                            &self.control,
                            &mut self.e_hist,
                            &self.manifold,
                            level_set_on,
                            conjugacy,
                            *restart,
                            dir,
                            g_old,
                            z_old,
                            d_old,
                            initialized,
                            z_epoch,
                            prev_alpha,
                            prev_gd,
                            &mut self.nlcg_descent_fallbacks,
                        )?;
                        break 'nlcg;
                    }
                    let snap_dir = dir.clone();
                    let snap_g = g_old.clone();
                    let snap_z = z_old.clone();
                    let snap_d = d_old.clone();
                    let snap_init = *initialized;
                    let snap_epoch = *z_epoch;
                    let snap_alpha = *prev_alpha;
                    let snap_gd = *prev_gd;
                    let z_now = preconditioned(&self.precon, self.frozen.as_deref(), &grad)?;
                    if !*initialized || *z_epoch != self.metric_epoch {
                        // A new or replaced P makes z_old belong to the old
                        // matrix. This iteration is steepest descent in the
                        // current metric, so the next β is formed with one P.
                        if *initialized {
                            *prev_alpha = 0.0;
                            *prev_gd = 0.0;
                        }
                        *dir = nlcg_steepest(&z_now, self.accept, self.istep);
                        *g_old = grad.clone();
                        *z_old = z_now;
                        *d_old = dir.clone();
                        *z_epoch = self.metric_epoch;
                        *initialized = true;
                    }
                    let dir_used = dir.clone();
                    let gd_used = crate::vecops::dot(grad.view(), dir.view());
                    let cap = cap_alpha(dir.view(), &self.control, self.atom_maxmove);
                    let first = if self.precon.is_some() {
                        1.0
                    } else {
                        self.control.istep
                    };
                    let alpha0 = if self.accept == Accept::Step {
                        self.istep
                    } else {
                        nlcg_opening_alpha(*prev_alpha, *prev_gd, gd_used, cap, first)
                    };
                    let t = take_session_step(
                        obj,
                        x,
                        value,
                        &grad,
                        dir.view(),
                        alpha0,
                        self.linesearch,
                        &self.control,
                        self.atom_maxmove,
                        self.accept,
                        &mut self.e_hist,
                        &self.manifold,
                        self.level_set,
                        1.0,
                        line_options,
                    )?;
                    if t.non_finite && missing_is_error {
                        *dir = snap_dir;
                        g_old.assign(&snap_g);
                        z_old.assign(&snap_z);
                        d_old.assign(&snap_d);
                        *initialized = snap_init;
                        *z_epoch = snap_epoch;
                        *prev_alpha = snap_alpha;
                        *prev_gd = snap_gd;
                        return Err(crate::step::non_finite());
                    }
                    energy_stall = t.energy_noise;
                    *x = t.x;
                    value = t.f;
                    grad = t.g;
                    if t.moved || self.accept != Accept::Step {
                        let z_new = preconditioned(&self.precon, self.frozen.as_deref(), &grad)?;
                        if !t.moved {
                            *dir = nlcg_steepest(&z_new, self.accept, self.istep);
                            g_old.assign(&grad);
                            z_old.assign(&z_new);
                            d_old.assign(dir);
                            *z_epoch = self.metric_epoch;
                        } else {
                            let scale = if self.accept == Accept::Step {
                                self.istep
                            } else {
                                1.0
                            };
                            let rescale = scale.is_finite()
                                && scale != 0.0
                                && scale != 1.0
                                && conjugacy.coefficient_uses_direction();
                            let d_owned = if rescale {
                                Some(d_old.mapv(|v| v / scale))
                            } else {
                                None
                            };
                            let d_beta = d_owned.as_ref().map(|d| d.view()).unwrap_or(d_old.view());
                            let ctx = ConjugacyContext {
                                current_gradient: grad.view(),
                                previous_gradient: g_old.view(),
                                previous_direction: d_beta,
                            };
                            let mut beta = if *z_epoch != self.metric_epoch {
                                0.0
                            } else {
                                conjugacy.beta_metric(&ctx, z_new.view(), z_old.view())
                            };
                            if restart.should_restart_metric(
                                grad.view(),
                                z_new.view(),
                                g_old.view(),
                                z_old.view(),
                            ) {
                                beta = 0.0;
                            }
                            *dir = if rescale {
                                Array1::from_iter(
                                    z_new
                                        .iter()
                                        .zip(d_beta.iter())
                                        .map(|(z, d)| scale * (-z + beta * d)),
                                )
                            } else if self.accept == Accept::Step {
                                Array1::from_iter(
                                    z_new
                                        .iter()
                                        .zip(d_old.iter())
                                        .map(|(z, d)| -z * self.istep + beta * d),
                                )
                            } else {
                                Array1::from_iter(
                                    z_new.iter().zip(d_old.iter()).map(|(z, d)| -z + beta * d),
                                )
                            };
                            // A non-descent direction is not a valid conjugate step.
                            let gd = crate::vecops::dot(grad.view(), dir.view());
                            if gd.partial_cmp(&0.0) != Some(std::cmp::Ordering::Less) {
                                self.nlcg_descent_fallbacks += 1;
                                *dir = nlcg_steepest(&z_new, self.accept, self.istep);
                            }
                            g_old.assign(&grad);
                            z_old.assign(&z_new);
                            d_old.assign(dir);
                            *z_epoch = self.metric_epoch;
                        }
                    }
                    if self.accept != Accept::Step {
                        *prev_alpha = t.alpha;
                        *prev_gd = gd_used;
                    }
                    let next_alpha0 = if self.accept == Accept::Step {
                        self.istep
                    } else {
                        nlcg_opening_alpha(*prev_alpha, *prev_gd, gd_used, cap, first)
                    };
                    self.unmoved_fixed = !t.moved && *dir == dir_used && next_alpha0 == alpha0;
                }
                Inner::Bfgs { h, fresh } => {
                    let direction = -h.dot2(&grad);
                    let old = x.clone();
                    let gold = grad.clone();
                    let t = take_session_step(
                        obj,
                        x,
                        value,
                        &grad,
                        direction.view(),
                        self.istep,
                        self.linesearch,
                        &self.control,
                        search_atom_cap,
                        self.accept,
                        &mut self.e_hist,
                        &self.manifold,
                        self.level_set,
                        1.0,
                        line_options,
                    )?;
                    if t.non_finite && missing_is_error {
                        return Err(crate::step::non_finite());
                    }
                    energy_stall = t.energy_noise;
                    line_failed = t.line_failed;
                    let moved = t.moved;
                    let istep_before = self.istep;
                    *x = t.x;
                    value = t.f;
                    grad = t.g;
                    // ASE `BFGSLineSearch.update` skips the pair when
                    // `no_update` is set, the step length is not positive,
                    // or the absolute directional derivative did not fall.
                    // A session that is not on that search keeps the
                    // curvature guard alone.
                    let slope_fell =
                        ase_bfgs_pair_allowed(t.alpha, grad.view(), gold.view(), direction.view());
                    if moved && !t.no_update && (line_options.ase().is_none() || slope_fell) {
                        let s = &*x - &old;
                        let y = &grad - &gold;
                        bfgs_inverse_update(h, &s, &y);
                        // A later set_fixed_h0 replaces only a matrix that
                        // has not yet taken a pair.
                        if bfgs_accepts_pair(&s, &y) {
                            *fresh = false;
                        }
                    }
                    if self.accept != Accept::Step {
                        self.istep = qn_istep(&self.control);
                    }
                    self.unmoved_fixed = !moved && self.istep == istep_before;
                }
                Inner::Sr1 { .. } | Inner::Sr2 { .. } => {}
                Inner::Adam {
                    m,
                    v,
                    b1p,
                    b2p,
                    beta1,
                    beta2,
                    eps,
                } => {
                    let m_old = m.clone();
                    let v_old = v.clone();
                    let raw = adam_direction(m, v, &grad, *beta1, *beta2, (*b1p, *b2p), *eps);
                    let dir = scale_to_unit_atom(&raw);
                    let t = take_session_step(
                        obj,
                        x,
                        value,
                        &grad,
                        dir.view(),
                        self.istep,
                        self.linesearch,
                        &self.control,
                        self.atom_maxmove,
                        self.accept,
                        &mut self.e_hist,
                        &self.manifold,
                        self.level_set,
                        self.istep,
                        line_options,
                    )?;
                    if t.non_finite && missing_is_error {
                        m.assign(&m_old);
                        v.assign(&v_old);
                        return Err(crate::step::non_finite());
                    }
                    energy_stall = t.energy_noise;
                    if t.moved {
                        *x = t.x;
                        value = t.f;
                        grad = t.g;
                        *b1p *= *beta1;
                        *b2p *= *beta2;
                        if self.accept != Accept::Step && t.alpha.is_finite() && t.alpha > 0.0 {
                            self.istep = t.alpha;
                        }
                    } else {
                        m.assign(&m_old);
                        v.assign(&v_old);
                        self.unmoved_fixed = true;
                    }
                }
                Inner::Fire(state) => {
                    // A refused trial returns with the integrator as it was,
                    // so a retry probes the same point.
                    let saved = state.checkpoint();
                    let manifold = self.manifold.clone();
                    let curved = !manifold.is_flat();
                    let n_pos_saved = state.n_pos;
                    let dt_saved = state.dt;
                    let dt_max_saved = state.dt_max;
                    let alpha_saved = state.alpha;
                    let vel_saved = state.vel.clone();
                    // The force, its metric image and the velocity leave the
                    // rigid subspace at the start geometry; the velocity in the
                    // momentum metric, the force in the force metric.
                    let mut raw = grad.mapv(|g| -g);
                    rigid.force(&mut hold.ws, &mut raw);
                    if level_set_on {
                        raw = project_tangent(grad.view(), &raw)?;
                    }
                    #[allow(unused_mut)]
                    let mut steepest = preconditioned(&self.precon, self.frozen.as_deref(), &raw)?;
                    rigid.force(&mut hold.ws, &mut steepest);
                    if level_set_on {
                        steepest = project_tangent(grad.view(), &steepest)?;
                    }
                    rigid.velocity(&mut hold.ws, &mut state.vel);
                    if level_set_on {
                        state.vel = project_tangent(grad.view(), &state.vel)?;
                    }
                    #[cfg(feature = "highs")]
                    if boxed {
                        crate::box_objective::project_tangent(obj.bounds(), x, &mut raw);
                        crate::box_objective::project_tangent(obj.bounds(), x, &mut steepest);
                        crate::box_objective::project_tangent(obj.bounds(), x, &mut state.vel);
                    }
                    let mut power_trace = crate::vecops::dot(raw.view(), state.vel.view());
                    let had_vel = state.vel.iter().any(|v| *v != 0.0);
                    let mut hsb_trace = false;
                    let mix = fire_mix(&self.precon, &state.vel, &raw, &steepest);
                    let displacement = match fire2_local.as_mut() {
                        Some(ext) => {
                            hsb_trace = power_trace <= 0.0 && had_vel;
                            fire2_displacement_metric(state, ext, &raw, &steepest, mix)
                                .map_err(|_| ())
                        }
                        None => match fire_prepare_v2(state, &raw) {
                            FirePreparation::Stalled => Err(()),
                            FirePreparation::Rollback(correction) => {
                                hsb_trace = true;
                                if curved {
                                    let back = manifold.project(x, &correction);
                                    let Some((point, _)) =
                                        retract_within_cap(obj, x, &back, None, None, &manifold)
                                    else {
                                        state.restore(saved);
                                        *x = start;
                                        return Err(Error::OffManifold {
                                            kind: manifold.as_str(),
                                        });
                                    };
                                    *x = point;
                                } else {
                                    *x = &*x + &correction;
                                }
                                let ev = obj.value_and_gradient(x.view());
                                if !crate::step::finite(ev.0, ev.1.view()) {
                                    state.restore(saved);
                                    *x = start;
                                    return Err(crate::step::non_finite());
                                }
                                value = ev.0;
                                grad = ev.1;
                                raw = grad.mapv(|g| -g);
                                if self.fire_metric_kick
                                    && self.precon.is_some()
                                    && matches!(state.kind, FireKind::V2)
                                {
                                    match preconditioned(&self.precon, self.frozen.as_deref(), &raw)
                                    {
                                        Ok(image) => steepest = image,
                                        Err(err) => {
                                            state.restore(saved);
                                            *x = start;
                                            return Err(err);
                                        }
                                    }
                                }
                                Ok(fire_default_displacement(
                                    state,
                                    &self.precon,
                                    &raw,
                                    &steepest,
                                    self.fire_metric_kick,
                                ))
                            }
                            FirePreparation::Ready => Ok(fire_default_displacement(
                                state,
                                &self.precon,
                                &raw,
                                &steepest,
                                self.fire_metric_kick,
                            )),
                        },
                    };
                    let mut dx = match displacement {
                        Ok(dx) => dx,
                        Err(()) => {
                            // The published integrator increments the negative-power
                            // count and then returns before it changes dt, alpha,
                            // or velocity. Undo the rigid projection of velocity
                            // and the n_pos clear so this stopping step leaves
                            // the integrator as it was, apart from that count.
                            state.n_pos = n_pos_saved;
                            state.dt = dt_saved;
                            state.dt_max = dt_max_saved;
                            state.alpha = alpha_saved;
                            state.vel.assign(&vel_saved);
                            stalled = true;
                            Array1::zeros(state.vel.len())
                        }
                    };
                    let mut clip_trace = false;
                    if !stalled
                        && state.abc
                        && let Some(cap) = self.atom_maxmove.or(self.control.maxmove_cap())
                    {
                        clip_trace = fire_abc_clipped(state, cap);
                        dx = fire_clip_components(state, cap);
                    }
                    if !stalled {
                        rigid.force(&mut hold.ws, &mut dx);
                        let trial = if curved {
                            // The chord leaves the set; the trial is the
                            // retraction of the tangent step, inside the cap.
                            let (atom_cap, cap) = if state.abc {
                                (None, None)
                            } else {
                                (self.atom_maxmove, self.control.maxmove_cap())
                            };
                            let tangent = manifold.project(x, &dx);
                            if tangent.iter().any(|v| !v.is_finite()) {
                                state.restore(saved);
                                *x = start;
                                return Err(crate::step::non_finite());
                            }
                            let Some((trial, used)) =
                                retract_within_cap(obj, x, &tangent, atom_cap, cap, &manifold)
                            else {
                                state.restore(saved);
                                *x = start;
                                return Err(Error::OffManifold {
                                    kind: manifold.as_str(),
                                });
                            };
                            if fire_move_clipped(&used, &tangent) {
                                clip_trace = true;
                            }
                            if matches!(state.kind, FireKind::V2) && state.dt > 0.0 {
                                let mut secant = (&trial - &*x) / state.dt;
                                manifold.project_in_place(&trial, &mut secant);
                                state.vel = secant;
                            }
                            trial
                        } else {
                            let mut trial = x.clone();
                            trial += &dx;
                            let plain = state.preset() == FirePreset::Default
                                && !state.abc
                                && fire2_local.is_none();
                            let unclipped = (!plain || self.fire_trace_on).then(|| trial.clone());
                            if !state.abc {
                                apply_caps(
                                    x,
                                    &mut trial,
                                    self.atom_maxmove,
                                    self.control.maxmove_cap(),
                                );
                            }
                            let bounds = obj.bounds();
                            // A step that leaves the wide box is refused.
                            // Clipping it onto that wall would accept a point
                            // the step never proposed. A tighter objective
                            // box, and a session coordinate box, still clip.
                            #[cfg(feature = "highs")]
                            let coordinate_box = boxed;
                            #[cfg(not(feature = "highs"))]
                            let coordinate_box = false;
                            if Self::crosses_objective_box(
                                coordinate_box,
                                bounds.low.view(),
                                bounds.high.view(),
                                trial.view(),
                            ) {
                                state.restore(saved);
                                *x = start;
                                return Err(Error::StepCrossesBox);
                            }
                            if (bounds.low.iter().any(|v| v.is_finite())
                                || bounds.high.iter().any(|v| v.is_finite()))
                                && trial.iter().all(|v| v.is_finite())
                            {
                                trial = bounds.clip(trial.view());
                            }
                            let shortened = unclipped
                                .as_ref()
                                .is_some_and(|free| fire_move_clipped(&trial, free));
                            if shortened {
                                clip_trace = true;
                            }
                            if unclipped
                                .as_ref()
                                .is_some_and(|free| free.iter().any(|v| !v.is_finite()))
                                || trial.iter().any(|v| !v.is_finite())
                            {
                                state.restore(saved);
                                *x = start;
                                return Err(crate::step::non_finite());
                            }
                            // The clamp and clip shorten the move; the velocity has to
                            // describe the move taken, or the power adapt reads an
                            // integral of moves that never happened. An unshortened
                            // move leaves the velocity alone: `trial - x` is not
                            // always bit-identical to `dx`. A move rounding swallows
                            // whole is shortened to nothing.
                            let swallowed = trial == *x && dx.iter().any(|v| *v != 0.0);
                            if swallowed
                                || ((plain || shortened)
                                    && !state.abc
                                    && (self.atom_maxmove.is_some()
                                        || self.control.maxmove_cap().is_some()))
                            {
                                let taken = &trial - &*x;
                                fire_rescale_velocity(state, &dx, &taken);
                            }
                            trial
                        };
                        let mut trial = trial;
                        let mut ev = obj.value_and_gradient(trial.view());
                        // A flat trial with no answer retreats toward the start,
                        // inside the clip box, before the step is refused.
                        let mut halvings = 0;
                        while !curved
                            && !crate::step::finite(ev.0, ev.1.view())
                            && halvings < crate::accept::HALVINGS
                        {
                            let before = &trial - &*x;
                            let after = before.mapv(|v| 0.5 * v);
                            trial = &*x + &after;
                            fire_rescale_velocity(state, &before, &after);
                            halvings += 1;
                            ev = obj.value_and_gradient(trial.view());
                        }
                        if !crate::step::finite(ev.0, ev.1.view()) {
                            state.restore(saved);
                            *x = start;
                            return Err(crate::step::non_finite());
                        }
                        *x = trial;
                        if rigid.mode != RigidMode::Off
                            && let Some(xs) = x.as_slice()
                        {
                            hold.ws.set_anchor(xs);
                        }
                        value = ev.0;
                        grad = ev.1;
                        let mut raw_new = grad.mapv(|g| -g);
                        rigid.force(&mut hold.ws, &mut raw_new);
                        #[allow(unused_mut)]
                        let mut steep_new =
                            preconditioned(&self.precon, self.frozen.as_deref(), &raw_new)?;
                        rigid.force(&mut hold.ws, &mut steep_new);
                        rigid.velocity(&mut hold.ws, &mut state.vel);
                        #[cfg(feature = "highs")]
                        if boxed {
                            crate::box_objective::project_tangent(obj.bounds(), x, &mut raw_new);
                            crate::box_objective::project_tangent(obj.bounds(), x, &mut steep_new);
                            crate::box_objective::project_tangent(obj.bounds(), x, &mut state.vel);
                        }
                        if matches!(state.kind, FireKind::V1) {
                            power_trace = crate::vecops::dot(raw_new.view(), state.vel.view());
                        }
                        let mix_new = fire_mix(&self.precon, &state.vel, &raw_new, &steep_new);
                        fire_after_v1_metric(state, &raw_new, &steep_new, mix_new);
                        if self.fire_trace_on {
                            let (prev_hsb, prev_clip) = match self.fire_trace.last() {
                                Some(last) => (last.half_step_backs, last.clipped_moves),
                                None => (0, 0),
                            };
                            self.fire_trace.push(FireTrace {
                                dt: state.dt,
                                dt_max: state.dt_max,
                                alpha: state.alpha,
                                power: power_trace,
                                n_pos: state.n_pos,
                                half_step_backs: prev_hsb + usize::from(hsb_trace),
                                clipped_moves: prev_clip + usize::from(clip_trace),
                            });
                        }
                    }
                }
                Inner::Bb { prev_s, prev_y } => {
                    let mut dir = bb_direction(prev_s.as_ref(), prev_y.as_ref(), &grad, self.istep);
                    if level_set_on {
                        dir = project_tangent(grad.view(), &dir)?;
                    }
                    let old = x.clone();
                    let gold = grad.clone();
                    let (npos, nval, ngrad, moved, trial_missing) = accept_step(
                        obj,
                        x,
                        value,
                        &gold,
                        &dir,
                        Acceptance {
                            control: &self.control,
                            accept: self.accept,
                            e_hist: &mut self.e_hist,
                            atom_maxmove: self.atom_maxmove,
                            manifold: &self.manifold,
                        },
                    );
                    // One trial. A non-finite answer is an error only when no
                    // shorter displacement along the same direction has a
                    // value either: a step into a region the oracle does not
                    // answer is refused, and the start stays.
                    if trial_missing
                        && missing_is_error
                        && !shorter_trial_answers(
                            obj,
                            x,
                            &dir,
                            &self.control,
                            self.atom_maxmove,
                            &self.manifold,
                        )
                    {
                        return Err(crate::step::non_finite());
                    }
                    *x = npos;
                    value = nval;
                    grad = ngrad;
                    if moved {
                        if self.manifold.is_flat() {
                            *prev_s = Some(&*x - &old);
                            *prev_y = Some(&grad - &gold);
                        } else {
                            bb_from = Some((old, gold));
                        }
                    } else if self.accept != Accept::None {
                        // The refused spectral length would be retried from
                        // the same point on every later call.
                        *prev_s = None;
                        *prev_y = None;
                    }
                }
                Inner::Pso { .. }
                | Inner::Newton { .. }
                | Inner::Dogleg { .. }
                | Inner::NewtonCg { .. }
                | Inner::NewtonPcg { .. } => unreachable!(),
            }

            // A translation retract maps the accepted point to itself; the
            // round trip start + (x - start) only adds rounding (one ulp of
            // a 30 Angstrom coordinate is 3.6e-15) and would buy a second
            // oracle call at the same geometry.
            // BB and the direct first-order routes evaluate the retracted point.
            // A nonlinear retraction applied to its chord is a different point.
            // The stepper is done with the workspace; the hold puts it back.
            drop(hold);
            self.fire2 = fire2_local;
            if stalled {
                return Err(Error::FireStalled { steps: self.steps });
            }
        }
        let curved_trial = !self.manifold.is_flat()
            && matches!(
                &self.inner,
                Inner::Steepest
                    | Inner::Nlcg { .. }
                    | Inner::Bfgs { .. }
                    | Inner::Adam { .. }
                    | Inner::Fire(_)
            );
        let already_retracted = matches!(&self.overlay, Overlay::None)
            && (matches!(&self.inner, Inner::Bb { .. })
                || on_set
                || curved_trial
                || (self.accept == Accept::Step
                    && matches!(
                        &self.inner,
                        Inner::Lbfgs(_)
                            | Inner::Steepest
                            | Inner::Nlcg { .. }
                            | Inner::Bfgs { .. }
                            | Inner::Sr1 { .. }
                            | Inner::Sr2 { .. }
                            | Inner::Adam { .. }
                    )));
        // Riemannian CG already retracted along its own curve. A second
        // retraction of the chord would leave that curve. The level-set
        // retraction below still runs.
        let rcg_retracted = matches!(&self.overlay, Overlay::Rcg(_));
        let y = if already_retracted || rcg_retracted || self.manifold.retract_is_translation() {
            None
        } else {
            Some(self.manifold.retract(&start, &(&*x - &start)))
        };
        if let Some(y) = y.filter(|y| y.iter().zip(x.iter()).any(|(a, b)| (*a - *b).abs() > 1e-15))
        {
            *x = y;
            let ev = obj.value_and_gradient(x.view());
            value = ev.0;
            grad = ev.1;
        }
        self.retract_level_set_here(obj, x, &mut value, &mut grad)?;
        let level_grad = grad.clone();
        grad = self.tangent_grad(x, &grad)?;
        if let Some((old, gold_bb)) = bb_from {
            let (s, y_pair) = self.lbfgs_sy(&old, x, &gold_bb, &grad);
            if let Inner::Bb { prev_s, prev_y } = &mut self.inner {
                *prev_s = Some(s);
                *prev_y = Some(y_pair);
            }
        }
        if self.level_set.is_some()
            && let Inner::Fire(state) = &mut self.inner
        {
            state.vel = project_tangent(level_grad.view(), &state.vel)?;
        }
        if let Some((old_x, old_g)) = sr_secant
            && x.iter().zip(old_x.iter()).any(|(a, b)| a != b)
        {
            let s = &*x - &old_x;
            let y = &grad - &old_g;
            match &mut self.inner {
                Inner::Sr1 { h, .. } => {
                    let _ = sr1_hessian_update(h, &s, &y);
                }
                Inner::Sr2 { b, .. } => sr2_hessian_update(b, &s, &y),
                _ => {}
            }
        }

        if !self.manifold.is_flat() {
            self.transport_stored_pairs(&start, x);
        }
        let pair = if matches!(self.inner, Inner::Lbfgs(_))
            && x.iter().zip(start.iter()).any(|(a, b)| a != b)
        {
            let (mut s, mut y) = self.lbfgs_sy(&start, x, &gold, &grad);
            self.project_level_set_pair(&level_grad, &mut s, &mut y)?;
            Some((s, y, l2(&grad)))
        } else {
            None
        };
        if let (Inner::Lbfgs(solver), Some((s, y, gn))) = (&mut self.inner, pair) {
            // Only the final transported pair can enter the history. A
            // refused pair leaves every retained pair in place.
            let kept = solver.push_pair(s, y, Some(gn));
            if !kept && self.level_set.is_some() && self.accept == Accept::Step {
                solver.forget();
            }
        }

        self.remember(x, value, &grad);
        if matches!(self.manifold, ManifoldKind::Hyperbolic) {
            self.last_egrad = level_grad;
        }
        self.steps += 1;
        let grad_norm = self.stationarity_norm(x, &grad);
        let mut status = self
            .control
            .classify(grad_norm, self.free_len(obj.bounds()));
        if energy_stall && status == Status::Iterating {
            status = Status::NoiseFloor;
        }
        let report = self.finish(value, x, &grad, grad_norm, status);
        if line_failed && status == Status::Iterating {
            return Ok(report.with_stop_reason(StopReason::LineSearchFailed));
        }
        if line_stop.is_some() && status == Status::Iterating {
            Ok(report.with_stop_reason(crate::StopReason::LineSearchRounding))
        } else {
            Ok(report)
        }
    }

    fn step_pso<O>(&mut self, obj: &O, x: &mut Array1<f64>) -> Result<Report>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        let origin = x.clone();
        let frozen = self.frozen.clone();
        let mask = crate::frozen::FrozenMask::new(frozen.as_deref(), origin.len());
        // The box of a frozen coordinate has no width. No particle leaves
        // the caller's value there, so every value the swarm compares
        // belongs to a point the session may report.
        let mut held = obj.bounds().clone();
        if let Some(mask) = &mask {
            mask.restore(&origin, &mut held.low);
            mask.restore(&origin, &mut held.high);
        }
        let bounds = &held;
        let (n_particles, _inertia, _c1, _c2) = match &self.inner {
            Inner::Pso {
                n_particles,
                inertia,
                c1,
                c2,
                ..
            } => (*n_particles, *inertia, *c1, *c2),
            _ => unreachable!(),
        };
        let prior = match &self.inner {
            Inner::Pso { swarm, .. } => swarm.clone(),
            _ => None,
        };
        // The values a swarm remembers belong to the frozen values it was
        // drawn with. A caller that moves one starts another swarm.
        if let (Some(mask), Inner::Pso { swarm, .. }) = (&mask, &mut self.inner)
            && swarm
                .as_ref()
                .is_some_and(|state| !mask.agrees(&origin, &state.gbest_position))
        {
            *swarm = None;
        }
        if match &self.inner {
            Inner::Pso { swarm, .. } => swarm.is_none(),
            _ => true,
        } {
            let mut rng = StdRng::seed_from_u64(RNG_SEED);
            let start_val = obj.eval(x.view());
            let mut swarm = Vec::with_capacity(n_particles);
            swarm.push(Particle {
                velocity: random_velocity(bounds, &mut rng),
                best_position: x.clone(),
                best_value: start_val,
                position: x.clone(),
            });
            let mut gbest_position = swarm[0].best_position.clone();
            let mut gbest_value = start_val;
            for _ in 1..n_particles {
                let mut position = obj.bounds().mkpoint(&mut rng);
                if let Some(mask) = &mask {
                    mask.restore(&origin, &mut position);
                }
                let value = obj.eval(position.view());
                let particle = Particle {
                    velocity: random_velocity(bounds, &mut rng),
                    best_position: position.clone(),
                    best_value: value,
                    position,
                };
                if particle.best_value < gbest_value {
                    gbest_position = particle.best_position.clone();
                    gbest_value = particle.best_value;
                }
                swarm.push(particle);
            }
            if let Inner::Pso { swarm: slot, .. } = &mut self.inner {
                *slot = Some(PsoState {
                    swarm,
                    gbest_position,
                    gbest_value,
                    rng,
                });
            }
        }
        let reported = if let Inner::Pso {
            swarm: Some(state),
            inertia,
            c1,
            c2,
            ..
        } = &mut self.inner
        {
            update_swarm(
                obj,
                bounds,
                &mut state.swarm,
                &mut state.gbest_position,
                &mut state.gbest_value,
                (*inertia, *c1, *c2),
                &mut state.rng,
            );
            *x = state.gbest_position.clone();
            if let Some(mask) = &mask {
                mask.restore(&origin, x);
            }
            let (value, grad) = obj.value_and_gradient(x.view());
            // gbest is the point this step would keep. A non-finite answer
            // there drops the swarm update and leaves the start.
            if !crate::step::finite(value, grad.view()) {
                None
            } else {
                Some((value, grad))
            }
        } else {
            unreachable!("PSO slot populated above")
        };
        let Some((value, grad)) = reported else {
            *x = origin;
            if let Inner::Pso { swarm, .. } = &mut self.inner {
                *swarm = prior;
            }
            return Err(crate::step::non_finite());
        };
        self.steps += 1;
        Ok(self.finish(
            value,
            x,
            &grad,
            self.stationarity_norm(x, &grad),
            self.control.classify(
                self.stationarity_norm(x, &grad),
                self.free_len(obj.bounds()),
            ),
        ))
    }

    fn sr_opening_radius(&self) -> f64 {
        sr_trust_limits(
            self.control.istep,
            self.dim,
            self.atom_maxmove,
            self.control.maxmove_cap(),
        )
        .0
    }

    fn reset_sr_radius(&mut self) {
        if matches!(self.inner, Inner::Sr1 { .. } | Inner::Sr2 { .. }) {
            self.sr_radius = self.sr_opening_radius();
        }
    }

    fn clip_trial(&self, origin: &Array1<f64>, trial: &mut Array1<f64>) {
        apply_caps(origin, trial, self.atom_maxmove, self.control.maxmove_cap());
    }

    /// One SR1/SR2 trust-region trial. The Hessian update waits until the
    /// accepted point has been retracted.
    fn sr_trust_attempt<O>(
        &mut self,
        obj: &O,
        x: &mut Array1<f64>,
        value: &mut f64,
        grad: &mut Array1<f64>,
        start: &Array1<f64>,
        gold: &Array1<f64>,
        secant: &mut Option<(Array1<f64>, Array1<f64>)>,
    ) -> Result<()>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        let radius = self.sr_radius;
        let model = match &self.inner {
            Inner::Sr1 { h, .. } => h.clone(),
            Inner::Sr2 { b, .. } => b.clone(),
            _ => return Ok(()),
        };
        let (_, rmax) = sr_trust_limits(
            self.control.istep,
            self.dim,
            self.atom_maxmove,
            self.control.maxmove_cap(),
        );
        let mut dir = sr_trust_direction(&model, grad, radius);
        self.remove_rigid(&mut dir, x);
        dir = self.project_vec(x, &dir);
        let mut trial = &*x + &dir;
        self.clip_trial(x, &mut trial);
        trial = obj.bounds().clip(trial.view());
        let p = &trial - &*x;
        let pnorm = l2(&p);
        let mut rho = -1.0;
        let mut finite = false;
        let mut ft = *value;
        let mut gt = grad.clone();
        if pnorm.is_finite() && pnorm > 1e-16 {
            let ev = obj.value_and_gradient(trial.view());
            ft = ev.0;
            gt = ev.1;
            if !crate::step::finite(ft, gt.view()) {
                // None would keep this trial, so the missing answer is the
                // error and the radius stays. Step, energy and nonmonotone
                // refuse it and shrink the radius.
                if self.missing_oracle_is_error() {
                    return Err(crate::step::non_finite());
                }
            } else {
                finite = true;
                rho = reduction_ratio(*value - ft, predicted_reduction(&model, grad, &p));
            }
        }
        let new_radius = update_radius(radius, rho, pnorm, rmax);
        self.sr_radius = new_radius;
        let take = finite && (self.accept == Accept::Step || accept_ratio(rho));
        if take {
            *secant = Some((start.clone(), gold.clone()));
            *x = trial;
            *value = ft;
            *grad = gt;
        }
        Ok(())
    }
    fn reset_overlay(&mut self) {
        match &mut self.overlay {
            Overlay::QuickMin(state, session) => {
                state.reset();
                session.forget_last();
            }
            Overlay::Ode12r(state) => state.reset(),
            Overlay::MdMin(state) => state.reset(),
            Overlay::Diis(state) => state.clear(),
            Overlay::GromacsSteep(state) => state.reset(self.control.istep),
            Overlay::GpMin(Some(state)) => {
                let _ = state.reset();
            }
            Overlay::GpMin(None) => {}
            Overlay::GromacsCg(state) => state.reset(),
            Overlay::Rcg(state) => state.reset(),
            Overlay::GromacsLbfgs(state) => state.reset(),
            Overlay::None => {}
        }
    }

    /// Outer steps completed on this session.
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Current maximum displacement of a GROMACS steep session.
    ///
    /// Other methods return `None`.
    pub fn gromacs_step_size(&self) -> Option<f64> {
        match &self.overlay {
            Overlay::GromacsSteep(state) => Some(state.step_size()),
            _ => None,
        }
    }

    /// Parameters of a GROMACS steep session.
    ///
    /// Other methods return `None`.
    pub fn gromacs_steep_config(&self) -> Option<GromacsSteepConfig> {
        match &self.overlay {
            Overlay::GromacsSteep(state) => Some(state.config()),
            _ => None,
        }
    }

    /// Parameters of a GPMin session.
    ///
    /// Other methods return `None`.
    pub fn gpmin_config(&self) -> Option<GpMinConfig> {
        match &self.overlay {
            Overlay::GpMin(Some(state)) => Some(state.config()),
            _ => None,
        }
    }

    /// Current `(weight, scale, noise)` hyperparameters of a GPMin session.
    ///
    /// Other methods return `None`.
    pub fn gpmin_hyperparameters(&self) -> Option<(f64, f64, f64)> {
        match &self.overlay {
            Overlay::GpMin(Some(state)) => Some(state.hyperparameters()),
            _ => None,
        }
    }

    /// Parameters of a GROMACS L-BFGS session.
    ///
    /// Other methods return `None`.
    pub fn gromacs_lbfgs_config(&self) -> Option<GromacsLbfgsConfig> {
        match &self.overlay {
            Overlay::GromacsLbfgs(state) => Some(state.config()),
            _ => None,
        }
    }

    /// Current scalar line step of a GROMACS L-BFGS session.
    ///
    /// Other methods return `None`.
    pub fn gromacs_lbfgs_step_size(&self) -> Option<f64> {
        match &self.overlay {
            Overlay::GromacsLbfgs(state) => Some(state.step_size()),
            _ => None,
        }
    }

    /// Parameters of a GROMACS conjugate-gradient session.
    ///
    /// Other methods return `None`.
    pub fn gromacs_cg_config(&self) -> Option<GromacsCgConfig> {
        match &self.overlay {
            Overlay::GromacsCg(state) => Some(state.config()),
            _ => None,
        }
    }

    /// Norm that every stop test and [`Report::grad_norm`] apply to the gradient.
    pub fn set_stop_norm(&mut self, norm: StopNorm) {
        self.stop_norm = norm;
    }

    /// Opt in to [`crate::Error::StopUnmet`] from [`Self::run`].
    ///
    /// The default is off. One [`Self::step`] is unchanged: a step that
    /// is still iterating is not an unmet minimization.
    pub fn set_error_on_unmet(&mut self, on: bool) {
        self.control.error_on_unmet = on;
    }

    /// Opt in to [`crate::Error::NotConverged`] from [`Self::run`].
    ///
    /// The default is off. A step stays `Ok`, except that a first-order
    /// step which took no move and left its state unchanged reports
    /// [`Status::StepTolerance`]. A finished run whose gradient norm is
    /// not below `gtol` returns the error, and the boxed report is the
    /// terminal point.
    pub fn set_require_convergence(&mut self, on: bool) {
        self.control.require_convergence = on;
    }

    /// Record the backward-error polish flag on this session's control.
    ///
    /// [`Self::run`] does not form a Hessian. [`crate::minimize_newton`],
    /// [`crate::minimize_method_hess`], [`crate::minimize_method_hvp`],
    /// [`crate::polish_newton`] and [`crate::polish_hvp`] read the flag.
    pub fn set_backward_polish(&mut self, on: bool) {
        self.control.backward_polish = on;
    }

    /// Norm selected by [`Self::set_stop_norm`].
    pub fn stop_norm(&self) -> StopNorm {
        self.stop_norm
    }

    /// Read `[at, dim)` as cell coordinates, such as the box degrees of
    /// freedom a variable-cell relaxation appends to `3N` atom
    /// coordinates.
    ///
    /// The per-atom cap and [`StopNorm::MaxAtom`] then group only
    /// `[0, at)` in `(x, y, z)` triples and count each cell coordinate on
    /// its own. Under the per-atom cap a cell coordinate moves at most
    /// `maxmove` in one step: a longer step is scaled down as a whole, as
    /// for an atom. A non-positive or NaN `maxmove` bounds it by the
    /// per-atom cap and `+inf` leaves it free. Without a per-atom cap the
    /// cell coordinates are not capped either. `at` must be a multiple
    /// of 3 no larger than the dimension, and `at == dim` removes the
    /// block. Sessions on other manifolds than the Euclidean one ignore it.
    pub fn set_cell_block(&mut self, at: usize, maxmove: f64) -> Result<()> {
        if at > self.dim {
            return Err(Error::CellBlock {
                what: "the cell block starts past the end of x",
            });
        }
        if at == self.dim {
            self.cell_block = None;
            return Ok(());
        }
        if !at.is_multiple_of(3) {
            return Err(Error::CellBlock {
                what: "the atom coordinates before the cell block are not whole triples",
            });
        }
        self.cell_block = Some((at, maxmove));
        Ok(())
    }

    /// First cell coordinate and cell cap of [`Self::set_cell_block`].
    pub fn cell_block(&self) -> Option<(usize, f64)> {
        self.cell_block
    }

    fn cell_split(&self) -> Option<(usize, f64)> {
        self.cell_block
            .filter(|_| self.manifold == ManifoldKind::Euclidean)
    }

    /// The layout the per-atom measures read while this session steps.
    fn cell_layout(&self) -> Option<crate::cell::CellBlock> {
        let (at, maxmove) = self.cell_split()?;
        let atom_cap = match self.atom_maxmove {
            Some(cap) => cap,
            None => crate::step::DEFAULT_ATOM_MAXMOVE,
        };
        Some(crate::cell::CellBlock {
            at,
            weight: crate::cell::CellBlock::weight_for(atom_cap, maxmove),
        })
    }

    fn stop_norm_of(&self, g: ArrayView1<f64>) -> f64 {
        self.stop_norm
            .of_cells(g, self.cell_split().map(|(at, _)| at))
    }

    /// Parameter set of a FIRE 2.0 session. The integrator restarts from
    /// [`Control::istep`]. [`FirePreset::Guenole2020`] also installs the
    /// published schedule, so a non-positive power run stops at `vdfmax`.
    pub fn set_fire_preset(&mut self, preset: FirePreset) -> Result<()> {
        let dt = match &mut self.inner {
            Inner::Fire(state) if state.kind == FireKind::V2 => {
                state.set_preset(preset);
                state.dt
            }
            _ => return Err(Error::NeedFire2),
        };
        // The preset keeps the prepare/into integrator. The published
        // Guénolé integrator, including its vdfmax stop, is
        // [`Self::set_fire_variant`].
        let _ = dt;
        self.fire2 = None;
        self.apply_default_atom_cap();
        Ok(())
    }

    /// Shrink factor of a GROMACS steep session. The current displacement
    /// is kept. A budget that [`GromacsSteepConfig::with_shrink`] derived
    /// is rederived here from this session's own step size, not the
    /// step size `config` was built for; see
    /// [`GromacsSteep::set_config`](crate::GromacsSteep::set_config).
    /// Other methods return [`Error::Steep`].
    pub fn set_gromacs_steep_config(&mut self, config: GromacsSteepConfig) -> Result<()> {
        match &mut self.overlay {
            Overlay::GromacsSteep(state) => state.set_config(config),
            _ => Err(Error::Steep {
                what: "parameters require a gromacs-steep session",
            }),
        }
    }

    /// Replace the configuration of a GPMin session and clear its GP
    /// training history. Other methods return [`Error::GpMin`].
    pub fn set_gpmin_config(&mut self, config: GpMinConfig) -> Result<()> {
        match &mut self.overlay {
            Overlay::GpMin(Some(state)) => state.set_config(config),
            Overlay::GpMin(None) => Err(Error::GpMin {
                what: "dimension must be positive",
            }),
            _ => Err(Error::GpMin {
                what: "parameters require a gpmin session",
            }),
        }
    }

    /// Correction-memory capacity of a GROMACS L-BFGS session (`nbfgscorr`).
    ///
    /// Other methods return [`Error::GromacsLbfgs`].
    pub fn set_gromacs_lbfgs_config(&mut self, config: GromacsLbfgsConfig) -> Result<()> {
        match &mut self.overlay {
            Overlay::GromacsLbfgs(state) => state.set_config(config),
            _ => Err(Error::GromacsLbfgs {
                what: "parameters require a gromacs-lbfgs session",
            }),
        }
    }

    /// Periodic steepest-descent restart interval of a GROMACS
    /// conjugate-gradient session (`nstcgsteep`). Zero turns the periodic
    /// restart off.
    ///
    /// Other methods return [`Error::GromacsCg`].
    pub fn set_gromacs_cg_config(&mut self, config: GromacsCgConfig) -> Result<()> {
        match &mut self.overlay {
            Overlay::GromacsCg(state) => {
                state.set_config(config);
                Ok(())
            }
            _ => Err(Error::GromacsCg {
                what: "parameters require a gromacs-cg session",
            }),
        }
    }

    /// Integrator parameters of a FIRE session. The velocity is cleared.
    ///
    /// `dt` and `dt_max` are finite and positive with `dt <= dt_max`.
    /// `n_min` is at most `isize::MAX`. `f_inc` is finite and greater
    /// than 1. `f_dec` and `f_alpha` are in (0, 1). `alpha` is in
    /// [0, 1), so zero is accepted. A value outside those ranges returns
    /// [`Error::InvalidControl`] and leaves the session as it was.
    /// [`FireConfig::cap_two_step_overshoot`] is applied as given.
    /// On [`FirePreset::Guenole2020`] the floor is `0.02 * dt`, including
    /// the published schedule, unless `config` has a `dt_min`. That one
    /// is finite, positive and at most `dt`. A `dt_max` from `config` is
    /// the cap. On a session that has stepped, a `config` that restates
    /// Table 1 and the cap in place, ten times the opening step, only
    /// shortens the current step: the floor stays at `0.02` times the
    /// opening step, also after [`Self::forget`].
    pub fn set_fire_config(&mut self, config: FireConfig) -> Result<()> {
        validate_fire_config(&config)?;
        let floor = match &mut self.inner {
            Inner::Fire(state) => {
                state.apply_config(&config);
                (state.preset() == FirePreset::Guenole2020).then(|| state.dt_min())
            }
            _ => return Err(Error::NeedFire),
        };
        self.control.istep = config.dt;
        self.istep = config.dt;
        if let (Some(floor), Some(ext)) = (floor, &mut self.fire2) {
            ext.dt_min = floor;
        }
        Ok(())
    }

    /// Whether a FIRE session caps `dt_max` after a two-step overshoot.
    #[cfg(feature = "capi")]
    pub(crate) fn fire_caps_two_step_overshoot(&self) -> bool {
        match &self.inner {
            Inner::Fire(state) => state.caps_two_step_overshoot(),
            _ => false,
        }
    }

    /// Opt into capping `dt_max` after one downhill step followed by an uphill one.
    pub fn set_fire_cap_two_step_overshoot(&mut self, on: bool) -> Result<()> {
        match &mut self.inner {
            Inner::Fire(state) if state.kind == FireKind::V2 => {
                state.set_cap_two_step_overshoot(on);
                Ok(())
            }
            _ => Err(Error::NeedFire2),
        }
    }

    /// Kick and mix FIRE 2.0 along the metric image of the force.
    ///
    /// Off by default. The default kick is the raw force. From rest that
    /// kick is the whole step, so an atom the inverse couples stays put.
    /// Turning this on follows the image for the kick and the mix. Power
    /// stays the raw force dotted with the velocity. FIRE 1.0 is unchanged.
    /// A session that is not FIRE 2.0 returns [`Error::NeedFire2`].
    pub fn set_fire_metric_kick(&mut self, on: bool) -> Result<()> {
        let fire2 = matches!(&self.inner, Inner::Fire(state) if state.kind == FireKind::V2);
        if fire2 {
            self.fire_metric_kick = on;
            Ok(())
        } else {
            Err(Error::NeedFire2)
        }
    }

    /// ABC-FIRE on a FIRE 2.0 session. The fill path applies the bias.
    /// [`Solver::step`] on the published schedule keeps [`fire2_displacement`](crate::fire::fire2_displacement).
    pub fn set_fire_abc(&mut self, on: bool) -> Result<()> {
        match &mut self.inner {
            Inner::Fire(state) if state.kind == FireKind::V2 => {
                state.abc = on;
                Ok(())
            }
            _ => Err(Error::NeedFire2),
        }
    }

    /// FIRE 2.0 mix norm from the velocity before the Euler kick.
    ///
    /// The default is off, so the mix reads `|v|` after `v += dt F`.
    /// On, `|v|` is the velocity before that kick, and `(1 - alpha)`
    /// still multiplies the kicked velocity. A zero velocity keeps the
    /// post-kick norm. A preconditioned session on
    /// [`FireVariant::Guenole2020`] passes metric norms taken before the
    /// kick either way, so this setting does not change that step.
    /// Other methods return [`Error::NeedFire2`].
    pub fn set_fire_mix_pre_kick(&mut self, on: bool) -> Result<()> {
        match &mut self.inner {
            Inner::Fire(state) if state.kind == FireKind::V2 => {
                state.set_mix_pre_kick(on);
                Ok(())
            }
            _ => Err(Error::NeedFire2),
        }
    }

    /// Start recording per-step [`FireTrace`] entries on a FIRE session.
    pub fn start_fire_trace(&mut self) {
        self.fire_trace.clear();
        self.fire_trace_on = true;
    }

    /// Take the recorded [`FireTrace`] entries, if tracing was started.
    pub fn take_fire_trace(&mut self) -> Vec<FireTrace> {
        self.fire_trace_on = false;
        std::mem::take(&mut self.fire_trace)
    }

    /// Step-length rule for an L-BFGS session.
    ///
    /// [`LbfgsStep::Capped`] at [`crate::EON_MAX_MOVE`] is the default:
    /// the eOn step, no line search. The first step probes curvature.
    /// A proposal at least as long as the cap clears the memory and
    /// steps along `H0` times the force. [`LbfgsStep::Scaled`] shortens
    /// the two-loop step and keeps the pairs. [`LbfgsStep::Wolfe`] opts
    /// into the strong Wolfe search.
    pub fn set_lbfgs_step(&mut self, step: LbfgsStep) -> Result<()> {
        let step = match step {
            LbfgsStep::Capped { max_atom } | LbfgsStep::Scaled { max_atom }
                if !max_atom.is_finite() =>
            {
                return Err(Error::LbfgsCap {
                    what: "max_atom is not finite",
                });
            }
            LbfgsStep::Capped { max_atom } if max_atom <= 0.0 => LbfgsStep::Capped {
                max_atom: crate::lbfgs::EON_MAX_MOVE,
            },
            LbfgsStep::Scaled { max_atom } if max_atom <= 0.0 => LbfgsStep::Scaled {
                max_atom: crate::lbfgs::EON_MAX_MOVE,
            },
            other => other,
        };
        if !matches!(self.inner, Inner::Lbfgs(_)) {
            return Err(Error::LbfgsCap {
                what: "requires an L-BFGS session",
            });
        }
        if matches!(step, LbfgsStep::Capped { .. } | LbfgsStep::Scaled { .. }) {
            if !matches!(self.manifold, ManifoldKind::Euclidean) {
                return Err(Error::LbfgsCap {
                    what: "requires Euclidean coordinates",
                });
            }
            if self.constraints.is_some() {
                return Err(Error::LbfgsCap {
                    what: "distance constraints are set",
                });
            }
            #[cfg(feature = "highs")]
            if self.highs {
                return Err(Error::LbfgsCap {
                    what: "HiGHS projection is set",
                });
            }
        }
        let cap = step.capped_limit();
        match &mut self.inner {
            Inner::Lbfgs(solver) => solver.step = step,
            _ => {
                return Err(Error::LbfgsCap {
                    what: "requires an L-BFGS session",
                });
            }
        }
        // Selecting a step rule clears the geometry choice.
        // [`Self::set_geometry_step`] is that algorithm, and a Wolfe
        // session with a per-atom cap also takes it unless set off.
        self.geometry_step = None;
        if let Some(cap) = cap {
            self.set_atom_maxmove(cap);
        }
        Ok(())
    }

    /// Opt into the eOn geometry step at `max_atom`.
    pub fn set_lbfgs_capped(&mut self, max_atom: f64) -> Result<()> {
        self.set_lbfgs_step(LbfgsStep::Capped { max_atom })
    }

    /// Step-length rule stored on an L-BFGS session.
    /// Other methods report [`LbfgsStep::Wolfe`].
    pub fn lbfgs_step(&self) -> LbfgsStep {
        match &self.inner {
            Inner::Lbfgs(solver) => solver.step,
            _ => LbfgsStep::Wolfe,
        }
    }

    /// ASE's fixed inverse-Hessian scale. `None` keeps the Nocedal-Wright scale.
    pub fn set_lbfgs_fixed_h0(&mut self, h0: Option<f64>) -> Result<()> {
        match &mut self.inner {
            Inner::Lbfgs(solver) => {
                solver.fixed_h0 = h0.filter(|v| v.is_finite() && *v > 0.0);
                Ok(())
            }
            _ => Err(Error::LbfgsCap {
                what: "requires an L-BFGS session",
            }),
        }
    }

    /// Measure the L-BFGS cap by the Euclidean length of the step.
    pub fn set_lbfgs_euclidean_cap(&mut self, on: bool) -> Result<()> {
        match &mut self.inner {
            Inner::Lbfgs(solver) => {
                solver.euclidean_cap = on;
                Ok(())
            }
            _ => Err(Error::LbfgsCap {
                what: "requires an L-BFGS session",
            }),
        }
    }

    /// Trust-region radius on the capped fill step. Off by default.
    pub fn set_lbfgs_trust(&mut self, on: bool) -> Result<()> {
        if !matches!(self.inner, Inner::Lbfgs(_)) {
            return Err(Error::LbfgsCap {
                what: "requires an L-BFGS session",
            });
        }
        let cap = self.motion_cap().unwrap_or(crate::lbfgs::EON_MAX_MOVE);
        self.trust = on;
        self.trust_delta = cap;
        self.trust_max = cap;
        if let Inner::Lbfgs(solver) = &mut self.inner {
            solver.keep_long = on;
        }
        Ok(())
    }

    /// Keep a long downhill quasi-Newton step and scale it per atom.
    pub fn set_lbfgs_model_atom(&mut self, on: bool) -> Result<()> {
        match &mut self.inner {
            Inner::Lbfgs(solver) => {
                solver.model_atom = on;
                Ok(())
            }
            _ => Err(Error::LbfgsCap {
                what: "requires an L-BFGS session",
            }),
        }
    }

    /// Compact trust-region step inside the per-atom cap.
    pub fn set_lbfgs_compact_tr(&mut self, on: bool) -> Result<()> {
        match &mut self.inner {
            Inner::Lbfgs(solver) => {
                solver.compact_tr = on;
                Ok(())
            }
            _ => Err(Error::LbfgsCap {
                what: "requires an L-BFGS session",
            }),
        }
    }

    /// Drop a pair with `s·y <= 0` and keep the older pairs.
    pub fn set_lbfgs_skip_bad(&mut self, on: bool) -> Result<()> {
        match &mut self.inner {
            Inner::Lbfgs(solver) => {
                solver.skip_bad = on;
                Ok(())
            }
            _ => Err(Error::LbfgsCap {
                what: "requires an L-BFGS session",
            }),
        }
    }

    /// Lindh model used by the eOn fill path. Distinct from [`Self::set_lindh`],
    /// which installs the geometry preconditioner.
    pub fn set_lindh_model(&mut self, spec: Option<LindhSpec>) -> Result<()> {
        if !matches!(self.inner, Inner::Lbfgs(_)) {
            return Err(Error::LbfgsCap {
                what: "requires an L-BFGS session",
            });
        }
        if let Some(spec) = &spec {
            if !(spec.c_stab.is_finite() && spec.c_stab > 0.0) {
                return Err(Error::Precon {
                    what: "c_stab is not positive",
                });
            }
            if !spec.z.is_empty() && spec.z.len() * 3 != self.dim {
                return Err(Error::Precon {
                    what: "atomic numbers do not match the dimension",
                });
            }
        }
        self.lindh_spec = spec;
        self.lindh_mu = None;
        if let Inner::Lbfgs(solver) = &mut self.inner {
            solver.set_lindh_factor(None);
        }
        Ok(())
    }

    fn ensure_lindh<G>(&mut self, x: &[f64], g: &[f64], mut grad_at: G)
    where
        G: FnMut(&[f64]) -> Array1<f64>,
    {
        if self.lindh_spec.is_none() {
            return;
        }
        if self.lindh_mu.is_none() {
            self.lindh_mu = Some(self.probe_lindh_mu(x, g, &mut grad_at));
        }
        let mu = self.lindh_mu.unwrap_or(1.0);
        let built = self
            .lindh_spec
            .as_ref()
            .and_then(|spec| crate::lindh::factor(x, &spec.z, spec.c_stab, spec.cell, mu));
        if let Inner::Lbfgs(solver) = &mut self.inner {
            solver.set_lindh_factor(built);
        }
    }

    fn probe_lindh_mu<G>(&self, x: &[f64], g: &[f64], grad_at: &mut G) -> f64
    where
        G: FnMut(&[f64]) -> Array1<f64>,
    {
        let norm = crate::vecops::nrm2_slice(g);
        if !(norm.is_finite() && norm > 0.0 && g.len() == x.len()) {
            return 1.0;
        }
        let fd = crate::lbfgs::EON_FINITE_DIFFERENCE;
        let mut probe = x.to_vec();
        let mut u = vec![0.0; g.len()];
        for i in 0..g.len() {
            u[i] = -g[i] / norm;
            probe[i] = x[i] + fd * u[i];
        }
        let gp = grad_at(&probe);
        if gp.len() != g.len() {
            return 1.0;
        }
        let mut curv = crate::vecops::Acc::new();
        for i in 0..g.len() {
            curv.add_prod(gp[i] - g[i], u[i]);
        }
        let curv = curv.value() / fd;
        let Some(spec) = self.lindh_spec.as_ref() else {
            return 1.0;
        };
        let quad = crate::lindh::shape_quad(x, &spec.z, spec.c_stab, spec.cell, &u);
        if curv.is_finite() && curv > 0.0 && quad > 1e-18 {
            curv / quad
        } else {
            1.0
        }
    }

    /// Drop the exponential preconditioner. Other geometry metrics stay.
    pub fn clear_exp(&mut self) {
        if self.exp.is_some() {
            self.clear_precon();
        }
    }

    /// Energy scale of the installed exponential preconditioner.
    #[must_use]
    pub fn exp_mu(&self) -> Option<f64> {
        if self.exp.is_none() {
            None
        } else {
            self.precon_scale()
        }
    }

    /// Cap the next exponential energy-scale estimate at 1.
    ///
    /// A finite estimate below 1 becomes 1, as in ASE 3.29.0
    /// `Exp.estimate_mu`. The default is off. A scale the caller
    /// supplied, and a scale already stored, stay until the next
    /// estimate. Returns false when no exponential preconditioner
    /// is installed.
    #[must_use]
    pub fn set_exp_mu_floor(&mut self, on: bool) -> bool {
        let Some(Slot::Exp(state)) = self.precon.as_mut() else {
            return false;
        };
        state.set_floor_mu(on);
        true
    }

    /// Keep every pair of `set` at its length. The method memory restarts.
    pub fn set_distance_constraints(&mut self, set: DistanceConstraints) -> Result<()> {
        self.refuse_constraint_settings(&set)?;
        self.constraints = Some(Arc::new(set));
        self.forget();
        Ok(())
    }

    /// Drop the constraint set. The method memory restarts.
    pub fn clear_distance_constraints(&mut self) {
        if self.constraints.take().is_some() {
            self.forget();
        }
    }

    /// The constraint set, if any.
    pub fn distance_constraints(&self) -> Option<&DistanceConstraints> {
        self.constraints.as_deref()
    }

    /// Keep accepted points on the level set `value(x) = target`.
    ///
    /// Trial directions, including the capped eOn L-BFGS displacement, and
    /// the FIRE velocity are projected onto the tangent of that set. Each
    /// accepted point is retracted by Newton along the objective gradient.
    /// Retraction stops at a tolerance in the units of the objective, or
    /// returns [`Error::LevelSetStalled`] when the residual does not contract.
    pub fn set_level_set(&mut self, level_set: LevelSetConstraint) -> Result<()> {
        self.level_set = Some(level_set.validate()?);
        Ok(())
    }

    /// Drop the level-set constraint.
    pub fn clear_level_set(&mut self) {
        self.level_set = None;
    }

    /// Active level-set constraint, if any.
    pub fn level_set(&self) -> Option<LevelSetConstraint> {
        self.level_set
    }

    /// Open the first raw-gradient step at `min(istep, 1 / |g|)`. The C API
    /// sets this when the caller leaves `istep` at zero.
    #[cfg(feature = "capi")]
    pub(crate) fn set_unit_first_step(&mut self) {
        self.unit_first_step = true;
    }

    /// Judge `x` with no step: [`Status::Tolerance`] or
    /// [`Status::NoiseFloor`] when the gradient evaluated there meets that
    /// stop, else [`Status::Budget`]. `x` is clipped to the objective's
    /// bounds, as a step clips it, and the method memory is untouched. The
    /// stationarity measure is the one a step opens with; a distance or
    /// equality constraint set does not project the gradient here, so
    /// such a session reads the larger, unprojected norm. Riemannian CG
    /// is the exception: it puts `x` on the manifold, in the box and on
    /// the bonds, as its step does, and reads the gradient cut by them
    /// there.
    pub(crate) fn assess<O>(&mut self, obj: &O, x: &mut Array1<f64>) -> Result<Report>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        self.begin_stops()?;
        if x.len() != self.dim || self.dim != Objective::dim(obj) {
            return Err(Error::Dim {
                got: x.len(),
                dim: self.dim,
            });
        }
        self.check_manifold(x.len())?;
        self.note_bounds(obj.bounds());
        let (value, raw_grad) = if self.same_last_x(x) {
            (self.last_value, self.last_grad.clone())
        } else {
            if x.iter().any(|v| !v.is_finite()) {
                return Err(crate::step::non_finite());
            }
            self.enter_start(obj.bounds(), x)?;
            self.gradient_calls += 1;
            self.evals += 1;
            obj.value_and_gradient(x.view())
        };
        let grad = self.tangent_grad(x, &raw_grad)?;
        if !value.is_finite() || grad.iter().any(|g| !g.is_finite()) {
            return Err(Error::Oracle {
                what: "non-finite value or gradient",
            });
        }
        let grad_norm = self.stationarity_norm(x, &grad);
        let status = self
            .control
            .finish_status(grad_norm, self.free_len(obj.bounds()), true);
        Ok(self.finish(value, x, &grad, grad_norm, status))
    }

    /// Minimize until a step reports a stop or the iteration budget is spent.
    ///
    /// The run ends on the first step whose status is not
    /// [`Status::Iterating`] and returns that status, so an energy-noise
    /// [`Status::NoiseFloor`] is kept rather than stepped past. A spent
    /// budget is [`Status::Budget`]. An L-BFGS run that spends it with `x`
    /// unmoved is [`crate::StopReason::LineSearchFailed`], as the one-shot
    /// [`crate::minimize_method`] reports it. A zero `maxiter` takes no
    /// step: the report is `Self::assess` of `x`, so it says
    /// [`Status::Tolerance`] only when the gradient evaluated there is
    /// below `gtol`.
    pub fn run<O>(&mut self, obj: &O, x: &mut Array1<f64>) -> Result<Report>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        if let Some(cell) = self.cell_layout() {
            let _cells = crate::cell::enter(Some(cell));
            return self.run_charted(&crate::cell::Unscoped(obj), x);
        }
        self.run_charted(obj, x)
    }

    fn run_charted<O>(&mut self, obj: &O, x: &mut Array1<f64>) -> Result<Report>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        if let Some(d) = self.chart.clone() {
            return self.in_chart(&d, obj, x, |s, obj, z| s.run_plain(obj, z));
        }
        self.run_plain(obj, x)
    }

    /// [`Self::run`] with a gauge move between steps.
    ///
    /// `gauge(x)` replaces the iterate with another representation of the
    /// same point: a map that leaves the objective unchanged, such as
    /// re-centring the pivot of a hyperplane on the plane. It acts on the
    /// caller's coordinates before every step but the first, so the
    /// returned report describes the point left in `x`. Every report
    /// carries its coordinates and gradient. The run ends as [`Self::run`]
    /// does, on the first step whose status is not [`Status::Iterating`],
    /// and a spent budget is [`Status::Budget`]. An L-BFGS run that spends
    /// it with `x` unmoved, and no gauge move, is
    /// [`crate::StopReason::LineSearchFailed`].
    ///
    /// A move is not a step: the value and gradient before it belong to
    /// the old representation, where a plane rotates about the old pivot,
    /// so their secant with the moved point holds no curvature. A gauge
    /// that changes `x` therefore rebases the session, as
    /// [`Self::rebase`]: the next step evaluates the objective afresh at
    /// the moved point and the retained curvature preconditions it. A
    /// gauge that leaves `x` as it was is no move.
    pub fn run_gauged<O, G>(&mut self, obj: &O, x: &mut Array1<f64>, mut gauge: G) -> Result<Report>
    where
        O: DifferentiableObjective<f64> + ?Sized,
        G: FnMut(&mut Array1<f64>),
    {
        self.validate_run_dims(obj, x)?;
        if self.control.maxiter == 0 {
            return self.run(obj, x);
        }
        let mut moved = false;
        let mut report = self.step(obj, x)?;
        moved |= self.last_step_moved;
        for _ in 1..self.control.maxiter {
            if self.control.converged(report.grad_norm) || report.status != Status::Iterating {
                break;
            }
            let before = x.clone();
            gauge(x);
            if *x != before {
                moved = true;
                self.rebase();
            }
            report = self.step(obj, x)?;
            moved |= self.last_step_moved;
        }
        report.status = match report.status {
            Status::Iterating if self.control.converged(report.grad_norm) => Status::Tolerance,
            Status::Iterating => Status::Budget,
            other => other,
        };
        self.control.deliver(self.name_budget(report, moved))
    }

    /// An L-BFGS run that spends its budget with the iterate unmoved is
    /// [`crate::StopReason::LineSearchFailed`], as in the one-shot driver.
    fn name_budget(&self, report: Report, moved: bool) -> Report {
        if matches!(self.inner, Inner::Lbfgs(_)) {
            report.with_budget_moved(moved)
        } else {
            report
        }
    }

    fn validate_run_dims<O>(&self, obj: &O, x: &Array1<f64>) -> Result<()>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        if x.len() != self.dim {
            return Err(Error::Dim {
                got: x.len(),
                dim: self.dim,
            });
        }
        let objective_dim = Objective::dim(obj);
        if objective_dim != self.dim {
            return Err(Error::Dim {
                got: objective_dim,
                dim: self.dim,
            });
        }
        Ok(())
    }

    fn run_plain<O>(&mut self, obj: &O, x: &mut Array1<f64>) -> Result<Report>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        self.validate_run_dims(obj, x)?;
        let budget = self.control.maxiter;
        if budget == 0 {
            let report = self.assess(obj, x)?;
            return self.control.deliver(report);
        }
        self.brief = true;
        let mut moved = false;
        let mut last = None;
        let mut stop: Result<()> = Ok(());
        for _ in 0..budget {
            match self.step_plain(obj, x) {
                Ok(rep) => {
                    moved |= self.last_step_moved;
                    let reason = match rep.status {
                        Status::Iterating if self.control.converged(rep.grad_norm) => {
                            crate::StopReason::Converged
                        }
                        _ => rep.stop_reason(),
                    };
                    last = Some((rep.value, rep.grad_norm, reason));
                    if reason != crate::StopReason::Iterating {
                        break;
                    }
                }
                Err(err) => {
                    stop = Err(err);
                    break;
                }
            }
        }
        self.brief = false;
        stop?;
        let Some((value, grad_norm, reason)) = last else {
            unreachable!("a positive budget takes a step or returns its error");
        };
        let reason = match reason {
            crate::StopReason::Iterating => crate::StopReason::MaxIter,
            other => other,
        };
        let g = self.reported_grad(x);
        let report = self
            .finish(value, x, &g, grad_norm, reason.status())
            .with_stop_reason(reason);
        self.control.deliver(self.name_budget(report, moved))
    }

    /// The gradient a step report carries, for the report at the end of a
    /// run. The unconstrained Newton-CG path remembers the raw gradient,
    /// which its difference products need; its reports are horizontal.
    fn reported_grad(&mut self, x: &Array1<f64>) -> Array1<f64> {
        let raw = self.constraints.is_none()
            && matches!(self.inner, Inner::NewtonCg { .. } | Inner::NewtonPcg { .. });
        if raw && self.last_grad.len() == x.len() {
            let g = self.last_grad.clone();
            self.horizontal_grad(x, &g)
        } else {
            self.last_grad.clone()
        }
    }

    /// Euclidean FIRE with the default preset and no preconditioner.
    fn fire_is_flat(&self) -> bool {
        let Inner::Fire(state) = &self.inner else {
            return false;
        };
        matches!(self.manifold, ManifoldKind::Euclidean)
            && !self.project_rigid
            && self.exp.is_none()
            && self.fire2.is_none()
            && !self.fire_trace_on
            && !state.abc
            && state.preset() == FirePreset::Default
    }

    fn use_scaled_lbfgs(&self) -> bool {
        if !matches!(self.lbfgs_step(), LbfgsStep::Scaled { .. }) {
            return false;
        }
        if self.geometry_step == Some(true) || !matches!(self.manifold, ManifoldKind::Euclidean) {
            return false;
        }
        if !matches!(self.inner, Inner::Lbfgs(_)) || self.constraints.is_some() {
            return false;
        }
        #[cfg(feature = "highs")]
        if self.highs {
            return false;
        }
        true
    }

    /// ASE length control: shorten the two-loop step, keep the pairs.
    /// A non-descent direction clears the memory and steps along the force.
    /// One non-finite trial is retried; a second restores the pairs.
    fn scaled_lbfgs_step<O>(
        &mut self,
        obj: &O,
        x: &mut Array1<f64>,
        _value: f64,
        grad: Array1<f64>,
    ) -> Result<Report>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        let cap = match self.lbfgs_step() {
            LbfgsStep::Scaled { max_atom } if max_atom > 0.0 => max_atom,
            _ => {
                return Err(Error::LbfgsCap {
                    what: "the cap is not positive",
                });
            }
        };
        let saved = match &self.inner {
            Inner::Lbfgs(solver) => solver.curvature(),
            _ => {
                return Err(Error::LbfgsCap {
                    what: "requires an L-BFGS session",
                });
            }
        };
        if !self.same_last_x(x)
            && let Some(previous) = self.last_pos.clone()
        {
            let s = &*x - &previous;
            let y = &grad - &self.last_grad;
            if let Inner::Lbfgs(solver) = &mut self.inner {
                let _ = solver.push(s, y);
            }
        }
        let proposed = match self.scaled_trial(obj, x, &grad, cap) {
            Ok(point) => point,
            Err(Error::Oracle { .. }) => {
                if let Inner::Lbfgs(solver) = &mut self.inner {
                    solver.forget();
                }
                match self.scaled_trial(obj, x, &grad, cap) {
                    Ok(point) => point,
                    Err(_) => {
                        if let Inner::Lbfgs(solver) = &mut self.inner {
                            solver.restore(saved);
                        }
                        return Err(Error::Oracle {
                            what: "non-finite value or gradient",
                        });
                    }
                }
            }
            Err(err) => {
                if let Inner::Lbfgs(solver) = &mut self.inner {
                    solver.restore(saved);
                }
                return Err(err);
            }
        };
        let (trial, tval, tgrad) = proposed;
        let old = x.clone();
        let gold = grad;
        *x = trial;
        let grad = self.horizontal_grad(x, &tgrad);
        let s = &*x - &old;
        let y = &grad - &gold;
        if let Inner::Lbfgs(solver) = &mut self.inner {
            let _ = solver.push(s, y);
        }
        self.remember(x, tval, &grad);
        self.steps += 1;
        Ok(self.report(tval, x, &grad))
    }

    fn scaled_trial<O>(
        &mut self,
        obj: &O,
        x: &Array1<f64>,
        grad: &Array1<f64>,
        cap: f64,
    ) -> Result<(Array1<f64>, f64, Array1<f64>)>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        let mut dir = match &self.inner {
            Inner::Lbfgs(solver) => solver.direction(grad.view()),
            _ => grad.mapv(|g| -g),
        };
        let slope = dir.dot2(grad);
        if !(slope.is_finite() && slope < 0.0) {
            if let Inner::Lbfgs(solver) = &mut self.inner {
                solver.forget();
            }
            dir = grad.mapv(|g| -g);
        }
        dir = self.project_vec(x, &dir);
        let mut trial = x + &dir;
        crate::step::scale_step_atom(x, &mut trial, cap);
        trial = obj.bounds().clip(trial.view());
        let (value, next) = obj.value_and_gradient(trial.view());
        if !value.is_finite() || next.iter().any(|v| !v.is_finite()) {
            return Err(Error::Oracle {
                what: "non-finite value or gradient",
            });
        }
        Ok((trial, value, next))
    }

    fn overlay_apply<O>(
        &mut self,
        obj: &O,
        x: &mut Array1<f64>,
        value_out: &mut f64,
        grad_out: &mut Array1<f64>,
        energy_out: &mut bool,
        line_options: LineSearchOptions,
        diis_alpha: f64,
        diis_atom_cap: Option<f64>,
        diis_euclidean_cap: Option<f64>,
        rcg_egrad: Array1<f64>,
    ) -> Result<()>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        let mut value = *value_out;
        let mut grad = grad_out.clone();
        let mut energy_stall = *energy_out;
        #[cfg(feature = "highs")]
        let boxed = self.has_coordinate_box();
        let mut overlay = std::mem::replace(&mut self.overlay, Overlay::None);
        // An error inside an arm used to drop the overlay that was taken
        // out above. The closure returns that error after the write-back.
        let applied = (|| -> Result<()> {
            match &mut overlay {
                Overlay::QuickMin(state, session) => {
                    #[allow(unused_mut)]
                    let mut force = grad.mapv(|g| -g);
                    #[cfg(feature = "highs")]
                    if boxed {
                        crate::box_objective::project_tangent(obj.bounds(), x, &mut force);
                        crate::box_objective::project_tangent(obj.bounds(), x, &mut state.vel);
                    }
                    let saved_state = state.clone();
                    let saved_session = session.clone();
                    let dx = quickmin_session_step(state.as_mut(), session.as_mut(), x, &force);
                    let mut trial = &*x + &dx;
                    if crate::quickmin::eon_reference(&session.options) {
                        if let Some(cap) = self.atom_maxmove {
                            crate::step::scale_step_atom_plain(x, &mut trial, cap);
                        } else if let Some(cap) = self.control.maxmove_cap() {
                            crate::step::scale_step(x, &mut trial, cap);
                        }
                    } else {
                        apply_caps(x, &mut trial, self.atom_maxmove, self.control.maxmove_cap());
                    }
                    let bounds = obj.bounds();
                    // A step that leaves the wide box is refused. Clipping
                    // it onto that wall would accept a point the step never
                    // proposed. A tighter objective box, and a session
                    // coordinate box, still clip.
                    #[cfg(feature = "highs")]
                    let coordinate_box = boxed;
                    #[cfg(not(feature = "highs"))]
                    let coordinate_box = false;
                    if Self::crosses_objective_box(
                        coordinate_box,
                        bounds.low.view(),
                        bounds.high.view(),
                        trial.view(),
                    ) {
                        *state = saved_state;
                        *session = saved_session;
                        return Err(Error::StepCrossesBox);
                    }
                    trial = bounds.clip(trial.view());
                    if session.options.rescale_on_clamp {
                        quickmin_rescale_velocity(&mut state.vel, &dx, &(&trial - &*x));
                    }
                    let ev = obj.value_and_gradient(trial.view());
                    // One trial. A non-finite answer puts the velocity and the
                    // step length back and leaves x where it was.
                    if !crate::step::finite(ev.0, ev.1.view()) {
                        *state = saved_state;
                        *session = saved_session;
                        return Err(crate::step::non_finite());
                    }
                    *x = trial;
                    value = ev.0;
                    grad = ev.1;
                    #[cfg(feature = "highs")]
                    if boxed {
                        crate::box_objective::project_tangent(obj.bounds(), x, &mut state.vel);
                    }
                }
                Overlay::Ode12r(state) => {
                    // Forward Euler on P^{-1} F with the ODE12r acceptance test.
                    // A rejected trial keeps x, value and grad; the next call
                    // reads them from the cache and retries with a shorter h.
                    #[allow(unused_mut)]
                    let mut force = grad.mapv(|g| -g);
                    #[allow(unused_mut)]
                    let mut steepest =
                        preconditioned(&self.precon, self.frozen.as_deref(), &force)?;
                    #[cfg(feature = "highs")]
                    if boxed {
                        crate::box_objective::project_tangent(obj.bounds(), x, &mut force);
                        crate::box_objective::project_tangent(obj.bounds(), x, &mut steepest);
                    }
                    let h = if state.scheme == crate::ode12r::Ode12rScheme::AseMin {
                        state.open_from_force(crate::ode12r::inf_norm(&steepest))
                    } else {
                        state.open()
                    };
                    let dx = steepest.mapv(|v| h * v);
                    let proposed = &*x + &dx;
                    let mut trial = proposed.clone();
                    apply_caps(x, &mut trial, self.atom_maxmove, self.control.maxmove_cap());
                    trial = obj.bounds().clip(trial.view());
                    // Only a move the cap or the box changed is shorter than h.
                    // The length ratio of an unchanged move rounds, and one ulp
                    // under h would trip the capped-move floor below.
                    let h_taken = if trial == proposed {
                        h
                    } else {
                        crate::ode12r::taken_step(h, &dx, &(&trial - &*x))
                    };
                    let (trial_value, trial_grad) = obj.value_and_gradient(trial.view());
                    // One trial. The acceptance test shortens h for the next
                    // step, so a non-finite answer is not a rejection it can
                    // recover from here. h stays at the length this trial used.
                    if !crate::step::finite(trial_value, trial_grad.view()) {
                        return Err(crate::step::non_finite());
                    }
                    #[allow(unused_mut)]
                    let mut force_new = trial_grad.mapv(|g| -g);
                    #[allow(unused_mut)]
                    let mut steepest_new =
                        preconditioned(&self.precon, self.frozen.as_deref(), &force_new)?;
                    #[cfg(feature = "highs")]
                    if boxed {
                        crate::box_objective::project_tangent(obj.bounds(), &trial, &mut force_new);
                        crate::box_objective::project_tangent(
                            obj.bounds(),
                            &trial,
                            &mut steepest_new,
                        );
                    }
                    let verdict =
                        state.judge(&force, &steepest, &force_new, &steepest_new, h_taken);
                    // An accepted move that the cap shortened is a length the
                    // surface took; the next trial starts no shorter, so the
                    // error estimate of a cap-bound move cannot shrink the
                    // step below the cap it is already held at.
                    if verdict.accepted && h_taken < h {
                        state.h = state.h.max(h_taken);
                    }
                    if verdict.accepted {
                        *x = trial;
                        value = trial_value;
                        grad = trial_grad;
                    }
                }
                Overlay::MdMin(state) => {
                    #[allow(unused_mut)]
                    let mut force = grad.mapv(|g| -g);
                    #[cfg(feature = "highs")]
                    if boxed {
                        crate::box_objective::project_tangent(obj.bounds(), x, &mut force);
                        crate::box_objective::project_tangent(obj.bounds(), x, &mut state.vel);
                    }
                    let dx = crate::mdmin::mdmin_displacement(state.as_mut(), &force);
                    let mut trial = &*x + &dx;
                    if let Some(cap) = self.control.maxmove_cap() {
                        crate::step::scale_step(x, &mut trial, cap);
                    }
                    trial = obj.bounds().clip(trial.view());
                    *x = trial;
                    let ev = obj.value_and_gradient(x.view());
                    value = ev.0;
                    grad = ev.1;
                    #[cfg(feature = "highs")]
                    if boxed {
                        crate::box_objective::project_tangent(obj.bounds(), x, &mut state.vel);
                    }
                }
                Overlay::Diis(state) => {
                    let alpha = diis_alpha;
                    let cap = diis_atom_cap.or(diis_euclidean_cap);
                    let gnorm_now = l2(&grad);
                    let saved = state.clone();
                    state.push(x.clone(), grad.clone());
                    let image = gdiis_point(state.positions(), state.gradients(), alpha, cap);
                    let built = state.gradients().len() >= 2;
                    let gdiis_dir = image.and_then(|y| {
                        let d = &y - &*x;
                        (d.dot2(&grad) < 0.0 && l2(&d) > 1e-16).then_some(d)
                    });
                    let tried_gdiis = gdiis_dir.is_some();
                    let (dir, open, direct) = if let Some(d) = gdiis_dir {
                        (d, 1.0, 1.0)
                    } else {
                        if built {
                            state.clear();
                        }
                        (grad.mapv(|g| -g), self.istep, self.istep)
                    };
                    let t = take_session_step(
                        obj,
                        x,
                        value,
                        &grad,
                        dir.view(),
                        open,
                        self.linesearch,
                        &self.control,
                        self.atom_maxmove,
                        self.accept,
                        &mut self.e_hist,
                        &self.manifold,
                        self.level_set,
                        direct,
                        line_options,
                    )?;
                    if t.non_finite && self.missing_oracle_is_error() {
                        *state = saved;
                        return Err(crate::step::non_finite());
                    }
                    energy_stall = t.energy_noise;
                    let force_fell = l2(&t.g) < gnorm_now;
                    if tried_gdiis && !(t.moved && force_fell) {
                        state.clear();
                    }
                    *x = t.x;
                    value = t.f;
                    grad = t.g;
                    if self.accept != Accept::Step {
                        self.istep = qn_istep(&self.control);
                    }
                }

                Overlay::GromacsSteep(_) | Overlay::GromacsCg(_) | Overlay::GromacsLbfgs(_) => {
                    unreachable!("GROMACS methods are dispatched before generic overlays")
                }
                Overlay::GpMin(_) => {
                    unreachable!("GPMin is dispatched before generic overlays")
                }
                Overlay::Rcg(state) => {
                    let linesearch = self.linesearch;
                    let caps = crate::step::Caps {
                        atom: self.atom_maxmove,
                        euclid: self.control.maxmove_cap(),
                    };
                    // `grad` is already the projected gradient of the stop.
                    // The step converts this Euclidean gradient once, in the
                    // field the stop reads: the horizontal gradient, the
                    // session tangent projection and transport, and the bond
                    // cut of a constraint set.
                    let egrad = rcg_egrad;
                    let field = field::ProjectedField::new(self);
                    let clip_stays = self.manifold.coordinate_clip_stays_on_set();
                    // The noise rule of every other method: a step whose best
                    // finite decrease misses `c * eps_f` is kept at its start.
                    let best_decrease = std::cell::Cell::new(f64::NEG_INFINITY);
                    let saw_trial = std::cell::Cell::new(false);
                    let saw_non_finite = std::cell::Cell::new(false);
                    let start_value = value;
                    let probe = |p: ArrayView1<'_, f64>| {
                        let (f, g) = obj.value_and_gradient(p);
                        if crate::step::finite(f, g.view()) {
                            saw_trial.set(true);
                            best_decrease.set(best_decrease.get().max(start_value - f));
                        } else {
                            saw_non_finite.set(true);
                        }
                        (f, g)
                    };
                    let held = state.clone();
                    let moved = if let Some(set) = self.constraints.as_deref() {
                        let bonded = crate::rcg::BondedManifold::new(&field, set);
                        crate::rcg::rcg_step(
                            &bonded,
                            &bonded,
                            state.as_mut(),
                            x,
                            value,
                            &egrad,
                            linesearch,
                            caps,
                            Some(obj.bounds()),
                            clip_stays,
                            probe,
                        )
                    } else {
                        crate::rcg::rcg_step(
                            &field,
                            &crate::rcg::Infallible,
                            state.as_mut(),
                            x,
                            value,
                            &egrad,
                            linesearch,
                            caps,
                            Some(obj.bounds()),
                            clip_stays,
                            probe,
                        )
                    };
                    let moved = match moved {
                        Ok(moved) => moved,
                        Err(err) => {
                            *state = held;
                            return Err(err);
                        }
                    };
                    // The search stayed, or the point it would keep is not
                    // finite, and it never evaluated a finite trial.
                    if (saw_non_finite.get() && !saw_trial.get())
                        || !crate::step::finite(moved.value, moved.egrad.view())
                    {
                        *state = held;
                        return Err(crate::step::non_finite());
                    }
                    let noise = saw_trial.get()
                        && self
                            .control
                            .noise_floor
                            .is_some_and(|floor| floor.stalled_on_energy(best_decrease.get()));
                    // The caller converts the gradient returned here, and
                    // `egrad2rgrad` is not idempotent on the Poincare ball, the
                    // positive orthant or SPD. A kept start returns its
                    // Euclidean gradient, as a moved step does. Its memory is
                    // the one held before the step: the step built its
                    // direction and step length at the refused point.
                    if noise {
                        energy_stall = true;
                        grad = egrad;
                        *state = held;
                    } else {
                        *x = moved.x;
                        value = moved.value;
                        grad = moved.egrad;
                    }
                }

                Overlay::None => {}
            }
            Ok(())
        })();
        self.overlay = overlay;
        applied?;
        *value_out = value;
        *grad_out = grad;
        *energy_out = energy_stall;
        Ok(())
    }
}

// The explicit step policy uses the method's direction and scale once.
// Other policies retain the configured line search and its initial step
// on a flat kind. A curved kind takes the retracted trial under the
// policy: the line search would evaluate the chord, off the set.
#[allow(clippy::too_many_arguments)]
fn take_session_step<O>(
    obj: &O,
    pos: &Array1<f64>,
    value: f64,
    grad: &Array1<f64>,
    dir: ArrayView1<'_, f64>,
    istep: f64,
    linesearch: LineSearch,
    control: &Control,
    atom_maxmove: Option<f64>,
    accept: Accept,
    e_hist: &mut VecDeque<f64>,
    manifold: &ManifoldKind,
    level_set: Option<LevelSetConstraint>,
    direct_scale: f64,
    options: LineSearchOptions,
) -> Result<Taken>
where
    O: DifferentiableObjective<f64> + ?Sized,
{
    if accept != Accept::Step && manifold.is_flat() && level_set.is_none() {
        return Ok(take_step_with_options(
            obj,
            pos,
            value,
            grad,
            dir,
            istep,
            linesearch,
            control,
            atom_maxmove,
            options,
        ));
    }
    if accept != Accept::Step && manifold.is_flat() {
        let direction = project_tangent(grad.view(), &dir.to_owned())?;
        return Ok(take_step_with_options(
            obj,
            pos,
            value,
            grad,
            direction.view(),
            istep,
            linesearch,
            control,
            atom_maxmove,
            options,
        ));
    }
    let mut direction = if direct_scale == 1.0 {
        dir.to_owned()
    } else {
        &dir * direct_scale
    };
    if level_set.is_some() {
        direction = project_tangent(grad.view(), &direction)?;
    }
    let (x, f, g, moved, non_finite) = accept_step(
        obj,
        pos,
        value,
        grad,
        &direction,
        Acceptance {
            control,
            accept,
            e_hist,
            atom_maxmove,
            manifold,
        },
    );
    Ok(Taken {
        x,
        f,
        g,
        alpha: if moved { direct_scale } else { 0.0 },
        moved,
        energy_noise: false,
        line_stop: None,
        line_failed: false,
        no_update: false,
        non_finite,
    })
}

impl Inner {
    fn from_method(method: &Method, dim: usize, istep: f64) -> Self {
        match method {
            Method::Lbfgs { memory } => {
                let mut solver = Lbfgs::with_capacity(*memory);
                solver.norm = GradNorm::Euclidean;
                Inner::Lbfgs(solver)
            }
            Method::Nlcg { conjugacy, restart } => Inner::Nlcg {
                conjugacy: conjugacy.clone(),
                restart: *restart,
                dir: Array1::zeros(dim),
                g_old: Array1::zeros(dim),
                z_old: Array1::zeros(dim),
                d_old: Array1::zeros(dim),
                initialized: false,
                z_epoch: 0,
                prev_alpha: 0.0,
                prev_gd: 0.0,
            },
            Method::Bfgs => Inner::Bfgs {
                h: Array2::<f64>::eye(dim),
                fresh: true,
            },
            Method::Sr1 => Inner::Sr1 {
                h: Array2::<f64>::eye(dim),
                fresh: true,
            },
            Method::Sr2 => Inner::Sr2 {
                b: Array2::<f64>::eye(dim),
                fresh: true,
            },
            Method::Adam { beta1, beta2, eps } => Inner::Adam {
                m: Array1::zeros(dim),
                v: Array1::zeros(dim),
                b1p: *beta1,
                b2p: *beta2,
                beta1: *beta1,
                beta2: *beta2,
                eps: *eps,
            },
            Method::Steepest => Inner::Steepest,
            Method::Pso {
                n_particles,
                inertia,
                c1,
                c2,
            } => Inner::Pso {
                n_particles: (*n_particles).max(1),
                inertia: *inertia,
                c1: *c1,
                c2: *c2,
                swarm: None,
            },
            Method::Newton { kind } => Inner::Newton { kind: *kind },
            Method::Fire { kind } => Inner::Fire(FireState::new(*kind, dim, istep)),
            // The overlay on Solver carries the real state. Inner stays a
            // variant the constraint stepper matches.
            Method::QuickMin
            | Method::Ode12r
            | Method::MdMin
            | Method::Diis { .. }
            | Method::Rcg { .. }
            | Method::GromacsSteep
            | Method::GpMin
            | Method::GromacsLbfgs => Inner::Steepest,
            Method::GromacsCg => Inner::Nlcg {
                conjugacy: Conjugacy::PolakRibiere,
                restart: Restart::Never,
                dir: Array1::zeros(dim),
                g_old: Array1::zeros(dim),
                z_old: Array1::zeros(dim),
                d_old: Array1::zeros(dim),
                initialized: false,
                z_epoch: 0,
                prev_alpha: 0.0,
                prev_gd: 0.0,
            },
            Method::Bb => Inner::Bb {
                prev_s: None,
                prev_y: None,
            },
            Method::Dogleg => Inner::Dogleg {
                radius: istep.max(RADIUS_START),
            },
            Method::NewtonCg => Inner::NewtonCg {
                radius: istep.max(RADIUS_START),
            },
            Method::NewtonPcg => Inner::NewtonPcg {
                radius: istep.max(RADIUS_START),
            },
        }
    }
}

impl Solver {
    /// Set the gradient tolerance of the session and its internal solver.
    pub fn with_gtol(mut self, gtol: f64) -> Self {
        self.set_gtol(gtol);
        self
    }

    /// Update the gradient tolerance of the session and its internal solver.
    pub fn set_gtol(&mut self, gtol: f64) {
        self.control.gtol = gtol;
        if let Inner::Lbfgs(solver) = &mut self.inner {
            solver.gtol = gtol;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_keeps_method_state_out_of_the_step_stack_frame() {
        assert!(
            std::mem::size_of::<Overlay>() <= 3 * std::mem::size_of::<usize>(),
            "overlay grew to {} bytes",
            std::mem::size_of::<Overlay>()
        );
    }

    use crate::fire::FireKind;
    use crate::oracle::Oracle;
    use crate::qn::bfgs_accepts_pair;
    use ndarray::{Array2, ArrayView1, array};

    /// A steep well under a tiny Euclidean cap: every FIRE step is
    /// clamped, and the velocity has to describe the clamped move.
    fn steep() -> Oracle<impl Fn(ArrayView1<f64>) -> (f64, Array1<f64>) + Send + Sync> {
        Oracle::unbounded(2, |x: ArrayView1<f64>| {
            (
                500.0 * x.iter().map(|v| v * v).sum::<f64>(),
                x.mapv(|v| 1000.0 * v),
            )
        })
    }

    fn fire_solver(kind: FireKind) -> Solver {
        Solver::new(
            Method::Fire { kind },
            Control {
                maxiter: 10,
                gtol: 1e-8,
                istep: 0.1,
                maxmove: Some(0.01),
                ftol_rel: None,
                noise_floor: None,
                error_on_unmet: false,
                backward_polish: false,
                etol: None,
                max_evals: None,
                require_convergence: false,
                cg_slope_opening: false,
                stop_norm: StopNorm::Two,
            },
            2,
        )
    }

    fn rcg_holds_direction(solver: &Solver) -> bool {
        match &solver.overlay {
            Overlay::Rcg(memory) => memory.holds_direction(),
            _ => panic!("not a Riemannian CG session"),
        }
    }

    fn rcg_memory(solver: &Solver) -> String {
        match &solver.overlay {
            Overlay::Rcg(memory) => format!("{memory:?}"),
            _ => panic!("not a Riemannian CG session"),
        }
    }

    /// `-ln(1 + x)` with a tight curvature constant. ASE's `step` sets
    /// `no_update` at `stpmax` and `BFGSLineSearch.update` then leaves
    /// the inverse Hessian alone. The pair still has positive curvature.
    fn log_barrier(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        let t = x[0];
        let mut g = Array1::zeros(x.len());
        g[0] = -1.0 / (1.0 + t);
        (-(1.0 + t).ln(), g)
    }

    #[test]
    fn an_ase_no_update_leaves_the_bfgs_hessian_unchanged() {
        let obj = Oracle::unbounded(3, log_barrier);
        let mut solver = Solver::new(
            Method::Bfgs,
            Control::default().with_istep(1.0).with_maxmove(None),
            3,
        );
        solver.set_accept(Accept::Energy);
        solver.set_atom_maxmove(10.0);
        solver.set_linesearch(LineSearch::wolfe(0.23, 0.1, 20));
        solver.set_ase_linesearch(5.0).unwrap();
        let mut x = array![0.0, 0.0, 0.0];
        solver.step(&obj, &mut x).unwrap();
        assert!(
            (x[0] - 5.0).abs() < 1e-8 && x[1] == 0.0 && x[2] == 0.0,
            "expected the stpmax trial, got {x}"
        );
        let s = array![x[0], 0.0, 0.0];
        let y = array![log_barrier(x.view()).1[0] - (-1.0), 0.0, 0.0];
        assert!(
            bfgs_accepts_pair(&s, &y),
            "the pair would not replace the identity"
        );
        let Inner::Bfgs { h, fresh } = &solver.inner else {
            unreachable!("BFGS session");
        };
        for i in 0..3 {
            for j in 0..3 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (h[(i, j)] - want).abs() < 1e-12,
                    "H[{i},{j}] = {}",
                    h[(i, j)]
                );
            }
        }
        assert!(*fresh);
    }

    fn ase_bfgs(maxmove: f64) -> Solver {
        let mut solver = Solver::new(
            Method::Bfgs,
            Control::default().with_istep(1.0).with_maxmove(None),
            3,
        );
        solver.set_accept(Accept::Energy);
        solver.set_atom_maxmove(maxmove);
        solver.set_linesearch(LineSearch::wolfe(0.23, 0.46, 20));
        solver.set_ase_linesearch(50.0).unwrap();
        solver
    }

    fn bfgs_matrix(solver: &Solver) -> (Array2<f64>, bool) {
        let Inner::Bfgs { h, fresh } = &solver.inner else {
            unreachable!("BFGS session");
        };
        (h.clone(), *fresh)
    }

    /// The first trial sits on ASE's minimum step, where the slope has
    /// flipped and grown. The curvature is positive, so a guard on `s·y`
    /// would accept the pair. ASE skips it because the absolute
    /// directional derivative did not fall.
    fn rising_slope(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        let mut g = Array1::zeros(x.len());
        if x[0] > 0.0 {
            g[0] = 2.0;
            (2.0 * x[0], g)
        } else {
            g[0] = -1.0;
            (-x[0], g)
        }
    }

    #[test]
    fn an_ase_step_with_a_rising_slope_leaves_the_bfgs_hessian_unchanged() {
        let obj = Oracle::unbounded(3, rising_slope);
        let mut solver = ase_bfgs(1e-8);
        let mut x = array![0.0, 0.0, 0.0];
        solver.step(&obj, &mut x).unwrap();
        assert!(
            (x[0] - 1e-8).abs() < 1e-14 && x[1] == 0.0 && x[2] == 0.0,
            "expected the minimum-step trial, got {x}"
        );
        let s = array![x[0], 0.0, 0.0];
        let y = array![2.0 - (-1.0), 0.0, 0.0];
        assert!(
            bfgs_accepts_pair(&s, &y),
            "the pair would not replace the identity"
        );
        let (h, fresh) = bfgs_matrix(&solver);
        for i in 0..3 {
            for j in 0..3 {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (h[(i, j)] - want).abs() < 1e-12,
                    "H[{i},{j}] = {}",
                    h[(i, j)]
                );
            }
        }
        assert!(fresh);
    }

    /// A convex step still replaces the identity. The slope fell and the
    /// curvature is positive, which is the pair ASE's update accepts.
    #[test]
    fn an_ase_descent_updates_the_bfgs_hessian() {
        let obj = Oracle::unbounded(3, |x: ArrayView1<f64>| {
            let d = x[0] - 1.0;
            let mut g = Array1::zeros(x.len());
            g[0] = 2.0 * d;
            (d * d, g)
        });
        let mut solver = ase_bfgs(0.2);
        let mut x = array![0.0, 0.0, 0.0];
        solver.step(&obj, &mut x).unwrap();
        assert!(x[0] > 0.0, "the step did not move, got {x}");
        let (h, fresh) = bfgs_matrix(&solver);
        assert!(!fresh, "the accepted pair left the initial Hessian");
        assert!(
            (h[(0, 0)] - 1.0).abs() > 1e-8,
            "H stayed the identity: {}",
            h[(0, 0)]
        );
    }

    /// A step refused at the energy noise floor keeps its start, and the
    /// memory the next step reads is the one held at that start.
    #[test]
    fn a_noise_floor_refusal_keeps_the_riemannian_cg_memory() {
        let quad = Oracle::unbounded(1, |x: ArrayView1<f64>| (0.5 * x[0] * x[0], array![x[0]]));
        let control = Control::default()
            .with_maxiter(20)
            .with_gtol(1e-8)
            .with_noise_floor(crate::NoiseFloor::new(0.0).with_eps_f(1.0));
        let mut solver = Solver::new(Method::rcg(), control, 1);
        let before = rcg_memory(&solver);
        let mut x = array![0.5];
        let report = solver.step(&quad, &mut x).unwrap();
        assert_eq!(report.status, Status::NoiseFloor);
        assert_eq!(x, array![0.5]);
        assert!(
            !rcg_holds_direction(&solver),
            "the direction was built at the refused point"
        );
        assert_eq!(rcg_memory(&solver), before);
    }

    #[test]
    fn a_level_set_retraction_clears_the_riemannian_cg_memory() {
        let bowl = Oracle::unbounded(2, |x: ArrayView1<f64>| (x.dot(&x), x.mapv(|v| 2.0 * v)));
        let mut free = Solver::new(Method::rcg(), Control::default(), 2);
        let mut x = array![0.6, 0.8];
        free.step(&bowl, &mut x).unwrap();
        assert!(
            rcg_holds_direction(&free),
            "a plain step keeps its direction"
        );

        // The capped step runs inward off the circle, and the level-set
        // retraction brings the point back.
        let control = Control {
            maxmove: Some(0.3),
            ..Control::default()
        };
        let mut tied = Solver::new(Method::rcg(), control, 2);
        tied.set_level_set(LevelSetConstraint::new(1.0)).unwrap();
        let mut y = array![0.6, 0.8];
        tied.step(&bowl, &mut y).unwrap();
        assert!((y.dot(&y) - 1.0).abs() < 1e-6, "off the level set: {y}");
        assert!(
            !rcg_holds_direction(&tied),
            "the direction was built at the point before the retraction"
        );
    }

    fn fire_state(solver: &Solver) -> &FireState {
        match &solver.inner {
            Inner::Fire(state) => state,
            _ => unreachable!("FIRE session"),
        }
    }

    fn fire_state_mut(solver: &mut Solver) -> &mut FireState {
        match &mut solver.inner {
            Inner::Fire(state) => state,
            _ => unreachable!("FIRE session"),
        }
    }

    #[cfg(feature = "capi")]
    #[test]
    fn deferred_precon_keeps_explicit_threads() {
        let mut solver = Solver::new(Method::Lbfgs { memory: 5 }, Control::default(), 3);
        solver.set_threads(4).expect("session threads");
        let state = crate::precon::ExpState::deferred(
            Neighbours {
                i: Vec::new(),
                j: Vec::new(),
                r: Vec::new(),
                anchor: Vec::new(),
            },
            ExpParams::default().with_threads(2),
        )
        .expect("deferred exp");

        solver.set_exp_deferred(state);

        match solver.precon.as_ref() {
            Some(Slot::Exp(state)) => assert_eq!(state.threads(), Some(2)),
            _ => panic!("deferred Exp state was not installed"),
        }
    }

    /// `f = |x|^2 / 2` whose oracle flips the sign of the gradient's
    /// first component when `flip` is set: an objective that changes
    /// between steps, like a min-mode effective gradient after `tau`
    /// moves.
    struct Flipping {
        flip: std::sync::atomic::AtomicBool,
        calls: std::sync::atomic::AtomicUsize,
        bounds: eindir_core::Bounds<f64>,
    }

    impl Objective<f64> for Flipping {
        fn dim(&self) -> usize {
            2
        }
        fn bounds(&self) -> &eindir_core::Bounds<f64> {
            &self.bounds
        }
        fn eval(&self, x: ArrayView1<f64>) -> f64 {
            self.value_and_gradient(x).0
        }
    }

    impl eindir_core::Gradient<f64> for Flipping {
        fn dim(&self) -> usize {
            2
        }
        fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
            self.value_and_gradient(x).1
        }
    }

    impl DifferentiableObjective<f64> for Flipping {
        fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
            use std::sync::atomic::Ordering;
            self.calls.fetch_add(1, Ordering::Relaxed);
            let mut g = x.to_owned();
            if self.flip.load(Ordering::Relaxed) {
                g[0] = -g[0];
            }
            (0.5 * x.dot(&x), g)
        }
    }

    #[test]
    fn forget_evaluation_re_evaluates_and_keeps_memory() {
        use std::sync::atomic::Ordering;
        let obj = Flipping {
            flip: false.into(),
            calls: 0.into(),
            bounds: eindir_core::Bounds::new(array![-1e6, -1e6], array![1e6, 1e6], 0.0),
        };
        for method in [
            Method::Lbfgs { memory: 5 },
            Method::Fire { kind: FireKind::V2 },
        ] {
            let mut solver = Solver::new(
                method.clone(),
                Control {
                    maxiter: 10,
                    gtol: 1e-12,
                    istep: 0.1,
                    maxmove: Some(0.05),
                    ftol_rel: None,
                    noise_floor: None,
                    error_on_unmet: false,
                    backward_polish: false,
                    etol: None,
                    max_evals: None,
                    require_convergence: false,
                    cg_slope_opening: false,
                    stop_norm: StopNorm::Two,
                },
                2,
            );
            solver.set_accept(Accept::Step);
            obj.flip.store(false, Ordering::Relaxed);
            let mut x = array![1.0, 0.5];
            solver.step(&obj, &mut x).unwrap();
            solver.step(&obj, &mut x).unwrap();
            let memory = |s: &Solver| match &s.inner {
                Inner::Lbfgs(l) => l.len() as f64,
                Inner::Fire(f) => l2(&f.vel),
                _ => unreachable!(),
            };
            let kept = memory(&solver);
            assert!(kept > 0.0, "{method:?} built no memory");
            // The oracle changes; the cached gradient at x is stale.
            obj.flip.store(true, Ordering::Relaxed);
            solver.forget_evaluation();
            assert_eq!(memory(&solver), kept, "{method:?} lost its memory");
            let before = obj.calls.load(Ordering::Relaxed);
            let start = x.clone();
            solver.step(&obj, &mut x).unwrap();
            // One call at the unchanged x (the re-evaluation) and one at
            // the step's trial under Accept::Step. FIRE 2.0 adds a call
            // when the half-step-back correction is nonzero, because that
            // correction is scored before the forward step.
            let want = if matches!(method, Method::Fire { kind: FireKind::V2 }) {
                3
            } else {
                2
            };
            assert_eq!(
                obj.calls.load(Ordering::Relaxed) - before,
                want,
                "{method:?}"
            );
            // Without forget_evaluation the cached point is reused.
            let before = obj.calls.load(Ordering::Relaxed);
            solver.step(&obj, &mut x).unwrap();
            assert_eq!(obj.calls.load(Ordering::Relaxed) - before, 1, "{method:?}");
            assert!(x != start);
        }
    }

    #[test]
    fn fire_v2_velocity_times_dt_is_the_clamped_move() {
        let obj = steep();
        let mut solver = fire_solver(FireKind::V2);
        solver.start_fire_trace();
        let mut x = array![1.0, 1.0];
        for _ in 0..5 {
            let before = x.clone();
            solver.step(&obj, &mut x).unwrap();
            let dx = &x - &before;
            let moved = l2(&dx);
            assert!((moved - 0.01).abs() <= 1e-12, "clamp did not bind: {moved}");
            // FIRE 2.0 adapts dt, then steps dx = vel * dt; nothing
            // touches vel after the step, so vel * dt is the move taken.
            let state = fire_state(&solver);
            for i in 0..2 {
                assert!(
                    (state.vel[i] * state.dt - dx[i]).abs() <= 1e-12,
                    "vel {} dt {} dx {}",
                    state.vel[i],
                    state.dt,
                    dx[i]
                );
            }
        }
        let trace = solver.take_fire_trace();
        assert_eq!(trace.len(), 5);
        assert_eq!(trace.last().unwrap().clipped_moves, 5);
    }

    #[test]
    fn fire_config_rejects_an_out_of_range_n_min() {
        let mut solver = fire_solver(FireKind::V1);
        let largest = isize::MAX as usize;
        solver
            .set_fire_config(FireConfig::default().with_n_min(largest))
            .unwrap();
        for n_min in [largest + 1, (-1_i64) as usize, usize::MAX] {
            let err = solver
                .set_fire_config(FireConfig::default().with_n_min(n_min))
                .unwrap_err();
            assert!(
                matches!(
                    err,
                    Error::InvalidControl {
                        what: "fire config n_min must not exceed the largest signed size",
                    }
                ),
                "{n_min}: {err}"
            );
        }
        assert_eq!(fire_state(&solver).n_min, largest);
    }

    #[test]
    fn fire_config_keeps_a_given_time_step_floor() {
        let short = FireConfig::ase()
            .with_dt(0.03125)
            .with_dt_max(10.0)
            .with_dt_min(0.02)
            .with_n_min(0)
            .with_alpha(0.25)
            .with_f_dec(0.5);
        let obj = Oracle::unbounded(2, |x: ArrayView1<f64>| (x.dot(&x), 2.0 * &x));
        let mut preset = fire_solver(FireKind::V2);
        preset.set_fire_preset(FirePreset::Guenole2020).unwrap();
        preset.set_fire_config(short).unwrap();
        // Half of the step would pass the floor, so the step stays.
        preset.step(&obj, &mut array![1.0, 0.5]).unwrap();
        assert_eq!(fire_state(&preset).dt, 0.03125);
        preset.set_fire_config(short.with_dt_min(None)).unwrap();
        preset.step(&obj, &mut array![1.0, 0.5]).unwrap();
        assert_eq!(fire_state(&preset).dt, 0.015625);

        let mut published = fire_solver(FireKind::V2);
        published.set_fire_variant(FireVariant::Guenole2020);
        published.set_fire_config(short).unwrap();
        assert_eq!(published.fire2.as_ref().unwrap().dt_min, 0.02);

        for bad in [f64::NAN, 0.0, -0.1, f64::INFINITY, 0.0625] {
            let err = preset
                .set_fire_config(short.with_dt_min(bad))
                .unwrap_err()
                .to_string();
            assert!(err.contains("dt_min"), "{bad}: {err}");
        }
    }

    #[test]
    fn fire_config_rejects_nan_zero_one_and_inf() {
        let mut solver = fire_solver(FireKind::V1);
        for bad in [f64::NAN, 0.0, -0.1, f64::INFINITY, f64::NEG_INFINITY] {
            let err = solver
                .set_fire_config(FireConfig::default().with_dt(bad))
                .unwrap_err();
            assert!(
                matches!(
                    err,
                    Error::InvalidControl {
                        what: "fire config dt must be finite and positive",
                    }
                ),
                "{bad}: {err}"
            );
            let err = solver
                .set_fire_config(FireConfig::default().with_dt_max(bad))
                .unwrap_err();
            assert!(
                matches!(
                    err,
                    Error::InvalidControl {
                        what: "fire config dt_max must be finite and positive",
                    }
                ),
                "{bad}: {err}"
            );
        }
        let bad = [f64::NAN, 0.0, 1.0, f64::INFINITY, f64::NEG_INFINITY];
        for value in bad {
            let err = solver
                .set_fire_config(FireConfig::default().with_f_dec(value))
                .unwrap_err();
            assert!(
                matches!(
                    err,
                    Error::InvalidControl {
                        what: "fire config f_dec must be finite and in (0, 1)",
                    }
                ),
                "{value}: {err}"
            );
            let err = solver
                .set_fire_config(FireConfig::default().with_f_alpha(value))
                .unwrap_err();
            assert!(
                matches!(
                    err,
                    Error::InvalidControl {
                        what: "fire config f_alpha must be finite and in (0, 1)",
                    }
                ),
                "{value}: {err}"
            );
        }
        for value in [f64::NAN, -0.1, 1.0, f64::INFINITY, f64::NEG_INFINITY] {
            let err = solver
                .set_fire_config(FireConfig::default().with_alpha(value))
                .unwrap_err();
            assert!(
                matches!(
                    err,
                    Error::InvalidControl {
                        what: "fire config alpha must be finite and in [0, 1)",
                    }
                ),
                "{value}: {err}"
            );
        }
        solver
            .set_fire_config(FireConfig::default().with_alpha(0.0))
            .unwrap();
        assert_eq!(fire_state(&solver).alpha, 0.0);
        assert_eq!(fire_state(&solver).alpha_start, 0.0);
        let err = solver
            .set_fire_config(FireConfig::default().with_dt(2.0).with_dt_max(1.0))
            .unwrap_err();
        assert!(
            matches!(
                err,
                Error::InvalidControl {
                    what: "fire config dt must not exceed dt_max",
                }
            ),
            "{err}"
        );
        solver.set_fire_config(FireConfig::default()).unwrap();
        assert_eq!(fire_state(&solver).f_dec, 0.5);
        assert_eq!(fire_state(&solver).alpha, 0.1);
        assert_eq!(fire_state(&solver).f_alpha, 0.99);
    }

    /// LAMMPS `min_modify` fire defaults, with `alpha0` 0. The session
    /// starts, steps, and the mixing weight stays at that zero.
    #[test]
    fn lammps_alpha0_zero_session_starts_and_steps() {
        let obj = Oracle::unbounded(2, |x: ArrayView1<f64>| (0.5 * x.dot(&x), x.to_owned()));
        let config = FireConfig::ase()
            .with_dt(0.1)
            .with_dt_max(1.0)
            .with_n_min(20)
            .with_f_inc(1.1)
            .with_f_dec(0.5)
            .with_alpha(0.0)
            .with_f_alpha(0.99);
        for kind in [FireKind::V1, FireKind::V2] {
            let mut solver = Solver::new(
                Method::Fire { kind },
                Control::default().with_istep(0.1).with_gtol(1e-12),
                2,
            );
            if kind == FireKind::V2 {
                solver.set_fire_preset(FirePreset::Guenole2020).unwrap();
            }
            solver.set_fire_config(config).unwrap();
            assert_eq!(fire_state(&solver).alpha, 0.0);
            assert_eq!(fire_state(&solver).alpha_start, 0.0);
            let mut x = array![1.0, -0.5];
            let start = x.clone();
            for _ in 0..4 {
                solver.step(&obj, &mut x).unwrap();
                assert!(x.iter().all(|v| v.is_finite()), "{kind:?} {x:?}");
                assert_eq!(fire_state(&solver).alpha, 0.0, "{kind:?}");
                assert_eq!(fire_state(&solver).alpha_start, 0.0, "{kind:?}");
            }
            assert_ne!(x, start, "{kind:?} did not move");
        }
    }

    #[test]
    fn a_stepped_session_keeps_the_floor_when_table_1_is_restated() {
        let table_1 = |dt: f64, cap: f64| {
            FireConfig::ase()
                .with_dt(dt)
                .with_dt_max(cap)
                .with_n_min(20)
                .with_alpha(0.25)
        };
        let obj = Oracle::unbounded(2, |x: ArrayView1<f64>| (x.dot(&x), 2.0 * &x));
        // A host that shortens the step after a retreat: forget, the
        // opening step, the preset, then the short step.
        let retreat = |solver: &mut Solver, opening: f64, config: FireConfig| {
            solver.forget();
            solver
                .set_fire_config(FireConfig::ase().with_dt(opening).with_dt_max(1.0e3))
                .unwrap();
            solver.set_fire_preset(FirePreset::Guenole2020).unwrap();
            solver.set_fire_config(config).unwrap();
        };
        for opening in [0.2, 0.1, 1.0 / 3.0] {
            let cap = 10.0 * opening;
            let mut solver = fire_solver(FireKind::V2);
            // Before the first step every config sets a start step.
            retreat(&mut solver, opening, table_1(0.05, cap));
            assert_eq!(fire_state(&solver).dt_min(), 0.02 * 0.05);

            solver.step(&obj, &mut array![1.0, 0.5]).unwrap();
            for short in [0.05, 0.025] {
                retreat(&mut solver, opening, table_1(short, cap));
                assert_eq!(fire_state(&solver).dt, short);
                assert_eq!(fire_state(&solver).dt_min(), 0.02 * opening);
            }
            // Another cap, another coefficient or a longer step is a new
            // start step.
            for config in [
                table_1(0.05, 9.0 * opening),
                table_1(0.05, cap).with_n_min(5),
                table_1(0.05, cap).with_alpha(0.1),
                table_1(1.5 * opening, cap),
            ] {
                retreat(&mut solver, opening, config);
                assert_eq!(fire_state(&solver).dt_min(), 0.02 * config.dt);
            }
        }

        let mut published = fire_solver(FireKind::V2);
        published.set_fire_variant(FireVariant::Guenole2020);
        let floor = |solver: &Solver| solver.fire2.as_ref().unwrap().dt_min;
        published.step(&obj, &mut array![1.0, 0.5]).unwrap();
        published.set_fire_config(table_1(0.05, 1.0)).unwrap();
        assert_eq!(floor(&published), 0.02 * 0.1);
        published.set_fire_config(table_1(0.05, 2.0)).unwrap();
        assert_eq!(floor(&published), 0.02 * 0.05);
    }

    #[test]
    fn a_refused_first_step_leaves_the_floor_to_the_next_config() {
        let restated = FireConfig::ase()
            .with_dt(0.05)
            .with_dt_max(1.0)
            .with_n_min(20)
            .with_alpha(0.25);
        // Only the start has a value, so the first trial is refused.
        let hole = Oracle::unbounded(2, |x: ArrayView1<f64>| {
            if x[0] == 1.0 {
                (x.dot(&x), 2.0 * &x)
            } else {
                (f64::NAN, 2.0 * &x)
            }
        });
        let obj = Oracle::unbounded(2, |x: ArrayView1<f64>| (x.dot(&x), 2.0 * &x));
        let install: [fn(&mut Solver); 2] = [
            |s| s.set_fire_preset(FirePreset::Guenole2020).unwrap(),
            |s| s.set_fire_variant(FireVariant::Guenole2020),
        ];
        for install in install {
            let mut solver = fire_solver(FireKind::V2);
            install(&mut solver);
            solver.step(&hole, &mut array![1.0, 0.5]).unwrap_err();
            solver.set_fire_config(restated).unwrap();
            assert_eq!(fire_state(&solver).dt_min(), 0.02 * 0.05);

            let mut solver = fire_solver(FireKind::V2);
            install(&mut solver);
            solver.step(&obj, &mut array![1.0, 0.5]).unwrap();
            solver.step(&hole, &mut array![1.0, 0.5]).unwrap_err();
            solver.set_fire_config(restated).unwrap();
            assert_eq!(fire_state(&solver).dt_min(), 0.02 * 0.1);
        }
    }

    #[test]
    fn guenole_config_after_the_preset_uses_the_new_time_step_floor() {
        let dt = 0.03125;
        let config = FireConfig::ase()
            .with_dt(dt)
            .with_dt_max(1.0)
            .with_n_min(0)
            .with_alpha(0.25)
            .with_f_dec(0.5);
        let obj = Oracle::unbounded(1, |x: ArrayView1<f64>| (x[0] * x[0], array![2.0 * x[0]]));

        let mut preset = Solver::new(
            Method::Fire { kind: FireKind::V2 },
            Control::default().with_istep(1.0).with_gtol(0.0),
            1,
        );
        preset.set_fire_preset(FirePreset::Guenole2020).unwrap();
        preset.set_fire_config(config).unwrap();
        assert_eq!(fire_state(&preset).dt_max, 1.0);
        assert!(preset.fire2.is_none());
        let mut x = array![1.0];
        preset.step(&obj, &mut x).unwrap();
        assert_eq!(fire_state(&preset).dt, dt * 0.5);
        preset.forget();
        fire_state_mut(&mut preset).dt = 1.5 * (0.02 * dt);
        let held_preset = fire_state(&preset).dt;
        preset.step(&obj, &mut x).unwrap();
        assert_eq!(fire_state(&preset).dt, held_preset);

        let mut published = Solver::new(
            Method::Fire { kind: FireKind::V2 },
            Control::default().with_istep(1.0).with_gtol(0.0),
            1,
        );
        published.set_fire_variant(FireVariant::Guenole2020);
        assert_eq!(published.fire2.as_ref().unwrap().dt_min, 0.02);
        published.set_fire_config(config).unwrap();
        assert_eq!(published.fire2.as_ref().unwrap().dt_min, 0.02 * dt);
        assert_eq!(fire_state(&published).dt_max, 1.0);
        {
            let ext = published.fire2.as_mut().unwrap();
            ext.steps = ext.n_delay;
        }
        fire_state_mut(&mut published).vel = array![1.0];
        let mut y = array![1.0];
        published.step(&obj, &mut y).unwrap();
        assert_eq!(fire_state(&published).dt, dt * 0.5);
        published.forget();
        assert_eq!(published.fire2.as_ref().unwrap().dt_min, 0.02 * dt);
        {
            let ext = published.fire2.as_mut().unwrap();
            ext.steps = ext.n_delay;
        }
        fire_state_mut(&mut published).dt = 1.5 * (0.02 * dt);
        let held_published = fire_state(&published).dt;
        fire_state_mut(&mut published).vel = array![1.0];
        published.step(&obj, &mut y).unwrap();
        assert_eq!(fire_state(&published).dt, held_published);
    }

    #[test]
    fn fire_v2_stall_restores_dt_max() {
        let obj = steep();
        let mut solver = fire_solver(FireKind::V2);
        solver.set_fire_variant(FireVariant::Guenole2020);
        solver
            .set_fire_config(FireConfig::ase().with_dt_max(4.0).with_n_min(0))
            .unwrap();
        solver.set_fire_cap_two_step_overshoot(true).unwrap();
        solver.set_fire_vdfmax(1);
        if let Some(ext) = &mut solver.fire2 {
            ext.steps = ext.n_delay;
        }
        let mut x = array![1.0, 1.0];
        {
            let state = fire_state_mut(&mut solver);
            state.n_pos = 1;
            state.vel = array![1.0, 1.0];
        }
        solver.step(&obj, &mut x).unwrap();
        {
            let state = fire_state_mut(&mut solver);
            state.n_pos = 1;
            state.vel = array![1.0, 1.0];
        }
        let err = solver.step(&obj, &mut x).unwrap_err();
        assert!(matches!(err, Error::FireStalled { .. }));
        assert_eq!(fire_state(&solver).dt_max, 0.1);
        assert_eq!(fire_state(&solver).n_pos, 1);
    }

    #[test]
    fn fire_variant_preset_and_reset_keep_the_pre_kick_flag() {
        let mut solver = fire_solver(FireKind::V2);
        assert!(!fire_state(&solver).mix_pre_kick());
        solver.set_fire_mix_pre_kick(true).unwrap();
        solver.set_fire_preset(FirePreset::Guenole2020).unwrap();
        assert!(fire_state(&solver).mix_pre_kick());
        solver.set_fire_variant(FireVariant::Guenole2020);
        assert!(fire_state(&solver).mix_pre_kick());
        solver.set_fire_variant(FireVariant::Rgmin);
        assert!(fire_state(&solver).mix_pre_kick());
        solver.forget();
        assert!(fire_state(&solver).mix_pre_kick());
    }

    #[test]
    fn fire_nan_trial_or_input_is_refused_without_recording_a_clip() {
        let obj = steep();
        let mut solver = fire_solver(FireKind::V2);
        solver.start_fire_trace();
        if let Inner::Fire(state) = &mut solver.inner {
            state.vel = array![f64::NAN, 0.2];
        }
        let mut x = array![0.5, 0.5];
        let err = solver.step(&obj, &mut x).unwrap_err();
        assert!(matches!(err, Error::Oracle { .. }), "{err:?}");
        assert_eq!(x, array![0.5, 0.5]);
        assert!(solver.take_fire_trace().is_empty());

        solver.start_fire_trace();
        let mut nan_start = array![f64::NAN, 0.5];
        let err = solver.step(&obj, &mut nan_start).unwrap_err();
        assert!(matches!(err, Error::Oracle { .. }), "{err:?}");
        assert!(nan_start[0].is_nan());
        assert!(solver.take_fire_trace().is_empty());
    }

    #[test]
    fn fire_v1_velocity_is_bounded_by_the_clamped_move() {
        let obj = steep();
        let mut solver = fire_solver(FireKind::V1);
        let mut x = array![1.0, 1.0];
        for _ in 0..5 {
            let dt = fire_state(&solver).dt;
            let before = x.clone();
            solver.step(&obj, &mut x).unwrap();
            let moved = l2(&(&x - &before));
            assert!((moved - 0.01).abs() <= 1e-12, "clamp did not bind: {moved}");
            // FIRE 1.0 steps dx = vel * dt, then mixes: the mix keeps
            // |vel| at most what it was, and a reset zeroes it. Either way
            // |vel| cannot exceed the clamped move over the dt used.
            let vnorm = l2(&fire_state(&solver).vel);
            assert!(
                vnorm <= moved / dt + 1e-12,
                "vel {vnorm} exceeds {} for a move of {moved} over dt {dt}",
                moved / dt
            );
        }
    }

    /// `f = sum_i k_i x_i^2 / 2` with stiffnesses spread over two decades:
    /// strong-Wolfe Polak-Ribiere factors stay inside `(0, 5]` for the
    /// first steps, so every zero factor below is a periodic restart.
    fn spread_bowl() -> Oracle<impl Fn(ArrayView1<f64>) -> (f64, Array1<f64>) + Send + Sync> {
        Oracle::unbounded(12, |x: ArrayView1<f64>| {
            let k = Array1::from_iter((0..12).map(|i| 1.0 + 9.0 * i as f64));
            let g = &k * &x;
            (0.5 * g.dot(&x), g)
        })
    }

    fn gromacs_cg_solver(nstcgsteep: u32) -> Solver {
        let control = Control::default()
            .with_istep(0.01)
            .with_gtol(1e-14)
            .with_maxiter(100)
            .with_maxmove(None);
        let mut solver = Solver::new(Method::GromacsCg, control, 12);
        solver
            .set_gromacs_cg_config(GromacsCgConfig::default().with_nstcgsteep(nstcgsteep))
            .unwrap();
        solver
    }

    fn gromacs_cg_state(solver: &Solver) -> GromacsCg {
        match &solver.overlay {
            Overlay::GromacsCg(state) => **state,
            _ => unreachable!("GROMACS cg session"),
        }
    }

    /// Whether the direction prepared by each of `steps` iterations is a
    /// steepest-descent direction.
    fn gromacs_cg_restarts(solver: &mut Solver, x: &mut Array1<f64>, steps: usize) -> Vec<bool> {
        let obj = spread_bowl();
        (0..steps)
            .map(|_| {
                let report = solver.step(&obj, x).unwrap();
                assert_eq!(report.status, Status::Iterating);
                gromacs_cg_state(solver).is_steepest_direction()
            })
            .collect()
    }

    // GROMACS `do_cg` (`minimize.cpp` lines 1497 and 1866-1887) runs
    // `for (step = 0; ...; step++)` and, after iteration `step` moves, sets
    // `beta = 0` when `nstcg && (step % nstcg) == 0`. The direction built
    // after iteration `k` is therefore steepest descent exactly when
    // `k % nstcgsteep == 0`, starting with `k = 0`.
    #[test]
    fn gromacs_cg_nstcgsteep_two_restarts_after_even_iterations() {
        let mut solver = gromacs_cg_solver(2);
        let mut x = Array1::ones(12);
        let restarts = gromacs_cg_restarts(&mut solver, &mut x, 8);
        assert_eq!(
            restarts,
            [true, false, true, false, true, false, true, false]
        );
        assert_eq!(solver.nlcg_descent_fallbacks(), 0);
        assert_eq!(gromacs_cg_state(&solver).step(), 8);
    }

    #[test]
    fn gromacs_cg_nstcgsteep_three_restarts_after_every_third_iteration() {
        let mut solver = gromacs_cg_solver(3);
        let mut x = Array1::ones(12);
        let restarts = gromacs_cg_restarts(&mut solver, &mut x, 8);
        assert_eq!(
            restarts,
            [true, false, false, true, false, false, true, false]
        );
        assert_eq!(solver.nlcg_descent_fallbacks(), 0);
    }

    #[test]
    fn gromacs_cg_nstcgsteep_zero_never_restarts_periodically() {
        let mut solver = gromacs_cg_solver(0);
        let mut x = Array1::ones(12);
        let restarts = gromacs_cg_restarts(&mut solver, &mut x, 8);
        assert_eq!(restarts, [false; 8]);
        assert_eq!(solver.nlcg_descent_fallbacks(), 0);
    }

    #[test]
    fn gromacs_cg_forget_resets_the_restart_cadence() {
        let mut solver = gromacs_cg_solver(3);
        let mut x = Array1::ones(12);
        assert_eq!(gromacs_cg_restarts(&mut solver, &mut x, 2), [true, false]);
        assert_eq!(gromacs_cg_state(&solver).step(), 2);
        solver.forget();
        assert_eq!(gromacs_cg_state(&solver).step(), 0);
        // Without the reset, the iteration after `forget` would be index 2
        // and would keep its Polak-Ribiere factor.
        assert_eq!(
            gromacs_cg_restarts(&mut solver, &mut x, 4),
            [true, false, false, true]
        );
    }

    #[test]
    fn gromacs_cg_accept_step_keeps_gradient_and_direction_on_same_scale() {
        let quad = Oracle::unbounded(3, |x: ArrayView1<f64>| {
            let energy = 0.5 * (x[0] * x[0] + 400.0 * x[1] * x[1]);
            let grad = array![x[0], 400.0 * x[1], 0.0];
            (energy, grad)
        });
        let istep = 0.01;
        let control = Control::default()
            .with_istep(istep)
            .with_gtol(1e-14)
            .with_maxiter(10)
            .with_maxmove(None);
        let mut solver = Solver::new(Method::GromacsCg, control, 3);
        solver
            .set_gromacs_cg_config(GromacsCgConfig::default().with_nstcgsteep(0))
            .unwrap();
        solver.set_accept(Accept::Step);

        let mut x = array![1.0, 0.005, 0.0];
        let g0 = array![1.0, 2.0, 0.0];
        let d0 = -&g0;

        let r1 = solver.step(&quad, &mut x).unwrap();
        assert_eq!(r1.status, Status::Iterating);
        let (u0, _) = crate::gromacs::unit_direction_stable(d0.view());
        let expected_x1 = array![1.0, 0.005, 0.0] + istep * &u0;
        for (got, want) in x.iter().zip(expected_x1.iter()) {
            assert!((got - want).abs() < 1e-12, "x1 mismatch: {got} vs {want}");
        }

        let g1 = array![expected_x1[0], 400.0 * expected_x1[1], 0.0];
        let beta = g1.dot(&(&g1 - &g0)) / g0.dot(&g0);
        assert!(beta > 0.5 && beta < crate::gromacs::GROMACS_CG_BETA_CAP);
        let expected_d1 = -&g1 + beta * &d0;
        let stored_dir = match &solver.inner {
            Inner::Nlcg { dir, .. } => dir.clone(),
            _ => unreachable!("GROMACS cg uses Inner::Nlcg"),
        };
        for (got, want) in stored_dir.iter().zip(expected_d1.iter()) {
            assert!(
                (got - want).abs() < 1e-12,
                "stored dir mismatch: {stored_dir:?} vs {expected_d1:?}"
            );
        }

        let r2 = solver.step(&quad, &mut x).unwrap();
        assert_eq!(r2.status, Status::Iterating);
        let (u1, _) = crate::gromacs::unit_direction_stable(expected_d1.view());
        let expected_x2 = &expected_x1 + &(istep * &u1);
        for (got, want) in x.iter().zip(expected_x2.iter()) {
            assert!((got - want).abs() < 1e-12, "x2 mismatch: {got} vs {want}");
        }
    }

    /// `f = (x^2 + 4 y^2) / 2` from `(1, 0.5, 0)` with `istep = 0.2`.
    /// The stored direction after each accepted step is GROMACS
    /// `dir = -g + beta d`, and the next `Accept::Step` move is `istep`
    /// times that unit vector. `beta` stays inside the cap, so a factor
    /// of `istep` on `-g` alone would miss both later directions.
    #[test]
    fn gromacs_cg_accept_step_stores_unscaled_directions_through_step_three() {
        let quad = Oracle::unbounded(3, |x: ArrayView1<f64>| {
            let energy = 0.5 * (x[0] * x[0] + 4.0 * x[1] * x[1]);
            let grad = array![x[0], 4.0 * x[1], 0.0];
            (energy, grad)
        });
        let istep = 0.2;
        let control = Control::default()
            .with_istep(istep)
            .with_gtol(1e-14)
            .with_maxiter(10)
            .with_maxmove(None);
        let mut solver = Solver::new(Method::GromacsCg, control, 3);
        solver
            .set_gromacs_cg_config(GromacsCgConfig::default().with_nstcgsteep(0))
            .unwrap();
        solver.set_accept(Accept::Step);

        let mut x = array![1.0, 0.5, 0.0];
        let g0 = array![1.0, 2.0, 0.0];
        let d0 = -&g0;
        let (u0, _) = crate::gromacs::unit_direction_stable(d0.view());
        let report = solver.step(&quad, &mut x).unwrap();
        assert_eq!(report.status, Status::Iterating);
        let x1 = array![1.0, 0.5, 0.0] + istep * &u0;
        for (got, want) in x.iter().zip(x1.iter()) {
            assert!((got - want).abs() < 1e-12, "x1 mismatch: {got} vs {want}");
        }

        let g1 = array![x1[0], 4.0 * x1[1], 0.0];
        let beta1 = g1.dot(&(&g1 - &g0)) / g0.dot(&g0);
        assert!(beta1.abs() > 1e-3 && beta1.abs() <= crate::gromacs::GROMACS_CG_BETA_CAP);
        let d1 = -&g1 + beta1 * &d0;
        let stored = match &solver.inner {
            Inner::Nlcg { dir, .. } => dir.clone(),
            _ => unreachable!("GROMACS cg uses Inner::Nlcg"),
        };
        for (got, want) in stored.iter().zip(d1.iter()) {
            assert!(
                (got - want).abs() < 1e-12,
                "d1 mismatch: {stored:?} vs {d1:?}"
            );
        }

        let (u1, _) = crate::gromacs::unit_direction_stable(d1.view());
        let report = solver.step(&quad, &mut x).unwrap();
        assert_eq!(report.status, Status::Iterating);
        let x2 = &x1 + &(istep * &u1);
        for (got, want) in x.iter().zip(x2.iter()) {
            assert!((got - want).abs() < 1e-12, "x2 mismatch: {got} vs {want}");
        }

        let g2 = array![x2[0], 4.0 * x2[1], 0.0];
        let beta2 = g2.dot(&(&g2 - &g1)) / g1.dot(&g1);
        assert!(beta2.abs() > 1e-3 && beta2.abs() <= crate::gromacs::GROMACS_CG_BETA_CAP);
        let d2 = -&g2 + beta2 * &d1;
        let stored = match &solver.inner {
            Inner::Nlcg { dir, .. } => dir.clone(),
            _ => unreachable!("GROMACS cg uses Inner::Nlcg"),
        };
        for (got, want) in stored.iter().zip(d2.iter()) {
            assert!(
                (got - want).abs() < 1e-12,
                "d2 mismatch: {stored:?} vs {d2:?}"
            );
        }

        let (u2, _) = crate::gromacs::unit_direction_stable(d2.view());
        let x3 = &x2 + &(istep * &u2);
        let report = solver.step(&quad, &mut x).unwrap();
        assert_eq!(report.status, Status::Iterating);
        for (got, want) in x.iter().zip(x3.iter()) {
            assert!((got - want).abs() < 1e-12, "x3 mismatch: {got} vs {want}");
        }
        assert_eq!(solver.nlcg_descent_fallbacks(), 0);
    }

    #[test]
    fn gromacs_cg_set_objective_roundoff_preserves_downhill_rise_tolerance() {
        let mut solver = gromacs_cg_solver(0);
        let e0 = 100.0;
        let accepted_rise = 0.25 * f64::EPSILON.sqrt() * e0;
        let rejected_rise = 1.5 * f64::EPSILON.sqrt() * e0;

        assert!(
            solver
                .search_options()
                .accepts_downhill_rise(e0 + accepted_rise, e0, -0.5)
        );
        assert!(solver.set_objective_roundoff(1e-12));
        assert_eq!(solver.search_options().objective_window(), 1e-12);
        assert!(
            solver
                .search_options()
                .accepts_downhill_rise(e0 + accepted_rise, e0, -0.5)
        );

        assert!(solver.set_objective_roundoff(0.0));
        assert_eq!(solver.search_options().objective_window(), 0.0);
        assert!(!solver.set_objective_roundoff(-1.0));
        assert!(!solver.set_objective_roundoff(f64::NAN));
        assert_eq!(solver.search_options().objective_window(), 0.0);
        assert!(
            solver
                .search_options()
                .accepts_downhill_rise(e0 + accepted_rise, e0, -0.5)
        );
        assert!(
            !solver
                .search_options()
                .accepts_downhill_rise(e0 + rejected_rise, e0, -0.5)
        );
        assert!(
            !solver
                .search_options()
                .accepts_downhill_rise(e0 + accepted_rise, e0, 0.5)
        );
    }
}

#[cfg(test)]
mod gromacs_lbfgs_pair_tests {
    use super::*;
    use eindir_core::{Bounds, Gradient};
    use ndarray::{ArrayView1, array};

    /// `0.5 |x - (-2, 0, 0)|^2` with `x0 >= 1.5`.
    struct ClippedBowl {
        bounds: Bounds<f64>,
    }

    impl ClippedBowl {
        fn new() -> Self {
            Self {
                bounds: Bounds::new(array![1.5, -10.0, -10.0], array![10.0, 10.0, 10.0], 0.0),
            }
        }

        fn gradient(x: ArrayView1<f64>) -> Array1<f64> {
            array![x[0] + 2.0, x[1], x[2]]
        }
    }

    impl Objective<f64> for ClippedBowl {
        fn dim(&self) -> usize {
            3
        }

        fn bounds(&self) -> &Bounds<f64> {
            &self.bounds
        }

        fn eval(&self, x: ArrayView1<f64>) -> f64 {
            let g = Self::gradient(x);
            0.5 * g.dot(&g)
        }
    }

    impl Gradient<f64> for ClippedBowl {
        fn dim(&self) -> usize {
            3
        }

        fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
            Self::gradient(x)
        }
    }

    impl DifferentiableObjective<f64> for ClippedBowl {
        fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
            let g = Self::gradient(x);
            (0.5 * g.dot(&g), g)
        }
    }

    #[test]
    fn the_stored_pair_is_the_clipped_move_not_the_line_step() {
        let objective = ClippedBowl::new();
        let control = Control::default()
            .with_istep(10.0)
            .with_gtol(0.0)
            .with_maxiter(10)
            .with_maxmove(None);
        let mut solver = Solver::new(Method::GromacsLbfgs, control, 3);
        let start = array![2.0, 0.0, 0.0];
        let mut x = start.clone();
        // The opening line step 1 / |F| = 1/4 along F = (-4, 0, 0) reaches
        // x0 = 1, which the bound clips back to 1.5.
        let report = solver.step(&objective, &mut x).unwrap();
        assert_eq!(report.status, Status::Iterating);
        assert_eq!(x, array![1.5, 0.0, 0.0]);
        let Overlay::GromacsLbfgs(state) = &solver.overlay else {
            panic!("GROMACS L-BFGS overlay");
        };
        assert_eq!(state.newest_displacement().unwrap().to_owned(), &x - &start);
    }
}

#[cfg(test)]
mod retained_neb_guard_tests {
    use super::*;
    use eindir_core::{Bounds, Gradient};
    use ndarray::{ArrayView1, array};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Scripted {
        grads: Vec<Array1<f64>>,
        n: AtomicUsize,
    }

    impl Objective<f64> for Scripted {
        fn dim(&self) -> usize {
            3
        }
        fn bounds(&self) -> &Bounds<f64> {
            use std::sync::OnceLock;
            static B: OnceLock<Bounds<f64>> = OnceLock::new();
            B.get_or_init(|| {
                Bounds::new(array![-10.0, -10.0, -10.0], array![10.0, 10.0, 10.0], 0.0)
            })
        }
        fn eval(&self, _x: ArrayView1<f64>) -> f64 {
            0.0
        }
    }

    impl Gradient<f64> for Scripted {
        fn dim(&self) -> usize {
            3
        }
        fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
            self.value_and_gradient(x).1
        }
    }

    impl DifferentiableObjective<f64> for Scripted {
        fn value_and_gradient(&self, _x: ArrayView1<f64>) -> (f64, Array1<f64>) {
            let i = self.n.load(Ordering::Relaxed).min(self.grads.len() - 1);
            let g = self.grads[i].clone();
            self.n.fetch_add(1, Ordering::Relaxed);
            (0.0, g)
        }
    }

    #[test]
    fn refused_step_keeps_the_previous_lbfgs_pair() {
        let obj = Scripted {
            grads: vec![
                array![-1.0, 0.0, 0.0],
                array![-0.5, 0.0, 0.0],
                array![-1.0, 0.0, 0.0],
            ],
            n: AtomicUsize::new(0),
        };
        let mut x = array![0.0, 0.0, 0.0];
        let mut solver = Solver::new(
            Method::lbfgs(),
            Control {
                maxiter: 2,
                gtol: 0.0,
                istep: 1.0,
                maxmove: None,
                ftol_rel: None,
                noise_floor: None,
                error_on_unmet: false,
                backward_polish: false,
                etol: None,
                max_evals: None,
                require_convergence: false,
                cg_slope_opening: false,
                stop_norm: StopNorm::Two,
            },
            3,
        );
        solver.set_lbfgs_step(LbfgsStep::Wolfe).unwrap();
        solver.set_accept(Accept::Step);
        solver.set_atom_maxmove(0.2);
        solver.step(&obj, &mut x).unwrap();
        solver.step(&obj, &mut x).unwrap();
        let pairs = match &solver.inner {
            Inner::Lbfgs(lbfgs) => lbfgs.len(),
            _ => panic!("expected L-BFGS"),
        };
        assert_eq!(pairs, 1);
        assert!((x[0] - 0.4).abs() < 1e-12, "x0 {}", x[0]);
    }

    fn guard_script() -> Scripted {
        Scripted {
            grads: vec![
                array![-100.0, 0.0, 0.0],
                array![-99.0, 1.0, 0.0],
                array![-98.0, 1.0, 0.0],
            ],
            n: AtomicUsize::new(0),
        }
    }

    fn guard_solver(guards: bool) -> Solver {
        let mut solver = Solver::new(
            Method::lbfgs(),
            Control {
                maxiter: 2,
                gtol: 0.0,
                istep: 1.0,
                maxmove: None,
                ftol_rel: None,
                noise_floor: None,
                error_on_unmet: false,
                backward_polish: false,
                etol: None,
                max_evals: None,
                require_convergence: false,
                cg_slope_opening: false,
                stop_norm: StopNorm::Two,
            },
            3,
        );
        solver.set_lbfgs_step(LbfgsStep::Wolfe).unwrap();
        solver.set_accept(Accept::Step);
        solver.set_atom_maxmove(0.2);
        solver.set_lbfgs_neb_guards(guards);
        solver
    }

    #[test]
    fn distance_reset_second_step_follows_h0_times_the_force() {
        let obj = guard_script();
        let mut x = array![0.0, 0.0, 0.0];
        let mut solver = guard_solver(true);
        solver.step(&obj, &mut x).unwrap();
        solver.step(&obj, &mut x).unwrap();
        assert!((x[0] - 0.39998979774019283).abs() < 1e-9, "x0 {}", x[0]);
        assert!((x[1] - (-0.002020098967072655)).abs() < 1e-9, "x1 {}", x[1]);
        assert!(x[2].abs() < 1e-12, "x2 {}", x[2]);
        let pairs = match &solver.inner {
            Inner::Lbfgs(lbfgs) => lbfgs.len(),
            _ => panic!("expected L-BFGS"),
        };
        assert_eq!(pairs, 1);
    }

    #[test]
    fn without_the_guard_the_two_loop_step_is_kept() {
        let obj = guard_script();
        let mut x = array![0.0, 0.0, 0.0];
        let mut solver = guard_solver(false);
        solver.step(&obj, &mut x).unwrap();
        solver.step(&obj, &mut x).unwrap();
        assert!((x[0] - 0.3896090211663347).abs() < 1e-8, "x0 {}", x[0]);
        assert!((x[1] - (-0.06362718831085057)).abs() < 1e-8, "x1 {}", x[1]);
    }

    /// Ill-conditioned diagonal quadratic. `P` is the Hessian, so
    /// `P^{-1} g` is the Newton step and CG finishes in at most `n` steps.
    #[test]
    fn preconditioned_cg_on_a_diagonal_quadratic_finishes_within_n_steps() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let lam = [1.0e-4, 1.0e-2, 1.0, 1.0e2, 1.0e4, 1.0e6];
        let n = lam.len();
        let calls = AtomicUsize::new(0);
        struct Quad<'a> {
            lam: &'a [f64],
            calls: &'a AtomicUsize,
            bounds: eindir_core::Bounds<f64>,
        }
        impl Objective<f64> for Quad<'_> {
            fn dim(&self) -> usize {
                self.lam.len()
            }
            fn bounds(&self) -> &eindir_core::Bounds<f64> {
                &self.bounds
            }
            fn eval(&self, x: ArrayView1<f64>) -> f64 {
                self.value_and_gradient(x).0
            }
        }
        impl eindir_core::Gradient<f64> for Quad<'_> {
            fn dim(&self) -> usize {
                self.lam.len()
            }
            fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
                self.value_and_gradient(x).1
            }
        }
        impl DifferentiableObjective<f64> for Quad<'_> {
            fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
                self.calls.fetch_add(1, Ordering::Relaxed);
                let mut f = 0.0;
                let mut g = Array1::zeros(self.lam.len());
                for i in 0..self.lam.len() {
                    f += 0.5 * self.lam[i] * x[i] * x[i];
                    g[i] = self.lam[i] * x[i];
                }
                (f, g)
            }
        }
        let obj = Quad {
            lam: &lam,
            calls: &calls,
            bounds: eindir_core::Bounds::new(
                Array1::from_elem(n, -1e6),
                Array1::from_elem(n, 1e6),
                0.0,
            ),
        };
        let mut x = Array1::ones(n);
        let mut solver = Solver::new(
            Method::Nlcg {
                conjugacy: Conjugacy::PolakRibierePlus,
                restart: Restart::njws(),
            },
            Control {
                maxiter: 1,
                gtol: 1e-10,
                istep: 0.01,
                maxmove: None,
                ftol_rel: None,
                noise_floor: None,
                error_on_unmet: false,
                backward_polish: false,
                etol: None,
                max_evals: None,
                require_convergence: false,
                cg_slope_opening: false,
                stop_norm: StopNorm::Two,
            },
            n,
        );
        // P^{-1} g is a Newton step longer than the default per-atom cap.
        // Finite termination needs that step.
        solver.set_atom_maxmove(0.0);
        solver.set_linesearch(LineSearch::Wolfe {
            c1: 1e-4,
            c2: 0.1,
            maxiter: 20,
        });
        solver.precon = Some(Slot::Exp(crate::precon::ExpState::holding_diagonal(
            &lam,
            x.view(),
        )));
        solver.metric_epoch = 1;
        let mut steps = 0usize;
        let mut used = 0usize;
        let mut gnorm = f64::INFINITY;
        for _ in 0..n + 2 {
            let before = calls.load(Ordering::Relaxed);
            let rep = solver.step(&obj, &mut x).unwrap();
            used += calls.load(Ordering::Relaxed) - before;
            steps += 1;
            gnorm = rep.grad_norm;
            if gnorm < 1e-8 {
                break;
            }
        }
        assert!(gnorm < 1e-8, "not converged, |g| {gnorm}, x {x:?}");
        assert!(steps <= n, "steps {steps} exceed n {n}");
        assert!(
            steps > 0 && used <= steps * 2,
            "calls {used} over {steps} steps"
        );
    }
}

#[cfg(test)]
mod fallible_newton_cg_tests {
    use super::*;
    use eindir_core::{Bounds, Gradient};
    use ndarray::{ArrayView1, array};
    use std::cell::Cell;
    use std::fmt;

    const DIM: usize = 4;

    struct Valleys {
        bounds: Bounds<f64>,
    }

    impl Valleys {
        fn wide() -> Self {
            Self {
                bounds: Bounds::new(
                    Array1::from_elem(DIM, -1024.0),
                    Array1::from_elem(DIM, 1024.0),
                    0.0,
                ),
            }
        }
    }

    impl Objective<f64> for Valleys {
        fn dim(&self) -> usize {
            DIM
        }

        fn bounds(&self) -> &Bounds<f64> {
            &self.bounds
        }

        fn eval(&self, x: ArrayView1<f64>) -> f64 {
            (0..DIM / 2)
                .map(|k| {
                    let (a, b) = (x[2 * k], x[2 * k + 1]);
                    (1.0 - a).powi(2) + 100.0 * (b - a * a).powi(2)
                })
                .sum()
        }
    }

    impl Gradient<f64> for Valleys {
        fn dim(&self) -> usize {
            DIM
        }

        fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
            let mut g = Array1::zeros(DIM);
            for k in 0..DIM / 2 {
                let (a, b) = (x[2 * k], x[2 * k + 1]);
                g[2 * k] = -2.0 * (1.0 - a) - 400.0 * a * (b - a * a);
                g[2 * k + 1] = 200.0 * (b - a * a);
            }
            g
        }
    }

    impl DifferentiableObjective<f64> for Valleys {
        fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
            (self.eval(x), self.grad(x))
        }
    }

    impl HessianVector for Valleys {
        fn hessian_vector(&self, x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
            let mut hv = Array1::zeros(DIM);
            for k in 0..DIM / 2 {
                let (a, b) = (x[2 * k], x[2 * k + 1]);
                let haa = 2.0 - 400.0 * (b - a * a) + 800.0 * a * a;
                let hab = -400.0 * a;
                hv[2 * k] = haa * v[2 * k] + hab * v[2 * k + 1];
                hv[2 * k + 1] = hab * v[2 * k] + 200.0 * v[2 * k + 1];
            }
            hv
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    struct HostFailure(usize);

    impl fmt::Display for HostFailure {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "host call {} failed", self.0)
        }
    }

    impl std::error::Error for HostFailure {}

    struct FallibleValleys {
        calls: Cell<usize>,
        fail_at: Option<usize>,
        bounds: Bounds<f64>,
        allow_hvp: bool,
    }

    impl FallibleValleys {
        fn analytic(fail_at: Option<usize>, bounds: Bounds<f64>) -> Self {
            Self {
                calls: Cell::new(0),
                fail_at,
                bounds,
                allow_hvp: true,
            }
        }

        fn gradient_only(fail_at: Option<usize>, bounds: Bounds<f64>) -> Self {
            Self {
                calls: Cell::new(0),
                fail_at,
                bounds,
                allow_hvp: false,
            }
        }

        fn tick(&self) -> std::result::Result<(), HostFailure> {
            let n = self.calls.get() + 1;
            self.calls.set(n);
            if self.fail_at == Some(n) {
                return Err(HostFailure(n));
            }
            Ok(())
        }
    }

    impl TryHessianVector for FallibleValleys {
        type Error = HostFailure;

        fn dim(&self) -> usize {
            DIM
        }

        fn bounds(&self) -> &Bounds<f64> {
            &self.bounds
        }

        fn try_value_and_gradient(
            &self,
            x: ArrayView1<f64>,
        ) -> std::result::Result<(f64, Array1<f64>), HostFailure> {
            self.tick()?;
            Ok(Valleys::wide().value_and_gradient(x))
        }

        fn try_hessian_vector(
            &self,
            x: ArrayView1<f64>,
            v: ArrayView1<f64>,
        ) -> std::result::Result<Array1<f64>, HostFailure> {
            assert!(
                self.allow_hvp,
                "forward-difference path must not call try_hessian_vector"
            );
            self.tick()?;
            Ok(Valleys::wide().hessian_vector(x, v))
        }
    }

    fn vec_bits(x: &Array1<f64>) -> Vec<u64> {
        x.iter().map(|v| v.to_bits()).collect()
    }

    #[derive(Debug, PartialEq, Eq)]
    struct SessionSnapshot {
        x: Vec<u64>,
        steps: usize,
        gradient_calls: usize,
        hvp_calls: usize,
        evals: usize,
        last_pos: Option<Vec<u64>>,
        last_value: u64,
        last_grad: Vec<u64>,
        bound_low: Option<Vec<u64>>,
        bound_high: Option<Vec<u64>>,
        radius: u64,
        stop_norm: StopNorm,
        rigid_rank: usize,
    }

    impl SessionSnapshot {
        fn capture(solver: &Solver, x: &Array1<f64>) -> Self {
            let radius = match &solver.inner {
                Inner::NewtonCg { radius } | Inner::NewtonPcg { radius } => radius.to_bits(),
                _ => 0,
            };
            Self {
                x: vec_bits(x),
                steps: solver.steps,
                gradient_calls: solver.gradient_calls,
                hvp_calls: solver.hvp_calls,
                evals: solver.evals,
                last_pos: solver.last_pos.as_ref().map(vec_bits),
                last_value: solver.last_value.to_bits(),
                last_grad: vec_bits(&solver.last_grad),
                bound_low: solver.bound_low.as_ref().map(vec_bits),
                bound_high: solver.bound_high.as_ref().map(vec_bits),
                radius,
                stop_norm: solver.stop_norm,
                rigid_rank: solver.rigid_ws.rank(),
            }
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    struct ReportSnapshot {
        value: u64,
        coords: Vec<u64>,
        steps: usize,
        grad_norm: u64,
        stop_norm: StopNorm,
        grad: Option<Vec<u64>>,
        status: Status,
        evals: usize,
    }

    impl ReportSnapshot {
        fn of(report: &Report) -> Self {
            Self {
                value: report.value.to_bits(),
                coords: vec_bits(&report.coords),
                steps: report.steps,
                grad_norm: report.grad_norm.to_bits(),
                stop_norm: report.stop_norm,
                grad: report.grad.as_ref().map(vec_bits),
                status: report.status,
                evals: report.evals,
            }
        }
    }

    fn wide_box() -> Bounds<f64> {
        Bounds::new(
            Array1::from_elem(DIM, -1024.0),
            Array1::from_elem(DIM, 1024.0),
            0.0,
        )
    }

    fn unit_box() -> Bounds<f64> {
        Bounds::new(
            Array1::from_elem(DIM, -1.0),
            Array1::from_elem(DIM, 1.0),
            0.0,
        )
    }

    fn configured_solver(method: Method) -> Solver {
        let mut solver = Solver::new(method, Control::default(), DIM);
        solver.set_highs(true);
        solver.set_box(Some(vec![-1024.0; DIM]), Some(vec![1024.0; DIM]));
        solver
    }

    fn expect_host_call(err: &Error) -> usize {
        let Error::Host(inner) = err else {
            unreachable!("expected Error::Host, got {err:?}");
        };
        let Some(failure) = inner.downcast_ref::<HostFailure>() else {
            unreachable!("expected HostFailure, got {inner:?}");
        };
        failure.0
    }

    #[test]
    fn try_step_hvp_host_error_preserves_every_session_field() {
        let outside = array![-1.2, 1.4, 0.3, -1.7];
        for method in [Method::NewtonCg, Method::NewtonPcg] {
            let mut probe = configured_solver(method.clone());
            let probe_host = FallibleValleys::analytic(None, unit_box());
            let mut x_probe = outside.clone();
            let ref_first = probe
                .try_step_hvp(&probe_host, &mut x_probe)
                .expect("reference step");
            let first_calls = probe_host.calls.get();
            assert!(first_calls >= 3);

            for fail_at in 1..=first_calls {
                let mut solver = configured_solver(method.clone());
                let mut x = outside.clone();
                let before = SessionSnapshot::capture(&solver, &x);
                let bad = FallibleValleys::analytic(Some(fail_at), unit_box());
                let err = solver
                    .try_step_hvp(&bad, &mut x)
                    .expect_err("host failed on cold step");
                assert_eq!(expect_host_call(&err), fail_at);
                assert_eq!(bad.calls.get(), fail_at);
                assert_eq!(SessionSnapshot::capture(&solver, &x), before);

                let good = FallibleValleys::analytic(None, unit_box());
                let retry = solver
                    .try_step_hvp(&good, &mut x)
                    .expect("retry after cold failure");
                assert_eq!(ReportSnapshot::of(&retry), ReportSnapshot::of(&ref_first));
                assert_eq!(
                    SessionSnapshot::capture(&solver, &x),
                    SessionSnapshot::capture(&probe, &x_probe)
                );
            }

            // Warm session: step 1 succeeds on wide_box, step 2 fails on unit_box
            // from an unclipped point, then retries at step 1's point on wide_box.
            let mut fresh = configured_solver(method.clone());
            let mut x_fresh = array![-1.2, 1.0, 0.3, -0.7];
            fresh
                .try_step_hvp(&FallibleValleys::analytic(None, wide_box()), &mut x_fresh)
                .expect("warm fresh step 1");
            let warm_count_host = FallibleValleys::analytic(None, wide_box());
            let ref_second = fresh
                .try_step_hvp(&warm_count_host, &mut x_fresh)
                .expect("warm fresh step 2");

            let mut moved_probe = configured_solver(method.clone());
            let mut x_moved_probe = array![-1.2, 1.0, 0.3, -0.7];
            moved_probe
                .try_step_hvp(
                    &FallibleValleys::analytic(None, wide_box()),
                    &mut x_moved_probe,
                )
                .expect("moved probe step 1");
            let moved_counter = FallibleValleys::analytic(None, unit_box());
            let mut x_moved = outside.clone();
            moved_probe
                .try_step_hvp(&moved_counter, &mut x_moved)
                .expect("moved probe step 2");
            let warm_calls = moved_counter.calls.get();

            for fail_at in 1..=warm_calls {
                let mut solver = configured_solver(method.clone());
                let mut x1 = array![-1.2, 1.0, 0.3, -0.7];
                solver
                    .try_step_hvp(&FallibleValleys::analytic(None, wide_box()), &mut x1)
                    .expect("warm step 1");
                let mut x_try = outside.clone();
                let before = SessionSnapshot::capture(&solver, &x_try);
                let bad = FallibleValleys::analytic(Some(fail_at), unit_box());
                let err = solver
                    .try_step_hvp(&bad, &mut x_try)
                    .expect_err("host failed on warm step");
                assert_eq!(expect_host_call(&err), fail_at);
                assert_eq!(bad.calls.get(), fail_at);
                assert_eq!(SessionSnapshot::capture(&solver, &x_try), before);

                let good = FallibleValleys::analytic(None, wide_box());
                let retry = solver
                    .try_step_hvp(&good, &mut x1)
                    .expect("warm retry at cached point");
                assert_eq!(good.calls.get(), warm_count_host.calls.get());
                assert_eq!(ReportSnapshot::of(&retry), ReportSnapshot::of(&ref_second));
                assert_eq!(
                    SessionSnapshot::capture(&solver, &x1),
                    SessionSnapshot::capture(&fresh, &x_fresh)
                );
            }
        }
    }

    #[test]
    fn forward_difference_hvp_host_error_preserves_session_and_retries_cleanly() {
        let start = array![-1.2, 1.0, 0.3, -0.7];
        let outside = array![-1.2, 1.4, 0.3, -1.7];
        let valleys = Valleys::wide();
        for method in [Method::NewtonCg, Method::NewtonPcg] {
            // Succeeding callbacks match Solver::step bit for bit.
            let mut plain = configured_solver(method.clone());
            let mut fallible = configured_solver(method.clone());
            let mut x_plain = start.clone();
            let mut x_fallible = start.clone();
            let ok_host = FallibleValleys::gradient_only(None, wide_box());
            for _ in 0..8 {
                let rep_plain = plain.step(&valleys, &mut x_plain).expect("plain step");
                let mut rep_fallible = fallible
                    .step_newton_cg(&HostOracle(&ok_host), &mut x_fallible, &FiniteDifference)
                    .expect("fallible fd step");
                fallible.evals = plain.evals;
                rep_fallible.evals = rep_plain.evals;
                assert_eq!(
                    ReportSnapshot::of(&rep_plain),
                    ReportSnapshot::of(&rep_fallible)
                );
                assert_eq!(
                    SessionSnapshot::capture(&plain, &x_plain),
                    SessionSnapshot::capture(&fallible, &x_fallible)
                );
            }
            assert_eq!(
                ok_host.calls.get(),
                fallible.gradient_calls() + fallible.hvp_calls()
            );

            // Cold failure on every call (opening gradient, forward-difference
            // Hessian-vector products in sketch and CG, and trial evaluation).
            let mut ref_solver = configured_solver(method.clone());
            let ref_host = FallibleValleys::gradient_only(None, unit_box());
            let mut x_ref = outside.clone();
            let ref_report = ref_solver
                .step_newton_cg(&HostOracle(&ref_host), &mut x_ref, &FiniteDifference)
                .expect("reference fd step");
            let per_step = ref_host.calls.get();
            assert!(per_step >= 3);

            for fail_at in 1..=per_step {
                let mut solver = configured_solver(method.clone());
                let mut x = outside.clone();
                let before = SessionSnapshot::capture(&solver, &x);
                let bad = FallibleValleys::gradient_only(Some(fail_at), unit_box());
                let err = solver
                    .step_newton_cg(&HostOracle(&bad), &mut x, &FiniteDifference)
                    .expect_err("fd host failed");
                assert_eq!(expect_host_call(&err), fail_at);
                assert_eq!(bad.calls.get(), fail_at);
                assert_eq!(SessionSnapshot::capture(&solver, &x), before);

                let good = FallibleValleys::gradient_only(None, unit_box());
                let retry = solver
                    .step_newton_cg(&HostOracle(&good), &mut x, &FiniteDifference)
                    .expect("fd retry");
                assert_eq!(ReportSnapshot::of(&retry), ReportSnapshot::of(&ref_report));
                assert_eq!(
                    SessionSnapshot::capture(&solver, &x),
                    SessionSnapshot::capture(&ref_solver, &x_ref)
                );
            }

            // Warm failure on the forward-difference product path (cached opening
            // gradient, so call 1 is already a forward-difference HVP probe).
            let mut fresh = configured_solver(method.clone());
            let mut x_fresh = start.clone();
            fresh
                .step_newton_cg(
                    &HostOracle(&FallibleValleys::gradient_only(None, wide_box())),
                    &mut x_fresh,
                    &FiniteDifference,
                )
                .expect("warm fd step 1");
            let warm_ref_host = FallibleValleys::gradient_only(None, wide_box());
            let ref_warm = fresh
                .step_newton_cg(&HostOracle(&warm_ref_host), &mut x_fresh, &FiniteDifference)
                .expect("warm fd step 2");
            let warm_calls = warm_ref_host.calls.get();
            assert!(warm_calls >= 2);

            for fail_at in 1..=warm_calls {
                let mut solver = configured_solver(method.clone());
                let mut x = start.clone();
                solver
                    .step_newton_cg(
                        &HostOracle(&FallibleValleys::gradient_only(None, wide_box())),
                        &mut x,
                        &FiniteDifference,
                    )
                    .expect("warm step 1");
                let before = SessionSnapshot::capture(&solver, &x);
                let bad = FallibleValleys::gradient_only(Some(fail_at), wide_box());
                let err = solver
                    .step_newton_cg(&HostOracle(&bad), &mut x, &FiniteDifference)
                    .expect_err("warm fd host failed");
                assert_eq!(expect_host_call(&err), fail_at);
                assert_eq!(bad.calls.get(), fail_at);
                assert_eq!(SessionSnapshot::capture(&solver, &x), before);

                let good = FallibleValleys::gradient_only(None, wide_box());
                let retry = solver
                    .step_newton_cg(&HostOracle(&good), &mut x, &FiniteDifference)
                    .expect("warm fd retry");
                assert_eq!(good.calls.get(), warm_calls);
                assert_eq!(ReportSnapshot::of(&retry), ReportSnapshot::of(&ref_warm));
                assert_eq!(
                    SessionSnapshot::capture(&solver, &x),
                    SessionSnapshot::capture(&fresh, &x_fresh)
                );
            }
        }
    }
}
