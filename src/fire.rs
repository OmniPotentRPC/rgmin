//! FIRE and FIRE 2.0 inertial first-order steps.
//!
//! Bitzek, Koskinen, Gähler, Moseler, Gumbsch, *Structural Relaxation
//! Made Simple*, <https://doi.org/10.1103/PhysRevLett.97.170201>.
//! Guénolé, Nöhring, Vaid, Houllé, Xie, Prakash, Bitzek, *Assessment
//! and optimization of the fast inertial relaxation engine (FIRE)*,
//! <https://doi.org/10.1016/j.commatsci.2020.109584>.
//! Echeverri Restrepo, Andric, *ABC-FIRE: Accelerated Bias-Corrected
//! Fast Inertial Relaxation Engine*,
//! <https://doi.org/10.1016/j.commatsci.2022.111978>.
//!
//! [`crate::fire::fire_displacement`] is the rgmin integrator: a downhill step mixes
//! first, then adapts, then takes a semi-implicit Euler kick. FIRE 1.0
//! takes the kick here and mixes afterwards in [`crate::fire::fire_after_v1`].
//! [`crate::fire::fire2_displacement`] is Guénolé algorithm 2. `fire_prepare_v2`
//! followed by [`crate::fire::fire_displacement_into`] is that same published step
//! split so a session can roll the half-step back before the kick, and
//! it is where ABC-FIRE and [`FirePreset`] apply.

use ndarray::Array1;

use crate::step::l2;

/// Remove outward components at active coordinate bounds.
/// Wall reactions contribute neither velocity nor inertial power.
pub(crate) fn project_box_tangent(
    bounds: &eindir_core::Bounds<f64>,
    x: &Array1<f64>,
    vector: &mut Array1<f64>,
) {
    for k in 0..x.len() {
        if (x[k] <= bounds.low[k] && vector[k] < 0.0) || (x[k] >= bounds.high[k] && vector[k] > 0.0)
        {
            vector[k] = 0.0;
        }
    }
}

/// Which FIRE integrator to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FireKind {
    /// Bitzek 2006 / eOn native: velocity-Verlet, mix after the MD step.
    V1,
    /// Guénolé 2020 FIRE 2.0: semi-implicit Euler.
    ///
    /// [`fire_displacement`] mixes a downhill velocity before the kick.
    /// [`fire2_displacement`] and `fire_prepare_v2` follow algorithm 2:
    /// the kick, then the mix, with a half-step back on a non-positive power.
    V2,
}

/// Parameter set of a FIRE 2.0 session.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FirePreset {
    /// The values [`FireState::new`] gives both integrators.
    #[default]
    Default,
    /// Guénolé 2020 Table 1, the LAMMPS `min_style fire` defaults:
    /// `dt_max = 10 dt`, `dt_min = 0.02 dt`, `N_delay = 20`,
    /// `alpha_start = 0.25`, `f_inc = 1.1`, `f_dec = 0.5`,
    /// `f_alpha = 0.99`, 2,000 non-positive-power steps. `dt` is the
    /// start step. Inside the first `N_delay` steps an uphill step
    /// neither shrinks `dt` nor resets `alpha`. A later shrink that
    /// would pass `dt_min` keeps `dt` (Algorithm 2).
    ///
    /// The default follows Algorithm 2 and LAMMPS without changing
    /// `dt_max` on an uphill step. LAMMPS `develop`,
    /// `src/min_fire.cpp:296-306`, only resets `alpha` and shrinks `dt`.
    /// [`FireConfig::cap_two_step_overshoot`] opts into lowering `dt_max`
    /// when an uphill step follows exactly one downhill step. That
    /// deviation can stop a repeated semi-implicit-Euler overshoot cycle
    /// on stiff systems.
    Guenole2020,
}

/// ASE `ase/optimize/fire2.py` and LAMMPS `src/min_fire.cpp` floor
/// `alpha` here so the bias correction stays finite.
const ABC_ALPHA_FLOOR: f64 = 1e-10;

/// Integrator parameters for [`FireState`].
///
/// [`FireConfig::ase`] is the ASE `FIRE` constructor: `dt = 0.1`,
/// `dtmax = 1`, `Nmin = 5`, `finc = 1.1`, `fdec = 0.5`,
/// `astart = 0.1`, `fa = 0.99`. [`FireState::new`] uses a tighter
/// `dt_max` of `2.5 dt`, which is the eOn / Bitzek session default,
/// not ASE's.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FireConfig {
    /// Time step.
    pub dt: f64,
    /// Time-step cap.
    pub dt_max: f64,
    /// Time-step floor. A shrink that would pass it keeps `dt`.
    ///
    /// With `None`, the default, [`FirePreset::Guenole2020`] takes
    /// `0.02 dt`, or keeps its floor when a session that has stepped
    /// gets Table 1 with the same cap and a shorter `dt`.
    /// [`FirePreset::Default`] keeps the floor it has.
    pub dt_min: Option<f64>,
    /// Downhill steps before `dt` grows.
    pub n_min: usize,
    /// `dt` growth factor.
    pub f_inc: f64,
    /// `dt` shrink factor.
    pub f_dec: f64,
    /// Mixing parameter after a reset.
    pub alpha: f64,
    /// `alpha` decay.
    pub f_alpha: f64,
    /// Cap `dt_max` after a two-step overshoot.
    ///
    /// This opt-in stabilization is not part of Guénolé et al. Algorithm 2
    /// or LAMMPS `min_style fire`; see [`FirePreset::Guenole2020`].
    pub cap_two_step_overshoot: bool,
}

with_setters!(FireConfig {
    with_dt => dt: val f64,
    with_dt_max => dt_max: val f64,
    with_dt_min => dt_min: opt f64,
    with_n_min => n_min: val usize,
    with_f_inc => f_inc: val f64,
    with_f_dec => f_dec: val f64,
    with_alpha => alpha: val f64,
    with_f_alpha => f_alpha: val f64,
    with_cap_two_step_overshoot => cap_two_step_overshoot: val bool,
});

impl FireConfig {
    /// ASE `FIRE` defaults. `dt_max` is 1, ten times `dt`.
    #[must_use]
    pub fn ase() -> Self {
        Self {
            dt: 0.1,
            dt_max: 1.0,
            dt_min: None,
            n_min: 5,
            f_inc: 1.1,
            f_dec: 0.5,
            alpha: 0.1,
            f_alpha: 0.99,
            cap_two_step_overshoot: false,
        }
    }
}

impl Default for FireConfig {
    fn default() -> Self {
        Self::ase()
    }
}

/// Per-step FIRE diagnostic record from [`crate::Solver::start_fire_trace`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FireTrace {
    /// Time step `dt` used for the forward step.
    pub dt: f64,
    /// Current time-step ceiling.
    pub dt_max: f64,
    /// Velocity-mixing weight `alpha` used on the step.
    pub alpha: f64,
    /// Power `P = F · v` evaluated on the step.
    pub power: f64,
    /// Consecutive positive-power count `N_pos` after the power check.
    pub n_pos: usize,
    /// Cumulative half-step-back corrections taken so far in the trace.
    pub half_step_backs: usize,
    /// Cumulative cap- or bound-clipped moves taken so far in the trace.
    pub clipped_moves: usize,
}

with_setters!(FireTrace {
    with_dt => dt: val f64,
    with_dt_max => dt_max: val f64,
    with_alpha => alpha: val f64,
    with_power => power: val f64,
    with_n_pos => n_pos: val usize,
    with_half_step_backs => half_step_backs: val usize,
    with_clipped_moves => clipped_moves: val usize,
});

/// Session memory for one FIRE or FIRE 2.0 solve.
#[derive(Clone)]
pub struct FireState {
    /// Integrator.
    pub kind: FireKind,
    /// Velocity.
    pub vel: Array1<f64>,
    /// Time step.
    pub dt: f64,
    /// Initial time step.
    dt_start: f64,
    /// Time-step floor used by [`fire_prepare_v2`].
    dt_min: f64,
    /// Time-step cap.
    pub dt_max: f64,
    /// Configured time-step cap restored by [`Self::reset`].
    dt_max_start: f64,
    /// Mixing parameter. The mix uses it clamped to `[0, 1]` (NaN as 0),
    /// the range in which it never lengthens the velocity.
    pub alpha: f64,
    /// Reset value of [`Self::alpha`].
    pub alpha_start: f64,
    /// Consecutive downhill steps.
    pub n_pos: usize,
    /// Consecutive non-positive-power steps of the preset integrator.
    n_neg: usize,
    /// Divergence limit for [`fire_prepare_v2`]. `usize::MAX` does not stop.
    n_neg_max: usize,
    /// Integration steps since the last cold start of the preset integrator.
    steps: usize,
    /// Whether this state has taken a step. A cold start and
    /// [`Self::set_preset`] keep it, and a refused step does not count.
    stepped: bool,
    /// Delay before growing `dt`. For [`FirePreset::Guenole2020`] this is
    /// `N_delay`.
    pub n_min: usize,
    /// `dt` growth factor.
    pub f_inc: f64,
    /// `dt` shrink factor.
    pub f_dec: f64,
    /// `alpha` decay.
    pub f_alpha: f64,
    preset: FirePreset,
    /// FIRE 2.0 only: divide the mixed velocity by
    /// `1 - (1 - alpha)^(n_pos + 1)` (ABC-FIRE).
    pub abc: bool,
    /// FIRE 2.0 mix norm from the velocity before the kick.
    /// Off uses the velocity after the kick.
    mix_pre_kick: bool,
    /// Opt-in stabilization for an uphill step after one downhill step.
    cap_two_step_overshoot: bool,
    /// Velocity from the start of the current step, so a refused trial
    /// restores it without allocating.
    saved_vel: Array1<f64>,
}

/// Scalar FIRE state saved with [`FireState::checkpoint`].
#[derive(Clone, Copy)]
pub(crate) struct FireCheckpoint {
    dt: f64,
    dt_max: f64,
    alpha: f64,
    n_pos: usize,
    n_neg: usize,
    steps: usize,
    stepped: bool,
}

impl FireState {
    /// Bitzek / Guénolé defaults. `dt` is [`crate::Control::istep`].
    pub fn new(kind: FireKind, dim: usize, dt: f64) -> Self {
        let dt = if dt > 0.0 { dt } else { 0.1 };
        Self {
            kind,
            vel: Array1::zeros(dim),
            dt,
            dt_start: dt,
            dt_min: 1.0e-12,
            dt_max: (dt * 2.5).max(dt),
            dt_max_start: (dt * 2.5).max(dt),
            alpha: 0.1,
            alpha_start: 0.1,
            n_pos: 0,
            n_neg: 0,
            n_neg_max: 2_000,
            steps: 0,
            stepped: false,
            n_min: 5,
            f_inc: 1.1,
            f_dec: 0.5,
            f_alpha: 0.99,
            preset: FirePreset::Default,
            abc: false,
            mix_pre_kick: false,
            cap_two_step_overshoot: false,
            saved_vel: Array1::zeros(dim),
        }
    }

    /// Remember the velocity and the scalars a refused trial restores.
    pub(crate) fn checkpoint(&mut self) -> FireCheckpoint {
        if self.saved_vel.len() != self.vel.len() {
            self.saved_vel = self.vel.clone();
        } else {
            self.saved_vel.assign(&self.vel);
        }
        FireCheckpoint {
            dt: self.dt,
            dt_max: self.dt_max,
            alpha: self.alpha,
            n_pos: self.n_pos,
            n_neg: self.n_neg,
            steps: self.steps,
            stepped: self.stepped,
        }
    }

    /// Undo the integrator mutations made since [`Self::checkpoint`].
    pub(crate) fn restore(&mut self, saved: FireCheckpoint) {
        self.dt = saved.dt;
        self.dt_max = saved.dt_max;
        self.alpha = saved.alpha;
        self.n_pos = saved.n_pos;
        self.n_neg = saved.n_neg;
        self.steps = saved.steps;
        self.stepped = saved.stepped;
        if self.vel.len() == self.saved_vel.len() {
            self.vel.assign(&self.saved_vel);
        } else {
            self.vel = self.saved_vel.clone();
        }
    }

    /// Replace the parameter set and cold-start the integrator. The
    /// start step and [`Self::abc`] are kept.
    pub fn set_preset(&mut self, preset: FirePreset) {
        let abc = self.abc;
        let mix_pre_kick = self.mix_pre_kick;
        let stepped = self.stepped;
        *self = Self::new(self.kind, self.vel.len(), self.dt_start);
        self.stepped = stepped;
        self.abc = abc;
        self.mix_pre_kick = mix_pre_kick;
        self.preset = preset;
        if preset == FirePreset::Guenole2020 {
            self.dt_max = 10.0 * self.dt_start;
            self.dt_max_start = self.dt_max;
            self.dt_min = 0.02 * self.dt_start;
            self.n_min = 20;
            self.f_inc = 1.1;
            self.f_dec = 0.5;
            self.alpha_start = 0.25;
            self.alpha = self.alpha_start;
            self.f_alpha = 0.99;
            self.n_neg_max = 2_000;
        }
    }

    /// Parameter set selected by [`Self::set_preset`].
    #[must_use]
    pub fn preset(&self) -> FirePreset {
        self.preset
    }

    /// Replace the integrator parameters and cold-start the velocity.
    ///
    /// A non-positive `dt` or `dt_max`, an `f_inc` that is not finite and
    /// greater than 1, an `f_dec` or `f_alpha` outside (0, 1), or an
    /// `alpha` outside [0, 1) is left as it was. Zero `alpha` is applied.
    /// A finite positive `dt` on [`FirePreset::Guenole2020`] sets the
    /// floor to `0.02` times that step. On a state that has stepped, a
    /// config that restates Table 1 and the cap of the opening step only
    /// shortens the current step, so the floor stays.
    /// [`FirePreset::Default`] keeps its floor. A finite positive
    /// `dt_min` is the floor on both. A finite positive `dt_max`
    /// replaces the cap.
    pub fn apply_config(&mut self, config: &FireConfig) {
        if config.dt.is_finite() && config.dt > 0.0 {
            self.dt = config.dt;
            self.dt_start = config.dt;
            if self.preset == FirePreset::Guenole2020 && !self.shortens_table_1(config) {
                self.dt_min = 0.02 * self.dt_start;
            }
        }
        if let Some(floor) = config.dt_min
            && floor.is_finite()
            && floor > 0.0
        {
            self.dt_min = floor;
        }
        if config.dt_max.is_finite() && config.dt_max > 0.0 {
            self.dt_max = config.dt_max;
            self.dt_max_start = config.dt_max;
        }
        self.n_min = config.n_min;
        if config.f_inc.is_finite() && config.f_inc > 1.0 {
            self.f_inc = config.f_inc;
        }
        if config.f_dec.is_finite() && config.f_dec > 0.0 && config.f_dec < 1.0 {
            self.f_dec = config.f_dec;
        }
        if config.alpha.is_finite() && (0.0..1.0).contains(&config.alpha) {
            self.alpha_start = config.alpha;
            self.alpha = config.alpha;
        }
        if config.f_alpha.is_finite() && config.f_alpha > 0.0 && config.f_alpha < 1.0 {
            self.f_alpha = config.f_alpha;
        }
        self.cap_two_step_overshoot = config.cap_two_step_overshoot;
        self.vel.fill(0.0);
        self.n_pos = 0;
        self.n_neg = 0;
        self.steps = 0;
    }

    /// Whether this state has stepped and `config` is Table 1 for its
    /// opening step with a shorter current step.
    ///
    /// Table 1 has `dt_max = 10 dt0` and `dt_min = 0.02 dt0`, so a cap of
    /// 500 floors says that both still come from one `dt0`.
    fn shortens_table_1(&self, config: &FireConfig) -> bool {
        self.stepped
            && config.n_min == 20
            && config.f_inc == 1.1
            && config.f_dec == 0.5
            && config.alpha == 0.25
            && config.f_alpha == 0.99
            && config.dt < 0.1 * config.dt_max
            && (config.dt_max - 500.0 * self.dt_min).abs() <= 1.0e-12 * config.dt_max
    }

    /// Time-step floor.
    pub(crate) fn dt_min(&self) -> f64 {
        self.dt_min
    }

    #[cfg(feature = "capi")]
    pub(crate) fn caps_two_step_overshoot(&self) -> bool {
        self.cap_two_step_overshoot
    }

    /// Opt into lowering `dt_max` after one downhill step followed by an uphill one.
    pub(crate) fn set_cap_two_step_overshoot(&mut self, on: bool) {
        self.cap_two_step_overshoot = on;
    }

    /// Take the FIRE 2.0 mix norm from the velocity before the Euler kick.
    ///
    /// The default is off, so `|v|` is read after `v += dt F` and a session
    /// that never calls this keeps its previous steps. On, `|v|` is the
    /// velocity before that addition, and `(1 - alpha)` still multiplies
    /// the kicked velocity. Guénolé et al., Comput. Mater. Sci. 175 (2020)
    /// 109584, Algorithm 4 writes both factors from `v(t)`. The reference
    /// integrator freezes `|v|` before the kick and applies `(1 - alpha)`
    /// after it, and only when the power is positive. A zero velocity,
    /// which is what a non-positive power leaves, keeps the post-kick
    /// norm so the kick from rest does not shrink.
    pub fn set_mix_pre_kick(&mut self, on: bool) {
        self.mix_pre_kick = on;
    }

    /// Whether [`Self::set_mix_pre_kick`] is on.
    #[must_use]
    pub fn mix_pre_kick(&self) -> bool {
        self.mix_pre_kick
    }

    /// Euclidean mix norms from the velocity before the kick.
    ///
    /// `None` keeps the post-kick 2-norm. That is the default, and it is
    /// also a zero velocity: the reference integrator does not mix on a
    /// non-positive power, and the kick from rest stays as it was.
    fn pre_kick_euclid(&self, direction: &Array1<f64>) -> Option<FireMix> {
        if !self.mix_pre_kick {
            return None;
        }
        let vel = l2(&self.vel);
        if !(vel.is_finite() && vel > 0.0) {
            return None;
        }
        Some(FireMix {
            vel,
            direction: l2(direction),
        })
    }

    /// Drop velocity and mixing. The current `dt` is kept and `dt_max`
    /// returns to its configured value.
    pub fn reset(&mut self) {
        self.vel.fill(0.0);
        self.dt_max = self.dt_max_start;
        self.alpha = self.alpha_start;
        self.n_pos = 0;
        self.n_neg = 0;
        self.steps = 0;
    }
}

/// Norms the FIRE mix matches.
///
/// The Euclidean mix uses the 2-norm of the velocity and of the
/// steepest-descent direction. In the metric of a preconditioner `P`
/// those are `sqrt(v^T P v)` and `sqrt(F · P^{-1} F)`.
#[derive(Clone, Copy, Debug)]
pub struct FireMix {
    /// Norm of the velocity.
    pub vel: f64,
    /// Norm of the direction being mixed in.
    pub direction: f64,
}

fn clamped_alpha(alpha: f64) -> f64 {
    if alpha.is_nan() {
        0.0
    } else {
        alpha.clamp(0.0, 1.0)
    }
}

fn mix_toward(state: &mut FireState, direction: &Array1<f64>, mix: Option<FireMix>) {
    let (vnorm, dnorm) = match mix {
        Some(m) => (m.vel, m.direction),
        None => (l2(&state.vel), l2(direction)),
    };
    if !(dnorm.is_finite() && dnorm > 0.0 && vnorm.is_finite() && vnorm >= 0.0) {
        return;
    }
    // The mix is a convex combination only for alpha in [0, 1]; the
    // norm bound |1 - 2 alpha| |v| <= |v'| <= |v| needs it, so the
    // public field is clamped where it is used. Zero leaves the
    // velocity unchanged, and a reset writes alpha_start back.
    let alpha = clamped_alpha(state.alpha);
    let scale = alpha * vnorm / dnorm;
    for i in 0..state.vel.len() {
        state.vel[i] = (1.0 - alpha) * state.vel[i] + scale * direction[i];
    }
}

fn mix_velocity(state: &mut FireState, force: &Array1<f64>) {
    mix_toward(state, force, None);
}

fn abc_floor(state: &mut FireState) {
    if state.abc {
        state.alpha = state.alpha.max(ABC_ALPHA_FLOOR);
    }
}

/// ABC-FIRE bias correction of the velocity just mixed, in the form of
/// ASE `FIRE2(use_abc=True)`: `n_pos + 1` mixes since the last reset.
fn abc_correct(state: &mut FireState) {
    if !state.abc {
        return;
    }
    let mixes = (state.n_pos + 1) as f64;
    let scale = 1.0 / (1.0 - rgsafemath_core::pow_certified(1.0 - state.alpha, mixes));
    state.vel.mapv_inplace(|v| v * scale);
}

/// FIRE 1.0 adapt, and the adapt inside [`fire_displacement`] for FIRE 2.0.
///
/// A positive power is downhill. Zero and negative power reset the
/// velocity. The shrink floor is `1e-12`, the rgmin integrator's floor;
/// [`fire_prepare_v2`] uses [`FireState`]'s own `dt_min` instead.
fn adapt(state: &mut FireState, power: f64) {
    if power > 0.0 {
        state.n_pos += 1;
        if state.n_pos > state.n_min {
            state.dt = (state.dt * state.f_inc).min(state.dt_max);
            state.alpha *= state.f_alpha;
        }
    } else {
        state.dt *= state.f_dec;
        if state.dt < 1e-12 {
            state.dt = 1e-12;
        }
        state.vel.fill(0.0);
        state.alpha = state.alpha_start;
        state.n_pos = 0;
    }
}

/// FIRE 2.0 preparation before the forward integrator.
pub(crate) enum FirePreparation {
    /// Continue from the current point.
    Ready,
    /// Apply the half-step-back correction and refresh the force.
    Rollback(Array1<f64>),
    /// Consecutive non-positive steps exceeded the limit. Position,
    /// `dt`, `alpha`, and velocity are unchanged.
    Stalled,
}

/// Prepare a FIRE 2.0 step.
///
/// The caller must evaluate a fresh force after applying a nonzero
/// correction, before passing that force to [`fire_displacement_into`].
/// This matches LAMMPS `develop` `src/min_fire.cpp:296-336`: its
/// non-positive-power branch steps back and clears velocity, then
/// `energy_force(0)` refreshes the force before the Euler kick.
/// A step that makes the consecutive non-positive count exceed the
/// limit returns [`FirePreparation::Stalled`] before the shrink and the
/// half-step. [`FirePreset::Guenole2020`] uses the published initial
/// delay: during the first `N_delay` steps an uphill step neither
/// shrinks `dt` nor resets `alpha`.
pub(crate) fn fire_prepare_v2(state: &mut FireState, force: &Array1<f64>) -> FirePreparation {
    if !matches!(state.kind, FireKind::V2) {
        return FirePreparation::Ready;
    }
    let power = crate::vecops::dot(force.view(), state.vel.view());
    if power > 0.0 {
        state.n_pos += 1;
        state.n_neg = 0;
        if state.n_pos > state.n_min {
            state.dt = (state.dt * state.f_inc).min(state.dt_max);
            state.alpha *= state.f_alpha;
        }
        return FirePreparation::Ready;
    }
    let prev_n_pos = state.n_pos;
    state.n_pos = 0;
    state.n_neg = state.n_neg.saturating_add(1);
    if state.n_neg > state.n_neg_max {
        return FirePreparation::Stalled;
    }
    match state.preset {
        FirePreset::Guenole2020 => {
            if state.steps >= state.n_min {
                if state.cap_two_step_overshoot && prev_n_pos == 1 {
                    state.dt_max = state.dt_max.min(state.dt);
                }
                let shrunk = state.dt * state.f_dec;
                if shrunk >= state.dt_min {
                    state.dt = shrunk;
                }
                state.alpha = state.alpha_start;
            }
        }
        FirePreset::Default => {
            if state.steps + 1 >= state.n_min {
                state.dt = (state.dt * state.f_dec).max(state.dt_min);
            }
            state.alpha = state.alpha_start;
        }
    }
    let correction = -0.5 * state.dt * &state.vel;
    let moved = correction.iter().any(|v| *v != 0.0);
    state.vel.fill(0.0);
    if moved {
        FirePreparation::Rollback(correction)
    } else {
        FirePreparation::Ready
    }
}

/// Displacement `dx` from the current force `f = -g`.
///
/// FIRE 2.0 mixes and adapts on this force, then takes a semi-implicit
/// Euler step. This is the rgmin integrator, not Guénolé algorithm 2:
/// there is no half-step and no non-positive-power limit. FIRE 1.0 takes
/// the Verlet step first; the caller mixes on the force at the new point
/// via [`fire_after_v1`]. The published step is [`fire2_displacement`],
/// or `fire_prepare_v2` plus [`fire_displacement_into`].
pub fn fire_displacement(state: &mut FireState, force: &Array1<f64>) -> Array1<f64> {
    match state.kind {
        FireKind::V2 => {
            let power = crate::vecops::dot(force.view(), state.vel.view());
            if power > 0.0 {
                mix_velocity(state, force);
            }
            adapt(state, power);
            for i in 0..state.vel.len() {
                state.vel[i] += force[i] * state.dt;
            }
            &state.vel * state.dt
        }
        FireKind::V1 => {
            let mut dx = Array1::zeros(state.vel.len());
            fire_displacement_into(state, force, &mut dx);
            dx
        }
    }
}

/// Forward displacement after `fire_prepare_v2`, written into `dx`.
///
/// FIRE 2.0 applies the semi-implicit Euler update, then mixes, then
/// the ABC correction when [`FireState::abc`] is set, and counts the
/// step. FIRE 1.0 only takes the Verlet kick.
pub fn fire_displacement_into(state: &mut FireState, force: &Array1<f64>, dx: &mut Array1<f64>) {
    if dx.len() != state.vel.len() {
        *dx = Array1::zeros(state.vel.len());
    }
    match state.kind {
        FireKind::V2 => {
            let mix = state.pre_kick_euclid(force);
            for i in 0..state.vel.len() {
                state.vel[i] += force[i] * state.dt;
            }
            abc_floor(state);
            mix_toward(state, force, mix);
            abc_correct(state);
            state.steps += 1;
            state.stepped = true;
        }
        FireKind::V1 => {
            for i in 0..state.vel.len() {
                state.vel[i] += force[i] * state.dt;
            }
        }
    }
    let dt = state.dt;
    for i in 0..state.vel.len() {
        dx[i] = state.vel[i] * dt;
    }
}

/// Whether a cap or bound shortened `trial` from the unclipped `free` point.
///
/// Any non-finite coordinate in `trial` or `free` returns `false` so a NaN
/// or infinity never registers as a clipped move.
pub(crate) fn fire_move_clipped(trial: &Array1<f64>, free: &Array1<f64>) -> bool {
    trial.len() == free.len()
        && trial
            .iter()
            .zip(free.iter())
            .all(|(t, f)| t.is_finite() && f.is_finite())
        && trial != free
}

/// Whether the ABC-FIRE component cap shortens a finite velocity.
pub(crate) fn fire_abc_clipped(state: &FireState, cap: f64) -> bool {
    let vmax = cap / state.dt;
    vmax.is_finite()
        && vmax > 0.0
        && state.vel.iter().all(|v| v.is_finite())
        && state.vel.iter().any(|v| v.abs() > vmax)
}

/// ABC-FIRE cap: clip each velocity component to `cap / dt` and return
/// the displacement `dt v`, as ASE `FIRE2` does with `use_abc`.
#[allow(dead_code)]
pub(crate) fn fire_clip_components(state: &mut FireState, cap: f64) -> Array1<f64> {
    let vmax = cap / state.dt;
    if vmax.is_finite() && vmax > 0.0 {
        state.vel.mapv_inplace(|v| {
            if v.is_finite() {
                v.max(-vmax).min(vmax)
            } else {
                v
            }
        });
    }
    &state.vel * state.dt
}

/// Keep the velocity consistent with the displacement the caller took.
///
/// `proposed` is the displacement the integrator returned, so
/// `vel = proposed / dt`; `taken` is what survived the maxmove clamp
/// and the bounds clip. When the clamp shortened the move, the velocity
/// shrinks by the same norm ratio, so the power `F . v` that the next
/// step adapts on measures the motion that happened. Without this the
/// integral keeps growing while the clamp fires every step, and `dt`
/// grows with it.
pub fn fire_rescale_velocity(state: &mut FireState, proposed: &Array1<f64>, taken: &Array1<f64>) {
    let pn = l2(proposed);
    if pn <= 0.0 {
        return;
    }
    let factor = l2(taken) / pn;
    if factor < 1.0 {
        state.vel.mapv_inplace(|v| v * factor);
    }
}

/// FIRE 1.0 mix and adapt after the MD step, using the new force.
pub fn fire_after_v1(state: &mut FireState, force: &Array1<f64>) {
    fire_after_v1_metric(state, force, force, None);
}

/// Displacement when the physical force and the steepest direction differ.
///
/// `power_force` is `F = -∇E`. FIRE 2.0 power, rollback, and the time-step
/// delay are `fire_prepare_v2` on that force, which the caller runs first.
/// `steepest` is the kick and the mix direction (`P^{-1} F` when a metric
/// is installed). On FIRE 2.0, `mix_at` is called with the post-kick
/// velocity unless [`FireState::set_mix_pre_kick`] is set, which calls it
/// with the velocity before the kick. A zero velocity still calls it
/// after the kick. It is not called on FIRE 1.0.
/// FIRE 2.0 then mixes and advances the integration counter. FIRE 1.0
/// only takes the Verlet kick; the caller mixes on the new force via
/// [`fire_after_v1_metric`].
pub fn fire_displacement_metric<F>(
    state: &mut FireState,
    power_force: &Array1<f64>,
    steepest: &Array1<f64>,
    mut mix_at: F,
) -> Array1<f64>
where
    F: FnMut(&Array1<f64>) -> Option<FireMix>,
{
    debug_assert_eq!(power_force.len(), steepest.len());
    match state.kind {
        FireKind::V2 => {
            let pre_kick = state.mix_pre_kick && state.vel.iter().any(|v| *v != 0.0);
            let early = if pre_kick {
                mix_at(&state.vel).or_else(|| state.pre_kick_euclid(steepest))
            } else {
                None
            };
            for i in 0..state.vel.len() {
                state.vel[i] += steepest[i] * state.dt;
            }
            let mix = if pre_kick { early } else { mix_at(&state.vel) };
            abc_floor(state);
            mix_toward(state, steepest, mix);
            abc_correct(state);
            state.steps += 1;
            state.stepped = true;
            &state.vel * state.dt
        }
        FireKind::V1 => {
            for i in 0..state.vel.len() {
                state.vel[i] += steepest[i] * state.dt;
            }
            &state.vel * state.dt
        }
    }
}

/// FIRE 1.0 mix and adapt in a preconditioner metric.
///
/// `power_force` is the physical force `F = -∇E`. The power is
/// `F · v`, because that is `dE/dt` up to a sign. `steepest` is the
/// direction the velocity is mixed toward (`P^{-1} F` when a metric is
/// installed, otherwise `F`). `mix` supplies the norms; `None` uses the
/// Euclidean 2-norm, which is the unpreconditioned algorithm.
pub fn fire_after_v1_metric(
    state: &mut FireState,
    power_force: &Array1<f64>,
    steepest: &Array1<f64>,
    mix: Option<FireMix>,
) {
    if !matches!(state.kind, FireKind::V1) {
        return;
    }
    let power = crate::vecops::dot(power_force.view(), state.vel.view());
    mix_toward(state, steepest, mix);
    adapt(state, power);
}

/// Which FIRE schedule a session runs.
///
/// Selected with [`crate::Solver::set_fire_variant`]; the default keeps
/// the [`FireKind`] the session was built with and its parameters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FireVariant {
    /// [`FireKind::V1`] or [`FireKind::V2`] with [`FireState::new`]
    /// parameters. FIRE 2.0 then uses [`fire_displacement`].
    #[default]
    Rgmin,
    /// FIRE 2.0 exactly as Guénolé et al. 2020 algorithm 2 (semi-implicit
    /// Euler) publishes it, with its Table 1 parameters (Comput. Mater.
    /// Sci. 175 (2020) 109584, DOI 10.1016/j.commatsci.2020.109584): see
    /// [`fire2_displacement`].
    Guenole2020,
}

/// The FIRE 2.0 state that [`FireState`] does not carry.
///
/// Built only through [`Fire2Extras::new`], so fields can be added
/// without breaking callers. [`fire2_displacement`] reads this. The
/// preset integrator (`fire_prepare_v2`) keeps its own counter.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct Fire2Extras {
    /// Floor under `dt` shrinks, `dt_min`.
    pub dt_min: f64,
    /// `N_delay`: steps before `dt` may grow, and the length of the
    /// initial delay.
    pub n_delay: usize,
    /// During the first `n_delay` steps an uphill step neither shrinks
    /// `dt` nor resets `alpha`.
    pub initial_delay: bool,
    /// Steps taken since the last reset.
    pub steps: usize,
    /// Consecutive steps whose power `P = F · v` is not positive.
    pub n_neg: usize,
    /// Stop on the step that makes [`Self::n_neg`] exceed this limit.
    ///
    /// `usize::MAX` does not stop.
    pub n_neg_max: usize,
}

impl Fire2Extras {
    /// Table 1 of Guénolé et al., Comput. Mater. Sci. 175 (2020) 109584,
    /// DOI 10.1016/j.commatsci.2020.109584: `dt_min = 0.02 dt0`,
    /// `N_delay = 20`, initial delay on, `vdfmax = 2000`.
    #[must_use]
    pub fn new(dt0: f64) -> Self {
        let dt0 = if dt0 > 0.0 { dt0 } else { 0.1 };
        Self {
            dt_min: 0.02 * dt0,
            n_delay: 20,
            initial_delay: true,
            steps: 0,
            n_neg: 0,
            n_neg_max: 2_000,
        }
    }
}

/// A [`FireState`] and [`Fire2Extras`] with Table 1 of Guénolé et al.,
/// Comput. Mater. Sci. 175 (2020) 109584,
/// DOI 10.1016/j.commatsci.2020.109584: `alpha_start = 0.25`,
/// `f_alpha = 0.99`, `f_inc = 1.1`, `f_dec = 0.5`, `N_delay = 20`,
/// `dt_max = 10 dt0`, `dt_min = 0.02 dt0`.
#[must_use]
pub fn guenole2020(dim: usize, dt0: f64) -> (FireState, Fire2Extras) {
    let mut state = FireState::new(FireKind::V2, dim, dt0);
    state.set_preset(FirePreset::Guenole2020);
    let ext = Fire2Extras::new(state.dt);
    (state, ext)
}

/// FIRE 2.0 displacement, Guénolé et al. 2020 algorithm 2 with the
/// semi-implicit Euler integrator, from the force `f = -g` at the
/// current point.
///
/// With power `P = f . v`: on `P > 0`, count it and, past `N_delay`
/// such steps, grow `dt` (to `dt_max`) and decay `alpha`. On `P <= 0`,
/// unless inside the initial delay, shrink `dt` (not below `dt_min`)
/// and reset `alpha`; then step back half a step, `-dt v / 2`, with the
/// updated `dt`, and zero `v`. Then `v += dt f`,
/// `v = (1 - alpha) v + alpha |v| f / |f|`, and move `dt v`. `|v|` is
/// the kicked velocity unless [`FireState::set_mix_pre_kick`] is set,
/// which reads `|v|` from before the kick. The
/// returned `dx` includes the half-step correction, so it equals
/// `dt v` only on a downhill step. The mix never lengthens `v` and never
/// lowers `f . v` (`validation/fire2.py`). A step that makes the
/// consecutive non-positive count exceed [`Fire2Extras::n_neg_max`]
/// returns [`crate::Error::FireStalled`] before the shrink and the
/// half-step, and leaves the position, the time step, the mixing
/// parameter, and the velocity unchanged.
///
/// Guénolé, Nöhring, Vaid, Houllé, Xie, Prakash, Bitzek, *Assessment
/// and optimization of the fast inertial relaxation engine (FIRE)*,
/// <https://doi.org/10.1016/j.commatsci.2020.109584>.
pub fn fire2_displacement(
    state: &mut FireState,
    ext: &mut Fire2Extras,
    force: &Array1<f64>,
) -> crate::Result<Array1<f64>> {
    fire2_displacement_metric(state, ext, force, force, None)
}

/// FIRE 2.0 with the physical force separated from the steepest direction.
///
/// `power_force` decides uphill versus downhill (`F · v`). `steepest` is
/// integrated and mixed in. `mix` is the same norm pair as
/// [`fire_after_v1_metric`].
pub fn fire2_displacement_metric(
    state: &mut FireState,
    ext: &mut Fire2Extras,
    power_force: &Array1<f64>,
    steepest: &Array1<f64>,
    mix: Option<FireMix>,
) -> crate::Result<Array1<f64>> {
    let power = crate::vecops::dot(power_force.view(), state.vel.view());
    let mut dx = Array1::zeros(state.vel.len());
    if power > 0.0 {
        ext.n_neg = 0;
        state.n_pos += 1;
        if state.n_pos > ext.n_delay {
            state.dt = (state.dt * state.f_inc).min(state.dt_max);
            state.alpha *= state.f_alpha;
        }
    } else {
        let prev_n_pos = state.n_pos;
        state.n_pos = 0;
        ext.n_neg = ext.n_neg.saturating_add(1);
        if ext.n_neg > ext.n_neg_max {
            return Err(crate::Error::FireStalled { steps: ext.steps });
        }
        if !(ext.initial_delay && ext.steps < ext.n_delay) {
            if state.cap_two_step_overshoot && prev_n_pos == 1 {
                state.dt_max = state.dt_max.min(state.dt);
            }
            if state.dt * state.f_dec >= ext.dt_min {
                state.dt *= state.f_dec;
            }
            state.alpha = state.alpha_start;
        }
        dx.scaled_add(-0.5 * state.dt, &state.vel);
        state.vel.fill(0.0);
    }
    let mix = match mix {
        Some(given) => Some(given),
        None => state.pre_kick_euclid(steepest),
    };
    ext.steps += 1;
    state.stepped = true;
    crate::vecops::axpy(state.dt, steepest.view(), &mut state.vel);
    mix_toward(state, steepest, mix);
    dx.scaled_add(state.dt, &state.vel);
    Ok(dx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array1, ArrayView1, array};

    #[test]
    fn v1_first_step_follows_the_force() {
        let mut state = FireState::new(FireKind::V1, 2, 0.2);
        let force = array![1.0, 0.0];
        let dx = fire_displacement(&mut state, &force);
        assert!(dx[0] > 0.0);
        assert!(dx[1].abs() < 1e-15);
    }

    #[test]
    fn a_clamped_move_shrinks_the_velocity_by_the_same_ratio() {
        let mut state = FireState::new(FireKind::V2, 2, 0.1);
        let force = array![1000.0, 0.0];
        let dx = fire_displacement(&mut state, &force);
        let taken = &dx * 0.01;
        fire_rescale_velocity(&mut state, &dx, &taken);
        for i in 0..2 {
            assert!(
                (state.vel[i] * state.dt - taken[i]).abs() <= 1e-12 * taken[i].abs().max(1.0),
                "vel {} dt {} taken {}",
                state.vel[i],
                state.dt,
                taken[i]
            );
        }
        let before = state.vel.clone();
        fire_rescale_velocity(&mut state, &taken, &taken);
        assert_eq!(state.vel, before);
    }

    #[test]
    fn guenole_uphill_steps_back_half_a_step() {
        let (mut state, mut ext) = guenole2020(2, 0.2);
        ext.steps = ext.n_delay;
        state.vel = array![1.0, 0.0];
        state.alpha = 0.05;
        let force = array![-1.0, 0.5];
        let dx = fire2_displacement(&mut state, &mut ext, &force).expect("within vdfmax");
        assert!((state.dt - 0.1).abs() < 1e-15);
        assert!((state.alpha - 0.25).abs() < 1e-15);
        let want = [-0.05 - 0.01, 0.005];
        for i in 0..2 {
            assert!(
                (dx[i] - want[i]).abs() < 1e-15,
                "{i}: {} vs {}",
                dx[i],
                want[i]
            );
            assert!((state.vel[i] - 0.1 * force[i]).abs() < 1e-15);
        }
    }

    #[test]
    fn guenole_initial_delay_and_dt_floor_hold_dt() {
        let force = array![-1.0, 0.0];
        let (mut state, mut ext) = guenole2020(2, 0.2);
        state.vel = array![1.0, 0.0];
        state.alpha = 0.05;
        let _ = fire2_displacement(&mut state, &mut ext, &force).expect("within vdfmax");
        assert!((state.dt - 0.2).abs() < 1e-15, "the delay shrank dt");
        assert!((state.alpha - 0.05).abs() < 1e-15, "the delay reset alpha");
        ext.steps = ext.n_delay;
        state.dt = 1.5 * ext.dt_min;
        state.vel = array![1.0, 0.0];
        let _ = fire2_displacement(&mut state, &mut ext, &force).expect("within vdfmax");
        assert!(
            (state.dt - 1.5 * ext.dt_min).abs() < 1e-15,
            "dt went under dt_min"
        );
    }

    #[test]
    fn guenole_downhill_mixes_after_the_kick() {
        let (mut state, mut ext) = guenole2020(2, 0.1);
        state.vel = array![1.0, 0.0];
        let f = array![0.0, 1.0];
        let dx = fire2_displacement(&mut state, &mut ext, &f).expect("within vdfmax");
        assert!((dx[0] + 0.05).abs() < 1e-15 && (dx[1] - 0.01).abs() < 1e-15);
        let dx = fire2_displacement(&mut state, &mut ext, &f).expect("within vdfmax");
        assert!(dx[0].abs() < 1e-15 && (dx[1] - 0.02).abs() < 1e-15, "{dx}");
        assert_eq!(state.n_pos, 1);
    }

    #[test]
    fn an_out_of_range_alpha_never_lengthens_the_velocity() {
        for a in [2.0, -1.0, f64::NAN] {
            let mut state = FireState::new(FireKind::V1, 2, 0.1);
            state.vel = array![1.0, 0.0];
            state.alpha = a;
            mix_velocity(&mut state, &array![0.0, 3.0]);
            assert!(
                l2(&state.vel) <= 1.0 + 1e-15,
                "alpha {a}: {}",
                l2(&state.vel)
            );
        }
    }

    #[test]
    fn uphill_power_resets_velocity() {
        let mut state = FireState::new(FireKind::V2, 2, 0.2);
        state.vel = array![1.0, 0.0];
        let force = array![-1.0, 0.0];
        let _ = fire_displacement(&mut state, &force);
        assert_eq!(state.n_pos, 0);
        assert!((state.alpha - state.alpha_start).abs() < 1e-15);
    }

    /// A force orthogonal to the velocity has power zero. The released
    /// adapt treats that as uphill and clears the velocity.
    #[test]
    fn v1_zero_power_resets_the_velocity() {
        let mut state = FireState::new(FireKind::V1, 2, 0.1);
        state.vel = array![0.0, 1.0];
        fire_after_v1(&mut state, &array![1.0, 0.0]);
        assert_eq!(state.n_pos, 0);
        assert_eq!(state.vel, array![0.0, 0.0]);
    }

    #[test]
    fn v1_power_uses_the_physical_force() {
        let mut state = FireState::new(FireKind::V1, 2, 0.1);
        state.vel = array![1.0, 0.0];
        state.n_pos = 6;
        let raw = array![1.0, 0.0];
        let steepest = array![0.0, 4.0];
        fire_after_v1_metric(&mut state, &raw, &steepest, None);
        assert!(state.vel[0] > 0.0, "velocity was reset: {}", state.vel);
        assert!(state.vel[1] > 0.0, "mix missed the metric direction");
        assert!(state.dt > 0.1, "downhill step did not grow dt");
    }

    #[test]
    fn the_metric_mix_matches_p_norms() {
        let mut state = FireState::new(FireKind::V1, 2, 0.1);
        state.vel = array![1.0, 0.0];
        state.alpha = 0.1;
        let steepest = array![0.0, 0.1];
        fire_after_v1_metric(
            &mut state,
            &array![1.0, 0.0],
            &steepest,
            Some(FireMix {
                vel: 1.0,
                direction: 1.0,
            }),
        );
        assert!((state.vel[0] - 0.9).abs() < 1e-12);
        assert!((state.vel[1] - 0.01).abs() < 1e-12);
    }

    #[test]
    fn table_1_vdfmax_stops_on_the_step_past_2000() {
        let (mut state, mut ext) = guenole2020(1, 0.1);
        assert_eq!(ext.n_neg_max, 2_000);
        let force = array![-1.0];
        for i in 1..=2_000 {
            state.vel[0] = 1.0;
            fire2_displacement(&mut state, &mut ext, &force).expect("within vdfmax");
            assert_eq!(ext.n_neg, i);
        }
        state.vel[0] = 1.0;
        let dt = state.dt;
        let alpha = state.alpha;
        assert!(matches!(
            fire2_displacement(&mut state, &mut ext, &force),
            Err(crate::Error::FireStalled { .. })
        ));
        assert_eq!(ext.n_neg, 2_001);
        assert_eq!(state.dt, dt);
        assert_eq!(state.alpha, alpha);
        assert_eq!(state.vel[0], 1.0);
    }

    #[test]
    fn vdfmax_stops_before_the_half_step_and_positive_power_resets() {
        let (mut state, mut ext) = guenole2020(1, 0.2);
        ext.n_neg_max = 1;
        ext.steps = ext.n_delay;
        state.vel[0] = 1.0;
        state.alpha = 0.05;
        let up = array![-1.0];
        let dx = fire2_displacement(&mut state, &mut ext, &up).expect("first uphill step");
        assert_eq!(ext.n_neg, 1);
        assert!(dx[0].is_finite());
        state.vel[0] = 1.0;
        state.alpha = 0.05;
        let dt = state.dt;
        assert!(matches!(
            fire2_displacement(&mut state, &mut ext, &up),
            Err(crate::Error::FireStalled { .. })
        ));
        assert_eq!(ext.n_neg, 2);
        assert_eq!(state.dt, dt);
        assert_eq!(state.alpha, 0.05);
        assert_eq!(state.vel[0], 1.0);
        let _ = fire2_displacement(&mut state, &mut ext, &array![1.0]).expect("downhill");
        assert_eq!(ext.n_neg, 0);
    }

    #[test]
    fn prepare_rolls_an_uphill_default_step_back_without_an_early_shrink() {
        let mut state = FireState::new(FireKind::V2, 2, 0.2);
        state.vel = array![1.0, 0.0];
        let force = array![-1.0, 0.0];
        let FirePreparation::Rollback(correction) = fire_prepare_v2(&mut state, &force) else {
            panic!("expected rollback");
        };
        let mut dx = Array1::zeros(2);
        fire_displacement_into(&mut state, &force, &mut dx);
        assert_eq!(state.n_pos, 0);
        assert!((state.alpha - state.alpha_start).abs() < 1e-15);
        assert!((state.dt - 0.2).abs() < 1e-15);
        assert!((correction[0] + 0.1).abs() < 1e-15);
        assert!((dx[0] + 0.04).abs() < 1e-15);
    }

    #[test]
    fn v2_delays_the_first_shrink() {
        let mut state = FireState::new(FireKind::V2, 1, 0.1);
        state.steps = 4;
        state.vel[0] = 1.0;
        let _ = fire_prepare_v2(&mut state, &array![-1.0]);
        assert!((state.dt - 0.05).abs() < 1e-15);
    }

    #[test]
    fn v2_metric_mixes_after_the_steepest_kick() {
        let mut state = FireState::new(FireKind::V2, 2, 0.2);
        state.vel = array![1.0, 0.0];
        let raw = array![1.0, 0.0];
        assert!(matches!(
            fire_prepare_v2(&mut state, &raw),
            FirePreparation::Ready
        ));
        let steepest = array![0.0, 2.0];
        let mut seen = array![0.0, 0.0];
        let dx = fire_displacement_metric(&mut state, &raw, &steepest, |vel| {
            seen.assign(vel);
            Some(FireMix {
                vel: 1.0,
                direction: 2.0,
            })
        });
        assert!((seen[0] - 1.0).abs() < 1e-15 && (seen[1] - 0.4).abs() < 1e-15);
        assert!((dx[0] - 0.18).abs() < 1e-15, "dx={dx:?}");
        assert!((dx[1] - 0.092).abs() < 1e-15, "dx={dx:?}");
        assert_eq!(state.steps, 1);
    }

    fn kick_then_mix(v: [f64; 2], f: [f64; 2], dt: f64, alpha: f64, pre: bool) -> [f64; 2] {
        let posted = [v[0] + dt * f[0], v[1] + dt * f[1]];
        let src = if pre { v } else { posted };
        let vn = (src[0] * src[0] + src[1] * src[1]).sqrt();
        let fnorm = (f[0] * f[0] + f[1] * f[1]).sqrt();
        let scale = alpha * vn / fnorm;
        [
            (1.0 - alpha) * posted[0] + scale * f[0],
            (1.0 - alpha) * posted[1] + scale * f[1],
        ]
    }

    #[test]
    fn pre_kick_mix_reads_the_velocity_before_the_kick() {
        let force = array![1.0, 1.0];
        let mut off = FireState::new(FireKind::V2, 2, 0.1);
        off.set_preset(FirePreset::Guenole2020);
        off.vel = array![1.0, 0.0];
        let mut on = off.clone();
        assert!(!on.mix_pre_kick());
        on.set_mix_pre_kick(true);
        on.set_preset(FirePreset::Guenole2020);
        assert!(on.mix_pre_kick());
        on.vel = array![1.0, 0.0];
        let mut seen = array![0.0, 0.0];
        let dx = fire_displacement_metric(&mut on, &force, &force, |vel| {
            seen.assign(vel);
            Some(FireMix {
                vel: l2(vel),
                direction: l2(&force),
            })
        });
        assert_eq!(seen, array![1.0, 0.0]);
        let want = kick_then_mix([1.0, 0.0], [1.0, 1.0], 0.1, 0.25, true);
        let post = kick_then_mix([1.0, 0.0], [1.0, 1.0], 0.1, 0.25, false);
        assert!((want[0] - post[0]).abs() > 1e-6 || (want[1] - post[1]).abs() > 1e-6);
        for i in 0..2 {
            assert!((on.vel[i] - want[i]).abs() <= 1e-15, "{}", on.vel);
            assert!((dx[i] - 0.1 * want[i]).abs() <= 1e-15, "{dx}");
        }
        let mut dx_off = Array1::zeros(2);
        fire_displacement_into(&mut off, &force, &mut dx_off);
        for i in 0..2 {
            assert!((off.vel[i] - post[i]).abs() <= 1e-15, "{}", off.vel);
        }
        let mut plain = FireState::new(FireKind::V2, 2, 0.1);
        plain.set_preset(FirePreset::Guenole2020);
        plain.set_mix_pre_kick(false);
        plain.vel = array![1.0, 0.0];
        let mut dx_plain = Array1::zeros(2);
        fire_displacement_into(&mut plain, &force, &mut dx_plain);
        assert_eq!(plain.vel, off.vel);
        assert_eq!(dx_plain, dx_off);
    }

    #[test]
    fn pre_kick_norm_leaves_a_kick_from_rest_unchanged() {
        let force = array![1.0, -2.0];
        let mut off = FireState::new(FireKind::V2, 2, 0.1);
        off.set_preset(FirePreset::Guenole2020);
        let mut on = off.clone();
        on.set_mix_pre_kick(true);
        let mut dx_off = Array1::zeros(2);
        let mut dx_on = Array1::zeros(2);
        fire_displacement_into(&mut off, &force, &mut dx_off);
        fire_displacement_into(&mut on, &force, &mut dx_on);
        assert_eq!(dx_off, dx_on);
        assert_eq!(off.vel, on.vel);
        let (mut pub_off, mut ext_off) = guenole2020(2, 0.1);
        let (mut pub_on, mut ext_on) = guenole2020(2, 0.1);
        pub_on.set_mix_pre_kick(true);
        let a = fire2_displacement(&mut pub_off, &mut ext_off, &force).unwrap();
        let b = fire2_displacement(&mut pub_on, &mut ext_on, &force).unwrap();
        assert_eq!(a, b);
        assert_eq!(pub_off.vel, pub_on.vel);
    }

    #[test]
    fn published_pre_kick_norm_uses_the_velocity_before_the_kick() {
        let force = array![1.0, 1.0];
        let (mut off, mut ext_off) = guenole2020(2, 0.1);
        off.vel = array![1.0, 0.0];
        let (mut on, mut ext_on) = guenole2020(2, 0.1);
        on.set_mix_pre_kick(true);
        on.vel = array![1.0, 0.0];
        let dx_off = fire2_displacement(&mut off, &mut ext_off, &force).unwrap();
        let dx_on = fire2_displacement(&mut on, &mut ext_on, &force).unwrap();
        let pre = kick_then_mix([1.0, 0.0], [1.0, 1.0], 0.1, 0.25, true);
        let post = kick_then_mix([1.0, 0.0], [1.0, 1.0], 0.1, 0.25, false);
        assert!((pre[0] - post[0]).abs() > 1e-6 || (pre[1] - post[1]).abs() > 1e-6);
        for i in 0..2 {
            assert!((on.vel[i] - pre[i]).abs() <= 1e-15, "{}", on.vel);
            assert!((dx_on[i] - 0.1 * pre[i]).abs() <= 1e-15, "{dx_on}");
            assert!((off.vel[i] - post[i]).abs() <= 1e-15, "{}", off.vel);
            assert!((dx_off[i] - 0.1 * post[i]).abs() <= 1e-15, "{dx_off}");
        }
    }

    #[test]
    fn a_declined_metric_mix_uses_the_pre_kick_norm() {
        let mut state = FireState::new(FireKind::V2, 2, 0.1);
        state.set_preset(FirePreset::Guenole2020);
        state.set_mix_pre_kick(true);
        state.vel = array![1.0, 0.0];
        let force = array![1.0, 1.0];
        let dx = fire_displacement_metric(&mut state, &force, &force, |_| None);
        let want = kick_then_mix([1.0, 0.0], [1.0, 1.0], 0.1, 0.25, true);
        for i in 0..2 {
            assert!((state.vel[i] - want[i]).abs() <= 1e-15, "{}", state.vel);
            assert!((dx[i] - 0.1 * want[i]).abs() <= 1e-15, "{dx}");
        }
    }

    #[test]
    fn a_metric_kick_from_rest_keeps_the_post_kick_norm() {
        let force = array![1.0, -2.0];
        let metric = |vel: &Array1<f64>| {
            Some(FireMix {
                vel: 2.0 * l2(vel),
                direction: 2.0 * l2(&array![1.0, -2.0]),
            })
        };
        let mut off = FireState::new(FireKind::V2, 2, 0.1);
        off.set_preset(FirePreset::Guenole2020);
        let mut on = off.clone();
        on.set_mix_pre_kick(true);
        let dx_off = fire_displacement_metric(&mut off, &force, &force, metric);
        let dx_on = fire_displacement_metric(&mut on, &force, &force, metric);
        assert_eq!(dx_on, dx_off);
        assert_eq!(on.vel, off.vel);
        for i in 0..2 {
            assert!((dx_on[i] - 0.01 * force[i]).abs() <= 1e-15, "{dx_on}");
        }
    }

    #[test]
    fn a_supplied_mix_is_kept_on_the_published_step() {
        let force = array![1.0, 1.0];
        let given = FireMix {
            vel: 4.0,
            direction: 2.0,
        };
        let posted = [1.1, 0.1];
        let alpha = 0.25;
        let scale = alpha * given.vel / given.direction;
        let want = [
            (1.0 - alpha) * posted[0] + scale * force[0],
            (1.0 - alpha) * posted[1] + scale * force[1],
        ];
        let pre = kick_then_mix([1.0, 0.0], [1.0, 1.0], 0.1, alpha, true);
        let post = kick_then_mix([1.0, 0.0], [1.0, 1.0], 0.1, alpha, false);
        for on in [false, true] {
            let (mut state, mut ext) = guenole2020(2, 0.1);
            if on {
                state.set_mix_pre_kick(true);
            }
            state.vel = array![1.0, 0.0];
            let dx = fire2_displacement_metric(&mut state, &mut ext, &force, &force, Some(given))
                .unwrap();
            for i in 0..2 {
                assert!(
                    (state.vel[i] - want[i]).abs() <= 1e-15,
                    "on={on} {}",
                    state.vel
                );
                assert!((dx[i] - 0.1 * want[i]).abs() <= 1e-15, "on={on} {dx}");
                assert!((want[i] - pre[i]).abs() > 1e-8);
                assert!((want[i] - post[i]).abs() > 1e-8);
            }
        }
    }

    #[test]
    fn v2_stops_before_the_shrink_and_the_half_step() {
        let mut state = FireState::new(FireKind::V2, 1, 0.1);
        state.set_preset(FirePreset::Guenole2020);
        state.n_neg = state.n_neg_max;
        state.steps = state.n_min;
        state.vel[0] = 1.0;
        state.alpha = 0.05;
        let dt = state.dt;
        assert!(matches!(
            fire_prepare_v2(&mut state, &array![-1.0]),
            FirePreparation::Stalled
        ));
        assert_eq!(state.n_neg, state.n_neg_max + 1);
        assert_eq!(state.dt, dt);
        assert_eq!(state.alpha, 0.05);
        assert_eq!(state.vel[0], 1.0);
    }

    #[test]
    fn guenole_preset_initial_delay_does_not_shrink_or_reset_alpha() {
        let mut state = FireState::new(FireKind::V2, 1, 0.2);
        state.set_preset(FirePreset::Guenole2020);
        state.vel[0] = 1.0;
        state.alpha = 0.05;
        let FirePreparation::Rollback(correction) = fire_prepare_v2(&mut state, &array![-1.0])
        else {
            panic!("expected the half-step");
        };
        assert!((state.dt - 0.2).abs() < 1e-15);
        assert!((state.alpha - 0.05).abs() < 1e-15);
        assert_eq!(state.vel[0], 0.0);
        assert!((correction[0] + 0.1).abs() < 1e-15);
    }

    #[test]
    fn guenole_preset_carries_table_1_and_skips_a_shrink_past_dt_min() {
        let mut state = FireState::new(FireKind::V2, 1, 1.0);
        state.set_preset(FirePreset::Guenole2020);
        assert_eq!((state.dt_max, state.dt_min, state.n_min), (10.0, 0.02, 20));
        assert_eq!((state.alpha, state.f_inc, state.f_dec), (0.25, 1.1, 0.5));
        assert_eq!((state.f_alpha, state.n_neg_max), (0.99, 2_000));
        for (preset, dt) in [
            (FirePreset::Guenole2020, 0.03),
            (FirePreset::Default, 0.015),
        ] {
            state.set_preset(preset);
            state.steps = state.n_min;
            state.dt = 0.03;
            state.vel[0] = 1.0;
            let _ = fire_prepare_v2(&mut state, &array![-1.0]);
            assert_eq!(state.dt, dt, "{preset:?}");
        }
    }

    fn gamma(m: f64) -> f64 {
        let u = f64::EPSILON / 2.0;
        m * u / (1.0 - m * u)
    }

    fn vel_tol(state: &FireState, kick: f64) -> f64 {
        let k = (state.n_pos + 1) as f64;
        let c = 1.0 / (1.0 - (1.0 - state.alpha).powf(k));
        let (c, bias) = if state.abc {
            (c, gamma((c - 1.0) * (k + 2.0) + 3.0))
        } else {
            (1.0, 0.0)
        };
        2.0 * (gamma(14.0) + bias) * c * kick
    }

    #[test]
    fn abc_divides_the_mix_by_its_bias() {
        let mut state = FireState::new(FireKind::V2, 2, 0.1);
        state.set_preset(FirePreset::Guenole2020);
        state.abc = true;
        state.vel = array![1.0, 0.0];
        let force = array![1.0, 1.0];
        let ready = fire_prepare_v2(&mut state, &force);
        assert!(matches!(ready, FirePreparation::Ready) && state.n_pos == 1);
        let mut dx = Array1::zeros(2);
        fire_displacement_into(&mut state, &force, &mut dx);
        let (mix, scale) = (0.25 * 0.61_f64.sqrt(), 1.0 / (1.0 - 0.75 * 0.75));
        let want = [(0.75 * 1.1 + mix) * scale, (0.75 * 0.1 + mix) * scale];
        let tol = vel_tol(&state, 1.22_f64.sqrt());
        for k in 0..2 {
            assert!((state.vel[k] - want[k]).abs() <= tol, "{}", state.vel);
            assert!((dx[k] - 0.1 * want[k]).abs() <= 0.1 * tol + gamma(1.0) * dx[k]);
        }
        let dx = fire_clip_components(&mut state, 0.2);
        assert_eq!((state.vel[0], dx[0]), (2.0, 0.2));
    }

    fn rosenbrock(x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        let (mut e, mut g) = (0.0, Array1::zeros(x.len()));
        for i in 0..x.len() - 1 {
            let t = x[i + 1] - x[i] * x[i];
            let u = 1.0 - x[i];
            e += 100.0 * t * t + u * u;
            g[i] += -400.0 * x[i] * t - 2.0 * u;
            g[i + 1] += 200.0 * t;
        }
        (e, g)
    }

    fn ase_step(state: &mut FireState, x: &mut Array1<f64>, cap: f64) -> (f64, Array1<f64>) {
        let mut force = -rosenbrock(x.view()).1;
        if let FirePreparation::Rollback(c) = fire_prepare_v2(state, &force) {
            *x += &c;
            force = -rosenbrock(x.view()).1;
        }
        let kick = l2(&(&state.vel + &(&force * state.dt)));
        let mut dx = Array1::zeros(x.len());
        fire_displacement_into(state, &force, &mut dx);
        let dx = if state.abc {
            fire_clip_components(state, cap)
        } else {
            dx
        };
        (kick, dx)
    }

    #[test]
    fn guenole_steps_reproduce_ase_fire2_from_its_state() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/ase_fire2_rosenbrock.txt"
        );
        let text = std::fs::read_to_string(path).unwrap();
        let mut rows = text.lines().filter(|l| !l.starts_with('#')).map(|l| {
            let row = l.split_whitespace().filter_map(|t| t.parse().ok());
            row.collect::<Vec<f64>>()
        });
        let head = rows.next().unwrap();
        let (dt, fmax, cap) = (head[0], head[1], head[2]);
        while let Some(run) = rows.next() {
            let (abc, steps) = (run[0] == 1.0, run[1] as usize);
            let mut state = FireState::new(FireKind::V2, 3, dt);
            state.set_preset(FirePreset::Guenole2020);
            state.abc = abc;
            let mut free = state.clone();
            let control = crate::Control {
                maxiter: steps,
                gtol: fmax,
                istep: dt,
                maxmove: abc.then_some(cap),
                ..Default::default()
            };
            let mut solver =
                crate::Solver::new(crate::Method::Fire { kind: FireKind::V2 }, control, 3);
            solver.set_fire_preset(FirePreset::Guenole2020).unwrap();
            solver.set_fire_abc(abc).unwrap();
            let obj = crate::Oracle::unbounded(3, rosenbrock);
            let mut x = array![-1.2, 1.0, -1.2];
            let (mut y, mut z) = (x.clone(), x.clone());
            let mut norm = f64::INFINITY;
            for step in 0..steps {
                let want = rows.next().unwrap();
                let (kick, dx) = ase_step(&mut state, &mut x, cap);
                let same = (state.dt, state.alpha, state.n_pos as f64);
                assert_eq!(same, (want[6], want[7], want[8]), "abc={abc} step {step}");
                let tol_v = vel_tol(&state, kick);
                for i in 0..3 {
                    let tol_x = state.dt * tol_v + 2.0 * gamma(2.0) * (x[i].abs() + dx[i].abs());
                    assert!(
                        (state.vel[i] - want[3 + i]).abs() <= tol_v,
                        "abc={abc} step {step}"
                    );
                    assert!(
                        (x[i] + dx[i] - want[i]).abs() <= tol_x,
                        "abc={abc} step {step}"
                    );
                    x[i] = want[i];
                    state.vel[i] = want[3 + i];
                }
                if norm >= fmax {
                    let (_, d) = ase_step(&mut free, &mut y, cap);
                    y += &d;
                    norm = solver.step(&obj, &mut z).unwrap().grad_norm;
                    assert_eq!(y, z, "abc={abc} step {step}");
                }
            }
        }
    }

    #[test]
    fn alpha_zero_mixes_by_multiplication_and_does_not_grow() {
        let mut state = FireState::new(FireKind::V2, 2, 0.1);
        let zero = FireConfig::ase()
            .with_dt(0.1)
            .with_dt_max(1.0)
            .with_n_min(0)
            .with_alpha(0.0)
            .with_f_alpha(0.99);
        state.apply_config(&zero);
        assert_eq!((state.alpha, state.alpha_start), (0.0, 0.0));
        state.apply_config(&FireConfig::ase().with_alpha(1.0));
        assert_eq!(state.alpha, 0.0, "one is outside [0, 1)");
        state.apply_config(&FireConfig::ase().with_alpha(-0.2));
        assert_eq!(state.alpha, 0.0, "a negative alpha stays out");
        state.apply_config(&zero);

        state.vel = array![1.0, 0.0];
        let force = array![1.0, 0.0];
        assert!(matches!(
            fire_prepare_v2(&mut state, &force),
            FirePreparation::Ready
        ));
        assert_eq!(state.alpha, 0.0);
        assert!((state.dt - 0.11).abs() < 1e-15, "dt {}", state.dt);
        let kicked = &state.vel + &force * state.dt;
        let mut dx = Array1::zeros(2);
        fire_displacement_into(&mut state, &force, &mut dx);
        for i in 0..2 {
            assert!(
                (state.vel[i] - kicked[i]).abs() < 1e-12,
                "mix changed a zero-alpha velocity: {}",
                state.vel
            );
        }
        assert!(dx.iter().all(|v| v.is_finite()));
        assert_eq!(state.alpha, 0.0);

        state.vel = array![-1.0, 0.0];
        let _ = fire_prepare_v2(&mut state, &force);
        assert_eq!(state.alpha, 0.0);
        assert!(state.vel.iter().all(|v| *v == 0.0));

        let (mut published, mut ext) = guenole2020(2, 0.1);
        published.apply_config(&zero);
        ext.n_delay = 0;
        ext.initial_delay = false;
        published.vel = array![1.0, 0.0];
        let before = published.vel.clone();
        let step = fire2_displacement(&mut published, &mut ext, &force).unwrap();
        let want = &before + &force * 0.11;
        assert_eq!(published.alpha, 0.0);
        assert!((published.dt - 0.11).abs() < 1e-15, "dt {}", published.dt);
        for i in 0..2 {
            assert!(
                (published.vel[i] - want[i]).abs() < 1e-12,
                "{}",
                published.vel
            );
            assert!((step[i] - published.dt * want[i]).abs() < 1e-12);
        }
        published.vel = array![-1.0, 0.0];
        let _ = fire2_displacement(&mut published, &mut ext, &force).unwrap();
        assert_eq!(published.alpha, 0.0);
        assert!(published.vel.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn ase_config_caps_the_time_step_at_one() {
        let mut state = FireState::new(FireKind::V1, 3, 0.1);
        assert!((state.dt_max - 0.25).abs() < 1e-15);
        state.apply_config(&FireConfig::ase());
        assert!((state.dt - 0.1).abs() < 1e-15);
        assert!((state.dt_max - 1.0).abs() < 1e-15);
        assert_eq!(state.n_min, 5);
        assert!((state.f_alpha - 0.99).abs() < 1e-15);
    }

    #[test]
    fn guenole_config_rescales_the_time_step_floor() {
        let dt = 0.03125;
        let mut state = FireState::new(FireKind::V2, 1, 1.0);
        state.set_preset(FirePreset::Guenole2020);
        assert_eq!(state.dt_min, 0.02);
        state.apply_config(
            &FireConfig::ase()
                .with_dt(dt)
                .with_dt_max(1.0)
                .with_n_min(0)
                .with_f_dec(0.5)
                .with_alpha(0.25),
        );
        assert_eq!(state.dt_start, dt);
        assert_eq!(state.dt_min, 0.02 * dt);
        assert_eq!(state.dt_max, 1.0);
        state.vel[0] = 1.0;
        let _ = fire_prepare_v2(&mut state, &array![-1.0]);
        assert_eq!(state.dt, dt * 0.5);

        let near_floor = 1.5 * state.dt_min;
        state.dt = near_floor;
        state.vel[0] = 1.0;
        let _ = fire_prepare_v2(&mut state, &array![-1.0]);
        assert_eq!(state.dt, near_floor);

        let saved = state.checkpoint();
        state.dt = dt;
        state.dt_max = 0.25;
        state.restore(saved);
        assert_eq!(state.dt, near_floor);
        assert_eq!(state.dt_min, 0.02 * dt);
        assert_eq!(state.dt_max, 1.0);

        state.dt_max = 0.25;
        state.reset();
        assert_eq!(state.dt_min, 0.02 * dt);
        assert_eq!(state.dt_start, dt);
        assert_eq!(state.dt_max, 1.0);

        let floor = state.dt_min;
        let held = state.dt;
        state.apply_config(&FireConfig::ase().with_dt(0.0).with_dt_max(4.0));
        assert_eq!(state.dt_min, floor);
        assert_eq!(state.dt, held);
        assert_eq!(state.dt_start, dt);
        assert_eq!(state.dt_max, 4.0);
        state.apply_config(&FireConfig::ase().with_dt(f64::NAN).with_dt_max(4.0));
        assert_eq!(state.dt_min, floor);
        assert_eq!(state.dt_start, dt);

        let mut plain = FireState::new(FireKind::V2, 1, 1.0);
        let default_floor = plain.dt_min;
        plain.apply_config(
            &FireConfig::ase()
                .with_dt(dt)
                .with_dt_max(1.0)
                .with_n_min(0)
                .with_f_dec(0.5),
        );
        assert_eq!(plain.preset(), FirePreset::Default);
        assert_eq!(plain.dt_min, default_floor);
        plain.dt = 1.0 / 1024.0;
        plain.vel[0] = 1.0;
        let _ = fire_prepare_v2(&mut plain, &array![-1.0]);
        assert_eq!(plain.dt, 0.5 / 1024.0);
    }

    #[test]
    fn checkpoint_and_reset_restore_the_configured_dt_max() {
        let mut state = FireState::new(FireKind::V2, 1, 0.1);
        state.apply_config(&FireConfig::ase().with_dt_max(4.0));
        let saved = state.checkpoint();
        state.dt_max = 0.5;
        state.restore(saved);
        assert_eq!(state.dt_max, 4.0);
        state.dt_max = 0.25;
        state.reset();
        assert_eq!(state.dt_max, 4.0);
    }

    #[test]
    fn two_step_overshoot_cap_is_opt_in_and_uses_the_pre_shrink_dt() {
        let mut plain = FireState::new(FireKind::V2, 1, 0.8);
        plain.set_preset(FirePreset::Guenole2020);
        plain.steps = plain.n_min;
        plain.n_pos = 1;
        plain.vel[0] = 1.0;
        let mut capped = plain.clone();
        capped.apply_config(
            &FireConfig::ase()
                .with_dt(0.8)
                .with_dt_max(8.0)
                .with_n_min(20)
                .with_cap_two_step_overshoot(true),
        );
        capped.steps = capped.n_min;
        capped.n_pos = 1;
        capped.vel[0] = 1.0;
        let force = array![-1.0];
        let mut direct_plain = plain.clone();
        let mut direct_capped = capped.clone();

        let _ = fire_prepare_v2(&mut plain, &force);
        let _ = fire_prepare_v2(&mut capped, &force);

        assert_eq!(plain.dt_max, 8.0);
        assert_eq!(capped.dt_max, 0.8);
        assert_eq!(capped.dt, 0.4);

        let mut plain_ext = Fire2Extras::new(0.8);
        plain_ext.steps = plain_ext.n_delay;
        let mut capped_ext = plain_ext.clone();
        let _ = fire2_displacement(&mut direct_plain, &mut plain_ext, &force).unwrap();
        let _ = fire2_displacement(&mut direct_capped, &mut capped_ext, &force).unwrap();
        assert_eq!(direct_plain.dt_max, 8.0);
        assert_eq!(direct_capped.dt_max, 0.8);
        assert_eq!(direct_capped.dt, 0.4);
    }

    #[test]
    fn opt_in_two_step_cap_stops_sawtooth_cycle() {
        // Stiff optical mode (lambda = 14) coupled with a slow acoustic mode
        // (lambda = 0.04) at dt0 = 0.1. Uncapped dt_max = 1.0 grows past
        // 2 / sqrt(14) = 0.5345, shrinks once to ~0.20 > 0.618 / sqrt(14) = 0.165,
        // overshoots on the second step from rest (prev_n_pos == 1), and
        // repeats a 37-step sawtooth cycle. Capping dt_max at that second
        // reset keeps dt below the stability ceiling.
        let stiff_soft = |x: ArrayView1<f64>| -> (f64, Array1<f64>) {
            let e = 7.0 * x[0] * x[0] + 0.02 * x[1] * x[1];
            let g = array![14.0 * x[0], 0.04 * x[1]];
            (e, g)
        };
        let tol = 1.0 / 1_000_000.0;
        let control = crate::Control::default()
            .with_maxiter(600)
            .with_gtol(tol)
            .with_istep(0.1);
        let mut solver = crate::Solver::new(crate::Method::Fire { kind: FireKind::V2 }, control, 2);
        solver.set_fire_preset(FirePreset::Guenole2020).unwrap();
        solver
            .set_fire_config(
                FireConfig::ase()
                    .with_dt(0.1)
                    .with_dt_max(1.0)
                    .with_n_min(20)
                    .with_alpha(0.25)
                    .with_cap_two_step_overshoot(true),
            )
            .unwrap();
        solver.set_atom_maxmove(0.1);
        solver.start_fire_trace();
        let obj = crate::Oracle::unbounded(2, stiff_soft);
        let mut x = array![0.02, 0.05];
        let mut steps = 0;
        for _ in 0..600 {
            steps += 1;
            let rep = solver.step(&obj, &mut x).unwrap();
            if rep.grad_norm < tol {
                break;
            }
        }
        let trace = solver.take_fire_trace();
        assert_eq!(trace.len(), steps);
        assert!(
            steps < 260,
            "sawtooth cycle was not stopped: took {steps} steps (last trace {:?})",
            trace.last()
        );
        assert!(
            trace.last().unwrap().half_step_backs <= 10,
            "too many half-step-backs: {}",
            trace.last().unwrap().half_step_backs
        );
    }

    #[test]
    fn unclipped_guenole_move_with_atom_cap_leaves_velocity_and_clip_count_intact() {
        let shift = 72.0;
        let quad = move |x: ArrayView1<f64>| -> (f64, Array1<f64>) {
            let d0 = x[0] - shift;
            let d1 = x[1] - shift;
            let d2 = x[2] - shift;
            (0.5 * (d0 * d0 + d1 * d1 + d2 * d2), array![d0, d1, d2])
        };
        let control = crate::Control::default()
            .with_maxiter(10)
            .with_gtol(0.0)
            .with_istep(0.1);
        let mut capped = crate::Solver::new(
            crate::Method::Fire { kind: FireKind::V2 },
            control.clone(),
            3,
        );
        capped.set_fire_preset(FirePreset::Guenole2020).unwrap();
        capped.set_atom_maxmove(0.1);
        capped.start_fire_trace();

        let mut uncapped =
            crate::Solver::new(crate::Method::Fire { kind: FireKind::V2 }, control, 3);
        uncapped.set_fire_preset(FirePreset::Guenole2020).unwrap();
        uncapped.start_fire_trace();

        let obj = crate::Oracle::unbounded(3, quad);
        let delta = 1.0 / 10_000_000.0;
        let mut x_cap = array![shift + delta, shift - delta, shift + 0.5 * delta];
        let mut x_uncap = x_cap.clone();
        for _ in 0..8 {
            capped.step(&obj, &mut x_cap).unwrap();
            uncapped.step(&obj, &mut x_uncap).unwrap();
            assert_eq!(x_cap, x_uncap);
        }
        let trace = capped.take_fire_trace();
        assert_eq!(trace.len(), 8);
        assert_eq!(trace.last().unwrap().clipped_moves, 0);
    }

    #[test]
    fn non_finite_coordinates_do_not_register_as_clipped_moves() {
        let finite_a = array![1.0, 2.0];
        let finite_b = array![0.5, 2.0];
        let nan_vec = array![f64::NAN, 2.0];
        let inf_vec = array![f64::INFINITY, 2.0];
        assert!(fire_move_clipped(&finite_b, &finite_a));
        assert!(!fire_move_clipped(&finite_a, &finite_a));
        assert!(!fire_move_clipped(&nan_vec, &nan_vec));
        assert!(!fire_move_clipped(&finite_b, &nan_vec));
        assert!(!fire_move_clipped(&nan_vec, &finite_a));
        assert!(!fire_move_clipped(&inf_vec, &finite_a));

        let mut state = FireState::new(FireKind::V2, 2, 0.1);
        state.vel = array![f64::NAN, 10.0];
        assert!(!fire_abc_clipped(&state, 0.1));
        let dx = fire_clip_components(&mut state, 0.1);
        assert!(dx[0].is_nan());
    }
}
