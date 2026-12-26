//! Drivers that keep the gradient in a caller-owned buffer.
//!
//! [`Solver::run_fill`] is the minimization used when the potential can
//! write `g` into storage that outlives one evaluation. The eOn cap and
//! the default Euclidean FIRE step do not allocate inside the loop.

use std::cell::Cell;

use ndarray::{Array1, ArrayView1};

use super::{Inner, Solver};
use crate::error::{Error, Result};
use crate::fire::{
    FireKind, FirePreparation, fire_after_v1, fire_displacement_into, fire_prepare_v2,
};
use crate::frozen::Hold;
use crate::lbfgs::{EON_FINITE_DIFFERENCE, EON_INVERSE_CURVATURE, EonSeed};
use crate::report::{Report, Status};

/// One eOn fill step, for the reset and cap study.
///
/// The struct is non-exhaustive, so a field added later is not a breaking
/// change. [`Solver::take_eon_log`] returns the records a traced run kept.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub struct EonFeat {
    /// `(g+ - g) · s / s·s`, the directional curvature.
    pub curvature: f64,
    /// `|F|` before the step.
    pub fnorm: f64,
    /// `|F|` after the step.
    pub fnorm_next: f64,
    /// Cosine of the angle between the force and the step.
    pub cos_angle: f64,
    /// Largest per-atom displacement divided by the cap.
    pub cap_ratio: f64,
    /// Mean per-atom displacement.
    pub atom_mean: f64,
    /// Largest per-atom displacement.
    pub atom_max: f64,
    /// Euclidean length of the step.
    pub step_len: f64,
    /// The step cleared the curvature pairs.
    pub reset: u8,
}
use crate::step::{apply_caps, finite, non_finite};
use crate::vecops::Acc;

fn feat_of(
    step: &Array1<f64>,
    gold: &Array1<f64>,
    gnew: &Array1<f64>,
    cap: f64,
    reset: bool,
) -> EonFeat {
    let n = step.len();
    let mut ss = Acc::new();
    let mut sy = Acc::new();
    let mut gs = Acc::new();
    let mut gg = Acc::new();
    let mut gn = Acc::new();
    let mut atom_sum = Acc::new();
    let mut atom_max = 0.0_f64;
    let mut atoms = 0.0;
    let mut i = 0;
    while i < n {
        let end = (i + 3).min(n);
        let mut a2 = Acc::new();
        for k in i..end {
            let s = step[k];
            let y = gnew[k] - gold[k];
            let f = -gold[k];
            ss.add_prod(s, s);
            sy.add_prod(s, y);
            gs.add_prod(f, s);
            gg.add_prod(f, f);
            gn.add_prod(gnew[k], gnew[k]);
            a2.add_prod(s, s);
        }
        let a = a2.value().sqrt();
        atom_sum.add(a);
        atom_max = atom_max.max(a);
        atoms += 1.0;
        i = end;
    }
    let (ss, sy, gs, gg, gn) = (ss.value(), sy.value(), gs.value(), gg.value(), gn.value());
    let atom_sum = atom_sum.value();
    let fnorm = gg.sqrt();
    let snorm = ss.sqrt();
    EonFeat {
        curvature: if ss > 0.0 { sy / ss } else { 0.0 },
        fnorm,
        fnorm_next: gn.sqrt(),
        cos_angle: if fnorm > 0.0 && snorm > 0.0 {
            gs / (fnorm * snorm)
        } else {
            0.0
        },
        cap_ratio: if cap > 0.0 { atom_max / cap } else { 0.0 },
        atom_mean: if atoms > 0.0 { atom_sum / atoms } else { 0.0 },
        atom_max,
        step_len: snorm,
        reset: u8::from(reset),
    }
}

struct FillEnd {
    value: f64,
    rejected: bool,
}

impl Solver {
    /// Start recording eOn fill steps. The next [`Self::run_fill`] appends.
    pub fn start_eon_log(&mut self) {
        self.eon_log = Some(Vec::new());
    }

    /// Take the recorded steps, if logging was started.
    pub fn take_eon_log(&mut self) -> Vec<EonFeat> {
        self.eon_log.take().unwrap_or_default()
    }

    /// Minimize, with `fill` writing the gradient into the buffer it is given.
    ///
    /// The eOn cap and default FIRE reuse that buffer. Other methods copy
    /// it out and call [`Solver::run`].
    pub fn run_fill<F>(&mut self, x: &mut Array1<f64>, mut fill: F) -> Result<Report>
    where
        F: FnMut(ArrayView1<f64>, &mut Array1<f64>) -> f64,
    {
        let _cells = crate::cell::enter(self.cell_layout());
        let start = x.clone();
        let hold = Hold::new(self.frozen.as_deref(), &start);
        let mut fill = |x: ArrayView1<f64>, g: &mut Array1<f64>| {
            let _out = crate::cell::enter(None);
            let Some(hold) = &hold else {
                return fill(x, g);
            };
            let value = fill(hold.point(x).view(), g);
            hold.clear(g);
            value
        };
        let fire = self.fire_is_flat();
        if !fire && !self.eon_fill_ok() {
            return Err(Error::LbfgsCap {
                what: "run_fill is the unbounded eOn cap or Euclidean FIRE",
            });
        }
        self.begin_stops()?;
        let calls = Cell::new(0usize);
        let mut counted = |at: ArrayView1<f64>, grad: &mut Array1<f64>| {
            calls.set(calls.get() + 1);
            fill(at, grad)
        };
        let base = self.evals;
        let result = if fire {
            self.run_fire_fill(x, &mut counted, &calls)
        } else {
            self.run_eon_fill(x, &mut counted, &calls)
        };
        self.evals = base + calls.get();
        let mut report = result?;
        report.evals = self.evals;
        self.pin_frozen(&start, x, &mut report);
        self.control.maybe_not_converged(report)
    }

    fn eon_fill_ok(&self) -> bool {
        matches!(self.inner, Inner::Lbfgs(_))
            && matches!(self.lbfgs_step(), crate::lbfgs::LbfgsStep::Capped { .. })
            && self.moves_freely()
            && !self.project_rigid
    }

    fn run_eon_fill<F>(
        &mut self,
        x: &mut Array1<f64>,
        fill: &mut F,
        calls: &Cell<usize>,
    ) -> Result<Report>
    where
        F: FnMut(ArrayView1<f64>, &mut Array1<f64>) -> f64,
    {
        let n = x.len();
        // The first evaluation replaces the gradient at the cached point.
        self.end_metric_step();
        if self.last_grad.len() != n {
            self.last_grad = Array1::zeros(n);
        }
        if self.scratch.len() != n {
            self.scratch = Array1::zeros(n);
        }
        let cap = self.motion_cap()?;
        let mut value = fill(x.view(), &mut self.last_grad);
        self.stops.seed(Some(value));
        let base = self.evals;
        let tol = self.control.gtol;
        let mut halt = None;
        for _ in 0..self.control.maxiter {
            if !finite(value, self.last_grad.view()) {
                return Err(non_finite());
            }
            if self
                .control
                .converged(self.stop_norm_of(self.last_grad.view()))
            {
                break;
            }
            let use_cap = if self.trust {
                self.trust_delta.min(cap).max(1.0e-8)
            } else {
                cap
            };
            let end = self.eon_fill_step(x, use_cap, value, fill)?;
            let moved = !end.rejected;
            if moved {
                value = end.value;
            }
            let met = moved && self.stop_norm_of(self.last_grad.view()) < tol;
            halt = self.stops.after(
                &self.control,
                value,
                moved,
                base + calls.get(),
                self.energy_settled(),
                met,
            );
            if halt.is_some() {
                break;
            }
        }
        self.last_value = value;
        self.store_x(x);
        let g = self.last_grad.clone();
        let mut report = self.report(value, x, &g);
        if report.status == Status::Iterating
            && let Some(status) = halt
        {
            report.status = status;
        }
        Ok(report)
    }

    fn store_x(&mut self, x: &Array1<f64>) {
        match &mut self.last_pos {
            Some(pos) if pos.len() == x.len() => pos.assign(x),
            _ => self.last_pos = Some(x.clone()),
        }
    }

    fn eon_fill_step<F>(
        &mut self,
        x: &mut Array1<f64>,
        cap: f64,
        fold: f64,
        fill: &mut F,
    ) -> Result<FillEnd>
    where
        F: FnMut(ArrayView1<f64>, &mut Array1<f64>) -> f64,
    {
        if self.lindh_spec.is_some() {
            let xs: Vec<f64> = x.iter().copied().collect();
            let gs: Vec<f64> = self.last_grad.iter().copied().collect();
            self.ensure_lindh(&xs, &gs, |p| {
                let mut buf = Array1::zeros(p.len());
                let _ = fill(ArrayView1::from(p), &mut buf);
                buf
            });
        }
        if self.precon.is_some() {
            self.store_x(x);
            let here = self.last_grad.clone();
            self.refresh_precon(x, &here, |p| {
                let mut gradient = Array1::zeros(p.len());
                let _ = fill(p, &mut gradient);
                gradient
            })?;
        }
        let mut txn = match &mut self.inner {
            Inner::Lbfgs(solver) => solver.begin_txn(),
            _ => {
                return Err(Error::LbfgsCap {
                    what: "requires an L-BFGS session",
                });
            }
        };
        let wants_fd = match &self.inner {
            Inner::Lbfgs(solver) => solver.eon_wants_fd(),
            _ => false,
        };
        let seed = if wants_fd {
            self.eon_fd_fill(x, fill)
        } else {
            match &self.inner {
                Inner::Lbfgs(solver) => solver.eon_seed(),
                _ => EonSeed::Scale(EON_INVERSE_CURVATURE),
            }
        };
        let g = std::mem::replace(&mut self.last_grad, Array1::zeros(0));
        let take = match &mut self.inner {
            Inner::Lbfgs(solver) => solver.eon_step_from_seed(g.view(), cap, seed, &mut txn),
            _ => None,
        };
        self.last_grad = g;
        let Some(mut take) = take else {
            if let Inner::Lbfgs(solver) = &mut self.inner {
                solver.rollback_txn(txn);
            }
            return Err(Error::LbfgsCap {
                what: "the capped step is zero",
            });
        };
        // A metric spreads a force on a free coordinate into a frozen one.
        if let Some(mask) = self.frozen_mask(take.step.len()) {
            mask.clear(&mut take.step);
        }
        self.saved_x.assign(x);
        x.scaled_add(1.0, &take.step);
        let step_owned = take.step;
        let reset = match &self.inner {
            Inner::Lbfgs(solver) => solver.forgot,
            _ => false,
        };
        let new_value = fill(x.view(), &mut self.scratch);
        if !finite(new_value, self.scratch.view()) {
            x.assign(&self.saved_x);
            if let Inner::Lbfgs(solver) = &mut self.inner {
                solver.recycle(step_owned);
                solver.rollback_txn(txn);
            }
            return Err(non_finite());
        }
        if self.trust && self.trust_reject(&step_owned, fold, new_value, cap) {
            x.assign(&self.saved_x);
            if let Inner::Lbfgs(solver) = &mut self.inner {
                solver.recycle(step_owned);
                solver.rollback_txn(txn);
            }
            return Ok(FillEnd {
                value: fold,
                rejected: true,
            });
        }
        if self.eon_log.is_some() {
            let feat = feat_of(&step_owned, &self.last_grad, &self.scratch, cap, reset);
            if let Some(log) = self.eon_log.as_mut() {
                log.push(feat);
            }
        }
        if let Inner::Lbfgs(solver) = &mut self.inner {
            solver.recycle(step_owned);
        }
        if let (Some(prev), Some(xs), Some(gold), Some(gnew)) = (
            self.saved_x.as_slice(),
            x.as_slice(),
            self.last_grad.as_slice(),
            self.scratch.as_slice(),
        ) {
            if let Inner::Lbfgs(solver) = &mut self.inner {
                solver.store_pos_diff(prev, xs, gold, gnew, &mut txn);
                solver.commit_txn(txn);
            }
        } else {
            return Err(Error::Oracle {
                what: "non-contiguous vector storage in fill step",
            });
        }
        std::mem::swap(&mut self.last_grad, &mut self.scratch);
        self.steps += 1;
        Ok(FillEnd {
            value: new_value,
            rejected: false,
        })
    }

    /// `true` when the Newton-model ratio rejects this trial.
    /// A rejection shrinks the radius. An accepted step may shrink or
    /// grow it. The radius never leaves `(1e-8, trust_max)`.
    fn trust_reject(&mut self, step: &Array1<f64>, fold: f64, fnew: f64, cap: f64) -> bool {
        let mut gdot = Acc::new();
        let mut atom_max = 0.0_f64;
        let mut i = 0;
        let n = step.len();
        while i < n {
            let end = (i + 3).min(n);
            let mut a2 = Acc::new();
            for k in i..end {
                gdot.add_prod(self.last_grad[k], step[k]);
                a2.add_prod(step[k], step[k]);
            }
            atom_max = atom_max.max(a2.value().sqrt());
            i = end;
        }
        if let Some(cell) = crate::cell::active(n) {
            atom_max = cell.max_motion(n, |k| step[k]);
        }
        let gdot = gdot.value();
        let pred = if gdot < 0.0 { -0.5 * gdot } else { 0.0 };
        let ared = fold - fnew;
        let rho = if pred > 1.0e-16 {
            ared / pred
        } else if ared > 0.0 {
            1.0
        } else {
            -1.0
        };
        let on_bound = cap > 0.0 && atom_max >= 0.99 * cap;
        if rho < 0.1 && self.trust_delta > 1.0e-6 {
            self.trust_delta = (self.trust_delta * 0.25).max(1.0e-8);
            return true;
        }
        if rho < 0.25 {
            self.trust_delta = (self.trust_delta * 0.25).max(1.0e-8);
        } else if rho > 0.75 && on_bound {
            self.trust_delta = (self.trust_delta * 2.0).min(self.trust_max);
        }
        false
    }

    /// First-step curvature probe. The box is not applied: [`Solver::run_fill`]
    /// is the unbounded Euclidean step, where the clip is the identity.
    fn eon_fd_fill<F>(&mut self, x: &Array1<f64>, fill: &mut F) -> EonSeed
    where
        F: FnMut(ArrayView1<f64>, &mut Array1<f64>) -> f64,
    {
        let n = x.len();
        let norm = crate::vecops::nrm2(self.last_grad.view());
        if !(norm.is_finite() && norm > 0.0) {
            return EonSeed::Scale(EON_INVERSE_CURVATURE);
        }
        let mut probe = Array1::zeros(n);
        for i in 0..n {
            let u = -self.last_grad[i] / norm;
            probe[i] = x[i] + EON_FINITE_DIFFERENCE * u;
        }
        if self.scratch.len() != n {
            self.scratch = Array1::zeros(n);
        }
        let probe_v = fill(probe.view(), &mut self.scratch);
        if !finite(probe_v, self.scratch.view()) {
            return EonSeed::Steepest;
        }
        let mut dg_u = Acc::new();
        for i in 0..n {
            let u = -self.last_grad[i] / norm;
            dg_u.add_prod(self.scratch[i] - self.last_grad[i], u);
        }
        let curvature = dg_u.value() / EON_FINITE_DIFFERENCE;
        if curvature.is_finite() && curvature > 0.0 {
            EonSeed::Scale(1.0 / curvature)
        } else {
            EonSeed::Steepest
        }
    }

    fn run_fire_fill<F>(
        &mut self,
        x: &mut Array1<f64>,
        fill: &mut F,
        calls: &Cell<usize>,
    ) -> Result<Report>
    where
        F: FnMut(ArrayView1<f64>, &mut Array1<f64>) -> f64,
    {
        let n = x.len();
        if self.last_grad.len() != n {
            self.last_grad = Array1::zeros(n);
        }
        if self.scratch.len() != n {
            self.scratch = Array1::zeros(n);
        }
        if self.scratch_b.len() != n {
            self.scratch_b = Array1::zeros(n);
        }
        let mut value = fill(x.view(), &mut self.last_grad);
        self.stops.seed(Some(value));
        let base = self.evals;
        let tol = self.control.gtol;
        let mut halt = None;
        for _ in 0..self.control.maxiter {
            if !finite(value, self.last_grad.view()) {
                return Err(non_finite());
            }
            if self
                .control
                .converged(self.stop_norm_of(self.last_grad.view()))
            {
                break;
            }
            value = self.fire_fill_step(x, fill)?;
            let met = self.stop_norm_of(self.last_grad.view()) < tol;
            halt = self.stops.after(
                &self.control,
                value,
                true,
                base + calls.get(),
                self.energy_settled(),
                met,
            );
            if halt.is_some() {
                break;
            }
        }
        self.last_value = value;
        self.store_x(x);
        let g = self.last_grad.clone();
        let mut report = self.report(value, x, &g);
        if report.status == Status::Iterating
            && let Some(status) = halt
        {
            report.status = status;
        }
        Ok(report)
    }

    fn fire_fill_step<F>(&mut self, x: &mut Array1<f64>, fill: &mut F) -> Result<f64>
    where
        F: FnMut(ArrayView1<f64>, &mut Array1<f64>) -> f64,
    {
        let v1 = matches!(
            self.inner,
            Inner::Fire(ref state) if matches!(state.kind, FireKind::V1)
        );
        if v1 {
            return self.fire_v1_fill_step(x, fill);
        }
        let n = x.len();
        self.saved_x.assign(x);
        self.scratch.assign(&self.last_grad);
        self.scratch.mapv_inplace(|v| -v);
        let saved = {
            let Inner::Fire(state) = &mut self.inner else {
                return Err(Error::FireStalled { steps: self.steps });
            };
            let saved = state.checkpoint();
            let prep = fire_prepare_v2(state, &self.scratch);
            (saved, prep)
        };
        let (saved, prep) = saved;
        if let FirePreparation::Rollback(correction) = prep {
            for i in 0..n {
                x[i] += correction[i];
            }
            let v = fill(x.view(), &mut self.last_grad);
            if !finite(v, self.last_grad.view()) {
                x.assign(&self.saved_x);
                if let Inner::Fire(state) = &mut self.inner {
                    state.restore(saved);
                }
                return Err(non_finite());
            }
            self.scratch.assign(&self.last_grad);
            self.scratch.mapv_inplace(|v| -v);
        } else if let FirePreparation::Stalled = prep {
            return Err(Error::FireStalled { steps: self.steps });
        }
        if let Inner::Fire(state) = &mut self.inner {
            fire_displacement_into(state, &self.scratch, &mut self.scratch_b);
        }
        // Forward origin, overwriting the force.
        self.scratch.assign(x);
        let (dt, v2) = if let Inner::Fire(state) = &self.inner {
            (state.dt, matches!(state.kind, FireKind::V2))
        } else {
            (0.0, false)
        };
        for i in 0..n {
            x[i] += self.scratch_b[i];
        }
        apply_caps(
            &self.scratch,
            x,
            self.atom_maxmove,
            self.control.maxmove_cap(),
        );
        if v2
            && dt > 0.0
            && let Inner::Fire(state) = &mut self.inner
        {
            for i in 0..n {
                state.vel[i] = (x[i] - self.scratch[i]) / dt;
            }
        }
        let new_value = fill(x.view(), &mut self.last_grad);
        if !finite(new_value, self.last_grad.view()) {
            x.assign(&self.saved_x);
            if let Inner::Fire(state) = &mut self.inner {
                state.restore(saved);
            }
            return Err(non_finite());
        }
        self.scratch.assign(&self.last_grad);
        self.scratch.mapv_inplace(|v| -v);
        if let Inner::Fire(state) = &mut self.inner {
            fire_after_v1(state, &self.scratch);
        }
        self.steps += 1;
        Ok(new_value)
    }

    /// FIRE 1.0 on an unbounded box. The velocity is restored only when
    /// the trial is non-finite, from the checkpoint taken once per step.
    fn fire_v1_fill_step<F>(&mut self, x: &mut Array1<f64>, fill: &mut F) -> Result<f64>
    where
        F: FnMut(ArrayView1<f64>, &mut Array1<f64>) -> f64,
    {
        let non_contig = || Error::Oracle {
            what: "non-contiguous vector storage in FIRE fill step",
        };
        let n = x.len();
        let xs = x.as_slice().ok_or_else(non_contig)?;
        let gs = self.last_grad.as_slice().ok_or_else(non_contig)?;
        if self.saved_x.len() != n || self.saved_x.as_slice_mut().is_none() {
            self.saved_x = Array1::from_vec(xs.to_vec());
        } else {
            let sx = self.saved_x.as_slice_mut().ok_or_else(non_contig)?;
            sx.copy_from_slice(xs);
        }
        if self.scratch.len() != n || self.scratch.as_slice_mut().is_none() {
            self.scratch = Array1::zeros(n);
        }
        let force = self.scratch.as_slice_mut().ok_or_else(non_contig)?;
        for i in 0..n {
            force[i] = -gs[i];
        }
        {
            let Inner::Fire(state) = &mut self.inner else {
                return Err(Error::FireStalled { steps: self.steps });
            };
            let dt = state.dt;
            let vel = state.vel.as_slice_mut().ok_or_else(non_contig)?;
            let dx = self.scratch_b.as_slice_mut().ok_or_else(non_contig)?;
            for i in 0..n {
                vel[i] += force[i] * dt;
                dx[i] = vel[i] * dt;
            }
        }
        let cap = self.atom_maxmove.or(self.control.maxmove_cap());
        {
            let dx = self.scratch_b.as_slice().ok_or_else(non_contig)?;
            let origin = self.saved_x.as_slice().ok_or_else(non_contig)?;
            let xv = x.as_slice_mut().ok_or_else(non_contig)?;
            for i in 0..n {
                xv[i] = origin[i] + dx[i];
            }
            if let Some(cap) = cap {
                scale_cap(xv, origin, cap, self.atom_maxmove.is_some());
            }
        }
        let new_value = fill(x.view(), &mut self.last_grad);
        if !finite(new_value, self.last_grad.view()) {
            x.assign(&self.saved_x);
            return Err(non_finite());
        }
        if let Inner::Fire(state) = &mut self.inner {
            let g = self.last_grad.as_slice().ok_or_else(non_contig)?;
            let force = self.scratch.as_slice_mut().ok_or_else(non_contig)?;
            for i in 0..n {
                force[i] = -g[i];
            }
            fire_after_v1(state, &self.scratch);
        }
        self.steps += 1;
        Ok(new_value)
    }
}

fn scale_cap(trial: &mut [f64], origin: &[f64], cap: f64, per_atom: bool) {
    // A non-positive or non-finite cap is no cap on this line. The loops
    // below are the iterator form of the indexed reduction: rustc 1.93 and
    // 1.94 (LLVM 21) segfault in LoopVectorizePass on the indexed
    // `f64::max` of atom distances.
    if !crate::step::binding(cap) {
        return;
    }
    let origin = &origin[..trial.len()];
    let cell = crate::cell::active(trial.len()).filter(|_| per_atom);
    let size = if let Some(cell) = cell {
        cell.max_motion(trial.len(), |k| trial[k] - origin[k])
    } else if per_atom {
        let (atoms, tail) = trial.as_chunks::<3>();
        let (origin_atoms, origin_tail) = origin.as_chunks::<3>();
        // Atoms are taken by value: with references, the inlined loop keeps
        // noalias scope declarations and LLVM 22 stops vectorizing the max.
        atoms
            .iter()
            .copied()
            .zip(origin_atoms.iter().copied())
            .map(|([tx, ty, tz], [ox, oy, oz])| {
                let (dx, dy, dz) = (tx - ox, ty - oy, tz - oz);
                crate::vecops::dot3(&[dx, dy, dz], &[dx, dy, dz]).sqrt()
            })
            .fold(0.0, f64::max)
            .max(distance(tail, origin_tail))
    } else {
        distance(trial, origin)
    };
    if size > cap && size > 0.0 {
        let s = cap / size;
        for (t, &o) in trial.iter_mut().zip(origin) {
            *t = o + s * (*t - o);
        }
    }
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    crate::vecops::dot_iter(a.iter().zip(b).map(|(a, b)| (a - b, a - b))).sqrt()
}

#[cfg(test)]
mod tests {
    use std::hint::black_box;

    use rand::Rng;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    use super::scale_cap;

    /// `scale_cap` as it was written with indices, including the guard
    /// that leaves a non-binding cap alone. The loop bound is opaque so
    /// LLVM 21 does not crash while compiling this reference.
    fn scale_cap_indexed(trial: &mut [f64], origin: &[f64], cap: f64, per_atom: bool) {
        if !crate::step::binding(cap) {
            return;
        }
        if per_atom {
            let mut max_a = 0.0_f64;
            let mut i = 0;
            while i + 3 <= black_box(trial.len()) {
                let dx = trial[i] - origin[i];
                let dy = trial[i + 1] - origin[i + 1];
                let dz = trial[i + 2] - origin[i + 2];
                max_a = max_a.max(crate::vecops::dot3(&[dx, dy, dz], &[dx, dy, dz]).sqrt());
                i += 3;
            }
            if i < trial.len() {
                let mut r2 = crate::vecops::Acc::new();
                let mut j = i;
                while j < trial.len() {
                    let d = trial[j] - origin[j];
                    r2.add_prod(d, d);
                    j += 1;
                }
                max_a = max_a.max(r2.value().sqrt());
            }
            if max_a > cap && max_a > 0.0 {
                let s = cap / max_a;
                for i in 0..trial.len() {
                    trial[i] = origin[i] + s * (trial[i] - origin[i]);
                }
            }
        } else {
            let mut n2 = crate::vecops::Acc::new();
            for i in 0..trial.len() {
                let d = trial[i] - origin[i];
                n2.add_prod(d, d);
            }
            let nrm = n2.value().sqrt();
            if nrm > cap && nrm > 0.0 {
                let s = cap / nrm;
                for i in 0..trial.len() {
                    trial[i] = origin[i] + s * (trial[i] - origin[i]);
                }
            }
        }
    }

    fn assert_same_bits(trial: &[f64], origin: &[f64], cap: f64, per_atom: bool) {
        let mut want = trial.to_vec();
        scale_cap_indexed(&mut want, origin, cap, per_atom);
        let mut got = trial.to_vec();
        scale_cap(&mut got, origin, cap, per_atom);
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&got),
            bits(&want),
            "trial {trial:?} origin {origin:?} cap {cap} per_atom {per_atom}"
        );
    }

    const CAPS: [f64; 10] = [
        0.0,
        -0.0,
        -1.0,
        1e-300,
        0.05,
        0.2,
        1.0,
        1e300,
        f64::INFINITY,
        f64::NAN,
    ];

    const ODD: [f64; 10] = [
        0.0,
        -0.0,
        5e-324,
        1e-200,
        1e200,
        f64::MAX,
        -f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];

    #[test]
    fn scale_cap_writes_the_bits_of_the_indexed_loops() {
        let mut rng = StdRng::seed_from_u64(0x5ca1e);
        for n in (0..=13).chain([26, 112]) {
            let zeros = vec![0.0; n];
            let neg_zeros = vec![-0.0; n];
            let origin: Vec<f64> = (0..n).map(|_| rng.random_range(-5.0..5.0)).collect();
            for per_atom in [true, false] {
                for cap in CAPS {
                    assert_same_bits(&zeros, &zeros, cap, per_atom);
                    assert_same_bits(&neg_zeros, &zeros, cap, per_atom);
                    assert_same_bits(&origin, &origin, cap, per_atom);
                    for scale in [1e-200, 1e-3, 0.1, 1.0, 1e3, 1e200] {
                        let trial: Vec<f64> = origin
                            .iter()
                            .map(|o| o + scale * rng.random_range(-1.0..1.0))
                            .collect();
                        assert_same_bits(&trial, &origin, cap, per_atom);
                        for k in 0..n {
                            for odd in ODD {
                                let mut t = trial.clone();
                                t[k] = odd;
                                assert_same_bits(&t, &origin, cap, per_atom);
                                let mut o = origin.clone();
                                o[k] = odd;
                                assert_same_bits(&trial, &o, cap, per_atom);
                            }
                        }
                    }
                }
            }
        }
        for _ in 0..2000 {
            let n = rng.random_range(0..400);
            let extra = rng.random_range(0..3);
            let origin: Vec<f64> = (0..n + extra)
                .map(|_| rng.random_range(-20.0..20.0))
                .collect();
            let scale = 10f64.powi(rng.random_range(-4..2));
            let trial: Vec<f64> = origin[..n]
                .iter()
                .map(|o| o + scale * rng.random_range(-1.0..1.0))
                .collect();
            let cap = scale * rng.random_range(0.0..3.0);
            for per_atom in [true, false] {
                assert_same_bits(&trial, &origin, cap, per_atom);
            }
        }
    }

    #[test]
    fn scale_cap_still_panics_on_a_short_origin() {
        type Cap = fn(&mut [f64], &[f64], f64, bool);
        for f in [scale_cap as Cap, scale_cap_indexed] {
            for per_atom in [true, false] {
                let short = std::panic::catch_unwind(|| f(&mut [1.0; 4], &[0.0; 3], 0.5, per_atom));
                assert!(short.is_err());
            }
        }
    }
}
