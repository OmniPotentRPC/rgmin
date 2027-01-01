//! The look for an unstable direction before a Newton or dogleg run reports
//! convergence.
//!
//! The curvature that decides is the one along the moves the session can
//! make: tangent to its manifold, without the rigid motion it removes, and
//! inside its box and its equalities. The Hessian names the directions, and
//! the gradient on both sides of the point says whether they are real.

use ndarray::{Array1, Array2, ArrayView1};

use super::curvature::{Probe, Verdict, turning};
use super::{Inner, RADIUS_START, SADDLE_KICKS, Solver, lowest, no_eigenvalue_below};
use crate::accept::retract_within_cap;
use crate::error::{Error, Result};
use crate::hvp::sym_eig_jacobi;
use crate::lowest_mode::ApplyHessian;
use crate::manifold::{Manifold, ManifoldKind};
use crate::newton::HessianObjective;
use crate::report::{Report, Status, UnresolvedCurvature};
use crate::rigid::RigidMode;
use crate::step::{max_atom_displacement, scale_displacement_to_atom_cap};
use crate::vecops::Dot2;
use eindir_core::DifferentiableObjective;

/// What a run says on a saddle that it has no kick left for.
pub(super) const KICKS_SPENT: &str =
    "the run has left four saddles, its limit, and stands on another one";
pub(super) const WRONG_SHAPE: &str = "the Hessian has the wrong shape";
const NO_STEP_LEFT: &str = "the point is a saddle, and the run has no step to leave it";
pub(super) const NOT_FINITE: &str = "the objective is not finite along the unstable direction";

/// A direction along which the Hessian curves down.
#[derive(Clone, PartialEq)]
pub(super) struct Claim {
    pub curvature: f64,
    pub mode: Array1<f64>,
}

/// The last look that found no unstable direction. A session that is asked
/// again at the same point makes the same claim, and it is not tested twice.
pub(super) struct Settled {
    x: Array1<f64>,
    kick: f64,
    tol: f64,
    first: Option<Claim>,
    doubt: Option<UnresolvedCurvature>,
}

pub(super) fn unverified(what: &'static str) -> Error {
    Error::MinimumUnverified { what }
}

impl Solver {
    pub(super) fn checks_for_saddles(&self) -> bool {
        matches!(self.inner, Inner::Newton { .. } | Inner::Dogleg { .. })
    }

    /// Eigenpairs of the `n` by `n` `hess` below the stationarity tolerance,
    /// lowest first, with that tolerance. Of a large matrix only one is
    /// looked for, unless the caller asks for `all`.
    ///
    /// # Errors
    ///
    /// [`Error::MinimumUnverified`] when the eigenvalues cannot be found.
    pub(super) fn unstable_modes(
        &self,
        hess: &Array2<f64>,
        n: usize,
        all: bool,
    ) -> Result<(f64, Vec<Claim>)> {
        if hess.dim() != (n, n) {
            return Err(unverified(WRONG_SHAPE));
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
        let below = |values: Vec<f64>, vector: &dyn Fn(usize) -> Array1<f64>| {
            lowest(values.iter().copied()).ok_or_else(failed)?;
            let mut order: Vec<usize> = (0..n).filter(|&k| values[k] < -tol).collect();
            order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
            let claims = order.into_iter().map(|k| Claim {
                curvature: values[k],
                mode: vector(k),
            });
            Ok((tol, claims.collect()))
        };
        if n == 0 {
            return Ok((tol, Vec::new()));
        }
        if n <= 160 {
            let (evals, evecs) = sym_eig_jacobi(hess.clone());
            return below(evals.to_vec(), &|k| evecs.column(k).to_owned());
        }
        if !all {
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
                Ok(found) if found.value < -tol => {
                    let claim = Claim {
                        curvature: found.value,
                        mode: found.vector,
                    };
                    return Ok((tol, vec![claim]));
                }
                _ if no_eigenvalue_below(hess, tol) => return Ok((tol, Vec::new())),
                _ => {}
            }
        }
        let entries: Vec<f64> = hess.iter().copied().collect();
        let dense = crate::sym_eigh(&entries, n).map_err(|_| failed())?;
        below(dense.values.to_vec(), &|k| {
            (0..n).map(|row| dense.vectors[row * n + k]).collect()
        })
    }

    /// Test the directions along which the `n` by `n` `hess` curves down,
    /// one after the other, until the objective curves down along one.
    ///
    /// `judge` takes a claim and the tolerance. It gives the direction in
    /// the coordinates of `x` and the verdict.
    pub(super) fn test_claims(
        &self,
        x: &Array1<f64>,
        hess: &Array2<f64>,
        n: usize,
        judge: impl Fn(&Claim, f64) -> Result<(Array1<f64>, Verdict)>,
    ) -> Result<(Option<Array1<f64>>, Settled)> {
        let (tol, mut claims) = self.unstable_modes(hess, n, false)?;
        let mut settled = Settled {
            x: x.clone(),
            kick: self.kick_length(),
            tol,
            first: claims.first().cloned(),
            doubt: None,
        };
        if let Some(known) = &self.settled
            && known.x == settled.x
            && known.kick == settled.kick
            && known.tol == settled.tol
            && known.first == settled.first
        {
            settled.doubt = known.doubt;
            return Ok((None, settled));
        }
        let mut complete = n <= 160;
        let mut k = 0;
        while k < claims.len() {
            let (mode, verdict) = judge(&claims[k], tol)?;
            k += 1;
            match verdict {
                Verdict::Saddle => return Ok((Some(mode), settled)),
                Verdict::Stable => {}
                Verdict::Unresolved(doubt) => {
                    settled.doubt.get_or_insert(doubt);
                }
            }
            if !complete {
                // The eigenvectors, and not one vector of a Krylov space.
                (_, claims) = self.unstable_modes(hess, n, true)?;
                (complete, k) = (true, 0);
                settled.doubt = None;
            }
        }
        Ok((None, settled))
    }

    /// Length of the move of the farthest atom when the run leaves a saddle.
    pub(super) fn kick_length(&self) -> f64 {
        self.atom_maxmove
            .unwrap_or_else(|| self.control.istep.max(RADIUS_START))
    }

    /// How far a straight move along `mode` stays in `bounds`, ahead and
    /// behind, at most `long`.
    pub(super) fn reach(
        bounds: &eindir_core::Bounds<f64>,
        x: &Array1<f64>,
        mode: &Array1<f64>,
        long: f64,
    ) -> [f64; 2] {
        let mut reach = [long; 2];
        for (k, &v) in mode.iter().enumerate() {
            if v != 0.0 {
                let (up, down) = (bounds.high[k] - x[k], x[k] - bounds.low[k]);
                let (ahead, behind) = if v > 0.0 { (up, down) } else { (down, up) };
                reach[0] = reach[0].min((ahead / v.abs()).max(0.0));
                reach[1] = reach[1].min((behind / v.abs()).max(0.0));
            }
        }
        reach
    }

    /// Coordinates that no small move can change: a bound on each side at
    /// the same value, or a bound of the session box that the force pushes
    /// against.
    fn held_by_bounds(
        &self,
        bounds: &eindir_core::Bounds<f64>,
        x: &Array1<f64>,
        grad: &Array1<f64>,
    ) -> Vec<bool> {
        let boxed = self.box_stationarity();
        (0..x.len())
            .map(|k| {
                let (low, high) = (bounds.low[k], bounds.high[k]);
                low == high
                    || (boxed
                        && ((x[k] <= low && grad[k] > 0.0) || (x[k] >= high && grad[k] < 0.0)))
            })
            .collect()
    }

    /// Orthonormal rows of the session equalities on the coordinates that
    /// are not `held`.
    fn equality_rows(&self, held: &[bool]) -> Vec<Array1<f64>> {
        #[cfg(feature = "highs")]
        {
            let mut rows: Vec<Array1<f64>> = Vec::with_capacity(self.equalities.len());
            for (coefficients, _) in &self.equalities {
                let mut row = Array1::zeros(held.len());
                for &(k, a) in coefficients {
                    if !held[k] {
                        row[k] += a;
                    }
                }
                let whole = crate::vecops::nrm2(row.view());
                for _ in 0..2 {
                    for q in &rows {
                        let c = crate::vecops::dot(q.view(), row.view());
                        row.scaled_add(-c, q);
                    }
                }
                let left = crate::vecops::nrm2(row.view());
                if left > 1.0e-10 * whole {
                    rows.push(row / left);
                }
            }
            rows
        }
        #[cfg(not(feature = "highs"))]
        {
            let _ = held;
            Vec::new()
        }
    }

    /// The moves the session can make at `x`: column `j` is what is left of
    /// a move along coordinate `j`. `None` when nothing is taken away.
    fn move_space(
        &self,
        bounds: &eindir_core::Bounds<f64>,
        x: &Array1<f64>,
        grad: &Array1<f64>,
    ) -> Option<Array2<f64>> {
        let n = x.len();
        let held = self.held_by_bounds(bounds, x, grad);
        let rows = self.equality_rows(&held);
        let ambient =
            self.manifold == ManifoldKind::Euclidean && self.removal_mode() == RigidMode::Off;
        if ambient && rows.is_empty() && !held.contains(&true) {
            return None;
        }
        let mut ws = self.rigid_ws.clone();
        let mut space = Array2::zeros((n, n));
        for j in 0..n {
            let mut v = Array1::zeros(n);
            if !held[j] {
                v[j] = 1.0;
                for q in &rows {
                    v.scaled_add(-q[j], q);
                }
                if !ambient {
                    v = self.tangent_vec_into(&mut ws, x, &v);
                }
            }
            space.column_mut(j).assign(&v);
        }
        Some(space)
    }

    /// What the bend of a curved manifold adds to the second derivative of
    /// the objective along its curves at `x`, over the columns of `space`.
    ///
    /// The tangent projection `T` turns along a curve, and with `T` the
    /// share of the ambient gradient `raw` that it lets through:
    /// `raw . (D_u T) w`, the Weingarten term. Its derivative along the
    /// retraction is a central difference, with no call of the objective.
    fn bend(&self, x: &Array1<f64>, raw: &Array1<f64>, space: &Array2<f64>) -> Array2<f64> {
        let n = x.len();
        let mut ws = self.rigid_ws.clone();
        let size = space.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let self_adjoint = space
            .indexed_iter()
            .all(|((i, j), v)| (v - space[(j, i)]).abs() <= 1.0e-12 * size);
        let h = rgsafemath_core::cbrt_certified(f64::EPSILON);
        let mut passed = |at: &Array1<f64>| -> Array1<f64> {
            if self_adjoint {
                return self.tangent_vec_into(&mut ws, at, raw);
            }
            (0..n)
                .map(|k| {
                    let mut e = Array1::zeros(n);
                    e[k] = 1.0;
                    let turned = self.tangent_vec_into(&mut ws, at, &e);
                    crate::vecops::dot(raw.view(), turned.view())
                })
                .collect()
        };
        let mut turned = Array2::zeros((n, n));
        for j in 0..n {
            let u = space.column(j).to_owned();
            if u.iter().all(|v| *v == 0.0) {
                continue;
            }
            let ahead = passed(&self.manifold.retract(x, &(&u * h)));
            let behind = passed(&self.manifold.retract(x, &(&u * -h)));
            turned.column_mut(j).assign(&((ahead - behind) / (2.0 * h)));
        }
        let bend = space.t().dot2(&turned);
        (&bend + &bend.t()) * 0.5
    }

    /// A direction in which the session can move from `x` and along which
    /// the energy curves down, by the Hessian and by the gradient.
    ///
    /// # Errors
    ///
    /// [`Error::MinimumUnverified`] when that cannot be decided.
    fn unstable_direction<O>(
        &self,
        obj: &O,
        x: &Array1<f64>,
        grad: &Array1<f64>,
    ) -> Result<(Option<Array1<f64>>, Settled)>
    where
        O: HessianObjective + ?Sized,
    {
        let n = x.len();
        let mut hess = obj.hessian(x.view());
        if hess.dim() != (n, n) {
            return Err(unverified(WRONG_SHAPE));
        }
        let mask = self.frozen_mask(n);
        if let Some(mask) = &mask {
            mask.hold_hessian(&mut hess);
        }
        let bounds = self.step_bounds(obj.bounds(), n)?;
        let space = self.move_space(&bounds, x, grad);
        let flat = self.manifold.is_flat();
        let mut here = grad.clone();
        if let Some(space) = &space {
            hess = space.t().dot2(&hess).dot2(space);
            if !flat {
                // `grad` has lost its normal part, which carries the bend.
                here = obj.value_and_gradient(x.view()).1;
                if let Some(mask) = &mask {
                    mask.clear(&mut here);
                }
                hess += &self.bend(x, &here, space);
            }
        }
        let mut held = self.held_by_bounds(&bounds, x, grad);
        let turns = self.manifold == ManifoldKind::Euclidean
            && self.level_set.is_none()
            && !self.has_equalities()
            && !held.contains(&true);
        for (k, held) in held.iter_mut().enumerate() {
            *held = self.frozen_slot(k);
        }
        let inside = |y: Array1<f64>| (bounds.clip(y.view()) == y).then_some(y);
        self.test_claims(x, &hess, n, |claim, tol| {
            let mut mode = match &space {
                Some(space) => space.dot2(&claim.mode),
                None => claim.mode.clone(),
            };
            if let Some(mask) = &mask {
                mask.clear(&mut mode);
            }
            let long = self.kick_length() / max_atom_displacement(&mode);
            if !long.is_finite() {
                return Ok((mode, Verdict::Stable));
            }
            let mut probe = Probe {
                at: Box::new(|t| Some(x + &(&mode * t))),
                cut: Box::new(|_, mut g| {
                    if let Some(mask) = &mask {
                        mask.clear(&mut g);
                    }
                    Ok(g)
                }),
                velocity: &mode,
                straight: true,
                long,
                reach: Self::reach(&bounds, x, &mode, long),
            };
            if !flat {
                probe.at = Box::new(|t| inside(self.manifold.retract(x, &(&mode * t))));
                probe.straight = false;
            } else if turns
                && let Some(turn) = turning(x, &mode, &held)
                && [long, -long].into_iter().all(|t| inside(turn(t)).is_some())
            {
                probe.at = Box::new(move |t| Some(turn(t)));
                probe.straight = false;
                probe.reach = [long; 2];
            }
            probe.close_blocked_ends();
            let verdict = probe.judge(obj, &here, claim.curvature, tol)?;
            drop(probe);
            Ok((mode, verdict))
        })
    }

    /// Step from `x` along `mode`, scaled to the per-atom cap. A bound or a
    /// manifold that refuses one sense of the direction gets the other one.
    fn step_off<O>(
        &self,
        obj: &O,
        x: &Array1<f64>,
        value: f64,
        mode: &Array1<f64>,
    ) -> Result<(Array1<f64>, f64, Array1<f64>)>
    where
        O: DifferentiableObjective<f64> + ?Sized,
    {
        let step = scale_displacement_to_atom_cap(mode, self.kick_length());
        for step in [step.clone(), -step] {
            let (trial, whole) = if self.manifold.is_flat() {
                let full = x + &step;
                let clipped = obj.bounds().clip(full.view());
                if clipped != full && self.has_equalities() {
                    // A clip would leave the equalities.
                    let share = (0..x.len())
                        .filter(|&k| clipped[k] != full[k])
                        .map(|k| (clipped[k] - x[k]) / step[k])
                        .fold(1.0, f64::min);
                    (obj.bounds().clip((x + &(&step * share)).view()), false)
                } else {
                    let whole = clipped == full;
                    (clipped, whole)
                }
            } else {
                let caps = (self.atom_maxmove, self.control.maxmove_cap());
                match retract_within_cap(obj, x, &step, caps.0, caps.1, &self.manifold) {
                    Some((trial, _)) => (trial, true),
                    None => continue,
                }
            };
            if trial == *x {
                continue;
            }
            let (v, g) = obj.value_and_gradient(trial.view());
            if !crate::step::finite(v, g.view()) {
                return Err(unverified(NOT_FINITE));
            }
            if whole || v < value {
                return Ok((trial, v, g));
            }
        }
        Err(unverified(
            "the bounds refuse the step along the unstable direction",
        ))
    }

    /// Look for an unstable direction at `x` and, when there is one, leave
    /// the point along it. `true` when the point moved.
    ///
    /// # Errors
    ///
    /// [`Error::MinimumUnverified`] when the look fails, when no finite step
    /// goes along the direction, and when the run has left
    /// [`SADDLE_KICKS`] saddles before this one.
    pub(crate) fn leave_unstable_point<O>(
        &mut self,
        obj: &O,
        x: &mut Array1<f64>,
        value: &mut f64,
        grad: &mut Array1<f64>,
    ) -> Result<bool>
    where
        O: HessianObjective + ?Sized,
    {
        let (found, settled) = self.unstable_direction(obj, x, grad)?;
        let Some(mode) = found else {
            self.settled = Some(settled);
            return Ok(false);
        };
        if self.saddle_kicks >= SADDLE_KICKS {
            return Err(unverified(KICKS_SPENT));
        }
        let (trial, v, g) = self.step_off(obj, x, *value, &mode)?;
        *x = trial;
        *value = v;
        *grad = self.horizontal_grad(x, &g);
        self.saddle_kicks += 1;
        if let Inner::Dogleg { radius } = &mut self.inner {
            *radius = self.control.istep.max(RADIUS_START);
        }
        self.remember(x, *value, grad);
        Ok(true)
    }

    /// Leave every saddle that `x` stands on while its gradient meets
    /// `gtol`.
    ///
    /// # Errors
    ///
    /// Those of [`Self::leave_unstable_point`].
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
        while self.stationarity_norm(x, grad) <= self.control.gtol
            && self.leave_unstable_point(obj, x, value, grad)?
        {}
        Ok(())
    }

    /// The check of a run that has no step left to leave `x` with.
    ///
    /// # Errors
    ///
    /// [`Error::MinimumUnverified`] when `x` is a saddle or the check fails.
    pub(crate) fn refuse_saddle<O>(
        &mut self,
        obj: &O,
        x: &Array1<f64>,
        grad: &Array1<f64>,
    ) -> Result<()>
    where
        O: HessianObjective + ?Sized,
    {
        if self.unstable_here(obj, x, grad)? {
            return Err(unverified(NO_STEP_LEFT));
        }
        Ok(())
    }

    /// Whether [`Self::unstable_direction`], or its form on a constraint
    /// set, finds one at `x`, where the objective has the gradient `grad`.
    pub(crate) fn unstable_here<O>(
        &mut self,
        obj: &O,
        x: &Array1<f64>,
        grad: &Array1<f64>,
    ) -> Result<bool>
    where
        O: HessianObjective + ?Sized,
    {
        let (found, settled) = match self.constraints.clone() {
            Some(set) => self.unstable_on_set(&set, obj, x, grad)?,
            None => self.unstable_direction(obj, x, grad)?,
        };
        if found.is_none() {
            self.settled = Some(settled);
        }
        Ok(found.is_some())
    }

    /// The doubt that the look at `x` left.
    pub(crate) fn doubt_at(&self, x: &Array1<f64>) -> Option<UnresolvedCurvature> {
        self.settled.as_ref().filter(|s| s.x == *x)?.doubt
    }

    /// [`Self::assess`] for a Newton or dogleg session: a start whose
    /// gradient meets `gtol` is reported only when it is no saddle.
    pub(crate) fn assess_hess<O>(&mut self, obj: &O, x: &mut Array1<f64>) -> Result<Report>
    where
        O: HessianObjective + ?Sized,
    {
        let report = self.assess(obj, x)?;
        if self.checks_for_saddles() && report.status == Status::Tolerance {
            let grad = report
                .grad
                .clone()
                .unwrap_or_else(|| Array1::zeros(x.len()));
            self.refuse_saddle(obj, x, &grad)?;
            return Ok(report.with_unresolved_curvature(self.doubt_at(x)));
        }
        Ok(report)
    }

    pub(super) fn report_or_escape<O>(
        &mut self,
        obj: &O,
        x: &mut Array1<f64>,
        mut value: f64,
        mut grad: Array1<f64>,
    ) -> Result<Report>
    where
        O: HessianObjective + ?Sized,
    {
        if self.checks_for_saddles() {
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifold::{ProductFactor, ProductManifold, SubspaceSphere};
    use crate::{Control, HessianOracle, Method};
    use ndarray::array;

    /// A point of each curved kind.
    fn points() -> Vec<(ManifoldKind, Array1<f64>)> {
        let eye = |n: usize| -> Vec<f64> { Array2::<f64>::eye(n).iter().copied().collect() };
        let mut frame = eye(3);
        frame.extend([0.3, -0.2, 0.5]);
        let mut unitary = eye(2);
        unitary.extend([0.0; 4]);
        let product = ProductManifold::new([
            ProductFactor::new(ManifoldKind::Euclidean, 2),
            ProductFactor::new(ManifoldKind::Sphere, 3),
        ])
        .expect("two factors");
        let excluded = SubspaceSphere::excluding(array![[0.0, 0.0, 1.0, 0.0]])
            .expect("one direction excluded");
        vec![
            (ManifoldKind::Sphere, array![0.6, 0.0, 0.8]),
            (ManifoldKind::So3, eye(3).into()),
            (ManifoldKind::Se3, frame.into()),
            (ManifoldKind::Stiefel, array![0.6, 0.0, 0.8]),
            (ManifoldKind::StiefelP { n: 2, p: 2 }, eye(2).into()),
            (ManifoldKind::Grassmann, array![0.6, 0.0, 0.8]),
            (ManifoldKind::Hyperbolic, array![1.0, 0.0, 0.0]),
            (ManifoldKind::PoincareBall, array![0.1, 0.2, -0.3]),
            (ManifoldKind::Unitary { n: 2 }, unitary.into()),
            (ManifoldKind::Oblique { n: 2, m: 2 }, eye(2).into()),
            (ManifoldKind::Multinomial, array![0.2, 0.3, 0.5]),
            (ManifoldKind::Spd, eye(2).into()),
            (
                ManifoldKind::ComplexCircle { n: 2 },
                array![1.0, 1.0, 0.0, 0.0],
            ),
            (
                ManifoldKind::multinomial_ds(3),
                Array1::from_elem(9, 1.0 / 3.0),
            ),
            (
                ManifoldKind::multinomial_sym(3),
                Array1::from_elem(9, 1.0 / 3.0),
            ),
            (ManifoldKind::sphere_complex(2), array![0.6, 0.0, 0.0, 0.8]),
            (ManifoldKind::positive(3), array![1.0, 2.0, 0.5]),
            (
                ManifoldKind::Product(std::sync::Arc::new(product)),
                array![0.4, -0.1, 0.6, 0.0, 0.8],
            ),
            (
                ManifoldKind::SubspaceSphere(std::sync::Arc::new(excluded)),
                array![0.6, 0.0, 0.0, 0.8],
            ),
        ]
    }

    /// The curvature that the check reads against the second difference of
    /// the objective along the retraction, at a stationary point that the
    /// linear term of a quadratic form makes one.
    #[test]
    fn the_curvature_on_a_manifold_is_that_along_its_curves() {
        for (kind, base) in points() {
            let n = base.len();
            let wave = |phase: f64| -> Array1<f64> {
                (0..n).map(|k| (1.7 * k as f64 + phase).sin()).collect()
            };
            let x = kind.retract(&base, &(&kind.to_tangent(&base, &wave(0.4)) * 0.2));
            let mut solver = Solver::new(Method::Dogleg, Control::default(), n);
            solver.set_manifold(kind.clone());
            let form = Array2::from_shape_fn((n, n), |(i, j)| {
                ((i + j) as f64).cos() + if i == j { 0.5 } else { 0.0 }
            });
            let z = solver.tangent_basis(&x);
            let r = wave(1.1);
            let normal = &r - &z.dot2(&z.t().dot2(&r));
            let slope = &normal - &form.dot2(&x);
            let value = |y: &Array1<f64>| slope.dot2(y) + 0.5 * y.dot2(&form.dot2(y));

            let space = solver
                .move_space(
                    &eindir_core::Bounds::new(
                        Array1::from_elem(n, -1e6),
                        Array1::from_elem(n, 1e6),
                        0.0,
                    ),
                    &x,
                    &normal,
                )
                .expect("a tangent space");
            let along = space.t().dot2(&form).dot2(&space) + solver.bend(&x, &normal, &space);
            for phase in [0.0, 0.9, 2.3] {
                let e = wave(phase);
                let u = space.dot2(&e);
                let t = 1e-3;
                let curves = (value(&kind.retract(&x, &(&u * t))) - 2.0 * value(&x)
                    + value(&kind.retract(&x, &(&u * -t))))
                    / (t * t);
                let found = e.dot2(&along.dot2(&e));
                assert!(
                    (found - curves).abs() < 1e-4 * (1.0 + curves.abs()),
                    "{kind:?}: {found} against {curves}"
                );
            }
        }
    }

    /// The energy test ends no run where the Hessian has an unstable
    /// direction, however little the energy changes there.
    #[test]
    fn an_energy_stop_waits_for_the_curvature() {
        let well = HessianOracle::unbounded(
            1,
            |x: ArrayView1<f64>| {
                let a = x[0];
                (1e6 + 0.25 * a.powi(4) - 0.5 * a * a, array![a.powi(3) - a])
            },
            |x: ArrayView1<f64>| array![[3.0 * x[0] * x[0] - 1.0]],
        );
        let control = Control::default()
            .with_gtol(1e-8)
            .with_istep(0.05)
            .with_etol(1e-7);
        for method in [Method::Dogleg, Method::newton(crate::NewtonKind::Shifted)] {
            let mut solver = Solver::new(method.clone(), control.clone(), 1);
            let mut x = array![0.0];
            for _ in 0..200 {
                let report = solver.step_hess(&well, &mut x).expect("a step");
                if report.status != Status::Iterating {
                    break;
                }
            }
            assert!(3.0 * x[0] * x[0] > 1.0, "{method:?} stopped at {x}");
        }
    }
}
