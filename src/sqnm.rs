//! Stabilized quasi-Newton steps (SQNM), free or under linear constraints.
//!
//! The last moves of an optimization span a small subspace, and the
//! changes of the gradient along them measure the Hessian in that
//! subspace and nowhere else. SQNM uses the measured curvature there and
//! follows the gradient with one inverse curvature `alpha` in the rest of
//! the space. Schaefer, Ghasemi, Roy and Goedecker, *Stabilized
//! quasi-Newton optimization of noisy potential energy surfaces*,
//! J. Chem. Phys. 142, 034112 (2015),
//! <https://doi.org/10.1063/1.4905665>. That paper multiplies the
//! unmeasured length by 1.1 when the cosine of the angle between the
//! gradient and the preconditioned gradient is above 0.2, and by 0.85
//! otherwise. The length below is not that rule.
//!
//! With the stored moves `d_i` at unit length and the gradient changes
//! `y_i` divided by the same lengths:
//!
//! ```text
//! S_ij = d_i . d_j                    S u_k = l_k u_k, kept for l_k > 1e-4 max l
//! b_k  = sum_i u_ik d_i / sqrt(l_k)   orthonormal directions
//! z_k  = sum_i u_ik y_i / sqrt(l_k)   the Hessian times b_k
//! H_kl = (b_k . z_l + b_l . z_k) / 2  H v_j = h_j v_j, then b, z rotate with v
//! r_j  = |z_j - h_j b_j|              residue
//! c_j  = sqrt(h_j^2 + r_j^2)          curvature used along b_j
//! H^-1 = alpha (1 - B B^T) + B diag(1 / c) B^T
//! ```
//!
//! Noise in the gradients makes the residue large, so a step along a
//! direction that noise dominates stays short. A negative curvature
//! counts with its absolute value and leads downhill. The step needs no
//! line search and one evaluation.
//!
//! [`Sqnm::step_constrained`] keeps the iterate on hyperplanes, and gives
//! the step no part along one more direction `n`:
//!
//! ```text
//! p = -H^-1 g + H^-1 n (n . H^-1 g) / (n . H^-1 n)
//! ```
//!
//! `H^-1 n` comes back as [`SqnmStep::response`]: a host that has to move
//! along `n` follows it, because it changes `n . x` at the lowest energy
//! of the model. Sommer-Jörgensen and Goedecker, *COMPASS: Double-ended
//! saddle point search as a constrained optimization problem*, J. Chem.
//! Phys. 160, 064110 (2024), <https://doi.org/10.1063/5.0186903>. The
//! feedback on `alpha` is the one of its reference implementation: 5 per
//! cent up while successive gradients agree (their cosine is above 0.2),
//! 1 per cent down when they agree after a capped step, 15 per cent down
//! otherwise, always between `alpha0` and `1000 alpha0`.
//!
//! The host owns the point, the evaluations and the stop:
//!
//! ```
//! use ndarray::{Array1, array};
//! use rgmin::{Sqnm, SqnmConfig};
//!
//! let curvature = array![1.0, 4.0, 25.0];
//! let surface = |x: &Array1<f64>| {
//!     let gradient = &curvature * x;
//!     (0.5 * x.dot(&gradient), gradient)
//! };
//! let mut sqnm = Sqnm::new(3, SqnmConfig::new(0.04))?;
//! let mut x = array![1.0, -0.5, 0.2];
//! for _ in 0..40 {
//!     let (energy, gradient) = surface(&x);
//!     if gradient.dot(&gradient).sqrt() < 1e-10 {
//!         break;
//!     }
//!     x = sqnm.step(x.view(), energy, gradient.view())?.point();
//! }
//! assert!(x.iter().all(|v| v.abs() < 1e-10));
//! # Ok::<(), rgmin::Error>(())
//! ```

use ndarray::{Array1, ArrayView1};

use crate::error::{Error, Result};
use crate::slq::sym_eigh;
use crate::step::{binding, max_atom_norm, non_finite};
use crate::vecops::{axpy, dot, nrm2, scale};

/// Overlap eigenvalues at or below this part of the largest one belong to
/// moves that repeat others. The paper takes the same value.
const SUBSPACE_CUTOFF: f64 = 1e-4;

/// Cosine of two successive gradients above which `alpha` grows.
const AGREEMENT: f64 = 0.2;

/// Largest `alpha` in units of `alpha0`.
const ALPHA_SPAN: f64 = 1e3;

/// Settings of [`Sqnm`].
///
/// Non-exhaustive: start from [`Self::new`] and chain the `with_*`
/// setters.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SqnmConfig {
    /// Inverse curvature of the first step, which is `-alpha0 g`, and the
    /// smallest one the feedback goes back to. The inverse of the largest
    /// curvature of the surface is a safe value.
    pub alpha0: f64,
    /// Moves whose curvature the model holds, at least 1.
    pub history: usize,
    /// Largest rise of the energy that [`Sqnm::step`] keeps. On a surface
    /// with noise it is the size of the noise in the energy; infinity
    /// keeps every point.
    pub max_rise: f64,
    /// Longest move of one atom (a triple of coordinates) in one step.
    /// `None`, and a value that is not positive and finite, cap nothing.
    pub max_move: Option<f64>,
}

with_setters!(SqnmConfig {
    with_alpha0 => alpha0: val f64,
    with_history => history: val usize,
    with_max_rise => max_rise: val f64,
    with_max_move => max_move: opt f64,
});

impl SqnmConfig {
    /// Ten moves, no rise of the energy and no cap. `alpha0` carries the
    /// units of the problem and has no default.
    #[must_use]
    pub fn new(alpha0: f64) -> Self {
        Self {
            alpha0,
            history: 10,
            max_rise: 0.0,
            max_move: None,
        }
    }

    fn validate(&self) -> Result<()> {
        let what = if !binding(self.alpha0) {
            "alpha0 must be positive and finite"
        } else if self.history == 0 {
            "history must hold at least one move"
        } else if self.max_rise.is_nan() || self.max_rise < 0.0 {
            "max_rise must not be negative"
        } else {
            return Ok(());
        };
        Err(Error::Sqnm { what })
    }
}

/// The hyperplane `normal . x = offset`. The normal has any length but
/// zero.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SqnmPlane<'a> {
    /// Normal of the plane.
    pub normal: ArrayView1<'a, f64>,
    /// `normal . x` on the plane.
    pub offset: f64,
}

impl<'a> SqnmPlane<'a> {
    /// The plane `normal . x = offset`.
    #[must_use]
    pub fn new(normal: ArrayView1<'a, f64>, offset: f64) -> Self {
        Self { normal, offset }
    }
}

/// One step of [`Sqnm`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct SqnmStep {
    /// Point the step starts from. It is the point of the call, moved
    /// onto the planes when there are any, or the point before it when
    /// [`Sqnm::step`] refused a rise of the energy.
    pub origin: Array1<f64>,
    /// The move from [`Self::origin`].
    pub step: Array1<f64>,
    /// `H^-1 n` for the unit vector `n` along the normal given to
    /// [`Sqnm::step_constrained`], without a cap. `None` without a normal.
    pub response: Option<Array1<f64>>,
    /// [`SqnmConfig::max_move`] shortened the step.
    pub capped: bool,
}

impl SqnmStep {
    /// The next point, `origin + step`.
    #[must_use]
    pub fn point(&self) -> Array1<f64> {
        &self.origin + &self.step
    }
}

/// Stored points and gradients of one SQNM optimization.
#[derive(Clone, Debug)]
pub struct Sqnm {
    dim: usize,
    config: SqnmConfig,
    alpha: f64,
    /// Oldest first, one more than the moves. The newest one is where the
    /// last step started.
    points: Vec<Array1<f64>>,
    gradients: Vec<Array1<f64>>,
    /// Energy of the newest point. A constrained step gives none.
    energy: Option<f64>,
    capped: bool,
}

impl Sqnm {
    /// An optimizer of `dim` coordinates without a history.
    pub fn new(dim: usize, config: SqnmConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            dim,
            config,
            alpha: config.alpha0,
            points: Vec::new(),
            gradients: Vec::new(),
            energy: None,
            capped: false,
        })
    }

    /// Forget the stored points and set `alpha` back to `alpha0`. The next
    /// step is `-alpha0 g`.
    pub fn reset(&mut self) {
        self.alpha = self.config.alpha0;
        self.points.clear();
        self.gradients.clear();
        self.energy = None;
    }

    /// The step from `x` with the energy and gradient there.
    ///
    /// An energy more than [`SqnmConfig::max_rise`] above the one before
    /// refuses `x`: the step then starts from the point before, without
    /// history and with half of `alpha`. The first step of a history is
    /// kept whatever its energy, because at `alpha0` the next one would
    /// repeat it. A refused argument leaves the state as it was.
    pub fn step(
        &mut self,
        x: ArrayView1<'_, f64>,
        energy: f64,
        gradient: ArrayView1<'_, f64>,
    ) -> Result<SqnmStep> {
        self.check(x, gradient)?;
        if !energy.is_finite() {
            return Err(non_finite());
        }
        let rises = self
            .energy
            .is_some_and(|before| energy - before > self.config.max_rise);
        if rises && self.points.len() > 1 {
            self.alpha = (0.5 * self.alpha).max(self.config.alpha0);
            self.keep_newest();
        } else {
            self.push(x, gradient);
            self.energy = Some(energy);
        }
        self.advance(None)
    }

    /// The step from `x` on every plane of `planes` and without a part
    /// along `normal`.
    ///
    /// The stored points are moved onto the planes and the stored
    /// gradients lose their parts across them, so planes that turn with
    /// the iterate keep the history. A point farther from the planes than
    /// [`SqnmConfig::max_move`] goes that far and starts a new history. The
    /// energy takes no part: on a constraint that moves it may rise.
    /// Without planes and without a normal this is the free step for a
    /// host that has no energy.
    ///
    /// Normals that are zero, not finite or linearly dependent are
    /// refused. A refused argument leaves the state as it was.
    ///
    /// The tangent plane of the unit sphere turns with the point:
    ///
    /// ```
    /// use ndarray::{Array1, array};
    /// use rgmin::{Sqnm, SqnmConfig, SqnmPlane};
    ///
    /// let curvature = array![1.0, 4.0, 25.0];
    /// let mut sqnm = Sqnm::new(3, SqnmConfig::new(0.04).with_max_move(0.2))?;
    /// let mut x: Array1<f64> = array![0.6, 0.0, 0.8];
    /// for _ in 0..60 {
    ///     let gradient = &curvature * &x;
    ///     let normal = &x / x.dot(&x).sqrt();
    ///     let plane = SqnmPlane::new(normal.view(), 1.0);
    ///     x = sqnm
    ///         .step_constrained(x.view(), gradient.view(), &[plane], None)?
    ///         .point();
    /// }
    /// // The lowest point of the sphere is the softest axis.
    /// assert!((x[0] - 1.0).abs() < 1e-12 && x[2].abs() < 1e-12);
    /// # Ok::<(), rgmin::Error>(())
    /// ```
    pub fn step_constrained(
        &mut self,
        x: ArrayView1<'_, f64>,
        gradient: ArrayView1<'_, f64>,
        planes: &[SqnmPlane<'_>],
        normal: Option<ArrayView1<'_, f64>>,
    ) -> Result<SqnmStep> {
        self.check(x, gradient)?;
        let planes = Frame::new(self.dim, planes)?;
        let normal = match normal {
            Some(normal) => Some(planes.reduce(self.dim, normal, 0.0)?.0),
            None => None,
        };
        self.push(x, gradient);
        self.energy = None;
        if planes.rows.is_empty() {
            return self.advance(normal);
        }
        for gradient in &mut self.gradients {
            planes.remove(gradient);
        }
        let newest = self.points.len() - 1;
        for i in 0..=newest {
            let mut shift = planes.shift(&self.points[i]);
            let short = i == newest && cap(self.config.max_move, &mut shift);
            self.points[i] += &shift;
            if short {
                // The stored points are on the planes and this one is not.
                self.alpha = self.config.alpha0;
                self.keep_newest();
            }
        }
        self.advance(normal)
    }

    fn check(&self, x: ArrayView1<'_, f64>, gradient: ArrayView1<'_, f64>) -> Result<()> {
        for got in [x.len(), gradient.len()] {
            if got != self.dim {
                return Err(Error::Dim { got, dim: self.dim });
            }
        }
        if x.iter().chain(gradient).all(|v| v.is_finite()) {
            Ok(())
        } else {
            Err(non_finite())
        }
    }

    fn push(&mut self, x: ArrayView1<'_, f64>, gradient: ArrayView1<'_, f64>) {
        if self.points.len() > self.config.history {
            self.points.remove(0);
            self.gradients.remove(0);
        }
        self.points.push(x.to_owned());
        self.gradients.push(gradient.to_owned());
    }

    fn keep_newest(&mut self) {
        let moves = self.points.len() - 1;
        self.points.drain(..moves);
        self.gradients.drain(..moves);
    }

    /// The step from the newest stored point.
    fn advance(&mut self, normal: Option<Array1<f64>>) -> Result<SqnmStep> {
        let newest = self.points.len() - 1;
        if newest > 0 {
            self.alpha = self.next_alpha(&self.gradients[newest - 1..], normal.as_ref());
        }
        let (mut step, response) = Curvature::measure(&self.points, &self.gradients, self.alpha)
            .and_then(|curvature| curvature.step(&self.gradients[newest], normal.as_ref()))
            .inspect_err(|_| self.reset())?;
        self.capped = cap(self.config.max_move, &mut step);
        Ok(SqnmStep {
            origin: self.points[newest].clone(),
            step,
            response,
            capped: self.capped,
        })
    }

    /// `alpha` after the last step, from the gradients at its two ends
    /// without their parts along `normal`.
    fn next_alpha(&self, ends: &[Array1<f64>], normal: Option<&Array1<f64>>) -> f64 {
        let tangent = |gradient: &Array1<f64>| {
            let mut tangent = gradient.clone();
            if let Some(n) = normal {
                axpy(-dot(n.view(), gradient.view()), n.view(), &mut tangent);
            }
            tangent
        };
        let (before, after) = (tangent(&ends[0]), tangent(&ends[1]));
        let lengths = nrm2(before.view()) * nrm2(after.view());
        let agree = dot(before.view(), after.view()) > AGREEMENT * lengths;
        let factor = match (agree, self.capped) {
            (true, false) => 1.05,
            (true, true) => 0.99,
            (false, _) => 0.85,
        };
        let smallest = self.config.alpha0;
        (factor * self.alpha).clamp(smallest, ALPHA_SPAN * smallest)
    }
}

/// Shorten `v` until its longest atom moves `max_move`.
fn cap(max_move: Option<f64>, v: &mut Array1<f64>) -> bool {
    let Some(limit) = max_move.filter(|limit| binding(*limit)) else {
        return false;
    };
    let longest = max_atom_norm(v.view());
    if longest > limit {
        scale(limit / longest, v);
        true
    } else {
        false
    }
}

/// The planes of one call with orthonormal normals.
struct Frame {
    rows: Vec<(Array1<f64>, f64)>,
}

impl Frame {
    fn new(dim: usize, planes: &[SqnmPlane<'_>]) -> Result<Self> {
        let mut frame = Self { rows: Vec::new() };
        for plane in planes {
            if !plane.offset.is_finite() {
                return Err(Error::Sqnm {
                    what: "the offset of a plane is not finite",
                });
            }
            let row = frame.reduce(dim, plane.normal, plane.offset)?;
            frame.rows.push(row);
        }
        Ok(frame)
    }

    /// The unit normal and the offset that, together with the rows, name
    /// the same points as `normal . x = offset`.
    fn reduce(
        &self,
        dim: usize,
        normal: ArrayView1<'_, f64>,
        mut offset: f64,
    ) -> Result<(Array1<f64>, f64)> {
        if normal.len() != dim {
            return Err(Error::Dim {
                got: normal.len(),
                dim,
            });
        }
        let mut unit = normal.to_owned();
        // The second pass removes the rounding of the first one.
        for _ in 0..2 {
            for (row, value) in &self.rows {
                let along = dot(row.view(), unit.view());
                axpy(-along, row.view(), &mut unit);
                offset -= along * value;
            }
        }
        // Every subtraction rounds to half an epsilon of the normal, and
        // every row is orthogonal to the others within a few of them. What
        // is shorter than the sum of those errors is no direction.
        let left = nrm2(unit.view());
        let rounding = 8.0 * (self.rows.len() + 1) as f64 * f64::EPSILON * nrm2(normal);
        if left > rounding && left.is_finite() {
            scale(1.0 / left, &mut unit);
            Ok((unit, offset / left))
        } else {
            Err(Error::Sqnm {
                what: "a normal is zero, not finite, or in the span of the others",
            })
        }
    }

    /// The displacement that takes `x` onto every plane.
    fn shift(&self, x: &Array1<f64>) -> Array1<f64> {
        let mut shift = Array1::zeros(x.len());
        for (row, offset) in &self.rows {
            axpy(offset - dot(row.view(), x.view()), row.view(), &mut shift);
        }
        shift
    }

    /// Take the parts along the normals out of `v`.
    fn remove(&self, v: &mut Array1<f64>) {
        for (row, _) in &self.rows {
            axpy(-dot(row.view(), v.view()), row.view(), v);
        }
    }
}

/// The inverse Hessian of the model.
struct Curvature {
    /// Inverse curvature outside the measured directions.
    alpha: f64,
    /// Orthonormal directions, each with its inverse curvature.
    measured: Vec<(Array1<f64>, f64)>,
}

impl Curvature {
    fn measure(points: &[Array1<f64>], gradients: &[Array1<f64>], alpha: f64) -> Result<Self> {
        let (mut moves, mut changes) = (Vec::new(), Vec::new());
        for (x, g) in points.windows(2).zip(gradients.windows(2)) {
            let mut step = &x[1] - &x[0];
            let length = nrm2(step.view());
            if length > 0.0 {
                let mut change = &g[1] - &g[0];
                scale(1.0 / length, &mut step);
                scale(1.0 / length, &mut change);
                moves.push(step);
                changes.push(change);
            }
        }
        let m = moves.len();
        let overlap = sym_eigh(&products(&moves, &moves), m)?;
        let largest = overlap.values.last().copied().unwrap_or(0.0);
        let (mut basis, mut images) = (Vec::new(), Vec::new());
        for k in 0..m {
            let value = overlap.values[k];
            if value > SUBSPACE_CUTOFF * largest {
                let weights = |i: usize| overlap.vectors[i * m + k] / value.sqrt();
                basis.push(combine(&moves, weights));
                images.push(combine(&changes, weights));
            }
        }
        // The eigensolver takes the mean of the two triangles.
        let rank = basis.len();
        let hessian = sym_eigh(&products(&basis, &images), rank)?;
        let measured = (0..rank)
            .map(|k| {
                let weights = |i: usize| hessian.vectors[i * rank + k];
                let direction = combine(&basis, weights);
                let mut residue = combine(&images, weights);
                let value = hessian.values[k];
                axpy(-value, direction.view(), &mut residue);
                let residue = nrm2(residue.view());
                let inverse = 1.0 / (value * value + residue * residue).sqrt();
                // A linear stretch of the surface shows no curvature.
                (direction, if inverse.is_finite() { inverse } else { alpha })
            })
            .collect();
        Ok(Self { alpha, measured })
    }

    /// `H^-1 v`.
    fn solve(&self, v: &Array1<f64>) -> Array1<f64> {
        let mut out = v.clone();
        scale(self.alpha, &mut out);
        for (direction, inverse) in &self.measured {
            let along = dot(direction.view(), v.view());
            axpy(along * (inverse - self.alpha), direction.view(), &mut out);
        }
        out
    }

    /// The minimum of the model across `normal`, and `H^-1 normal`.
    fn step(
        &self,
        gradient: &Array1<f64>,
        normal: Option<&Array1<f64>>,
    ) -> Result<(Array1<f64>, Option<Array1<f64>>)> {
        let mut step = self.solve(gradient);
        let response = normal.map(|normal| {
            let response = self.solve(normal);
            let along = dot(normal.view(), step.view()) / dot(normal.view(), response.view());
            axpy(-along, response.view(), &mut step);
            response
        });
        scale(-1.0, &mut step);
        if step
            .iter()
            .chain(response.iter().flatten())
            .all(|v| v.is_finite())
        {
            Ok((step, response))
        } else {
            Err(Error::Sqnm {
                what: "the step is not finite",
            })
        }
    }
}

/// `a_i . b_j`, row-major.
fn products(a: &[Array1<f64>], b: &[Array1<f64>]) -> Vec<f64> {
    a.iter()
        .flat_map(|a| b.iter().map(|b| dot(a.view(), b.view())))
        .collect()
}

/// `sum_i weights(i) rows_i`.
fn combine(rows: &[Array1<f64>], weights: impl Fn(usize) -> f64) -> Array1<f64> {
    let mut sum = Array1::zeros(rows[0].len());
    for (i, row) in rows.iter().enumerate() {
        axpy(weights(i), row.view(), &mut sum);
    }
    sum
}
