//! The matrix and the energy scale that a session keeps for its metric from one
//! step to the next.
//!
//! The metric is `μ P(x)`. `P` is assembled from the geometry, and `μ` carries
//! the units and the stiffness of the objective. An optimizer that forms every
//! direction anew from its pairs and the metric asks for [`Follow::Closely`]:
//! `P` belongs to the present point, and the last step gives `μ`
//! ([`pair_scale`]). The first step takes `μ = 1`. An optimizer that carries
//! a vector from step to step in the metric asks for [`Follow::Loosely`]: `P`
//! stays until an atom has moved half a nearest-neighbour distance, with the
//! scale of one probe.

use ndarray::{Array1, ArrayView1};

use super::blocks::Blocks;
use super::geom::Lattice;
use super::{
    Exec, Metric, Settings, dot, finish_mu, max_atom_displacement, needs_rebuild, probe_ratio,
    usable_mu,
};
use crate::error::Result;

/// Residual and number of products at which the solve of [`pair_scale`] ends.
const PAIR_RTOL: f64 = 1.0e-2;
const PAIR_LIMIT: usize = 64;

/// Least cosine between a step and its change of the gradient that
/// [`pair_scale`] divides by.
const LEAST_COSINE: f64 = 0.1;

/// How closely a session wants its metric to follow the points.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Follow {
    /// One matrix until an atom has moved half a nearest-neighbour distance,
    /// with the scale of a probe.
    #[default]
    Loosely,
    /// The matrix of the present point, with the scale of the last step.
    Closely,
}

/// What decides about a new matrix of a metric.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Rebuild {
    /// Every refresh assembles it and probes its scale.
    Always,
    /// [`Follow`].
    Cheap,
    /// Half a nearest-neighbour distance, whatever [`Follow`] asks for.
    Costly,
    /// [`Follow::Closely`] keeps it, because it is the same at every point.
    Constant,
}

/// Displacement of one step and the change of the gradient over it.
#[derive(Clone, Debug)]
struct Step {
    s: Vec<f64>,
    y: Vec<f64>,
}

/// The energy scale of a metric.
#[derive(Clone, Debug)]
pub(super) struct Scale {
    /// `None` until the first refresh, unless the caller gave it.
    mu: Option<f64>,
    /// The caller gave `mu`, and it stays.
    pub(super) fixed: bool,
    /// Probe again whenever the matrix is new.
    recalc: bool,
    /// An estimate below 1 becomes 1.
    pub(super) floor: bool,
    /// The first scale where neither a step nor a probe gives one.
    fallback: f64,
    /// Point and gradient where the present step of the session began.
    start: Option<(Array1<f64>, Array1<f64>)>,
    /// The last step of the session.
    step: Option<Step>,
}

impl Scale {
    pub(super) fn new(mu: Option<f64>, recalc: bool) -> Result<Self> {
        Ok(Self {
            mu: usable_mu(mu)?,
            fixed: mu.is_some() && !recalc,
            recalc,
            floor: false,
            fallback: 1.0,
            start: None,
            step: None,
        })
    }

    /// The present step, when it ends at `x` with the gradient `g`.
    fn step_to(&self, x: &Array1<f64>, g: &Array1<f64>) -> Option<Step> {
        let (from, here) = self.start.as_ref()?;
        if x.len() != from.len() || g.len() != here.len() {
            return None;
        }
        let change = |new: &Array1<f64>, old| new.iter().zip(old).map(|(a, b)| a - b).collect();
        Some(Step {
            s: change(x, from),
            y: change(g, here),
        })
    }

    /// The scale of the matrix `unit` that a step shows.
    fn shown_by(&self, step: &Step, unit: &Metric) -> Option<f64> {
        if self.fixed || step.s.len() != unit.dim() || step.y.len() != unit.dim() {
            return None;
        }
        finish_mu(pair_scale(unit, &step.s, &step.y), self.floor).ok()
    }
}

/// `μ = yᵀ P⁻¹ y / |sᵀ y|` for a step `s`, the change `y` of the gradient over
/// it and a metric `P` at scale 1, the self-scaling of Oren and Luenberger,
/// Manage. Sci. 20, 845 (1974), <https://doi.org/10.1287/mnsc.20.5.845>. Not
/// finite when the step shows no curvature.
///
/// The metric measures `s` by `sᵀPs = |s|²` and `y` by `yᵀP⁻¹y = |y|²`. The
/// scale is then the ratio of the two lengths over the cosine between `s` and
/// `y`. It would grow without bound where they are at right angles, and every
/// later step would be too short to correct it. [`LEAST_COSINE`] therefore
/// limits it to a multiple of the ratio. A step of negative curvature gives the
/// size of that curvature.
///
/// `|y|²` is the share of the Rayleigh quotient `sᵀy / sᵀPs` plus that of the
/// part of `y` that the metric at this quotient leaves. A solve that starts
/// from zero gives the second share with an error of second order in its
/// residual, so a loose one is enough.
fn pair_scale(metric: &Metric, s: &[f64], y: &[f64]) -> f64 {
    let mut ps = vec![0.0; s.len()];
    metric.product(s, &mut ps);
    let square = dot(s, &ps);
    let along = dot(s, y) / square;
    let left: Vec<f64> = y.iter().zip(&ps).map(|(y, ps)| y - along * ps).collect();
    let across = metric
        .solve_loosely(&left, PAIR_RTOL, PAIR_LIMIT)
        .map_or(0.0, |solved| dot(&left, &solved));
    let ratio = (along * along + across.max(0.0) / square).sqrt();
    ratio * ratio / along.abs().max(LEAST_COSINE * ratio)
}

/// A metric between the steps of a session.
#[derive(Clone, Debug)]
pub(crate) struct Held {
    pub(super) settings: Settings,
    threads: Option<usize>,
    pub(super) rebuild: Rebuild,
    pub(super) follow: Follow,
    /// Marks the coordinates that do not move. Empty where all of them do.
    frozen: Vec<u8>,
    /// The matrix with its scale, which is 1 while the scale is unknown.
    metric: Option<Metric>,
    pub(super) scale: Scale,
    /// Length that the rebuild rules compare a move with.
    r_nn: f64,
    built_at: Option<Array1<f64>>,
}

impl Held {
    /// No matrix yet. The first refresh assembles one.
    pub(super) fn new(
        settings: Settings,
        threads: Option<usize>,
        rebuild: Rebuild,
        scale: Scale,
    ) -> Self {
        let settings = if scale.fixed {
            settings
        } else {
            settings.of_a_model()
        };
        Self {
            settings,
            threads,
            rebuild,
            follow: Follow::default(),
            frozen: Vec::new(),
            metric: None,
            scale,
            r_nn: 1.0,
            built_at: None,
        }
    }

    /// A bonded model without a matrix yet.
    pub(super) fn of_model(
        settings: Settings,
        threads: Option<usize>,
        mu: Option<f64>,
        recalc_mu: bool,
    ) -> Result<Self> {
        let rebuild = if recalc_mu {
            Rebuild::Always
        } else {
            Rebuild::Cheap
        };
        let scale = Scale::new(mu, recalc_mu)?;
        Ok(Self::new(settings, threads, rebuild, scale))
    }

    /// The metric in the units of the objective. `None` until its scale is known.
    pub(crate) fn metric(&self) -> Option<&Metric> {
        self.scale.mu.and(self.metric.as_ref())
    }

    /// The threads that the caller asked for.
    pub(crate) fn threads(&self) -> Option<usize> {
        self.threads
    }

    /// Works on `exec` from here on, which has the `threads` of the caller.
    pub(crate) fn run_on(&mut self, threads: Option<usize>, exec: &Exec) {
        self.threads = threads;
        self.settings.exec = exec.clone();
        if let Some(metric) = &mut self.metric {
            metric.set_exec(exec);
        }
    }

    /// Leaves out the coordinates that `frozen` marks from here on.
    pub(crate) fn freeze(&mut self, frozen: &[u8]) {
        self.frozen = frozen.to_vec();
        if let Some(metric) = &mut self.metric {
            metric.freeze(&self.frozen);
        }
    }

    /// Takes the matrix at scale 1 and the length that belong to `positions`.
    pub(super) fn seed(&mut self, built: (Metric, f64), positions: ArrayView1<f64>) {
        let unit = self.renew(built, positions);
        self.metric = Some(unit.scaled(self.scale.mu.unwrap_or(1.0)));
    }

    /// [`Self::seed`] for a bonded model.
    pub(super) fn seed_model(&mut self, built: (Blocks, f64), positions: ArrayView1<f64>) {
        let (blocks, r_nn) = built;
        let unit = Metric::of_blocks(blocks, self.settings.clone());
        self.seed((unit, r_nn), positions);
    }

    /// The next refresh assembles the matrix again.
    pub(super) fn forget_place(&mut self) {
        self.built_at = None;
    }

    fn renew(&mut self, built: (Metric, f64), positions: ArrayView1<f64>) -> Metric {
        let (mut unit, r_nn) = built;
        unit.freeze(&self.frozen);
        self.r_nn = r_nn;
        self.built_at = Some(positions.to_owned());
        unit
    }

    /// Brings the metric to `positions`, where the gradient is `here`.
    ///
    /// `build` assembles the matrix at scale 1 and returns it with its
    /// nearest-neighbour distance. `probe` estimates the scale of a matrix with
    /// one more gradient, from that distance. A failed estimate keeps the scale.
    /// `Ok(true)` when the matrix was replaced.
    pub(super) fn refresh(
        &mut self,
        positions: ArrayView1<f64>,
        here: &Array1<f64>,
        probe: impl FnOnce(&Metric, f64) -> Result<f64>,
        build: impl FnOnce() -> Result<(Metric, f64)>,
    ) -> Result<bool> {
        let first = self.scale.mu.is_none();
        let closely = self.follow == Follow::Closely && self.rebuild != Rebuild::Always;
        let built_at = self.built_at.as_ref();
        let moved = built_at.map_or(f64::INFINITY, |at| {
            max_atom_displacement(at.view(), positions)
        });
        let holds = match self.rebuild {
            _ if first => moved == 0.0,
            Rebuild::Always => false,
            Rebuild::Cheap if closely => moved == 0.0,
            Rebuild::Constant if closely => true,
            _ => !needs_rebuild(moved, self.r_nn),
        };
        let kept = self.metric.as_ref().filter(|_| holds).map(Metric::unit);
        let renewed = kept.is_none();
        let unit = match kept {
            Some(unit) => unit,
            None => self.renew(build()?, positions),
        };
        let step = self.scale.step.take();
        self.scale.start = None;
        let mut mu = None;
        if closely && !self.scale.fixed {
            mu = step.and_then(|step| self.scale.shown_by(&step, &unit));
            self.scale.start = Some((positions.to_owned(), here.clone()));
        }
        let probes = !closely || self.rebuild == Rebuild::Costly;
        let due = first || (renewed && self.scale.recalc);
        if mu.is_none() && probes && due {
            let ratio = probe(&unit, self.r_nn);
            mu = ratio.and_then(|mu| finish_mu(mu, self.scale.floor)).ok();
        }
        let mu = mu.or(self.scale.mu).unwrap_or(self.scale.fallback);
        self.scale.mu = Some(mu);
        self.metric = Some(unit.scaled(mu));
        Ok(renewed || first)
    }

    /// [`Self::refresh`] for a bonded model. The probe of its scale has the
    /// period of `lattice`.
    pub(super) fn refresh_model<G>(
        &mut self,
        positions: ArrayView1<f64>,
        here: &Array1<f64>,
        lattice: &Lattice,
        grad: G,
        build: impl FnOnce() -> Result<(Blocks, f64)>,
    ) -> Result<bool>
    where
        G: FnMut(ArrayView1<f64>) -> Array1<f64>,
    {
        let settings = self.settings.clone();
        self.refresh(
            positions,
            here,
            |unit, r_nn| probe_ratio(unit, positions, r_nn, lattice, Some(here), grad),
            || build().map(|(blocks, r_nn)| (Metric::of_blocks(blocks, settings), r_nn)),
        )
    }

    /// The step that began at the last refresh ends at `x` with the gradient `g`.
    pub(crate) fn end_step(&mut self, x: &Array1<f64>, g: &Array1<f64>) {
        if let Some(step) = self.scale.step_to(x, g) {
            self.scale.step = Some(step);
            self.scale.start = None;
        }
    }

    /// Takes a displacement `s` and the change `y` of the gradient over it from
    /// the caller. They give the scale at once, so the metric serves a caller
    /// who never refreshes it. Without a matrix they wait for the first refresh.
    pub(crate) fn take_pair(&mut self, s: ArrayView1<f64>, y: ArrayView1<f64>) {
        let step = Step {
            s: s.to_vec(),
            y: y.to_vec(),
        };
        let Some(unit) = self.metric.as_ref().map(Metric::unit) else {
            self.scale.step = Some(step);
            return;
        };
        if let Some(mu) = self.scale.shown_by(&step, &unit) {
            self.scale.mu = Some(mu);
            self.metric = Some(unit.scaled(mu));
        }
    }

    /// The scale after the present step, which has come to the point and the
    /// gradient `at`. It takes a product and a loose solve while that step has
    /// not entered the metric. `None` until the first refresh.
    pub(crate) fn scale_after(&self, at: Option<(&Array1<f64>, &Array1<f64>)>) -> Option<f64> {
        let mu = self.scale.mu?;
        let present = at.and_then(|(x, g)| self.scale.step_to(x, g));
        let step = present.as_ref().or(self.scale.step.as_ref());
        let shown = step
            .zip(self.metric.as_ref())
            .and_then(|(step, metric)| self.scale.shown_by(step, &metric.unit()));
        Some(shown.unwrap_or(mu))
    }

    /// Takes over the last step of the session from the metric that this one
    /// replaces. `same_kind` tells that the scales of both are comparable.
    pub(crate) fn continue_from(&mut self, old: &mut Self, same_kind: bool) {
        self.scale.start = old.scale.start.take();
        self.scale.step = old.scale.step.take();
        if let Some(mu) = old.scale.mu.filter(|_| same_kind) {
            self.scale.fallback = mu;
        }
    }
}

#[cfg(test)]
mod tests {
    use ndarray::array;

    use super::super::{Csr, Matrix};
    use super::*;

    /// A chain with stiff and soft links, as a metric at scale 1.
    fn chain(n: usize) -> Metric {
        chain_of(n, 1.0)
    }

    /// The matrix of [`chain`] times `factor`, at scale 1.
    fn chain_of(n: usize, factor: f64) -> Metric {
        let mut rows = Csr {
            n,
            row_ptr: vec![0],
            col_idx: Vec::new(),
            val: Vec::new(),
            diag: Vec::new(),
        };
        let link = |i: usize| 1.0 + (i % 5) as f64 * 3.0;
        for i in 0..n {
            let (left, right) = (factor * link(i), factor * link(i + 1));
            let diagonal = left + right + 0.1 * factor;
            let row = [
                (i.checked_sub(1), -left),
                (Some(i), diagonal),
                (Some(i + 1).filter(|j| *j < n), -right),
            ];
            for (column, value) in row {
                if let Some(column) = column {
                    rows.col_idx.push(column);
                    rows.val.push(value);
                }
            }
            rows.diag.push(diagonal);
            rows.row_ptr.push(rows.val.len());
        }
        Metric::new(Matrix::Rows(rows), Settings::on(Exec::default()))
    }

    fn wave(n: usize, k: usize) -> Array1<f64> {
        (0..n)
            .map(|i| ((i * k + 3) % 11) as f64 / 7.0 - 0.6)
            .collect()
    }

    #[test]
    fn a_step_on_the_model_itself_shows_its_factor() {
        let metric = chain(30);
        let s = wave(30, 4);
        for factor in [1.0 / 27.2, 1.0, 23.06, 96.5] {
            let y = metric.apply(s.view()) * factor;
            let mu = pair_scale(&metric, &s.to_vec(), &y.to_vec());
            assert!((mu / factor - 1.0).abs() < 1e-12, "{mu} for {factor}");
        }
    }

    #[test]
    fn the_loose_solve_gives_the_ratio_of_the_exact_one() {
        let metric = chain(60);
        let (s, other) = (wave(60, 4), wave(60, 7));
        // An objective that is stiffer than the model along a second direction.
        let y = metric.apply(s.view()) * 2.0 + metric.apply(other.view()) * 0.7;
        let exact = y.dot(&metric.solve(y.view()).expect("solution")) / s.dot(&y);
        let mu = pair_scale(&metric, &s.to_vec(), &y.to_vec());
        assert!(mu > s.dot(&y) / s.dot(&metric.apply(s.view())));
        assert!((mu / exact - 1.0).abs() < 1e-3, "{mu} against {exact}");
    }

    #[test]
    fn a_step_at_right_angles_to_its_change_gives_a_bounded_scale() {
        let metric = chain(40);
        let (s, other) = (wave(40, 4), wave(40, 7));
        let (ps, pt) = (metric.apply(s.view()), metric.apply(other.view()));
        // The part of the second change that the metric sees across the step.
        let across = &pt - &ps * (s.dot(&pt) / s.dot(&ps));
        let ratio =
            (across.dot(&metric.solve(across.view()).expect("solution")) / s.dot(&ps)).sqrt();
        for along in [0.0, 1e-9, -1e-9, 1e-3, -1e-3] {
            let y = &across + &(&ps * (along * ratio));
            let mu = pair_scale(&metric, &s.to_vec(), &y.to_vec());
            assert!(
                (mu / (ratio / LEAST_COSINE) - 1.0).abs() < 1e-2,
                "{along}: {mu}"
            );
        }
        // Either sign of a curvature along the step gives its size.
        let bent = pair_scale(&metric, &s.to_vec(), &(&ps * -2.0).to_vec());
        assert!((bent - 2.0).abs() < 1e-12);
    }

    #[test]
    fn a_step_without_a_curvature_leaves_the_scale() {
        let metric = chain(12);
        let s = wave(12, 4).to_vec();
        let y = metric.apply(wave(12, 4).view()).to_vec();
        let scale = Scale::new(None, false).expect("scale");
        let shown = |s: &[f64], y: &[f64]| {
            let step = Step {
                s: s.to_vec(),
                y: y.to_vec(),
            };
            scale.shown_by(&step, &metric)
        };
        assert!(shown(&s, &y).is_some());
        assert_eq!(shown(&[0.0; 12], &y), None);
        assert_eq!(shown(&s, &[0.0; 12]), None);
        assert_eq!(shown(&s, &[f64::NAN; 12]), None);
        assert_eq!(shown(&s, &[f64::INFINITY; 12]), None);
    }

    /// A metric whose matrix is `1 + x_0` times the chain, and the number of its
    /// assemblies.
    struct Growing {
        held: Held,
        built: usize,
    }

    impl Growing {
        fn new(rebuild: Rebuild, follow: Follow, mu: Option<f64>) -> Self {
            let scale = Scale::new(mu, rebuild == Rebuild::Always).expect("scale");
            let settings = Settings::on(Exec::default());
            let mut held = Held::new(settings, None, rebuild, scale);
            held.follow = follow;
            Self { held, built: 0 }
        }

        /// A refresh at `x` whose probe finds `probed`.
        fn refresh(&mut self, x: &Array1<f64>, g: &Array1<f64>, probed: f64) -> bool {
            let built = &mut self.built;
            let build = || {
                *built += 1;
                Ok((chain_of(x.len(), 1.0 + x[0]), 1.0))
            };
            let probe = |_: &Metric, _| Ok(probed);
            let replaced = self.held.refresh(x.view(), g, probe, build);
            replaced.expect("refresh")
        }

        fn mu(&self) -> f64 {
            self.held.scale_after(None).expect("scale")
        }
    }

    #[test]
    fn closely_takes_the_matrix_and_the_scale_of_the_last_step() {
        let mut metric = Growing::new(Rebuild::Cheap, Follow::Closely, None);
        let x0 = Array1::zeros(9);
        let g0 = wave(9, 5);
        assert!(metric.held.metric().is_none());
        assert!(metric.refresh(&x0, &g0, 7.0));
        // Nothing asked for the probe.
        assert_eq!((metric.mu(), metric.built), (1.0, 1));
        let x1 = &x0 + &(wave(9, 4) * 0.01);
        let change = chain(9).apply((&x1 - &x0).view()) * 3.0;
        let g1 = &g0 + &change;
        let ahead = metric.held.scale_after(Some((&x1, &g1))).expect("scale");
        assert!((ahead - 3.0).abs() < 1e-12);
        metric.held.end_step(&x1, &g1);
        assert!(metric.refresh(&x1, &g1, 7.0));
        assert_eq!(metric.built, 2);
        let grown = 1.0 + x1[0];
        assert!((metric.mu() * grown - 3.0).abs() < 1e-12);
        // At the same point nothing changes.
        metric.held.end_step(&x1, &g1);
        let before = metric.mu();
        assert!(!metric.refresh(&x1, &g1, 7.0));
        assert_eq!((metric.mu(), metric.built), (before, 2));
    }

    #[test]
    fn loosely_holds_the_matrix_and_the_scale_of_the_probe() {
        let mut metric = Growing::new(Rebuild::Cheap, Follow::Loosely, None);
        let (x0, g0) = (Array1::zeros(9), wave(9, 5));
        assert!(metric.refresh(&x0, &g0, 7.0));
        let x1 = &x0 + 0.1;
        metric.held.end_step(&x1, &(&g0 * 2.0));
        assert!(!metric.refresh(&x1, &g0, 8.0));
        assert_eq!((metric.mu(), metric.built), (7.0, 1));
        let x2 = &x0 + 1.0;
        assert!(metric.refresh(&x2, &g0, 8.0));
        assert_eq!((metric.mu(), metric.built), (7.0, 2));
    }

    #[test]
    fn the_scale_of_the_caller_stays() {
        let mut metric = Growing::new(Rebuild::Cheap, Follow::Closely, Some(2.5));
        let (x0, g0) = (Array1::zeros(9), wave(9, 5));
        metric.refresh(&x0, &g0, 7.0);
        let x1 = &x0 + 0.1;
        metric.held.end_step(&x1, &(&g0 * 2.0));
        metric
            .held
            .take_pair(array![1.0].view(), array![1.0].view());
        metric.refresh(&x1, &g0, 7.0);
        assert_eq!((metric.mu(), metric.built), (2.5, 2));
    }

    #[test]
    fn a_costly_matrix_stays_and_takes_the_scale_of_the_step() {
        let mut metric = Growing::new(Rebuild::Costly, Follow::Closely, None);
        let (x0, g0) = (Array1::zeros(9), wave(9, 5));
        metric.refresh(&x0, &g0, 7.0);
        assert_eq!(metric.mu(), 7.0);
        let x1 = &x0 + &(wave(9, 4) * 0.1);
        let g1 = &g0 + &(chain(9).apply((&x1 - &x0).view()) * 3.0);
        metric.held.end_step(&x1, &g1);
        assert!(!metric.refresh(&x1, &g1, 7.0));
        assert!((metric.mu() - 3.0).abs() < 1e-12);
        assert_eq!(metric.built, 1);
    }

    #[test]
    fn a_new_metric_goes_on_with_the_last_step() {
        let mut old = Growing::new(Rebuild::Cheap, Follow::Closely, None);
        let (x0, g0) = (Array1::zeros(9), wave(9, 5));
        old.refresh(&x0, &g0, 7.0);
        let x1 = &x0 + &(wave(9, 4) * 0.01);
        let rise = chain(9).apply((&x1 - &x0).view()) * 3.0;
        old.held.end_step(&x1, &(&g0 + &rise));
        let mut new = Growing::new(Rebuild::Cheap, Follow::Closely, None);
        new.held.continue_from(&mut old.held, true);
        new.refresh(&x0, &g0, 7.0);
        assert!((new.mu() - 3.0).abs() < 1e-12);
        // A step that went nowhere leaves the scale of the metric before.
        new.held.end_step(&x0, &g0);
        let mut last = Growing::new(Rebuild::Cheap, Follow::Closely, None);
        last.held.continue_from(&mut new.held, true);
        last.refresh(&x1, &g0, 7.0);
        assert_eq!(last.mu(), new.mu());
    }

    #[test]
    fn a_pair_of_the_caller_counts_at_once() {
        let mut metric = Growing::new(Rebuild::Cheap, Follow::Closely, None);
        let (x0, g0) = (Array1::zeros(9), wave(9, 5));
        let s = wave(9, 4);
        let along = chain(9).apply(s.view());
        metric.held.take_pair(s.view(), (&along * 5.0).view());
        metric.refresh(&x0, &g0, 7.0);
        assert!((metric.mu() - 5.0).abs() < 1e-12);
        metric.held.take_pair(s.view(), (&along * 6.0).view());
        assert!((metric.mu() - 6.0).abs() < 1e-12);
        let solved = metric.held.metric().expect("metric").solve(along.view());
        let back = solved.expect("solution") * 6.0;
        assert!((&back - &s).iter().all(|d| d.abs() < 1e-7));
    }
}
