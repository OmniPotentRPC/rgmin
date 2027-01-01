//! One step of an rgmin session, called from Python.
//!
//! The host owns the loop. ASE's `Optimizer.run` is that loop: each
//! `step` evaluates the atoms through the callback and advances the
//! session. L-BFGS defaults here to the ASE length control
//! ([`rgmin::LbfgsStep::Scaled`]). `eon_cap` selects the crate default,
//! the line-search-free eOn cap. `wolfe` is the strong Wolfe search.

use std::cell::RefCell;
use std::sync::{Arc, Mutex};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rgmin::{
    Accept, ApplyBlockPreconditioner, ApplyHessian, Control, DEFAULT_ATOM_MAXMOVE, Error,
    ExpParams, FireConfig, FireKind, FirePreset, Ghost, GpMinConfig, GromacsCgConfig,
    GromacsLbfgsConfig, GromacsSteepConfig, LbfgsH0, LbfgsPairs, LbfgsStep, LevelSetConstraint,
    Lindh, LindhParams, LineSearch, ManifoldFactor, Method, Neighbours, Oracle, PreconSpec,
    PriorStrategy, RiemannianManifold, SearchStep, Solver, SpdMetric, Status, StiefelRetraction,
    StopNorm, SuppliedSearch, lowest_eigenpairs as solve_lowest_eigenpairs,
    lowest_eigenpairs_precond,
};

#[pyclass]
struct Session {
    solver: Solver,
    stop: Option<Status>,
}

fn control(dt: f64) -> Control {
    Control::default()
        .with_maxiter(1_000_000)
        .with_gtol(1e-12)
        .with_istep(if dt.is_finite() && dt > 0.0 { dt } else { 1.0 })
        .with_maxmove(None)
        .with_stop_norm(StopNorm::MaxAtom)
}

fn session_method(kind: &str, memory: usize) -> PyResult<Method> {
    if kind == "cg" {
        return Ok(Method::polak_ribiere_plus());
    }
    match Method::from_name(kind) {
        Ok(Method::Lbfgs { .. }) => Ok(Method::lbfgs_with_memory(memory.max(1))),
        Ok(Method::Newton { .. } | Method::Dogleg) => Err(PyValueError::new_err(format!(
            "method {kind} needs a dense Hessian, which a gradient callback does not supply"
        ))),
        Ok(Method::Pso { .. }) => Err(PyValueError::new_err(
            "method pso needs a bounded objective, which a gradient callback does not supply",
        )),
        Ok(method) => Ok(method),
        Err(err) => Err(PyValueError::new_err(err.to_string())),
    }
}

fn session_accept(accept: Option<&str>, downhill: bool) -> PyResult<Accept> {
    match accept {
        None if downhill => Ok(Accept::Energy),
        None | Some("none") => Ok(Accept::None),
        Some("energy") => Ok(Accept::Energy),
        Some("nonmonotone") => Ok(Accept::Nonmonotone),
        Some(other) => Err(PyValueError::new_err(format!(
            "accept is none, energy or nonmonotone, not {other}"
        ))),
    }
}

fn value_error(err: Error) -> PyErr {
    PyValueError::new_err(err.to_string())
}

#[pymethods]
impl Session {
    /// `kind` is any gradient-only token of `Method::from_name`.
    /// `cg` is Polak-Ribiere-Plus. `newton`, `rfo`, `dogleg` and `pso`
    /// are refused: they need a Hessian or a box.
    ///
    /// `max_atom` caps the longest per-atom displacement and `maxmove`
    /// the Euclidean length of the whole step; a non-positive value
    /// leaves that cap off. Omitted, every method except `gromacs-steep`,
    /// `gromacs-cg`, `rcg`, and `gromacs-lbfgs` uses the generic per-atom
    /// cap. Those four leave it off, so the step scale `h` and the line
    /// search are the only displacement limits. `h0` is the fixed L-BFGS inverse-Hessian
    /// scale. `preset="guenole2020"` and `abc` select the FIRE 2.0
    /// parameter set and ABC-FIRE. `accept` is `none`, `energy` or
    /// `nonmonotone`; `downhill` is `energy`. `istep` is the step scale
    /// of a method other than FIRE, whose scale is `dt`. `cg_probe` is
    /// the secant probe length of a nonlinear CG session; omitted, the
    /// session line-searches. Zero clears it. A negative, NaN, or
    /// infinite length is rejected and leaves any installed probe in
    /// place. `shrink` is
    /// the refused-trial factor of a `gromacs-steep` session; omitted,
    /// the session uses the GROMACS 0.5 factor. `max_constraint_shrinks`
    /// bounds consecutive constraint failures. `nstcgsteep` is the
    /// steepest-descent restart interval of a `gromacs-cg` session; zero
    /// turns the periodic restart off and omitted keeps the GROMACS
    /// default. Crossing the GROMACS
    /// double precision displacement floor stops at machine precision.
    /// An explicit budget that runs out while the displacement is still
    /// at least that floor returns a constraint error.
    /// `error_on_unmet` and `backward_polish` are recorded on the
    /// session. One `step` stays `Ok`; the polish needs a Hessian.
    #[allow(clippy::too_many_arguments)]
    #[new]
    #[pyo3(signature = (
        kind,
        n,
        *,
        max_atom=None,
        uncapped=false,
        wolfe=false,
        eon_cap=false,
        memory=8,
        dt=0.1,
        dt_max=1.0,
        n_min=5,
        f_inc=1.1,
        f_dec=0.5,
        alpha=0.1,
        f_alpha=0.99,
        cap_two_step_overshoot=false,
        downhill=false,
        h0=None,
        maxmove=None,
        preset=None,
        abc=false,
        accept=None,
        istep=None,
        shrink=None,
        max_constraint_shrinks=None,
        nstcgsteep=None,
        nbfgscorr=None,
        level_set=None,
        error_on_unmet=false,
        backward_polish=false,
        etol=None,
        max_evals=None,
        scale=None,
        weight=None,
        noise=None,
        prior=None,
        update_prior_strategy=None,
        update_hyperparams=false,
        batch_size=None,
        bounds=None,
        unbounded_hyperparams=false,
        max_refinements=None,
        cg_probe=None,
    ))]
    fn new(
        kind: &str,
        n: usize,
        max_atom: Option<f64>,
        uncapped: bool,
        wolfe: bool,
        eon_cap: bool,
        memory: usize,
        dt: f64,
        dt_max: f64,
        n_min: usize,
        f_inc: f64,
        f_dec: f64,
        alpha: f64,
        f_alpha: f64,
        cap_two_step_overshoot: bool,
        downhill: bool,
        h0: Option<f64>,
        maxmove: Option<f64>,
        preset: Option<&str>,
        abc: bool,
        accept: Option<&str>,
        istep: Option<f64>,
        shrink: Option<f64>,
        max_constraint_shrinks: Option<u32>,
        nstcgsteep: Option<u32>,
        nbfgscorr: Option<usize>,
        level_set: Option<f64>,
        error_on_unmet: bool,
        backward_polish: bool,
        etol: Option<f64>,
        max_evals: Option<usize>,
        scale: Option<f64>,
        weight: Option<f64>,
        noise: Option<f64>,
        prior: Option<f64>,
        update_prior_strategy: Option<&str>,
        update_hyperparams: bool,
        batch_size: Option<usize>,
        bounds: Option<f64>,
        unbounded_hyperparams: bool,
        max_refinements: Option<usize>,
        cg_probe: Option<f64>,
    ) -> PyResult<Self> {
        if n == 0 {
            return Err(PyValueError::new_err("dimension must be positive"));
        }
        let method = session_method(kind, memory)?;
        let fire = matches!(method, Method::Fire { .. });
        let fire2 = matches!(
            method,
            Method::Fire {
                kind: FireKind::V2,
                ..
            }
        );
        let lbfgs = matches!(method, Method::Lbfgs { .. });
        let nlcg = matches!(method, Method::Nlcg { .. });
        let steep = matches!(method, Method::GromacsSteep);
        let gpmin = matches!(method, Method::GpMin);
        let gromacs_cg = matches!(method, Method::GromacsCg);
        let rcg = matches!(method, Method::Rcg { .. });
        let gromacs_lbfgs = matches!(method, Method::GromacsLbfgs);
        let atom_cap = match max_atom {
            Some(value) => value,
            None if steep || gromacs_cg || rcg || gromacs_lbfgs => 0.0,
            None => DEFAULT_ATOM_MAXMOVE,
        };
        let istep = match istep {
            Some(_) if fire => {
                return Err(PyValueError::new_err(
                    "istep does not apply to FIRE, whose step scale is dt",
                ));
            }
            Some(scale) if !(scale.is_finite() && scale > 0.0) => {
                return Err(PyValueError::new_err(format!(
                    "istep must be positive and finite, not {scale}"
                )));
            }
            Some(scale) => scale,
            None if fire => dt,
            None => 1.0,
        };
        let accept = session_accept(accept, downhill)?;
        let mut solver = Solver::new(method, control(istep), n);
        if lbfgs {
            let step = if wolfe {
                LbfgsStep::Wolfe
            } else if eon_cap {
                LbfgsStep::capped(atom_cap)
            } else {
                LbfgsStep::scaled(atom_cap)
            };
            solver.set_lbfgs_step(step).map_err(value_error)?;
            if h0.is_some() {
                solver.set_lbfgs_fixed_h0(h0).map_err(value_error)?;
            }
        } else if h0.is_some() {
            return Err(PyValueError::new_err(
                "h0 applies to an L-BFGS session only",
            ));
        }
        if fire {
            match preset {
                None | Some("default") => {}
                Some("guenole2020") if fire2 => {
                    solver
                        .set_fire_preset(FirePreset::Guenole2020)
                        .map_err(value_error)?;
                }
                Some(other) => {
                    return Err(PyValueError::new_err(format!(
                        "FIRE preset {other} is not default or guenole2020 on FIRE 2.0"
                    )));
                }
            }
            let mut cfg = FireConfig::ase();
            cfg.dt = dt;
            cfg.dt_max = dt_max;
            cfg.n_min = n_min;
            cfg.f_inc = f_inc;
            cfg.f_dec = f_dec;
            cfg.alpha = alpha;
            cfg.f_alpha = f_alpha;
            cfg.cap_two_step_overshoot = cap_two_step_overshoot;
            solver.set_fire_config(cfg).map_err(value_error)?;
            if abc {
                solver.set_fire_abc(true).map_err(value_error)?;
            }
        } else if preset.is_some() || abc || cap_two_step_overshoot {
            return Err(PyValueError::new_err(
                "preset, abc and cap_two_step_overshoot apply to a FIRE session only",
            ));
        }
        if nlcg {
            solver.set_linesearch(LineSearch::wolfe(1e-4, 0.1, 20));
        }
        if let Some(length) = cg_probe {
            if !nlcg {
                return Err(PyValueError::new_err(
                    "cg_probe applies to a nonlinear CG session only",
                ));
            }
            if !(length.is_finite() && length >= 0.0 && solver.set_cg_probe(length)) {
                return Err(PyValueError::new_err("cg_probe must be finite and >= 0"));
            }
        }
        if rcg {
            solver.set_linesearch(LineSearch::wolfe(
                rgmin::RCG_WOLFE_C1,
                rgmin::RCG_WOLFE_C2,
                rgmin::RCG_WOLFE_MAX_ITER,
            ));
        }
        if accept != Accept::None {
            solver.set_accept(accept);
        }
        if shrink.is_some() || max_constraint_shrinks.is_some() {
            if !steep {
                return Err(PyValueError::new_err(
                    "shrink and max_constraint_shrinks apply to a gromacs-steep session only",
                ));
            }
            let mut config = GromacsSteepConfig::for_step_size(istep);
            if let Some(factor) = shrink {
                config = config.with_shrink(factor);
            }
            if let Some(max_shrinks) = max_constraint_shrinks {
                config = config.with_max_constraint_shrinks(max_shrinks);
            }
            solver
                .set_gromacs_steep_config(config)
                .map_err(value_error)?;
        }
        let has_gpmin_opts = scale.is_some()
            || weight.is_some()
            || noise.is_some()
            || prior.is_some()
            || update_prior_strategy.is_some()
            || update_hyperparams
            || batch_size.is_some()
            || bounds.is_some()
            || unbounded_hyperparams
            || max_refinements.is_some();
        if gpmin {
            let mut cfg = if update_hyperparams {
                GpMinConfig::with_hyperparam_updates()
            } else {
                GpMinConfig::default()
            };
            if let Some(v) = scale {
                cfg = cfg.with_scale(v);
            }
            if let Some(v) = weight {
                cfg = cfg.with_weight(v);
            }
            if let Some(v) = noise {
                cfg = cfg.with_noise(v);
            }
            if let Some(c) = prior {
                cfg = cfg.with_prior(PriorStrategy::Fixed(c));
            } else if let Some(strategy) = update_prior_strategy {
                let strat = match strategy {
                    "maximum" => PriorStrategy::Maximum,
                    "init" => PriorStrategy::Init,
                    "average" => PriorStrategy::Average,
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "update_prior_strategy must be maximum, init or average, not {other}"
                        )));
                    }
                };
                cfg = cfg.with_prior(strat);
            }
            if let Some(b) = batch_size {
                cfg = cfg.with_batch_size(b);
            }
            if unbounded_hyperparams {
                cfg = cfg.with_hyperparam_bounds(None);
            } else if let Some(b) = bounds {
                cfg = cfg.with_hyperparam_bounds(Some(b));
            }
            if let Some(r) = max_refinements {
                cfg = cfg.with_max_refinements(r);
            }
            solver.set_gpmin_config(cfg).map_err(value_error)?;
        } else if has_gpmin_opts {
            return Err(PyValueError::new_err(
                "GPMin options apply to a gpmin session only",
            ));
        }
        if let Some(period) = nstcgsteep {
            if !gromacs_cg {
                return Err(PyValueError::new_err(
                    "nstcgsteep applies to a gromacs-cg session only",
                ));
            }
            solver
                .set_gromacs_cg_config(GromacsCgConfig::default().with_nstcgsteep(period))
                .map_err(value_error)?;
        }
        if let Some(pairs) = nbfgscorr {
            if !gromacs_lbfgs {
                return Err(PyValueError::new_err(
                    "nbfgscorr applies to a gromacs-lbfgs session only",
                ));
            }
            solver
                .set_gromacs_lbfgs_config(GromacsLbfgsConfig::default().with_nbfgscorr(pairs))
                .map_err(value_error)?;
        }
        if uncapped {
            solver.set_atom_maxmove(0.0);
        } else if atom_cap.is_finite() && atom_cap > 0.0 {
            solver.set_atom_maxmove(atom_cap);
        }
        if let Some(cap) = maxmove.filter(|cap| cap.is_finite() && *cap > 0.0) {
            solver.set_maxmove(cap);
        }
        if let Some(target) = level_set {
            solver
                .set_level_set(LevelSetConstraint::new(target))
                .map_err(value_error)?;
        }
        solver.set_error_on_unmet(error_on_unmet);
        solver.set_backward_polish(backward_polish);
        solver.set_etol(etol).map_err(value_error)?;
        solver.set_max_evals(max_evals).map_err(value_error)?;
        Ok(Self { solver, stop: None })
    }

    /// Install the exponential geometry metric from a caller neighbour list.
    ///
    /// `positions` has the session dimension, three coordinates per atom.
    /// `i`, `j` and `r` are the same length. An entry is one image of a pair
    /// with its distance, listed in one direction or in both. `lengths` is the
    /// orthorhombic cell `(Lx, Ly, Lz)` for the sine probe, or omitted when
    /// the probe should use the span of `positions`.
    #[pyo3(signature = (positions, i, j, r, lengths=None))]
    fn set_exp(
        &mut self,
        positions: Vec<f64>,
        i: Vec<usize>,
        j: Vec<usize>,
        r: Vec<f64>,
        lengths: Option<(f64, f64, f64)>,
    ) -> PyResult<()> {
        if i.len() != j.len() || i.len() != r.len() {
            return Err(PyValueError::new_err(
                "neighbour index and distance arrays must have the same length",
            ));
        }
        if positions.len() != self.solver.dim() {
            return Err(PyValueError::new_err(
                "Exp positions must have the session dimension",
            ));
        }
        let params = match lengths {
            Some((x, y, z)) => ExpParams::default().with_lengths([x, y, z]),
            None => ExpParams::default(),
        };
        let neighbours = Neighbours {
            i,
            j,
            r,
            anchor: Vec::new(),
        };
        let pos = ndarray::Array1::from(positions);
        self.solver
            .set_precon(PreconSpec::Exp {
                positions: pos.view(),
                neighbours: &neighbours,
                params: &params,
            })
            .map_err(value_error)
    }

    /// Whether the installed Exp metric still applies at `positions`.
    ///
    /// False when no exponential metric is installed, or when the
    /// preconditioner's rebuild rule wants a new assembly and a new `μ`.
    fn exp_holds(&self, positions: Vec<f64>) -> bool {
        self.solver
            .exp_holds(ndarray::ArrayView1::from(positions.as_slice()))
    }

    /// Select the ASE 3.29 ODE12r step-length rule and residual tolerance.
    fn configure_ode12r_ase(&mut self, rtol: f64) -> PyResult<()> {
        self.solver.configure_ode12r_ase(rtol).map_err(value_error)
    }

    /// Store `s = x+ - x`, `y = g+ - g` in the L-BFGS memory without an
    /// evaluation. Returns false when the session is not L-BFGS or the
    /// curvature gate declines the pair.
    fn push_pair(&mut self, s: Vec<f64>, y: Vec<f64>) -> bool {
        self.solver.push_pair(
            ndarray::ArrayView1::from(s.as_slice()),
            ndarray::ArrayView1::from(y.as_slice()),
        )
    }

    /// Accepted L-BFGS pairs held by the session.
    fn pair_count(&self) -> usize {
        self.solver.pair_count()
    }

    /// Outer steps the session has completed.
    #[getter]
    fn steps(&self) -> usize {
        self.solver.steps()
    }

    /// Objective evaluations the session's steps have made.
    #[getter]
    fn evals(&self) -> usize {
        self.solver.evals()
    }

    /// Name of the status the last step reported, such as `Tolerance`,
    /// `EnergyTolerance` or `EvalBudget`, or `None` before the first step.
    #[getter]
    fn stop(&self) -> Option<String> {
        self.stop.map(|status| format!("{status:?}"))
    }

    /// Stop when the relative energy change between accepted steps falls
    /// below `etol`, the LAMMPS `minimize etol` test. `None` clears it. A
    /// negative or non-finite value raises `ValueError`.
    #[pyo3(signature = (etol=None))]
    fn set_etol(&mut self, etol: Option<f64>) -> PyResult<()> {
        self.solver.set_etol(etol).map_err(value_error)
    }

    /// Stop once the session has made `max_evals` objective evaluations,
    /// the LAMMPS `minimize maxeval` test. `None` clears it. Zero raises
    /// `ValueError`.
    #[pyo3(signature = (max_evals=None))]
    fn set_max_evals(&mut self, max_evals: Option<usize>) -> PyResult<()> {
        self.solver.set_max_evals(max_evals).map_err(value_error)
    }

    /// Set the session gradient tolerance.
    fn set_gtol(&mut self, gtol: f64) -> PyResult<()> {
        if !(gtol.is_finite() && gtol > 0.0) {
            return Err(PyValueError::new_err(format!(
                "gtol must be positive and finite, not {gtol}"
            )));
        }
        self.solver.set_gtol(gtol);
        Ok(())
    }

    /// Current GPMin `(weight, scale, noise)` hyperparameters, or `None`
    /// for other methods.
    #[getter]
    fn gpmin_hyperparameters(&self) -> Option<(f64, f64, f64)> {
        self.solver.gpmin_hyperparameters()
    }

    /// Consecutive constraint-failure budget of a `gromacs-steep` session,
    /// or `None` for other methods.
    #[getter]
    fn max_constraint_shrinks(&self) -> Option<u32> {
        self.solver
            .gromacs_steep_config()
            .map(|config| config.max_constraint_shrinks)
    }

    /// Periodic steepest-descent restart interval of a `gromacs-cg` session,
    /// or `None` for other methods.
    #[getter]
    fn nstcgsteep(&self) -> Option<u32> {
        self.solver
            .gromacs_cg_config()
            .map(|config| config.nstcgsteep)
    }

    /// Correction pairs retained by a `gromacs-lbfgs` session, or `None`
    /// for other methods.
    #[getter]
    fn nbfgscorr(&self) -> Option<usize> {
        self.solver
            .gromacs_lbfgs_config()
            .map(|config| config.nbfgscorr)
    }

    /// Drop the method memory. The next step is a cold start.
    fn forget(&mut self) {
        self.solver.forget();
        self.stop = None;
    }

    /// Keep points on the level set `value(x) = target`. `None` clears it.
    #[pyo3(signature = (target=None))]
    fn set_level_set(&mut self, target: Option<f64>) -> PyResult<()> {
        match target {
            Some(target) => self
                .solver
                .set_level_set(LevelSetConstraint::new(target))
                .map_err(value_error),
            None => {
                self.solver.clear_level_set();
                Ok(())
            }
        }
    }

    /// One outer iteration.
    ///
    /// `x` is the current point. `callback(x) -> (value, gradient)` is
    /// the objective. The gradient must have the same length as `x`.
    /// Returns the accepted point, its value, and the gradient norm.
    fn step(
        &mut self,
        py: Python<'_>,
        x: Vec<f64>,
        callback: PyObject,
    ) -> PyResult<(Vec<f64>, f64, f64)> {
        if x.len() != self.solver.dim() {
            return Err(PyValueError::new_err(format!(
                "x length {} != session dimension {}",
                x.len(),
                self.solver.dim()
            )));
        }
        let mut pos = Array1::from_vec(x);
        let caught: Arc<Mutex<Option<PyErr>>> = Arc::new(Mutex::new(None));
        let slot = caught.clone();
        let cb = callback.clone_ref(py);
        let oracle = Oracle::unbounded(pos.len(), move |v: ArrayView1<f64>| {
            match call_objective(&cb, v) {
                Ok(pair) => pair,
                Err(err) => {
                    if let Ok(mut guard) = slot.lock() {
                        *guard = Some(err);
                    }
                    (f64::NAN, Array1::from_elem(v.len(), f64::NAN))
                }
            }
        });
        let report = py.allow_threads(|| self.solver.step(&oracle, &mut pos));
        if let Some(err) = caught.lock().ok().and_then(|mut guard| guard.take()) {
            return Err(err);
        }
        match report {
            Ok(report) => {
                self.stop = Some(report.status);
                Ok((pos.to_vec(), report.value, report.grad_norm))
            }
            Err(err) => Err(PyValueError::new_err(err.to_string())),
        }
    }
}

/// A line search that takes the caller's energy and gradient.
///
/// The first `offer` is the energy and gradient at `x`. Each later
/// `offer` is the energy and gradient at the trial the previous call
/// returned. The search does not call an objective.
#[pyclass(name = "LineSearch")]
struct LineSearchPy {
    search: SuppliedSearch,
}

#[pymethods]
impl LineSearchPy {
    /// `kind` is `brent`, `backtracking`, `goldstein`, or `wolfe`.
    #[allow(clippy::too_many_arguments)]
    #[new]
    #[pyo3(signature = (kind, x, direction, *, istep=1.0, c1=1e-4, c2=0.9, beta=0.5, maxiter=40, tol=1e-10))]
    fn new(
        kind: &str,
        x: Vec<f64>,
        direction: Vec<f64>,
        istep: f64,
        c1: f64,
        c2: f64,
        beta: f64,
        maxiter: usize,
        tol: f64,
    ) -> PyResult<Self> {
        if x.len() != direction.len() || x.is_empty() {
            return Err(PyValueError::new_err(
                "x and direction must have the same positive length",
            ));
        }
        let rule = match kind {
            "brent" => LineSearch::brent(maxiter, tol),
            "backtracking" => LineSearch::backtracking(c1, beta, maxiter),
            "goldstein" => LineSearch::goldstein(c1, beta, maxiter),
            "wolfe" => LineSearch::wolfe(c1, c2, maxiter),
            _ => return Err(PyValueError::new_err(format!("unknown line search {kind}"))),
        };
        Ok(Self {
            search: SuppliedSearch::new(
                rule,
                ArrayView1::from(x.as_slice()),
                ArrayView1::from(direction.as_slice()),
                istep,
            ),
        })
    }

    /// Return `(x, alpha, value, done)`. `done` is false when `x` is the next trial.
    fn offer(&mut self, f: f64, gradient: Vec<f64>) -> PyResult<(Vec<f64>, f64, f64, bool)> {
        let step = self.search.offer(f, ArrayView1::from(gradient.as_slice()));
        Ok(match step {
            SearchStep::Evaluate { alpha, x } => (x.to_vec(), alpha, 0.0, false),
            SearchStep::Accepted { x, value, alpha } => (x.to_vec(), alpha, value, true),
        })
    }
}

/// Stored `(s, y)` pairs for one L-BFGS direction.
///
/// `direction` returns `-H g` and does not evaluate an objective.
/// `h0` is a float (`H0 = γ I`), a one-dimensional NumPy array or
/// sequence (the diagonal of `H0`), or a callable `v -> H0 v`.
#[pyclass(name = "LbfgsPairs")]
struct LbfgsPairsPy {
    pairs: LbfgsPairs,
}

fn as_f64_vec(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(values) = obj.extract::<Vec<f64>>() {
        return Ok(values);
    }
    if obj.hasattr("tolist").unwrap_or(false) {
        let listed = obj.call_method0("tolist")?;
        return listed
            .extract::<Vec<f64>>()
            .map_err(|_| PyValueError::new_err("H0 must be a one-dimensional sequence of floats"));
    }
    Err(PyValueError::new_err("expected a sequence of floats"))
}

#[pymethods]
impl LbfgsPairsPy {
    /// `capacity` 0 keeps ten pairs.
    #[new]
    #[pyo3(signature = (n, capacity=10))]
    fn new(n: usize, capacity: usize) -> PyResult<Self> {
        LbfgsPairs::new(n, capacity)
            .map(|pairs| Self { pairs })
            .map_err(value_error)
    }

    fn __len__(&self) -> usize {
        self.pairs.len()
    }

    fn dim(&self) -> usize {
        self.pairs.dim()
    }

    /// Store one pair. Returns false when the curvature gate declines it.
    ///
    /// `rho` replaces `1 / (s · y)` for a pair that passes the gate; a
    /// `rho` that is not finite and positive declines the pair.
    #[pyo3(signature = (s, y, rho=None))]
    fn push(&mut self, s: Vec<f64>, y: Vec<f64>, rho: Option<f64>) -> PyResult<bool> {
        let s = ArrayView1::from(s.as_slice());
        let y = ArrayView1::from(y.as_slice());
        match rho {
            Some(rho) => self.pairs.push_rho(s, y, rho),
            None => self.pairs.push(s, y),
        }
        .map_err(value_error)
    }

    fn clear(&mut self) {
        self.pairs.clear();
    }

    /// Direction `-H g`. `h0` is a float, a NumPy array, or a callable.
    fn direction(&self, gradient: Vec<f64>, h0: Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
        let g = ArrayView1::from(gradient.as_slice());
        let numpy = h0.hasattr("ndim").unwrap_or(false);
        let computed = if h0.is_callable() && !numpy {
            let callback = h0.clone().unbind();
            let failed = RefCell::new(None);
            let result = self.pairs.direction(
                g,
                LbfgsH0::Apply(&|v| {
                    Python::with_gil(|py| match callback.call1(py, (v.to_vec(),)) {
                        Ok(out) => match as_f64_vec(out.bind(py)) {
                            Ok(values) => Ok(Array1::from_vec(values)),
                            Err(err) => {
                                *failed.borrow_mut() = Some(err);
                                Err(Error::LbfgsDirection {
                                    what: "H0 callback failed",
                                })
                            }
                        },
                        Err(err) => {
                            *failed.borrow_mut() = Some(err);
                            Err(Error::LbfgsDirection {
                                what: "H0 callback failed",
                            })
                        }
                    })
                }),
            );
            if let Some(err) = failed.into_inner() {
                return Err(err);
            }
            result
        } else if numpy {
            let ndim: usize = h0.getattr("ndim")?.extract()?;
            if ndim == 0 {
                let gamma: f64 = h0.call_method0("item")?.extract()?;
                self.pairs.direction(g, LbfgsH0::Scale(gamma))
            } else {
                let diag = Array1::from_vec(as_f64_vec(&h0)?);
                self.pairs.direction(g, LbfgsH0::Diagonal(diag.view()))
            }
        } else if let Ok(gamma) = h0.extract::<f64>() {
            self.pairs.direction(g, LbfgsH0::Scale(gamma))
        } else {
            let diag = Array1::from_vec(as_f64_vec(&h0)?);
            self.pairs.direction(g, LbfgsH0::Diagonal(diag.view()))
        };
        computed.map(|d| d.to_vec()).map_err(value_error)
    }
}

fn call_objective(callback: &PyObject, x: ArrayView1<f64>) -> PyResult<(f64, Array1<f64>)> {
    Python::with_gil(|py| {
        let coords: Vec<f64> = x.iter().copied().collect();
        let out = callback.call1(py, (coords,))?;
        let (value, gradient): (f64, Vec<f64>) = out.extract(py)?;
        if gradient.len() != x.len() {
            return Err(PyValueError::new_err(format!(
                "gradient length {} != {}",
                gradient.len(),
                x.len()
            )));
        }
        Ok((value, Array1::from_vec(gradient)))
    })
}

fn call_precond(callback: &PyObject, block: ArrayView2<f64>) -> PyResult<Array2<f64>> {
    Python::with_gil(|py| {
        let (n, m) = block.dim();
        let rows: Vec<Vec<f64>> = (0..n).map(|i| block.row(i).to_vec()).collect();
        let out = callback.call1(py, (rows,))?;
        let rows: Vec<Vec<f64>> = out.extract(py)?;
        if rows.len() != n || rows.iter().any(|row| row.len() != m) {
            return Err(PyValueError::new_err(
                "preconditioner must return shape (n, m)",
            ));
        }
        let mut image = Array2::zeros((n, m));
        for (i, row) in rows.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                image[(i, j)] = *value;
            }
        }
        Ok(image)
    })
}

fn call_hvp(callback: &PyObject, x: ArrayView1<f64>, v: ArrayView1<f64>) -> PyResult<Array1<f64>> {
    Python::with_gil(|py| {
        let point: Vec<f64> = x.iter().copied().collect();
        let vector: Vec<f64> = v.iter().copied().collect();
        let out = callback.call1(py, (point, vector))?;
        let product: Vec<f64> = out.extract(py)?;
        if product.len() != v.len() {
            return Err(PyValueError::new_err(format!(
                "hessian product length {} != {}",
                product.len(),
                v.len()
            )));
        }
        Ok(Array1::from_vec(product))
    })
}

struct PyHvp {
    callback: PyObject,
    caught: Arc<Mutex<Option<PyErr>>>,
}

struct PyPrecond {
    callback: PyObject,
    caught: Arc<Mutex<Option<PyErr>>>,
}

impl ApplyBlockPreconditioner for PyPrecond {
    fn apply_block_preconditioner(&self, block: ArrayView2<f64>) -> Array2<f64> {
        match call_precond(&self.callback, block) {
            Ok(image) => image,
            Err(err) => {
                if let Ok(mut guard) = self.caught.lock()
                    && guard.is_none()
                {
                    *guard = Some(err);
                }
                Array2::from_elem(block.dim(), f64::NAN)
            }
        }
    }
}

impl ApplyHessian for PyHvp {
    fn apply_hessian(&self, x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
        match call_hvp(&self.callback, x, v) {
            Ok(product) => product,
            Err(err) => {
                if let Ok(mut guard) = self.caught.lock()
                    && guard.is_none()
                {
                    *guard = Some(err);
                }
                Array1::from_elem(v.len(), f64::NAN)
            }
        }
    }
}

type SolvedPairs = (Vec<f64>, Vec<Vec<f64>>, Vec<f64>, Vec<bool>);

/// Lowest eigenpairs of a symmetric product.
///
/// `hvp(x, v)` returns `H(x) v`. `x0_block` is a list of rows, shape
/// `(n, k)`. Values come back ascending. Each vector is one column.
/// The third list is `||Hv − θv||` and the fourth is the converged flag
/// of each pair. `precond(block)` applies `T` to a row-major `(n, m)`
/// block. Omitted, `T` is the identity. This function does not raise
/// when a pair misses `tol`; the flag says so.
#[pyfunction]
#[pyo3(signature = (hvp, x0_block, x=None, *, tol=1e-8, max_iter=None, precond=None))]
fn lowest_eigenpairs(
    py: Python<'_>,
    hvp: PyObject,
    x0_block: Vec<Vec<f64>>,
    x: Option<Vec<f64>>,
    tol: f64,
    max_iter: Option<usize>,
    precond: Option<PyObject>,
) -> PyResult<SolvedPairs> {
    let n = x0_block.len();
    let k = x0_block.first().map(|row| row.len()).unwrap_or(0);
    if n == 0 || k == 0 || x0_block.iter().any(|row| row.len() != k) {
        return Err(PyValueError::new_err(
            "x0_block must have shape (n, k) with n and k positive",
        ));
    }
    let point = match x {
        Some(point) if point.len() == n => point,
        Some(point) => {
            return Err(PyValueError::new_err(format!(
                "x length {} != {}",
                point.len(),
                n
            )));
        }
        None => vec![0.0; n],
    };
    let mut seed = ndarray::Array2::zeros((n, k));
    for (i, row) in x0_block.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            seed[(i, j)] = *value;
        }
    }
    let iterations = max_iter.unwrap_or_else(|| n.max(8));
    let caught: Arc<Mutex<Option<PyErr>>> = Arc::new(Mutex::new(None));
    let apply = PyHvp {
        callback: hvp.clone_ref(py),
        caught: caught.clone(),
    };
    let pre_apply = precond.map(|callback| PyPrecond {
        callback,
        caught: caught.clone(),
    });
    let x_arr = Array1::from_vec(point);
    let solved = py.allow_threads(|| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if let Some(op) = pre_apply.as_ref() {
                lowest_eigenpairs_precond(
                    &apply,
                    Some(op),
                    x_arr.view(),
                    seed.view(),
                    tol,
                    iterations,
                )
            } else {
                solve_lowest_eigenpairs(&apply, x_arr.view(), seed.view(), tol, iterations)
            }
        }))
    });
    if let Some(err) = caught.lock().ok().and_then(|mut guard| guard.take()) {
        return Err(err);
    }
    let found = match solved {
        Ok(Ok(found)) => found,
        Ok(Err(err)) => return Err(PyValueError::new_err(err.to_string())),
        Err(_) => return Err(PyRuntimeError::new_err("lowest eigenpairs panicked")),
    };
    let values = found.pairs.iter().map(|pair| pair.value).collect();
    let columns = found
        .pairs
        .iter()
        .map(|pair| pair.vector.to_vec())
        .collect();
    let residuals = found.pairs.iter().map(|pair| pair.residual).collect();
    let converged = found.pairs.iter().map(|pair| pair.converged).collect();
    Ok((values, columns, residuals, converged))
}

/// Lindh model Hessian of the free atoms, written into `hessian` by rows.
///
/// `rgmin.lindh_hessian` wraps this function. The arrays are contiguous.
/// Positions are xyz per atom, and `lattice` is three vectors in rows.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
fn lindh_hessian(
    py: Python<'_>,
    positions: PyBuffer<f64>,
    numbers: PyBuffer<i32>,
    lattice: Option<PyBuffer<f64>>,
    frozen_positions: PyBuffer<f64>,
    frozen_numbers: PyBuffer<i32>,
    r_cut: Option<f64>,
    dihedrals: bool,
    hessian: PyBuffer<f64>,
) -> PyResult<()> {
    let sizes = || PyValueError::new_err("lindh_hessian: array sizes do not match");
    let positions = positions.to_vec(py)?;
    let numbers = numbers.to_vec(py)?;
    let frozen_positions = frozen_positions.to_vec(py)?;
    let frozen_numbers = frozen_numbers.to_vec(py)?;
    if frozen_positions.len() != 3 * frozen_numbers.len()
        || hessian.item_count() != positions.len() * positions.len()
    {
        return Err(sizes());
    }
    let ghosts: Vec<Ghost> = frozen_numbers
        .iter()
        .zip(frozen_positions.as_chunks::<3>().0)
        .map(|(&z, &position)| Ghost { z, position })
        .collect();
    let mut params = LindhParams::default().with_dihedrals(dihedrals);
    params.r_cut = r_cut;
    if let Some(lattice) = lattice {
        let lattice = lattice.to_vec(py)?;
        let (&[a, b, c], []) = lattice.as_chunks::<3>() else {
            return Err(sizes());
        };
        params.cell = Some([a, b, c]);
    }
    let matrix = py
        .allow_threads(|| {
            let at = ArrayView1::from(positions.as_slice());
            Lindh::hessian(at, &numbers, &ghosts, &params)
        })
        .map_err(value_error)?;
    hessian.copy_from_slice(py, &matrix.into_raw_vec_and_offset().0)
}

/// Stiefel, SPD, rigid-quotient or product manifold over flat column-major
/// lists.
///
/// `rgmin.manifold` wraps this class with NumPy arrays.
#[pyclass(name = "RiemannianManifold", frozen)]
struct ManifoldPy {
    inner: RiemannianManifold,
}

impl ManifoldPy {
    fn unary(
        &self,
        a: &[f64],
        b: &[f64],
        op: impl Fn(&RiemannianManifold, &[f64], &[f64], &mut [f64]) -> rgmin::Result<()>,
    ) -> PyResult<Vec<f64>> {
        let mut out = vec![0.0; self.inner.packed_len()];
        op(&self.inner, a, b, &mut out).map_err(value_error)?;
        Ok(out)
    }
}

#[pymethods]
impl ManifoldPy {
    /// St(n, p). `retraction` is `qr` or `polar`.
    #[staticmethod]
    #[pyo3(signature = (n, p, retraction="qr"))]
    fn stiefel(n: usize, p: usize, retraction: &str) -> PyResult<Self> {
        let retraction = match retraction {
            "qr" => StiefelRetraction::Qr,
            "polar" => StiefelRetraction::Polar,
            other => {
                return Err(PyValueError::new_err(format!(
                    "retraction must be 'qr' or 'polar', got '{other}'"
                )));
            }
        };
        RiemannianManifold::stiefel(n, p, retraction)
            .map(|inner| Self { inner })
            .map_err(value_error)
    }

    /// SPD(p). `metric` is `affine_invariant` or `log_euclidean`.
    #[staticmethod]
    #[pyo3(signature = (p, metric="affine_invariant"))]
    fn spd(p: usize, metric: &str) -> PyResult<Self> {
        let metric = match metric {
            "affine_invariant" => SpdMetric::AffineInvariant,
            "log_euclidean" => SpdMetric::LogEuclidean,
            other => {
                return Err(PyValueError::new_err(format!(
                    "metric must be 'affine_invariant' or 'log_euclidean', got '{other}'"
                )));
            }
        };
        RiemannianManifold::spd(p, metric)
            .map(|inner| Self { inner })
            .map_err(value_error)
    }

    /// `R^{3N}/SE(3)`, or `R^{3N}/T(3)` when `periodic` is true.
    ///
    /// The point is `3 * n_atoms` Cartesians, `x0, y0, z0, x1, ...`.
    #[staticmethod]
    #[pyo3(signature = (n_atoms, periodic=false))]
    fn rigid_quotient(n_atoms: usize, periodic: bool) -> PyResult<Self> {
        RiemannianManifold::rigid_quotient(n_atoms, periodic)
            .map(|inner| Self { inner })
            .map_err(value_error)
    }

    /// Product of the factors in order.
    #[staticmethod]
    fn product(factors: Vec<PyRef<'_, Self>>) -> PyResult<Self> {
        RiemannianManifold::product(factors.iter().map(|f| f.inner.clone()))
            .map(|inner| Self { inner })
            .map_err(value_error)
    }

    fn __len__(&self) -> usize {
        self.inner.packed_len()
    }

    /// `(kind, rows, columns)` of each factor; kind is `stiefel`, `spd` or
    /// `rigid_quotient`.
    fn factors(&self) -> Vec<(&'static str, usize, usize)> {
        self.inner
            .factors()
            .iter()
            .map(|f| {
                let (rows, cols) = f.shape();
                let kind = match f {
                    ManifoldFactor::Stiefel { .. } => "stiefel",
                    ManifoldFactor::Spd { .. } => "spd",
                    ManifoldFactor::RigidQuotient { .. } => "rigid_quotient",
                    _ => "unknown",
                };
                (kind, rows, cols)
            })
            .collect()
    }

    fn project(&self, x: Vec<f64>, v: Vec<f64>) -> PyResult<Vec<f64>> {
        self.unary(&x, &v, RiemannianManifold::project)
    }

    fn egrad_to_rgrad(&self, x: Vec<f64>, egrad: Vec<f64>) -> PyResult<Vec<f64>> {
        self.unary(&x, &egrad, RiemannianManifold::egrad_to_rgrad)
    }

    fn retract(&self, x: Vec<f64>, v: Vec<f64>) -> PyResult<Vec<f64>> {
        self.unary(&x, &v, RiemannianManifold::retract)
    }

    fn exp(&self, x: Vec<f64>, v: Vec<f64>) -> PyResult<Vec<f64>> {
        self.unary(&x, &v, RiemannianManifold::exp)
    }

    fn log(&self, x: Vec<f64>, y: Vec<f64>) -> PyResult<Vec<f64>> {
        self.unary(&x, &y, RiemannianManifold::log)
    }

    fn transport(&self, x_from: Vec<f64>, x_to: Vec<f64>, v: Vec<f64>) -> PyResult<Vec<f64>> {
        let mut out = vec![0.0; self.inner.packed_len()];
        self.inner
            .transport(&x_from, &x_to, &v, &mut out)
            .map_err(value_error)?;
        Ok(out)
    }

    fn inner(&self, x: Vec<f64>, u: Vec<f64>, v: Vec<f64>) -> PyResult<f64> {
        self.inner.inner(&x, &u, &v).map_err(value_error)
    }

    /// `(rgrad, x_next)` for one step of size `t`.
    fn gradient_step(
        &self,
        x: Vec<f64>,
        egrad: Vec<f64>,
        t: f64,
    ) -> PyResult<(Vec<f64>, Vec<f64>)> {
        let len = self.inner.packed_len();
        let (mut rgrad, mut next) = (vec![0.0; len], vec![0.0; len]);
        self.inner
            .gradient_step(&x, &egrad, t, &mut rgrad, &mut next)
            .map_err(value_error)?;
        Ok((rgrad, next))
    }
}

/// First-order floor `n * eps * (1 + |value| + sum |x_i|)`.
#[pyfunction]
fn backward_error_floor(value: f64, x: Vec<f64>) -> f64 {
    rgmin::backward_error_floor(value, ArrayView1::from(&x))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Session>()?;
    m.add_class::<LineSearchPy>()?;
    m.add_class::<LbfgsPairsPy>()?;
    m.add_class::<ManifoldPy>()?;
    m.add_function(wrap_pyfunction!(lowest_eigenpairs, m)?)?;
    m.add_function(wrap_pyfunction!(backward_error_floor, m)?)?;
    m.add_function(wrap_pyfunction!(lindh_hessian, m)?)?;
    m.add("version", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
