//! Record of a stationary point and of the solver that found it.
//!
//! [`crate::Report`] stores one gradient norm, the norm the stop compared.
//! A later search needs both the Euclidean norm and the largest component,
//! the solver settings that produced the point, and the lowest eigenpair or
//! the inertia the caller computed there. Building the record only reads
//! those values.

use ndarray::Array1;

use crate::accept::Accept;
use crate::control::Control;
use crate::linesearch::{LineSearch, LineSearchOptions};
use crate::lowest_mode::LowestMode;
use crate::manifold::ManifoldKind;
use crate::method::Method;
use crate::newton::ShiftedLdlCertificate;
use crate::qn_step::QnStep;
use crate::report::{Report, StopReason};
use crate::rigid::RigidMode;
use crate::vecops::{nrm2, nrminf};

/// Layout stored in [`StationaryPoint::format`].
///
/// A reader that does not know this value refuses the record. A later layout
/// stores a larger value and keeps every field this layout has.
pub const STATIONARY_FORMAT: u32 = 1;

/// Why a stationary record cannot be built.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum StationaryError {
    /// The point and the gradient have different lengths.
    #[error("the point has length {point} and the gradient has length {gradient}")]
    Shape {
        /// Length of the point.
        point: usize,
        /// Length of the gradient.
        gradient: usize,
    },
    /// A value, coordinate, gradient entry, eigenvalue or mode entry is not finite.
    #[error("the stationary record has a non-finite {what}")]
    NonFinite {
        /// Which quantity is not finite.
        what: &'static str,
    },
    /// [`Report::grad`] is absent, so the two gradient norms cannot be formed.
    #[error("the report has no gradient")]
    MissingGradient,
    /// A lowest mode does not have the point's length.
    #[error("the lowest mode has length {got} and the point has length {dim}")]
    ModeShape {
        /// Length of the supplied mode.
        got: usize,
        /// Length of the point.
        dim: usize,
    },
    /// The negative-eigenvalue count is larger than the dimension.
    #[error("negative-eigenvalue count {count} exceeds dimension {dim}")]
    Count {
        /// Supplied count.
        count: usize,
        /// Point dimension.
        dim: usize,
    },
    /// The inertia certificate was computed for a different dimension.
    #[error("the inertia certificate has dimension {got} and the point has dimension {dim}")]
    InertiaDimension {
        /// Dimension stored on the certificate.
        got: usize,
        /// Length of the point.
        dim: usize,
    },
    /// The bound that decides an eigenvalue's sign is negative or not finite.
    #[error("the sign bound must be finite and nonnegative, got {sign_bound}")]
    SignBound {
        /// Rejected bound.
        sign_bound: f64,
    },
}

/// Lowest eigenpair at the recorded point.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum LowestCurvature {
    /// No lowest eigenpair has been computed for this point.
    NotComputed,
    /// Eigenvalue and mode already computed. The mode is stored as given.
    Computed {
        /// Lowest eigenvalue, or the Rayleigh quotient of `mode`.
        eigenvalue: f64,
        /// Mode, with the same length as the point.
        mode: Array1<f64>,
    },
}

/// Number of negative eigenvalues and the error bound that decides the sign.
///
/// An eigenvalue counts as negative when the computation still finds it
/// negative after `sign_bound` is added to it. An eigenvalue closer to zero
/// than that is not counted, for example the six rigid motions of a free
/// cluster.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum NegativeSpectrum {
    /// The count has not been computed.
    NotComputed,
    /// `count` eigenvalues are negative by more than `sign_bound` covers.
    Computed {
        /// Eigenvalues the bound decides to be negative.
        count: usize,
        /// Nonnegative error bound that decides the sign.
        sign_bound: f64,
    },
}

/// Settings that change the accepted steps of a session.
///
/// The line search, the caps, the freeze, the periodic axes and the manifold
/// sit beside [`Control`] because a session can replace each of them after
/// [`crate::Solver::new`]. [`crate::Solver::path_settings`] copies them.
/// [`Self::from_control`] is the start for a caller that ran no session.
///
/// These settings of a session have no field here: a preconditioner, masses
/// and metric charts, broken axes, trust radii, a fixed initial curvature,
/// the ASE line search, the probe length of nonlinear conjugate gradients,
/// distance and level-set constraints, the box and the HiGHS options, and
/// the options of a single method (FIRE, quick-min, GROMACS, GPMin, L-BFGS).
/// Equal values therefore mean equal paths only when no session set one of
/// them.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct PathSettings {
    /// Tolerances, budgets and the Euclidean cap. `stop_norm` is the norm
    /// the session compares.
    pub control: Control,
    /// Line search the session applies.
    pub linesearch: LineSearch,
    /// Acceptance window of that line search.
    pub line_options: LineSearchOptions,
    /// Per-atom displacement cap. `None` is no cap.
    pub atom_maxmove: Option<f64>,
    /// How an L-BFGS session uses a supplied Hessian.
    pub qn_step: QnStep,
    /// How a proposed step is accepted.
    pub accept: Accept,
    /// Rigid motion removed from a step.
    pub rigid_mode: RigidMode,
    /// Whether the Euclidean session projects rigid motion.
    pub project_rigid: bool,
    /// Mask of [`crate::Solver::set_frozen`], one byte per coordinate and
    /// nonzero for a frozen one. `None` is no freeze.
    pub frozen: Option<Vec<u8>>,
    /// Periodic axes. Any `true` axis drops rotation from the rigid removal.
    pub pbc: [bool; 3],
    /// Manifold the session retracts onto.
    pub manifold: ManifoldKind,
}

impl PathSettings {
    /// Settings of a caller that ran no session: `control` and the crate
    /// defaults.
    ///
    /// The line search is [`LineSearch::default`], the per-atom cap is unset,
    /// the manifold is Euclidean and no coordinate is frozen or periodic.
    /// The caller replaces what it ran with other values. A session starts
    /// from a Wolfe search and, for most methods, from
    /// [`crate::DEFAULT_ATOM_MAXMOVE`]; [`crate::Solver::path_settings`]
    /// returns those.
    pub fn from_control(control: Control) -> Self {
        Self {
            control,
            linesearch: LineSearch::default(),
            line_options: LineSearchOptions::default(),
            atom_maxmove: None,
            qn_step: QnStep::TwoLoop,
            accept: Accept::None,
            rigid_mode: RigidMode::Auto,
            project_rigid: false,
            frozen: None,
            pbc: [false; 3],
            manifold: ManifoldKind::Euclidean,
        }
    }
}

with_setters!(PathSettings {
    with_control => control: val Control,
    with_linesearch => linesearch: val LineSearch,
    with_line_options => line_options: val LineSearchOptions,
    with_atom_maxmove => atom_maxmove: opt f64,
    with_qn_step => qn_step: val QnStep,
    with_accept => accept: val Accept,
    with_rigid_mode => rigid_mode: val RigidMode,
    with_project_rigid => project_rigid: val bool,
    with_frozen => frozen: opt Vec<u8>,
    with_pbc => pbc: val [bool; 3],
    with_manifold => manifold: val ManifoldKind,
});

/// Method and the settings that decide its path.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct SolverIdentity {
    /// Method, including the parameters that belong to it.
    pub method: Method,
    /// Settings that change the accepted steps.
    pub path: PathSettings,
}

impl SolverIdentity {
    /// Identity of a caller that already has `method` and `path`.
    pub fn new(method: Method, path: PathSettings) -> Self {
        Self { method, path }
    }
}

/// One point, the solver that found it, and the spectrum computed there.
///
/// The two gradient norms are the Euclidean norm and the largest absolute
/// component of [`Self::gradient`]. They are formed when the record is built,
/// so a later reader does not choose a third reduction. [`Self::lowest`] is
/// [`LowestCurvature::NotComputed`] until a mode is supplied, and
/// [`Self::negative`] is [`NegativeSpectrum::NotComputed`] until a count and
/// its sign bound are supplied. The record never evaluates the objective.
///
/// [`Self::stop`] says whether the run accepted the point as stationary. A
/// run that spent its budget has a record too.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct StationaryPoint {
    /// [`STATIONARY_FORMAT`] for this layout.
    pub format: u32,
    /// Objective value at [`Self::point`].
    pub value: f64,
    /// Coordinates of the point.
    pub point: Array1<f64>,
    /// Gradient at [`Self::point`], the vector both norms reduce. From a
    /// report it is [`Report::grad`]: the projected or raw gradient the stop
    /// measured, before any box projection.
    pub gradient: Array1<f64>,
    /// Euclidean norm of [`Self::gradient`].
    pub gradient_euclidean: f64,
    /// Largest absolute component of [`Self::gradient`].
    pub gradient_largest_component: f64,
    /// Why the run that produced the point stopped.
    pub stop: StopReason,
    /// Objective evaluations charged to the run that produced the point.
    pub evals: usize,
    /// Solver that produced the point, or the caller's own description of one.
    pub solver: SolverIdentity,
    /// Lowest eigenpair, or [`LowestCurvature::NotComputed`].
    pub lowest: LowestCurvature,
    /// Negative-eigenvalue count, or [`NegativeSpectrum::NotComputed`].
    pub negative: NegativeSpectrum,
}

impl StationaryPoint {
    /// [`STATIONARY_FORMAT`].
    pub const FORMAT: u32 = STATIONARY_FORMAT;

    /// Record `value`, `point` and `gradient` with an uncomputed spectrum.
    ///
    /// `stop` and `evals` are the caller's. The two norms are
    /// [`crate::vecops::nrm2`] and [`crate::vecops::nrminf`] of `gradient`.
    pub fn new(
        value: f64,
        point: Array1<f64>,
        gradient: Array1<f64>,
        stop: StopReason,
        evals: usize,
        solver: SolverIdentity,
    ) -> Result<Self, StationaryError> {
        if point.len() != gradient.len() {
            return Err(StationaryError::Shape {
                point: point.len(),
                gradient: gradient.len(),
            });
        }
        if !value.is_finite() {
            return Err(StationaryError::NonFinite { what: "value" });
        }
        finite_entries("point", &point)?;
        finite_entries("gradient", &gradient)?;
        let gradient_euclidean = nrm2(gradient.view());
        let gradient_largest_component = nrminf(gradient.view());
        Ok(Self {
            format: Self::FORMAT,
            value,
            point,
            gradient,
            gradient_euclidean,
            gradient_largest_component,
            stop,
            evals,
            solver,
            lowest: LowestCurvature::NotComputed,
            negative: NegativeSpectrum::NotComputed,
        })
    }

    /// Build the record from a report that already carries its gradient.
    ///
    /// The spectrum is [`LowestCurvature::NotComputed`] and
    /// [`NegativeSpectrum::NotComputed`]. A report from a one-shot driver
    /// that left [`Report::grad`] empty returns
    /// [`StationaryError::MissingGradient`] instead of sampling the objective.
    pub fn from_report(report: &Report, solver: SolverIdentity) -> Result<Self, StationaryError> {
        let Some(gradient) = report.grad.clone() else {
            return Err(StationaryError::MissingGradient);
        };
        Self::new(
            report.value,
            report.coords.clone(),
            gradient,
            report.stop_reason(),
            report.evals,
            solver,
        )
    }

    /// Store a lowest eigenpair that was already computed at this point.
    pub fn with_lowest(
        mut self,
        eigenvalue: f64,
        mode: Array1<f64>,
    ) -> Result<Self, StationaryError> {
        if mode.len() != self.point.len() {
            return Err(StationaryError::ModeShape {
                got: mode.len(),
                dim: self.point.len(),
            });
        }
        if !eigenvalue.is_finite() {
            return Err(StationaryError::NonFinite {
                what: "lowest eigenvalue",
            });
        }
        finite_entries("lowest mode", &mode)?;
        self.lowest = LowestCurvature::Computed { eigenvalue, mode };
        Ok(self)
    }

    /// Store the eigenpair returned by a lowest-mode solver, whether or not
    /// [`LowestMode::converged`] is set.
    pub fn with_lowest_mode(self, found: &LowestMode) -> Result<Self, StationaryError> {
        self.with_lowest(found.value, found.vector.clone())
    }

    /// Store a negative-eigenvalue count and the bound that decides the sign.
    pub fn with_negative_count(
        mut self,
        count: usize,
        sign_bound: f64,
    ) -> Result<Self, StationaryError> {
        if count > self.point.len() {
            return Err(StationaryError::Count {
                count,
                dim: self.point.len(),
            });
        }
        if !sign_bound.is_finite() || sign_bound < 0.0 {
            return Err(StationaryError::SignBound { sign_bound });
        }
        self.negative = NegativeSpectrum::Computed { count, sign_bound };
        Ok(self)
    }

    /// Store the negative count of a shifted inertia certificate.
    ///
    /// The sign bound is [`ShiftedLdlCertificate::shift_applied`]. The counts
    /// of [`crate::LdlInertiaBound`] are diagnostic and have no setter here.
    pub fn with_shifted_certificate(
        self,
        certificate: &ShiftedLdlCertificate,
    ) -> Result<Self, StationaryError> {
        if certificate.dimension != self.point.len() {
            return Err(StationaryError::InertiaDimension {
                got: certificate.dimension,
                dim: self.point.len(),
            });
        }
        self.with_negative_count(certificate.negative, certificate.shift_applied)
    }
}

fn finite_entries(what: &'static str, values: &Array1<f64>) -> Result<(), StationaryError> {
    if values.iter().any(|value| !value.is_finite()) {
        Err(StationaryError::NonFinite { what })
    } else {
        Ok(())
    }
}
