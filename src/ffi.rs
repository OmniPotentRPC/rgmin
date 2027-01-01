//! Narrow C waist for rgmin. Every vector is a DLPack tensor (dlpk),
//! the same contract as eindir_objective_t, so a later device kernel
//! does not change the ABI.

use std::cell::{Cell, RefCell};
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::slice;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use dlpk::sys::{
    DLDataType, DLDataTypeCode, DLDevice, DLDeviceType, DLManagedTensorVersioned, DLPackVersion,
    DLTensor,
};
use eindir_core::ffi::{
    eindir_abi_stamp_t, eindir_core_abi_compatible, eindir_objective_eval, eindir_objective_grad,
    eindir_objective_has_grad, eindir_objective_t, eindir_status_t,
};
use eindir_core::{Bounds, DifferentiableObjective, Gradient, Objective};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::holonomic::{ConstraintError, ConstraintSolver, DistanceConstraints};
use crate::precon::{ExpParams, ExpState, Neighbours};
use crate::qn::{Sr1HessianOutcome, sr1_hessian_update};
use crate::qn_irc::{BfgsHessianOutcome, bfgs_hessian_outcome};
use crate::{
    Accept, ApplyBlockPreconditioner, ApplyHessian, Conjugacy, Control, DirectionalCurvature,
    EigenParams, EigensolverKind, Error, GromacsCgConfig, GromacsLbfgsConfig, GromacsSteepConfig,
    HessianObjective, HessianOracle, HessianVector, HvpOracle, IterationObserver, IterationView,
    LbfgsH0, LbfgsPairs, LineSearch, ManifoldKind, Method, NewtonKind, ObserverSignal, Oracle,
    Preconditioner, QnStep, Restart, RiemannianManifold, Rlbfgs, ScgOptions, ScgParams,
    ScgStepTolerance, SearchStep, Solver, SpdMetric, StiefelRetraction, StopNorm, SuppliedSearch,
    lbfgs_bb2_inverse_scale, lbfgs_exclude_nonpositive_block, lowest_eigenpairs,
    lowest_eigenpairs_precond, lowest_eigenpairs_projected, lowest_mode, lowest_mode_precond_with,
    minimize_method_hess_observed, minimize_method_hvp_observed, minimize_method_observed,
    minimize_newton_cg_observed, minimize_newton_cg_precond_observed, minimize_rlbfgs_observed,
    minimize_scg_exact_with_options_observed, minimize_scg_with_options_observed,
};

/// Status codes. 0 is success, matching metatensor / eindir.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum rgmin_status_t {
    /// Completed.
    RGMIN_SUCCESS = 0,
    /// Null pointer or inconsistent length.
    RGMIN_INVALID_PARAMETER = 1,
    /// Panic or internal failure behind the C boundary.
    RGMIN_INTERNAL_ERROR = 2,
    /// Tensor is not on a device this build can evaluate (GPU later).
    RGMIN_UNSUPPORTED_DEVICE = 3,
    /// Named eigensolver is not linked in this build.
    RGMIN_UNAVAILABLE = 4,
    /// A distance constraint set was refused or could not be met.
    /// [`rgmin_last_constraint_error`] names the kind. ABI minor 31.
    RGMIN_CONSTRAINT_ERROR = 5,
    /// An opt-in unmet stop. `x` and `out` still hold the report.
    /// ABI minor 49.
    RGMIN_UNMET_STOP = 6,
    /// Strict convergence failed. `x` and `out` still hold the report.
    /// ABI minor 55.
    RGMIN_NOT_CONVERGED = 7,
    /// Dense Hessian update left every stored bit unchanged.
    /// The formula stored the same bits, or an SR1 step, gradient
    /// change, or denominator was not finite. A curvature-floor
    /// refusal is [`rgmin_status_t::RGMIN_HESSIAN_CURVATURE_REFUSED`].
    /// ABI minor 73. Before ABI minor 77 this code also reported the floor.
    RGMIN_HESSIAN_UPDATE_SKIPPED = 8,
    /// Curvature floor refused a dense Hessian update. The buffer is
    /// unchanged and [`rgmin_last_error`] names the product.
    /// ABI minor 77.
    RGMIN_HESSIAN_CURVATURE_REFUSED = 9,
}

fn status_from_error(e: &Error) -> rgmin_status_t {
    set_last_error(&e.to_string());
    match e {
        Error::Oracle { .. }
        | Error::StepCrossesBox
        | Error::FireStalled { .. }
        | Error::MinimumUnverified { .. }
        | Error::AcceptStalled { .. } => rgmin_status_t::RGMIN_INTERNAL_ERROR,
        Error::EigenUnavailable { .. } => rgmin_status_t::RGMIN_UNAVAILABLE,
        Error::Constraint(c) => {
            LAST_CONSTRAINT.with(|kind| kind.set(constraint_kind(c)));
            rgmin_status_t::RGMIN_CONSTRAINT_ERROR
        }
        Error::StopUnmet { .. } => rgmin_status_t::RGMIN_UNMET_STOP,
        Error::NotConverged(_) => rgmin_status_t::RGMIN_NOT_CONVERGED,
        _ => rgmin_status_t::RGMIN_INVALID_PARAMETER,
    }
}

fn ffi_status<F>(label: &str, call: F) -> rgmin_status_t
where
    F: FnOnce() -> rgmin_status_t,
{
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)) {
        Ok(status) => status,
        Err(_) => {
            set_last_error(&format!("{label}: panicked"));
            rgmin_status_t::RGMIN_INTERNAL_ERROR
        }
    }
}

/// Compatibility identity for the rgmin C ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct rgmin_abi_stamp_t {
    /// Incompatible changes increment this value.
    pub abi_major: u16,
    /// Additive compatible changes increment this value.
    pub abi_minor: u16,
    /// Struct and function-layout revision for this ABI major/minor.
    pub layout_revision: u16,
}

pub const RGMIN_ABI_VERSION_MAJOR: u16 = 1;
pub const RGMIN_ABI_VERSION_MINOR: u16 = 87;
pub const RGMIN_ABI_LAYOUT_REVISION: u16 = 8;

/// Method tag. Keep this a closed C enum; Rust [`Method`] is the source.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum rgmin_method_t {
    /// Polak-Ribiere NLCG. The one-shot solver uses Brent.
    /// The session path uses its own step.
    RGMIN_POLAK_RIBIERE = 0,
    /// Fletcher-Reeves NLCG. The one-shot solver uses Brent.
    /// The session path uses its own step.
    RGMIN_FLETCHER_REEVES = 1,
    /// Dense inverse-BFGS.
    RGMIN_BFGS = 2,
    /// Limited-memory BFGS.
    RGMIN_LBFGS = 3,
    /// Inverse SR1.
    RGMIN_SR1 = 4,
    /// Adam. The one-shot solver uses Brent.
    /// The session path uses its own step.
    RGMIN_ADAM = 5,
    /// Steepest descent.
    RGMIN_STEEPEST = 6,
    /// SR2 Hessian update.
    RGMIN_SR2 = 7,
    /// Particle swarm.
    RGMIN_PSO = 8,
    /// Hestenes-Stiefel NLCG. The one-shot solver uses Brent.
    /// The session path uses its own step.
    RGMIN_HESTENES_STIEFEL = 9,
    /// Dai-Yuan NLCG. The one-shot solver uses Brent.
    /// The session path uses its own step.
    RGMIN_DAI_YUAN = 10,
    /// Fletcher conjugate-descent NLCG. The one-shot solver uses Brent.
    /// The session path uses its own step.
    RGMIN_CONJUGATE_DESCENT = 11,
    /// Hager-Zhang NLCG. The one-shot solver uses Brent.
    /// The session path uses its own step.
    RGMIN_HAGER_ZHANG = 12,
    /// Liu-Storey NLCG. The one-shot solver uses Brent.
    /// The session path uses its own step.
    RGMIN_LIU_STOREY = 13,
    /// Gilbert-Nocedal FR-PR hybrid NLCG. The one-shot solver uses Brent.
    /// The session path uses its own step.
    RGMIN_FR_PR = 14,
    /// Shifted Newton on a caller-supplied Hessian.
    RGMIN_NEWTON = 15,
    /// Banerjee / Baker RFO on a caller-supplied Hessian.
    RGMIN_RFO = 16,
    /// FIRE (Bitzek 2006).
    RGMIN_FIRE = 17,
    /// Barzilai-Borwein spectral steepest descent.
    RGMIN_BB = 18,
    /// Powell dogleg on a caller-supplied Hessian.
    RGMIN_DOGLEG = 19,
    /// FIRE 2.0 (Guénolé 2020).
    RGMIN_FIRE2 = 20,
    /// Quick-min. Released 0.5.2 discriminant.
    RGMIN_QUICKMIN = 21,
    /// Pulay residual subspace. `memory` 0 means 6 stored pairs.
    RGMIN_DIIS = 22,
    /// ODE12r: adaptive Euler on the (preconditioned) force.
    RGMIN_ODE12R = 23,
    /// Steihaug-Toint Newton-CG. Released 0.5.2 discriminant.
    RGMIN_NEWTON_CG = 24,
    /// Newton-CG with a Nyström preconditioner. Released 0.5.2 discriminant.
    RGMIN_NEWTON_PCG = 25,
    /// Polak-Ribiere-Polyak, `max(0, β)`. Develop surface, past the released slots.
    RGMIN_POLAK_RIBIERE_PLUS = 26,
    /// eOn Polak-Ribiere with the Powell restart at 0.5. Develop surface.
    RGMIN_EON_CG = 27,
    /// GROMACS `integrator = steep`. ABI minor 52.
    RGMIN_GROMACS_STEEP = 28,
    /// GROMACS-style `integrator = cg` direction update with strong-Wolfe line search. ABI minor 54.
    RGMIN_GROMACS_CG = 29,
    /// Riemannian CG. Default coefficient is PRP+, transport is scaled.
    /// ABI minor 65. The options record carries the other coefficients.
    RGMIN_RCG = 30,
    /// GROMACS `integrator = l-bfgs`. ABI minor 67.
    RGMIN_GROMACS_LBFGS = 31,
    /// MDMin: velocity Verlet with the velocity reset onto the force.
    /// ABI minor 83. The time step is the control istep. The per-atom cap
    /// is the session atom cap, and a positive maxmove also caps the
    /// Euclidean length.
    RGMIN_MDMIN = 32,
}

/// Closed leaf conjugacy. Integers match dest [`Conjugacy`] declaration
/// order. Not [`rgmin_method_t`] (that enum is the solver axis).
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum rgmin_conjugacy_t {
    RGMIN_CONJUGACY_FLETCHER_REEVES = 0,
    RGMIN_CONJUGACY_POLAK_RIBIERE = 1,
    RGMIN_CONJUGACY_HESTENES_STIEFEL = 2,
    RGMIN_CONJUGACY_DAI_YUAN = 3,
    RGMIN_CONJUGACY_CONJUGATE_DESCENT = 4,
    RGMIN_CONJUGACY_HAGER_ZHANG = 5,
    RGMIN_CONJUGACY_LIU_STOREY = 6,
    RGMIN_CONJUGACY_FR_PR = 7,
    RGMIN_CONJUGACY_POLAK_RIBIERE_PLUS = 8,
}

/// HiGHS `solver`. Integers match [`crate::HighsSolverKind`].
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum rgmin_highs_solver_t {
    RGMIN_HIGHS_CHOOSE = 0,
    RGMIN_HIGHS_SIMPLEX = 1,
    RGMIN_HIGHS_IPM = 2,
    RGMIN_HIGHS_IPX = 3,
    RGMIN_HIGHS_HIPO = 4,
    RGMIN_HIGHS_PDLP = 5,
    RGMIN_HIGHS_HIPDLP = 6,
    RGMIN_HIGHS_QPASM = 7,
}

/// HiGHS `run_crossover`. Integers match [`crate::HighsCrossover`].
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum rgmin_highs_crossover_t {
    RGMIN_HIGHS_CROSSOVER_CHOOSE = 0,
    RGMIN_HIGHS_CROSSOVER_ON = 1,
    RGMIN_HIGHS_CROSSOVER_OFF = 2,
}

/// Why a finished minimization stopped. `Iterating` is not a C result.
/// A session step that has not stopped reports `RGMIN_STOP_BUDGET`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum rgmin_stop_t {
    /// `||g||` fell below `gtol`.
    RGMIN_STOP_TOLERANCE = 0,
    /// The stationarity measure fell below `c * sqrt(n_free) * noise_eps`,
    /// or no step could lower the value by more than `c * noise_eps_f`.
    RGMIN_STOP_NOISE_FLOOR = 1,
    /// SCG stopped on its step or objective test with `||g||` still above `gtol`.
    RGMIN_STOP_STEP_TOLERANCE = 2,
    /// The iteration budget was spent above every stop.
    RGMIN_STOP_BUDGET = 3,
    /// No step was accepted. Same width as the earlier values. ABI minor 49.
    RGMIN_STOP_LINE_SEARCH = 4,
    /// A backward-error polish did not meet its test. ABI minor 49.
    RGMIN_STOP_POLISH_UNMET = 5,
    /// The relative energy change between accepted steps fell below `etol`.
    /// ABI minor 50.
    RGMIN_STOP_ENERGY_TOLERANCE = 6,
    /// The evaluation budget set by `rgmin_solver_set_max_evals` was spent.
    /// ABI minor 50.
    RGMIN_STOP_EVAL_BUDGET = 7,
    /// GROMACS-style steep or conjugate-gradient minimization could not
    /// represent another coordinate change. ABI minor 52.
    RGMIN_STOP_MACHINE_PRECISION = 8,
    /// Wolfe zoom stopped when rounding blocked further progress. ABI minor 57.
    RGMIN_STOP_LINE_SEARCH_ROUNDING = 9,
    /// A host observer requested an early stop. ABI minor 81.
    RGMIN_STOP_OBSERVER = 10,
}

/// Iteration controls. `memory` is used only by L-BFGS (0 means 10).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rgmin_control_t {
    /// Maximum iterations.
    pub maxiter: usize,
    /// Stop when `||g||_2 < gtol`.
    pub gtol: f64,
    /// Initial line-search step. Non-positive selects 1. An energy-tested
    /// steepest, BFGS, SR1, SR2, BB or unpreconditioned CG session then
    /// takes `min(1, 1/||g||)` at its first step as the step scale, until
    /// `forget` or `rebase`.
    pub istep: f64,
    /// L-BFGS correction pairs; 0 selects 10.
    pub memory: usize,
    /// Euclidean cap. Positive is the cap. Zero or NaN keeps the
    /// defaults, including the default per-atom cap. Negative or +inf
    /// leaves every cap off (layout revision 5; the released 0.5.2
    /// meaning).
    pub maxmove: f64,
    /// Gradient-projection noise. Non-positive leaves the floor off.
    pub noise_eps: f64,
    /// Floor factor. Non-positive selects 3.
    pub noise_c: f64,
    /// Nonzero returns [`rgmin_status_t::RGMIN_NOT_CONVERGED`] when the
    /// gradient norm is not below `gtol`. Zero keeps the `Ok` report.
    /// Read only by an entry that is told the caller's size, such as
    /// [`rgmin_minimize_opts_sized`]. Every other entry reads the
    /// revision 5 fields and leaves this at 0. ABI minor 55.
    pub require_convergence: i32,
    /// Noise of the objective value, [`crate::NoiseFloor::eps_f`].
    /// Non-positive leaves the value test off. With `noise_c` as the
    /// factor `c`, a line search that finds no trial whose decrease
    /// clears `c * noise_eps_f`, and a Newton-CG trust region trial
    /// refused while its model predicts at most that reduction, stop
    /// with [`rgmin_stop_t::RGMIN_STOP_NOISE_FLOOR`] at the last
    /// accepted point. It acts with or without a positive `noise_eps`.
    /// Read only by an entry that is told a size of at least this
    /// struct. ABI minor 68, layout revision 7.
    pub noise_eps_f: f64,
    /// Per-iteration observer. `None` leaves the hook off. Read only when
    /// the caller states a size of at least this struct. ABI minor 81,
    /// layout revision 8.
    pub observer: Option<rgmin_observer_fn>,
    /// Passed through to `observer`.
    pub observer_user: *mut c_void,
}

/// [`rgmin_control_t`] as a layout revision 5 caller compiled it, the
/// fields through `noise_c`. The exported `rgmin_control_default`
/// returns this struct, because a by-value return writes the whole
/// struct into storage the caller sized.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rgmin_control_revision5_t {
    /// Maximum iterations.
    pub maxiter: usize,
    /// Stop when `||g||_2 < gtol`.
    pub gtol: f64,
    /// Initial line-search step.
    pub istep: f64,
    /// L-BFGS correction pairs.
    pub memory: usize,
    /// Euclidean cap.
    pub maxmove: f64,
    /// Gradient-projection noise.
    pub noise_eps: f64,
    /// Floor factor.
    pub noise_c: f64,
}

/// `sizeof(rgmin_control_t)` for a layout revision 5 caller, the offset
/// of `require_convergence`.
pub const RGMIN_CONTROL_REVISION5_SIZE: usize =
    std::mem::offset_of!(rgmin_control_t, require_convergence);

/// `sizeof(rgmin_control_t)` for a layout revision 6 caller, the offset
/// of `noise_eps_f`. The report of that revision is this build's.
pub const RGMIN_CONTROL_REVISION6_SIZE: usize = std::mem::offset_of!(rgmin_control_t, noise_eps_f);

/// [`rgmin_control_t`] as a layout revision 7 caller compiled it, the
/// fields through `noise_eps_f`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rgmin_control_revision7_t {
    /// Maximum iterations.
    pub maxiter: usize,
    /// Stop when `||g||_2 < gtol`.
    pub gtol: f64,
    /// Initial line-search step.
    pub istep: f64,
    /// L-BFGS correction pairs.
    pub memory: usize,
    /// Euclidean cap.
    pub maxmove: f64,
    /// Gradient-projection noise.
    pub noise_eps: f64,
    /// Floor factor.
    pub noise_c: f64,
    /// Nonzero asks for [`rgmin_status_t::RGMIN_NOT_CONVERGED`].
    pub require_convergence: i32,
    /// Noise of the objective value.
    pub noise_eps_f: f64,
}

/// `sizeof(rgmin_control_t)` for a layout revision 7 caller, the offset
/// of `observer`. ABI minor 81.
pub const RGMIN_CONTROL_REVISION7_SIZE: usize = std::mem::offset_of!(rgmin_control_t, observer);

/// The bytes of [`rgmin_report_t`] a layout revision 5 caller owns
/// fields in: everything before `converged`.
pub const RGMIN_REPORT_REVISION5_SIZE: usize = std::mem::offset_of!(rgmin_report_t, converged);

const _: () = assert!(RGMIN_CONTROL_REVISION5_SIZE == size_of::<rgmin_control_revision5_t>());
const _: () = assert!(RGMIN_CONTROL_REVISION7_SIZE == size_of::<rgmin_control_revision7_t>());
const _: () = assert!(RGMIN_CONTROL_REVISION5_SIZE < RGMIN_CONTROL_REVISION6_SIZE);
const _: () = assert!(RGMIN_CONTROL_REVISION6_SIZE < RGMIN_CONTROL_REVISION7_SIZE);
const _: () = assert!(RGMIN_CONTROL_REVISION7_SIZE < size_of::<rgmin_control_t>());
const _: () = assert!(
    RGMIN_REPORT_REVISION5_SIZE
        == std::mem::offset_of!(rgmin_report_t, stop) + size_of::<rgmin_stop_t>()
);

/// Result written by [`rgmin_minimize`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rgmin_report_t {
    /// `f(x)` at the accepted point.
    pub value: f64,
    /// Outer iterations.
    pub steps: usize,
    /// Gradient norm at the accepted point.
    pub grad_norm: f64,
    /// Which stop produced this report.
    pub stop: rgmin_stop_t,
    /// Nonzero when `grad_norm` is below `gtol`. ABI minor 55.
    pub converged: i32,
}

/// `f(x)` callback. `x` is a rank-1 f64 DLPack tensor.
pub type rgmin_eval_fn = unsafe extern "C" fn(
    user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t;

/// `∇f(x)` callback. Writes into the pre-allocated `grad_out` tensor.
pub type rgmin_grad_fn = unsafe extern "C" fn(
    user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    grad_out: *mut DLManagedTensorVersioned,
) -> rgmin_status_t;

/// `∇²f(x)` callback. Writes a length-`n²` row-major Hessian into `hess_out`.
pub type rgmin_hess_fn = unsafe extern "C" fn(
    user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    hess_out: *mut DLManagedTensorVersioned,
) -> rgmin_status_t;

/// Fused `(f, ∇f)` callback. One geometry, one host potential call.
pub type rgmin_evalgrad_fn = unsafe extern "C" fn(
    user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
    grad_out: *mut DLManagedTensorVersioned,
) -> rgmin_status_t;

/// Directional curvature `dᵀ ∇²f(x) d`. Return [`rgmin_status_t::RGMIN_SUCCESS`]
/// and write the scalar, or any other status to fall back to the SCG probe.
pub type rgmin_curv_fn = unsafe extern "C" fn(
    user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    d: *const DLManagedTensorVersioned,
    curv_out: *mut f64,
) -> rgmin_status_t;

/// Observer action from [`rgmin_observer_fn`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum rgmin_observer_action_t {
    /// Continue minimization.
    RGMIN_OBSERVER_CONTINUE = 0,
    /// Stop minimization with [`rgmin_stop_t::RGMIN_STOP_OBSERVER`].
    RGMIN_OBSERVER_STOP = 1,
}

/// Per-iteration observer callback.
///
/// `x` points at `n` doubles that are valid only during the callback.
/// `grad_norm` is the stationarity measure the minimizer already reports,
/// and `step_length` is the Euclidean length of the accepted coordinate
/// change. Particle swarm passes a non-finite `grad_norm`. A null pointer
/// leaves the hook off and is not called. The one-shot, Hessian,
/// Hessian-vector, eindir, SCG and Riemannian L-BFGS entries read it when
/// `ctrl_size` covers the observer fields.
pub type rgmin_observer_fn = unsafe extern "C" fn(
    user: *mut c_void,
    iteration: usize,
    x: *const f64,
    n: usize,
    value: f64,
    grad_norm: f64,
    step_length: f64,
) -> rgmin_observer_action_t;

/// Møller SCG damping / tolerances. Null at the C entry selects
/// [`ScgParams::default`] plus [`Conjugacy::PolakRibiere`].
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rgmin_scg_params_t {
    /// Base finite-difference curvature probe (`sigma_0`).
    pub sigma0: f64,
    /// Initial Levenberg-Marquardt damping.
    pub lambda: f64,
    /// Stall when `lambda` reaches this.
    pub lambda_limit: f64,
    /// `||α d||_∞` solution tolerance.
    pub tol_sol: f64,
    /// Relative objective-change tolerance.
    pub tol_func: f64,
    /// Leaf conjugacy as `xts_conjugacy_t`. Stored as `i32` so an
    /// unknown C enumerant is not UB on a closed Rust enum.
    pub conjugacy: i32,
}

/// Cautious limited-memory Riemannian BFGS. Null at the C entry selects
/// [`Rlbfgs::default`]. ABI minor 51.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rgmin_rlbfgs_t {
    /// Curvature pairs kept. Zero is [`rgmin_status_t::RGMIN_INVALID_PARAMETER`].
    pub memory: usize,
    /// Factor in `vartheta(||grad||)`.
    pub cautious_slope: f64,
    /// Armijo sufficient-decrease factor.
    pub armijo: f64,
    /// Trial shrinkage in `(0, 1)`.
    pub backtrack: f64,
    /// Armijo trials on one iteration, including the unit trial.
    pub linesearch_max: usize,
    /// Stop when `||grad|| / ||grad_0||` falls below this. Zero leaves the ratio off.
    pub grad_ratio: f64,
}

/// Closed eigensolver tag. Integers match `schema/eigen.capnp`.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum rgmin_eigen_kind_t {
    RGMIN_EIGEN_LANCZOS = 0,
    RGMIN_EIGEN_RAYLEIGH_RITZ = 1,
    RGMIN_EIGEN_JACOBI_DAVIDSON = 2,
    RGMIN_EIGEN_LOBPCG = 3,
    RGMIN_EIGEN_PRIMME = 4,
    RGMIN_EIGEN_SLEPC = 5,
    RGMIN_EIGEN_CHASE = 6,
    RGMIN_EIGEN_ELPA = 7,
    RGMIN_EIGEN_ELPA2 = 8,
    RGMIN_EIGEN_SLATE = 9,
    RGMIN_EIGEN_MAGMA = 10,
    RGMIN_EIGEN_CUSOLVER = 11,
    RGMIN_EIGEN_DLA_FUTURE = 12,
    RGMIN_EIGEN_EIGENEXA = 13,
    RGMIN_EIGEN_DIMER = 14,
    RGMIN_EIGEN_LIBKRYLOV = 15,
}

/// Typed lowest-mode parameters. No string fields. Null at the C
/// entry selects Lanczos defaults (`nev = 1`, `krylov = 0`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rgmin_eigen_params_t {
    /// [`rgmin_eigen_kind_t`] stored as `i32` so an unknown enumerant
    /// is not UB on the closed Rust enum.
    pub kind: i32,
    /// Extremal pairs. IRC kick uses 1.
    pub nev: u32,
    /// Krylov / subspace cap. 0 selects `min(n, 12)`.
    pub krylov: u32,
    /// Outer iterations. 0 selects `n`.
    pub max_iter: u32,
    /// Residual tolerance. Non-positive selects `1e-8`.
    pub tol: f64,
}

/// Result of [`rgmin_lowest_eigenpair`]. The vector is written to
/// the caller tensor.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rgmin_lowest_mode_t {
    /// Rayleigh quotient.
    pub value: f64,
    /// Hessian actions consumed.
    pub actions: usize,
}

/// `H(x) v` callback. Writes into the pre-allocated `hv_out` tensor.
pub type rgmin_hvp_fn = unsafe extern "C" fn(
    user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    v: *const DLManagedTensorVersioned,
    hv_out: *mut DLManagedTensorVersioned,
) -> rgmin_status_t;

/// Apply preconditioner `T` to one block. `block` and `out` are row-major
/// n-by-m f64 tensors, rank 2 with shape `(n, m)`. A null function pointer
/// at [`rgmin_lowest_eigenpairs_ex`] is the identity and is not called.
pub type rgmin_precond_fn = unsafe extern "C" fn(
    user: *mut c_void,
    block: *const DLManagedTensorVersioned,
    out: *mut DLManagedTensorVersioned,
) -> rgmin_status_t;

/// Apply the inverse of a preconditioner `P` to one vector: `z_out = P^{-1} r`
/// for symmetric positive definite `P`. `r` and `z_out` are rank-1 f64
/// tensors of length `n`, valid for this call only. A null function pointer
/// at [`rgmin_minimize_hvp_precond_sized`] is the identity and is not called.
/// ABI minor 66.
pub type rgmin_vec_precond_fn = unsafe extern "C" fn(
    user: *mut c_void,
    r: *const DLManagedTensorVersioned,
    z_out: *mut DLManagedTensorVersioned,
) -> rgmin_status_t;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
    static LAST_CONSTRAINT: Cell<rgmin_constraint_error_t> =
        const { Cell::new(rgmin_constraint_error_t::RGMIN_CONSTRAINT_NONE) };
}

fn set_last_error(msg: &str) {
    LAST_ERROR.with(|cell| {
        let c = CString::new(msg).unwrap_or_else(|_| CString::from(c"(interior NUL)"));
        *cell.borrow_mut() = c;
    });
    LAST_CONSTRAINT.with(|kind| kind.set(rgmin_constraint_error_t::RGMIN_CONSTRAINT_NONE));
}

fn copy_array1_to_slice(src: &Array1<f64>, dst: &mut [f64]) {
    if let Some(slice) = src.as_slice() {
        dst.copy_from_slice(slice);
    } else {
        for (slot, &value) in dst.iter_mut().zip(src.iter()) {
            *slot = value;
        }
    }
}

/// Run `f` on the session behind `solver`. A null handle does nothing.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
unsafe fn with_solver(solver: *mut rgmin_solver_t, f: impl FnOnce(&mut Solver)) {
    if let Some(handle) = unsafe { solver.as_mut() } {
        f(&mut handle.solver);
    }
}

/// `0`, or `1` with the message left for [`rgmin_last_error`].
fn flag(result: crate::Result<()>) -> i32 {
    match result {
        Ok(()) => 0,
        Err(e) => {
            set_last_error(&e.to_string());
            1
        }
    }
}

/// `RGMIN_SUCCESS`, or `RGMIN_INVALID_PARAMETER` with the message left for
/// [`rgmin_last_error`].
fn invalid_on_error(result: crate::Result<()>) -> rgmin_status_t {
    match result {
        Ok(()) => rgmin_status_t::RGMIN_SUCCESS,
        Err(e) => {
            set_last_error(&e.to_string());
            rgmin_status_t::RGMIN_INVALID_PARAMETER
        }
    }
}

/// Last error on this thread. Valid until the next rgmin C call.
#[unsafe(no_mangle)]
pub extern "C" fn rgmin_last_error() -> *const c_char {
    LAST_ERROR.with(|cell| cell.borrow().as_ptr())
}

/// The same borrowed string as [`rgmin_last_error`].
///
/// The pointer stays valid until the next rgmin call on this thread.
/// The caller does not free it.
#[unsafe(no_mangle)]
pub extern "C" fn rgmin_last_error_message() -> *const c_char {
    rgmin_last_error()
}

/// Package version, NUL-terminated.
#[unsafe(no_mangle)]
pub extern "C" fn rgmin_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

/// Return the compatibility identity for this C ABI build.
#[unsafe(no_mangle)]
pub extern "C" fn rgmin_abi_stamp() -> rgmin_abi_stamp_t {
    rgmin_abi_stamp_t {
        abi_major: RGMIN_ABI_VERSION_MAJOR,
        abi_minor: RGMIN_ABI_VERSION_MINOR,
        layout_revision: RGMIN_ABI_LAYOUT_REVISION,
    }
}

/// Return nonzero when a caller's ABI identity is accepted by this build.
///
/// # Safety
/// `stamp` is null or points to a readable [`rgmin_abi_stamp_t`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_abi_compatible(stamp: *const rgmin_abi_stamp_t) -> i32 {
    if stamp.is_null() {
        return 0;
    }
    let stamp = unsafe { &*stamp };
    i32::from(
        stamp.abi_major == RGMIN_ABI_VERSION_MAJOR
            && stamp.layout_revision == RGMIN_ABI_LAYOUT_REVISION,
    )
}

fn ccd_from_c(
    dimension: usize,
    radius: f64,
    include_corners: i32,
) -> Option<crate::quadrature::CentralComposite> {
    if !matches!(include_corners, 0 | 1) {
        set_last_error("include_corners must be 0 or 1");
        return None;
    }
    match crate::quadrature::CentralComposite::new(dimension, radius, include_corners == 1) {
        Ok(design) => Some(design),
        Err(error) => {
            set_last_error(&error.to_string());
            None
        }
    }
}

/// Report the point count, corner count and effective radius without allocating.
///
/// # Safety
/// Each output is null or points to a distinct writable object of the declared type.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_ccd_layout(
    dimension: usize,
    radius: f64,
    include_corners: i32,
    points: *mut usize,
    corners: *mut usize,
    effective_radius: *mut f64,
) -> rgmin_status_t {
    guarded("rgmin_ccd_layout", || {
        if points.is_null() || corners.is_null() || effective_radius.is_null() {
            set_last_error("rgmin_ccd_layout: null output");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let Some(design) = ccd_from_c(dimension, radius, include_corners) else {
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        };
        // All three addresses are writable by contract. Report only a complete design.
        unsafe {
            points.write(design.point_count());
            corners.write(design.corner_count());
            effective_radius.write(design.radius());
        }
        rgmin_status_t::RGMIN_SUCCESS
    })
}

/// Write a single point of a central composite design in standard coordinates.
///
/// # Safety
/// For valid dimensions, index and capacity, `out` is null or points to at
/// least `dimension` writable doubles. The buffer may be uninitialised.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_ccd_point(
    dimension: usize,
    radius: f64,
    include_corners: i32,
    index: usize,
    out: *mut f64,
    capacity: usize,
) -> rgmin_status_t {
    guarded("rgmin_ccd_point", || {
        if out.is_null() || capacity < dimension {
            set_last_error("rgmin_ccd_point: null or short output");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let Some(design) = ccd_from_c(dimension, radius, include_corners) else {
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        };
        let Ok(point) = design.point(index) else {
            set_last_error("rgmin_ccd_point: point index is out of range");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        };
        for (axis, value) in point.enumerate() {
            // The iterator produces exactly dimension coordinates. Its byte
            // extent fits isize and the caller supplies the checked capacity.
            unsafe { out.add(axis).write(value) };
        }
        rgmin_status_t::RGMIN_SUCCESS
    })
}

/// Write the ordered nodes and weights on `[-1, 1]` with or without the endpoints.
///
/// # Safety
/// For valid arguments and non-null pointers, each output must point to
/// at least `count` writable doubles. The buffers can be uninitialised.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_legendre_rule(
    count: usize,
    endpoints: i32,
    nodes: *mut f64,
    weights: *mut f64,
    capacity: usize,
) -> rgmin_status_t {
    guarded("rgmin_legendre_rule", || {
        if !matches!(endpoints, 0 | 1)
            || count < 1 + endpoints as usize
            || count > i32::MAX as usize
            || count > isize::MAX as usize / size_of::<f64>()
            || count > capacity
            || nodes.is_null()
            || weights.is_null()
            || nodes.addr().abs_diff(weights.addr()) < count * size_of::<f64>()
        {
            set_last_error("rgmin_legendre_rule: invalid order, endpoint flag or output buffers");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let rule = if endpoints == 0 {
            crate::quadrature::gauss_legendre(count)
        } else {
            crate::quadrature::gauss_lobatto_legendre(count)
        };
        let rule = match rule {
            Ok(rule) => rule,
            Err(error) => {
                set_last_error(&error.to_string());
                return rgmin_status_t::RGMIN_INTERNAL_ERROR;
            }
        };
        // Both slices have exactly count elements. The checked outputs are
        // disjoint and the rule owns its storage until both copies finish.
        unsafe {
            nodes.copy_from_nonoverlapping(rule.nodes.as_ptr(), count);
            weights.copy_from_nonoverlapping(rule.weights.as_ptr(), count);
        }
        rgmin_status_t::RGMIN_SUCCESS
    })
}

fn conjugacy_from_c(raw: i32) -> Result<Conjugacy, rgmin_status_t> {
    match raw {
        0 => Ok(Conjugacy::FletcherReeves),
        1 => Ok(Conjugacy::PolakRibiere),
        2 => Ok(Conjugacy::HestenesStiefel),
        3 => Ok(Conjugacy::DaiYuan),
        4 => Ok(Conjugacy::ConjugateDescent),
        5 => Ok(Conjugacy::HagerZhang),
        6 => Ok(Conjugacy::LiuStorey),
        7 => Ok(Conjugacy::FrPr),
        8 => Ok(Conjugacy::PolakRibierePlus),
        other => {
            set_last_error(&format!("rgmin_minimize_scg: unknown conjugacy {other}"));
            Err(rgmin_status_t::RGMIN_INVALID_PARAMETER)
        }
    }
}

fn method_from_c(m: rgmin_method_t, memory: usize) -> Method {
    match m {
        rgmin_method_t::RGMIN_POLAK_RIBIERE => Method::polak_ribiere(),
        rgmin_method_t::RGMIN_FLETCHER_REEVES => Method::nlcg(crate::Conjugacy::FletcherReeves),
        rgmin_method_t::RGMIN_BFGS => Method::Bfgs,
        rgmin_method_t::RGMIN_LBFGS => Method::Lbfgs {
            memory: if memory == 0 { 10 } else { memory },
        },
        rgmin_method_t::RGMIN_SR1 => Method::Sr1,
        rgmin_method_t::RGMIN_ADAM => Method::adam(),
        rgmin_method_t::RGMIN_STEEPEST => Method::Steepest,
        rgmin_method_t::RGMIN_SR2 => Method::Sr2,
        rgmin_method_t::RGMIN_PSO => Method::pso(),
        rgmin_method_t::RGMIN_HESTENES_STIEFEL => Method::nlcg(crate::Conjugacy::HestenesStiefel),
        rgmin_method_t::RGMIN_DAI_YUAN => Method::nlcg(crate::Conjugacy::DaiYuan),
        rgmin_method_t::RGMIN_CONJUGATE_DESCENT => Method::nlcg(crate::Conjugacy::ConjugateDescent),
        rgmin_method_t::RGMIN_HAGER_ZHANG => Method::nlcg(crate::Conjugacy::HagerZhang),
        rgmin_method_t::RGMIN_LIU_STOREY => Method::nlcg(crate::Conjugacy::LiuStorey),
        rgmin_method_t::RGMIN_FR_PR => Method::nlcg(crate::Conjugacy::FrPr),
        rgmin_method_t::RGMIN_NEWTON => Method::Newton {
            kind: NewtonKind::Shifted,
        },
        rgmin_method_t::RGMIN_RFO => Method::Newton {
            kind: NewtonKind::Rfo,
        },
        rgmin_method_t::RGMIN_FIRE => Method::Fire {
            kind: crate::FireKind::V1,
        },
        rgmin_method_t::RGMIN_BB => Method::Bb,
        rgmin_method_t::RGMIN_DOGLEG => Method::Dogleg,
        rgmin_method_t::RGMIN_FIRE2 => Method::Fire {
            kind: crate::FireKind::V2,
        },
        rgmin_method_t::RGMIN_QUICKMIN => Method::QuickMin,
        rgmin_method_t::RGMIN_ODE12R => Method::Ode12r,
        rgmin_method_t::RGMIN_DIIS => Method::Diis {
            memory: if memory == 0 { 6 } else { memory },
        },
        rgmin_method_t::RGMIN_NEWTON_CG => Method::NewtonCg,
        rgmin_method_t::RGMIN_NEWTON_PCG => Method::NewtonPcg,
        rgmin_method_t::RGMIN_POLAK_RIBIERE_PLUS => Method::polak_ribiere_plus(),
        rgmin_method_t::RGMIN_EON_CG => Method::eon_cg(),
        rgmin_method_t::RGMIN_GROMACS_STEEP => Method::GromacsSteep,
        rgmin_method_t::RGMIN_GROMACS_CG => Method::GromacsCg,
        rgmin_method_t::RGMIN_RCG => Method::rcg(),
        rgmin_method_t::RGMIN_GROMACS_LBFGS => Method::GromacsLbfgs,
        rgmin_method_t::RGMIN_MDMIN => Method::MdMin,
    }
}

fn method_to_c(method: &Method) -> Result<rgmin_method_t, ()> {
    let tag = match method {
        Method::Nlcg { conjugacy, restart } => match (conjugacy, restart) {
            (Conjugacy::PolakRibiere, crate::Restart::Powell { threshold })
                if *threshold == 0.5 =>
            {
                rgmin_method_t::RGMIN_EON_CG
            }
            (Conjugacy::FletcherReeves, _) => rgmin_method_t::RGMIN_FLETCHER_REEVES,
            (Conjugacy::PolakRibiere, _) => rgmin_method_t::RGMIN_POLAK_RIBIERE,
            (Conjugacy::PolakRibierePlus, _) => rgmin_method_t::RGMIN_POLAK_RIBIERE_PLUS,
            (Conjugacy::HestenesStiefel, _) => rgmin_method_t::RGMIN_HESTENES_STIEFEL,
            (Conjugacy::DaiYuan, _) => rgmin_method_t::RGMIN_DAI_YUAN,
            (Conjugacy::ConjugateDescent, _) => rgmin_method_t::RGMIN_CONJUGATE_DESCENT,
            (Conjugacy::HagerZhang, _) => rgmin_method_t::RGMIN_HAGER_ZHANG,
            (Conjugacy::LiuStorey, _) => rgmin_method_t::RGMIN_LIU_STOREY,
            (Conjugacy::FrPr, _) => rgmin_method_t::RGMIN_FR_PR,
            (Conjugacy::Hybrid { .. }, _) => return Err(()),
        },
        Method::Bfgs => rgmin_method_t::RGMIN_BFGS,
        Method::Lbfgs { .. } => rgmin_method_t::RGMIN_LBFGS,
        Method::Sr1 => rgmin_method_t::RGMIN_SR1,
        Method::Adam { .. } => rgmin_method_t::RGMIN_ADAM,
        Method::Steepest => rgmin_method_t::RGMIN_STEEPEST,
        Method::GromacsSteep => rgmin_method_t::RGMIN_GROMACS_STEEP,
        Method::GpMin => return Err(()),
        Method::GromacsCg => rgmin_method_t::RGMIN_GROMACS_CG,
        Method::GromacsLbfgs => rgmin_method_t::RGMIN_GROMACS_LBFGS,
        Method::Sr2 => rgmin_method_t::RGMIN_SR2,
        Method::Pso { .. } => rgmin_method_t::RGMIN_PSO,
        Method::Newton { kind } => match kind {
            NewtonKind::Shifted => rgmin_method_t::RGMIN_NEWTON,
            NewtonKind::Rfo => rgmin_method_t::RGMIN_RFO,
        },
        Method::Fire { kind } => match kind {
            crate::FireKind::V1 => rgmin_method_t::RGMIN_FIRE,
            crate::FireKind::V2 => rgmin_method_t::RGMIN_FIRE2,
        },
        Method::Bb => rgmin_method_t::RGMIN_BB,
        Method::Dogleg => rgmin_method_t::RGMIN_DOGLEG,
        Method::QuickMin => rgmin_method_t::RGMIN_QUICKMIN,
        Method::Ode12r => rgmin_method_t::RGMIN_ODE12R,
        Method::Diis { .. } => rgmin_method_t::RGMIN_DIIS,
        Method::NewtonCg => rgmin_method_t::RGMIN_NEWTON_CG,
        Method::NewtonPcg => rgmin_method_t::RGMIN_NEWTON_PCG,
        Method::Rcg { .. } => rgmin_method_t::RGMIN_RCG,
        Method::MdMin => rgmin_method_t::RGMIN_MDMIN,
    };
    Ok(tag)
}

/// Parse a method token into [`rgmin_method_t`]. Case is ignored.
/// Hyphens and spaces match underscores, so `newton-cg` and `newton_cg`
/// are the same method.
///
/// # Safety
/// `name` is a NUL-terminated UTF-8 string. `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_method_from_name(
    name: *const c_char,
    out: *mut rgmin_method_t,
) -> rgmin_status_t {
    if name.is_null() || out.is_null() {
        set_last_error("rgmin_method_from_name: null");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let text = unsafe { CStr::from_ptr(name) };
    let text = match text.to_str() {
        Ok(s) => s,
        Err(_) => {
            set_last_error("rgmin_method_from_name: name is not utf-8");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
    };
    match Method::from_name(text) {
        Ok(method) => match method_to_c(&method) {
            Ok(tag) => {
                unsafe { *out = tag };
                rgmin_status_t::RGMIN_SUCCESS
            }
            Err(()) => {
                set_last_error("rgmin_method_from_name: method has no C token");
                rgmin_status_t::RGMIN_INVALID_PARAMETER
            }
        },
        Err(e) => status_from_error(&e),
    }
}

/// Borrow a 1-D CPU f64 buffer as a DLPack tensor. Caller must
/// [`rgmin_tensor_free`] it. The buffer must outlive the tensor.
///
/// # Safety
/// `data` points to `len` writable f64s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_tensor_borrow_cpu_f64(
    data: *mut f64,
    len: usize,
) -> *mut DLManagedTensorVersioned {
    if data.is_null() || len == 0 {
        set_last_error("rgmin_tensor_borrow_cpu_f64: null or empty");
        return std::ptr::null_mut();
    }
    unsafe { create_borrowed_f64_1d(data, len, DLDeviceType::kDLCPU, 0) }
}

/// Release a tensor created by [`rgmin_tensor_borrow_cpu_f64`].
///
/// # Safety
/// `tensor` is null or a pointer from this crate's borrow helper.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_tensor_free(tensor: *mut DLManagedTensorVersioned) {
    if tensor.is_null() {
        return;
    }
    if let Some(deleter) = unsafe { (*tensor).deleter } {
        unsafe { deleter(tensor) };
    }
}

fn eigen_params_from_c(raw: *const rgmin_eigen_params_t) -> Result<EigenParams, rgmin_status_t> {
    if raw.is_null() {
        return Ok(EigenParams::default());
    }
    let p = unsafe { *raw };
    let kind = u8::try_from(p.kind)
        .ok()
        .and_then(EigensolverKind::from_ordinal)
        .ok_or_else(|| {
            set_last_error(&format!("rgmin_eigen_kind_t unknown ordinal {}", p.kind));
            rgmin_status_t::RGMIN_INVALID_PARAMETER
        })?;
    Ok(EigenParams {
        kind,
        nev: p.nev as usize,
        krylov: p.krylov as usize,
        max_iter: p.max_iter as usize,
        tol: p.tol,
        ..EigenParams::default()
    })
}

struct CHvp<'a> {
    hvp: rgmin_hvp_fn,
    user: *mut c_void,
    /// Set when the callback returns a failure status. The product is then
    /// NaN, so the caller can tell a failed callback from a failed projection.
    failed: Option<&'a Cell<bool>>,
}

impl ApplyHessian for CHvp<'_> {
    fn apply_hessian(&self, x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
        let n = x.len();
        let mut xbuf = x.to_owned();
        let mut vbuf = v.to_owned();
        let mut hv = Array1::zeros(n);
        let xt = unsafe { rgmin_tensor_borrow_cpu_f64(xbuf.as_mut_ptr(), n) };
        let vt = unsafe { rgmin_tensor_borrow_cpu_f64(vbuf.as_mut_ptr(), n) };
        let ht = unsafe { rgmin_tensor_borrow_cpu_f64(hv.as_mut_ptr(), n) };
        let st = unsafe { (self.hvp)(self.user, xt, vt, ht) };
        unsafe {
            rgmin_tensor_free(xt);
            rgmin_tensor_free(vt);
            rgmin_tensor_free(ht);
        }
        if st != rgmin_status_t::RGMIN_SUCCESS {
            if let Some(flag) = self.failed {
                flag.set(true);
            }
            return Array1::from_elem(n, f64::NAN);
        }
        hv
    }
}

struct CPrecond<'a> {
    precond: rgmin_precond_fn,
    user: *mut c_void,
    failed: &'a Cell<bool>,
}

struct IdentityBlock;

impl ApplyBlockPreconditioner for IdentityBlock {
    fn apply_block_preconditioner(&self, block: ArrayView2<f64>) -> Array2<f64> {
        block.to_owned()
    }
}

impl ApplyBlockPreconditioner for CPrecond<'_> {
    fn apply_block_preconditioner(&self, block: ArrayView2<f64>) -> Array2<f64> {
        let (n, m) = block.dim();
        let mut input = block.to_owned();
        let mut output = Array2::zeros((n, m));
        let (Some(input_slice), Some(output_slice)) = (input.as_slice_mut(), output.as_slice_mut())
        else {
            self.failed.set(true);
            return Array2::from_elem((n, m), f64::NAN);
        };
        let inn = unsafe { borrow_f64_matrix(input_slice.as_mut_ptr(), n, m) };
        let out = unsafe { borrow_f64_matrix(output_slice.as_mut_ptr(), n, m) };
        let status = unsafe { (self.precond)(self.user, inn, out) };
        unsafe {
            rgmin_tensor_free(inn);
            rgmin_tensor_free(out);
        }
        if status != rgmin_status_t::RGMIN_SUCCESS {
            self.failed.set(true);
            return Array2::from_elem((n, m), f64::NAN);
        }
        output
    }
}

/// Matrix-free lowest Hessian eigenpair. `params == NULL` is Lanczos.
/// Unlinked kinds return [`rgmin_status_t::RGMIN_UNAVAILABLE`].
///
/// # Safety
/// `hvp` is callable for the lifetime of this call. `x`, `seed`, and
/// `mode_out` are rank-1 f64 CPU tensors of equal length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_lowest_eigenpair(
    hvp: Option<rgmin_hvp_fn>,
    user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    seed: *const DLManagedTensorVersioned,
    mode_out: *mut DLManagedTensorVersioned,
    params: *const rgmin_eigen_params_t,
    out: *mut rgmin_lowest_mode_t,
) -> rgmin_status_t {
    unsafe {
        rgmin_lowest_eigenpair_with_options(
            hvp,
            user,
            x,
            seed,
            mode_out,
            params,
            std::ptr::null(),
            out,
        )
    }
}

unsafe fn create_borrowed_f64_1d(
    data: *mut f64,
    len: usize,
    device_type: DLDeviceType,
    device_id: i32,
) -> *mut DLManagedTensorVersioned {
    struct Ctx {
        shape: [i64; 1],
        strides: [i64; 1],
    }

    unsafe extern "C" fn deleter(ptr: *mut DLManagedTensorVersioned) {
        if ptr.is_null() {
            return;
        }
        let ctx = unsafe { (*ptr).manager_ctx.cast::<Ctx>() };
        if !ctx.is_null() {
            drop(unsafe { Box::from_raw(ctx) });
        }
        drop(unsafe { Box::from_raw(ptr) });
    }

    let ctx = Box::into_raw(Box::new(Ctx {
        shape: [len as i64],
        strides: [1],
    }));
    let dl_tensor = DLTensor {
        data: data.cast(),
        device: DLDevice {
            device_type,
            device_id,
        },
        ndim: 1,
        dtype: DLDataType {
            code: DLDataTypeCode::kDLFloat,
            bits: 64,
            lanes: 1,
        },
        shape: unsafe { (*ctx).shape.as_mut_ptr() },
        strides: unsafe { (*ctx).strides.as_mut_ptr() },
        byte_offset: 0,
    };
    let managed = Box::new(DLManagedTensorVersioned {
        version: DLPackVersion { major: 1, minor: 0 },
        manager_ctx: ctx.cast(),
        deleter: Some(deleter),
        flags: 0,
        dl_tensor,
    });
    Box::into_raw(managed)
}

/// A reusable DLPack shell for handing borrowed CPU f64 buffers across
/// the callback boundary without per-call allocation. Shape and strides
/// live beside the managed struct behind one `Box`, so the tensor's
/// self-referential pointers stay valid for the shell's lifetime; only
/// the data pointer and length change between calls. `deleter` is
/// `None` because the callee never owns the tensor.
struct StandingShell(Box<ShellInner>);

struct ShellInner {
    managed: DLManagedTensorVersioned,
    shape: [i64; 1],
    strides: [i64; 1],
}

// SAFETY: the raw pointers inside the shell reference only the shell's
// own boxed fields and, transiently, the buffer handed to `point_at`
// for one callback under the owning Mutex.
unsafe impl Send for StandingShell {}

impl StandingShell {
    fn new() -> Self {
        let mut inner = Box::new(ShellInner {
            managed: DLManagedTensorVersioned {
                version: DLPackVersion { major: 1, minor: 0 },
                manager_ctx: std::ptr::null_mut(),
                deleter: None,
                flags: 0,
                dl_tensor: DLTensor {
                    data: std::ptr::null_mut(),
                    device: DLDevice {
                        device_type: DLDeviceType::kDLCPU,
                        device_id: 0,
                    },
                    ndim: 1,
                    dtype: DLDataType {
                        code: DLDataTypeCode::kDLFloat,
                        bits: 64,
                        lanes: 1,
                    },
                    shape: std::ptr::null_mut(),
                    strides: std::ptr::null_mut(),
                    byte_offset: 0,
                },
            },
            shape: [0],
            strides: [1],
        });
        inner.managed.dl_tensor.shape = inner.shape.as_mut_ptr();
        inner.managed.dl_tensor.strides = inner.strides.as_mut_ptr();
        StandingShell(inner)
    }

    fn point_at(&mut self, data: *mut f64, len: usize) -> *mut DLManagedTensorVersioned {
        self.0.shape[0] = len as i64;
        self.0.managed.dl_tensor.data = data.cast();
        &mut self.0.managed
    }
}

/// Per-oracle standing storage: one shell for the iterate, one for the
/// output tensor, and a copy buffer for the rare non-contiguous view.
struct Scratch {
    x: StandingShell,
    out: StandingShell,
    xbuf: Vec<f64>,
}

impl Scratch {
    fn new() -> std::sync::Mutex<Self> {
        std::sync::Mutex::new(Scratch {
            x: StandingShell::new(),
            out: StandingShell::new(),
            xbuf: Vec::new(),
        })
    }

    /// The iterate tensor: pointed straight at contiguous view storage
    /// (the callback side receives it const), through the standing
    /// copy buffer otherwise.
    fn x_tensor(&mut self, xv: ndarray::ArrayView1<f64>) -> *mut DLManagedTensorVersioned {
        match xv.as_slice() {
            Some(s) => self.x.point_at(s.as_ptr() as *mut f64, s.len()),
            None => {
                self.xbuf.clear();
                self.xbuf.extend(xv.iter());
                self.x.point_at(self.xbuf.as_mut_ptr(), self.xbuf.len())
            }
        }
    }
}

struct ScgFfiOracle<F>
where
    F: Fn(ndarray::ArrayView1<f64>) -> (f64, Array1<f64>) + Send + Sync,
{
    inner: Oracle<F>,
    curv: Option<usize>,
    user: usize,
    scratch: std::sync::Mutex<Scratch>,
}

impl<F> Objective<f64> for ScgFfiOracle<F>
where
    F: Fn(ndarray::ArrayView1<f64>) -> (f64, Array1<f64>) + Send + Sync,
{
    fn dim(&self) -> usize {
        Objective::dim(&self.inner)
    }
    fn bounds(&self) -> &Bounds<f64> {
        self.inner.bounds()
    }
    fn eval(&self, x: ndarray::ArrayView1<f64>) -> f64 {
        self.inner.eval(x)
    }
}

impl<F> Gradient<f64> for ScgFfiOracle<F>
where
    F: Fn(ndarray::ArrayView1<f64>) -> (f64, Array1<f64>) + Send + Sync,
{
    fn dim(&self) -> usize {
        Gradient::dim(&self.inner)
    }
    fn grad(&self, x: ndarray::ArrayView1<f64>) -> Array1<f64> {
        self.inner.grad(x)
    }
}

impl<F> DifferentiableObjective<f64> for ScgFfiOracle<F>
where
    F: Fn(ndarray::ArrayView1<f64>) -> (f64, Array1<f64>) + Send + Sync,
{
    fn value_and_gradient(&self, x: ndarray::ArrayView1<f64>) -> (f64, Array1<f64>) {
        self.inner.value_and_gradient(x)
    }
}

impl<F> DirectionalCurvature for ScgFfiOracle<F>
where
    F: Fn(ndarray::ArrayView1<f64>) -> (f64, Array1<f64>) + Send + Sync,
{
    fn directional_curvature(
        &self,
        x: ndarray::ArrayView1<f64>,
        d: ndarray::ArrayView1<f64>,
    ) -> Option<f64> {
        let curv_ptr = self.curv?;
        let curv_fn: rgmin_curv_fn = unsafe { std::mem::transmute(curv_ptr) };
        let user = self.user as *mut c_void;
        let mut s = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let xt = s.x_tensor(x);
        let dt = match d.as_slice() {
            Some(sl) => s.out.point_at(sl.as_ptr() as *mut f64, sl.len()),
            None => {
                // rare non-contiguous direction: reuse xbuf then retarget out
                let mut tmp = d.to_owned();
                let p = tmp.as_mut_ptr();
                let n = tmp.len();
                let dt = s.out.point_at(p, n);
                let mut curv = 0.0;
                let st = unsafe { curv_fn(user, xt, dt, &mut curv) };
                return (st == rgmin_status_t::RGMIN_SUCCESS).then_some(curv);
            }
        };
        let mut curv = 0.0;
        let st = unsafe { curv_fn(user, xt, dt, &mut curv) };
        (st == rgmin_status_t::RGMIN_SUCCESS).then_some(curv)
    }
}

fn cpu_f64_parts(
    t: *const DLManagedTensorVersioned,
    name: &str,
) -> Result<(*mut f64, usize), rgmin_status_t> {
    if t.is_null() {
        set_last_error(&format!("{name}: null tensor"));
        return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
    }
    let t = unsafe { &*t };
    if t.version.major != 1 || t.version.minor != 0 {
        set_last_error(&format!(
            "{name}: unsupported DLPack version {}.{}",
            t.version.major, t.version.minor
        ));
        return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
    }
    let dl = &t.dl_tensor;
    if dl.device.device_type != DLDeviceType::kDLCPU {
        set_last_error(&format!(
            "{name}: device {:?} not supported in this build (CPU only)",
            dl.device.device_type as i32
        ));
        return Err(rgmin_status_t::RGMIN_UNSUPPORTED_DEVICE);
    }
    if dl.ndim != 1
        || dl.dtype.code != DLDataTypeCode::kDLFloat
        || dl.dtype.bits != 64
        || dl.dtype.lanes != 1
        || dl.shape.is_null()
        || dl.data.is_null()
    {
        set_last_error(&format!("{name}: need rank-1 f64 contiguous DLPack"));
        return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
    }
    let n = unsafe { *dl.shape as usize };
    if n == 0 {
        set_last_error(&format!("{name}: empty"));
        return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
    }
    if !dl.strides.is_null() && unsafe { *dl.strides } != 1 {
        set_last_error(&format!("{name}: non-unit stride"));
        return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
    }
    let ptr = unsafe { (dl.data as *mut u8).add(dl.byte_offset as usize) as *mut f64 };
    Ok((ptr, n))
}

fn cpu_f64_slice<'a>(
    t: *const DLManagedTensorVersioned,
    name: &str,
) -> Result<&'a [f64], rgmin_status_t> {
    let (ptr, len) = cpu_f64_parts(t, name)?;
    Ok(unsafe { slice::from_raw_parts(ptr.cast_const(), len) })
}

fn cpu_f64_slice_mut<'a>(
    t: *mut DLManagedTensorVersioned,
    name: &str,
) -> Result<&'a mut [f64], rgmin_status_t> {
    let (ptr, len) = cpu_f64_parts(t.cast_const(), name)?;
    Ok(unsafe { slice::from_raw_parts_mut(ptr, len) })
}

/// The initial point check shared by the one shot C minimizers.
///
/// `entry` is the prefix that entry point puts on its other error
/// messages, so the host sees which call refused the start.
fn reject_non_finite_initial(entry: &str, x: &[f64]) -> Result<(), rgmin_status_t> {
    if x.iter().any(|value| !value.is_finite()) {
        set_last_error(&format!("{entry}: x contains a non-finite value"));
        return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
    }
    Ok(())
}

/// Minimize `f` from the 1-D f64 DLPack iterate `x`. On success, `x` is
/// overwritten with the accepted point.
///
/// # Safety
///
/// `eval` and `grad` must be callable for the lifetime of this call.
/// `x` must be a writable rank-1 f64 tensor. Non-CPU devices return
/// [`rgmin_status_t::RGMIN_UNSUPPORTED_DEVICE`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_minimize(
    eval: Option<rgmin_eval_fn>,
    grad: Option<rgmin_grad_fn>,
    user: *mut c_void,
    x: *mut DLManagedTensorVersioned,
    ctrl: *const rgmin_control_t,
    method: rgmin_method_t,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    unsafe { rgmin_minimize_opts(eval, grad, user, x, ctrl, method, 0, 0, out) }
}

/// [`rgmin_minimize`] with the two opt-in controls. A nonzero
/// `error_on_unmet` writes `x` and `out`, then returns
/// [`rgmin_status_t::RGMIN_UNMET_STOP`]. `backward_polish` has no Hessian
/// on this entry and does not change the step. ABI minor 49.
///
/// This symbol reads `ctrl` and writes `out` as layout revision 5.
/// `include/rgmin.h` routes the name to [`rgmin_minimize_opts_sized`].
///
/// # Safety
/// Same as [`rgmin_minimize`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_minimize_opts(
    eval: Option<rgmin_eval_fn>,
    grad: Option<rgmin_grad_fn>,
    user: *mut c_void,
    x: *mut DLManagedTensorVersioned,
    ctrl: *const rgmin_control_t,
    method: rgmin_method_t,
    error_on_unmet: i32,
    backward_polish: i32,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    unsafe {
        rgmin_minimize_opts_sized(
            eval,
            grad,
            user,
            x,
            ctrl,
            RGMIN_CONTROL_REVISION5_SIZE,
            method,
            error_on_unmet,
            backward_polish,
            out,
        )
    }
}

/// [`rgmin_minimize_opts`] for a caller that states
/// `sizeof(rgmin_control_t)` as `ctrl_size`. [`RGMIN_CONTROL_REVISION5_SIZE`]
/// reads the revision 5 fields and writes a revision 5 report;
/// [`RGMIN_CONTROL_REVISION6_SIZE`] reads through `require_convergence`
/// and writes `converged`; a size of at least this build's struct also
/// reads `noise_eps_f`. Any other size is
/// [`rgmin_status_t::RGMIN_INVALID_PARAMETER`]. ABI minor 55.
///
/// # Safety
/// Same as [`rgmin_minimize`], with `ctrl` readable for `ctrl_size`
/// bytes and `out` writable for the layout that size names.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_minimize_opts_sized(
    eval: Option<rgmin_eval_fn>,
    grad: Option<rgmin_grad_fn>,
    user: *mut c_void,
    x: *mut DLManagedTensorVersioned,
    ctrl: *const rgmin_control_t,
    ctrl_size: usize,
    method: rgmin_method_t,
    error_on_unmet: i32,
    backward_polish: i32,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let eval = match eval {
            Some(f) => f,
            None => {
                set_last_error("rgmin_minimize: eval is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        let grad = match grad {
            Some(f) => f,
            None => {
                set_last_error("rgmin_minimize: grad is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        if matches!(
            method,
            rgmin_method_t::RGMIN_NEWTON | rgmin_method_t::RGMIN_RFO | rgmin_method_t::RGMIN_DOGLEG
        ) {
            set_last_error("rgmin_minimize: Newton/RFO/dogleg needs rgmin_minimize_hess");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        if ctrl.is_null() || out.is_null() {
            set_last_error("rgmin_minimize: ctrl/out null");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let (c, layout) = match unsafe { load_control("rgmin_minimize", ctrl, ctrl_size) } {
            Ok(loaded) => loaded,
            Err(status) => return status,
        };
        let init = match cpu_f64_slice_mut(x, "x") {
            Ok(s) => s.to_vec(),
            Err(st) => return st,
        };
        if let Err(status) = reject_non_finite_initial("rgmin_minimize", &init) {
            return status;
        }
        let n = init.len();
        let obj = c_oracle(eval, grad, user, n);
        let control = control_with_flags(&c, error_on_unmet, backward_polish);
        let mut slot = None;
        let outcome = minimize_method_observed(
            &obj,
            Array1::from(init),
            &control,
            method_from_c(method, c.memory),
            LineSearch::default(),
            take_observer(&c, n, &mut slot),
        );
        finish_one_shot(x, out, outcome, layout)
    })) {
        Ok(s) => s,
        Err(_) => {
            set_last_error("rgmin_minimize: panic");
            rgmin_status_t::RGMIN_INTERNAL_ERROR
        }
    }
}

const RCG_BETA_FLETCHER_REEVES: i32 = 0;
const RCG_BETA_PRP_PLUS: i32 = 1;
const RCG_BETA_HAGER_ZHANG: i32 = 2;
const RCG_TRANSPORT_SCALED: i32 = 0;
const RCG_TRANSPORT_IDENTITY: i32 = 1;
const RCG_LINESEARCH_WOLFE: i32 = 0;
const RCG_LINESEARCH_BRENT: i32 = 1;

/// Riemannian CG coefficient, transport and line search. ABI minor 65.
///
/// `beta` is 0 for Fletcher-Reeves, 1 for PRP+ and 2 for Hager-Zhang.
/// `transport` is 0 for the scaled transport and 1 for the identity.
/// `linesearch` is 0 for the strong Wolfe search and 1 for Brent.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rgmin_rcg_options_t {
    /// Coefficient tag. Unknown values are rejected.
    pub beta: i32,
    /// Transport tag. Unknown values are rejected.
    pub transport: i32,
    /// Line-search tag. Unknown values are rejected.
    pub linesearch: i32,
    /// Riemannian gradient norm that stops the run.
    pub grad_tol: f64,
    /// Iteration cap.
    pub max_iter: usize,
    /// First trial displacement length.
    pub initial_step: f64,
}

impl Default for rgmin_rcg_options_t {
    fn default() -> Self {
        let opts = crate::RcgOptions::default();
        Self {
            beta: RCG_BETA_PRP_PLUS,
            transport: RCG_TRANSPORT_SCALED,
            linesearch: RCG_LINESEARCH_WOLFE,
            grad_tol: opts.grad_tol,
            max_iter: opts.max_iter,
            initial_step: opts.initial_step,
        }
    }
}

/// Run `body` so that a panic never crosses the C boundary. A panic
/// becomes [`rgmin_status_t::RGMIN_INTERNAL_ERROR`] with the entry point
/// named in [`rgmin_last_error`].
fn guarded(name: &str, body: impl FnOnce() -> rgmin_status_t) -> rgmin_status_t {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)) {
        Ok(status) => status,
        Err(_) => {
            set_last_error(&format!("{name}: panic"));
            rgmin_status_t::RGMIN_INTERNAL_ERROR
        }
    }
}

fn rcg_options_from_c(
    raw: *const rgmin_rcg_options_t,
) -> Result<crate::RcgOptions, rgmin_status_t> {
    let Some(raw) = (unsafe { raw.as_ref() }) else {
        return Ok(crate::RcgOptions::default());
    };
    let beta = match raw.beta {
        RCG_BETA_FLETCHER_REEVES => crate::RcgBeta::FletcherReeves,
        RCG_BETA_PRP_PLUS => crate::RcgBeta::PrpPlus,
        RCG_BETA_HAGER_ZHANG => crate::RcgBeta::HagerZhang,
        other => {
            set_last_error(&format!(
                "rgmin_minimize_rcg: beta {other} is not 0, 1 or 2"
            ));
            return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
        }
    };
    let transport = match raw.transport {
        RCG_TRANSPORT_SCALED => crate::RcgTransport::Scaled,
        RCG_TRANSPORT_IDENTITY => crate::RcgTransport::Identity,
        other => {
            set_last_error(&format!(
                "rgmin_minimize_rcg: transport {other} is not 0 or 1"
            ));
            return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
        }
    };
    let linesearch = match raw.linesearch {
        RCG_LINESEARCH_WOLFE => LineSearch::wolfe(
            crate::RCG_WOLFE_C1,
            crate::RCG_WOLFE_C2,
            crate::RCG_WOLFE_MAX_ITER,
        ),
        RCG_LINESEARCH_BRENT => LineSearch::default(),
        other => {
            set_last_error(&format!(
                "rgmin_minimize_rcg: linesearch {other} is not 0 or 1"
            ));
            return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
        }
    };
    let opts = crate::RcgOptions::default()
        .with_beta(beta)
        .with_transport(transport)
        .with_linesearch(linesearch)
        .with_grad_tol(raw.grad_tol)
        .with_max_iter(raw.max_iter)
        .with_initial_step(raw.initial_step);
    opts.validate().map_err(|err| status_from_error(&err))?;
    Ok(opts)
}

fn rcg_as_report(out: crate::RcgMin, grad_tol: f64, max_iter: usize) -> crate::Report {
    use crate::Status;
    let status = if out.grad_norm <= grad_tol {
        Status::Tolerance
    } else if out.iterations < max_iter {
        Status::StepTolerance
    } else {
        Status::Budget
    };
    crate::Report {
        value: out.value,
        coords: out.x,
        steps: out.iterations,
        grad_norm: out.grad_norm,
        unresolved_curvature: None,
        converged: out.grad_norm <= grad_tol,
        stop_norm: StopNorm::Two,
        grad: None,
        status,
        reason: None,
        evals: out.evals,
    }
}

/// [`crate::RcgOptions::default`] as a C record. ABI minor 65.
#[unsafe(no_mangle)]
pub extern "C" fn rgmin_rcg_options_default() -> rgmin_rcg_options_t {
    rgmin_rcg_options_t::default()
}

/// Riemannian CG in Euclidean space. `options` null selects
/// [`rgmin_rcg_options_default`]. A line-search trial whose retraction
/// slope cannot be resolved, [`Error::RcgSlope`], returns
/// [`rgmin_status_t::RGMIN_INVALID_PARAMETER`] and leaves `x` as it was.
///
/// # Safety
///
/// `eval` and `grad` must be callable for the lifetime of this call.
/// `x` is a CPU f64 tensor updated in place. `out` is written on success.
/// `options` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_minimize_rcg(
    eval: Option<rgmin_eval_fn>,
    grad: Option<rgmin_grad_fn>,
    user: *mut c_void,
    x: *mut DLManagedTensorVersioned,
    options: *const rgmin_rcg_options_t,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    guarded("rgmin_minimize_rcg", || {
        let eval = match eval {
            Some(f) => f,
            None => {
                set_last_error("rgmin_minimize_rcg: eval is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        let grad = match grad {
            Some(f) => f,
            None => {
                set_last_error("rgmin_minimize_rcg: grad is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        if out.is_null() {
            set_last_error("rgmin_minimize_rcg: out is NULL");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let opts = match rcg_options_from_c(options) {
            Ok(opts) => opts,
            Err(st) => return st,
        };
        let init = match cpu_f64_slice_mut(x, "x") {
            Ok(s) => s.to_vec(),
            Err(st) => return st,
        };
        if init.iter().any(|value| !value.is_finite()) {
            set_last_error("rgmin_minimize_rcg: x contains a non-finite value");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let n = init.len();
        let obj = c_oracle(eval, grad, user, n);
        let solved = crate::minimize_rcg(
            &crate::manifold::Euclidean,
            Array1::from(init),
            |xv| obj.value_and_gradient(xv),
            &opts,
        );
        finish_one_shot(
            x,
            out,
            solved.map(|min| rcg_as_report(min, opts.grad_tol, opts.max_iter)),
            CLayout::Current,
        )
    })
}

/// Møller SCG. `curv` is optional: null uses the finite-difference probe;
/// a callback that returns success supplies `dᵀ ∇²f(x) d`.
///
/// # Safety
///
/// Same as [`rgmin_minimize`]. `curv`, when non-null, must be callable
/// for the lifetime of this call. `params` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_minimize_scg(
    eval: Option<rgmin_eval_fn>,
    grad: Option<rgmin_grad_fn>,
    curv: Option<rgmin_curv_fn>,
    user: *mut c_void,
    x: *mut DLManagedTensorVersioned,
    ctrl: *const rgmin_control_t,
    params: *const rgmin_scg_params_t,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    unsafe {
        rgmin_minimize_scg_with_options(
            eval,
            grad,
            curv,
            user,
            x,
            ctrl,
            params,
            std::ptr::null(),
            out,
        )
    }
}

/// Cautious limited-memory Riemannian BFGS on the session manifold token.
///
/// Null `params` selects [`Rlbfgs::default`]. The token uses the same
/// default shapes as [`rgmin_solver_set_manifold`]. ABI minor 51.
///
/// This symbol reads `ctrl` and writes `out` as layout revision 5.
/// `include/rgmin.h` routes the name to [`rgmin_minimize_rlbfgs_sized`].
///
/// # Safety
///
/// Same as [`rgmin_minimize`]. `params` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_minimize_rlbfgs(
    eval: Option<rgmin_eval_fn>,
    grad: Option<rgmin_grad_fn>,
    user: *mut c_void,
    x: *mut DLManagedTensorVersioned,
    ctrl: *const rgmin_control_t,
    params: *const rgmin_rlbfgs_t,
    manifold: rgmin_manifold_t,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    unsafe {
        rgmin_minimize_rlbfgs_sized(
            eval,
            grad,
            user,
            x,
            ctrl,
            RGMIN_CONTROL_REVISION5_SIZE,
            params,
            manifold,
            out,
        )
    }
}

/// [`rgmin_minimize_rlbfgs`] for a caller that states
/// `sizeof(rgmin_control_t)` as `ctrl_size`, read as in
/// [`rgmin_minimize_opts_sized`]. ABI minor 55.
///
/// # Safety
/// Same as [`rgmin_minimize_opts_sized`]. `params` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_minimize_rlbfgs_sized(
    eval: Option<rgmin_eval_fn>,
    grad: Option<rgmin_grad_fn>,
    user: *mut c_void,
    x: *mut DLManagedTensorVersioned,
    ctrl: *const rgmin_control_t,
    ctrl_size: usize,
    params: *const rgmin_rlbfgs_t,
    manifold: rgmin_manifold_t,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let eval = match eval {
            Some(f) => f,
            None => {
                set_last_error("rgmin_minimize_rlbfgs: eval is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        let grad = match grad {
            Some(f) => f,
            None => {
                set_last_error("rgmin_minimize_rlbfgs: grad is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        if ctrl.is_null() || out.is_null() {
            set_last_error("rgmin_minimize_rlbfgs: ctrl/out null");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let (c, layout) = match unsafe { load_control("rgmin_minimize_rlbfgs", ctrl, ctrl_size) } {
            Ok(loaded) => loaded,
            Err(status) => return status,
        };
        let rlbfgs = match rlbfgs_from_c(params) {
            Ok(params) => params,
            Err(status) => return status,
        };
        let init = match cpu_f64_slice_mut(x, "x") {
            Ok(s) => s.to_vec(),
            Err(st) => return st,
        };
        if init.iter().any(|value| !value.is_finite()) {
            set_last_error("rgmin_minimize_rlbfgs: x contains a non-finite value");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let n = init.len();
        let obj = c_oracle(eval, grad, user, n);
        let control = control_from_c(&c);
        let kind = kind_from_token(manifold);
        let mut slot = None;
        let outcome = minimize_rlbfgs_observed(
            &kind,
            &obj,
            Array1::from(init),
            &control,
            &rlbfgs,
            take_observer(&c, n, &mut slot),
        );
        finish_one_shot(x, out, outcome, layout)
    })) {
        Ok(status) => status,
        Err(_) => {
            set_last_error("rgmin_minimize_rlbfgs: panic");
            rgmin_status_t::RGMIN_INTERNAL_ERROR
        }
    }
}

fn rlbfgs_from_c(params: *const rgmin_rlbfgs_t) -> std::result::Result<Rlbfgs, rgmin_status_t> {
    if params.is_null() {
        return Ok(Rlbfgs::default());
    }
    let params = unsafe { &*params };
    let built = Rlbfgs {
        memory: params.memory,
        cautious_slope: params.cautious_slope,
        armijo: params.armijo,
        backtrack: params.backtrack,
        linesearch_max: params.linesearch_max,
        grad_ratio: params.grad_ratio,
    };
    match built.check() {
        Ok(()) => Ok(built),
        Err(err) => {
            set_last_error(&err.to_string());
            Err(rgmin_status_t::RGMIN_INVALID_PARAMETER)
        }
    }
}

/// Minimize with a Newton / RFO direction. `hess` writes a length-`n²`
/// row-major Hessian at the current `x`.
///
/// # Safety
///
/// Same as [`rgmin_minimize`]. `hess` must be callable for the lifetime
/// of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_minimize_hess(
    eval: Option<rgmin_eval_fn>,
    grad: Option<rgmin_grad_fn>,
    hess: Option<rgmin_hess_fn>,
    user: *mut c_void,
    x: *mut DLManagedTensorVersioned,
    ctrl: *const rgmin_control_t,
    method: rgmin_method_t,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    unsafe { rgmin_minimize_hess_opts(eval, grad, hess, user, x, ctrl, method, 0, 0, out) }
}

/// [`rgmin_minimize_hess`] with the two opt-in controls. A nonzero
/// `backward_polish` runs the shifted Newton or RFO polish on the
/// supplied Hessian. ABI minor 49.
///
/// This symbol reads `ctrl` and writes `out` as layout revision 5.
/// `include/rgmin.h` routes the name to [`rgmin_minimize_hess_opts_sized`].
///
/// # Safety
/// Same as [`rgmin_minimize_hess`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_minimize_hess_opts(
    eval: Option<rgmin_eval_fn>,
    grad: Option<rgmin_grad_fn>,
    hess: Option<rgmin_hess_fn>,
    user: *mut c_void,
    x: *mut DLManagedTensorVersioned,
    ctrl: *const rgmin_control_t,
    method: rgmin_method_t,
    error_on_unmet: i32,
    backward_polish: i32,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    unsafe {
        rgmin_minimize_hess_opts_sized(
            eval,
            grad,
            hess,
            user,
            x,
            ctrl,
            RGMIN_CONTROL_REVISION5_SIZE,
            method,
            error_on_unmet,
            backward_polish,
            out,
        )
    }
}

/// [`rgmin_minimize_hess_opts`] for a caller that states
/// `sizeof(rgmin_control_t)` as `ctrl_size`, read as in
/// [`rgmin_minimize_opts_sized`]. ABI minor 55.
///
/// # Safety
/// Same as [`rgmin_minimize_opts_sized`]. `hess` must be callable for
/// the lifetime of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_minimize_hess_opts_sized(
    eval: Option<rgmin_eval_fn>,
    grad: Option<rgmin_grad_fn>,
    hess: Option<rgmin_hess_fn>,
    user: *mut c_void,
    x: *mut DLManagedTensorVersioned,
    ctrl: *const rgmin_control_t,
    ctrl_size: usize,
    method: rgmin_method_t,
    error_on_unmet: i32,
    backward_polish: i32,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let eval = match eval {
            Some(f) => f,
            None => {
                set_last_error("rgmin_minimize_hess: eval is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        let grad = match grad {
            Some(f) => f,
            None => {
                set_last_error("rgmin_minimize_hess: grad is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        let hess = match hess {
            Some(f) => f,
            None => {
                set_last_error("rgmin_minimize_hess: hess is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        if ctrl.is_null() || out.is_null() {
            set_last_error("rgmin_minimize_hess: ctrl/out null");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let (c, layout) = match unsafe { load_control("rgmin_minimize_hess", ctrl, ctrl_size) } {
            Ok(loaded) => loaded,
            Err(status) => return status,
        };
        let init = match cpu_f64_slice_mut(x, "x") {
            Ok(s) => s.to_vec(),
            Err(st) => return st,
        };
        if let Err(status) = reject_non_finite_initial("rgmin_minimize_hess", &init) {
            return status;
        }
        let n = init.len();
        let obj = c_oracle_hess(eval, grad, hess, user, n);
        let control = control_with_flags(&c, error_on_unmet, backward_polish);
        let rust_method = method_from_c(method, c.memory);
        let mut slot = None;
        let outcome = minimize_method_hess_observed(
            &obj,
            Array1::from(init),
            &control,
            rust_method,
            LineSearch::default(),
            take_observer(&c, n, &mut slot),
        );
        finish_one_shot(x, out, outcome, layout)
    })) {
        Ok(s) => s,
        Err(_) => {
            set_last_error("rgmin_minimize_hess: panic");
            rgmin_status_t::RGMIN_INTERNAL_ERROR
        }
    }
}

/// Steihaug-Toint Newton-CG from an analytic Hessian-vector product.
/// `method` is [`rgmin_method_t::RGMIN_NEWTON_CG`] or
/// [`rgmin_method_t::RGMIN_NEWTON_PCG`]. The product is never expanded
/// into a dense Hessian.
///
/// # Safety
/// Same as [`rgmin_minimize`]. `hvp` must be callable for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_minimize_hvp(
    eval: Option<rgmin_eval_fn>,
    grad: Option<rgmin_grad_fn>,
    hvp: Option<rgmin_hvp_fn>,
    user: *mut c_void,
    x: *mut DLManagedTensorVersioned,
    ctrl: *const rgmin_control_t,
    method: rgmin_method_t,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    unsafe { rgmin_minimize_hvp_opts(eval, grad, hvp, user, x, ctrl, method, 0, 0, out) }
}

/// [`rgmin_minimize_hvp`] with the two opt-in controls. A nonzero
/// `backward_polish` assembles the product into a Hessian and polishes.
/// ABI minor 49.
///
/// This symbol reads `ctrl` and writes `out` as layout revision 5.
/// `include/rgmin.h` routes the name to [`rgmin_minimize_hvp_opts_sized`].
///
/// # Safety
/// Same as [`rgmin_minimize_hvp`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_minimize_hvp_opts(
    eval: Option<rgmin_eval_fn>,
    grad: Option<rgmin_grad_fn>,
    hvp: Option<rgmin_hvp_fn>,
    user: *mut c_void,
    x: *mut DLManagedTensorVersioned,
    ctrl: *const rgmin_control_t,
    method: rgmin_method_t,
    error_on_unmet: i32,
    backward_polish: i32,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    unsafe {
        rgmin_minimize_hvp_opts_sized(
            eval,
            grad,
            hvp,
            user,
            x,
            ctrl,
            RGMIN_CONTROL_REVISION5_SIZE,
            method,
            error_on_unmet,
            backward_polish,
            out,
        )
    }
}

/// [`rgmin_minimize_hvp_opts`] for a caller that states
/// `sizeof(rgmin_control_t)` as `ctrl_size`, read as in
/// [`rgmin_minimize_opts_sized`]. ABI minor 55.
///
/// # Safety
/// Same as [`rgmin_minimize_opts_sized`]. `hvp` must be callable for
/// this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_minimize_hvp_opts_sized(
    eval: Option<rgmin_eval_fn>,
    grad: Option<rgmin_grad_fn>,
    hvp: Option<rgmin_hvp_fn>,
    user: *mut c_void,
    x: *mut DLManagedTensorVersioned,
    ctrl: *const rgmin_control_t,
    ctrl_size: usize,
    method: rgmin_method_t,
    error_on_unmet: i32,
    backward_polish: i32,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let eval = match eval {
            Some(f) => f,
            None => {
                set_last_error("rgmin_minimize_hvp: eval is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        let grad = match grad {
            Some(f) => f,
            None => {
                set_last_error("rgmin_minimize_hvp: grad is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        let hvp = match hvp {
            Some(f) => f,
            None => {
                set_last_error("rgmin_minimize_hvp: hvp is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        if ctrl.is_null() || out.is_null() {
            set_last_error("rgmin_minimize_hvp: ctrl/out null");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let (c, layout) = match unsafe { load_control("rgmin_minimize_hvp", ctrl, ctrl_size) } {
            Ok(loaded) => loaded,
            Err(status) => return status,
        };
        let init = match cpu_f64_slice_mut(x, "x") {
            Ok(s) => s.to_vec(),
            Err(st) => return st,
        };
        if let Err(status) = reject_non_finite_initial("rgmin_minimize_hvp", &init) {
            return status;
        }
        let n = init.len();
        let obj = c_oracle_hvp(eval, grad, hvp, user, n);
        let control = control_with_flags(&c, error_on_unmet, backward_polish);
        let mut slot = None;
        let outcome = minimize_method_hvp_observed(
            &obj,
            Array1::from(init),
            &control,
            method_from_c(method, c.memory),
            LineSearch::default(),
            take_observer(&c, n, &mut slot),
        );
        finish_one_shot(x, out, outcome, layout)
    })) {
        Ok(s) => s,
        Err(_) => {
            set_last_error("rgmin_minimize_hvp: panic");
            rgmin_status_t::RGMIN_INTERNAL_ERROR
        }
    }
}

/// First callback failure of a solve. Once set, later callbacks are
/// skipped and answer NaN, so the solver winds down in a few cheap
/// iterations and the entry reports the first status.
struct CallbackFailure(std::sync::Mutex<Option<(rgmin_status_t, &'static str)>>);

impl CallbackFailure {
    fn new() -> Self {
        Self(std::sync::Mutex::new(None))
    }

    fn is_set(&self) -> bool {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some()
    }

    fn record(&self, status: rgmin_status_t, which: &'static str) {
        let mut slot = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if slot.is_none() {
            *slot = Some((status, which));
        }
    }

    fn get(&self) -> Option<(rgmin_status_t, &'static str)> {
        *self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// A caller's vector preconditioner behind [`Preconditioner`]. The
/// residual is handed to the callback in place and the output is the one
/// length-`n` allocation of an application; the tensor shells are standing.
struct CVecPrecond<'a> {
    precond: rgmin_vec_precond_fn,
    user: *mut c_void,
    scratch: std::sync::Mutex<Scratch>,
    failure: &'a CallbackFailure,
}

impl Preconditioner for CVecPrecond<'_> {
    fn solve(&self, r: ArrayView1<f64>) -> Array1<f64> {
        let m = r.len();
        if self.failure.is_set() {
            return Array1::from_elem(m, f64::NAN);
        }
        let mut s = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let rt = s.x_tensor(r);
        let mut z = Array1::zeros(m);
        let zt = s.out.point_at(z.as_mut_ptr(), m);
        let status = unsafe { (self.precond)(self.user, rt, zt) };
        if status != rgmin_status_t::RGMIN_SUCCESS {
            self.failure.record(status, "precond");
            return Array1::from_elem(m, f64::NAN);
        }
        z
    }
}

/// Newton-CG over a fused value-and-gradient callback and a Hessian action,
/// both recording their first failure in `failure`. `x` and `v` reach the
/// action as standing tensors over the solver's own storage; the result is
/// the one length-`n` allocation of an action.
fn c_oracle_hvp_fg<'a>(
    evalgrad: rgmin_evalgrad_fn,
    hvp: rgmin_hvp_fn,
    user: *mut c_void,
    n: usize,
    failure: &'a CallbackFailure,
) -> impl HessianVector + 'a {
    let fg_ptr = evalgrad as usize;
    let hvp_ptr = hvp as usize;
    let user_addr = user as usize;
    let fg_scratch = Scratch::new();
    let hvp_x = Scratch::new();
    let hvp_v = Scratch::new();
    HvpOracle::unbounded(
        n,
        move |xv| {
            let fg_fn: rgmin_evalgrad_fn = unsafe { std::mem::transmute(fg_ptr) };
            let m = xv.len();
            if failure.is_set() {
                return (f64::INFINITY, Array1::from_elem(m, f64::NAN));
            }
            let mut s = fg_scratch
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let xt = s.x_tensor(xv);
            let mut value = 0.0;
            let mut g = Array1::zeros(m);
            let gt = s.out.point_at(g.as_mut_ptr(), m);
            let status = unsafe { fg_fn(user_addr as *mut c_void, xt, &mut value, gt) };
            if status != rgmin_status_t::RGMIN_SUCCESS {
                failure.record(status, "evalgrad");
                return (f64::INFINITY, Array1::from_elem(m, f64::NAN));
            }
            (value, g)
        },
        move |xv, vv| {
            let hvp_fn: rgmin_hvp_fn = unsafe { std::mem::transmute(hvp_ptr) };
            let m = vv.len();
            if failure.is_set() {
                return Array1::from_elem(m, f64::NAN);
            }
            let mut s = hvp_x
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let xt = s.x_tensor(xv);
            let mut vs = hvp_v
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let vt = vs.x_tensor(vv);
            let mut hv = Array1::zeros(m);
            let ht = vs.out.point_at(hv.as_mut_ptr(), m);
            let status = unsafe { hvp_fn(user_addr as *mut c_void, xt, vt, ht) };
            if status != rgmin_status_t::RGMIN_SUCCESS {
                failure.record(status, "hvp");
                return Array1::from_elem(m, f64::NAN);
            }
            hv
        },
    )
}

/// Trust-region Newton-CG under a caller's preconditioner. `evalgrad`
/// computes `f(x)` and its gradient in one call, `hvp` computes `H(x) v`,
/// and `precond` applies `P^{-1}` to one residual; a null `precond` is the
/// identity and runs plain Steihaug-Toint CG. `user` reaches all three
/// callbacks. `P` takes no iterate and stays fixed for the solve, so it
/// must be symmetric positive definite wherever the solve goes; a caller
/// that wants it to follow the iterate keeps that state behind `user`.
///
/// `ctrl` is read as in [`rgmin_minimize_opts_sized`]: `istep` seeds the
/// trust radius and `maxmove` caps it. Nonzero `error_on_unmet` and
/// `backward_polish` act as in [`rgmin_minimize_hvp_opts_sized`].
///
/// A callback that returns a status other than
/// [`rgmin_status_t::RGMIN_SUCCESS`] aborts the solve: later callbacks are
/// skipped, `x` and `out` stay as they were, that status is returned, and
/// `rgmin_last_error` names the callback. Negative curvature is not a
/// failure; the step follows it to the trust boundary.
///
/// Allocations of length `n`: one outer iteration makes 10 and one inner CG
/// iteration makes 2, the Hessian action and the preconditioner
/// application, because the Rust traits return owned arrays. The
/// callback tensors point at solver storage in standing shells, so no
/// copy of `x`, `v` or `r` is made.
/// ABI minor 66.
///
/// # Safety
/// `evalgrad`, `hvp` and, when non-null, `precond` must be callable for
/// this call and write only their output tensor. `x` is a writable rank-1
/// CPU f64 tensor; `ctrl` is readable for `ctrl_size` bytes; `out` is
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_minimize_hvp_precond_sized(
    evalgrad: Option<rgmin_evalgrad_fn>,
    hvp: Option<rgmin_hvp_fn>,
    precond: Option<rgmin_vec_precond_fn>,
    user: *mut c_void,
    x: *mut DLManagedTensorVersioned,
    ctrl: *const rgmin_control_t,
    ctrl_size: usize,
    error_on_unmet: i32,
    backward_polish: i32,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    guarded("rgmin_minimize_hvp_precond", || {
        let Some(evalgrad) = evalgrad else {
            set_last_error("rgmin_minimize_hvp_precond: evalgrad is NULL");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        };
        let Some(hvp) = hvp else {
            set_last_error("rgmin_minimize_hvp_precond: hvp is NULL");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        };
        if ctrl.is_null() || out.is_null() {
            set_last_error("rgmin_minimize_hvp_precond: ctrl/out null");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let (c, layout) =
            match unsafe { load_control("rgmin_minimize_hvp_precond", ctrl, ctrl_size) } {
                Ok(loaded) => loaded,
                Err(status) => return status,
            };
        let init = match cpu_f64_slice_mut(x, "x") {
            Ok(s) => s.to_vec(),
            Err(st) => return st,
        };
        if let Err(status) = reject_non_finite_initial("rgmin_minimize_hvp_precond", &init) {
            return status;
        }
        let n = init.len();
        let failure = CallbackFailure::new();
        let obj = c_oracle_hvp_fg(evalgrad, hvp, user, n, &failure);
        let control = control_with_flags(&c, error_on_unmet, backward_polish);
        let outcome = match precond {
            Some(precond) => {
                let pc = CVecPrecond {
                    precond,
                    user,
                    scratch: Scratch::new(),
                    failure: &failure,
                };
                let mut slot = None;
                minimize_newton_cg_precond_observed(
                    &obj,
                    Array1::from(init),
                    &control,
                    &pc,
                    take_observer(&c, n, &mut slot),
                )
            }
            None => {
                let mut slot = None;
                minimize_newton_cg_observed(
                    &obj,
                    Array1::from(init),
                    &control,
                    take_observer(&c, n, &mut slot),
                )
            }
        };
        if let Some((status, which)) = failure.get() {
            set_last_error(&format!(
                "rgmin_minimize_hvp_precond: {which} callback returned status {}",
                status as i32
            ));
            return status;
        }
        finish_one_shot(x, out, outcome, layout)
    })
}

/// Minimize an eindir-compatible objective without taking ownership of it.
///
/// The objective must provide an analytic gradient and the producer's ABI
/// stamp must be compatible with this build. The objective remains owned by
/// the caller for the full duration of the call.
///
/// # Safety
///
/// `objective`, `stamp`, `x`, `ctrl`, and `out` must be valid for the duration
/// of this call. `objective` and `stamp` must come from the same compatible
/// eindir ABI family. `x` must be a writable rank-1 CPU f64 tensor.
///
/// This symbol reads `ctrl` and writes `out` as layout revision 5.
/// `include/rgmin.h` routes the name to [`rgmin_minimize_eindir_sized`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_minimize_eindir(
    objective: *const eindir_objective_t,
    stamp: *const eindir_abi_stamp_t,
    x: *mut DLManagedTensorVersioned,
    ctrl: *const rgmin_control_t,
    method: rgmin_method_t,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    unsafe {
        minimize_eindir_named(
            "rgmin_minimize_eindir",
            objective,
            stamp,
            x,
            ctrl,
            RGMIN_CONTROL_REVISION5_SIZE,
            method,
            0,
            0,
            out,
        )
    }
}

/// [`rgmin_minimize_eindir`] with the two opt-in controls. A nonzero
/// `error_on_unmet` writes `x` and `out`, then returns
/// [`rgmin_status_t::RGMIN_UNMET_STOP`]. `backward_polish` has no Hessian
/// on this entry and does not change the step. ABI minor 53.
///
/// This symbol reads `ctrl` and writes `out` as layout revision 5.
/// `include/rgmin.h` routes the name to [`rgmin_minimize_eindir_opts_sized`].
///
/// # Safety
/// Same as [`rgmin_minimize_eindir`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_minimize_eindir_opts(
    objective: *const eindir_objective_t,
    stamp: *const eindir_abi_stamp_t,
    x: *mut DLManagedTensorVersioned,
    ctrl: *const rgmin_control_t,
    method: rgmin_method_t,
    error_on_unmet: i32,
    backward_polish: i32,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    unsafe {
        minimize_eindir_named(
            "rgmin_minimize_eindir_opts",
            objective,
            stamp,
            x,
            ctrl,
            RGMIN_CONTROL_REVISION5_SIZE,
            method,
            error_on_unmet,
            backward_polish,
            out,
        )
    }
}

/// The body of both eindir one-shots. `entry` is the symbol the host
/// called, so an error names that entry and not the one that delegates.
unsafe fn minimize_eindir_named(
    entry: &str,
    objective: *const eindir_objective_t,
    stamp: *const eindir_abi_stamp_t,
    x: *mut DLManagedTensorVersioned,
    ctrl: *const rgmin_control_t,
    ctrl_size: usize,
    method: rgmin_method_t,
    error_on_unmet: i32,
    backward_polish: i32,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if objective.is_null() || stamp.is_null() || ctrl.is_null() || out.is_null() {
            set_last_error(&format!("{entry}: null argument"));
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let (c, layout) = match unsafe { load_control(entry, ctrl, ctrl_size) } {
            Ok(loaded) => loaded,
            Err(status) => return status,
        };
        if unsafe { eindir_core_abi_compatible(stamp) } == 0 {
            set_last_error(&format!("{entry}: incompatible eindir ABI stamp"));
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        if unsafe { eindir_objective_has_grad(objective) } == 0 {
            set_last_error(&format!("{entry}: objective has no gradient"));
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let init = match cpu_f64_slice_mut(x, "x") {
            Ok(s) => s.to_vec(),
            Err(st) => return st,
        };
        if let Err(status) = reject_non_finite_initial(entry, &init) {
            return status;
        }
        let dim = unsafe { (*objective).dim };
        if dim != init.len() {
            set_last_error(&format!(
                "{entry}: x length {} != objective dim {}",
                init.len(),
                dim
            ));
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let objective_addr = objective as usize;
        let scratch = Scratch::new();
        let callback_failed = Arc::new(AtomicBool::new(false));
        let failed_in_callback = Arc::clone(&callback_failed);
        let obj = Oracle::unbounded(dim, move |xv| {
            let objective = objective_addr as *const eindir_objective_t;
            let m = xv.len();
            let mut s = scratch
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let xt = s.x_tensor(xv);
            let mut value = 0.0;
            let eval_status = unsafe { eindir_objective_eval(objective, xt, &mut value) };
            let mut gradient = Array1::zeros(m);
            let gt = s.out.point_at(gradient.as_mut_ptr(), m);
            let grad_status = unsafe { eindir_objective_grad(objective, xt, gt) };
            if eval_status != eindir_status_t::EINDIR_SUCCESS
                || grad_status != eindir_status_t::EINDIR_SUCCESS
            {
                failed_in_callback.store(true, Ordering::Relaxed);
                return (f64::INFINITY, Array1::from_elem(m, f64::NAN));
            }
            failed_in_callback.store(false, Ordering::Relaxed);
            (value, gradient)
        });
        let control = control_with_flags(&c, error_on_unmet, backward_polish);
        let mut slot = None;
        let outcome = minimize_method_observed(
            &obj,
            Array1::from(init),
            &control,
            method_from_c(method, c.memory),
            LineSearch::default(),
            take_observer(&c, dim, &mut slot),
        );
        let oracle_failed = matches!(outcome, Err(Error::Oracle { .. }));
        let status = finish_one_shot(x, out, outcome, layout);
        if oracle_failed
            && status == rgmin_status_t::RGMIN_INTERNAL_ERROR
            && callback_failed.load(Ordering::Relaxed)
        {
            set_last_error(&format!("{entry}: eindir evaluation failed"));
        }
        status
    })) {
        Ok(s) => s,
        Err(_) => {
            set_last_error(&format!("{entry}: panic"));
            rgmin_status_t::RGMIN_INTERNAL_ERROR
        }
    }
}

/// [`rgmin_minimize_eindir`] for a caller that states
/// `sizeof(rgmin_control_t)` as `ctrl_size`, read as in
/// [`rgmin_minimize_opts_sized`]. ABI minor 55.
///
/// # Safety
/// Same as [`rgmin_minimize_eindir`], with `ctrl` readable for
/// `ctrl_size` bytes and `out` writable for the layout that size names.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_minimize_eindir_sized(
    objective: *const eindir_objective_t,
    stamp: *const eindir_abi_stamp_t,
    x: *mut DLManagedTensorVersioned,
    ctrl: *const rgmin_control_t,
    ctrl_size: usize,
    method: rgmin_method_t,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    unsafe {
        minimize_eindir_named(
            "rgmin_minimize_eindir_sized",
            objective,
            stamp,
            x,
            ctrl,
            ctrl_size,
            method,
            0,
            0,
            out,
        )
    }
}

/// [`rgmin_minimize_eindir_opts`] for a caller that states
/// `sizeof(rgmin_control_t)` as `ctrl_size`, read as in
/// [`rgmin_minimize_opts_sized`].
///
/// # Safety
/// Same as [`rgmin_minimize_eindir`], with `ctrl` readable for
/// `ctrl_size` bytes and `out` writable for the layout that size names.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_minimize_eindir_opts_sized(
    objective: *const eindir_objective_t,
    stamp: *const eindir_abi_stamp_t,
    x: *mut DLManagedTensorVersioned,
    ctrl: *const rgmin_control_t,
    ctrl_size: usize,
    method: rgmin_method_t,
    error_on_unmet: i32,
    backward_polish: i32,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    unsafe {
        minimize_eindir_named(
            "rgmin_minimize_eindir_opts_sized",
            objective,
            stamp,
            x,
            ctrl,
            ctrl_size,
            method,
            error_on_unmet,
            backward_polish,
            out,
        )
    }
}

/// Opaque session. Algorithm memory lives here; `x` stays a DLPack tensor.
pub struct rgmin_solver_t {
    solver: Solver,
    /// Gradient behind the last successful step report.
    grad: Option<Array1<f64>>,
    /// Doubt of the last successful step report about its minimum.
    doubt: Option<crate::UnresolvedCurvature>,
    /// The report layout of the caller that created this session.
    layout: CLayout,
}

/// Allocate a session. `dim` is the length of `x`. Null on bad arguments.
///
/// Since 0.6.0 the session opens with [`Accept::Energy`]
/// (`RGMIN_ACCEPT_ENERGY`), where 0.5 opened with `RGMIN_ACCEPT_NONE`.
/// The default L-BFGS step is the eOn cap, which runs no energy test
/// under either. Line searches take the same value window under both.
/// Under the energy policy a step that is not line-searched backtracks on
/// a rise, a non-positive `istep` opens steepest descent, unpreconditioned
/// nonlinear CG, BFGS, SR1, SR2 and BB with a unit-length step, and BFGS,
/// SR1 and SR2 rescale their first step.
/// [`rgmin_solver_set_accept`] with `RGMIN_ACCEPT_NONE` restores the 0.5
/// behaviour.
///
/// This symbol reads `ctrl` as layout revision 5, and each step of the
/// session writes a revision 5 report. `include/rgmin.h` routes the name
/// to [`rgmin_solver_create_sized`].
///
/// # Safety
/// `ctrl` is null or points to a readable [`rgmin_control_revision5_t`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_create(
    method: rgmin_method_t,
    ctrl: *const rgmin_control_t,
    dim: usize,
) -> *mut rgmin_solver_t {
    unsafe { rgmin_solver_create_sized(method, ctrl, RGMIN_CONTROL_REVISION5_SIZE, dim) }
}

/// [`rgmin_solver_create`] for a caller that states
/// `sizeof(rgmin_control_t)` as `ctrl_size`. The session's reports
/// follow the same layout. A size that is none of
/// [`RGMIN_CONTROL_REVISION5_SIZE`], [`RGMIN_CONTROL_REVISION6_SIZE`]
/// and at least this build's struct returns null. ABI minor 55.
///
/// # Safety
/// `ctrl` is null or readable for `ctrl_size` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_create_sized(
    method: rgmin_method_t,
    ctrl: *const rgmin_control_t,
    ctrl_size: usize,
    dim: usize,
) -> *mut rgmin_solver_t {
    if ctrl.is_null() || dim == 0 {
        set_last_error("rgmin_solver_create: null ctrl or dim=0");
        return std::ptr::null_mut();
    }
    let (c, layout) = match unsafe { load_control("rgmin_solver_create", ctrl, ctrl_size) } {
        Ok(loaded) => loaded,
        Err(_) => return std::ptr::null_mut(),
    };
    let control = control_from_c(&c);
    let mut solver = Solver::new(method_from_c(method, c.memory), control, dim).with_gtol(c.gtol);
    solver.set_accept(Accept::Energy);
    if c.istep <= 0.0 {
        solver.set_unit_first_step();
    }
    Box::into_raw(Box::new(rgmin_solver_t {
        solver,
        grad: None,
        doubt: None,
        layout,
    }))
}

/// Release a session from [`rgmin_solver_create`].
///
/// # Safety
/// `solver` is null or a session from [`rgmin_solver_create`] that is not
/// yet freed. The handle is dangling after this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_free(solver: *mut rgmin_solver_t) {
    if !solver.is_null() {
        drop(unsafe { Box::from_raw(solver) });
    }
}

/// Drop method memory. The next step is a cold start from the current `x`.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_forget(solver: *mut rgmin_solver_t) {
    unsafe { with_solver(solver, |s| s.forget()) };
}

/// Keep the method memory, drop the point: the next step evaluates the
/// objective afresh at the current `x` (initial step scale, empty
/// acceptance window) and the retained curvature preconditions it. The
/// restart for a sequence of related objectives.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_rebase(solver: *mut rgmin_solver_t) {
    unsafe { with_solver(solver, |s| s.rebase()) };
}

/// Set the Euclidean step cap used by the next [`rgmin_solver_step`].
/// Positive and finite is the cap, zero or NaN keeps the defaults, and a
/// negative or infinite value turns every step cap off.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_maxmove(solver: *mut rgmin_solver_t, maxmove: f64) {
    unsafe { with_solver(solver, |s| s.set_maxmove(maxmove)) };
}

/// How an L-BFGS session uses a caller Hessian (eOn `lbfgs_step`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum rgmin_qn_step_t {
    /// Two-loop. A supplied Hessian is \(H_0 = P^{-1}\).
    RGMIN_QN_LBFGS = 0,
    /// Regularized Newton on the caller Hessian.
    RGMIN_QN_NEWTON = 1,
    /// Banerjee RFO on the caller Hessian.
    RGMIN_QN_RFO = 2,
}

/// eOn `lbfgs_step`. Legal on an `RGMIN_LBFGS` session with [`rgmin_solver_step_hess`].
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_qn_step(
    solver: *mut rgmin_solver_t,
    step: rgmin_qn_step_t,
) {
    if solver.is_null() {
        return;
    }
    let qn = match step {
        rgmin_qn_step_t::RGMIN_QN_NEWTON => QnStep::Newton,
        rgmin_qn_step_t::RGMIN_QN_RFO => QnStep::Rfo,
        rgmin_qn_step_t::RGMIN_QN_LBFGS => QnStep::TwoLoop,
    };
    unsafe { (*solver).solver.set_qn_step(qn) };
}

/// Parameters of the exponential preconditioner. ABI minor 28.
///
/// `mu` and `r_nn` are NaN when the session should compute them.
/// `a` and `c_stab` are NaN for the paper defaults (3 and 0.1).
/// `length_*` are the edges of an orthorhombic cell, and a nonpositive one
/// leaves its axis open. The cell gives a pair without a distance its nearest
/// image, and it is the period of a probe for the energy scale. Along an open
/// axis the probe takes the span of the positions.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rgmin_exp_t {
    /// Exponent A. NaN selects 3.
    pub a: f64,
    /// Diagonal stabilization. NaN selects 0.1. Must be positive otherwise.
    pub c_stab: f64,
    /// Energy scale. NaN leaves it to the session, see
    /// [`rgmin_solver_set_precon`].
    pub mu: f64,
    /// Nearest-neighbour distance. NaN or nonpositive selects the paper's rule.
    pub r_nn: f64,
    /// Cutoff. Nonpositive keeps every supplied pair.
    pub r_cut: f64,
    /// Edge of the cell along x. Nonpositive leaves the axis open.
    pub length_x: f64,
    /// Edge of the cell along y.
    pub length_y: f64,
    /// Edge of the cell along z.
    pub length_z: f64,
    /// Nonzero assembles the matrix and probes μ at every step, with one more
    /// gradient each time.
    pub recalc_mu: i32,
}

/// Install the exponential preconditioner on a session.
///
/// `pair_i` and `pair_j` have length `npair` and index atoms in the
/// session vector (`dim = 3 N`, C order). With a null `distance` every pair is
/// measured at the point of a step, to its nearest image in the cell of
/// `params`. Otherwise `distance` has length `npair` and its values stay. Every
/// entry is then one image, so a pair that reaches several images in a small
/// cell has an entry for each of them. `anchor_i` and `anchor_r` are bonds to
/// atoms with no coordinate in the vector; both are null when `nanchor` is 0.
///
/// # Safety
///
/// Every pointer argument must be null or valid for the type and
/// length documented above; a session handle must come from
/// [`rgmin_solver_create`] and not yet be freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_exp(
    solver: *mut rgmin_solver_t,
    params: *const rgmin_exp_t,
    pair_i: *const u32,
    pair_j: *const u32,
    distance: *const f64,
    npair: usize,
    anchor_i: *const u32,
    anchor_r: *const f64,
    nanchor: usize,
) -> rgmin_status_t {
    if solver.is_null() || params.is_null() {
        set_last_error("rgmin_solver_set_exp: null solver or params");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    if npair > 0 && (pair_i.is_null() || pair_j.is_null()) {
        set_last_error("rgmin_solver_set_exp: null pair list");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    if nanchor > 0 && (anchor_i.is_null() || anchor_r.is_null()) {
        set_last_error("rgmin_solver_set_exp: null anchor list");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let p = unsafe { &*params };
    let dim = unsafe { (*solver).solver.dim() };
    if dim % 3 != 0 {
        set_last_error("rgmin_solver_set_exp: dimension is not a multiple of 3");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let i = if npair == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(pair_i, npair) }
    };
    let j = if npair == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(pair_j, npair) }
    };
    let r = if distance.is_null() {
        Vec::new()
    } else {
        unsafe { slice::from_raw_parts(distance, npair) }.to_vec()
    };
    let mut anchor = Vec::with_capacity(nanchor);
    if nanchor > 0 {
        let ai = unsafe { slice::from_raw_parts(anchor_i, nanchor) };
        let ar = unsafe { slice::from_raw_parts(anchor_r, nanchor) };
        for k in 0..nanchor {
            anchor.push((ai[k] as usize, ar[k]));
        }
    }
    let neighbours = Neighbours {
        i: i.iter().map(|&v| v as usize).collect(),
        j: j.iter().map(|&v| v as usize).collect(),
        r,
        anchor,
    };
    let exp_params = exp_params_from_c(p);
    // Supplied distances do not need the geometry. A Cartesian
    // list is placed on the next step, when the session holds `x`.
    if neighbours.r.is_empty() {
        invalid_on_error(
            ExpState::deferred(neighbours, exp_params)
                .map(|state| unsafe { (*solver).solver.set_exp_deferred(state) }),
        )
    } else {
        let positions = vec![0.0; dim];
        invalid_on_error(unsafe {
            (*solver).solver.set_exp(
                ndarray::ArrayView1::from(positions.as_slice()),
                &neighbours,
                &exp_params,
            )
        })
    }
}

fn exp_params_from_c(p: &rgmin_exp_t) -> ExpParams {
    let defaults = ExpParams::default();
    let finite_pos = |v: f64| v.is_finite() && v > 0.0;
    let lengths = if finite_pos(p.length_x) || finite_pos(p.length_y) || finite_pos(p.length_z) {
        Some([p.length_x, p.length_y, p.length_z])
    } else {
        None
    };
    ExpParams {
        a: if p.a.is_finite() { p.a } else { defaults.a },
        c_stab: if p.c_stab.is_finite() {
            p.c_stab
        } else {
            defaults.c_stab
        },
        mu: if p.mu.is_finite() { Some(p.mu) } else { None },
        r_nn: if finite_pos(p.r_nn) {
            Some(p.r_nn)
        } else {
            None
        },
        r_cut: if finite_pos(p.r_cut) {
            Some(p.r_cut)
        } else {
            None
        },
        recalc_mu: p.recalc_mu != 0,
        lengths,
        ..defaults
    }
}

/// Drop the exponential preconditioner installed by [`rgmin_solver_set_exp`].
///
/// # Safety
///
/// Every pointer argument must be null or valid for the type and
/// length documented above; a session handle must come from
/// [`rgmin_solver_create`] and not yet be freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_clear_exp(solver: *mut rgmin_solver_t) {
    unsafe { with_solver(solver, |s| s.clear_exp()) };
}

/// Energy scale of the installed exponential preconditioner. NaN without one
/// and before a step has given it a scale.
///
/// # Safety
///
/// Every pointer argument must be null or valid for the type and
/// length documented above; a session handle must come from
/// [`rgmin_solver_create`] and not yet be freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_exp_mu(solver: *const rgmin_solver_t) -> f64 {
    if solver.is_null() {
        return f64::NAN;
    }
    unsafe { (*solver).solver.exp_mu().unwrap_or(f64::NAN) }
}

/// Raise an estimate of the exponential energy scale below 1 to 1.
///
/// Nonzero `on` sets the floor and zero clears it. See
/// [`crate::Solver::set_exp_mu_floor`]. [`rgmin_solver_set_exp`] and
/// [`rgmin_solver_set_precon`] install the preconditioner with the
/// floor off. A null solver, or a solver
/// with no exponential preconditioner, returns
/// [`rgmin_status_t::RGMIN_INVALID_PARAMETER`]. [`rgmin_last_error`]
/// names this function. A successful call clears a stale error.
/// ABI minor 78. No struct changes.
///
/// # Safety
///
/// `solver` must be null or a live handle from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_exp_mu_floor(
    solver: *mut rgmin_solver_t,
    on: i32,
) -> rgmin_status_t {
    let Some(solver) = (unsafe { solver.as_mut() }) else {
        set_last_error("rgmin_solver_set_exp_mu_floor: null solver");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    };
    if solver.solver.set_exp_mu_floor(on != 0) {
        set_last_error("");
        return rgmin_status_t::RGMIN_SUCCESS;
    }
    set_last_error("rgmin_solver_set_exp_mu_floor: no exponential preconditioner");
    rgmin_status_t::RGMIN_INVALID_PARAMETER
}

/// How a session takes a proposed step (eOn `lbfgs_accept`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum rgmin_accept_t {
    /// Take the maxmove-clipped step.
    RGMIN_ACCEPT_NONE = 0,
    /// Refuse an energy rise (up to 10 halvings).
    RGMIN_ACCEPT_ENERGY = 1,
    /// Grippo window of the last five accepted values.
    RGMIN_ACCEPT_NONMONOTONE = 2,
    /// Clipped quasi-Newton step, one oracle, no line search. Released 0.5.2.
    RGMIN_ACCEPT_STEP = 3,
}

/// eOn `lbfgs_accept`. Legal on any session.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_accept(
    solver: *mut rgmin_solver_t,
    accept: rgmin_accept_t,
) {
    if solver.is_null() {
        return;
    }
    let a = match accept {
        rgmin_accept_t::RGMIN_ACCEPT_ENERGY => Accept::Energy,
        rgmin_accept_t::RGMIN_ACCEPT_NONMONOTONE => Accept::Nonmonotone,
        rgmin_accept_t::RGMIN_ACCEPT_NONE => Accept::None,
        rgmin_accept_t::RGMIN_ACCEPT_STEP => Accept::Step,
    };
    unsafe { (*solver).solver.set_accept(a) };
}

/// GROMACS steep parameters on a `RGMIN_GROMACS_STEEP` session.
/// Returns 0, or 1 on a null session, an invalid shrink factor, or a
/// session that is not `RGMIN_GROMACS_STEEP`.
///
/// `max_constraint_shrinks` is an exact budget, including 0: 0 returns
/// `RGMIN_CONSTRAINT_ERROR` on the first failed projection, and a positive
/// value allows that many consecutive failed projections before the error,
/// while the displacement is still at least rgmin's displacement
/// floor. A failure that crosses that floor returns
/// `RGMIN_STOP_MACHINE_PRECISION` and keeps the last accepted point.
/// ABI minor 52.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_gromacs_steep(
    solver: *mut rgmin_solver_t,
    shrink: f64,
    max_constraint_shrinks: u32,
) -> i32 {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_gromacs_steep: null solver");
        return 1;
    }
    let config = GromacsSteepConfig::default()
        .with_shrink(shrink)
        .with_max_constraint_shrinks(max_constraint_shrinks);
    flag(unsafe { (*solver).solver.set_gromacs_steep_config(config) })
}

/// Largest consecutive failed-projection budget from a GROMACS steep
/// step size and shrink factor before the displacement falls below
/// rgmin's displacement floor. Invalid input gives 0. The result is
/// capped to bound construction time. ABI minor 52.
#[unsafe(no_mangle)]
pub extern "C" fn rgmin_gromacs_steep_max_constraint_shrinks(step_size: f64, shrink: f64) -> u32 {
    crate::gromacs_steep_max_constraint_shrinks(step_size, shrink)
}

/// GROMACS conjugate-gradient parameters on a `RGMIN_GROMACS_CG` session.
///
/// `nstcgsteep == 0` turns the periodic steepest-descent restart off, as
/// in GROMACS. Returns 0 on success, or 1 when `solver` is null or is not
/// a `RGMIN_GROMACS_CG` session. ABI minor 54.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_gromacs_cg(
    solver: *mut rgmin_solver_t,
    nstcgsteep: u32,
) -> i32 {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_gromacs_cg: null solver");
        return 1;
    }
    let config = GromacsCgConfig::default().with_nstcgsteep(nstcgsteep);
    flag(unsafe { (*solver).solver.set_gromacs_cg_config(config) })
}

/// GROMACS L-BFGS correction count on a `RGMIN_GROMACS_LBFGS` session.
///
/// `nbfgscorr` is the number of stored displacement and gradient pairs.
/// Zero is rejected. Returns 0 on success, or 1 when `solver` is null,
/// `nbfgscorr` is zero, or the session is not `RGMIN_GROMACS_LBFGS`.
/// ABI minor 67.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_gromacs_lbfgs(
    solver: *mut rgmin_solver_t,
    nbfgscorr: u32,
) -> i32 {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_gromacs_lbfgs: null solver");
        return 1;
    }
    let config = GromacsLbfgsConfig::default().with_nbfgscorr(nbfgscorr as usize);
    flag(unsafe { (*solver).solver.set_gromacs_lbfgs_config(config) })
}

/// Gradient norm a session compares to `gtol` and writes to
/// [`rgmin_report_t::grad_norm`]. Integers match [`StopNorm`].
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum rgmin_stop_norm_t {
    /// `||g||_2` (default).
    RGMIN_STOP_NORM_TWO = 0,
    /// Largest per-atom norm: ASE `fmax`, eOn `max_atom`, LAMMPS `max`.
    RGMIN_STOP_NORM_MAX_ATOM = 1,
    /// Largest absolute component: eOn `max_component`, LAMMPS `inf`.
    RGMIN_STOP_NORM_INF = 2,
    /// `||g||_2 / sqrt(n)`: eOn `rms`. ABI minor 32.
    RGMIN_STOP_NORM_RMS = 3,
}

/// Select the session stop norm. ABI minor 29. Returns 0, or 1 on a
/// null session or an unknown integer.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_stop_norm(solver: *mut rgmin_solver_t, norm: i32) -> i32 {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_stop_norm: null solver");
        return 1;
    }
    let norm = match norm {
        0 => StopNorm::Two,
        1 => StopNorm::MaxAtom,
        2 => StopNorm::Inf,
        3 => StopNorm::Rms,
        _ => {
            set_last_error("rgmin_solver_set_stop_norm: unknown norm");
            return 1;
        }
    };
    unsafe { (*solver).solver.set_stop_norm(norm) };
    0
}

/// Read `[at, n)` as cell coordinates with the cell cap `maxmove`
/// (see [`crate::Solver::set_cell_block`]). ABI minor 80.
///
/// # Safety
///
/// `solver` must be null or a live handle from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_cell_block(
    solver: *mut rgmin_solver_t,
    at: usize,
    maxmove: f64,
) -> rgmin_status_t {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_cell_block: null solver");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    match unsafe { (*solver).solver.set_cell_block(at, maxmove) } {
        Ok(()) => {
            set_last_error("");
            rgmin_status_t::RGMIN_SUCCESS
        }
        Err(e) => status_from_error(&e),
    }
}

/// Opt in to [`rgmin_status_t::RGMIN_UNMET_STOP`] from a later run that
/// reads this session's control. One step is unchanged. ABI minor 49.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_error_on_unmet(solver: *mut rgmin_solver_t, on: i32) {
    unsafe { with_solver(solver, |s| s.set_error_on_unmet(on != 0)) };
}

/// Record the backward-error polish flag. A session step does not form
/// a Hessian. ABI minor 49.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_backward_polish(solver: *mut rgmin_solver_t, on: i32) {
    unsafe { with_solver(solver, |s| s.set_backward_polish(on != 0)) };
}

/// Opt in to [`rgmin_status_t::RGMIN_NOT_CONVERGED`] from a later run
/// that reads this session's control. A step stays success, except that
/// a steepest, BFGS, nonlinear CG or Adam step which took no move and
/// left its state unchanged reports
/// [`rgmin_stop_t::RGMIN_STOP_STEP_TOLERANCE`]. ABI minor 55.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_require_convergence(
    solver: *mut rgmin_solver_t,
    on: i32,
) {
    unsafe { with_solver(solver, |s| s.set_require_convergence(on != 0)) };
}

/// First-order floor `n * eps * (1 + |value| + sum |x_i|)`, with
/// `eps` equal to [`f64::EPSILON`]. A null `x` or `n == 0` uses an
/// empty coordinate vector. ABI minor 49.
///
/// # Safety
/// `x` is null or readable for `n` doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_backward_error_floor(value: f64, x: *const f64, n: usize) -> f64 {
    if x.is_null() || n == 0 {
        return crate::backward_error_floor(value, ArrayView1::from(&[]));
    }
    let coords = unsafe { slice::from_raw_parts(x, n) };
    crate::backward_error_floor(value, ArrayView1::from(coords))
}

/// FIRE 2.0 parameter set. Integers match [`crate::FirePreset`].
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum rgmin_fire_preset_t {
    /// What a new `RGMIN_FIRE2` session runs.
    RGMIN_FIRE_PRESET_DEFAULT = 0,
    /// Guénolé 2020 Table 1.
    RGMIN_FIRE_PRESET_GUENOLE2020 = 1,
}

/// Select the FIRE 2.0 parameter set and restart the integrator.
/// ABI minor 30. Returns 0, or 1 on a null session, an unknown integer
/// or a session that is not `RGMIN_FIRE2`.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_fire_preset(
    solver: *mut rgmin_solver_t,
    preset: i32,
) -> i32 {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_fire_preset: null solver");
        return 1;
    }
    let preset = match preset {
        0 => crate::FirePreset::Default,
        1 => crate::FirePreset::Guenole2020,
        _ => {
            set_last_error("rgmin_solver_set_fire_preset: unknown preset");
            return 1;
        }
    };
    flag(unsafe { (*solver).solver.set_fire_preset(preset) })
}

/// ABC-FIRE on (`on != 0`) or off for a FIRE 2.0 session. ABI minor 30.
/// Returns 0, or 1 on a null session or a session that is not
/// `RGMIN_FIRE2`.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_fire_abc(solver: *mut rgmin_solver_t, on: i32) -> i32 {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_fire_abc: null solver");
        return 1;
    }
    flag(unsafe { (*solver).solver.set_fire_abc(on != 0) })
}

/// FIRE integrator parameters. Clears the velocity and keeps the
/// two-step overshoot cap as it was. On `RGMIN_FIRE_PRESET_GUENOLE2020`
/// the time-step floor becomes `0.02 * dt`; a supplied `dt_max` is kept.
/// On a session that has stepped, parameters that restate the preset and
/// its cap with a shorter `dt` keep the floor of the opening step.
/// ABI minor 82. Returns 0, or 1 on a null session, a session that is
/// not FIRE, or a parameter outside its range: `dt` and `dt_max` finite
/// and positive with `dt <= dt_max`, `n_min` at most `isize::MAX`,
/// `f_inc` above 1, `f_dec` and `f_alpha` in (0, 1), and `alpha` in
/// [0, 1).
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_fire_config(
    solver: *mut rgmin_solver_t,
    dt: f64,
    dt_max: f64,
    n_min: usize,
    f_inc: f64,
    f_dec: f64,
    alpha: f64,
    f_alpha: f64,
) -> i32 {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_fire_config: null solver");
        return 1;
    }
    if !(dt.is_finite() && dt > 0.0 && dt_max.is_finite() && dt_max > 0.0) {
        set_last_error("rgmin_solver_set_fire_config: dt and dt_max must be finite and positive");
        return 1;
    }
    if dt > dt_max {
        set_last_error("rgmin_solver_set_fire_config: dt must not exceed dt_max");
        return 1;
    }
    if !(f_inc.is_finite() && f_inc > 1.0) {
        set_last_error("rgmin_solver_set_fire_config: f_inc must be finite and greater than 1");
        return 1;
    }
    if !(f_dec.is_finite() && f_dec > 0.0 && f_dec < 1.0) {
        set_last_error("rgmin_solver_set_fire_config: f_dec must be finite and in (0, 1)");
        return 1;
    }
    if !(alpha.is_finite() && (0.0..1.0).contains(&alpha)) {
        set_last_error("rgmin_solver_set_fire_config: alpha must be finite and in [0, 1)");
        return 1;
    }
    if !(f_alpha.is_finite() && f_alpha > 0.0 && f_alpha < 1.0) {
        set_last_error("rgmin_solver_set_fire_config: f_alpha must be finite and in (0, 1)");
        return 1;
    }
    let config = crate::FireConfig {
        dt,
        dt_max,
        dt_min: None,
        n_min,
        f_inc,
        f_dec,
        alpha,
        f_alpha,
        cap_two_step_overshoot: unsafe { (*solver).solver.fire_caps_two_step_overshoot() },
    };
    flag(unsafe { (*solver).solver.set_fire_config(config) })
}

/// Opt into capping `dt_max` after one downhill step followed by an uphill one,
/// on a FIRE 2.0 session. Returns 0, or 1 on a null session or a session
/// that is not `RGMIN_FIRE2`.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_fire_cap_two_step_overshoot(
    solver: *mut rgmin_solver_t,
    on: i32,
) -> i32 {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_fire_cap_two_step_overshoot: null solver");
        return 1;
    }
    flag(unsafe { (*solver).solver.set_fire_cap_two_step_overshoot(on != 0) })
}

/// Per-atom cap of the default eOn L-BFGS step.
/// `max_atom > 0` sets that cap. A non-positive value restores
/// [`crate::EON_MAX_MOVE`]. Returns 0, or 1 on a null session or a
/// session that cannot run the capped step. ABI minor 35.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_lbfgs_capped(
    solver: *mut rgmin_solver_t,
    max_atom: f64,
) -> i32 {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_lbfgs_capped: null solver");
        return 1;
    }
    let step = crate::LbfgsStep::Capped {
        max_atom: if max_atom > 0.0 {
            max_atom
        } else {
            crate::EON_MAX_MOVE
        },
    };
    flag(unsafe { (*solver).solver.set_lbfgs_step(step) })
}

/// ASE length control on an L-BFGS session: shorten the two-loop step
/// and keep the pairs. `max_atom > 0` sets the cap. A non-positive
/// value restores [`crate::EON_MAX_MOVE`]. Returns 0, or 1 on a null
/// session or a session that cannot run the scaled step. ABI minor 35.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_lbfgs_scaled(
    solver: *mut rgmin_solver_t,
    max_atom: f64,
) -> i32 {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_lbfgs_scaled: null solver");
        return 1;
    }
    let step = crate::LbfgsStep::Scaled {
        max_atom: if max_atom > 0.0 {
            max_atom
        } else {
            crate::EON_MAX_MOVE
        },
    };
    flag(unsafe { (*solver).solver.set_lbfgs_step(step) })
}

/// Opt into the strong Wolfe line search on an L-BFGS session.
/// The default session does not search a line. Returns 0, or 1 on a
/// null session or a session that is not L-BFGS. ABI minor 34.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_lbfgs_wolfe(solver: *mut rgmin_solver_t) -> i32 {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_lbfgs_wolfe: null solver");
        return 1;
    }
    flag(unsafe { (*solver).solver.set_lbfgs_step(crate::LbfgsStep::Wolfe) })
}

/// Initial inverse-Hessian scale on a BFGS or L-BFGS session.
/// See [`crate::Solver::set_fixed_h0`]. Returns 0, or 1 on a null
/// session, a non-positive or non-finite scale, or another method.
/// ABI minor 69. Unset, the session keeps its previous scale.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_fixed_h0(solver: *mut rgmin_solver_t, h0: f64) -> i32 {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_fixed_h0: null solver");
        return 1;
    }
    flag(unsafe { (*solver).solver.set_fixed_h0(h0) })
}

/// ASE 3.29's line search with step-multiplier bound `stpmax` on a
/// BFGS or L-BFGS session. See [`crate::Solver::set_ase_linesearch`].
/// On L-BFGS this opts into the plain Wolfe step and turns the geometry
/// step off, so a default L-BFGS session can step. A non-positive
/// finite per-atom cap is ASE's `maxstep` and scales each increment,
/// including to zero. Returns 0, or 1 on a null session, a NaN
/// `stpmax`, or another method, leaving the session as it was. A
/// `stpmax` below 1 is accepted and fails each search, as in ASE. ABI
/// minor 69.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_ase_linesearch(
    solver: *mut rgmin_solver_t,
    stpmax: f64,
) -> i32 {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_ase_linesearch: null solver");
        return 1;
    }
    flag(unsafe { (*solver).solver.set_ase_linesearch(stpmax) })
}

/// Burdakov ray-truncation radius for session L-BFGS. A non-positive,
/// NaN or infinite radius turns it off and still returns 0. This is
/// not [`crate::Solver::set_lbfgs_trust`]. ABI minor 45.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_lbfgs_trust(
    solver: *mut rgmin_solver_t,
    radius: f64,
) -> i32 {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_lbfgs_trust: null solver");
        return 1;
    }
    unsafe { (*solver).solver.set_lbfgs_trust_radius(radius) };
    0
}

/// Current Burdakov radius, or 0 when it is off or `solver` is null.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_lbfgs_trust_radius(solver: *const rgmin_solver_t) -> f64 {
    if solver.is_null() {
        return 0.0;
    }
    unsafe { (*solver).solver.lbfgs_trust_radius().unwrap_or(0.0) }
}

/// Per-atom cap (eOn `maxAtomMotionAppliedV`). While the L-BFGS step is
/// the default cap, this replaces that cap. After
/// [`rgmin_solver_set_lbfgs_wolfe`], and without a distance constraint
/// set, this selects the geometry step and ignores
/// [`rgmin_solver_set_accept`]. With a set, L-BFGS keeps its
/// two-loop step under the acceptance mode and the cap scales each trial
/// before it returns to the set.
/// A nominal steepest trial at least 64 times the cap takes one
/// finite-difference curvature probe, clipped to the objective bounds.
/// Ordinary starts use `0.1 I` and a five-value nonmonotone window.
/// An installed geometry preconditioner takes the place of the probe and of
/// `0.1 I`, also in the steepest fallbacks. Newton and dogleg scale a saddle
/// kick to this length. Non-positive or non-finite clears it. A cleared
/// cap is no cap: the default eOn length is not written back. A session
/// that never calls this keeps that default.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_atom_maxmove(solver: *mut rgmin_solver_t, maxmove: f64) {
    unsafe { with_solver(solver, |s| s.set_atom_maxmove(maxmove)) };
}

/// eOn `lbfgs_project_rigid`.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_project_rigid(solver: *mut rgmin_solver_t, enabled: i32) {
    unsafe { with_solver(solver, |s| s.set_project_rigid(enabled != 0)) };
}

/// Al-Baali extra-updates on the newest L-BFGS pair.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_extra_updates(solver: *mut rgmin_solver_t, extra: usize) {
    unsafe { with_solver(solver, |s| s.set_extra_updates(extra)) };
}

/// Li-Fukushima cautious pair filter. `eps <= 0` disables it.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_cautious(
    solver: *mut rgmin_solver_t,
    eps: f64,
    alpha: f64,
) {
    unsafe { with_solver(solver, |s| s.set_cautious(eps, alpha)) };
}

/// HiGHS feasible-set step. Returns 1 when this build has no `highs` feature.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_highs(solver: *mut rgmin_solver_t, enabled: i32) -> i32 {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_highs: null solver");
        return 1;
    }
    #[cfg(feature = "highs")]
    {
        unsafe { (*solver).solver.set_highs(enabled != 0) };
        0
    }
    #[cfg(not(feature = "highs"))]
    {
        let _ = enabled;
        set_last_error("rgmin_solver_set_highs: build has no highs feature");
        1
    }
}

/// Per-coordinate box on `x + p`. A NULL side is unbounded.
/// `n` is the length of each non-NULL side and must match the session
/// dimension. Returns 0, or 1 if this build has no `highs` feature.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
/// `lower` and `upper` are each null or point to `n` readable f64s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_box(
    solver: *mut rgmin_solver_t,
    lower: *const f64,
    upper: *const f64,
    n: usize,
) -> i32 {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_box: null solver");
        return 1;
    }
    #[cfg(feature = "highs")]
    {
        let dim = unsafe { (*solver).solver.dim() };
        if (!lower.is_null() || !upper.is_null()) && n != dim {
            set_last_error("rgmin_solver_set_box: n does not match session dim");
            return 1;
        }
        let lo = if lower.is_null() {
            None
        } else {
            let mut dest = vec![0.0; n];
            dest.copy_from_slice(unsafe { slice::from_raw_parts(lower, n) });
            Some(dest)
        };
        let hi = if upper.is_null() {
            None
        } else {
            let mut dest = vec![0.0; n];
            dest.copy_from_slice(unsafe { slice::from_raw_parts(upper, n) });
            Some(dest)
        };
        let _ = unsafe { (*solver).solver.set_box(lo, hi) };
        0
    }
    #[cfg(not(feature = "highs"))]
    {
        let _ = (lower, upper, n);
        set_last_error("rgmin_solver_set_box: build has no highs feature");
        1
    }
}

/// L_inf trust radius on the HiGHS step. Non-positive clears it.
/// Returns 0, or 1 if this build has no `highs` feature.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_trust(solver: *mut rgmin_solver_t, radius: f64) -> i32 {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_trust: null solver");
        return 1;
    }
    #[cfg(feature = "highs")]
    {
        let _ = unsafe { (*solver).solver.set_trust(radius) };
        0
    }
    #[cfg(not(feature = "highs"))]
    {
        let _ = radius;
        set_last_error("rgmin_solver_set_trust: build has no highs feature");
        1
    }
}

/// Append one sparse equality `a · p = rhs`. `idx` / `coef` have length `nnz`.
/// Returns 0, or 1 if this build has no `highs` feature.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
/// `idx` and `coef` are each null or point to `nnz` readable values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_add_equality(
    solver: *mut rgmin_solver_t,
    idx: *const usize,
    coef: *const f64,
    nnz: usize,
    rhs: f64,
) -> i32 {
    if solver.is_null() {
        set_last_error("rgmin_solver_add_equality: null solver");
        return 1;
    }
    #[cfg(feature = "highs")]
    {
        if nnz == 0 {
            return 0;
        }
        if idx.is_null() || coef.is_null() {
            set_last_error("rgmin_solver_add_equality: null idx or coef");
            return 1;
        }
        let dim = unsafe { (*solver).solver.dim() };
        let i_src = unsafe { slice::from_raw_parts(idx, nnz) };
        let a_src = unsafe { slice::from_raw_parts(coef, nnz) };
        let mut dest = Vec::with_capacity(nnz);
        for k in 0..nnz {
            if i_src[k] >= dim {
                set_last_error("rgmin_solver_add_equality: index out of range");
                return 1;
            }
            dest.push((i_src[k], a_src[k]));
        }
        let _ = unsafe { (*solver).solver.add_equality(dest, rhs) };
        0
    }
    #[cfg(not(feature = "highs"))]
    {
        let _ = (idx, coef, nnz, rhs);
        set_last_error("rgmin_solver_add_equality: build has no highs feature");
        1
    }
}

/// Drop every stored HiGHS equality. Returns 0, or 1 without `highs`.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_clear_equalities(solver: *mut rgmin_solver_t) -> i32 {
    if solver.is_null() {
        set_last_error("rgmin_solver_clear_equalities: null solver");
        return 1;
    }
    #[cfg(feature = "highs")]
    {
        let _ = unsafe { (*solver).solver.clear_equalities() };
        0
    }
    #[cfg(not(feature = "highs"))]
    {
        set_last_error("rgmin_solver_clear_equalities: build has no highs feature");
        1
    }
}

/// HiGHS `solver` token. Unknown integers return 1.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_highs_solver(
    solver: *mut rgmin_solver_t,
    kind: i32,
) -> i32 {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_highs_solver: null solver");
        return 1;
    }
    let Some(tok) = crate::HighsSolverKind::from_ordinal(kind) else {
        set_last_error("rgmin_solver_set_highs_solver: unknown token");
        return 1;
    };
    #[cfg(feature = "highs")]
    {
        let _ = unsafe { (*solver).solver.set_highs_solver(tok) };
        0
    }
    #[cfg(not(feature = "highs"))]
    {
        let _ = tok;
        set_last_error("rgmin_solver_set_highs_solver: build has no highs feature");
        1
    }
}

/// HiGHS `run_crossover`. Unknown integers return 1.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_highs_crossover(
    solver: *mut rgmin_solver_t,
    kind: i32,
) -> i32 {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_highs_crossover: null solver");
        return 1;
    }
    let Some(tok) = crate::HighsCrossover::from_ordinal(kind) else {
        set_last_error("rgmin_solver_set_highs_crossover: unknown token");
        return 1;
    };
    #[cfg(feature = "highs")]
    {
        let _ = unsafe { (*solver).solver.set_highs_crossover(tok) };
        0
    }
    #[cfg(not(feature = "highs"))]
    {
        let _ = tok;
        set_last_error("rgmin_solver_set_highs_crossover: build has no highs feature");
        1
    }
}

/// Seconds one HiGHS solve may run. A finite positive value adds a
/// wall-clock limit to the L-BFGS projection QP and replaces the 1.0 s of
/// the feasible step QP. Zero or a negative value clears it, so the
/// projection QP has no wall-clock limit again and runs on its fixed
/// iteration budget. NaN or an infinite value returns 1 and leaves the
/// limit as it was. Returns 0, or 1 on a null solver or a build without
/// the `highs` feature. A step the constraints must shape that reaches the
/// limit returns `RGMIN_INVALID_PARAMETER`, and [`rgmin_last_error`] names
/// the time limit. A projection QP that uses up its iteration budget fails
/// the same way, and [`rgmin_last_error`] names the iteration limit.
/// ABI minor 72.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_highs_time_limit(
    solver: *mut rgmin_solver_t,
    seconds: f64,
) -> i32 {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_highs_time_limit: null solver");
        return 1;
    }
    #[cfg(feature = "highs")]
    {
        if !seconds.is_finite() {
            set_last_error("rgmin_solver_set_highs_time_limit: seconds is not finite");
            return 1;
        }
        let limit = (seconds > 0.0).then_some(seconds);
        let _ = unsafe { (*solver).solver.set_highs_time_limit(limit) };
        0
    }
    #[cfg(not(feature = "highs"))]
    {
        let _ = seconds;
        set_last_error("rgmin_solver_set_highs_time_limit: build has no highs feature");
        1
    }
}

/// Hessian steps whose HiGHS solve reached its time limit and fell back
/// to the step the session takes without HiGHS. A null solver, a session
/// that takes no Hessian step, and a build without the `highs` feature
/// return zero. ABI minor 72.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_highs_timeouts(solver: *const rgmin_solver_t) -> usize {
    if solver.is_null() {
        return 0;
    }
    unsafe { (*solver).solver.highs_timeouts() }
}

/// HiGHS user callback. NULL `cb` clears it.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
/// A non-null `cb` must stay callable with `user` until it is cleared or
/// the session is freed, from any thread that steps the session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_highs_callback(
    solver: *mut rgmin_solver_t,
    cb: Option<crate::HighsCCallback>,
    user: *mut c_void,
) -> i32 {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_highs_callback: null solver");
        return 1;
    }
    #[cfg(feature = "highs")]
    {
        let callback = cb.map(|function| unsafe { crate::HighsCallback::new(function, user) });
        let _ = unsafe { (*solver).solver.set_highs_callback(callback) };
        0
    }
    #[cfg(not(feature = "highs"))]
    {
        let _ = (cb, user);
        set_last_error("rgmin_solver_set_highs_callback: build has no highs feature");
        1
    }
}

/// Embedded manifold.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum rgmin_manifold_t {
    RGMIN_MANIFOLD_EUCLIDEAN = 0,
    RGMIN_MANIFOLD_SPHERE = 1,
    RGMIN_MANIFOLD_SO3 = 2,
    RGMIN_MANIFOLD_STIEFEL = 3,
    RGMIN_MANIFOLD_SE3 = 4,
    /// Sella Cartesian \(R^{3N}/\mathrm{SE}(3)\). 3N, N >= 2.
    RGMIN_MANIFOLD_RIGID_QUOTIENT = 5,
    /// Mass-weighted Eckart (Sella IRC / Page–McIver). 3N, N >= 2.
    RGMIN_MANIFOLD_MW_RIGID = 6,
    /// Product of unit spheres. Shape from `rgmin_solver_set_oblique`.
    RGMIN_MANIFOLD_OBLIQUE = 11,
    /// Simplex with the Fisher metric. manopt `multinomialfactory` (m = 1).
    RGMIN_MANIFOLD_MULTINOMIAL = 12,
    /// Product of unit circles (S^1)^n. Packed length 2n.
    /// Token defaults to n = 1; use rgmin_solver_set_complex_circle.
    RGMIN_MANIFOLD_COMPLEX_CIRCLE = 13,
    /// Real symmetric n-by-n, row-major n². manopt `symmetricfactory`.
    RGMIN_MANIFOLD_SYMMETRIC = 14,
    /// Real skew-symmetric n-by-n, row-major n², n >= 2.
    /// manopt `skewsymmetricfactory`.
    RGMIN_MANIFOLD_SKEWSYMMETRIC = 15,
    /// Complex Euclidean C^n. Packed interleaved, length 2n.
    /// Token defaults to n = 1; use rgmin_solver_set_euclidean_complex.
    RGMIN_MANIFOLD_EUCLIDEAN_COMPLEX = 16,
    /// Singleton {A} of packed length n. manopt `constantfactory`.
    /// Token defaults to n = 1; use rgmin_solver_set_constant.
    RGMIN_MANIFOLD_CONSTANT = 17,
    /// Doubly-stochastic n-by-n, packed n². Token defaults to n = 2;
    /// use rgmin_solver_set_multinomial_ds.
    RGMIN_MANIFOLD_MULTINOMIAL_DS = 18,
    /// Symmetric doubly-stochastic n-by-n. Token defaults to n = 2;
    /// use rgmin_solver_set_multinomial_sym.
    RGMIN_MANIFOLD_MULTINOMIAL_SYM = 19,
    /// Complex unit sphere C^n, packed 2n. Token defaults to n = 1;
    /// use rgmin_solver_set_sphere_complex.
    RGMIN_MANIFOLD_SPHERE_COMPLEX = 20,
    /// Positive orthant of packed length n. manopt `positivefactory`.
    /// Token defaults to n = 1; use rgmin_solver_set_positive.
    RGMIN_MANIFOLD_POSITIVE = 21,
    /// Symmetric positive definite matrices. Released 0.5.2 token 7.
    RGMIN_MANIFOLD_SPD = 7,
    /// Real Grassmann. Released 0.5.2 token 8.
    RGMIN_MANIFOLD_GRASSMANN = 8,
    /// Hyperboloid. Released 0.5.2 token 9.
    RGMIN_MANIFOLD_HYPERBOLIC = 9,
    /// Poincare ball. Released 0.5.2 token 10.
    RGMIN_MANIFOLD_POINCARE = 10,
    /// Centered m-by-n matrices, packed m*n. Token defaults to
    /// 2-by-2 centered columns; use rgmin_solver_set_centered_matrix.
    RGMIN_MANIFOLD_CENTERED_MATRIX = 22,
    /// Complex unitary matrices. Released 0.5.2 token 23.
    RGMIN_MANIFOLD_UNITARY = 23,
}

fn kind_from_token(manifold: rgmin_manifold_t) -> ManifoldKind {
    match manifold {
        rgmin_manifold_t::RGMIN_MANIFOLD_SPHERE => ManifoldKind::Sphere,
        rgmin_manifold_t::RGMIN_MANIFOLD_SO3 => ManifoldKind::So3,
        rgmin_manifold_t::RGMIN_MANIFOLD_STIEFEL => ManifoldKind::Stiefel,
        rgmin_manifold_t::RGMIN_MANIFOLD_SE3 => ManifoldKind::Se3,
        rgmin_manifold_t::RGMIN_MANIFOLD_RIGID_QUOTIENT => ManifoldKind::RigidQuotient,
        rgmin_manifold_t::RGMIN_MANIFOLD_MW_RIGID => ManifoldKind::MwRigid,
        rgmin_manifold_t::RGMIN_MANIFOLD_SPD => ManifoldKind::Spd,
        rgmin_manifold_t::RGMIN_MANIFOLD_GRASSMANN => ManifoldKind::Grassmann,
        rgmin_manifold_t::RGMIN_MANIFOLD_HYPERBOLIC => ManifoldKind::Hyperbolic,
        rgmin_manifold_t::RGMIN_MANIFOLD_POINCARE => ManifoldKind::PoincareBall,
        rgmin_manifold_t::RGMIN_MANIFOLD_UNITARY => ManifoldKind::Unitary { n: 1 },
        rgmin_manifold_t::RGMIN_MANIFOLD_OBLIQUE => ManifoldKind::Oblique { n: 0, m: 0 },
        rgmin_manifold_t::RGMIN_MANIFOLD_MULTINOMIAL => ManifoldKind::Multinomial,
        rgmin_manifold_t::RGMIN_MANIFOLD_COMPLEX_CIRCLE => ManifoldKind::ComplexCircle { n: 1 },
        rgmin_manifold_t::RGMIN_MANIFOLD_SYMMETRIC => ManifoldKind::Symmetric,
        rgmin_manifold_t::RGMIN_MANIFOLD_SKEWSYMMETRIC => ManifoldKind::SkewSymmetric,
        rgmin_manifold_t::RGMIN_MANIFOLD_EUCLIDEAN_COMPLEX => {
            ManifoldKind::EuclideanComplex { n: 1 }
        }
        rgmin_manifold_t::RGMIN_MANIFOLD_CONSTANT => ManifoldKind::Constant { n: 1 },
        rgmin_manifold_t::RGMIN_MANIFOLD_MULTINOMIAL_DS => {
            ManifoldKind::MultinomialDoublyStochastic { n: 2 }
        }
        rgmin_manifold_t::RGMIN_MANIFOLD_MULTINOMIAL_SYM => {
            ManifoldKind::MultinomialSymmetric { n: 2 }
        }
        rgmin_manifold_t::RGMIN_MANIFOLD_SPHERE_COMPLEX => ManifoldKind::SphereComplex { n: 1 },
        rgmin_manifold_t::RGMIN_MANIFOLD_POSITIVE => ManifoldKind::Positive { n: 1 },
        rgmin_manifold_t::RGMIN_MANIFOLD_CENTERED_MATRIX => ManifoldKind::CenteredMatrix {
            m: 2,
            n: 2,
            rows: false,
        },
        rgmin_manifold_t::RGMIN_MANIFOLD_EUCLIDEAN => ManifoldKind::Euclidean,
    }
}

/// Select the session manifold by token.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_manifold(
    solver: *mut rgmin_solver_t,
    manifold: rgmin_manifold_t,
) {
    if solver.is_null() {
        return;
    }
    let kind = kind_from_token(manifold);
    unsafe { (*solver).solver.set_manifold(kind) };
}

/// Oblique \(\mathrm{OB}(n,m)\): product of `m` unit spheres in `R^n`.
/// Packed column-major, length `n*m`. Not a 3N cluster.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_oblique(solver: *mut rgmin_solver_t, n: usize, m: usize) {
    unsafe { with_solver(solver, |s| s.set_oblique(n, m)) };
}

/// Stiefel \(\mathrm{St}(n,p)\). `p = 1` is the sphere packing.
/// `p > 1` is packed column-major, length `n*p`.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_stiefel(solver: *mut rgmin_solver_t, n: usize, p: usize) {
    unsafe { with_solver(solver, |s| s.set_stiefel(n, p)) };
}

/// `n` unit-modulus complex numbers. Packed interleaved, length `2 n`.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_complex_circle(solver: *mut rgmin_solver_t, n: usize) {
    unsafe { with_solver(solver, |s| s.set_complex_circle(n)) };
}

/// Complex Euclidean \(\mathbb{C}^n\). Packed interleaved, length `2 n`.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_euclidean_complex(solver: *mut rgmin_solver_t, n: usize) {
    unsafe { with_solver(solver, |s| s.set_euclidean_complex(n)) };
}

/// Singleton of packed length `n`. manopt `constantfactory`.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_constant(solver: *mut rgmin_solver_t, n: usize) {
    unsafe { with_solver(solver, |s| s.set_constant(n)) };
}

/// Doubly-stochastic n-by-n, packed `n^2`. manopt
/// `multinomialdoublystochasticfactory`. Token 18 defaults to n = 2.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_multinomial_ds(solver: *mut rgmin_solver_t, n: usize) {
    unsafe { with_solver(solver, |s| s.set_multinomial_ds(n)) };
}

/// Symmetric doubly-stochastic n-by-n, packed `n^2`. manopt
/// `multinomialsymmetricfactory`. Token 19 defaults to n = 2.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_multinomial_sym(solver: *mut rgmin_solver_t, n: usize) {
    unsafe { with_solver(solver, |s| s.set_multinomial_sym(n)) };
}

/// Complex unit sphere in \(\mathbb{C}^n\). Packed interleaved, length `2 n`.
/// manopt `spherecomplexfactory`. Token 20 defaults to n = 1.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_sphere_complex(solver: *mut rgmin_solver_t, n: usize) {
    unsafe { with_solver(solver, |s| s.set_sphere_complex(n)) };
}

/// Positive orthant of packed length `n`. manopt `positivefactory`.
/// Token 21 defaults to n = 1.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_positive(solver: *mut rgmin_solver_t, n: usize) {
    unsafe { with_solver(solver, |s| s.set_positive(n)) };
}

/// Centered `m x n` matrices, packed row-major `m n`.
/// manopt `centeredmatrixfactory`. Token 22 defaults to 2-by-2
/// centered columns. `center_rows != 0` centers rows (`1^T X = 0`).
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_centered_matrix(
    solver: *mut rgmin_solver_t,
    m: usize,
    n: usize,
    center_rows: i32,
) {
    unsafe { with_solver(solver, |s| s.set_centered_matrix(m, n, center_rows != 0)) };
}

/// Cartesian power: `count` unit-weight copies of the shape-free
/// manifold `factor`, a [`rgmin_manifold_t`] integer, each of packed
/// length `block`. manopt `powermanifold`. MW_RIGID copies read
/// [`rgmin_solver_set_masses`] as one molecule reused on every copy or
/// as every copy's masses in order. Returns 0, or 1 on a null session, a
/// token whose shape needs its own setter, or a block the factor cannot
/// hold; the manifold is then unchanged. ABI minor 44.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_power(
    solver: *mut rgmin_solver_t,
    factor: i32,
    block: usize,
    count: usize,
) -> i32 {
    use rgmin_manifold_t as T;
    if solver.is_null() {
        set_last_error("rgmin_solver_set_power: null solver");
        return 1;
    }
    let shape_free = [
        (T::RGMIN_MANIFOLD_EUCLIDEAN, ManifoldKind::Euclidean),
        (T::RGMIN_MANIFOLD_SPHERE, ManifoldKind::Sphere),
        (T::RGMIN_MANIFOLD_SO3, ManifoldKind::So3),
        (T::RGMIN_MANIFOLD_STIEFEL, ManifoldKind::Stiefel),
        (T::RGMIN_MANIFOLD_SE3, ManifoldKind::Se3),
        (
            T::RGMIN_MANIFOLD_RIGID_QUOTIENT,
            ManifoldKind::RigidQuotient,
        ),
        (T::RGMIN_MANIFOLD_MW_RIGID, ManifoldKind::MwRigid),
        (T::RGMIN_MANIFOLD_MULTINOMIAL, ManifoldKind::Multinomial),
        (T::RGMIN_MANIFOLD_SYMMETRIC, ManifoldKind::Symmetric),
        (T::RGMIN_MANIFOLD_SKEWSYMMETRIC, ManifoldKind::SkewSymmetric),
    ];
    let Some((_, kind)) = shape_free
        .into_iter()
        .find(|(token, _)| *token as i32 == factor)
    else {
        set_last_error("rgmin_solver_set_power: the factor token needs a shape");
        return 1;
    };
    if unsafe { (*solver).solver.set_power(kind, block, count) } {
        0
    } else {
        set_last_error("rgmin_solver_set_power: the block does not fit the factor");
        1
    }
}

/// Per-atom masses for `RGMIN_MANIFOLD_MW_RIGID`. `n_atoms == 0` or a
/// null pointer clears them (unit mass). A table that is not one mass
/// per atom returns [`rgmin_status_t::RGMIN_INVALID_PARAMETER`] and
/// leaves the stored table unchanged.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
/// `masses` is null or points to `n_atoms` readable f64s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_masses(
    solver: *mut rgmin_solver_t,
    masses: *const f64,
    n_atoms: usize,
) -> rgmin_status_t {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_masses: null solver");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let table = if masses.is_null() || n_atoms == 0 {
        Array1::zeros(0)
    } else {
        let slice = unsafe { slice::from_raw_parts(masses, n_atoms) };
        Array1::from(slice.to_vec())
    };
    match unsafe { (*solver).solver.set_masses(table) } {
        Ok(()) => rgmin_status_t::RGMIN_SUCCESS,
        Err(err) => {
            set_last_error(&err.to_string());
            rgmin_status_t::RGMIN_INVALID_PARAMETER
        }
    }
}

/// Periodic cell. Nonzero: Sella `proj_rot = false`, quotient is \(R^{3N}/T(3)\).
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_periodic(solver: *mut rgmin_solver_t, enabled: i32) {
    unsafe { with_solver(solver, |s| s.set_periodic(enabled != 0)) };
}

/// Why a distance constraint set was refused or could not be met.
/// Integers follow the variants of [`ConstraintError`].
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum rgmin_constraint_error_t {
    /// The last error on this thread was not a constraint error.
    RGMIN_CONSTRAINT_NONE = 0,
    /// [`ConstraintError::Malformed`].
    RGMIN_CONSTRAINT_MALFORMED = 1,
    /// [`ConstraintError::OutOfRange`].
    RGMIN_CONSTRAINT_OUT_OF_RANGE = 2,
    /// [`ConstraintError::Mass`].
    RGMIN_CONSTRAINT_MASS = 3,
    /// [`ConstraintError::Unsupported`].
    RGMIN_CONSTRAINT_UNSUPPORTED = 4,
    /// [`ConstraintError::NotConverged`].
    RGMIN_CONSTRAINT_NOT_CONVERGED = 5,
    /// [`ConstraintError::Reversed`].
    RGMIN_CONSTRAINT_REVERSED = 6,
    /// [`ConstraintError::Dependent`].
    RGMIN_CONSTRAINT_DEPENDENT = 7,
    /// [`ConstraintError::LincsUnsafe`].
    RGMIN_CONSTRAINT_LINCS_UNSAFE = 8,
    /// [`ConstraintError::SettleDegenerate`].
    RGMIN_CONSTRAINT_SETTLE_DEGENERATE = 9,
    /// [`ConstraintError::Bound`].
    RGMIN_CONSTRAINT_BOUND = 10,
    /// [`ConstraintError::NonFinite`].
    RGMIN_CONSTRAINT_NON_FINITE = 11,
}

fn constraint_kind(e: &ConstraintError) -> rgmin_constraint_error_t {
    use rgmin_constraint_error_t::*;
    match e {
        ConstraintError::Malformed { .. } => RGMIN_CONSTRAINT_MALFORMED,
        ConstraintError::OutOfRange { .. } => RGMIN_CONSTRAINT_OUT_OF_RANGE,
        ConstraintError::Mass { .. } => RGMIN_CONSTRAINT_MASS,
        ConstraintError::Unsupported { .. } => RGMIN_CONSTRAINT_UNSUPPORTED,
        ConstraintError::NotConverged { .. } => RGMIN_CONSTRAINT_NOT_CONVERGED,
        ConstraintError::Reversed { .. } => RGMIN_CONSTRAINT_REVERSED,
        ConstraintError::Dependent { .. } => RGMIN_CONSTRAINT_DEPENDENT,
        ConstraintError::LincsUnsafe { .. } => RGMIN_CONSTRAINT_LINCS_UNSAFE,
        ConstraintError::SettleDegenerate { .. } => RGMIN_CONSTRAINT_SETTLE_DEGENERATE,
        ConstraintError::Bound { .. } => RGMIN_CONSTRAINT_BOUND,
        ConstraintError::NonFinite => RGMIN_CONSTRAINT_NON_FINITE,
    }
}

/// Kind of the last error on this thread when it was a constraint
/// error, else `RGMIN_CONSTRAINT_NONE`. ABI minor 31.
#[unsafe(no_mangle)]
pub extern "C" fn rgmin_last_constraint_error() -> rgmin_constraint_error_t {
    LAST_CONSTRAINT.with(Cell::get)
}

/// Solver for the blocks SETTLE does not take. Integers match
/// [`ConstraintSolver`].
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum rgmin_constraint_solver_t {
    /// LINCS where its expansion converges at least as fast per pass as
    /// the Gauss-Seidel bound of SHAKE, SHAKE elsewhere.
    RGMIN_CONSTRAINT_SOLVER_AUTO = 0,
    /// Gauss-Seidel SHAKE on every block.
    RGMIN_CONSTRAINT_SOLVER_SHAKE = 1,
    /// LINCS on every block.
    RGMIN_CONSTRAINT_SOLVER_LINCS = 2,
}

/// Opaque distance constraint set. A session copies it.
pub struct rgmin_constraints_t {
    set: DistanceConstraints,
}

/// `(pair_i[k], pair_j[k])` for `k < npair`, null when a side is null
/// or an index does not fit.
unsafe fn read_pairs(
    pair_i: *const u32,
    pair_j: *const u32,
    npair: usize,
) -> Option<Vec<(usize, usize)>> {
    if npair == 0 {
        return Some(Vec::new());
    }
    if pair_i.is_null() || pair_j.is_null() {
        return None;
    }
    let (i, j) = unsafe {
        (
            slice::from_raw_parts(pair_i, npair),
            slice::from_raw_parts(pair_j, npair),
        )
    };
    let pairs = i
        .iter()
        .zip(j)
        .map(|(&a, &b)| Some((usize::try_from(a).ok()?, usize::try_from(b).ok()?)));
    pairs.collect()
}

fn boxed_constraints(made: crate::Result<DistanceConstraints>) -> *mut rgmin_constraints_t {
    match made {
        Ok(set) => Box::into_raw(Box::new(rgmin_constraints_t { set })),
        Err(e) => {
            status_from_error(&e);
            std::ptr::null_mut()
        }
    }
}

/// Fix `|x_i - x_j| = length[k]` for each pair `k`, with unit masses,
/// the automatic solver, SETTLE on rigid triangles and the rounding
/// floor as tolerance. Null on bad arguments, with
/// [`rgmin_last_error`] and [`rgmin_last_constraint_error`] set.
/// ABI minor 31.
///
/// # Safety
/// Each non-null pointer is valid for `npair` reads.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_constraints_create(
    pair_i: *const u32,
    pair_j: *const u32,
    lengths: *const f64,
    npair: usize,
) -> *mut rgmin_constraints_t {
    let Some(pairs) = (unsafe { read_pairs(pair_i, pair_j, npair) }) else {
        set_last_error("rgmin_constraints_create: null pair array");
        return std::ptr::null_mut();
    };
    if lengths.is_null() && npair > 0 {
        set_last_error("rgmin_constraints_create: null lengths");
        return std::ptr::null_mut();
    }
    let lengths = if npair == 0 {
        Vec::new()
    } else {
        unsafe { slice::from_raw_parts(lengths, npair) }.to_vec()
    };
    boxed_constraints(DistanceConstraints::new(pairs, lengths))
}

/// Fix each pair at its distance in `x`, packed `3 N` of length `n`.
/// Null on bad arguments. ABI minor 31.
///
/// # Safety
/// The pair arrays are valid for `npair` reads and `x` for `n`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_constraints_create_at(
    pair_i: *const u32,
    pair_j: *const u32,
    npair: usize,
    x: *const f64,
    n: usize,
) -> *mut rgmin_constraints_t {
    let Some(pairs) = (unsafe { read_pairs(pair_i, pair_j, npair) }) else {
        set_last_error("rgmin_constraints_create_at: null pair array");
        return std::ptr::null_mut();
    };
    if x.is_null() {
        set_last_error("rgmin_constraints_create_at: null x");
        return std::ptr::null_mut();
    }
    let x = unsafe { slice::from_raw_parts(x, n) };
    boxed_constraints(DistanceConstraints::at(pairs, ArrayView1::from(x)))
}

/// Release a set from [`rgmin_constraints_create`] or
/// [`rgmin_constraints_create_at`]. Null is a no-op.
///
/// # Safety
/// `set` is null or a live set from this ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_constraints_free(set: *mut rgmin_constraints_t) {
    if !set.is_null() {
        drop(unsafe { Box::from_raw(set) });
    }
}

/// Apply `change` to the set behind `set`, or report a null handle.
unsafe fn update_constraints(
    set: *mut rgmin_constraints_t,
    what: &str,
    change: impl FnOnce(DistanceConstraints) -> crate::Result<DistanceConstraints>,
) -> rgmin_status_t {
    if set.is_null() {
        set_last_error(&format!("{what}: null set"));
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let handle = unsafe { &mut *set };
    match change(handle.set.clone()) {
        Ok(next) => {
            handle.set = next;
            rgmin_status_t::RGMIN_SUCCESS
        }
        Err(e) => status_from_error(&e),
    }
}

/// One mass per atom of the coordinates the set is used with; the
/// corrections and projections then use the metric `M^-1`. ABI minor 31.
///
/// # Safety
/// `set` is null or live, and `masses` is null or valid for `n_atoms`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_constraints_set_masses(
    set: *mut rgmin_constraints_t,
    masses: *const f64,
    n_atoms: usize,
) -> rgmin_status_t {
    if masses.is_null() {
        set_last_error("rgmin_constraints_set_masses: null masses");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let masses = unsafe { slice::from_raw_parts(masses, n_atoms) }.to_vec();
    unsafe {
        update_constraints(set, "rgmin_constraints_set_masses", |c| {
            c.with_masses(masses)
        })
    }
}

/// Solver for the blocks SETTLE does not take. An unknown integer is
/// `RGMIN_INVALID_PARAMETER`. ABI minor 31.
///
/// # Safety
/// `set` is null or a live set from this ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_constraints_set_solver(
    set: *mut rgmin_constraints_t,
    solver: i32,
) -> rgmin_status_t {
    let solver = match solver {
        0 => ConstraintSolver::Auto,
        1 => ConstraintSolver::Shake,
        2 => ConstraintSolver::Lincs,
        _ => {
            set_last_error("rgmin_constraints_set_solver: unknown solver");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
    };
    unsafe {
        update_constraints(set, "rgmin_constraints_set_solver", |c| {
            Ok(c.with_solver(solver))
        })
    }
}

/// SETTLE on rigid triangles when `on` is nonzero (the default), else
/// the solver takes them. ABI minor 31.
///
/// # Safety
/// `set` is null or a live set from this ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_constraints_set_settle(
    set: *mut rgmin_constraints_t,
    on: i32,
) -> rgmin_status_t {
    unsafe {
        update_constraints(set, "rgmin_constraints_set_settle", |c| {
            Ok(c.with_settle(on != 0))
        })
    }
}

/// Relative tolerance on `|d^2 - r^2| / (2 d^2)`, the GROMACS
/// `shake-tol` measure. Zero asks for the rounding floor of each
/// constraint, and a smaller tolerance is raised to it. ABI minor 31.
///
/// # Safety
/// `set` is null or a live set from this ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_constraints_set_tolerance(
    set: *mut rgmin_constraints_t,
    tolerance: f64,
) -> rgmin_status_t {
    unsafe {
        update_constraints(set, "rgmin_constraints_set_tolerance", |c| {
            c.with_tolerance(tolerance)
        })
    }
}

/// Fix the LINCS expansion order (GROMACS `lincs-order`). Zero derives
/// it per block from the coupling and the tolerance. ABI minor 31.
///
/// # Safety
/// `set` is null or a live set from this ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_constraints_set_lincs_order(
    set: *mut rgmin_constraints_t,
    order: usize,
) -> rgmin_status_t {
    let order = (order > 0).then_some(order);
    unsafe {
        update_constraints(set, "rgmin_constraints_set_lincs_order", |c| {
            Ok(c.with_lincs_order(order))
        })
    }
}

/// Largest ratio of a relative residual to its tolerance at `x`: at
/// most one when every constraint is met. NaN on a null argument, a
/// length the set does not fit, or a non-finite residual. ABI minor 31.
///
/// # Safety
/// `set` is null or live, and `x` is null or valid for `n` reads.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_constraints_excess(
    set: *const rgmin_constraints_t,
    x: *const f64,
    n: usize,
) -> f64 {
    if set.is_null() || x.is_null() {
        return f64::NAN;
    }
    let set = unsafe { &(*set).set };
    if set.fits(n).is_err() {
        return f64::NAN;
    }
    set.excess(ArrayView1::from(unsafe { slice::from_raw_parts(x, n) }))
}

/// Return `x` to the set by corrections along the bonds of `anchor`,
/// the point `x` was stepped from. Both have length `n`. On an error
/// `x` is unchanged. ABI minor 31.
///
/// # Safety
/// `set` is null or live; `anchor` and `x` are null or valid for `n`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_constraints_constrain(
    set: *const rgmin_constraints_t,
    anchor: *const f64,
    x: *mut f64,
    n: usize,
) -> rgmin_status_t {
    if set.is_null() || anchor.is_null() || x.is_null() {
        set_last_error("rgmin_constraints_constrain: null argument");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let set = unsafe { &(*set).set };
    let anchor = ArrayView1::from(unsafe { slice::from_raw_parts(anchor, n) });
    let out = unsafe { slice::from_raw_parts_mut(x, n) };
    let mut moved = Array1::from(out.to_vec());
    match set.constrain(anchor, &mut moved) {
        Ok(_) => {
            copy_array1_to_slice(&moved, out);
            rgmin_status_t::RGMIN_SUCCESS
        }
        Err(e) => status_from_error(&e),
    }
}

/// Copy `set` into the session. Every later step keeps each constraint
/// to its tolerance; a setting the set cannot run with is
/// `RGMIN_CONSTRAINT_ERROR` here or at the next step. ABI minor 31.
///
/// # Safety
/// `solver` and `set` are null or live handles from this ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_distance_constraints(
    solver: *mut rgmin_solver_t,
    set: *const rgmin_constraints_t,
) -> rgmin_status_t {
    if solver.is_null() || set.is_null() {
        set_last_error("rgmin_solver_set_distance_constraints: null argument");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let set = unsafe { (*set).set.clone() };
    match unsafe { (*solver).solver.set_distance_constraints(set) } {
        Ok(()) => rgmin_status_t::RGMIN_SUCCESS,
        Err(e) => status_from_error(&e),
    }
}

/// Drop the session's constraint set and its method memory. Null and a
/// session without a set are no-ops. ABI minor 31.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_clear_distance_constraints(solver: *mut rgmin_solver_t) {
    if !solver.is_null() {
        unsafe { (*solver).solver.clear_distance_constraints() };
    }
}

/// Keep points on the level set `value(x) = target`.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_level_set(
    solver: *mut rgmin_solver_t,
    target: f64,
) -> rgmin_status_t {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_level_set: null solver");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    match unsafe {
        (*solver)
            .solver
            .set_level_set(crate::LevelSetConstraint::new(target))
    } {
        Ok(()) => rgmin_status_t::RGMIN_SUCCESS,
        Err(err) => status_from_error(&err),
    }
}

/// Drop the session's level-set constraint.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_clear_level_set(solver: *mut rgmin_solver_t) {
    if !solver.is_null() {
        unsafe { (*solver).solver.clear_level_set() };
    }
}

/// Stop when the relative energy change between accepted steps falls
/// below `etol`, the LAMMPS `minimize etol` test. `etol` of zero is the
/// strictest setting and never fires on a run that still moves. A
/// negative or non-finite `etol` returns `RGMIN_INVALID_PARAMETER` and
/// leaves the session as it was. Particle swarm has no energy sequence
/// and returns `RGMIN_INVALID_PARAMETER` as well. The reason is in
/// [`rgmin_last_error`]. ABI minor 50.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_etol(
    solver: *mut rgmin_solver_t,
    etol: f64,
) -> rgmin_status_t {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_etol: null solver");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    match unsafe { (*solver).solver.set_etol(Some(etol)) } {
        Ok(()) => rgmin_status_t::RGMIN_SUCCESS,
        Err(err) => status_from_error(&err),
    }
}

/// Turn the energy-change stop off.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_clear_etol(solver: *mut rgmin_solver_t) {
    if !solver.is_null() {
        let _ = unsafe { (*solver).solver.set_etol(None) };
    }
}

/// Stop once the session has made `max_evals` objective evaluations, the
/// LAMMPS `minimize maxeval` test. The count includes line-search trials
/// and is checked after each outer step, so the step that crosses it
/// finishes. Zero returns `RGMIN_INVALID_PARAMETER` and leaves the session
/// as it was. ABI minor 50.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_max_evals(
    solver: *mut rgmin_solver_t,
    max_evals: usize,
) -> rgmin_status_t {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_max_evals: null solver");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    match unsafe { (*solver).solver.set_max_evals(Some(max_evals)) } {
        Ok(()) => rgmin_status_t::RGMIN_SUCCESS,
        Err(err) => status_from_error(&err),
    }
}

/// Turn the evaluation budget off.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_clear_max_evals(solver: *mut rgmin_solver_t) {
    if !solver.is_null() {
        let _ = unsafe { (*solver).solver.set_max_evals(None) };
    }
}

/// Objective evaluations the session's steps have made, the count
/// `rgmin_solver_set_max_evals` compares. A null solver returns zero.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_evals(solver: *const rgmin_solver_t) -> usize {
    if solver.is_null() {
        return 0;
    }
    unsafe { (*solver).solver.evals() }
}

/// One outer iteration. `x` is in/out. Callbacks live for this call only.
/// FIRE, FIRE 2.0 and quick-min return `RGMIN_INTERNAL_ERROR` when the
/// trial leaves the wide box an unbounded objective uses. The last error
/// text is that of [`Error::StepCrossesBox`], and `x` stays at the last
/// accepted point. A tighter objective box still clips, and a coordinate
/// box set on the session still clips.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
/// `eval` and `grad` must be callable with `user` for the duration of this call.
/// `x` is null or a writable rank-1 f64 tensor, and `out` is null or
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_step(
    solver: *mut rgmin_solver_t,
    eval: Option<rgmin_eval_fn>,
    grad: Option<rgmin_grad_fn>,
    user: *mut c_void,
    x: *mut DLManagedTensorVersioned,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if solver.is_null() {
            set_last_error("rgmin_solver_step: null solver");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let eval = match eval {
            Some(f) => f,
            None => {
                set_last_error("rgmin_solver_step: eval is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        let grad = match grad {
            Some(f) => f,
            None => {
                set_last_error("rgmin_solver_step: grad is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        if out.is_null() {
            set_last_error("rgmin_solver_step: out is NULL");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let init = match cpu_f64_slice_mut(x, "x") {
            Ok(s) => s.to_vec(),
            Err(st) => return st,
        };
        let n = init.len();
        let obj = c_oracle(eval, grad, user, n);
        let mut pos = Array1::from(init);
        match unsafe { (*solver).solver.step(&obj, &mut pos) } {
            Ok(rep) => write_report(solver, x, out, rep),
            Err(e) => status_from_error(&e),
        }
    })) {
        Ok(s) => s,
        Err(_) => {
            set_last_error("rgmin_solver_step: panic");
            rgmin_status_t::RGMIN_INTERNAL_ERROR
        }
    }
}

/// One Newton / RFO iteration. `hess` writes a length-`n*n` row-major Hessian.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
/// `eval`, `grad` and `hess` must be callable with `user` for the duration of this call.
/// `x` is null or a writable rank-1 f64 tensor, and `out` is null or
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_step_hess(
    solver: *mut rgmin_solver_t,
    eval: Option<rgmin_eval_fn>,
    grad: Option<rgmin_grad_fn>,
    hess: Option<rgmin_hess_fn>,
    user: *mut c_void,
    x: *mut DLManagedTensorVersioned,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if solver.is_null() {
            set_last_error("rgmin_solver_step_hess: null solver");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let eval = match eval {
            Some(f) => f,
            None => {
                set_last_error("rgmin_solver_step_hess: eval is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        let grad = match grad {
            Some(f) => f,
            None => {
                set_last_error("rgmin_solver_step_hess: grad is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        let hess = match hess {
            Some(f) => f,
            None => {
                set_last_error("rgmin_solver_step_hess: hess is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        if out.is_null() {
            set_last_error("rgmin_solver_step_hess: out is NULL");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let init = match cpu_f64_slice_mut(x, "x") {
            Ok(s) => s.to_vec(),
            Err(st) => return st,
        };
        let n = init.len();
        let obj = c_oracle_hess(eval, grad, hess, user, n);
        let mut pos = Array1::from(init);
        match unsafe { (*solver).solver.step_hess(&obj, &mut pos) } {
            Ok(rep) => write_report(solver, x, out, rep),
            Err(e) => status_from_error(&e),
        }
    })) {
        Ok(s) => s,
        Err(_) => {
            set_last_error("rgmin_solver_step_hess: panic");
            rgmin_status_t::RGMIN_INTERNAL_ERROR
        }
    }
}

/// One Steihaug-Toint iteration. `hvp` writes `H(x) v` and is not asked
/// for a dense matrix. Legal on `RGMIN_NEWTON_CG` and `RGMIN_NEWTON_PCG`.
///
/// # Safety
/// Callbacks live for this call only. `x` is a writable rank-1 CPU f64 tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_step_hvp(
    solver: *mut rgmin_solver_t,
    eval: Option<rgmin_eval_fn>,
    grad: Option<rgmin_grad_fn>,
    hvp: Option<rgmin_hvp_fn>,
    user: *mut c_void,
    x: *mut DLManagedTensorVersioned,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if solver.is_null() {
            set_last_error("rgmin_solver_step_hvp: null solver");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let eval = match eval {
            Some(f) => f,
            None => {
                set_last_error("rgmin_solver_step_hvp: eval is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        let grad = match grad {
            Some(f) => f,
            None => {
                set_last_error("rgmin_solver_step_hvp: grad is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        let hvp = match hvp {
            Some(f) => f,
            None => {
                set_last_error("rgmin_solver_step_hvp: hvp is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        if out.is_null() {
            set_last_error("rgmin_solver_step_hvp: out is NULL");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let init = match cpu_f64_slice_mut(x, "x") {
            Ok(s) => s.to_vec(),
            Err(st) => return st,
        };
        let n = init.len();
        let obj = c_oracle_hvp(eval, grad, hvp, user, n);
        let mut pos = Array1::from(init);
        match unsafe { (*solver).solver.step_hvp(&obj, &mut pos) } {
            Ok(rep) => write_report(solver, x, out, rep),
            Err(e) => status_from_error(&e),
        }
    })) {
        Ok(s) => s,
        Err(_) => {
            set_last_error("rgmin_solver_step_hvp: panic");
            rgmin_status_t::RGMIN_INTERNAL_ERROR
        }
    }
}

/// One outer iteration with a fused `(f, g)` callback.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
/// `evalgrad` must be callable with `user` for the duration of this call.
/// `x` is null or a writable rank-1 f64 tensor, and `out` is null or
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_step_fg(
    solver: *mut rgmin_solver_t,
    evalgrad: Option<rgmin_evalgrad_fn>,
    user: *mut c_void,
    x: *mut DLManagedTensorVersioned,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if solver.is_null() {
            set_last_error("rgmin_solver_step_fg: null solver");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let evalgrad = match evalgrad {
            Some(f) => f,
            None => {
                set_last_error("rgmin_solver_step_fg: evalgrad is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        if out.is_null() {
            set_last_error("rgmin_solver_step_fg: out is NULL");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let init = match cpu_f64_slice_mut(x, "x") {
            Ok(s) => s.to_vec(),
            Err(st) => return st,
        };
        let n = init.len();
        let obj = c_oracle_fg(evalgrad, user, n);
        let mut pos = Array1::from(init);
        match unsafe { (*solver).solver.step(&obj, &mut pos) } {
            Ok(rep) => write_report(solver, x, out, rep),
            Err(e) => status_from_error(&e),
        }
    })) {
        Ok(s) => s,
        Err(_) => {
            set_last_error("rgmin_solver_step_fg: panic");
            rgmin_status_t::RGMIN_INTERNAL_ERROR
        }
    }
}

/// Record `s`, `y` from the caller's previous outer. No evaluation.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
/// `s` and `y` are each null or point to `n` readable f64s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_push_pair(
    solver: *mut rgmin_solver_t,
    s: *const f64,
    y: *const f64,
    n: usize,
) -> i32 {
    if solver.is_null() || s.is_null() || y.is_null() {
        set_last_error("rgmin_solver_push_pair: null argument");
        return 1;
    }
    let dim = unsafe { (*solver).solver.dim() };
    if n != dim {
        set_last_error("rgmin_solver_push_pair: n does not match session dim");
        return 1;
    }
    let sv = unsafe { std::slice::from_raw_parts(s, n) };
    let yv = unsafe { std::slice::from_raw_parts(y, n) };
    let ok = unsafe {
        (*solver)
            .solver
            .push_pair(ndarray::ArrayView1::from(sv), ndarray::ArrayView1::from(yv))
    };
    if !ok {
        set_last_error("rgmin_solver_push_pair: the session is not L-BFGS, or it refused the pair");
    }
    i32::from(!ok)
}

/// Packed length of `x`. A null session returns zero.
///
/// # Safety
/// A non-null `solver` must be a live session from `rgmin_solver_create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_dim(solver: *const rgmin_solver_t) -> usize {
    if solver.is_null() {
        return 0;
    }
    unsafe { (*solver).solver.dim() }
}

/// Outer steps completed. A null session returns zero.
///
/// # Safety
/// A non-null `solver` must be a live session from `rgmin_solver_create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_steps(solver: *const rgmin_solver_t) -> usize {
    if solver.is_null() {
        return 0;
    }
    unsafe { (*solver).solver.steps() }
}

/// Gradient evaluations on this session. A null solver returns zero.
/// Finite-difference products are [`rgmin_solver_hvp_calls`], not gradients.
///
/// # Safety
/// A non-null `solver` must be a live session from `rgmin_solver_create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_gradient_calls(solver: *const rgmin_solver_t) -> usize {
    if solver.is_null() {
        return 0;
    }
    unsafe { (*solver).solver.gradient_calls() }
}

/// Hessian-vector products on this session. A null solver returns zero.
/// Each product, analytic or forward-difference, counts as one.
///
/// # Safety
/// A non-null `solver` must be a live session from `rgmin_solver_create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_hvp_calls(solver: *const rgmin_solver_t) -> usize {
    if solver.is_null() {
        return 0;
    }
    unsafe { (*solver).solver.hvp_calls() }
}

/// Number of accepted L-BFGS pairs. Null and other methods return zero.
///
/// # Safety
/// A non-null `solver` must be a live session from `rgmin_solver_create`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_pair_count(solver: *const rgmin_solver_t) -> usize {
    if solver.is_null() {
        return 0;
    }
    unsafe { (*solver).solver.pair_count() }
}

/// Copy the gradient behind the last successful step report into `out`.
/// `n` must equal the session dimension. ABI minor 29.
///
/// # Safety
/// A non-null `out` must hold `n` writable doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_report_gradient(
    solver: *const rgmin_solver_t,
    out: *mut f64,
    n: usize,
) -> rgmin_status_t {
    if solver.is_null() || out.is_null() {
        set_last_error("rgmin_solver_report_gradient: null argument");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let Some(grad) = (unsafe { &(*solver).grad }) else {
        set_last_error("rgmin_solver_report_gradient: no step report yet");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    };
    if n != grad.len() {
        set_last_error("rgmin_solver_report_gradient: n does not match session dim");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    copy_array1_to_slice(grad, unsafe { slice::from_raw_parts_mut(out, n) });
    rgmin_status_t::RGMIN_SUCCESS
}

/// The doubt that the last successful step has about its minimum, as
/// [`crate::Report::unresolved_curvature`]. Returns 1 when there is one, and
/// 0, with the outputs as they were, when there is none or for a null
/// solver. ABI minor 85.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`]. Each
/// output is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_unresolved_curvature(
    solver: *const rgmin_solver_t,
    hessian: *mut f64,
    measured: *mut f64,
    error: *mut f64,
) -> i32 {
    let Some(doubt) = (unsafe { solver.as_ref() }).and_then(|s| s.doubt) else {
        return 0;
    };
    for (out, value) in [
        (hessian, doubt.hessian),
        (measured, doubt.measured),
        (error, doubt.error),
    ] {
        if let Some(out) = unsafe { out.as_mut() } {
            *out = value;
        }
    }
    1
}

/// Line-search kind. Integers match the C enum `rgmin_linesearch_kind_t`.
/// `rgmin_linesearch_create` takes the integer. [`rgmin_solver_set_linesearch`]
/// takes this enum. The C typedef `rgmin_linesearch_t` is the opaque handle.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum rgmin_linesearch_kind_t {
    /// Brent on a golden bracket.
    RGMIN_LINESEARCH_BRENT = 0,
    /// Armijo backtracking.
    RGMIN_LINESEARCH_BACKTRACKING = 1,
    /// Goldstein two-sided condition.
    RGMIN_LINESEARCH_GOLDSTEIN = 2,
    /// Strong Wolfe with zoom.
    RGMIN_LINESEARCH_WOLFE = 3,
}

/// Same discriminants as [`rgmin_linesearch_kind_t`]. Tests and the 0.5.2
/// setter spell the kind this way. The C header reserves `rgmin_linesearch_t`
/// for the opaque search handle.
pub type rgmin_linesearch_t = rgmin_linesearch_kind_t;

/// Caller-driven line search. It does not call an objective.
pub struct rgmin_linesearch {
    search: SuppliedSearch,
    n: usize,
}

fn linesearch_kind(
    kind: i32,
    c1: f64,
    c2: f64,
    beta: f64,
    maxiter: usize,
    tol: f64,
) -> Option<LineSearch> {
    match kind {
        0 => Some(LineSearch::Brent { maxiter, tol }),
        1 => Some(LineSearch::Backtracking {
            c: c1,
            beta,
            maxiter,
        }),
        2 => Some(LineSearch::Goldstein {
            c: c1,
            beta,
            maxiter,
        }),
        3 => Some(LineSearch::Wolfe { c1, c2, maxiter }),
        _ => None,
    }
}

/// Start a line search. The first [`rgmin_linesearch`](fn@rgmin_linesearch) call supplies `f` and `g` at `x`.
///
/// # Safety
/// `x` and `dir` point at `n` doubles. The returned pointer is freed with
/// [`rgmin_linesearch_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_linesearch_create(
    kind: i32,
    x: *const f64,
    dir: *const f64,
    n: usize,
    istep: f64,
    c1: f64,
    c2: f64,
    beta: f64,
    maxiter: usize,
    tol: f64,
) -> *mut rgmin_linesearch {
    if x.is_null() || dir.is_null() || n == 0 {
        set_last_error("rgmin_linesearch_create: null pointer or n = 0");
        return std::ptr::null_mut();
    }
    let Some(rule) = linesearch_kind(kind, c1, c2, beta, maxiter, tol) else {
        set_last_error("rgmin_linesearch_create: unknown kind");
        return std::ptr::null_mut();
    };
    let x = unsafe { slice::from_raw_parts(x, n) };
    let dir = unsafe { slice::from_raw_parts(dir, n) };
    let search = SuppliedSearch::new(rule, ArrayView1::from(x), ArrayView1::from(dir), istep);
    Box::into_raw(Box::new(rgmin_linesearch { search, n }))
}

/// Advance with the caller's energy and gradient. Never calls an objective.
///
/// # Safety
/// `search` comes from [`rgmin_linesearch_create`]. `g` and `x_out` have the
/// search length. `alpha`, `value`, and `need_eval` are writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_linesearch(
    search: *mut rgmin_linesearch,
    f: f64,
    g: *const f64,
    x_out: *mut f64,
    alpha: *mut f64,
    value: *mut f64,
    need_eval: *mut i32,
) -> i32 {
    if search.is_null()
        || g.is_null()
        || x_out.is_null()
        || alpha.is_null()
        || value.is_null()
        || need_eval.is_null()
    {
        set_last_error("rgmin_linesearch: null argument");
        return 1;
    }
    let n = unsafe { (*search).n };
    let grad = unsafe { slice::from_raw_parts(g, n) };
    let step = unsafe { (*search).search.offer(f, ArrayView1::from(grad)) };
    let out = unsafe { slice::from_raw_parts_mut(x_out, n) };
    match step {
        SearchStep::Evaluate { alpha: a, x } => {
            copy_array1_to_slice(&x, out);
            unsafe {
                *alpha = a;
                *value = 0.0;
                *need_eval = 1;
            }
        }
        SearchStep::Accepted {
            x,
            value: v,
            alpha: a,
        } => {
            copy_array1_to_slice(&x, out);
            unsafe {
                *alpha = a;
                *value = v;
                *need_eval = 0;
            }
        }
    }
    0
}

/// Release a search from [`rgmin_linesearch_create`].
///
/// # Safety
/// `search` is null or a pointer from [`rgmin_linesearch_create`] that has
/// not been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_linesearch_free(search: *mut rgmin_linesearch) {
    if !search.is_null() {
        drop(unsafe { Box::from_raw(search) });
    }
}

/// Two-loop `d = -H g`. No evaluation and no push.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
/// `grad` is null or points to `n` readable f64s, and `dir` is null or
/// points to `n` writable f64s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_search_direction(
    solver: *mut rgmin_solver_t,
    grad: *const f64,
    dir: *mut f64,
    n: usize,
) -> rgmin_status_t {
    if solver.is_null() || grad.is_null() || dir.is_null() {
        set_last_error("rgmin_solver_search_direction: null argument");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let dim = unsafe { (*solver).solver.dim() };
    if n != dim {
        set_last_error("rgmin_solver_search_direction: n does not match session dim");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let gv = unsafe { std::slice::from_raw_parts(grad, n) };
    match unsafe {
        (*solver)
            .solver
            .search_direction(ndarray::ArrayView1::from(gv))
    } {
        Ok(d) => {
            let out = unsafe { std::slice::from_raw_parts_mut(dir, n) };
            copy_array1_to_slice(&d, out);
            rgmin_status_t::RGMIN_SUCCESS
        }
        Err(e) => status_from_error(&e),
    }
}

/// One Newton / RFO iteration with a fused `(f, g)` callback.
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
/// `evalgrad` and `hess` must be callable with `user` for the duration of this call.
/// `x` is null or a writable rank-1 f64 tensor, and `out` is null or
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_step_hess_fg(
    solver: *mut rgmin_solver_t,
    evalgrad: Option<rgmin_evalgrad_fn>,
    hess: Option<rgmin_hess_fn>,
    user: *mut c_void,
    x: *mut DLManagedTensorVersioned,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if solver.is_null() {
            set_last_error("rgmin_solver_step_hess_fg: null solver");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let evalgrad = match evalgrad {
            Some(f) => f,
            None => {
                set_last_error("rgmin_solver_step_hess_fg: evalgrad is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        let hess = match hess {
            Some(f) => f,
            None => {
                set_last_error("rgmin_solver_step_hess_fg: hess is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        if out.is_null() {
            set_last_error("rgmin_solver_step_hess_fg: out is NULL");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let init = match cpu_f64_slice_mut(x, "x") {
            Ok(s) => s.to_vec(),
            Err(st) => return st,
        };
        let n = init.len();
        let obj = c_oracle_hess_fg(evalgrad, hess, user, n);
        let mut pos = Array1::from(init);
        match unsafe { (*solver).solver.step_hess(&obj, &mut pos) } {
            Ok(rep) => write_report(solver, x, out, rep),
            Err(e) => status_from_error(&e),
        }
    })) {
        Ok(s) => s,
        Err(_) => {
            set_last_error("rgmin_solver_step_hess_fg: panic");
            rgmin_status_t::RGMIN_INTERNAL_ERROR
        }
    }
}

fn c_oracle(
    eval: rgmin_eval_fn,
    grad: rgmin_grad_fn,
    user: *mut c_void,
    n: usize,
) -> Oracle<impl Fn(ndarray::ArrayView1<f64>) -> (f64, Array1<f64>) + Send + Sync> {
    let eval_ptr = eval as usize;
    let grad_ptr = grad as usize;
    let user_addr = user as usize;
    let scratch = Scratch::new();
    Oracle::unbounded(n, move |xv| {
        let eval_fn: rgmin_eval_fn = unsafe { std::mem::transmute(eval_ptr) };
        let grad_fn: rgmin_grad_fn = unsafe { std::mem::transmute(grad_ptr) };
        let user = user_addr as *mut c_void;
        let m = xv.len();
        let mut s = scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let xt = s.x_tensor(xv);
        let mut value = 0.0;
        let ev_st = unsafe { eval_fn(user, xt, &mut value) };
        let mut g = Array1::zeros(m);
        let gt = s.out.point_at(g.as_mut_ptr(), m);
        let gr_st = unsafe { grad_fn(user, xt, gt) };
        if ev_st != rgmin_status_t::RGMIN_SUCCESS || gr_st != rgmin_status_t::RGMIN_SUCCESS {
            // A failed callback yields no gradient: the NaN fill keeps
            // any consumer from mistaking half-written storage for a
            // small (or converged) gradient.
            return (f64::INFINITY, Array1::from_elem(m, f64::NAN));
        }
        (value, g)
    })
}

fn c_oracle_hess(
    eval: rgmin_eval_fn,
    grad: rgmin_grad_fn,
    hess: rgmin_hess_fn,
    user: *mut c_void,
    n: usize,
) -> impl HessianObjective {
    let eval_ptr = eval as usize;
    let grad_ptr = grad as usize;
    let hess_ptr = hess as usize;
    let user_addr = user as usize;
    let scratch = Scratch::new();
    let hscratch = Scratch::new();
    HessianOracle::unbounded(
        n,
        move |xv| {
            let eval_fn: rgmin_eval_fn = unsafe { std::mem::transmute(eval_ptr) };
            let grad_fn: rgmin_grad_fn = unsafe { std::mem::transmute(grad_ptr) };
            let user = user_addr as *mut c_void;
            let m = xv.len();
            let mut s = scratch
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let xt = s.x_tensor(xv);
            let mut value = 0.0;
            let ev_st = unsafe { eval_fn(user, xt, &mut value) };
            let mut g = Array1::zeros(m);
            let gt = s.out.point_at(g.as_mut_ptr(), m);
            let gr_st = unsafe { grad_fn(user, xt, gt) };
            if ev_st != rgmin_status_t::RGMIN_SUCCESS || gr_st != rgmin_status_t::RGMIN_SUCCESS {
                return (f64::INFINITY, Array1::from_elem(m, f64::NAN));
            }
            (value, g)
        },
        move |xv| {
            let hess_fn: rgmin_hess_fn = unsafe { std::mem::transmute(hess_ptr) };
            let user = user_addr as *mut c_void;
            let mut s = hscratch
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let xt = s.x_tensor(xv);
            let mut h = Array2::zeros((n, n));
            let ht = s.out.point_at(h.as_mut_ptr(), n * n);
            let st = unsafe { hess_fn(user, xt, ht) };
            if st != rgmin_status_t::RGMIN_SUCCESS {
                // A failed Hessian is no Hessian: NaN poisons the
                // Newton solve into a refused step instead of quietly
                // substituting a plausible matrix.
                return Array2::from_elem((n, n), f64::NAN);
            }
            h
        },
    )
}

fn c_oracle_hvp(
    eval: rgmin_eval_fn,
    grad: rgmin_grad_fn,
    hvp: rgmin_hvp_fn,
    user: *mut c_void,
    n: usize,
) -> impl HessianVector {
    let eval_ptr = eval as usize;
    let grad_ptr = grad as usize;
    let hvp_ptr = hvp as usize;
    let user_addr = user as usize;
    let fg_scratch = Scratch::new();
    let hvp_x = Scratch::new();
    let hvp_v = Scratch::new();
    HvpOracle::unbounded(
        n,
        move |xv| {
            let eval_fn: rgmin_eval_fn = unsafe { std::mem::transmute(eval_ptr) };
            let grad_fn: rgmin_grad_fn = unsafe { std::mem::transmute(grad_ptr) };
            let user = user_addr as *mut c_void;
            let m = xv.len();
            let mut s = fg_scratch
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let xt = s.x_tensor(xv);
            let mut value = 0.0;
            let ev_st = unsafe { eval_fn(user, xt, &mut value) };
            let mut g = Array1::zeros(m);
            let gt = s.out.point_at(g.as_mut_ptr(), m);
            let gr_st = unsafe { grad_fn(user, xt, gt) };
            if ev_st != rgmin_status_t::RGMIN_SUCCESS || gr_st != rgmin_status_t::RGMIN_SUCCESS {
                return (f64::INFINITY, Array1::from_elem(m, f64::NAN));
            }
            (value, g)
        },
        move |xv, vv| {
            let hvp_fn: rgmin_hvp_fn = unsafe { std::mem::transmute(hvp_ptr) };
            let user = user_addr as *mut c_void;
            let mut s = hvp_x
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let xt = s.x_tensor(xv);
            let mut vs = hvp_v
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let vt = vs.x_tensor(vv);
            let mut hv = Array1::zeros(vv.len());
            let ht = vs.out.point_at(hv.as_mut_ptr(), hv.len());
            let st = unsafe { hvp_fn(user, xt, vt, ht) };
            if st != rgmin_status_t::RGMIN_SUCCESS {
                return Array1::from_elem(hv.len(), f64::NAN);
            }
            hv
        },
    )
}

fn c_oracle_fg(
    evalgrad: rgmin_evalgrad_fn,
    user: *mut c_void,
    n: usize,
) -> Oracle<impl Fn(ndarray::ArrayView1<f64>) -> (f64, Array1<f64>) + Send + Sync> {
    let fg_ptr = evalgrad as usize;
    let user_addr = user as usize;
    let scratch = Scratch::new();
    Oracle::unbounded(n, move |xv| {
        let fg_fn: rgmin_evalgrad_fn = unsafe { std::mem::transmute(fg_ptr) };
        let user = user_addr as *mut c_void;
        let m = xv.len();
        let mut s = scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let xt = s.x_tensor(xv);
        let mut value = 0.0;
        let mut g = Array1::zeros(m);
        let gt = s.out.point_at(g.as_mut_ptr(), m);
        let st = unsafe { fg_fn(user, xt, &mut value, gt) };
        if st != rgmin_status_t::RGMIN_SUCCESS {
            return (f64::INFINITY, Array1::from_elem(m, f64::NAN));
        }
        (value, g)
    })
}

fn c_oracle_hess_fg(
    evalgrad: rgmin_evalgrad_fn,
    hess: rgmin_hess_fn,
    user: *mut c_void,
    n: usize,
) -> impl HessianObjective {
    let fg_ptr = evalgrad as usize;
    let hess_ptr = hess as usize;
    let user_addr = user as usize;
    let scratch = Scratch::new();
    let hscratch = Scratch::new();
    HessianOracle::unbounded(
        n,
        move |xv| {
            let fg_fn: rgmin_evalgrad_fn = unsafe { std::mem::transmute(fg_ptr) };
            let user = user_addr as *mut c_void;
            let m = xv.len();
            let mut s = scratch
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let xt = s.x_tensor(xv);
            let mut value = 0.0;
            let mut g = Array1::zeros(m);
            let gt = s.out.point_at(g.as_mut_ptr(), m);
            let st = unsafe { fg_fn(user, xt, &mut value, gt) };
            if st != rgmin_status_t::RGMIN_SUCCESS {
                return (f64::INFINITY, Array1::from_elem(m, f64::NAN));
            }
            (value, g)
        },
        move |xv| {
            let hess_fn: rgmin_hess_fn = unsafe { std::mem::transmute(hess_ptr) };
            let user = user_addr as *mut c_void;
            let mut s = hscratch
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let xt = s.x_tensor(xv);
            let mut h = Array2::zeros((n, n));
            let ht = s.out.point_at(h.as_mut_ptr(), n * n);
            let st = unsafe { hess_fn(user, xt, ht) };
            if st != rgmin_status_t::RGMIN_SUCCESS {
                return Array2::from_elem((n, n), f64::NAN);
            }
            h
        },
    )
}

fn write_report(
    solver: *mut rgmin_solver_t,
    x: *mut DLManagedTensorVersioned,
    out: *mut rgmin_report_t,
    rep: crate::Report,
) -> rgmin_status_t {
    let dest = match cpu_f64_slice_mut(x, "x") {
        Ok(s) => s,
        Err(st) => return st,
    };
    copy_array1_to_slice(&rep.coords, dest);
    unsafe {
        store_report(out, report_to_c(&rep), (*solver).layout);
        (*solver).grad = rep.grad;
        (*solver).doubt = rep.unresolved_curvature;
    }
    rgmin_status_t::RGMIN_SUCCESS
}

/// Stored `(s, y)` pairs for [`rgmin_lbfgs_direction`]. The handle does not
/// evaluate an objective.
pub struct rgmin_lbfgs_pairs {
    pairs: LbfgsPairs,
}

/// Apply `H0` to `v`, writing `n` doubles to `out`. Return 0 on success.
///
/// The callback is not an objective. It must not call back into the same
/// pair handle.
pub type rgmin_h0_fn =
    unsafe extern "C" fn(user: *mut c_void, v: *const f64, out: *mut f64, n: usize) -> i32;

/// Create a pair handle of dimension `n`. `capacity` 0 keeps ten pairs.
/// Null when `n` is 0.
///
/// # Safety
/// The returned pointer is freed with [`rgmin_lbfgs_pairs_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_lbfgs_pairs_create(
    n: usize,
    capacity: usize,
) -> *mut rgmin_lbfgs_pairs {
    match LbfgsPairs::new(n, capacity) {
        Ok(pairs) => Box::into_raw(Box::new(rgmin_lbfgs_pairs { pairs })),
        Err(err) => {
            set_last_error(&err.to_string());
            std::ptr::null_mut()
        }
    }
}

/// Append one pair. `stored`, when non-null, is 1 if the pair was kept.
/// A non-positive curvature pair returns success and sets `stored` to 0.
///
/// # Safety
/// `pairs` is null or a live handle from [`rgmin_lbfgs_pairs_create`].
/// `s` and `y` are null or point at `n` readable doubles. `stored` is
/// null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_lbfgs_pairs_push(
    pairs: *mut rgmin_lbfgs_pairs,
    s: *const f64,
    y: *const f64,
    n: usize,
    stored: *mut i32,
) -> rgmin_status_t {
    unsafe { lbfgs_pairs_push_c("rgmin_lbfgs_pairs_push", pairs, s, y, None, n, stored) }
}

/// Append one pair with the caller's `rho` in place of `1 / (s · y)`.
/// `stored`, when non-null, is 1 if the pair was kept. The pair passes
/// the curvature gate of [`rgmin_lbfgs_pairs_push`] first, and a `rho`
/// that is not finite and positive is declined. A declined pair returns
/// success and sets `stored` to 0. ABI minor 43.
///
/// # Safety
/// `pairs` is null or a live handle from [`rgmin_lbfgs_pairs_create`].
/// `s` and `y` are null or point at `n` readable doubles. `stored` is
/// null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_lbfgs_pairs_push_rho(
    pairs: *mut rgmin_lbfgs_pairs,
    s: *const f64,
    y: *const f64,
    rho: f64,
    n: usize,
    stored: *mut i32,
) -> rgmin_status_t {
    unsafe {
        lbfgs_pairs_push_c(
            "rgmin_lbfgs_pairs_push_rho",
            pairs,
            s,
            y,
            Some(rho),
            n,
            stored,
        )
    }
}

/// # Safety
/// The pointer contract of [`rgmin_lbfgs_pairs_push`].
unsafe fn lbfgs_pairs_push_c(
    name: &str,
    pairs: *mut rgmin_lbfgs_pairs,
    s: *const f64,
    y: *const f64,
    rho: Option<f64>,
    n: usize,
    stored: *mut i32,
) -> rgmin_status_t {
    if pairs.is_null() || s.is_null() || y.is_null() {
        set_last_error(&format!("{name}: null argument"));
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let s = ArrayView1::from(unsafe { slice::from_raw_parts(s, n) });
    let y = ArrayView1::from(unsafe { slice::from_raw_parts(y, n) });
    let handle = unsafe { &mut (*pairs).pairs };
    let pushed = match rho {
        Some(rho) => handle.push_rho(s, y, rho),
        None => handle.push(s, y),
    };
    match pushed {
        Ok(kept) => {
            if !stored.is_null() {
                unsafe { *stored = i32::from(kept) };
            }
            rgmin_status_t::RGMIN_SUCCESS
        }
        Err(err) => status_from_error(&err),
    }
}

/// Number of stored pairs. A null handle returns zero.
///
/// # Safety
/// `pairs` is null or a live handle from [`rgmin_lbfgs_pairs_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_lbfgs_pairs_count(pairs: *const rgmin_lbfgs_pairs) -> usize {
    if pairs.is_null() {
        return 0;
    }
    unsafe { (*pairs).pairs.len() }
}

/// Drop every stored pair. A null handle is a no-op.
///
/// # Safety
/// `pairs` is null or a live handle from [`rgmin_lbfgs_pairs_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_lbfgs_pairs_clear(pairs: *mut rgmin_lbfgs_pairs) {
    if !pairs.is_null() {
        unsafe { (*pairs).pairs.clear() };
    }
}

/// Release a handle from [`rgmin_lbfgs_pairs_create`]. Null is a no-op.
///
/// # Safety
/// `pairs` is null or a pointer from [`rgmin_lbfgs_pairs_create`] that
/// has not been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_lbfgs_pairs_free(pairs: *mut rgmin_lbfgs_pairs) {
    if !pairs.is_null() {
        drop(unsafe { Box::from_raw(pairs) });
    }
}

/// Direction `-H g`. Pass either `h0_diag` or `apply_h0`, not both.
/// An empty memory writes `-H0 g`. The call does not evaluate an
/// objective. ABI minor 38.
///
/// A diagonal whose entries are all `γ` is `H0 = γ I`. `apply_h0` is
/// called once, on the residual of the backward loop that starts from
/// `grad`; the direction is `-H g` when that map is linear. Pairs
/// stored by [`rgmin_lbfgs_pairs_push_rho`] enter with their own `rho`.
/// The result is [`LbfgsPairs::direction`] for the same pairs and `H0`.
///
/// # Safety
/// `pairs` is null or a live handle from [`rgmin_lbfgs_pairs_create`].
/// `grad` is null or points at `n` readable doubles, and `dir` is null
/// or points at `n` writable doubles. `h0_diag`, when non-null, points
/// at `n` readable doubles. `apply_h0`, when non-null, is callable with
/// `user` for the duration of this call and must not call back into
/// `pairs`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_lbfgs_direction(
    pairs: *const rgmin_lbfgs_pairs,
    grad: *const f64,
    h0_diag: *const f64,
    apply_h0: Option<rgmin_h0_fn>,
    user: *mut c_void,
    dir: *mut f64,
    n: usize,
) -> rgmin_status_t {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        lbfgs_direction_c(pairs, grad, h0_diag, apply_h0, user, dir, n)
    })) {
        Ok(status) => status,
        Err(_) => {
            set_last_error("rgmin_lbfgs_direction: panic");
            rgmin_status_t::RGMIN_INTERNAL_ERROR
        }
    }
}

fn lbfgs_direction_c(
    pairs: *const rgmin_lbfgs_pairs,
    grad: *const f64,
    h0_diag: *const f64,
    apply_h0: Option<rgmin_h0_fn>,
    user: *mut c_void,
    dir: *mut f64,
    n: usize,
) -> rgmin_status_t {
    if pairs.is_null() || grad.is_null() || dir.is_null() {
        set_last_error("rgmin_lbfgs_direction: null argument");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    match (h0_diag.is_null(), apply_h0.is_none()) {
        (false, false) => {
            set_last_error("rgmin_lbfgs_direction: pass a diagonal or a callback");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        (true, true) => {
            set_last_error("rgmin_lbfgs_direction: H0 is missing");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        _ => {}
    }
    let grad = unsafe { slice::from_raw_parts(grad, n) };
    let outcome = if let Some(apply) = apply_h0 {
        let callback = |v: ArrayView1<'_, f64>| {
            let Some(input) = v.as_slice() else {
                return Err(Error::LbfgsDirection {
                    what: "H0 input is not contiguous",
                });
            };
            let mut out = vec![0.0; input.len()];
            let code = unsafe { apply(user, input.as_ptr(), out.as_mut_ptr(), input.len()) };
            if code != 0 {
                return Err(Error::LbfgsDirection {
                    what: "H0 callback failed",
                });
            }
            Ok(Array1::from_vec(out))
        };
        unsafe {
            (*pairs)
                .pairs
                .direction(ArrayView1::from(grad), LbfgsH0::Apply(&callback))
        }
    } else {
        let diag = unsafe { slice::from_raw_parts(h0_diag, n) };
        unsafe {
            (*pairs).pairs.direction(
                ArrayView1::from(grad),
                LbfgsH0::Diagonal(ArrayView1::from(diag)),
            )
        }
    };
    match outcome {
        Ok(direction) => {
            let out = unsafe { slice::from_raw_parts_mut(dir, n) };
            copy_array1_to_slice(&direction, out);
            rgmin_status_t::RGMIN_SUCCESS
        }
        Err(err) => status_from_error(&err),
    }
}

fn f64_count_fits(n: usize) -> bool {
    n.checked_mul(std::mem::size_of::<f64>())
        .is_some_and(|bytes| bytes <= isize::MAX as usize)
}

fn f64_ranges_overlap(a: *const f64, a_len: usize, b: *const f64, b_len: usize) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let Some(a_bytes) = a_len.checked_mul(std::mem::size_of::<f64>()) else {
        return true;
    };
    let Some(b_bytes) = b_len.checked_mul(std::mem::size_of::<f64>()) else {
        return true;
    };
    let Some(a_end) = a.addr().checked_add(a_bytes) else {
        return true;
    };
    let Some(b_end) = b.addr().checked_add(b_bytes) else {
        return true;
    };
    a.addr() < b_end && b.addr() < a_end
}

/// Barzilai-Borwein BB2 inverse-Hessian scale `(s · y) / (y · y)`.
///
/// Returns the quotient when it is finite and positive. Every other
/// case returns `fallback`. A null pointer, `n == 0`, and a byte
/// length that does not fit are not read. Any other call reads both
/// buffers in full. A constant diagonal equal to the result matches
/// [`crate::LbfgsH0::Scale`] bit for bit. The call does not change
/// [`rgmin_last_error`]. ABI minor 76.
///
/// # Safety
/// `s` and `y` are null, or each points at `n` readable doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_lbfgs_bb2_inverse_scale(
    s: *const f64,
    y: *const f64,
    n: usize,
    fallback: f64,
) -> f64 {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        bb2_inverse_scale_c(s, y, n, fallback)
    })) {
        Ok(scale) => scale,
        Err(_) => fallback,
    }
}

unsafe fn bb2_inverse_scale_c(s: *const f64, y: *const f64, n: usize, fallback: f64) -> f64 {
    if s.is_null() || y.is_null() || n == 0 || !f64_count_fits(n) {
        return fallback;
    }
    let s = unsafe { slice::from_raw_parts(s, n) };
    let y = unsafe { slice::from_raw_parts(y, n) };
    lbfgs_bb2_inverse_scale(ArrayView1::from(s), ArrayView1::from(y), fallback)
}

/// Zero the span of an L-BFGS pair whose curvature is not positive.
///
/// When both pointers are non-null, `length` is positive, and
/// `offset + length` fits in `n` and in a slice, a finite dot that is
/// not positive sets both spans to 0. Every other combination leaves
/// the buffers as passed. A null pointer, a zero length, an offset or
/// length that overflows, and a span past `n` are not read. Any valid
/// span is read in full before either buffer is written. Aliased
/// regions are copied before either is written. The call does not
/// change [`rgmin_last_error`]. ABI minor 76.
///
/// # Safety
/// `s` and `y` are null, or each points at `n` writable doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_lbfgs_exclude_nonpositive_block(
    s: *mut f64,
    y: *mut f64,
    n: usize,
    offset: usize,
    length: usize,
) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        exclude_nonpositive_block_c(s, y, n, offset, length);
    }));
}

unsafe fn exclude_nonpositive_block_c(
    s: *mut f64,
    y: *mut f64,
    n: usize,
    offset: usize,
    length: usize,
) {
    if s.is_null() || y.is_null() || length == 0 {
        return;
    }
    let Some(end) = offset.checked_add(length) else {
        return;
    };
    if end > n || !f64_count_fits(offset) || !f64_count_fits(length) {
        return;
    }
    let s_ptr = unsafe { s.add(offset) };
    let y_ptr = unsafe { y.add(offset) };
    if f64_ranges_overlap(s_ptr, length, y_ptr, length) {
        let mut s_span = unsafe { slice::from_raw_parts(s_ptr, length) }.to_vec();
        let mut y_span = unsafe { slice::from_raw_parts(y_ptr, length) }.to_vec();
        lbfgs_exclude_nonpositive_block(&mut s_span, &mut y_span, 0, length);
        unsafe {
            std::ptr::copy_nonoverlapping(s_span.as_ptr(), s_ptr, length);
            std::ptr::copy_nonoverlapping(y_span.as_ptr(), y_ptr, length);
        }
    } else {
        let s_span = unsafe { slice::from_raw_parts_mut(s_ptr, length) };
        let y_span = unsafe { slice::from_raw_parts_mut(y_ptr, length) };
        lbfgs_exclude_nonpositive_block(s_span, y_span, 0, length);
    }
}

/// `rgmin_control_t.maxmove`: positive is the Euclidean cap, zero leaves
/// the caps at their defaults, and negative leaves both the Euclidean cap
/// and the default per-atom cap off.
fn maxmove_from_c(maxmove: f64) -> Option<f64> {
    if maxmove > 0.0 {
        Some(maxmove)
    } else if maxmove < 0.0 {
        Some(f64::INFINITY)
    } else {
        None
    }
}

/// The floor of `noise_eps`, `noise_c` and `noise_eps_f`. A positive
/// finite `noise_eps` is the gradient noise and a positive finite
/// `noise_eps_f` the value noise; either one turns the floor on. A
/// value noise alone keeps the gradient test off with `eps_g = 0`,
/// which no norm is below.
fn noise_floor_from_c(c: &rgmin_control_t) -> Option<crate::NoiseFloor> {
    let positive = |v: f64| (v.is_finite() && v > 0.0).then_some(v);
    let eps_g = positive(c.noise_eps);
    let eps_f = positive(c.noise_eps_f);
    if eps_g.is_none() && eps_f.is_none() {
        return None;
    }
    let mut floor = crate::NoiseFloor::new(eps_g.unwrap_or(0.0)).with_eps_f(eps_f);
    if let Some(factor) = positive(c.noise_c) {
        floor = floor.with_c(factor);
    }
    Some(floor)
}

/// The struct layout a caller compiled, from the size it declared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CLayout {
    /// Layout revision 5: [`rgmin_control_revision5_t`] and a report
    /// that ends at `stop`.
    Revision5,
    /// This build's [`rgmin_report_t`], with this build's
    /// [`rgmin_control_t`] or its layout revision 6 prefix.
    Current,
}

/// Copy the caller's control into a local that starts from
/// [`rgmin_control_t::default`].
///
/// `ctrl_size` is `sizeof(rgmin_control_t)` as the caller compiled it.
/// [`RGMIN_CONTROL_REVISION5_SIZE`] reads only the revision 5 fields, so
/// `require_convergence` keeps its default 0.
/// [`RGMIN_CONTROL_REVISION6_SIZE`] reads through `require_convergence`,
/// so `noise_eps_f` keeps its default 0.
/// [`RGMIN_CONTROL_REVISION7_SIZE`] reads through `noise_eps_f`, so
/// `observer` stays null. The report of those revisions is this build's.
/// A size of at least `size_of::<rgmin_control_t>()` reads every field,
/// and bytes past them stay unread. Any other size is refused.
///
/// # Safety
/// `ctrl` is non-null and readable for `ctrl_size` bytes.
unsafe fn load_control(
    name: &str,
    ctrl: *const rgmin_control_t,
    ctrl_size: usize,
) -> std::result::Result<(rgmin_control_t, CLayout), rgmin_status_t> {
    let full = std::mem::size_of::<rgmin_control_t>();
    let (n, layout) = if ctrl_size >= full {
        (full, CLayout::Current)
    } else if ctrl_size == RGMIN_CONTROL_REVISION7_SIZE {
        (RGMIN_CONTROL_REVISION7_SIZE, CLayout::Current)
    } else if ctrl_size == RGMIN_CONTROL_REVISION6_SIZE {
        (RGMIN_CONTROL_REVISION6_SIZE, CLayout::Current)
    } else if ctrl_size == RGMIN_CONTROL_REVISION5_SIZE {
        (RGMIN_CONTROL_REVISION5_SIZE, CLayout::Revision5)
    } else {
        set_last_error(&format!(
            "{name}: ctrl_size {ctrl_size} is not the layout revision 5 size \
             {RGMIN_CONTROL_REVISION5_SIZE}, the layout revision 6 size \
             {RGMIN_CONTROL_REVISION6_SIZE}, the layout revision 7 size \
             {RGMIN_CONTROL_REVISION7_SIZE}, or at least sizeof(rgmin_control_t) {full}"
        ));
        return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
    };
    let mut local = rgmin_control_t::default();
    unsafe {
        std::ptr::copy_nonoverlapping(
            ctrl.cast::<u8>(),
            (&mut local as *mut rgmin_control_t).cast::<u8>(),
            n,
        );
    }
    Ok((local, layout))
}

/// Write `report` into the caller's `out` for the layout it compiled.
/// A revision 5 caller's struct ends at `stop`, so `converged` and the
/// bytes after `stop` are left alone.
///
/// # Safety
/// `out` is non-null and writable for that layout.
unsafe fn store_report(out: *mut rgmin_report_t, report: rgmin_report_t, layout: CLayout) {
    match layout {
        CLayout::Current => unsafe { out.write(report) },
        CLayout::Revision5 => unsafe {
            std::ptr::copy_nonoverlapping(
                (&report as *const rgmin_report_t).cast::<u8>(),
                out.cast::<u8>(),
                RGMIN_REPORT_REVISION5_SIZE,
            );
        },
    }
}

fn report_to_c(rep: &crate::Report) -> rgmin_report_t {
    rgmin_report_t {
        value: rep.value,
        steps: rep.steps,
        grad_norm: rep.grad_norm,
        stop: step_stop(rep.stop_reason()),
        converged: i32::from(rep.converged),
    }
}

fn control_from_c(c: &rgmin_control_t) -> Control {
    control_with_flags(c, 0, 0)
}

fn control_with_flags(c: &rgmin_control_t, error_on_unmet: i32, backward_polish: i32) -> Control {
    Control {
        maxiter: c.maxiter,
        gtol: c.gtol,
        istep: if c.istep > 0.0 { c.istep } else { 1.0 },
        maxmove: maxmove_from_c(c.maxmove),
        stop_norm: StopNorm::Two,
        ftol_rel: None,
        noise_floor: noise_floor_from_c(c),
        error_on_unmet: error_on_unmet != 0,
        backward_polish: backward_polish != 0,
        etol: None,
        max_evals: None,
        require_convergence: c.require_convergence != 0,
        cg_slope_opening: false,
    }
}

struct CObserver {
    callback: rgmin_observer_fn,
    user: *mut c_void,
    dim: usize,
}

impl IterationObserver for CObserver {
    fn observe(&mut self, iteration: IterationView<'_>) -> ObserverSignal {
        let action = unsafe {
            (self.callback)(
                self.user,
                iteration.iteration,
                iteration.x.as_ptr(),
                self.dim,
                iteration.value,
                iteration.grad_norm,
                iteration.step_length,
            )
        };
        if action == rgmin_observer_action_t::RGMIN_OBSERVER_STOP {
            ObserverSignal::Stop
        } else {
            ObserverSignal::Continue
        }
    }
}

fn observer_from_c(c: &rgmin_control_t, dim: usize) -> Option<CObserver> {
    c.observer.map(|callback| CObserver {
        callback,
        user: c.observer_user,
        dim,
    })
}

fn take_observer<'a>(
    c: &rgmin_control_t,
    dim: usize,
    slot: &'a mut Option<CObserver>,
) -> Option<&'a mut dyn IterationObserver> {
    *slot = observer_from_c(c, dim);
    slot.as_mut().map(|obs| obs as &mut dyn IterationObserver)
}

/// The C stop of a finished run. [`crate::StopReason::Iterating`] is a
/// step still in progress, not a stop, so it has none.
fn finished_stop(reason: crate::StopReason) -> Option<rgmin_stop_t> {
    use crate::StopReason;
    match reason {
        StopReason::Converged => Some(rgmin_stop_t::RGMIN_STOP_TOLERANCE),
        StopReason::NoiseFloor => Some(rgmin_stop_t::RGMIN_STOP_NOISE_FLOOR),
        StopReason::StepTolerance => Some(rgmin_stop_t::RGMIN_STOP_STEP_TOLERANCE),
        StopReason::MaxIter => Some(rgmin_stop_t::RGMIN_STOP_BUDGET),
        StopReason::LineSearchFailed => Some(rgmin_stop_t::RGMIN_STOP_LINE_SEARCH),
        StopReason::LineSearchRounding => Some(rgmin_stop_t::RGMIN_STOP_LINE_SEARCH_ROUNDING),
        StopReason::MachinePrecision => Some(rgmin_stop_t::RGMIN_STOP_MACHINE_PRECISION),
        StopReason::PolishUnmet => Some(rgmin_stop_t::RGMIN_STOP_POLISH_UNMET),
        StopReason::EnergyTolerance => Some(rgmin_stop_t::RGMIN_STOP_ENERGY_TOLERANCE),
        StopReason::EvalBudget => Some(rgmin_stop_t::RGMIN_STOP_EVAL_BUDGET),
        StopReason::ObserverRequested => Some(rgmin_stop_t::RGMIN_STOP_OBSERVER),
        StopReason::Iterating => None,
    }
}

/// The C stop of one session step. A step that has not stopped is
/// `RGMIN_STOP_BUDGET`, the documented "while the fit goes on".
fn step_stop(reason: crate::StopReason) -> rgmin_stop_t {
    match finished_stop(reason) {
        Some(stop) => stop,
        None => rgmin_stop_t::RGMIN_STOP_BUDGET,
    }
}

fn write_one_shot(
    x: *mut DLManagedTensorVersioned,
    out: *mut rgmin_report_t,
    rep: &crate::Report,
    layout: CLayout,
) -> rgmin_status_t {
    let Some(stop) = finished_stop(rep.stop_reason()) else {
        set_last_error("a finished run reported a step still iterating");
        return rgmin_status_t::RGMIN_INTERNAL_ERROR;
    };
    let dest = match cpu_f64_slice_mut(x, "x") {
        Ok(s) => s,
        Err(st) => return st,
    };
    copy_array1_to_slice(&rep.coords, dest);
    let mut report = report_to_c(rep);
    report.stop = stop;
    unsafe { store_report(out, report, layout) };
    rgmin_status_t::RGMIN_SUCCESS
}

fn finish_one_shot(
    x: *mut DLManagedTensorVersioned,
    out: *mut rgmin_report_t,
    result: crate::Result<crate::Report>,
    layout: CLayout,
) -> rgmin_status_t {
    match result {
        Ok(rep) => write_one_shot(x, out, &rep, layout),
        Err(err) => {
            if let Error::StopUnmet { report, .. } | Error::NotConverged(report) = &err {
                let wrote = write_one_shot(x, out, report, layout);
                if wrote != rgmin_status_t::RGMIN_SUCCESS {
                    return wrote;
                }
            }
            status_from_error(&err)
        }
    }
}

/// Retraction of a Stiefel handle from [`rgmin_manifold_stiefel`].
/// The C entry takes the integer. ABI minor 41.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum rgmin_stiefel_retraction_t {
    /// Q factor of `X + V` with a positive diagonal R.
    RGMIN_STIEFEL_QR = 0,
    /// Polar factor of `X + V`.
    RGMIN_STIEFEL_POLAR = 1,
}

/// Metric of an SPD handle from [`rgmin_manifold_spd`].
/// The C entry takes the integer. ABI minor 41.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum rgmin_spd_metric_t {
    /// `<U, V>_X = tr(X^-1 U X^-1 V)`.
    RGMIN_SPD_AFFINE_INVARIANT = 0,
    /// `<U, V>_X = <Dlog(X)[U], Dlog(X)[V]>`.
    RGMIN_SPD_LOG_EUCLIDEAN = 1,
}

/// Opaque Stiefel, SPD or product manifold. Every buffer it reads or
/// writes is caller-owned, column-major, of length
/// [`rgmin_manifold_len`]. ABI minor 41.
pub struct rgmin_manifold_handle {
    manifold: RiemannianManifold,
}

fn boxed_manifold(made: crate::Result<RiemannianManifold>) -> *mut rgmin_manifold_handle {
    match made {
        Ok(manifold) => Box::into_raw(Box::new(rgmin_manifold_handle { manifold })),
        Err(err) => {
            set_last_error(&err.to_string());
            std::ptr::null_mut()
        }
    }
}

/// \(\mathrm{St}(n, p)\), `1 <= p <= n`, packed column-major `n x p`.
/// `retraction` is an [`rgmin_stiefel_retraction_t`] value. Null on a bad
/// shape or an unknown retraction. ABI minor 41.
#[unsafe(no_mangle)]
pub extern "C" fn rgmin_manifold_stiefel(
    n: usize,
    p: usize,
    retraction: i32,
) -> *mut rgmin_manifold_handle {
    let retraction = match retraction {
        0 => StiefelRetraction::Qr,
        1 => StiefelRetraction::Polar,
        other => {
            set_last_error(&format!(
                "rgmin_manifold_stiefel: unknown retraction {other}"
            ));
            return std::ptr::null_mut();
        }
    };
    boxed_manifold(RiemannianManifold::stiefel(n, p, retraction))
}

/// \(\mathrm{SPD}(p)\), `p >= 1`, packed column-major `p x p`. `metric` is
/// an [`rgmin_spd_metric_t`] value. The retraction is the exponential of
/// the metric. Null on `p = 0` or an unknown metric. ABI minor 41.
#[unsafe(no_mangle)]
pub extern "C" fn rgmin_manifold_spd(p: usize, metric: i32) -> *mut rgmin_manifold_handle {
    let metric = match metric {
        0 => SpdMetric::AffineInvariant,
        1 => SpdMetric::LogEuclidean,
        other => {
            set_last_error(&format!("rgmin_manifold_spd: unknown metric {other}"));
            return std::ptr::null_mut();
        }
    };
    boxed_manifold(RiemannianManifold::spd(p, metric))
}

/// Molecular or cluster quotient \(\mathbb{R}^{3N}/\mathrm{SE}(3)\)
/// (`periodic == 0`) or \(\mathbb{R}^{3N}/\mathrm{T}(3)\) (`periodic != 0`).
/// Packed length is `3 * n_atoms`. Null when `n_atoms == 0`. ABI minor 56.
#[unsafe(no_mangle)]
pub extern "C" fn rgmin_manifold_rigid_quotient(
    n_atoms: usize,
    periodic: i32,
) -> *mut rgmin_manifold_handle {
    boxed_manifold(RiemannianManifold::rigid_quotient(n_atoms, periodic != 0))
}

/// Product of `count` handles in order. The factors are copied; the caller
/// still frees each one. A factor that is itself a product contributes its
/// factors. Null on a null array, a null entry or `count = 0`.
/// ABI minor 41.
///
/// # Safety
/// `factors` is null or points at `count` pointers, each null or a live
/// handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_manifold_product(
    factors: *const *const rgmin_manifold_handle,
    count: usize,
) -> *mut rgmin_manifold_handle {
    if factors.is_null() || count == 0 {
        set_last_error("rgmin_manifold_product: need at least one factor");
        return std::ptr::null_mut();
    }
    let handles = unsafe { slice::from_raw_parts(factors, count) };
    let mut parts = Vec::with_capacity(count);
    for (i, h) in handles.iter().enumerate() {
        if h.is_null() {
            set_last_error(&format!("rgmin_manifold_product: factor {i} is null"));
            return std::ptr::null_mut();
        }
        parts.push(unsafe { (**h).manifold.clone() });
    }
    boxed_manifold(RiemannianManifold::product(parts))
}

/// Release a manifold handle. Null is a no-op. ABI minor 41.
///
/// # Safety
/// `manifold` is null or a handle that has not been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_manifold_free(manifold: *mut rgmin_manifold_handle) {
    if !manifold.is_null() {
        drop(unsafe { Box::from_raw(manifold) });
    }
}

/// Packed length of one point: `n p` for Stiefel, `p^2` for SPD, the sum
/// for a product. A null handle returns zero. ABI minor 41.
///
/// # Safety
/// `manifold` is null or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_manifold_len(manifold: *const rgmin_manifold_handle) -> usize {
    if manifold.is_null() {
        0
    } else {
        unsafe { (*manifold).manifold.packed_len() }
    }
}

type ManifoldOp<'a> =
    dyn FnOnce(&RiemannianManifold, &[Vec<f64>], &mut [Vec<f64>]) -> crate::Result<()> + 'a;

/// Copy the inputs, run `op`, and write the outputs only on success, so an
/// output may alias an input.
fn manifold_call(
    func: &str,
    manifold: *const rgmin_manifold_handle,
    len: usize,
    inputs: &[(&str, *const f64)],
    outputs: &[(&str, *mut f64)],
    op: Box<ManifoldOp<'_>>,
) -> rgmin_status_t {
    if manifold.is_null() {
        set_last_error(&format!("{func}: null manifold"));
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let m = unsafe { &(*manifold).manifold };
    if len != m.packed_len() {
        set_last_error(&format!(
            "{func}: len {len} is not the packed length {}",
            m.packed_len()
        ));
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let named = inputs
        .iter()
        .map(|(name, ptr)| (*name, ptr.is_null()))
        .chain(outputs.iter().map(|(name, ptr)| (*name, ptr.is_null())));
    for (name, null) in named {
        if null {
            set_last_error(&format!("{func}: null {name}"));
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
    }
    let copies: Vec<Vec<f64>> = inputs
        .iter()
        .map(|(_, ptr)| unsafe { slice::from_raw_parts(*ptr, len) }.to_vec())
        .collect();
    let mut outs = vec![vec![0.0; len]; outputs.len()];
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| op(m, &copies, &mut outs))) {
        Ok(Ok(())) => {
            for ((_, ptr), values) in outputs.iter().zip(&outs) {
                unsafe { slice::from_raw_parts_mut(*ptr, len) }.copy_from_slice(values);
            }
            rgmin_status_t::RGMIN_SUCCESS
        }
        Ok(Err(err)) => {
            let status = status_from_error(&err);
            set_last_error(&format!("{func}: {err}"));
            status
        }
        Err(_) => {
            set_last_error(&format!("{func}: panic"));
            rgmin_status_t::RGMIN_INTERNAL_ERROR
        }
    }
}

/// Tangent projection of the ambient `v` at `x` into `out`. Stiefel:
/// `V - X sym(X^T V)`. SPD: `sym(V)`. ABI minor 41.
///
/// # Safety
/// `manifold` is null or a live handle. `x`, `v` and `out` are null or
/// point at `len` doubles; `out` is writable and may alias an input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_manifold_project(
    manifold: *const rgmin_manifold_handle,
    x: *const f64,
    v: *const f64,
    out: *mut f64,
    len: usize,
) -> rgmin_status_t {
    manifold_call(
        "rgmin_manifold_project",
        manifold,
        len,
        &[("x", x), ("v", v)],
        &[("out", out)],
        Box::new(|m, i, o| m.project(&i[0], &i[1], &mut o[0])),
    )
}

/// Riemannian gradient at `x` from the Euclidean gradient `egrad`.
/// Stiefel: the projection. SPD affine-invariant: `X sym(G) X`. SPD
/// log-Euclidean: `Dlog(X)^-2 [sym(G)]`. ABI minor 41.
///
/// # Safety
/// As [`rgmin_manifold_project`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_manifold_egrad_to_rgrad(
    manifold: *const rgmin_manifold_handle,
    x: *const f64,
    egrad: *const f64,
    out: *mut f64,
    len: usize,
) -> rgmin_status_t {
    manifold_call(
        "rgmin_manifold_egrad_to_rgrad",
        manifold,
        len,
        &[("x", x), ("egrad", egrad)],
        &[("out", out)],
        Box::new(|m, i, o| m.egrad_to_rgrad(&i[0], &i[1], &mut o[0])),
    )
}

/// Retraction of the step `v` at `x` into `out`. Stiefel uses the
/// handle's QR or polar retraction; SPD uses the exponential of its
/// metric. ABI minor 41.
///
/// # Safety
/// As [`rgmin_manifold_project`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_manifold_retract(
    manifold: *const rgmin_manifold_handle,
    x: *const f64,
    v: *const f64,
    out: *mut f64,
    len: usize,
) -> rgmin_status_t {
    manifold_call(
        "rgmin_manifold_retract",
        manifold,
        len,
        &[("x", x), ("v", v)],
        &[("out", out)],
        Box::new(|m, i, o| m.retract(&i[0], &i[1], &mut o[0])),
    )
}

/// Riemannian exponential at `x`; `v` is projected to the tangent space
/// first. ABI minor 41.
///
/// # Safety
/// As [`rgmin_manifold_project`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_manifold_exp(
    manifold: *const rgmin_manifold_handle,
    x: *const f64,
    v: *const f64,
    out: *mut f64,
    len: usize,
) -> rgmin_status_t {
    manifold_call(
        "rgmin_manifold_exp",
        manifold,
        len,
        &[("x", x), ("v", v)],
        &[("out", out)],
        Box::new(|m, i, o| m.exp(&i[0], &i[1], &mut o[0])),
    )
}

/// Riemannian logarithm of `y` at `x`. A handle with a Stiefel factor
/// returns `RGMIN_INVALID_PARAMETER`. ABI minor 41.
///
/// # Safety
/// As [`rgmin_manifold_project`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_manifold_log(
    manifold: *const rgmin_manifold_handle,
    x: *const f64,
    y: *const f64,
    out: *mut f64,
    len: usize,
) -> rgmin_status_t {
    manifold_call(
        "rgmin_manifold_log",
        manifold,
        len,
        &[("x", x), ("y", y)],
        &[("out", out)],
        Box::new(|m, i, o| m.log(&i[0], &i[1], &mut o[0])),
    )
}

/// Vector transport of `v` from `x_from` to `x_to`. Stiefel: projection
/// at `x_to`. SPD: parallel transport of the metric. ABI minor 41.
///
/// # Safety
/// As [`rgmin_manifold_project`], with `x_from` and `x_to` in place of `x`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_manifold_transport(
    manifold: *const rgmin_manifold_handle,
    x_from: *const f64,
    x_to: *const f64,
    v: *const f64,
    out: *mut f64,
    len: usize,
) -> rgmin_status_t {
    manifold_call(
        "rgmin_manifold_transport",
        manifold,
        len,
        &[("x_from", x_from), ("x_to", x_to), ("v", v)],
        &[("out", out)],
        Box::new(|m, i, o| m.transport(&i[0], &i[1], &i[2], &mut o[0])),
    )
}

/// Riemannian inner product of the tangents `u` and `v` at `x`, written to
/// `*out`. ABI minor 41.
///
/// # Safety
/// `manifold` is null or a live handle. `x`, `u` and `v` are null or point
/// at `len` readable doubles. `out` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_manifold_inner(
    manifold: *const rgmin_manifold_handle,
    x: *const f64,
    u: *const f64,
    v: *const f64,
    out: *mut f64,
    len: usize,
) -> rgmin_status_t {
    if out.is_null() {
        set_last_error("rgmin_manifold_inner: null out");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let mut value = 0.0;
    let status = manifold_call(
        "rgmin_manifold_inner",
        manifold,
        len,
        &[("x", x), ("u", u), ("v", v)],
        &[],
        Box::new(|m, i, _| {
            value = m.inner(&i[0], &i[1], &i[2])?;
            Ok(())
        }),
    );
    if status == rgmin_status_t::RGMIN_SUCCESS {
        unsafe { *out = value };
    }
    status
}

/// One Riemannian gradient step: `rgrad_out` is the Riemannian gradient of
/// `egrad` at `x`, and `x_out` is the retraction of `-t rgrad_out` at `x`.
/// `t` must be finite. ABI minor 41.
///
/// # Safety
/// `manifold` is null or a live handle. `x` and `egrad` are null or point
/// at `len` readable doubles. `rgrad_out` and `x_out` are null or point at
/// `len` writable doubles and may alias the inputs, not each other.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_manifold_gradient_step(
    manifold: *const rgmin_manifold_handle,
    x: *const f64,
    egrad: *const f64,
    t: f64,
    rgrad_out: *mut f64,
    x_out: *mut f64,
    len: usize,
) -> rgmin_status_t {
    manifold_call(
        "rgmin_manifold_gradient_step",
        manifold,
        len,
        &[("x", x), ("egrad", egrad)],
        &[("rgrad_out", rgrad_out), ("x_out", x_out)],
        Box::new(move |m, i, o| {
            let (rgrad, rest) = o.split_at_mut(1);
            m.gradient_step(&i[0], &i[1], t, &mut rgrad[0], &mut rest[0])
        }),
    )
}

#[cfg(test)]
mod device_tests {
    use super::*;

    #[test]
    fn cuda_tag_is_unsupported() {
        let mut buf = [0.0_f64; 2];
        let t = unsafe { create_borrowed_f64_1d(buf.as_mut_ptr(), 2, DLDeviceType::kDLCUDA, 0) };
        let err = cpu_f64_slice(t, "cuda").unwrap_err();
        unsafe { rgmin_tensor_free(t) };
        assert_eq!(err, rgmin_status_t::RGMIN_UNSUPPORTED_DEVICE);
    }

    // Plain runs pass either way. Under Miri, a shape pointer taken before
    // its Box moved, or a mutable slice made from a shared one, is undefined
    // behavior.
    #[test]
    fn borrowed_tensors_read_their_shape_and_write_through() {
        let mut buf = [1.0_f64, 2.0, 3.0];
        let t = unsafe { rgmin_tensor_borrow_cpu_f64(buf.as_mut_ptr(), buf.len()) };
        cpu_f64_slice_mut(t, "t").unwrap()[1] = 7.0;
        let read = cpu_f64_slice(t, "t").unwrap().to_vec();
        unsafe { rgmin_tensor_free(t) };
        assert_eq!(read, [1.0, 7.0, 3.0]);
        assert_eq!(buf, [1.0, 7.0, 3.0]);

        let mut block = [0.0_f64; 6];
        let t = unsafe { borrow_f64_matrix(block.as_mut_ptr(), 2, 3) };
        let (shape, strides) = unsafe {
            let dl = &(*t).dl_tensor;
            (
                [*dl.shape, *dl.shape.add(1)],
                [*dl.strides, *dl.strides.add(1)],
            )
        };
        unsafe { rgmin_tensor_free(t) };
        assert_eq!((shape, strides), ([2, 3], [3, 1]));
    }
}

#[cfg(test)]
mod manifold_alias_tests {
    use super::*;

    unsafe extern "C" fn stretch_hvp(
        _user: *mut c_void,
        _x: *const DLManagedTensorVersioned,
        v: *const DLManagedTensorVersioned,
        hv: *mut DLManagedTensorVersioned,
    ) -> rgmin_status_t {
        let input = cpu_f64_slice(v, "v").unwrap();
        let output = cpu_f64_slice_mut(hv, "hv").unwrap();
        let stretch = [
            -core::f64::consts::FRAC_1_SQRT_2,
            0.0,
            0.0,
            core::f64::consts::FRAC_1_SQRT_2,
            0.0,
            0.0,
        ];
        let translation = [
            core::f64::consts::FRAC_1_SQRT_2,
            0.0,
            0.0,
            core::f64::consts::FRAC_1_SQRT_2,
            0.0,
            0.0,
        ];
        let along_stretch = input.iter().zip(stretch).map(|(a, b)| a * b).sum::<f64>();
        let along_translation = input
            .iter()
            .zip(translation)
            .map(|(a, b)| a * b)
            .sum::<f64>();
        for i in 0..output.len() {
            output[i] =
                -2.0 * along_stretch * stretch[i] - 100.0 * along_translation * translation[i];
        }
        rgmin_status_t::RGMIN_SUCCESS
    }

    /// Where an entry writes its result.
    #[derive(Clone, Copy, PartialEq)]
    enum Output {
        Separate,
        OverX,
        OverSeed,
    }

    const POINT: [f64; 6] = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0];
    const SEED: [f64; 6] = [0.2, 0.1, -0.3, 0.4, 0.0, 0.2];

    fn lobpcg_params() -> rgmin_eigen_params_t {
        let mut params = rgmin_eigen_params_default();
        params.kind = rgmin_eigen_kind_t::RGMIN_EIGEN_LOBPCG as i32;
        params.nev = 1;
        params.max_iter = 30;
        params.tol = 1e-10;
        params
    }

    fn single_pair(output: Output) -> (Vec<f64>, rgmin_lowest_mode_t) {
        let mut point = POINT.to_vec();
        let mut seed = SEED.to_vec();
        let mut mode = vec![0.0; 6];
        let manifold = rgmin_manifold_rigid_quotient(2, 0);
        let xt = unsafe { rgmin_tensor_borrow_cpu_f64(point.as_mut_ptr(), point.len()) };
        let st = unsafe { rgmin_tensor_borrow_cpu_f64(seed.as_mut_ptr(), seed.len()) };
        let mt = match output {
            Output::Separate => unsafe { rgmin_tensor_borrow_cpu_f64(mode.as_mut_ptr(), 6) },
            Output::OverX => xt,
            Output::OverSeed => st,
        };
        let params = lobpcg_params();
        let mut result = rgmin_lowest_mode_t {
            value: 0.0,
            actions: 0,
        };
        let status = unsafe {
            rgmin_lowest_eigenpair_on_manifold(
                manifold,
                Some(stretch_hvp),
                std::ptr::null_mut(),
                xt,
                st,
                mt,
                &params,
                std::ptr::null(),
                &mut result,
            )
        };
        unsafe {
            rgmin_tensor_free(xt);
            rgmin_tensor_free(st);
            if output == Output::Separate {
                rgmin_tensor_free(mt);
            }
            rgmin_manifold_free(manifold);
        }
        assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS);
        let vector = match output {
            Output::Separate => mode,
            Output::OverX => point,
            Output::OverSeed => seed,
        };
        (vector, result)
    }

    fn block_pair(output: Output) -> (Vec<f64>, f64, rgmin_eigenpair_ex_t) {
        let mut point = POINT.to_vec();
        let mut seed = SEED.to_vec();
        let mut modes = vec![0.0; 6];
        let mut values = vec![0.0; 1];
        let manifold = rgmin_manifold_rigid_quotient(2, 0);
        let xt = unsafe { rgmin_tensor_borrow_cpu_f64(point.as_mut_ptr(), point.len()) };
        let st = unsafe { rgmin_tensor_borrow_cpu_f64(seed.as_mut_ptr(), seed.len()) };
        let (mt, vt) = match output {
            Output::Separate => unsafe {
                (
                    rgmin_tensor_borrow_cpu_f64(modes.as_mut_ptr(), 6),
                    rgmin_tensor_borrow_cpu_f64(values.as_mut_ptr(), 1),
                )
            },
            Output::OverX => (xt, unsafe {
                rgmin_tensor_borrow_cpu_f64(seed.as_mut_ptr(), 1)
            }),
            Output::OverSeed => (st, unsafe {
                rgmin_tensor_borrow_cpu_f64(point.as_mut_ptr(), 1)
            }),
        };
        let params = lobpcg_params();
        let mut pair = rgmin_eigenpair_ex_t {
            value: 0.0,
            actions: 0,
            residual: 0.0,
            converged: 0,
        };
        let status = unsafe {
            rgmin_lowest_eigenpairs_projected(
                manifold,
                Some(stretch_hvp),
                std::ptr::null_mut(),
                None,
                std::ptr::null_mut(),
                xt,
                st,
                mt,
                vt,
                &params,
                std::ptr::null(),
                &mut pair,
                1,
            )
        };
        unsafe {
            rgmin_tensor_free(xt);
            rgmin_tensor_free(st);
            rgmin_tensor_free(vt);
            if output == Output::Separate {
                rgmin_tensor_free(mt);
            }
            rgmin_manifold_free(manifold);
        }
        assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS);
        match output {
            Output::Separate => (modes, values[0], pair),
            Output::OverX => (point, seed[0], pair),
            Output::OverSeed => (seed, point[0], pair),
        }
    }

    fn tcg_step(output: Output) -> (Vec<f64>, rgmin_rtr_tcg_result_t) {
        let mut point = POINT.to_vec();
        let mut grad = SEED.to_vec();
        let mut eta = vec![0.0; 6];
        let manifold = rgmin_manifold_rigid_quotient(2, 0);
        let eta_out = match output {
            Output::Separate => eta.as_mut_ptr(),
            Output::OverX => point.as_mut_ptr(),
            Output::OverSeed => grad.as_mut_ptr(),
        };
        let mut result = rgmin_rtr_tcg_result_t {
            model_decrease: 0.0,
            eta_norm: 0.0,
            stop: -1,
            iterations: 0,
        };
        let status = unsafe {
            rgmin_rtr_tcg_solve(
                manifold,
                Some(stretch_hvp),
                std::ptr::null_mut(),
                point.as_ptr(),
                grad.as_ptr(),
                0.5,
                1.0,
                0.1,
                10,
                eta_out,
                6,
                &mut result,
            )
        };
        unsafe { rgmin_manifold_free(manifold) };
        assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS);
        let step = match output {
            Output::Separate => eta,
            Output::OverX => point,
            Output::OverSeed => grad,
        };
        (step, result)
    }

    fn assert_same_bits(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert_eq!(a.to_bits(), e.to_bits(), "{actual:?} != {expected:?}");
        }
    }

    // An entry that holds a shared view of an input while it forms the
    // mutable output over the same buffer is undefined behavior even when
    // the bytes it writes are right. Plain tests cannot see that; run these
    // under Miri (`cargo miri test --no-default-features --features capi
    // --lib manifold_alias_tests`).

    #[test]
    fn single_pair_mode_out_may_be_x() {
        let (expected, want) = single_pair(Output::Separate);
        let (actual, got) = single_pair(Output::OverX);
        assert_same_bits(&actual, &expected);
        assert_eq!(
            (got.value.to_bits(), got.actions),
            (want.value.to_bits(), want.actions)
        );
    }

    #[test]
    fn single_pair_mode_out_may_be_seed() {
        let (expected, want) = single_pair(Output::Separate);
        let (actual, got) = single_pair(Output::OverSeed);
        assert_same_bits(&actual, &expected);
        assert_eq!(
            (got.value.to_bits(), got.actions),
            (want.value.to_bits(), want.actions)
        );
    }

    #[test]
    fn block_outputs_may_be_x_and_seed() {
        let (expected, expected_value, want) = block_pair(Output::Separate);
        for output in [Output::OverX, Output::OverSeed] {
            let (actual, value, got) = block_pair(output);
            assert_same_bits(&actual, &expected);
            assert_eq!(value.to_bits(), expected_value.to_bits());
            assert_eq!(got.value.to_bits(), want.value.to_bits());
            assert_eq!(got.actions, want.actions);
        }
    }

    #[test]
    fn tcg_eta_out_may_be_x_or_grad() {
        let (expected, want) = tcg_step(Output::Separate);
        for output in [Output::OverX, Output::OverSeed] {
            let (actual, got) = tcg_step(output);
            assert_same_bits(&actual, &expected);
            assert_eq!(got.model_decrease.to_bits(), want.model_decrease.to_bits());
            assert_eq!((got.stop, got.iterations), (want.stop, want.iterations));
        }
    }

    #[test]
    fn manifold_calls_reject_non_finite_inputs_without_writing_output() {
        let manifold = rgmin_manifold_rigid_quotient(2, 0);
        let point = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0];
        let vector = [f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mut output = [7.0; 6];
        let status = unsafe {
            rgmin_manifold_project(
                manifold,
                point.as_ptr(),
                vector.as_ptr(),
                output.as_mut_ptr(),
                output.len(),
            )
        };
        unsafe { rgmin_manifold_free(manifold) };
        assert_eq!(status, rgmin_status_t::RGMIN_INVALID_PARAMETER);
        assert_eq!(output, [7.0; 6]);
    }

    #[test]
    fn manifold_eigenpair_rejects_non_finite_inputs_without_writing_output() {
        let mut point = vec![f64::INFINITY, 0.0, 0.0, 2.0, 0.0, 0.0];
        let mut seed = vec![0.2, 0.1, -0.3, 0.4, 0.0, 0.2];
        let mut mode = vec![7.0; 6];
        let manifold = rgmin_manifold_rigid_quotient(2, 0);
        let xt = unsafe { rgmin_tensor_borrow_cpu_f64(point.as_mut_ptr(), point.len()) };
        let st = unsafe { rgmin_tensor_borrow_cpu_f64(seed.as_mut_ptr(), seed.len()) };
        let mt = unsafe { rgmin_tensor_borrow_cpu_f64(mode.as_mut_ptr(), mode.len()) };
        let mut result = rgmin_lowest_mode_t {
            value: 7.0,
            actions: 7,
        };
        let status = unsafe {
            rgmin_lowest_eigenpair_on_manifold(
                manifold,
                Some(stretch_hvp),
                std::ptr::null_mut(),
                xt,
                st,
                mt,
                std::ptr::null(),
                std::ptr::null(),
                &mut result,
            )
        };
        unsafe {
            rgmin_tensor_free(xt);
            rgmin_tensor_free(st);
            rgmin_tensor_free(mt);
            rgmin_manifold_free(manifold);
        }
        assert_eq!(status, rgmin_status_t::RGMIN_INVALID_PARAMETER);
        assert_eq!(mode, vec![7.0; 6]);
        assert_eq!((result.value, result.actions), (7.0, 7));
    }
}

#[cfg(test)]
mod rtr_entry_tests {
    use super::*;

    unsafe extern "C" fn scale_hvp(
        user: *mut c_void,
        _x: *const DLManagedTensorVersioned,
        v: *const DLManagedTensorVersioned,
        hv: *mut DLManagedTensorVersioned,
    ) -> rgmin_status_t {
        let scale = unsafe { *(user as *const f64) };
        let input = cpu_f64_slice(v, "v").unwrap();
        let output = cpu_f64_slice_mut(hv, "hv").unwrap();
        for (o, i) in output.iter_mut().zip(input) {
            *o = scale * i;
        }
        rgmin_status_t::RGMIN_SUCCESS
    }

    struct Counted {
        calls: usize,
        value: f64,
    }

    unsafe extern "C" fn counted_hvp(
        user: *mut c_void,
        _x: *const DLManagedTensorVersioned,
        v: *const DLManagedTensorVersioned,
        hv: *mut DLManagedTensorVersioned,
    ) -> rgmin_status_t {
        let state = unsafe { &mut *(user as *mut Counted) };
        state.calls += 1;
        let input = cpu_f64_slice(v, "v").unwrap();
        let output = cpu_f64_slice_mut(hv, "hv").unwrap();
        for (o, i) in output.iter_mut().zip(input) {
            *o = state.value * i;
        }
        rgmin_status_t::RGMIN_SUCCESS
    }

    unsafe extern "C" fn failing_hvp(
        user: *mut c_void,
        _x: *const DLManagedTensorVersioned,
        _v: *const DLManagedTensorVersioned,
        _hv: *mut DLManagedTensorVersioned,
    ) -> rgmin_status_t {
        let calls = unsafe { &mut *(user as *mut usize) };
        *calls += 1;
        rgmin_status_t::RGMIN_INTERNAL_ERROR
    }

    #[test]
    fn tcg_on_spd_measures_the_step_in_the_manifold_metric() {
        // SPD(1) at x = 4 under the affine-invariant metric: <u, v> = u v / 16.
        // With gradient 2 and curvature 1 the Newton step is eta = -2, whose
        // manifold length is 2 / 4 and whose Euclidean length is 2.
        let manifold = rgmin_manifold_spd(1, 0);
        let mut scale = 1.0_f64;
        let x = [4.0];
        let grad = [2.0];
        let mut eta = [0.0];
        let mut out = std::mem::MaybeUninit::<rgmin_rtr_tcg_result_t>::uninit();
        let status = unsafe {
            rgmin_rtr_tcg_solve(
                manifold,
                Some(scale_hvp),
                &mut scale as *mut f64 as *mut c_void,
                x.as_ptr(),
                grad.as_ptr(),
                10.0,
                1.0,
                0.1,
                5,
                eta.as_mut_ptr(),
                1,
                out.as_mut_ptr(),
            )
        };
        let out = unsafe { out.assume_init() };
        assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS);
        assert!((eta[0] + 2.0).abs() < 1e-12, "eta {eta:?}");
        assert!((out.eta_norm - 0.5).abs() < 1e-12, "norm {}", out.eta_norm);
        assert!((out.model_decrease - 2.0).abs() < 1e-12);
        assert_eq!(out.stop, rgmin_tcg_stop_t::RGMIN_TCG_RESIDUAL as i32);

        let mut cut = std::mem::MaybeUninit::<rgmin_rtr_tcg_result_t>::uninit();
        let status = unsafe {
            rgmin_rtr_tcg_solve(
                manifold,
                Some(scale_hvp),
                &mut scale as *mut f64 as *mut c_void,
                x.as_ptr(),
                grad.as_ptr(),
                0.25,
                1.0,
                0.1,
                5,
                eta.as_mut_ptr(),
                1,
                cut.as_mut_ptr(),
            )
        };
        let cut = unsafe { cut.assume_init() };
        unsafe { rgmin_manifold_free(manifold) };
        assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS);
        assert_eq!(cut.stop, rgmin_tcg_stop_t::RGMIN_TCG_BOUNDARY as i32);
        assert!((cut.eta_norm - 0.25).abs() < 1e-12, "norm {}", cut.eta_norm);
        assert!((eta[0] + 1.0).abs() < 1e-12, "eta {eta:?}");
    }

    #[test]
    fn tcg_stops_on_a_non_finite_hessian_action_and_keeps_the_output() {
        let mut state = Counted {
            calls: 0,
            value: f64::NAN,
        };
        let x = [0.0, 0.0];
        let grad = [1.0, 1.0];
        let mut eta = [7.0, 7.0];
        let status = unsafe {
            rgmin_rtr_tcg_solve(
                std::ptr::null(),
                Some(counted_hvp),
                &mut state as *mut Counted as *mut c_void,
                x.as_ptr(),
                grad.as_ptr(),
                10.0,
                1.0,
                0.1,
                50,
                eta.as_mut_ptr(),
                2,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(status, rgmin_status_t::RGMIN_INTERNAL_ERROR);
        assert_eq!(state.calls, 1, "tCG kept calling a poisoned Hessian");
        assert_eq!(eta, [7.0, 7.0]);
    }

    #[test]
    fn tcg_stops_at_the_first_failing_hessian_callback() {
        let mut calls = 0usize;
        let x = [0.0, 0.0];
        let grad = [1.0, 1.0];
        let mut eta = [7.0, 7.0];
        let status = unsafe {
            rgmin_rtr_tcg_solve(
                std::ptr::null(),
                Some(failing_hvp),
                &mut calls as *mut usize as *mut c_void,
                x.as_ptr(),
                grad.as_ptr(),
                10.0,
                1.0,
                0.1,
                50,
                eta.as_mut_ptr(),
                2,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(status, rgmin_status_t::RGMIN_INTERNAL_ERROR);
        assert_eq!(calls, 1);
        assert_eq!(eta, [7.0, 7.0]);
    }

    #[test]
    fn radius_update_clamps_a_radius_above_the_maximum() {
        let mut radius = 8.0_f64;
        let mut accepted = -1_i32;
        let status =
            unsafe { rgmin_rtr_radius_update(&mut radius, 1.0, 0.5, 1.0, 0.0, &mut accepted) };
        assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS);
        assert_eq!(accepted, 1);
        assert_eq!(radius, 1.0);

        radius = 8.0;
        let status =
            unsafe { rgmin_rtr_radius_update(&mut radius, 1.0, 0.1, 1.0, 0.0, &mut accepted) };
        assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS);
        assert_eq!(accepted, 0);
        assert!((radius - 0.25).abs() < 1e-15);
    }
}

#[cfg(test)]
mod projected_entry_tests {
    use super::*;

    unsafe extern "C" fn diagonal_hvp(
        _user: *mut c_void,
        _x: *const DLManagedTensorVersioned,
        v: *const DLManagedTensorVersioned,
        hv: *mut DLManagedTensorVersioned,
    ) -> rgmin_status_t {
        let input = cpu_f64_slice(v, "v").unwrap();
        let output = cpu_f64_slice_mut(hv, "hv").unwrap();
        for (i, (o, a)) in output.iter_mut().zip(input).enumerate() {
            *o = (i as f64 - 3.0) * a;
        }
        rgmin_status_t::RGMIN_SUCCESS
    }

    struct PanicGuard;

    impl PanicGuard {
        fn armed() -> Self {
            PANIC_IN_PROJECTION.with(|flag| flag.set(true));
            PanicGuard
        }
    }

    impl Drop for PanicGuard {
        fn drop(&mut self) {
            PANIC_IN_PROJECTION.with(|flag| flag.set(false));
        }
    }

    fn last_error() -> String {
        unsafe { CStr::from_ptr(rgmin_last_error()) }
            .to_str()
            .unwrap()
            .to_owned()
    }

    #[test]
    fn single_entry_traps_a_panic_and_writes_nothing() {
        let manifold = rgmin_manifold_rigid_quotient(2, 0);
        let mut point = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0];
        let mut seed = [0.2, 0.1, -0.3, 0.4, 0.0, 0.2];
        let mut mode = [7.0; 6];
        let xt = unsafe { rgmin_tensor_borrow_cpu_f64(point.as_mut_ptr(), 6) };
        let st = unsafe { rgmin_tensor_borrow_cpu_f64(seed.as_mut_ptr(), 6) };
        let mt = unsafe { rgmin_tensor_borrow_cpu_f64(mode.as_mut_ptr(), 6) };
        let mut result = rgmin_lowest_mode_t {
            value: 7.0,
            actions: 7,
        };
        let status = {
            let _armed = PanicGuard::armed();
            unsafe {
                rgmin_lowest_eigenpair_on_manifold(
                    manifold,
                    Some(diagonal_hvp),
                    std::ptr::null_mut(),
                    xt,
                    st,
                    mt,
                    std::ptr::null(),
                    std::ptr::null(),
                    &mut result,
                )
            }
        };
        unsafe {
            rgmin_tensor_free(xt);
            rgmin_tensor_free(st);
            rgmin_tensor_free(mt);
            rgmin_manifold_free(manifold);
        }
        assert_eq!(status, rgmin_status_t::RGMIN_INTERNAL_ERROR);
        assert!(last_error().ends_with("panicked"), "{}", last_error());
        assert_eq!(mode, [7.0; 6]);
        assert_eq!((result.value, result.actions), (7.0, 7));
    }

    #[test]
    fn projected_external_backends_leave_single_outputs_untouched() {
        for kind in [
            rgmin_eigen_kind_t::RGMIN_EIGEN_PRIMME,
            rgmin_eigen_kind_t::RGMIN_EIGEN_LIBKRYLOV,
            rgmin_eigen_kind_t::RGMIN_EIGEN_SLEPC,
        ] {
            let manifold = rgmin_manifold_rigid_quotient(3, 0);
            let mut point = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.2, 0.8, 0.1];
            let mut seed = [0.2, 0.1, -0.3, 0.4, 0.0, 0.2, 0.1, 0.3, 0.2];
            let mut mode = [7.0; 9];
            let xt = unsafe { rgmin_tensor_borrow_cpu_f64(point.as_mut_ptr(), 9) };
            let st = unsafe { rgmin_tensor_borrow_cpu_f64(seed.as_mut_ptr(), 9) };
            let mt = unsafe { rgmin_tensor_borrow_cpu_f64(mode.as_mut_ptr(), 9) };
            let mut params = rgmin_eigen_params_default();
            params.kind = kind as i32;
            let mut result = rgmin_lowest_mode_t {
                value: 7.0,
                actions: 7,
            };
            let status = unsafe {
                rgmin_lowest_eigenpair_on_manifold(
                    manifold,
                    Some(diagonal_hvp),
                    std::ptr::null_mut(),
                    xt,
                    st,
                    mt,
                    &params,
                    std::ptr::null(),
                    &mut result,
                )
            };
            unsafe {
                rgmin_tensor_free(xt);
                rgmin_tensor_free(st);
                rgmin_tensor_free(mt);
                rgmin_manifold_free(manifold);
            }
            assert_eq!(status, rgmin_status_t::RGMIN_INVALID_PARAMETER);
            assert_eq!(mode, [7.0; 9]);
            assert_eq!((result.value, result.actions), (7.0, 7));
        }
    }

    #[test]
    fn block_entry_traps_a_panic_and_writes_nothing() {
        let manifold = rgmin_manifold_rigid_quotient(3, 0);
        let mut point = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.2, 0.8, 0.1];
        let mut seed = [
            0.2, 0.1, -0.3, 0.4, 0.0, 0.2, 0.1, 0.3, 0.2, 0.5, 0.0, 0.1, 0.3, 0.2, 0.4, 0.1, 0.1,
            0.2,
        ];
        let mut modes = [7.0; 18];
        let mut values = [7.0; 2];
        let mut pairs = [rgmin_eigenpair_ex_t {
            value: 7.0,
            actions: 7,
            residual: 7.0,
            converged: 7,
        }; 2];
        let xt = unsafe { rgmin_tensor_borrow_cpu_f64(point.as_mut_ptr(), 9) };
        let st = unsafe { rgmin_tensor_borrow_cpu_f64(seed.as_mut_ptr(), 18) };
        let mt = unsafe { rgmin_tensor_borrow_cpu_f64(modes.as_mut_ptr(), 18) };
        let vt = unsafe { rgmin_tensor_borrow_cpu_f64(values.as_mut_ptr(), 2) };
        let mut params = rgmin_eigen_params_default();
        params.kind = rgmin_eigen_kind_t::RGMIN_EIGEN_LOBPCG as i32;
        let status = {
            let _armed = PanicGuard::armed();
            unsafe {
                rgmin_lowest_eigenpairs_projected(
                    manifold,
                    Some(diagonal_hvp),
                    std::ptr::null_mut(),
                    None,
                    std::ptr::null_mut(),
                    xt,
                    st,
                    mt,
                    vt,
                    &params,
                    std::ptr::null(),
                    pairs.as_mut_ptr(),
                    2,
                )
            }
        };
        unsafe {
            rgmin_tensor_free(xt);
            rgmin_tensor_free(st);
            rgmin_tensor_free(mt);
            rgmin_tensor_free(vt);
            rgmin_manifold_free(manifold);
        }
        assert_eq!(status, rgmin_status_t::RGMIN_INTERNAL_ERROR);
        assert!(last_error().ends_with("panicked"), "{}", last_error());
        assert_eq!(modes, [7.0; 18]);
        assert_eq!(values, [7.0; 2]);
        for pair in pairs {
            assert_eq!((pair.value, pair.actions), (7.0, 7));
            assert_eq!((pair.residual, pair.converged), (7.0, 7));
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum BlockEntry {
        Plain,
        Extended,
        Projected,
    }

    #[derive(Clone, Copy, Debug)]
    enum BadModes {
        ShortRank1,
        LongRank1,
        WrongRank2,
    }

    // `values_out` is valid and the solve succeeds, so only `modes_out`
    // can refuse the call. The refusal has to come before any output is
    // written: the buffers, the pair records and the error text are the
    // three things a host looks at after a failed call.
    fn refused_modes_leave_every_output_untouched(entry: BlockEntry, bad: BadModes) {
        let mut point = [0.0, 1.0];
        let mut seed = [0.3, 0.9];
        let mut modes = [7.0; 3];
        let mut values = [7.0];
        let sentinel = rgmin_eigenpair_ex_t {
            value: 7.0,
            actions: 7,
            residual: 7.0,
            converged: 7,
        };
        let mut pair_ex = [sentinel];
        let mut pair = [rgmin_eigenpair_t {
            value: 7.0,
            actions: 7,
        }];
        let xt = unsafe { rgmin_tensor_borrow_cpu_f64(point.as_mut_ptr(), 2) };
        let st = unsafe { rgmin_tensor_borrow_cpu_f64(seed.as_mut_ptr(), 2) };
        let vt = unsafe { rgmin_tensor_borrow_cpu_f64(values.as_mut_ptr(), 1) };
        let mt = match bad {
            BadModes::ShortRank1 => unsafe { rgmin_tensor_borrow_cpu_f64(modes.as_mut_ptr(), 1) },
            BadModes::LongRank1 => unsafe { rgmin_tensor_borrow_cpu_f64(modes.as_mut_ptr(), 3) },
            BadModes::WrongRank2 => unsafe { borrow_f64_matrix(modes.as_mut_ptr(), 1, 2) },
        };
        let mut params = rgmin_eigen_params_default();
        params.kind = rgmin_eigen_kind_t::RGMIN_EIGEN_LOBPCG as i32;
        params.nev = 1;
        let hvp = Some(diagonal_hvp as rgmin_hvp_fn);
        let status = unsafe {
            match entry {
                BlockEntry::Plain => rgmin_lowest_eigenpairs(
                    hvp,
                    std::ptr::null_mut(),
                    xt,
                    st,
                    mt,
                    vt,
                    &params,
                    std::ptr::null(),
                    pair.as_mut_ptr(),
                    1,
                ),
                BlockEntry::Extended => rgmin_lowest_eigenpairs_ex(
                    hvp,
                    std::ptr::null_mut(),
                    None,
                    std::ptr::null_mut(),
                    xt,
                    st,
                    mt,
                    vt,
                    &params,
                    std::ptr::null(),
                    pair_ex.as_mut_ptr(),
                    1,
                ),
                BlockEntry::Projected => rgmin_lowest_eigenpairs_projected(
                    std::ptr::null(),
                    hvp,
                    std::ptr::null_mut(),
                    None,
                    std::ptr::null_mut(),
                    xt,
                    st,
                    mt,
                    vt,
                    &params,
                    std::ptr::null(),
                    pair_ex.as_mut_ptr(),
                    1,
                ),
            }
        };
        unsafe {
            rgmin_tensor_free(xt);
            rgmin_tensor_free(st);
            rgmin_tensor_free(mt);
            rgmin_tensor_free(vt);
        }
        let case = format!("{entry:?} {bad:?}");
        assert_eq!(status, rgmin_status_t::RGMIN_INVALID_PARAMETER, "{case}");
        assert!(
            last_error().contains("modes_out"),
            "{case}: {}",
            last_error()
        );
        assert_eq!(values, [7.0], "{case}: values_out was written");
        assert_eq!(modes, [7.0; 3], "{case}: modes_out was written");
        assert_eq!(point, [0.0, 1.0], "{case}");
        assert_eq!(seed, [0.3, 0.9], "{case}");
        assert_eq!((pair[0].value, pair[0].actions), (7.0, 7), "{case}");
        let after = pair_ex[0];
        assert_eq!((after.value, after.actions), (7.0, 7), "{case}");
        assert_eq!((after.residual, after.converged), (7.0, 7), "{case}");
    }

    fn assert_every_bad_modes_shape_is_refused_first(entry: BlockEntry) {
        for bad in [
            BadModes::ShortRank1,
            BadModes::LongRank1,
            BadModes::WrongRank2,
        ] {
            refused_modes_leave_every_output_untouched(entry, bad);
        }
    }

    #[test]
    fn lowest_eigenpairs_validates_modes_before_writing_values() {
        assert_every_bad_modes_shape_is_refused_first(BlockEntry::Plain);
    }

    #[test]
    fn lowest_eigenpairs_ex_validates_modes_before_writing_values() {
        assert_every_bad_modes_shape_is_refused_first(BlockEntry::Extended);
    }

    #[test]
    fn lowest_eigenpairs_projected_validates_modes_before_writing_values() {
        assert_every_bad_modes_shape_is_refused_first(BlockEntry::Projected);
    }
}

#[cfg(test)]
mod guard_tests {
    use super::*;

    #[test]
    fn a_panic_behind_the_boundary_becomes_an_internal_error() {
        let status = guarded("rgmin_minimize_rcg", || panic!("boom"));
        assert_eq!(status, rgmin_status_t::RGMIN_INTERNAL_ERROR);
        let text = unsafe { std::ffi::CStr::from_ptr(rgmin_last_error()) }
            .to_string_lossy()
            .into_owned();
        assert_eq!(text, "rgmin_minimize_rcg: panic");
    }

    #[test]
    fn a_body_that_returns_passes_its_status_through() {
        let status = guarded("rgmin_minimize_rcg", || {
            rgmin_status_t::RGMIN_INVALID_PARAMETER
        });
        assert_eq!(status, rgmin_status_t::RGMIN_INVALID_PARAMETER);
    }
}

#[cfg(test)]
mod conjugacy_abi_tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn scg_params_layout_is_five_doubles_then_i32() {
        assert_eq!(size_of::<rgmin_conjugacy_t>(), 4);
        assert_eq!(size_of::<rgmin_highs_solver_t>(), 4);
        assert_eq!(size_of::<rgmin_highs_crossover_t>(), 4);
        assert_eq!(size_of::<rgmin_scg_params_t>(), 48);
        assert_eq!(offset_of!(rgmin_scg_params_t, sigma0), 0);
        assert_eq!(offset_of!(rgmin_scg_params_t, lambda), 8);
        assert_eq!(offset_of!(rgmin_scg_params_t, lambda_limit), 16);
        assert_eq!(offset_of!(rgmin_scg_params_t, tol_sol), 24);
        assert_eq!(offset_of!(rgmin_scg_params_t, tol_func), 32);
        assert_eq!(offset_of!(rgmin_scg_params_t, conjugacy), 40);
    }

    #[test]
    fn eigenpair_ex_extends_the_minor_39_record() {
        assert_eq!(offset_of!(rgmin_eigenpair_t, value), 0);
        assert_eq!(offset_of!(rgmin_eigenpair_t, actions), 8);
        assert_eq!(size_of::<rgmin_eigenpair_t>(), 16);
        assert_eq!(offset_of!(rgmin_eigenpair_ex_t, value), 0);
        assert_eq!(offset_of!(rgmin_eigenpair_ex_t, actions), 8);
        assert_eq!(offset_of!(rgmin_eigenpair_ex_t, residual), 16);
        assert_eq!(offset_of!(rgmin_eigenpair_ex_t, converged), 24);
        assert_eq!(size_of::<rgmin_eigenpair_ex_t>(), 32);
    }

    #[test]
    fn eigen_params_layout_is_i32_then_three_u32_then_f64() {
        assert_eq!(size_of::<rgmin_eigen_kind_t>(), 4);
        assert_eq!(size_of::<rgmin_eigen_params_t>(), 24);
        assert_eq!(offset_of!(rgmin_eigen_params_t, kind), 0);
        assert_eq!(offset_of!(rgmin_eigen_params_t, nev), 4);
        assert_eq!(offset_of!(rgmin_eigen_params_t, krylov), 8);
        assert_eq!(offset_of!(rgmin_eigen_params_t, max_iter), 12);
        assert_eq!(offset_of!(rgmin_eigen_params_t, tol), 16);
        assert_eq!(rgmin_eigen_kind_t::RGMIN_EIGEN_LANCZOS as i32, 0);
        assert_eq!(rgmin_eigen_kind_t::RGMIN_EIGEN_EIGENEXA as i32, 13);
        assert_eq!(rgmin_eigen_kind_t::RGMIN_EIGEN_DIMER as i32, 14);
    }

    #[test]
    fn conjugacy_from_c_is_dest_leaf_order() {
        assert_eq!(conjugacy_from_c(0).unwrap(), Conjugacy::FletcherReeves);
        assert_eq!(conjugacy_from_c(1).unwrap(), Conjugacy::PolakRibiere);
        assert_eq!(conjugacy_from_c(2).unwrap(), Conjugacy::HestenesStiefel);
        assert_eq!(conjugacy_from_c(3).unwrap(), Conjugacy::DaiYuan);
        assert_eq!(conjugacy_from_c(4).unwrap(), Conjugacy::ConjugateDescent);
        assert_eq!(conjugacy_from_c(5).unwrap(), Conjugacy::HagerZhang);
        assert_eq!(conjugacy_from_c(6).unwrap(), Conjugacy::LiuStorey);
        assert_eq!(conjugacy_from_c(7).unwrap(), Conjugacy::FrPr);
        assert_eq!(conjugacy_from_c(8).unwrap(), Conjugacy::PolakRibierePlus);
        assert_ne!(conjugacy_from_c(7).unwrap(), {
            Conjugacy::hybrid(Conjugacy::FletcherReeves, Conjugacy::PolakRibiere, true)
        });
    }

    #[test]
    fn conjugacy_from_c_rejects_unknown_and_method_t_codes() {
        for raw in [-1, 9, 99, 13] {
            assert_eq!(
                conjugacy_from_c(raw),
                Err(rgmin_status_t::RGMIN_INVALID_PARAMETER)
            );
            let msg = unsafe { std::ffi::CStr::from_ptr(rgmin_last_error()) };
            assert!(
                msg.to_string_lossy().contains("conjugacy"),
                "last_error for {raw}: {msg:?}"
            );
        }
    }
}

// --- 0.5.2 surface joined at ABI minor 40. Minor 39 is rgmin_lowest_eigenpairs. ---

pub const RGMIN_PRECON_NONE: u32 = 0;
/// Packwood exponential metric.
pub const RGMIN_PRECON_EXP: u32 = 1;
/// Lindh model Hessian.
pub const RGMIN_PRECON_LINDH: u32 = 2;
/// Bonded metric.
pub const RGMIN_PRECON_FF: u32 = 3;
/// [`crate::select_precon`].
pub const RGMIN_PRECON_AUTO: u32 = 4;

/// Periodic bulk, for [`rgmin_precon_t::geometry_kind`].
pub const RGMIN_GEOM_BULK: i32 = 0;
/// Slab or surface.
pub const RGMIN_GEOM_SURFACE: i32 = 1;
/// Isolated molecule.
pub const RGMIN_GEOM_MOLECULE: i32 = 2;
/// Finite cluster.
pub const RGMIN_GEOM_CLUSTER: i32 = 3;

/// One description of every geometry preconditioner. ABI minor 32.
///
/// `struct_size` is `sizeof` on the caller side. A shorter value is
/// rejected. Bytes past the fields this build knows are ignored.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct rgmin_precon_t {
    /// `sizeof(rgmin_precon_t)` as the caller compiled it.
    pub struct_size: u32,
    /// [`RGMIN_PRECON_NONE`] through [`RGMIN_PRECON_AUTO`].
    pub kind: u32,
    /// Diagonal stabilization. NaN or <= 0 selects the default.
    pub c_stab: f64,
    /// Energy scale. NaN or <= 0 leaves it to the session, see
    /// [`rgmin_solver_set_precon`].
    pub mu: f64,
    /// Cutoff. NaN or <= 0 leaves the cutoff open.
    pub r_cut: f64,
    /// Orthorhombic lengths. A component <= 0 leaves that axis open.
    /// [`rgmin_solver_set_precon_lattice`] takes other cells.
    pub cell: [f64; 3],
    /// Atomic numbers, length `natoms`. Lindh and AUTO.
    pub numbers: *const i32,
    /// Free atoms. Lindh and AUTO require `3 * natoms == dim`.
    pub natoms: usize,
    /// Ghost atomic numbers, length `nghost`.
    pub ghost_z: *const i32,
    /// Ghost coordinates, length `3 * nghost`.
    pub ghost_pos: *const f64,
    /// Frozen atoms.
    pub nghost: usize,
    /// Exp neighbour index, length `npairs`.
    pub nbr_i: *const usize,
    /// Exp neighbour index, length `npairs`.
    pub nbr_j: *const usize,
    /// Distance of each entry, which is then one image of a pair. Null
    /// measures every pair at the point of a step, to its nearest image in
    /// the cell.
    pub nbr_r: *const f64,
    /// Exp pairs.
    pub npairs: usize,
    /// Free atom bonded to a frozen atom.
    pub anchor_i: *const usize,
    /// Distance of that bond.
    pub anchor_r: *const f64,
    /// Anchor bonds.
    pub nanchor: usize,
    /// Exp exponent A. NaN or <= 0 selects 3.
    pub exp_a: f64,
    /// Harmonic bonds.
    pub bonds: *const rgmin_bond_t,
    /// Bond count.
    pub nbonds: usize,
    /// Harmonic angles.
    pub angles: *const rgmin_angle_t,
    /// Angle count.
    pub nangles: usize,
    /// Nonzero adds the torsions of the Lindh metric. [`rgmin_precon_init`]
    /// sets 1.
    pub dihedrals: i32,
    /// [`RGMIN_GEOM_BULK`] and the three companions. AUTO only.
    pub geometry_kind: i32,
}

/// Optional SCG policies, separate from the stable parameter record.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rgmin_scg_options_t {
    /// Literal [`rgmin_scg_step_tolerance_t`]. Unknown values are rejected.
    pub step_tolerance: i32,
}

/// Accepted-step SCG convergence rule.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum rgmin_scg_step_tolerance_t {
    RGMIN_SCG_ABSOLUTE_INFINITY = 0,
    RGMIN_SCG_RELATIVE_EUCLIDEAN = 1,
}

/// Optional backend settings, separate from the stable base parameters.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rgmin_eigen_options_t {
    /// ChASE filter degree. Zero selects the backend default.
    pub degree: u32,
    /// ChASE extra search dimensions. Zero selects the backend default.
    pub extra: u32,
}

/// Null is [`rgmin_scg_params_t::default`].
fn scg_params_from_c(
    raw: *const rgmin_scg_params_t,
) -> Result<(ScgParams, Conjugacy), rgmin_status_t> {
    let p = unsafe { raw.as_ref() }.copied().unwrap_or_default();
    let conjugacy = conjugacy_from_c(p.conjugacy)?;
    Ok((
        ScgParams {
            sigma0: p.sigma0,
            lambda: p.lambda,
            lambda_limit: p.lambda_limit,
            tol_sol: p.tol_sol,
            tol_func: p.tol_func,
        },
        conjugacy,
    ))
}

/// Null is [`rgmin_scg_options_t::default`].
fn scg_options_from_c(raw: *const rgmin_scg_options_t) -> Result<ScgOptions, rgmin_status_t> {
    let options = unsafe { raw.as_ref() }.copied().unwrap_or_default();
    let step_tolerance = match options.step_tolerance {
        0 => ScgStepTolerance::AbsoluteInfinity,
        1 => ScgStepTolerance::RelativeEuclidean,
        other => {
            set_last_error(&format!(
                "rgmin_minimize_scg: unknown step tolerance {other}"
            ));
            return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
        }
    };
    Ok(ScgOptions { step_tolerance })
}

/// Null leaves the ChASE settings of `params` as they are.
fn apply_eigen_options(params: &mut EigenParams, raw: *const rgmin_eigen_options_t) {
    if let Some(options) = unsafe { raw.as_ref() } {
        params.degree = options.degree as usize;
        params.extra = options.extra as usize;
    }
}

/// Lowest Hessian eigenpair with separate optional backend settings.
/// Matrix-free backends ignore the ChASE degree and extra dimensions.
/// A null options pointer selects the backend defaults.
///
/// # Safety
/// The tensor and callback requirements are those of [`rgmin_lowest_eigenpair`].
/// Non-null parameter and options pointers refer to their declared C records.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_lowest_eigenpair_with_options(
    hvp: Option<rgmin_hvp_fn>,
    user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    seed: *const DLManagedTensorVersioned,
    mode_out: *mut DLManagedTensorVersioned,
    params: *const rgmin_eigen_params_t,
    options: *const rgmin_eigen_options_t,
    out: *mut rgmin_lowest_mode_t,
) -> rgmin_status_t {
    let Some(hvp) = hvp else {
        set_last_error("rgmin_lowest_eigenpair: null hvp");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    };
    if out.is_null() {
        set_last_error("rgmin_lowest_eigenpair: null out");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let xs = match cpu_f64_slice(x, "x") {
        Ok(s) => s,
        Err(st) => return st,
    };
    let seed_s = match cpu_f64_slice(seed, "seed") {
        Ok(s) => s,
        Err(st) => return st,
    };
    let x_arr = Array1::from(xs.to_vec());
    let seed_arr = Array1::from(seed_s.to_vec());
    let mode_s = match cpu_f64_slice_mut(mode_out, "mode_out") {
        Ok(s) => s,
        Err(st) => return st,
    };
    if x_arr.len() != seed_arr.len() || x_arr.len() != mode_s.len() {
        set_last_error("rgmin_lowest_eigenpair: x/seed/mode length mismatch");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let mut typed = match eigen_params_from_c(params) {
        Ok(p) => p,
        Err(st) => return st,
    };
    apply_eigen_options(&mut typed, options);
    let apply = CHvp {
        hvp,
        user,
        failed: None,
    };
    match lowest_mode(&apply, x_arr.view(), seed_arr.view(), &typed) {
        Ok(mode) => {
            mode_s.copy_from_slice(mode.vector.as_slice().unwrap_or(&[]));
            unsafe {
                *out = rgmin_lowest_mode_t {
                    value: mode.value,
                    actions: mode.actions,
                };
            }
            rgmin_status_t::RGMIN_SUCCESS
        }
        Err(e) => status_from_error(&e),
    }
}

/// Møller SCG with an explicit accepted-step convergence rule.
/// A null options pointer selects the absolute infinity-norm rule.
///
/// This symbol reads `ctrl` and writes `out` as layout revision 5.
/// `include/rgmin.h` routes the name to
/// [`rgmin_minimize_scg_with_options_sized`].
///
/// # Safety
/// The tensor and callback requirements are those of [`rgmin_minimize_scg`].
/// A non-null options pointer refers to an initialized C options record.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_minimize_scg_with_options(
    eval: Option<rgmin_eval_fn>,
    grad: Option<rgmin_grad_fn>,
    curv: Option<rgmin_curv_fn>,
    user: *mut c_void,
    x: *mut DLManagedTensorVersioned,
    ctrl: *const rgmin_control_t,
    params: *const rgmin_scg_params_t,
    options: *const rgmin_scg_options_t,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    unsafe {
        rgmin_minimize_scg_with_options_sized(
            eval,
            grad,
            curv,
            user,
            x,
            ctrl,
            RGMIN_CONTROL_REVISION5_SIZE,
            params,
            options,
            out,
        )
    }
}

/// [`rgmin_minimize_scg_with_options`] for a caller that states
/// `sizeof(rgmin_control_t)` as `ctrl_size`, read as in
/// [`rgmin_minimize_opts_sized`]. Null `options` is the absolute
/// infinity-norm rule. ABI minor 55.
///
/// # Safety
/// Same as [`rgmin_minimize_scg_with_options`], with `ctrl` readable for
/// `ctrl_size` bytes and `out` writable for the layout that size names.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_minimize_scg_with_options_sized(
    eval: Option<rgmin_eval_fn>,
    grad: Option<rgmin_grad_fn>,
    curv: Option<rgmin_curv_fn>,
    user: *mut c_void,
    x: *mut DLManagedTensorVersioned,
    ctrl: *const rgmin_control_t,
    ctrl_size: usize,
    params: *const rgmin_scg_params_t,
    options: *const rgmin_scg_options_t,
    out: *mut rgmin_report_t,
) -> rgmin_status_t {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let eval = match eval {
            Some(f) => f,
            None => {
                set_last_error("rgmin_minimize_scg: eval is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        let grad = match grad {
            Some(f) => f,
            None => {
                set_last_error("rgmin_minimize_scg: grad is NULL");
                return rgmin_status_t::RGMIN_INVALID_PARAMETER;
            }
        };
        if ctrl.is_null() || out.is_null() {
            set_last_error("rgmin_minimize_scg: ctrl/out null");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let (c, layout) = match unsafe { load_control("rgmin_minimize_scg", ctrl, ctrl_size) } {
            Ok(loaded) => loaded,
            Err(status) => return status,
        };
        let init = match cpu_f64_slice_mut(x, "x") {
            Ok(s) => s.to_vec(),
            Err(st) => return st,
        };
        if let Err(status) = reject_non_finite_initial("rgmin_minimize_scg", &init) {
            return status;
        }
        let n = init.len();
        let control = control_from_c(&c);
        let (scg, conjugacy) = match scg_params_from_c(params) {
            Ok(pair) => pair,
            Err(st) => return st,
        };
        let options = match scg_options_from_c(options) {
            Ok(options) => options,
            Err(st) => return st,
        };
        let restart = Restart::Never;
        let obj = ScgFfiOracle {
            inner: c_oracle(eval, grad, user, n),
            curv: curv.map(|f| f as usize),
            user: user as usize,
            scratch: Scratch::new(),
        };
        let mut slot = None;
        let observer = take_observer(&c, n, &mut slot);
        let report = if obj.curv.is_some() {
            minimize_scg_exact_with_options_observed(
                &obj,
                Array1::from(init),
                &control,
                &scg,
                conjugacy,
                restart,
                &options,
                observer,
            )
        } else {
            minimize_scg_with_options_observed(
                &obj.inner,
                Array1::from(init),
                &control,
                &scg,
                conjugacy,
                restart,
                &options,
                observer,
            )
        };
        finish_one_shot(x, out, report, layout)
    })) {
        Ok(s) => s,
        Err(_) => {
            set_last_error("rgmin_minimize_scg: panic");
            rgmin_status_t::RGMIN_INTERNAL_ERROR
        }
    }
}

/// Geometry preconditioner. ABI minor 32.
///
/// Field names that already existed on the old exponential parameters
/// keep those names: `c_stab`, `mu`, `r_cut`. `exp_a` is the old `a`.
/// `cell` replaces the three lattice lengths.
///
/// Morse bonds and FF harmonic torsions are not on this struct. They
/// stay on [`crate::PreconSpec::Ff`]. The torsions of Lindh's model
/// are `dihedrals`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct rgmin_bond_t {
    /// Free-atom index.
    pub i: u32,
    /// Free-atom index.
    pub j: u32,
    /// Harmonic curvature.
    pub k: f64,
}

/// One harmonic angle. `vertex` is the centre atom.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct rgmin_angle_t {
    /// Free-atom index.
    pub i: u32,
    /// Free-atom index of the vertex.
    pub vertex: u32,
    /// Free-atom index.
    pub k: u32,
    /// Harmonic angle curvature.
    pub k_theta: f64,
}

fn precon_blank(kind: u32) -> rgmin_precon_t {
    rgmin_precon_t {
        struct_size: std::mem::size_of::<rgmin_precon_t>() as u32,
        kind,
        c_stab: f64::NAN,
        mu: f64::NAN,
        r_cut: f64::NAN,
        cell: [0.0, 0.0, 0.0],
        numbers: std::ptr::null(),
        natoms: 0,
        ghost_z: std::ptr::null(),
        ghost_pos: std::ptr::null(),
        nghost: 0,
        nbr_i: std::ptr::null(),
        nbr_j: std::ptr::null(),
        nbr_r: std::ptr::null(),
        npairs: 0,
        anchor_i: std::ptr::null(),
        anchor_r: std::ptr::null(),
        nanchor: 0,
        exp_a: f64::NAN,
        bonds: std::ptr::null(),
        nbonds: 0,
        angles: std::ptr::null(),
        nangles: 0,
        dihedrals: 1,
        geometry_kind: 0,
    }
}

/// Fill `p` with defaults for `kind`.
///
/// # Safety
///
/// `p` is null or valid for a write of [`rgmin_precon_t`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_precon_init(p: *mut rgmin_precon_t, kind: u32) {
    if p.is_null() {
        return;
    }
    unsafe { p.write(precon_blank(kind)) };
}

fn load_precon(p: *const rgmin_precon_t) -> Result<rgmin_precon_t, String> {
    if p.is_null() {
        return Err("null params".into());
    }
    // Only the first field is there for certain until its value is known.
    let got = unsafe { (*p).struct_size } as usize;
    if got < size_of::<rgmin_precon_t>() {
        return Err("struct_size is too small".into());
    }
    Ok(unsafe { p.read() })
}

/// The caller's array of `n` entries. `missing` is the complaint about a
/// null pointer, which is good enough for no entries.
///
/// # Safety
/// `ptr` is null or readable for `n` entries.
unsafe fn caller_array<'a, T>(ptr: *const T, n: usize, missing: &str) -> Result<&'a [T], String> {
    if n == 0 {
        Ok(&[])
    } else if ptr.is_null() {
        Err(missing.into())
    } else {
        Ok(unsafe { slice::from_raw_parts(ptr, n) })
    }
}

/// Lattice vectors in rows. `None` for a null pointer.
///
/// # Safety
/// `lattice` is null or readable for 9 numbers.
unsafe fn caller_lattice(lattice: *const f64) -> Option<[[f64; 3]; 3]> {
    let rows = unsafe { lattice.cast::<[[f64; 3]; 3]>().as_ref() };
    rows.copied()
}

/// A metric of the caller without the coordinates.
enum CallerMetric {
    Exp(Neighbours, ExpParams),
    Lindh(Vec<i32>, Vec<crate::Ghost>, crate::LindhParams),
    Ff(Vec<crate::BondTerm>, Vec<crate::AngleTerm>, crate::FfParams),
}

/// The kind [`crate::select_precon`] picks for [`RGMIN_PRECON_AUTO`].
///
/// # Safety
/// `p.numbers` is null or readable for `p.natoms` entries.
unsafe fn selected_kind(
    p: &rgmin_precon_t,
    atoms: usize,
    family: crate::OptimizerFamily,
) -> Result<u32, String> {
    let missing = "AUTO needs one atomic number per free atom";
    if p.natoms != atoms {
        return Err(missing.into());
    }
    let z = unsafe { caller_array(p.numbers, p.natoms, missing) }?;
    let geometry = match p.geometry_kind {
        RGMIN_GEOM_BULK => crate::GeometryKind::Bulk,
        RGMIN_GEOM_SURFACE => crate::GeometryKind::Surface,
        RGMIN_GEOM_MOLECULE => crate::GeometryKind::Molecule,
        RGMIN_GEOM_CLUSTER => crate::GeometryKind::Cluster,
        _ => return Err("unknown geometry_kind".into()),
    };
    let has_ff = p.nbonds > 0 || p.nangles > 0;
    match crate::select_precon(geometry, z, has_ff, family) {
        crate::PreconChoice::Identity => Ok(RGMIN_PRECON_NONE),
        crate::PreconChoice::Exp if p.npairs == 0 && p.nanchor == 0 => {
            Err("AUTO selected Exp and the neighbour list is empty".into())
        }
        crate::PreconChoice::Exp => Ok(RGMIN_PRECON_EXP),
        crate::PreconChoice::Lindh => Ok(RGMIN_PRECON_LINDH),
        crate::PreconChoice::Ff => Ok(RGMIN_PRECON_FF),
    }
}

/// What `p` and `lattice` describe as a metric of `kind` on `atoms` free
/// atoms.
///
/// # Safety
/// Every array of `p` is null or readable for the count beside it.
unsafe fn caller_metric(
    p: &rgmin_precon_t,
    kind: u32,
    lattice: Option<[[f64; 3]; 3]>,
    atoms: usize,
) -> Result<CallerMetric, String> {
    let atom = |i: usize, refusal: &str| {
        if i < atoms {
            Ok(i)
        } else {
            Err(refusal.to_string())
        }
    };
    match kind {
        RGMIN_PRECON_EXP => {
            if p.natoms != 0 && p.natoms != atoms {
                return Err("natoms is not dim / 3".into());
            }
            let indices = |list: *const usize| {
                let list = unsafe { caller_array(list, p.npairs, "null neighbour list") }?;
                let within = |i: &usize| atom(*i, "neighbour index is out of range");
                list.iter().map(within).collect::<Result<Vec<_>, _>>()
            };
            let (i, j) = (indices(p.nbr_i)?, indices(p.nbr_j)?);
            let r = if p.nbr_r.is_null() {
                Vec::new()
            } else {
                unsafe { caller_array(p.nbr_r, p.npairs, "") }?.to_vec()
            };
            let to = unsafe { caller_array(p.anchor_i, p.nanchor, "null anchor list") }?;
            let at = unsafe { caller_array(p.anchor_r, p.nanchor, "null anchor list") }?;
            let anchor = to
                .iter()
                .zip(at)
                .map(|(i, r)| Ok((atom(*i, "anchor index is out of range")?, *r)))
                .collect::<Result<_, String>>()?;
            let params = exp_params_from_precon(p, lattice);
            Ok(CallerMetric::Exp(Neighbours { i, j, r, anchor }, params))
        }
        RGMIN_PRECON_LINDH => {
            if p.natoms != atoms {
                return Err("dimension is not 3 * natoms".into());
            }
            let z = unsafe { caller_array(p.numbers, p.natoms, "null atomic numbers") }?;
            let frozen = unsafe { caller_array(p.ghost_z, p.nghost, "null ghost list") }?;
            let at = p.ghost_pos.cast::<[f64; 3]>();
            let at = unsafe { caller_array(at, p.nghost, "null ghost list") }?;
            let ghosts = frozen
                .iter()
                .zip(at)
                .map(|(z, position)| crate::Ghost {
                    z: *z,
                    position: *position,
                })
                .collect();
            let params = lindh_params_from_precon(p, lattice);
            Ok(CallerMetric::Lindh(z.to_vec(), ghosts, params))
        }
        RGMIN_PRECON_FF => {
            let refusal = "bond index is out of range";
            let bonds = unsafe { caller_array(p.bonds, p.nbonds, "null bond list") }?
                .iter()
                .map(|b| {
                    Ok(crate::BondTerm {
                        i: atom(b.i as usize, refusal)?,
                        j: atom(b.j as usize, refusal)?,
                        k: b.k,
                    })
                })
                .collect::<Result<_, String>>()?;
            let refusal = "angle index is out of range";
            let angles = unsafe { caller_array(p.angles, p.nangles, "null angle list") }?
                .iter()
                .map(|a| {
                    Ok(crate::AngleTerm {
                        i: atom(a.i as usize, refusal)?,
                        vertex: atom(a.vertex as usize, refusal)?,
                        k: atom(a.k as usize, refusal)?,
                        k_theta: a.k_theta,
                    })
                })
                .collect::<Result<_, String>>()?;
            let params = ff_params_from_precon(p, lattice);
            Ok(CallerMetric::Ff(bonds, angles, params))
        }
        _ => Err("unknown kind".into()),
    }
}

fn exp_params_from_precon(p: &rgmin_precon_t, lattice: Option<[[f64; 3]; 3]>) -> ExpParams {
    let mut params = ExpParams::default();
    if let Some(a) = optional_positive(p.exp_a) {
        params.a = a;
    }
    if let Some(c) = optional_positive(p.c_stab) {
        params.c_stab = c;
    }
    params.mu = optional_positive(p.mu);
    params.r_cut = optional_positive(p.r_cut);
    params.lengths = cell_of(p.cell);
    params.cell = lattice;
    params
}

fn lindh_params_from_precon(
    p: &rgmin_precon_t,
    lattice: Option<[[f64; 3]; 3]>,
) -> crate::LindhParams {
    let mut params = crate::LindhParams::default();
    if let Some(c) = optional_positive(p.c_stab) {
        params.c_stab = c;
    }
    params.r_cut = optional_positive(p.r_cut);
    params.mu = optional_positive(p.mu);
    params.lengths = cell_of(p.cell);
    params.cell = lattice;
    params.dihedrals = p.dihedrals != 0;
    params
}

fn ff_params_from_precon(p: &rgmin_precon_t, lattice: Option<[[f64; 3]; 3]>) -> crate::FfParams {
    let mut params = crate::FfParams::default();
    if let Some(c) = optional_positive(p.c_stab) {
        params.c_stab = c;
    }
    params.r_cut = optional_positive(p.r_cut);
    params.mu = optional_positive(p.mu);
    params.lengths = cell_of(p.cell);
    params.cell = lattice;
    params
}

fn rigid_masses<'a>(
    masses: *const f64,
    n_mass: usize,
    n: usize,
) -> Result<&'a [f64], rgmin_status_t> {
    if masses.is_null() || n_mass == 0 {
        Ok(&[])
    } else if n_mass != n / 3 {
        Err(rgmin_status_t::RGMIN_INVALID_PARAMETER)
    } else {
        Ok(unsafe { slice::from_raw_parts(masses, n_mass) })
    }
}

/// Runs one entry point. Its name and the reason of a refusal are left for
/// [`rgmin_last_error`].
fn or_refuse(entry: &str, call: impl FnOnce() -> Result<(), String>) -> rgmin_status_t {
    ffi_status(entry, || match call() {
        Ok(()) => rgmin_status_t::RGMIN_SUCCESS,
        Err(reason) => {
            set_last_error(&format!("{entry}: {reason}"));
            rgmin_status_t::RGMIN_INVALID_PARAMETER
        }
    })
}

/// # Safety
/// As for [`rgmin_solver_set_precon_lattice`].
unsafe fn install_precon(
    solver: *mut rgmin_solver_t,
    params: *const rgmin_precon_t,
    lattice: *const f64,
) -> Result<(), String> {
    let handle = unsafe { solver.as_mut() }.ok_or("null solver")?;
    let session = &mut handle.solver;
    let p = load_precon(params)?;
    let dim = session.dim();
    if dim == 0 || !dim.is_multiple_of(3) {
        return Err("dimension is not a positive multiple of 3".into());
    }
    let atoms = dim / 3;
    let kind = match p.kind {
        RGMIN_PRECON_AUTO => unsafe { selected_kind(&p, atoms, session.optimizer_family()) }?,
        kind => kind,
    };
    if kind == RGMIN_PRECON_NONE {
        session.clear_precon();
        return Ok(());
    }
    let reason = |e: Error| e.to_string();
    match unsafe { caller_metric(&p, kind, caller_lattice(lattice), atoms) }? {
        CallerMetric::Exp(neighbours, params) if neighbours.r.is_empty() => {
            session.set_exp_deferred(ExpState::deferred(neighbours, params).map_err(reason)?);
        }
        // Supplied distances do not need the geometry.
        CallerMetric::Exp(neighbours, params) => {
            let positions = Array1::zeros(dim);
            session
                .set_exp(positions.view(), &neighbours, &params)
                .map_err(reason)?;
        }
        CallerMetric::Lindh(z, ghosts, params) => {
            let state = crate::precon::LindhState::deferred(z, ghosts, &params);
            session.set_lindh_deferred(state.map_err(reason)?);
        }
        CallerMetric::Ff(bonds, angles, params) => {
            let state = crate::precon::FfState::deferred(bonds, angles, params);
            session.set_ff_deferred(state.map_err(reason)?);
        }
    }
    Ok(())
}

/// Install a geometry preconditioner. Its cell is `params->cell`, see
/// [`rgmin_solver_set_precon_lattice`] for one that is not orthorhombic.
///
/// An L-BFGS session in Euclidean coordinates, without distance constraints and
/// without a level set, assembles the matrix at every point it steps from. With
/// `mu` at NaN it takes the energy scale from its last step, and 1 for the
/// first one, which the step cap limits. The metric then costs no evaluation of
/// the objective. Every other session keeps the matrix until an atom has moved
/// half a nearest-neighbour distance. It finds the scale at its first step with
/// one more gradient. See [`crate::Solver::set_precon`].
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
/// `params` is null or a `rgmin_precon_t` the caller initialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_precon(
    solver: *mut rgmin_solver_t,
    params: *const rgmin_precon_t,
) -> rgmin_status_t {
    or_refuse("rgmin_solver_set_precon", || unsafe {
        install_precon(solver, params, std::ptr::null())
    })
}

/// [`rgmin_solver_set_precon`] in any periodic cell. ABI minor 87.
///
/// `lattice` holds three lattice vectors in rows, in the length unit of the
/// coordinates. A row of zeros leaves its axis open. The vectors take the
/// place of `params->cell`, and a call that sets both is refused. Null reads
/// `params->cell`.
///
/// The Lindh metric takes every image of an atom that is close enough. The
/// bonded metric takes the nearest image of the atoms of a term, and the
/// exponential metric does so for a list without distances. The cell is also
/// the period of a probe for the energy scale.
///
/// # Safety
/// `solver` and `params` are those of [`rgmin_solver_set_precon`].
/// `lattice` is null or readable for 9 numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_precon_lattice(
    solver: *mut rgmin_solver_t,
    params: *const rgmin_precon_t,
    lattice: *const f64,
) -> rgmin_status_t {
    or_refuse("rgmin_solver_set_precon_lattice", || unsafe {
        install_precon(solver, params, lattice)
    })
}

/// Model Hessian of a bonded metric at `x`. ABI minor 87.
///
/// `params->kind` is [`RGMIN_PRECON_LINDH`], in eV/Å² for coordinates in Å,
/// or [`RGMIN_PRECON_FF`], in the units of its force constants. The matrix is
/// the metric without `c_stab` and `mu`. It covers the free atoms, and
/// their terms with the ghosts of `params` are in it. `lattice` is the one
/// of [`rgmin_solver_set_precon_lattice`].
///
/// `x` holds `n` coordinates, xyz per atom. `hessian` receives `n * n`
/// numbers by rows. The matrix is symmetric to the last bit. It is a sum of
/// squares, so no eigenvalue is negative beyond rounding. A refusal leaves
/// `hessian` as it is.
///
/// # Safety
/// `params` and `lattice` are those of [`rgmin_solver_set_precon_lattice`].
/// `x` is null or readable for `n` numbers. `hessian` is null or writable
/// for `n * n` numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_precon_hessian(
    params: *const rgmin_precon_t,
    lattice: *const f64,
    x: *const f64,
    n: usize,
    hessian: *mut f64,
) -> rgmin_status_t {
    or_refuse("rgmin_precon_hessian", || {
        let p = load_precon(params)?;
        let no_hessian = "kind is not RGMIN_PRECON_LINDH or RGMIN_PRECON_FF";
        if !matches!(p.kind, RGMIN_PRECON_LINDH | RGMIN_PRECON_FF) {
            return Err(no_hessian.into());
        }
        if x.is_null() || hessian.is_null() {
            return Err("null x or hessian".into());
        }
        if n == 0 || !n.is_multiple_of(3) {
            return Err("n is not a positive multiple of 3".into());
        }
        let size = n.checked_mul(n).ok_or("n * n overflows")?;
        let x = ArrayView1::from(unsafe { slice::from_raw_parts(x, n) });
        let lattice = unsafe { caller_lattice(lattice) };
        let matrix = match unsafe { caller_metric(&p, p.kind, lattice, n / 3) }? {
            CallerMetric::Lindh(z, ghosts, params) => {
                crate::Lindh::hessian(x, &z, &ghosts, &params)
            }
            CallerMetric::Ff(bonds, angles, params) => {
                let terms = crate::FfTerms {
                    bonds: &bonds,
                    angles: &angles,
                    ..Default::default()
                };
                crate::Ff::hessian(x, terms, &params)
            }
            CallerMetric::Exp(..) => return Err(no_hessian.into()),
        };
        let matrix = matrix.map_err(|e| e.to_string())?;
        let out = unsafe { slice::from_raw_parts_mut(hessian, size) };
        for (to, from) in out.iter_mut().zip(&matrix) {
            *to = *from;
        }
        Ok(())
    })
}

/// Drop whichever geometry preconditioner is installed.
///
/// # Safety
///
/// `solver` is null or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_clear_precon(solver: *mut rgmin_solver_t) {
    unsafe { with_solver(solver, |s| s.clear_precon()) };
}

/// Energy scale of the installed geometry preconditioner, as the last step
/// shows it. NaN without one and before a step has given it a scale.
///
/// # Safety
///
/// `solver` is null or a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_precon_scale(solver: *const rgmin_solver_t) -> f64 {
    if solver.is_null() {
        return f64::NAN;
    }
    unsafe { (*solver).solver.precon_scale().unwrap_or(f64::NAN) }
}

/// FIRE schedule of a FIRE session (see [`crate::FireVariant`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum rgmin_fire_variant_t {
    /// The session's FIRE kind with rgmin's parameters.
    RGMIN_FIRE_RGMIN = 0,
    /// FIRE 2.0 as Guénolé et al. 2020 algorithm 2 publishes it.
    RGMIN_FIRE_GUENOLE2020 = 1,
}

/// Select the FIRE schedule; a no-op on a non-FIRE session.
///
/// # Safety
///
/// `solver` must be null or a live handle from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_fire_variant(
    solver: *mut rgmin_solver_t,
    variant: rgmin_fire_variant_t,
) {
    if solver.is_null() {
        return;
    }
    let v = match variant {
        rgmin_fire_variant_t::RGMIN_FIRE_RGMIN => crate::FireVariant::Rgmin,
        rgmin_fire_variant_t::RGMIN_FIRE_GUENOLE2020 => crate::FireVariant::Guenole2020,
    };
    unsafe { (*solver).solver.set_fire_variant(v) };
}

/// Split a quick-min session into atoms `[0, at)` and cell `[at, n)`.
///
/// # Safety
///
/// `solver` must be null or a live handle from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_quickmin_cell(
    solver: *mut rgmin_solver_t,
    at: usize,
) -> rgmin_status_t {
    if solver.is_null() {
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    match unsafe { (*solver).solver.set_quickmin_cell(at) } {
        Ok(()) => rgmin_status_t::RGMIN_SUCCESS,
        Err(_) => rgmin_status_t::RGMIN_INVALID_PARAMETER,
    }
}

/// Quick-min options of a quick-min session (see [`crate::QuickMinOptions`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum rgmin_quickmin_variant_t {
    /// [`crate::QuickMinOptions::rgmin`]: FIRE time step, clamp rescale.
    RGMIN_QUICKMIN_RGMIN = 0,
    /// [`crate::QuickMinOptions::eon`]: fixed time step, no rescale.
    RGMIN_QUICKMIN_EON = 1,
    /// [`crate::QuickMinOptions::per_atom`]: one projection per atom.
    RGMIN_QUICKMIN_PER_ATOM = 2,
}

/// Select the quick-min options; a no-op on any other session. The
/// velocity and the time step restart; the cell split stays.
///
/// # Safety
///
/// `solver` must be null or a live handle from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_quickmin_variant(
    solver: *mut rgmin_solver_t,
    variant: rgmin_quickmin_variant_t,
) {
    if solver.is_null() {
        return;
    }
    let options = match variant {
        rgmin_quickmin_variant_t::RGMIN_QUICKMIN_RGMIN => crate::QuickMinOptions::rgmin(),
        rgmin_quickmin_variant_t::RGMIN_QUICKMIN_EON => crate::QuickMinOptions::eon(),
        rgmin_quickmin_variant_t::RGMIN_QUICKMIN_PER_ATOM => crate::QuickMinOptions::per_atom(),
    };
    unsafe { (*solver).solver.set_quickmin_options(options) };
}

/// Secant probe for unconstrained session nonlinear CG.
/// See [`crate::Solver::set_cg_probe`]. Zero clears the probe. A
/// negative, NaN, or infinite length returns
/// [`rgmin_status_t::RGMIN_INVALID_PARAMETER`] and leaves any installed
/// probe in place. [`rgmin_last_error`] names this function and the
/// value. Status 1 is also a null solver. A successful call clears a
/// stale error. ABI minor 74.
///
/// # Safety
/// `solver` must be null or a live handle from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_cg_probe(
    solver: *mut rgmin_solver_t,
    length: f64,
) -> rgmin_status_t {
    let Some(solver) = (unsafe { solver.as_mut() }) else {
        set_last_error("rgmin_solver_set_cg_probe: null solver");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    };
    if solver.solver.set_cg_probe(length) {
        set_last_error("");
        return rgmin_status_t::RGMIN_SUCCESS;
    }
    set_last_error(&format!("rgmin_solver_set_cg_probe: length {length}"));
    rgmin_status_t::RGMIN_INVALID_PARAMETER
}

/// Set the session's line search (see [`crate::Solver::set_linesearch`]).
///
/// Returns `RGMIN_INVALID_PARAMETER` and leaves the session unchanged
/// when `maxiter` is zero or the constants leave their ranges: Wolfe
/// needs `0 < c1 < c2 < 1`, backtracking `0 < c1 < 1` and
/// `0 < c2 < 1`, Goldstein `0 < c1 < 0.5` and `0 < c2 < 1`, Brent a
/// positive tolerance `c1`.
///
/// # Safety
///
/// `solver` must be null or a live handle from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_linesearch(
    solver: *mut rgmin_solver_t,
    kind: rgmin_linesearch_t,
    c1: f64,
    c2: f64,
    maxiter: usize,
) -> rgmin_status_t {
    if solver.is_null() {
        set_last_error("rgmin_solver_set_linesearch: null solver");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let unit = |v: f64| v > 0.0 && v < 1.0;
    let ls = match kind {
        rgmin_linesearch_t::RGMIN_LINESEARCH_WOLFE if unit(c1) && unit(c2) && c1 < c2 => {
            Some(LineSearch::Wolfe { c1, c2, maxiter })
        }
        rgmin_linesearch_t::RGMIN_LINESEARCH_BACKTRACKING if unit(c1) && unit(c2) => {
            Some(LineSearch::Backtracking {
                c: c1,
                beta: c2,
                maxiter,
            })
        }
        rgmin_linesearch_t::RGMIN_LINESEARCH_GOLDSTEIN if c1 > 0.0 && c1 < 0.5 && unit(c2) => {
            Some(LineSearch::Goldstein {
                c: c1,
                beta: c2,
                maxiter,
            })
        }
        rgmin_linesearch_t::RGMIN_LINESEARCH_BRENT if c1 > 0.0 && c1.is_finite() => {
            Some(LineSearch::Brent { maxiter, tol: c1 })
        }
        _ => None,
    };
    match ls {
        Some(ls) if maxiter > 0 => {
            unsafe { (*solver).solver.set_linesearch(ls) };
            rgmin_status_t::RGMIN_SUCCESS
        }
        _ => {
            set_last_error("rgmin_solver_set_linesearch: constants out of range");
            rgmin_status_t::RGMIN_INVALID_PARAMETER
        }
    }
}

/// Configure approximate Wolfe values for the session's Euclidean line
/// searches under every [`rgmin_accept_t`].
/// Negative or nonfinite relative windows leave the session unchanged.
///
/// # Safety
/// `solver` must be null or a live handle from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_objective_roundoff(
    solver: *mut rgmin_solver_t,
    relative: f64,
) -> rgmin_status_t {
    let Some(solver) = (unsafe { solver.as_mut() }) else {
        set_last_error("rgmin_solver_set_objective_roundoff: null solver");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    };
    if solver.solver.set_objective_roundoff(relative) {
        rgmin_status_t::RGMIN_SUCCESS
    } else {
        set_last_error("rgmin_solver_set_objective_roundoff: invalid relative window");
        rgmin_status_t::RGMIN_INVALID_PARAMETER
    }
}

/// Capped Cartesian L-BFGS takes the geometry step (eOn's L-BFGS with a
/// finite-difference or `sy/yy` initial curvature, resets, and an energy
/// test). Nonzero turns it on. Off, the per-atom cap only clips the
/// two-loop trial. Needs a per-atom cap. Unset, a Wolfe session with an
/// explicit per-atom cap takes this step; off keeps its strong Wolfe
/// search under the cap.
///
/// # Safety
///
/// A non-null `solver` must be a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_geometry_step(solver: *mut rgmin_solver_t, enabled: i32) {
    unsafe { with_solver(solver, |s| s.set_geometry_step(enabled != 0)) };
}

/// `0` off, `1` auto, `2` translation, `3` translation and rotation.
///
/// # Safety
///
/// A non-null `solver` must be a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_rigid_mode(solver: *mut rgmin_solver_t, mode: i32) {
    if solver.is_null() {
        return;
    }
    let Some(mode) = crate::RigidMode::from_i32(mode) else {
        set_last_error("rgmin_solver_set_rigid_mode: mode is not 0, 1, 2, or 3");
        return;
    };
    unsafe { (*solver).solver.set_rigid_mode(mode) };
}

/// Cartesian mass inner product. A raw force leaves this at zero.
///
/// # Safety
///
/// A non-null `solver` must be a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_rigid_mass_metric(
    solver: *mut rgmin_solver_t,
    enabled: i32,
) {
    unsafe { with_solver(solver, |s| s.set_rigid_mass_metric(enabled != 0)) };
}

/// Coordinates store `q_i = sqrt(m_i) x_i`. Not both this and the mass metric.
///
/// # Safety
///
/// A non-null `solver` must be a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_rigid_mass_weighted(
    solver: *mut rgmin_solver_t,
    enabled: i32,
) {
    unsafe { with_solver(solver, |s| s.set_rigid_mass_weighted(enabled != 0)) };
}

/// Periodic axes. A slab is `(1, 1, 0)`.
///
/// # Safety
///
/// A non-null `solver` must be a live session from [`rgmin_solver_create`]; pointer arguments are null or valid for the documented length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_pbc_axes(
    solver: *mut rgmin_solver_t,
    x: i32,
    y: i32,
    z: i32,
) {
    unsafe { with_solver(solver, |s| s.set_pbc_axes(x != 0, y != 0, z != 0)) };
}

/// Length `3N`. A nonzero byte freezes that coordinate. Null or `len == 0` clears it.
///
/// # Safety
///
/// A non-null `solver` must be a live session from [`rgmin_solver_create`]; pointer arguments are null or valid for the documented length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_frozen(
    solver: *mut rgmin_solver_t,
    frozen: *const u8,
    len: usize,
) {
    if solver.is_null() {
        return;
    }
    if frozen.is_null() || len == 0 {
        unsafe { (*solver).solver.set_frozen(&[]) };
        return;
    }
    let slice = unsafe { slice::from_raw_parts(frozen, len) };
    unsafe { (*solver).solver.set_frozen(slice) };
}

/// Broken translations, then broken rotations. The host sets both.
///
/// # Safety
///
/// A non-null `solver` must be a live session from [`rgmin_solver_create`]; pointer arguments are null or valid for the documented length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_broken_axes(
    solver: *mut rgmin_solver_t,
    tx: i32,
    ty: i32,
    tz: i32,
    rx: i32,
    ry: i32,
    rz: i32,
) {
    if solver.is_null() {
        return;
    }
    unsafe {
        (*solver)
            .solver
            .set_broken_axes(tx != 0, ty != 0, tz != 0, rx != 0, ry != 0, rz != 0);
    }
}

/// Alias for [`rgmin_solver_set_trust`].
///
/// # Safety
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_highs_trust(
    solver: *mut rgmin_solver_t,
    radius: f64,
) -> i32 {
    unsafe { rgmin_solver_set_trust(solver, radius) }
}

/// Gr(n,p) for token 8 (Grassmann). A zero dimension clears the shape, and
/// the session then reads Gr(len,1).
///
/// # Safety
/// `solver` must be null or a live handle from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_factor_shape(
    solver: *mut rgmin_solver_t,
    n: usize,
    p: usize,
) {
    unsafe { with_solver(solver, |s| s.set_factor_shape(n, p)) };
}

/// U(n), packed interleaved row-major, length `2 n^2`. Token 23.
///
/// # Safety
/// `solver` must be null or a live handle from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_unitary(solver: *mut rgmin_solver_t, n: usize) {
    unsafe { with_solver(solver, |s| s.set_unitary(n)) };
}

/// Caller-owned Eckart buffers. One per image. Not thread-local.
pub struct rgmin_rigid_workspace_t {
    inner: crate::RigidWorkspace,
}

/// Empty workspace.
///
/// # Safety
///
/// The returned workspace is owned by the caller and released with [`rgmin_rigid_workspace_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_rigid_workspace_new() -> *mut rgmin_rigid_workspace_t {
    Box::into_raw(Box::new(rgmin_rigid_workspace_t {
        inner: crate::RigidWorkspace::new(),
    }))
}

/// Free a workspace from [`rgmin_rigid_workspace_new`].
///
/// # Safety
///
/// `ws` is null or a workspace from [`rgmin_rigid_workspace_new`] that has not been freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_rigid_workspace_free(ws: *mut rgmin_rigid_workspace_t) {
    if !ws.is_null() {
        drop(unsafe { Box::from_raw(ws) });
    }
}

/// Rank of the last project or project-hessian on this workspace.
///
/// # Safety
///
/// `ws` is null or a live workspace from [`rgmin_rigid_workspace_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_rigid_workspace_rank(ws: *const rgmin_rigid_workspace_t) -> usize {
    if ws.is_null() {
        0
    } else {
        unsafe { (*ws).inner.rank() }
    }
}

/// `P v` in place. `n_mass == 0` is unit mass. A null `frozen` is no freeze.
///
/// # Safety
///
/// `ws` is a live workspace from [`rgmin_rigid_workspace_new`]; every pointer argument is null or valid for the documented length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_rigid_project(
    ws: *mut rgmin_rigid_workspace_t,
    v: *mut f64,
    n: usize,
    pos: *const f64,
    masses: *const f64,
    n_mass: usize,
    mode: i32,
    mass_weighted_coords: i32,
    mass_metric: i32,
    pbc_x: i32,
    pbc_y: i32,
    pbc_z: i32,
    frozen: *const u8,
    broken_tx: i32,
    broken_ty: i32,
    broken_tz: i32,
    broken_rx: i32,
    broken_ry: i32,
    broken_rz: i32,
) -> rgmin_status_t {
    if ws.is_null() || v.is_null() || pos.is_null() || n == 0 || !n.is_multiple_of(3) {
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let Some(mode) = crate::RigidMode::from_i32(mode) else {
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    };
    let mass = match rigid_masses(masses, n_mass, n) {
        Ok(m) => m,
        Err(st) => return st,
    };
    let v = unsafe { slice::from_raw_parts_mut(v, n) };
    let pos = unsafe { slice::from_raw_parts(pos, n) };
    let frozen = if frozen.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(frozen, n) })
    };
    let req = crate::RigidRequest {
        pos,
        masses: if mass.is_empty() { None } else { Some(mass) },
        mass_weighted_coords: mass_weighted_coords != 0,
        mass_metric: mass_metric != 0 && mass_weighted_coords == 0,
        mode,
        pbc: [pbc_x != 0, pbc_y != 0, pbc_z != 0],
        frozen,
        broken_translation: [broken_tx != 0, broken_ty != 0, broken_tz != 0],
        broken_rotation: [broken_rx != 0, broken_ry != 0, broken_rz != 0],
    };
    match unsafe { (*ws).inner.project(v, &req) } {
        Ok(()) => rgmin_status_t::RGMIN_SUCCESS,
        Err(err) => {
            set_last_error(&err.to_string());
            rgmin_status_t::RGMIN_INVALID_PARAMETER
        }
    }
}

/// Replace row-major `H` (`n * n`) with `P H P`.
///
/// # Safety
///
/// `ws` is a live workspace from [`rgmin_rigid_workspace_new`]; every pointer argument is null or valid for the documented length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_rigid_project_hessian(
    ws: *mut rgmin_rigid_workspace_t,
    h: *mut f64,
    n: usize,
    pos: *const f64,
    masses: *const f64,
    n_mass: usize,
    mode: i32,
    mass_weighted_coords: i32,
    mass_metric: i32,
    pbc_x: i32,
    pbc_y: i32,
    pbc_z: i32,
    frozen: *const u8,
    broken_tx: i32,
    broken_ty: i32,
    broken_tz: i32,
    broken_rx: i32,
    broken_ry: i32,
    broken_rz: i32,
) -> rgmin_status_t {
    if ws.is_null() || h.is_null() || pos.is_null() || n == 0 || !n.is_multiple_of(3) {
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let Some(mode) = crate::RigidMode::from_i32(mode) else {
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    };
    let mass = match rigid_masses(masses, n_mass, n) {
        Ok(m) => m,
        Err(st) => return st,
    };
    let h = unsafe { slice::from_raw_parts_mut(h, n * n) };
    let pos = unsafe { slice::from_raw_parts(pos, n) };
    let frozen = if frozen.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(frozen, n) })
    };
    let req = crate::RigidRequest {
        pos,
        masses: if mass.is_empty() { None } else { Some(mass) },
        mass_weighted_coords: mass_weighted_coords != 0,
        mass_metric: mass_metric != 0 && mass_weighted_coords == 0,
        mode,
        pbc: [pbc_x != 0, pbc_y != 0, pbc_z != 0],
        frozen,
        broken_translation: [broken_tx != 0, broken_ty != 0, broken_tz != 0],
        broken_rotation: [broken_rx != 0, broken_ry != 0, broken_rz != 0],
    };
    match unsafe { (*ws).inner.project_hessian(h, &req) } {
        Ok(()) => rgmin_status_t::RGMIN_SUCCESS,
        Err(err) => {
            set_last_error(&err.to_string());
            rgmin_status_t::RGMIN_INVALID_PARAMETER
        }
    }
}

/// Horn / Coutsias alignment. Any periodic axis skips the rotation.
/// Writes the RMSD when `rmsd` is non-null.
///
/// # Safety
///
/// Every pointer argument is null or valid for the documented length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_rigid_align(
    mobile: *mut f64,
    reference: *const f64,
    n: usize,
    masses: *const f64,
    n_mass: usize,
    pbc_x: i32,
    pbc_y: i32,
    pbc_z: i32,
    rmsd: *mut f64,
) -> rgmin_status_t {
    if mobile.is_null() || reference.is_null() || n == 0 || !n.is_multiple_of(3) {
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let mass = match rigid_masses(masses, n_mass, n) {
        Ok(m) => m,
        Err(st) => return st,
    };
    let mobile = unsafe { slice::from_raw_parts_mut(mobile, n) };
    let reference = unsafe { slice::from_raw_parts(reference, n) };
    let value = crate::align_rigid(
        mobile,
        reference,
        if mass.is_empty() { None } else { Some(mass) },
        [pbc_x != 0, pbc_y != 0, pbc_z != 0],
    );
    if !rmsd.is_null() {
        unsafe { *rmsd = value };
    }
    rgmin_status_t::RGMIN_SUCCESS
}

/// Drop only the cached evaluation (`Solver::forget_evaluation`): the
/// next step evaluates the objective at the current `x`, and the method
/// memory, the step scale and the acceptance window stay. For a host
/// whose oracle changes between steps at the same point, such as a
/// min-mode effective gradient after the mode moves or a band that arms
/// its climbing image. ABI minor 28.
///
/// # Safety
///
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_forget_evaluation(solver: *mut rgmin_solver_t) {
    unsafe { with_solver(solver, |s| s.forget_evaluation()) };
}

/// Opt-in L-BFGS NEB guards (`Solver::set_lbfgs_neb_guards`): distance,
/// angle and curvature resets of the pair memory, and an empty-memory
/// scale of 0.01. Nonzero enables them; zero restores scale one. Other
/// methods ignore the setting. ABI minor 28.
///
/// # Safety
///
/// `solver` is null or a live session from [`rgmin_solver_create`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_solver_set_lbfgs_neb_guards(
    solver: *mut rgmin_solver_t,
    enabled: i32,
) {
    unsafe { with_solver(solver, |s| s.set_lbfgs_neb_guards(enabled != 0)) };
}

fn optional_positive(v: f64) -> Option<f64> {
    if v.is_finite() && v > 0.0 {
        Some(v)
    } else {
        None
    }
}

fn cell_of(cell: [f64; 3]) -> Option<[f64; 3]> {
    if cell.iter().any(|v| v.is_finite() && *v > 0.0) {
        Some(cell)
    } else {
        None
    }
}

/// One pair from [`rgmin_lowest_eigenpairs`]. `actions` is the product
/// count of the whole solve. ABI minor 39.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rgmin_eigenpair_t {
    /// Ritz value.
    pub value: f64,
    /// Hessian-vector products used by the solve.
    pub actions: usize,
}

/// One pair from [`rgmin_lowest_eigenpairs_ex`]. The first two fields
/// match [`rgmin_eigenpair_t`]. `residual` is `||Hv − θv||₂` and
/// `converged` is 1 when that residual met the tolerance. ABI minor 42.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rgmin_eigenpair_ex_t {
    /// Ritz value.
    pub value: f64,
    /// Hessian-vector products used by the solve.
    pub actions: usize,
    /// `||Hv − θv||₂` for this pair.
    pub residual: f64,
    /// 1 when `residual` met the tolerance, otherwise 0.
    pub converged: i32,
}

fn cpu_dl<'a>(
    tensor: *const DLManagedTensorVersioned,
    name: &str,
) -> Result<&'a DLTensor, rgmin_status_t> {
    if tensor.is_null() {
        set_last_error(&format!("{name}: null tensor"));
        return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
    }
    let managed = unsafe { &*tensor };
    if managed.version.major != 1 || managed.version.minor != 0 {
        set_last_error(&format!(
            "{name}: unsupported DLPack version {}.{}",
            managed.version.major, managed.version.minor
        ));
        return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
    }
    let dl = &managed.dl_tensor;
    if dl.device.device_type != DLDeviceType::kDLCPU {
        set_last_error(&format!(
            "{name}: device {:?} not supported in this build (CPU only)",
            dl.device.device_type as i32
        ));
        return Err(rgmin_status_t::RGMIN_UNSUPPORTED_DEVICE);
    }
    if dl.dtype.code != DLDataTypeCode::kDLFloat
        || dl.dtype.bits != 64
        || dl.dtype.lanes != 1
        || dl.shape.is_null()
        || dl.data.is_null()
        || dl.ndim < 1
    {
        set_last_error(&format!("{name}: need an f64 DLPack tensor"));
        return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
    }
    Ok(dl)
}

fn block_strides(
    dl: &DLTensor,
    n: usize,
    k: usize,
    name: &str,
) -> Result<(isize, isize), rgmin_status_t> {
    let shape = unsafe { slice::from_raw_parts(dl.shape, dl.ndim as usize) };
    if shape.iter().any(|dim| *dim < 0) {
        set_last_error(&format!("{name}: negative dimension"));
        return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
    }
    let strides = if dl.strides.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(dl.strides, dl.ndim as usize) })
    };
    if let Some(strides) = strides
        && strides.iter().any(|stride| *stride < 0)
    {
        set_last_error(&format!("{name}: negative stride"));
        return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
    }
    if dl.ndim == 1 {
        let len = shape[0] as usize;
        let expect = match n.checked_mul(k) {
            Some(expect) => expect,
            None => {
                set_last_error(&format!("{name}: block is too large"));
                return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
            }
        };
        if len != expect {
            set_last_error(&format!("{name}: length {len} is not n*k = {expect}"));
            return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
        }
        if let Some(strides) = strides
            && strides[0] != 1
        {
            set_last_error(&format!("{name}: non-unit stride"));
            return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
        }
        return Ok((k as isize, 1));
    }
    if dl.ndim == 2 {
        if shape[0] as usize != n || shape[1] as usize != k {
            set_last_error(&format!(
                "{name}: shape ({}, {}) is not ({n}, {k})",
                shape[0], shape[1]
            ));
            return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
        }
        let row = strides.map_or(k as i64, |s| s[0]);
        let col = strides.map_or(1, |s| s[1]);
        return Ok((row as isize, col as isize));
    }
    set_last_error(&format!("{name}: need rank 1 or rank 2"));
    Err(rgmin_status_t::RGMIN_INVALID_PARAMETER)
}

fn f64_base(dl: &DLTensor) -> *const f64 {
    unsafe { (dl.data as *const u8).add(dl.byte_offset as usize).cast() }
}

fn read_block(
    tensor: *const DLManagedTensorVersioned,
    n: usize,
    k: usize,
    name: &str,
) -> Result<Array2<f64>, rgmin_status_t> {
    let dl = cpu_dl(tensor, name)?;
    let (row_stride, col_stride) = block_strides(dl, n, k, name)?;
    let base = f64_base(dl);
    let mut out = Array2::zeros((n, k));
    for i in 0..n {
        for j in 0..k {
            let offset = (i as isize * row_stride + j as isize * col_stride) as usize;
            let value = unsafe { *base.add(offset) };
            out[(i, j)] = value;
        }
    }
    Ok(out)
}

/// The checks [`write_block`] makes, without a write. A caller with more
/// than one output runs this on each of them before it writes any.
fn check_block(
    tensor: *const DLManagedTensorVersioned,
    n: usize,
    k: usize,
    name: &str,
) -> Result<(), rgmin_status_t> {
    let dl = cpu_dl(tensor, name)?;
    block_strides(dl, n, k, name).map(|_| ())
}

fn write_block(
    tensor: *mut DLManagedTensorVersioned,
    block: &Array2<f64>,
    name: &str,
) -> Result<(), rgmin_status_t> {
    let (n, k) = block.dim();
    let dl = cpu_dl(tensor.cast(), name)?;
    let (row_stride, col_stride) = block_strides(dl, n, k, name)?;
    let base = f64_base(dl) as *mut f64;
    for i in 0..n {
        for j in 0..k {
            let offset = (i as isize * row_stride + j as isize * col_stride) as usize;
            unsafe { *base.add(offset) = block[(i, j)] };
        }
    }
    Ok(())
}

unsafe fn borrow_f64_matrix(data: *mut f64, n: usize, m: usize) -> *mut DLManagedTensorVersioned {
    struct Ctx {
        shape: [i64; 2],
        strides: [i64; 2],
    }

    unsafe extern "C" fn deleter(ptr: *mut DLManagedTensorVersioned) {
        if ptr.is_null() {
            return;
        }
        let ctx = unsafe { (*ptr).manager_ctx.cast::<Ctx>() };
        if !ctx.is_null() {
            drop(unsafe { Box::from_raw(ctx) });
        }
        drop(unsafe { Box::from_raw(ptr) });
    }

    let ctx = Box::into_raw(Box::new(Ctx {
        shape: [n as i64, m as i64],
        strides: [m as i64, 1],
    }));
    let dl_tensor = DLTensor {
        data: data.cast(),
        device: DLDevice {
            device_type: DLDeviceType::kDLCPU,
            device_id: 0,
        },
        ndim: 2,
        dtype: DLDataType {
            code: DLDataTypeCode::kDLFloat,
            bits: 64,
            lanes: 1,
        },
        shape: unsafe { (*ctx).shape.as_mut_ptr() },
        strides: unsafe { (*ctx).strides.as_mut_ptr() },
        byte_offset: 0,
    };
    let managed = Box::new(DLManagedTensorVersioned {
        version: DLPackVersion { major: 1, minor: 0 },
        manager_ctx: ctx.cast(),
        deleter: Some(deleter),
        flags: 0,
        dl_tensor,
    });
    Box::into_raw(managed)
}

#[allow(clippy::too_many_arguments)]
unsafe fn run_lowest_eigenpairs(
    label: &str,
    hvp: Option<rgmin_hvp_fn>,
    user: *mut c_void,
    precond: Option<rgmin_precond_fn>,
    precond_user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    seed: *const DLManagedTensorVersioned,
    modes_out: *mut DLManagedTensorVersioned,
    values_out: *mut DLManagedTensorVersioned,
    params: *const rgmin_eigen_params_t,
    options: *const rgmin_eigen_options_t,
    k: usize,
    project: &mut dyn FnMut(&mut Array1<f64>),
    projected: bool,
    projection_failed: &Cell<bool>,
) -> Result<crate::Eigenpairs, rgmin_status_t> {
    let Some(hvp) = hvp else {
        set_last_error(&format!("{label}: null hvp"));
        return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
    };
    if modes_out.is_null() || values_out.is_null() {
        set_last_error(&format!("{label}: null output"));
        return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
    }
    if k == 0 {
        set_last_error(&format!("{label}: k = 0 is outside 1..=n"));
        return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
    }
    // Own every input before borrowing output storage. C callers may use
    // either output tensor as in-place storage for an input tensor.
    let x_owned = cpu_f64_slice(x, "x")?.to_vec();
    let n = x_owned.len();
    if k > n {
        set_last_error(&format!("{label}: k = {k} is outside 1..={n}"));
        return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
    }
    let seed_block = read_block(seed, n, k, "seed")?;
    if x_owned.iter().any(|value| !value.is_finite())
        || seed_block.iter().any(|value| !value.is_finite())
    {
        set_last_error(&format!("{label}: non-finite x or seed"));
        return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
    }
    let values = cpu_f64_slice_mut(values_out, "values_out")?;
    if values.len() != k {
        set_last_error(&format!("{label}: values_out length is not k"));
        return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
    }
    // Both outputs are refused here or not at all, so the writes after the
    // solve cannot fail between the first and the second.
    check_block(modes_out, n, k, "modes_out")?;
    let typed = eigen_params_from_c(params)?;
    if !typed.kind.is_linked() {
        return Err(status_from_error(&Error::EigenUnavailable {
            kind: typed.kind.name(),
        }));
    }
    if !options.is_null() {
        let opts = unsafe { *options };
        let _ = (opts.degree, opts.extra);
    }
    if !typed.tol.is_finite() {
        set_last_error(&format!("{label}: tolerance is non-finite"));
        return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
    }
    let tol = if typed.tol > 0.0 { typed.tol } else { 1e-8 };
    let max_iter = if typed.max_iter == 0 {
        n.max(8)
    } else {
        typed.max_iter
    };
    let hvp_failed = Cell::new(false);
    let apply = CHvp {
        hvp,
        user,
        failed: Some(&hvp_failed),
    };
    let x_arr = Array1::from(x_owned);
    let failed = Cell::new(false);
    let solved = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if projected {
            if let Some(callback) = precond {
                let op = CPrecond {
                    precond: callback,
                    user: precond_user,
                    failed: &failed,
                };
                lowest_eigenpairs_projected(
                    &apply,
                    Some(&op),
                    x_arr.view(),
                    seed_block.view(),
                    tol,
                    max_iter,
                    project,
                )
            } else {
                lowest_eigenpairs_projected(
                    &apply,
                    None::<&IdentityBlock>,
                    x_arr.view(),
                    seed_block.view(),
                    tol,
                    max_iter,
                    project,
                )
            }
        } else if let Some(callback) = precond {
            let op = CPrecond {
                precond: callback,
                user: precond_user,
                failed: &failed,
            };
            lowest_eigenpairs_precond(
                &apply,
                Some(&op),
                x_arr.view(),
                seed_block.view(),
                tol,
                max_iter,
            )
        } else {
            lowest_eigenpairs(&apply, x_arr.view(), seed_block.view(), tol, max_iter)
        }
    }));
    if projected && solved.is_ok() {
        // A failed callback hands NaN to the projector, so the projection
        // flag is a symptom of it. Report the cause.
        if hvp_failed.get() {
            set_last_error(&format!("{label}: HVP callback failed"));
            return Err(rgmin_status_t::RGMIN_INTERNAL_ERROR);
        }
        if projection_failed.get() {
            set_last_error(&format!("{label}: projection failed"));
            return Err(rgmin_status_t::RGMIN_INTERNAL_ERROR);
        }
    }
    let found = match solved {
        Ok(Ok(found)) => found,
        Ok(Err(err)) => {
            if failed.get() {
                set_last_error(&format!("{label}: preconditioner failed"));
                return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
            }
            return Err(status_from_error(&err));
        }
        Err(_) => {
            set_last_error(&format!("{label}: panicked"));
            return Err(rgmin_status_t::RGMIN_INTERNAL_ERROR);
        }
    };
    if found.pairs.len() != k {
        set_last_error(&format!("{label}: solve returned the wrong block width"));
        return Err(rgmin_status_t::RGMIN_INTERNAL_ERROR);
    }
    let mut modes = Array2::zeros((n, k));
    for (j, pair) in found.pairs.iter().enumerate() {
        if pair.vector.len() != n {
            set_last_error(&format!("{label}: mode length does not match n"));
            return Err(rgmin_status_t::RGMIN_INTERNAL_ERROR);
        }
        for i in 0..n {
            modes[(i, j)] = pair.vector[i];
        }
    }
    write_block(modes_out, &modes, "modes_out")?;
    for (slot, pair) in values.iter_mut().zip(&found.pairs) {
        *slot = pair.value;
    }
    Ok(found)
}

/// k lowest eigenpairs of a symmetric product. Block LOBPCG
/// (Knyazev 2001). `seed` and `modes_out` are row-major n-by-k: rank 2
/// with shape `(n, k)`, or rank 1 of length `n * k`. `values_out` and
/// `pairs_out` have length k, values ascending. Each `actions` field is
/// the product count of the solve. `params == NULL` selects tol `1e-8`
/// and `max_iter = max(n, 8)`. `options == NULL` is accepted; this
/// matrix-free solve ignores ChASE `degree` and `extra`. An unlinked
/// `params->kind` returns [`rgmin_status_t::RGMIN_UNAVAILABLE`].
/// `k == 0`, `k > n`, and non-finite input return
/// [`rgmin_status_t::RGMIN_INVALID_PARAMETER`].
/// [`rgmin_eigenpair_t`] keeps this layout. Residuals and a preconditioner
/// are [`rgmin_lowest_eigenpairs_ex`].
///
/// # Safety
/// `hvp` is callable for this call. `x` is a rank-1 f64 CPU tensor of
/// length n. `seed` and `modes_out` describe the same n-by-k block and
/// may alias. `values_out` is rank-1 length k. `pairs_out` points at k
/// writable records. `params` and `options` are null or readable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_lowest_eigenpairs(
    hvp: Option<rgmin_hvp_fn>,
    user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    seed: *const DLManagedTensorVersioned,
    modes_out: *mut DLManagedTensorVersioned,
    values_out: *mut DLManagedTensorVersioned,
    params: *const rgmin_eigen_params_t,
    options: *const rgmin_eigen_options_t,
    pairs_out: *mut rgmin_eigenpair_t,
    k: usize,
) -> rgmin_status_t {
    if pairs_out.is_null() {
        set_last_error("rgmin_lowest_eigenpairs: null output");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let found = match unsafe {
        run_lowest_eigenpairs(
            "rgmin_lowest_eigenpairs",
            hvp,
            user,
            None,
            std::ptr::null_mut(),
            x,
            seed,
            modes_out,
            values_out,
            params,
            options,
            k,
            &mut |_| {},
            false,
            &Cell::new(false),
        )
    } {
        Ok(found) => found,
        Err(status) => return status,
    };
    for (j, pair) in found.pairs.iter().enumerate() {
        unsafe {
            *pairs_out.add(j) = rgmin_eigenpair_t {
                value: pair.value,
                actions: found.actions,
            };
        }
    }
    rgmin_status_t::RGMIN_SUCCESS
}

/// [`rgmin_lowest_eigenpairs`] plus each pair's residual and a converged
/// flag, and an optional preconditioner. `precond == NULL` is the identity
/// and is not called; the values and vectors then match
/// [`rgmin_lowest_eigenpairs`] bit for bit. `precond` applies `T` to one
/// row-major n-by-m block per expansion. `pairs_out` is
/// [`rgmin_eigenpair_ex_t`], length k. ABI minor 42. The minor-39 record
/// [`rgmin_eigenpair_t`] is unchanged.
///
/// # Safety
/// Same tensor rules as [`rgmin_lowest_eigenpairs`]. `precond` is null or
/// callable for this solve. `pairs_out` points at k writable extended records.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_lowest_eigenpairs_ex(
    hvp: Option<rgmin_hvp_fn>,
    user: *mut c_void,
    precond: Option<rgmin_precond_fn>,
    precond_user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    seed: *const DLManagedTensorVersioned,
    modes_out: *mut DLManagedTensorVersioned,
    values_out: *mut DLManagedTensorVersioned,
    params: *const rgmin_eigen_params_t,
    options: *const rgmin_eigen_options_t,
    pairs_out: *mut rgmin_eigenpair_ex_t,
    k: usize,
) -> rgmin_status_t {
    if pairs_out.is_null() {
        set_last_error("rgmin_lowest_eigenpairs_ex: null output");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let found = match unsafe {
        run_lowest_eigenpairs(
            "rgmin_lowest_eigenpairs_ex",
            hvp,
            user,
            precond,
            precond_user,
            x,
            seed,
            modes_out,
            values_out,
            params,
            options,
            k,
            &mut |_| {},
            false,
            &Cell::new(false),
        )
    } {
        Ok(found) => found,
        Err(status) => return status,
    };
    for (j, pair) in found.pairs.iter().enumerate() {
        unsafe {
            *pairs_out.add(j) = rgmin_eigenpair_ex_t {
                value: pair.value,
                actions: found.actions,
                residual: pair.residual,
                converged: i32::from(pair.converged),
            };
        }
    }
    rgmin_status_t::RGMIN_SUCCESS
}

/// Termination reason of [`rgmin_rtr_tcg_solve`]. ABI minor 56.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum rgmin_tcg_stop_t {
    /// The model has negative curvature. The step lies on the boundary.
    RGMIN_TCG_NEGATIVE_CURVATURE = 0,
    /// The step was cut where it met the trust sphere.
    RGMIN_TCG_BOUNDARY = 1,
    /// The residual met the inner stopping rule.
    RGMIN_TCG_RESIDUAL = 2,
    /// The iteration budget ran out.
    RGMIN_TCG_MAX_ITER = 3,
    /// The projected gradient is zero.
    RGMIN_TCG_ZERO_GRADIENT = 4,
}

/// Output summary of [`rgmin_rtr_tcg_solve`]. ABI minor 56.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rgmin_rtr_tcg_result_t {
    /// Model decrease `m(0) - m(eta)`.
    pub model_decrease: f64,
    /// Length of the returned step in the selected manifold metric.
    /// Euclidean when the manifold handle is null.
    pub eta_norm: f64,
    /// A [`rgmin_tcg_stop_t`] value.
    pub stop: i32,
    /// Conjugate-gradient iterations performed.
    pub iterations: usize,
}

unsafe fn manifold_at<'a>(
    manifold: *const rgmin_manifold_handle,
    len: usize,
    label: &str,
) -> Result<Option<&'a RiemannianManifold>, rgmin_status_t> {
    if manifold.is_null() {
        return Ok(None);
    }
    let inner = unsafe { &(*manifold).manifold };
    if inner.packed_len() != len {
        set_last_error(&format!("{label}: manifold packed length mismatch"));
        return Err(rgmin_status_t::RGMIN_INVALID_PARAMETER);
    }
    Ok(Some(inner))
}

fn copy_contiguous(dst: &mut [f64], src: &Array1<f64>) -> bool {
    match src.as_slice() {
        Some(slice) if slice.len() == dst.len() => {
            dst.copy_from_slice(slice);
            true
        }
        _ => false,
    }
}

/// Steihaug-Toint truncated CG on `manifold`'s tangent space at `x`.
///
/// A non-null manifold runs [`crate::rtr::truncated_cg_riemannian`]. `grad`
/// is the Euclidean gradient and `hvp` the Euclidean Hessian action at `x`.
/// The model is built in the metric of the manifold, so the gradient is
/// `egrad2rgrad` of `grad`, the Hessian is `egrad2rgrad` of the action (the
/// Gauss-Newton part, as the manifold supplies no Weingarten term), and
/// the inner products, the trust ball, and `eta_norm` are all measured in
/// that metric. This holds for every factor, the affine-invariant and
/// log-Euclidean SPD ones included, and `eta_norm` is the value to pass to
/// [`rgmin_rtr_radius_update`]. A null manifold is Euclidean and runs
/// [`crate::rtr::truncated_cg_projected`] with the identity projector. A
/// Hessian action that is not finite ends the iteration at once and the
/// call returns `RGMIN_INTERNAL_ERROR` without writing `eta_out`. ABI
/// minor 56.
///
/// # Safety
/// `hvp` is callable with `user`. `x`, `grad`, and `eta_out` each address
/// `len` doubles, and `eta_out` is writable and may alias either input.
/// `out` may be null and must not overlap the buffers. `manifold` is null
/// or a live handle whose packed length is `len`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_rtr_tcg_solve(
    manifold: *const rgmin_manifold_handle,
    hvp: Option<rgmin_hvp_fn>,
    user: *mut c_void,
    x: *const f64,
    grad: *const f64,
    radius: f64,
    theta: f64,
    kappa: f64,
    maxiter: usize,
    eta_out: *mut f64,
    len: usize,
    out: *mut rgmin_rtr_tcg_result_t,
) -> rgmin_status_t {
    ffi_status("rgmin_rtr_tcg_solve", || {
        let Some(hvp) = hvp else {
            set_last_error("rgmin_rtr_tcg_solve: null hvp");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        };
        if x.is_null() || grad.is_null() || eta_out.is_null() || len == 0 {
            set_last_error("rgmin_rtr_tcg_solve: null buffer or zero length");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let radius_ok = radius.is_finite() && radius > 0.0;
        let theta_ok = theta.is_finite() && theta >= 0.0;
        let kappa_ok = kappa.is_finite() && kappa > 0.0;
        if !(radius_ok && theta_ok && kappa_ok) || maxiter == 0 {
            set_last_error("rgmin_rtr_tcg_solve: invalid trust-region parameters");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let geometry = match unsafe { manifold_at(manifold, len, "rgmin_rtr_tcg_solve") } {
            Ok(inner) => inner,
            Err(status) => return status,
        };
        // Copy inputs before forming the output slice so an in-place call
        // does not create overlapping shared and mutable Rust references.
        let xs = unsafe { slice::from_raw_parts(x, len) }.to_vec();
        let gs = unsafe { slice::from_raw_parts(grad, len) }.to_vec();
        if xs.iter().any(|v| !v.is_finite()) || gs.iter().any(|v| !v.is_finite()) {
            set_last_error("rgmin_rtr_tcg_solve: non-finite x or grad");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let x_arr = Array1::from(xs);
        let g_arr = Array1::from(gs);
        let hvp_failed = Cell::new(false);
        let apply = CHvp {
            hvp,
            user,
            failed: Some(&hvp_failed),
        };
        let hvp_at = |v: &Array1<f64>| apply.apply_hessian(x_arr.view(), v.view());
        let options = crate::rtr::RtrOptions::default()
            .with_theta(theta)
            .with_kappa(kappa)
            .with_cg_max(maxiter);
        let res = match geometry {
            Some(inner) => crate::rtr::truncated_cg_riemannian(
                inner, &x_arr, &g_arr, &hvp_at, radius, &options,
            ),
            None => crate::rtr::truncated_cg_projected(
                |v| v.clone(),
                g_arr.view(),
                hvp_at,
                radius,
                theta,
                kappa,
                maxiter,
            ),
        };
        let eta_norm = match geometry {
            Some(inner) => crate::manifold::Manifold::norm(inner, &x_arr, &res.eta),
            None => crate::vecops::nrm2(res.eta.view()),
        };
        if !res.model_decrease.is_finite()
            || !eta_norm.is_finite()
            || res.eta.iter().any(|c| !c.is_finite())
        {
            set_last_error(if hvp_failed.get() {
                "rgmin_rtr_tcg_solve: HVP callback failed"
            } else {
                "rgmin_rtr_tcg_solve: Hessian action or manifold projection is not finite"
            });
            return rgmin_status_t::RGMIN_INTERNAL_ERROR;
        }
        let dst = unsafe { slice::from_raw_parts_mut(eta_out, len) };
        if !copy_contiguous(dst, &res.eta) {
            set_last_error("rgmin_rtr_tcg_solve: step is not contiguous");
            return rgmin_status_t::RGMIN_INTERNAL_ERROR;
        }
        if !out.is_null() {
            unsafe {
                *out = rgmin_rtr_tcg_result_t {
                    model_decrease: res.model_decrease,
                    eta_norm,
                    stop: res.stop as i32,
                    iterations: res.iterations,
                };
            }
        }
        rgmin_status_t::RGMIN_SUCCESS
    })
}

/// Absil-Baker-Gallivan trust-region radius update. ABI minor 56.
///
/// Accepts when the ratio of actual to predicted decrease is above 1/10.
/// Shrinks by 1/4 below 1/4, and doubles above 3/4 when the step lies on
/// the trust boundary, never past `radius_max`. A `*radius` above
/// `radius_max` is clamped to `radius_max` before the update, so a
/// successful call never leaves the radius above its maximum. The call
/// still succeeds in that case.
///
/// # Safety
/// `radius` points at a finite positive double. `accepted_out` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_rtr_radius_update(
    radius: *mut f64,
    radius_max: f64,
    actual_decrease: f64,
    model_decrease: f64,
    eta_norm: f64,
    accepted_out: *mut i32,
) -> rgmin_status_t {
    if radius.is_null() || !radius_max.is_finite() || radius_max <= 0.0 {
        set_last_error("rgmin_rtr_radius_update: invalid radius or radius_max");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let current = unsafe { *radius };
    if !current.is_finite()
        || current <= 0.0
        || !eta_norm.is_finite()
        || eta_norm < 0.0
        || !actual_decrease.is_finite()
        || !model_decrease.is_finite()
    {
        set_last_error("rgmin_rtr_radius_update: invalid state");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let mut state = crate::rtr::RtrRadius {
        radius: current,
        radius_max,
    };
    let accepted = state.update(actual_decrease, model_decrease, eta_norm);
    unsafe {
        *radius = state.radius;
    }
    if !accepted_out.is_null() {
        unsafe {
            *accepted_out = i32::from(accepted);
        }
    }
    rgmin_status_t::RGMIN_SUCCESS
}

#[cfg(test)]
thread_local! {
    /// Makes the next projection panic, to reach the unwind barrier of the
    /// entries that build their projector with [`project_onto`].
    static PANIC_IN_PROJECTION: Cell<bool> = const { Cell::new(false) };
}

fn project_onto<'a>(
    manifold: Option<&'a RiemannianManifold>,
    x: &'a [f64],
    failed: &'a Cell<bool>,
) -> impl FnMut(&mut Array1<f64>) + 'a {
    move |v: &mut Array1<f64>| {
        #[cfg(test)]
        if PANIC_IN_PROJECTION.with(Cell::get) {
            panic!("injected projection panic");
        }
        let Some(inner) = manifold else {
            return;
        };
        let Some(src) = v.as_slice() else {
            failed.set(true);
            return;
        };
        let mut image = vec![0.0; src.len()];
        if inner.project(x, src, &mut image).is_err() {
            failed.set(true);
            return;
        }
        v.assign(&Array1::from(image));
    }
}

/// Lowest Hessian eigenpair on `manifold`'s tangent space at `x`.
/// A null manifold is Euclidean.
///
/// The built-in solvers (Lanczos, Rayleigh-Ritz, Jacobi-Davidson, LOBPCG
/// and the dimer) project the seed, every operator and preconditioner
/// action, and the returned mode. PRIMME, libkrylov and SLEPc cannot honor
/// a projector: a non-null manifold with one of those kinds returns
/// [`rgmin_status_t::RGMIN_INVALID_PARAMETER`] with
/// [`Error::ProjectorUnsupported`] as the message, before any backend is
/// called and whether or not it is linked. A manifold that leaves no tangent
/// direction returns the same status. `mode_out` and `out` are written only
/// on success. ABI minor 56.
///
/// # Safety
/// Same tensor rules as [`rgmin_lowest_eigenpair_with_options`]. `mode_out`
/// may alias `x` or `seed`; the result record must not overlap tensor
/// storage. `manifold` is null or a live handle whose packed length equals
/// `x`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_lowest_eigenpair_on_manifold(
    manifold: *const rgmin_manifold_handle,
    hvp: Option<rgmin_hvp_fn>,
    user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    seed: *const DLManagedTensorVersioned,
    mode_out: *mut DLManagedTensorVersioned,
    params: *const rgmin_eigen_params_t,
    options: *const rgmin_eigen_options_t,
    out: *mut rgmin_lowest_mode_t,
) -> rgmin_status_t {
    ffi_status("rgmin_lowest_eigenpair_on_manifold", || {
        let Some(hvp) = hvp else {
            set_last_error("rgmin_lowest_eigenpair_on_manifold: null hvp");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        };
        if out.is_null() {
            set_last_error("rgmin_lowest_eigenpair_on_manifold: null out");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let x_owned = match cpu_f64_slice(x, "x") {
            Ok(slice) => slice.to_vec(),
            Err(status) => return status,
        };
        let seed_owned = match cpu_f64_slice(seed, "seed") {
            Ok(slice) => slice.to_vec(),
            Err(status) => return status,
        };
        if x_owned.iter().any(|value| !value.is_finite())
            || seed_owned.iter().any(|value| !value.is_finite())
        {
            set_last_error("rgmin_lowest_eigenpair_on_manifold: non-finite x or seed");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        // Inputs are owned before the mutable output slice is formed. This
        // is required even when all three DLPack handles describe one buffer.
        let mode_s = match cpu_f64_slice_mut(mode_out, "mode_out") {
            Ok(slice) => slice,
            Err(status) => return status,
        };
        if x_owned.len() != seed_owned.len() || x_owned.len() != mode_s.len() {
            set_last_error("rgmin_lowest_eigenpair_on_manifold: length mismatch");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let geometry = match unsafe {
            manifold_at(
                manifold,
                x_owned.len(),
                "rgmin_lowest_eigenpair_on_manifold",
            )
        } {
            Ok(inner) => inner,
            Err(status) => return status,
        };
        let mut typed = match eigen_params_from_c(params) {
            Ok(parsed) => parsed,
            Err(status) => return status,
        };
        apply_eigen_options(&mut typed, options);
        let x_arr = Array1::from(x_owned.clone());
        let seed_arr = Array1::from(seed_owned);
        let hvp_failed = Cell::new(false);
        let apply = CHvp {
            hvp,
            user,
            failed: Some(&hvp_failed),
        };
        let failed = Cell::new(false);
        let projected = geometry.is_some();
        let mut project = project_onto(geometry, &x_owned, &failed);
        let solved = if projected {
            lowest_mode_precond_with(
                &apply,
                x_arr.view(),
                seed_arr.view(),
                &typed,
                &crate::hvp::IdentityPrecond,
                &mut project,
            )
        } else {
            lowest_mode(&apply, x_arr.view(), seed_arr.view(), &typed)
        };
        match solved {
            Ok(mode) => {
                let failure = if hvp_failed.get() {
                    Some("HVP callback failed")
                } else if failed.get() {
                    Some("projection failed")
                } else if !mode.value.is_finite() || mode.vector.iter().any(|v| !v.is_finite()) {
                    Some("result is not finite")
                } else {
                    None
                };
                if let Some(what) = failure {
                    set_last_error(&format!("rgmin_lowest_eigenpair_on_manifold: {what}"));
                    return rgmin_status_t::RGMIN_INTERNAL_ERROR;
                }
                if !copy_contiguous(mode_s, &mode.vector) {
                    set_last_error("rgmin_lowest_eigenpair_on_manifold: mode is not contiguous");
                    return rgmin_status_t::RGMIN_INTERNAL_ERROR;
                }
                unsafe {
                    *out = rgmin_lowest_mode_t {
                        value: mode.value,
                        actions: mode.actions,
                    };
                }
                rgmin_status_t::RGMIN_SUCCESS
            }
            Err(err) => {
                if hvp_failed.get() {
                    set_last_error("rgmin_lowest_eigenpair_on_manifold: HVP callback failed");
                    rgmin_status_t::RGMIN_INTERNAL_ERROR
                } else if failed.get() {
                    set_last_error("rgmin_lowest_eigenpair_on_manifold: projection failed");
                    rgmin_status_t::RGMIN_INTERNAL_ERROR
                } else {
                    status_from_error(&err)
                }
            }
        }
    })
}

/// [`rgmin_lowest_eigenpairs_ex`] on `manifold`'s tangent space at `x`.
/// A null manifold matches [`rgmin_lowest_eigenpairs_ex`]. ABI minor 56.
///
/// # Safety
/// Same tensor and callback rules as [`rgmin_lowest_eigenpairs_ex`].
/// `modes_out` and `values_out` may alias either input, but not each other
/// or `pairs_out`. `manifold` is null or a live handle whose packed length
/// equals `x`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_lowest_eigenpairs_projected(
    manifold: *const rgmin_manifold_handle,
    hvp: Option<rgmin_hvp_fn>,
    user: *mut c_void,
    precond: Option<rgmin_precond_fn>,
    precond_user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    seed: *const DLManagedTensorVersioned,
    modes_out: *mut DLManagedTensorVersioned,
    values_out: *mut DLManagedTensorVersioned,
    params: *const rgmin_eigen_params_t,
    options: *const rgmin_eigen_options_t,
    pairs_out: *mut rgmin_eigenpair_ex_t,
    k: usize,
) -> rgmin_status_t {
    ffi_status("rgmin_lowest_eigenpairs_projected", || {
        if pairs_out.is_null() {
            set_last_error("rgmin_lowest_eigenpairs_projected: null output");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let x_owned = match cpu_f64_slice(x, "x") {
            Ok(slice) => slice.to_vec(),
            Err(status) => return status,
        };
        let geometry = match unsafe {
            manifold_at(manifold, x_owned.len(), "rgmin_lowest_eigenpairs_projected")
        } {
            Ok(inner) => inner,
            Err(status) => return status,
        };
        let failed = Cell::new(false);
        let mut project = project_onto(geometry, &x_owned, &failed);
        // `run_lowest_eigenpairs` writes the mode and value tensors only after
        // the solve, the projection and the Hessian callback have all
        // succeeded, so a failure leaves every output as the caller had it.
        let found = match unsafe {
            run_lowest_eigenpairs(
                "rgmin_lowest_eigenpairs_projected",
                hvp,
                user,
                precond,
                precond_user,
                x,
                seed,
                modes_out,
                values_out,
                params,
                options,
                k,
                &mut project,
                geometry.is_some(),
                &failed,
            )
        } {
            Ok(found) => found,
            Err(status) => return status,
        };
        for (j, pair) in found.pairs.iter().enumerate() {
            unsafe {
                *pairs_out.add(j) = rgmin_eigenpair_ex_t {
                    value: pair.value,
                    actions: found.actions,
                    residual: pair.residual,
                    converged: i32::from(pair.converged),
                };
            }
        }
        rgmin_status_t::RGMIN_SUCCESS
    })
}

// --- Default initializers. ABI minor 46. ---

impl Default for rgmin_control_t {
    /// [`Control::default`]. `memory` 0 is each method's own pair count,
    /// `noise_c` is the factor of [`crate::NoiseFloor::new`], and an
    /// unset `eps_f` is `noise_eps_f` 0.
    fn default() -> Self {
        let control = Control::default();
        let floor = control.noise_floor;
        Self {
            maxiter: control.maxiter,
            gtol: control.gtol,
            istep: control.istep,
            memory: 0,
            maxmove: control.maxmove.unwrap_or(0.0),
            noise_eps: floor.map_or(0.0, |f| f.eps_g),
            noise_c: floor.unwrap_or_else(|| crate::NoiseFloor::new(0.0)).c,
            require_convergence: 0,
            noise_eps_f: floor.and_then(|f| f.eps_f).unwrap_or(0.0),
            observer: None,
            observer_user: std::ptr::null_mut(),
        }
    }
}

impl Default for rgmin_exp_t {
    /// [`ExpParams::default`]. A `None` is NaN, and no lattice is zero lengths.
    fn default() -> Self {
        let params = ExpParams::default();
        let [length_x, length_y, length_z] = params.lengths.unwrap_or([0.0; 3]);
        Self {
            a: params.a,
            c_stab: params.c_stab,
            mu: params.mu.unwrap_or(f64::NAN),
            r_nn: params.r_nn.unwrap_or(f64::NAN),
            r_cut: params.r_cut.unwrap_or(f64::NAN),
            length_x,
            length_y,
            length_z,
            recalc_mu: i32::from(params.recalc_mu),
        }
    }
}

impl Default for rgmin_rlbfgs_t {
    /// [`Rlbfgs::default`].
    fn default() -> Self {
        let params = Rlbfgs::default();
        Self {
            memory: params.memory,
            cautious_slope: params.cautious_slope,
            armijo: params.armijo,
            backtrack: params.backtrack,
            linesearch_max: params.linesearch_max,
            grad_ratio: params.grad_ratio,
        }
    }
}

impl Default for rgmin_scg_params_t {
    /// [`ScgParams::default`] with Netlab's Polak-Ribiere conjugacy.
    fn default() -> Self {
        let params = ScgParams::default();
        Self {
            sigma0: params.sigma0,
            lambda: params.lambda,
            lambda_limit: params.lambda_limit,
            tol_sol: params.tol_sol,
            tol_func: params.tol_func,
            conjugacy: rgmin_conjugacy_t::RGMIN_CONJUGACY_POLAK_RIBIERE as i32,
        }
    }
}

impl Default for rgmin_scg_options_t {
    /// [`ScgOptions::default`].
    fn default() -> Self {
        let step_tolerance = match ScgOptions::default().step_tolerance {
            ScgStepTolerance::AbsoluteInfinity => {
                rgmin_scg_step_tolerance_t::RGMIN_SCG_ABSOLUTE_INFINITY
            }
            ScgStepTolerance::RelativeEuclidean => {
                rgmin_scg_step_tolerance_t::RGMIN_SCG_RELATIVE_EUCLIDEAN
            }
        };
        Self {
            step_tolerance: step_tolerance as i32,
        }
    }
}

impl Default for rgmin_eigen_params_t {
    /// [`EigenParams::default`].
    fn default() -> Self {
        let params = EigenParams::default();
        Self {
            kind: params.kind as i32,
            nev: params.nev as u32,
            krylov: params.krylov as u32,
            max_iter: params.max_iter as u32,
            tol: params.tol,
        }
    }
}

impl Default for rgmin_eigen_options_t {
    /// The ChASE settings of [`EigenParams::default`].
    fn default() -> Self {
        let params = EigenParams::default();
        Self {
            degree: params.degree as u32,
            extra: params.extra as u32,
        }
    }
}

/// [`Control::default`] as a layout revision 5 C record. ABI minor 46.
///
/// This symbol keeps the revision 5 return type, so a caller that
/// compiled that struct gets no bytes past it. `include/rgmin.h` routes
/// the name to [`rgmin_control_init`], and [`rgmin_control_t::default`]
/// is the full record.
#[unsafe(no_mangle)]
pub extern "C" fn rgmin_control_default() -> rgmin_control_revision5_t {
    let c = rgmin_control_t::default();
    rgmin_control_revision5_t {
        maxiter: c.maxiter,
        gtol: c.gtol,
        istep: c.istep,
        memory: c.memory,
        maxmove: c.maxmove,
        noise_eps: c.noise_eps,
        noise_c: c.noise_c,
    }
}

/// Fill `c` with [`rgmin_control_t::default`] for a caller that states
/// `sizeof(rgmin_control_t)` as `struct_size`.
/// [`RGMIN_CONTROL_REVISION5_SIZE`] writes the revision 5 fields and
/// [`RGMIN_CONTROL_REVISION6_SIZE`] the fields through
/// `require_convergence`, and [`RGMIN_CONTROL_REVISION7_SIZE`] the fields
/// through `noise_eps_f`. A size of at least this build's struct writes
/// every field and leaves the bytes past them alone. A null `c` or any
/// other size writes nothing and returns
/// [`rgmin_status_t::RGMIN_INVALID_PARAMETER`]. ABI minor 55.
///
/// # Safety
/// `c` is null or writable for `struct_size` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_control_init(
    c: *mut rgmin_control_t,
    struct_size: usize,
) -> rgmin_status_t {
    if c.is_null() {
        set_last_error("rgmin_control_init: null control");
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    }
    let full = size_of::<rgmin_control_t>();
    let n = if struct_size >= full {
        full
    } else if struct_size == RGMIN_CONTROL_REVISION7_SIZE {
        RGMIN_CONTROL_REVISION7_SIZE
    } else if struct_size == RGMIN_CONTROL_REVISION6_SIZE {
        RGMIN_CONTROL_REVISION6_SIZE
    } else if struct_size == RGMIN_CONTROL_REVISION5_SIZE {
        RGMIN_CONTROL_REVISION5_SIZE
    } else {
        set_last_error(&format!(
            "rgmin_control_init: struct_size {struct_size} is not the layout revision 5 size \
             {RGMIN_CONTROL_REVISION5_SIZE}, the layout revision 6 size \
             {RGMIN_CONTROL_REVISION6_SIZE}, the layout revision 7 size \
             {RGMIN_CONTROL_REVISION7_SIZE}, or at least sizeof(rgmin_control_t) {full}"
        ));
        return rgmin_status_t::RGMIN_INVALID_PARAMETER;
    };
    let value = rgmin_control_t::default();
    unsafe {
        std::ptr::copy_nonoverlapping(
            (&value as *const rgmin_control_t).cast::<u8>(),
            c.cast::<u8>(),
            n,
        );
    }
    rgmin_status_t::RGMIN_SUCCESS
}

/// Overlay a framed `OptimizerPatch` on [`rgmin_control_t::default`].
///
/// `bytes` is one message from `capnp::serialize::write_message`.
/// An unset arm keeps the default record. The stop norm, the energy
/// tolerance, and the force-call cap have no slot in this record, so
/// those arms are applied on the Rust [`Control`] and then dropped.
/// Returns [`rgmin_status_t::RGMIN_SUCCESS`] or a nonzero status.
/// Linked when this crate is built with `capi` and `conf`.
///
/// # Safety
/// `out` is non-null and writable for one [`rgmin_control_t`].
/// `bytes` is non-null and readable for `len` bytes.
#[cfg(all(feature = "capi", feature = "conf"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_control_from_capnp(
    bytes: *const u8,
    len: usize,
    out: *mut rgmin_control_t,
) -> rgmin_status_t {
    ffi_status("rgmin_control_from_capnp", || {
        if bytes.is_null() || out.is_null() {
            set_last_error("rgmin_control_from_capnp: null pointer");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let slice = unsafe { std::slice::from_raw_parts(bytes, len) };
        let base = rgmin_control_t::default();
        let mut control = control_from_c(&base);
        let mut method = Method::Lbfgs {
            memory: if base.memory == 0 { 10 } else { base.memory },
        };
        if let Err(err) = crate::conf::apply_optimizer_patch_bytes(&mut control, &mut method, slice)
        {
            set_last_error(&err.to_string());
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let mut written = base;
        written.maxiter = control.maxiter;
        written.gtol = control.gtol;
        written.istep = control.istep;
        written.maxmove = control.maxmove.unwrap_or(0.0);
        if let Method::Lbfgs { memory } = method
            && memory != 10
        {
            written.memory = memory;
        }
        match control.noise_floor {
            Some(floor) => {
                written.noise_eps = floor.eps_g;
                written.noise_c = floor.c;
                written.noise_eps_f = floor.eps_f.unwrap_or(0.0);
            }
            None => {
                written.noise_eps = 0.0;
                written.noise_c = base.noise_c;
                written.noise_eps_f = 0.0;
            }
        }
        written.require_convergence = i32::from(control.require_convergence);
        unsafe { out.write(written) };
        rgmin_status_t::RGMIN_SUCCESS
    })
}

/// [`ExpParams::default`] as a C record. ABI minor 46.
#[unsafe(no_mangle)]
pub extern "C" fn rgmin_exp_default() -> rgmin_exp_t {
    rgmin_exp_t::default()
}

/// [`Rlbfgs::default`]. ABI minor 51.
#[unsafe(no_mangle)]
pub extern "C" fn rgmin_rlbfgs_default() -> rgmin_rlbfgs_t {
    rgmin_rlbfgs_t::default()
}

/// The record a null `params` of [`rgmin_minimize_scg`] stands for. ABI minor 46.
#[unsafe(no_mangle)]
pub extern "C" fn rgmin_scg_params_default() -> rgmin_scg_params_t {
    rgmin_scg_params_t::default()
}

/// [`ScgOptions::default`] as a C record. ABI minor 46.
#[unsafe(no_mangle)]
pub extern "C" fn rgmin_scg_options_default() -> rgmin_scg_options_t {
    rgmin_scg_options_t::default()
}

/// [`EigenParams::default`] as a C record. ABI minor 46.
#[unsafe(no_mangle)]
pub extern "C" fn rgmin_eigen_params_default() -> rgmin_eigen_params_t {
    rgmin_eigen_params_t::default()
}

/// The ChASE settings of [`EigenParams::default`] as a C record. ABI minor 46.
#[unsafe(no_mangle)]
pub extern "C" fn rgmin_eigen_options_default() -> rgmin_eigen_options_t {
    rgmin_eigen_options_t::default()
}

/// Dense BFGS update of a symmetric Hessian, Nocedal-Wright 6.19.
///
/// This applies the same formula as [`crate::bfgs_hessian_update`].
/// `hessian` is row-major `n` by `n`
/// and is updated in place. A symmetric finite input gives a
/// bit-symmetric output. `step` and `gradient_change` each have
/// length `n`.
///
/// Returns [`rgmin_status_t::RGMIN_SUCCESS`] when a stored bit changes.
/// Returns [`rgmin_status_t::RGMIN_HESSIAN_CURVATURE_REFUSED`], leaves
/// the buffer unchanged, and sets [`rgmin_last_error`], when
/// [`crate::vecops::dot`] of `gradient_change` and `step` is at most
/// [`crate::qn_irc::HESSIAN_CURVATURE_FLOOR`], or when the absolute
/// value of [`crate::vecops::dot`] of `step` and `hessian` times
/// `step` is at most that floor. The first product is tested first,
/// and the error names that product when both are at most the floor.
/// A negative `y . s` is that refusal. A negative `s^T H s` whose
/// absolute value is above the floor is applied. Both products are
/// [`crate::vecops::dot`], the same product the update uses. Returns
/// [`rgmin_status_t::RGMIN_HESSIAN_UPDATE_SKIPPED`] and leaves the
/// buffer unchanged when the formula writes the same bits.
/// [`rgmin_last_error`] is not set on that skip. Before ABI minor 77
/// the floor refusal returned
/// [`rgmin_status_t::RGMIN_HESSIAN_UPDATE_SKIPPED`]. Code 8 keeps
/// that name and the same-bits no-op. Callers that treated code 8 as
/// the floor refusal now read
/// [`rgmin_status_t::RGMIN_HESSIAN_CURVATURE_REFUSED`]. Returns
/// [`rgmin_status_t::RGMIN_INVALID_PARAMETER`] when `n` is not
/// positive or a pointer is null, and [`rgmin_last_error`] names that
/// refusal. An `n` whose matrix does not fit returns
/// [`rgmin_status_t::RGMIN_INTERNAL_ERROR`], and [`rgmin_last_error`]
/// names that failure. ABI minor 73. The floor status is ABI minor
/// 77. No struct changes, so the layout revision stays 7.
///
/// # Safety
/// `hessian` is null or holds `n * n` writable doubles. `step` and
/// `gradient_change` are null or hold `n` readable doubles. The three
/// regions may alias; the call reads them before it writes `hessian`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_bfgs_hessian_update(
    n: i64,
    hessian: *mut f64,
    step: *const f64,
    gradient_change: *const f64,
) -> rgmin_status_t {
    ffi_status("rgmin_bfgs_hessian_update", || {
        if n < 1 {
            set_last_error("rgmin_bfgs_hessian_update: n < 1");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        if hessian.is_null() || step.is_null() || gradient_change.is_null() {
            set_last_error("rgmin_bfgs_hessian_update: null");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let Ok(n) = usize::try_from(n) else {
            set_last_error("rgmin_bfgs_hessian_update: n does not fit");
            return rgmin_status_t::RGMIN_INTERNAL_ERROR;
        };
        let Some(len) = n.checked_mul(n) else {
            set_last_error("rgmin_bfgs_hessian_update: n*n overflows");
            return rgmin_status_t::RGMIN_INTERNAL_ERROR;
        };
        let Some(bytes) = len.checked_mul(std::mem::size_of::<f64>()) else {
            set_last_error("rgmin_bfgs_hessian_update: matrix does not fit");
            return rgmin_status_t::RGMIN_INTERNAL_ERROR;
        };
        if bytes > isize::MAX as usize {
            set_last_error("rgmin_bfgs_hessian_update: matrix does not fit");
            return rgmin_status_t::RGMIN_INTERNAL_ERROR;
        }
        let raw = unsafe { slice::from_raw_parts(hessian, len) };
        let mut matrix = match Array2::from_shape_vec((n, n), raw.to_vec()) {
            Ok(matrix) => matrix,
            Err(_) => {
                set_last_error("rgmin_bfgs_hessian_update: shape");
                return rgmin_status_t::RGMIN_INTERNAL_ERROR;
            }
        };
        let step = Array1::from(unsafe { slice::from_raw_parts(step, n) }.to_vec());
        let gradient_change =
            Array1::from(unsafe { slice::from_raw_parts(gradient_change, n) }.to_vec());
        match bfgs_hessian_outcome(&mut matrix, &step, &gradient_change) {
            BfgsHessianOutcome::RefusedGradientStep => {
                set_last_error("rgmin_bfgs_hessian_update: y.s <= curvature floor");
                return rgmin_status_t::RGMIN_HESSIAN_CURVATURE_REFUSED;
            }
            BfgsHessianOutcome::RefusedStepHessianStep => {
                set_last_error("rgmin_bfgs_hessian_update: |s^T B s| <= curvature floor");
                return rgmin_status_t::RGMIN_HESSIAN_CURVATURE_REFUSED;
            }
            BfgsHessianOutcome::Unchanged => {
                return rgmin_status_t::RGMIN_HESSIAN_UPDATE_SKIPPED;
            }
            BfgsHessianOutcome::Updated => {}
        }
        let Some(updated) = matrix.as_slice() else {
            set_last_error("rgmin_bfgs_hessian_update: layout");
            return rgmin_status_t::RGMIN_INTERNAL_ERROR;
        };
        let dst = unsafe { slice::from_raw_parts_mut(hessian, len) };
        dst.copy_from_slice(updated);
        rgmin_status_t::RGMIN_SUCCESS
    })
}

/// Dense SR1 update of a Hessian, Nocedal-Wright 6.24.
///
/// This calls `sr1_hessian_update`. `hessian` is row-major `n` by `n`
/// and is updated in place. `step` and `gradient_change` each have
/// length `n`. With `d = y - B s` the update adds the outer product of
/// `d` with itself divided by `d . s`.
///
/// Returns [`rgmin_status_t::RGMIN_SUCCESS`] when a stored bit changes.
/// Returns [`rgmin_status_t::RGMIN_HESSIAN_CURVATURE_REFUSED`], leaves
/// the buffer unchanged, and sets [`rgmin_last_error`], when the
/// absolute value of `d . s` is at most
/// [`crate::qn_irc::HESSIAN_CURVATURE_FLOOR`], or when that absolute
/// value is below [`crate::SR1_DENOMINATOR_SKIP`] times
/// [`crate::vecops::nrm2`] of `d` times [`crate::vecops::nrm2`] of
/// `step`. The absolute comparison is tested first, and the error
/// names `|d . s|` against that floor or against the relative
/// denominator. `|d|` and `|s|` are [`crate::vecops::nrm2`], the
/// lengths the update uses, and `d . s` is the product that function
/// forms. Returns [`rgmin_status_t::RGMIN_HESSIAN_UPDATE_SKIPPED`] and
/// leaves the buffer unchanged when `step` or `gradient_change` is
/// not finite, when `d . s` is not finite, or when the correction
/// writes the same bits. [`rgmin_last_error`] is not set on that skip.
/// Before ABI minor 77 the floor refusals returned
/// [`rgmin_status_t::RGMIN_HESSIAN_UPDATE_SKIPPED`]. Returns
/// [`rgmin_status_t::RGMIN_INVALID_PARAMETER`] when `n` is not
/// positive or a pointer is null, and [`rgmin_last_error`] names that
/// refusal. An `n` whose matrix does not fit returns
/// [`rgmin_status_t::RGMIN_INTERNAL_ERROR`], and [`rgmin_last_error`]
/// names that failure. ABI minor 75. The floor status is ABI minor
/// 77. No struct changes, so the layout revision stays 7.
///
/// # Safety
/// `hessian` is null or holds `n * n` writable doubles. `step` and
/// `gradient_change` are null or hold `n` readable doubles. The three
/// regions may alias; the call reads them before it writes `hessian`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rgmin_sr1_hessian_update(
    n: i64,
    hessian: *mut f64,
    step: *const f64,
    gradient_change: *const f64,
) -> rgmin_status_t {
    ffi_status("rgmin_sr1_hessian_update", || {
        if n < 1 {
            set_last_error("rgmin_sr1_hessian_update: n < 1");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        if hessian.is_null() || step.is_null() || gradient_change.is_null() {
            set_last_error("rgmin_sr1_hessian_update: null");
            return rgmin_status_t::RGMIN_INVALID_PARAMETER;
        }
        let Ok(n) = usize::try_from(n) else {
            set_last_error("rgmin_sr1_hessian_update: n does not fit");
            return rgmin_status_t::RGMIN_INTERNAL_ERROR;
        };
        let Some(len) = n.checked_mul(n) else {
            set_last_error("rgmin_sr1_hessian_update: n*n overflows");
            return rgmin_status_t::RGMIN_INTERNAL_ERROR;
        };
        let Some(bytes) = len.checked_mul(std::mem::size_of::<f64>()) else {
            set_last_error("rgmin_sr1_hessian_update: matrix does not fit");
            return rgmin_status_t::RGMIN_INTERNAL_ERROR;
        };
        if bytes > isize::MAX as usize {
            set_last_error("rgmin_sr1_hessian_update: matrix does not fit");
            return rgmin_status_t::RGMIN_INTERNAL_ERROR;
        }
        let raw = unsafe { slice::from_raw_parts(hessian, len) };
        let mut matrix = match Array2::from_shape_vec((n, n), raw.to_vec()) {
            Ok(matrix) => matrix,
            Err(_) => {
                set_last_error("rgmin_sr1_hessian_update: shape");
                return rgmin_status_t::RGMIN_INTERNAL_ERROR;
            }
        };
        let step = Array1::from(unsafe { slice::from_raw_parts(step, n) }.to_vec());
        let gradient_change =
            Array1::from(unsafe { slice::from_raw_parts(gradient_change, n) }.to_vec());
        let outcome = sr1_hessian_update(&mut matrix, &step, &gradient_change);
        let Some(updated) = matrix.as_slice() else {
            set_last_error("rgmin_sr1_hessian_update: layout");
            return rgmin_status_t::RGMIN_INTERNAL_ERROR;
        };
        match outcome {
            Sr1HessianOutcome::RefusedAbsolute => {
                set_last_error("rgmin_sr1_hessian_update: |d.s| <= curvature floor");
                return rgmin_status_t::RGMIN_HESSIAN_CURVATURE_REFUSED;
            }
            Sr1HessianOutcome::RefusedRelative => {
                set_last_error("rgmin_sr1_hessian_update: |d.s| < relative denominator floor");
                return rgmin_status_t::RGMIN_HESSIAN_CURVATURE_REFUSED;
            }
            Sr1HessianOutcome::NonFinite | Sr1HessianOutcome::Unchanged => {
                return rgmin_status_t::RGMIN_HESSIAN_UPDATE_SKIPPED;
            }
            Sr1HessianOutcome::Updated => {}
        }
        let dst = unsafe { slice::from_raw_parts_mut(hessian, len) };
        dst.copy_from_slice(updated);
        rgmin_status_t::RGMIN_SUCCESS
    })
}

#[cfg(test)]
mod default_tests {
    use super::*;
    use crate::{FfParams, LindhParams, NoiseFloor};
    use std::mem::MaybeUninit;

    // Every pattern below names each field, so a field added to a C
    // record or to its Rust struct does not compile until it is compared
    // here. Floats compare as bit patterns.

    #[test]
    fn ffi_status_maps_panics_to_internal_error() {
        let status = ffi_status("rgmin_test", || panic!("callback panic"));
        assert_eq!(status, rgmin_status_t::RGMIN_INTERNAL_ERROR);
        let message = unsafe { CStr::from_ptr(rgmin_last_error()) };
        assert_eq!(message.to_str().unwrap(), "rgmin_test: panicked");
    }

    type Cell = Option<[u64; 3]>;
    type Rows = Option<[[u64; 3]; 3]>;
    type FloorBits = (u64, u64, Option<u64>);
    type ControlBits = (
        usize,
        u64,
        u64,
        Option<u64>,
        StopNorm,
        Option<u64>,
        Option<FloorBits>,
        bool,
        bool,
        Option<u64>,
        Option<usize>,
        (bool, bool),
    );
    type ExpBits = (
        u64,
        u64,
        Option<u64>,
        Option<u64>,
        Option<u64>,
        bool,
        (Cell, Rows),
        bool,
        Option<u64>,
        bool,
        crate::ExpPcKind,
        Option<usize>,
    );
    type LindhBits = (
        u64,
        Option<u64>,
        bool,
        bool,
        Cell,
        Rows,
        Option<u64>,
        bool,
        Option<u64>,
        bool,
        Option<usize>,
    );
    type FfBits = (
        u64,
        Option<u64>,
        Cell,
        Rows,
        Option<u64>,
        bool,
        Option<u64>,
        bool,
        Option<usize>,
    );
    type EigenBits = (EigensolverKind, usize, usize, usize, u64, usize, usize);

    fn opt(v: Option<f64>) -> Option<u64> {
        v.map(f64::to_bits)
    }

    fn cell(v: Option<[f64; 3]>) -> Cell {
        v.map(|lengths| lengths.map(f64::to_bits))
    }

    fn rows(v: Option<[[f64; 3]; 3]>) -> Rows {
        v.map(|vectors| vectors.map(|row| row.map(f64::to_bits)))
    }

    fn floor_bits(floor: NoiseFloor) -> FloorBits {
        let NoiseFloor { eps_g, c, eps_f } = floor;
        (eps_g.to_bits(), c.to_bits(), opt(eps_f))
    }

    fn control_bits(control: Control) -> ControlBits {
        let Control {
            maxiter,
            gtol,
            istep,
            maxmove,
            stop_norm,
            ftol_rel,
            noise_floor,
            error_on_unmet,
            backward_polish,
            etol,
            max_evals,
            require_convergence,
            cg_slope_opening,
        } = control;
        (
            maxiter,
            gtol.to_bits(),
            istep.to_bits(),
            opt(maxmove),
            stop_norm,
            opt(ftol_rel),
            noise_floor.map(floor_bits),
            error_on_unmet,
            backward_polish,
            opt(etol),
            max_evals,
            (require_convergence, cg_slope_opening),
        )
    }

    fn exp_bits(params: ExpParams) -> ExpBits {
        let ExpParams {
            a,
            c_stab,
            mu,
            r_nn,
            r_cut,
            recalc_mu,
            lengths,
            cell: vectors,
            floor_mu,
            rtol,
            warm_start,
            pc,
            threads,
        } = params;
        (
            a.to_bits(),
            c_stab.to_bits(),
            opt(mu),
            opt(r_nn),
            opt(r_cut),
            recalc_mu,
            (cell(lengths), rows(vectors)),
            floor_mu,
            opt(rtol),
            warm_start,
            pc,
            threads,
        )
    }

    fn lindh_bits(params: LindhParams) -> LindhBits {
        let LindhParams {
            c_stab,
            r_cut,
            angles,
            dihedrals,
            lengths,
            cell: vectors,
            mu,
            recalc_mu,
            rtol,
            warm_start,
            threads,
        } = params;
        (
            c_stab.to_bits(),
            opt(r_cut),
            angles,
            dihedrals,
            cell(lengths),
            rows(vectors),
            opt(mu),
            recalc_mu,
            opt(rtol),
            warm_start,
            threads,
        )
    }

    fn ff_bits(params: FfParams) -> FfBits {
        let FfParams {
            c_stab,
            r_cut,
            lengths,
            cell: vectors,
            mu,
            recalc_mu,
            rtol,
            warm_start,
            threads,
        } = params;
        (
            c_stab.to_bits(),
            opt(r_cut),
            cell(lengths),
            rows(vectors),
            opt(mu),
            recalc_mu,
            opt(rtol),
            warm_start,
            threads,
        )
    }

    fn scg_bits(params: ScgParams) -> [u64; 5] {
        let ScgParams {
            sigma0,
            lambda,
            lambda_limit,
            tol_sol,
            tol_func,
        } = params;
        [sigma0, lambda, lambda_limit, tol_sol, tol_func].map(f64::to_bits)
    }

    fn eigen_bits(params: EigenParams) -> EigenBits {
        let EigenParams {
            kind,
            nev,
            krylov,
            max_iter,
            tol,
            degree,
            extra,
        } = params;
        (kind, nev, krylov, max_iter, tol.to_bits(), degree, extra)
    }

    fn full_control_default() -> rgmin_control_t {
        let mut c = std::mem::MaybeUninit::<rgmin_control_t>::uninit();
        let status = unsafe { rgmin_control_init(c.as_mut_ptr(), size_of::<rgmin_control_t>()) };
        assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS);
        unsafe { c.assume_init() }
    }

    #[test]
    fn control_default_is_the_revision_5_prefix_of_control_init() {
        let full = full_control_default();
        let rgmin_control_revision5_t {
            maxiter,
            gtol,
            istep,
            memory,
            maxmove,
            noise_eps,
            noise_c,
        } = rgmin_control_default();
        assert_eq!(maxiter, full.maxiter);
        assert_eq!(gtol.to_bits(), full.gtol.to_bits());
        assert_eq!(istep.to_bits(), full.istep.to_bits());
        assert_eq!(memory, full.memory);
        assert_eq!(maxmove.to_bits(), full.maxmove.to_bits());
        assert_eq!(noise_eps.to_bits(), full.noise_eps.to_bits());
        assert_eq!(noise_c.to_bits(), full.noise_c.to_bits());
    }

    #[test]
    fn control_default_is_control_default() {
        let want = Control::default();
        let rgmin_control_t {
            maxiter,
            gtol,
            istep,
            memory,
            maxmove,
            noise_eps,
            noise_c,
            require_convergence,
            noise_eps_f,
            observer,
            observer_user,
        } = full_control_default();
        assert!(observer.is_none());
        assert!(observer_user.is_null());
        assert_eq!(require_convergence, 0);
        assert_eq!(
            noise_eps_f.to_bits(),
            want.noise_floor
                .and_then(|f| f.eps_f)
                .unwrap_or(0.0)
                .to_bits()
        );
        assert_eq!(maxiter, want.maxiter);
        assert_eq!(gtol.to_bits(), want.gtol.to_bits());
        assert_eq!(istep.to_bits(), want.istep.to_bits());
        assert_eq!(
            method_from_c(rgmin_method_t::RGMIN_LBFGS, memory),
            Method::lbfgs()
        );
        assert_eq!(
            method_from_c(rgmin_method_t::RGMIN_DIIS, memory),
            Method::diis()
        );
        assert_eq!(maxmove.to_bits(), want.maxmove.unwrap_or(0.0).to_bits());
        let floor = want.noise_floor;
        assert_eq!(
            noise_eps.to_bits(),
            floor.map_or(0.0, |f| f.eps_g).to_bits()
        );
        assert_eq!(noise_c.to_bits(), NoiseFloor::new(0.0).c.to_bits());

        assert_eq!(
            control_bits(control_from_c(&full_control_default())),
            control_bits(want)
        );
        let floor_on = rgmin_control_t {
            noise_eps: 1e-3,
            ..full_control_default()
        };
        assert_eq!(
            control_from_c(&floor_on).noise_floor.map(floor_bits),
            Some(floor_bits(NoiseFloor::new(1e-3)))
        );
    }

    #[test]
    fn noise_eps_f_is_the_energy_noise_of_the_floor() {
        let with = |noise_eps: f64, noise_c: f64, noise_eps_f: f64| {
            let c = rgmin_control_t {
                noise_eps,
                noise_c,
                noise_eps_f,
                ..full_control_default()
            };
            control_from_c(&c).noise_floor.map(floor_bits)
        };
        // The value noise alone turns the floor on with the gradient
        // test off: no norm is below `c * sqrt(n) * 0`.
        assert_eq!(
            with(0.0, 3.0, 2e-8),
            Some(floor_bits(NoiseFloor::new(0.0).with_eps_f(2e-8)))
        );
        assert_eq!(
            Control::default()
                .with_noise_floor(NoiseFloor::new(0.0).with_eps_f(2e-8))
                .classify(1.0, 4),
            crate::Status::Iterating
        );
        assert_eq!(
            with(1e-3, 5.0, 2e-8),
            Some(floor_bits(
                NoiseFloor::new(1e-3).with_c(5.0).with_eps_f(2e-8)
            ))
        );
        // A non-positive factor keeps the default 3 for both tests.
        assert_eq!(
            with(-1.0, 0.0, 2e-8),
            Some(floor_bits(NoiseFloor::new(0.0).with_eps_f(2e-8)))
        );
        for off in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(with(0.0, 3.0, off), None, "noise_eps_f {off}");
            assert_eq!(
                with(1e-3, 3.0, off),
                Some(floor_bits(NoiseFloor::new(1e-3))),
                "noise_eps_f {off}"
            );
        }
    }

    #[test]
    fn control_init_at_the_revision_6_size_stops_before_noise_eps_f() {
        const MARK: f64 = 32.5;
        let mut c = rgmin_control_t {
            maxiter: 7,
            gtol: MARK,
            istep: MARK,
            memory: 7,
            maxmove: MARK,
            noise_eps: MARK,
            noise_c: MARK,
            require_convergence: 7,
            noise_eps_f: MARK,
            observer: None,
            observer_user: std::ptr::null_mut(),
        };
        let status = unsafe { rgmin_control_init(&mut c, RGMIN_CONTROL_REVISION6_SIZE) };
        assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS);
        let full = full_control_default();
        assert_eq!(c.maxiter, full.maxiter);
        assert_eq!(c.gtol.to_bits(), full.gtol.to_bits());
        assert_eq!(c.noise_c.to_bits(), full.noise_c.to_bits());
        assert_eq!(c.require_convergence, 0);
        assert_eq!(c.noise_eps_f.to_bits(), MARK.to_bits());

        // A revision 6 caller's bytes past its struct are not read.
        let (loaded, layout) = unsafe {
            load_control("test", &c, RGMIN_CONTROL_REVISION6_SIZE).expect("revision 6 size")
        };
        assert_eq!(layout, CLayout::Current);
        assert_eq!(loaded.noise_eps_f.to_bits(), 0.0_f64.to_bits());
        assert_eq!(control_from_c(&loaded).noise_floor.map(floor_bits), None);
        let (loaded, _) = unsafe {
            load_control("test", &c, size_of::<rgmin_control_t>()).expect("current size")
        };
        assert_eq!(loaded.noise_eps_f.to_bits(), MARK.to_bits());
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(RGMIN_CONTROL_REVISION6_SIZE, 64);
            assert_eq!(RGMIN_CONTROL_REVISION7_SIZE, 72);
            assert_eq!(size_of::<rgmin_control_t>(), 88);
        }
    }

    #[test]
    fn exp_default_is_exp_params_default() {
        let want = ExpParams::default();
        let rgmin_exp_t {
            a,
            c_stab,
            mu,
            r_nn,
            r_cut,
            length_x,
            length_y,
            length_z,
            recalc_mu,
        } = rgmin_exp_default();
        let [lx, ly, lz] = want.lengths.unwrap_or([0.0; 3]);
        let unset = |v: Option<f64>| v.unwrap_or(f64::NAN);
        assert_eq!(
            [a, c_stab, mu, r_nn, r_cut, length_x, length_y, length_z].map(f64::to_bits),
            [
                want.a,
                want.c_stab,
                unset(want.mu),
                unset(want.r_nn),
                unset(want.r_cut),
                lx,
                ly,
                lz
            ]
            .map(f64::to_bits)
        );
        assert_eq!(recalc_mu, i32::from(want.recalc_mu));
        assert_eq!(
            exp_bits(exp_params_from_c(&rgmin_exp_default())),
            exp_bits(want)
        );
    }

    #[test]
    fn scg_params_default_is_what_null_selects() {
        let want = scg_bits(ScgParams::default());
        let rgmin_scg_params_t {
            sigma0,
            lambda,
            lambda_limit,
            tol_sol,
            tol_func,
            conjugacy,
        } = rgmin_scg_params_default();
        assert_eq!(
            [sigma0, lambda, lambda_limit, tol_sol, tol_func].map(f64::to_bits),
            want
        );
        assert_eq!(
            conjugacy,
            rgmin_conjugacy_t::RGMIN_CONJUGACY_POLAK_RIBIERE as i32
        );
        let default = rgmin_scg_params_default();
        for raw in [&default as *const rgmin_scg_params_t, std::ptr::null()] {
            let (params, conjugacy) = scg_params_from_c(raw).unwrap();
            assert_eq!(scg_bits(params), want);
            assert_eq!(conjugacy, Conjugacy::PolakRibiere);
        }
    }

    #[test]
    fn scg_options_default_is_scg_options_default() {
        let want = ScgOptions::default();
        let rgmin_scg_options_t { step_tolerance } = rgmin_scg_options_default();
        assert_eq!(
            step_tolerance,
            rgmin_scg_step_tolerance_t::RGMIN_SCG_ABSOLUTE_INFINITY as i32
        );
        let default = rgmin_scg_options_default();
        for raw in [&default as *const rgmin_scg_options_t, std::ptr::null()] {
            let ScgOptions { step_tolerance } = scg_options_from_c(raw).unwrap();
            assert_eq!(step_tolerance, want.step_tolerance);
        }
    }

    #[test]
    fn eigen_params_default_is_eigen_params_default() {
        let want = EigenParams::default();
        let rgmin_eigen_params_t {
            kind,
            nev,
            krylov,
            max_iter,
            tol,
        } = rgmin_eigen_params_default();
        assert_eq!(kind, want.kind as i32);
        assert_eq!(
            [nev, krylov, max_iter].map(|v| v as usize),
            [want.nev, want.krylov, want.max_iter]
        );
        assert_eq!(tol.to_bits(), want.tol.to_bits());
        let default = rgmin_eigen_params_default();
        for raw in [&default as *const rgmin_eigen_params_t, std::ptr::null()] {
            assert_eq!(
                eigen_bits(eigen_params_from_c(raw).unwrap()),
                eigen_bits(want)
            );
        }
    }

    #[test]
    fn eigen_options_default_is_the_eigen_params_default() {
        let want = EigenParams::default();
        let rgmin_eigen_options_t { degree, extra } = rgmin_eigen_options_default();
        assert_eq!(
            [degree, extra].map(|v| v as usize),
            [want.degree, want.extra]
        );
        let default = rgmin_eigen_options_default();
        for raw in [&default as *const rgmin_eigen_options_t, std::ptr::null()] {
            let mut params = EigenParams::default();
            apply_eigen_options(&mut params, raw);
            assert_eq!(eigen_bits(params), eigen_bits(want));
        }
    }

    #[test]
    fn precon_init_decodes_to_the_rust_defaults() {
        let init = |kind| {
            let mut p = MaybeUninit::<rgmin_precon_t>::uninit();
            unsafe {
                rgmin_precon_init(p.as_mut_ptr(), kind);
                p.assume_init()
            }
        };
        assert_eq!(
            exp_bits(exp_params_from_precon(&init(RGMIN_PRECON_EXP), None)),
            exp_bits(ExpParams::default())
        );
        assert_eq!(
            lindh_bits(lindh_params_from_precon(&init(RGMIN_PRECON_LINDH), None)),
            lindh_bits(LindhParams::default())
        );
        assert_eq!(
            ff_bits(ff_params_from_precon(&init(RGMIN_PRECON_FF), None)),
            ff_bits(FfParams::default())
        );
    }

    #[test]
    fn a_lattice_reaches_every_metric_and_excludes_the_box_lengths() {
        let mut p = precon_blank(RGMIN_PRECON_LINDH);
        let vectors = [[4.0, 0.0, 0.0], [1.0, 5.0, 0.0], [0.0; 3]];
        let given = unsafe { caller_lattice(vectors.as_ptr().cast()) };
        assert_eq!(rows(given), rows(Some(vectors)));
        assert_eq!(unsafe { caller_lattice(std::ptr::null()) }, None);
        assert_eq!(lindh_params_from_precon(&p, given).cell, Some(vectors));
        assert_eq!(ff_params_from_precon(&p, given).cell, Some(vectors));
        assert_eq!(exp_params_from_precon(&p, given).cell, Some(vectors));
        p.cell = [4.0, 5.0, 0.0];
        let exp = exp_params_from_precon(&p, None);
        assert_eq!((exp.lengths, exp.cell), (Some([4.0, 5.0, 0.0]), None));
        let both = exp_params_from_precon(&p, given);
        assert!(ExpState::deferred(Neighbours::default(), both).is_err());
    }
}

#[cfg(test)]
mod stop_mapping_tests {
    use super::*;
    use crate::{Report, StopReason};

    const FINISHED: [(StopReason, rgmin_stop_t); 11] = [
        (StopReason::Converged, rgmin_stop_t::RGMIN_STOP_TOLERANCE),
        (StopReason::NoiseFloor, rgmin_stop_t::RGMIN_STOP_NOISE_FLOOR),
        (
            StopReason::StepTolerance,
            rgmin_stop_t::RGMIN_STOP_STEP_TOLERANCE,
        ),
        (StopReason::MaxIter, rgmin_stop_t::RGMIN_STOP_BUDGET),
        (
            StopReason::LineSearchFailed,
            rgmin_stop_t::RGMIN_STOP_LINE_SEARCH,
        ),
        (
            StopReason::LineSearchRounding,
            rgmin_stop_t::RGMIN_STOP_LINE_SEARCH_ROUNDING,
        ),
        (
            StopReason::PolishUnmet,
            rgmin_stop_t::RGMIN_STOP_POLISH_UNMET,
        ),
        (
            StopReason::EnergyTolerance,
            rgmin_stop_t::RGMIN_STOP_ENERGY_TOLERANCE,
        ),
        (StopReason::EvalBudget, rgmin_stop_t::RGMIN_STOP_EVAL_BUDGET),
        (
            StopReason::MachinePrecision,
            rgmin_stop_t::RGMIN_STOP_MACHINE_PRECISION,
        ),
        (
            StopReason::ObserverRequested,
            rgmin_stop_t::RGMIN_STOP_OBSERVER,
        ),
    ];

    fn one_shot(reason: StopReason) -> (rgmin_status_t, [f64; 2], rgmin_report_t) {
        let mut x = [7.0, 7.0];
        let t = unsafe { create_borrowed_f64_1d(x.as_mut_ptr(), 2, DLDeviceType::kDLCPU, 0) };
        let mut out = rgmin_report_t {
            value: -1.0,
            steps: 99,
            grad_norm: -1.0,
            stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
            converged: 0,
        };
        let mut rep = Report::new(2.5, Array1::from(vec![1.0, 2.0])).with_stop_reason(reason);
        rep.steps = 4;
        rep.grad_norm = 0.5;
        let st = write_one_shot(t, &mut out, &rep, CLayout::Current);
        unsafe { rgmin_tensor_free(t) };
        (st, x, out)
    }

    #[test]
    fn the_codes_keep_their_numbers() {
        assert_eq!(rgmin_stop_t::RGMIN_STOP_TOLERANCE as i32, 0);
        assert_eq!(rgmin_stop_t::RGMIN_STOP_NOISE_FLOOR as i32, 1);
        assert_eq!(rgmin_stop_t::RGMIN_STOP_STEP_TOLERANCE as i32, 2);
        assert_eq!(rgmin_stop_t::RGMIN_STOP_BUDGET as i32, 3);
        assert_eq!(rgmin_stop_t::RGMIN_STOP_LINE_SEARCH as i32, 4);
        assert_eq!(rgmin_stop_t::RGMIN_STOP_POLISH_UNMET as i32, 5);
        assert_eq!(rgmin_stop_t::RGMIN_STOP_ENERGY_TOLERANCE as i32, 6);
        assert_eq!(rgmin_stop_t::RGMIN_STOP_EVAL_BUDGET as i32, 7);
        assert_eq!(rgmin_stop_t::RGMIN_STOP_MACHINE_PRECISION as i32, 8);
        assert_eq!(rgmin_stop_t::RGMIN_STOP_LINE_SEARCH_ROUNDING as i32, 9);
        assert_eq!(rgmin_stop_t::RGMIN_STOP_OBSERVER as i32, 10);
    }

    #[test]
    fn a_finished_run_maps_each_reason_to_its_own_code() {
        for (reason, stop) in FINISHED {
            assert_eq!(finished_stop(reason), Some(stop), "{reason}");
        }
    }

    #[test]
    fn iterating_is_no_finished_stop() {
        assert_eq!(finished_stop(StopReason::Iterating), None);
    }

    #[test]
    fn a_step_in_progress_is_budget_and_the_rest_match_a_finished_run() {
        assert_eq!(
            step_stop(StopReason::Iterating),
            rgmin_stop_t::RGMIN_STOP_BUDGET
        );
        for (reason, stop) in FINISHED {
            assert_eq!(step_stop(reason), stop, "{reason}");
        }
    }

    #[test]
    fn a_one_shot_writes_the_point_and_the_stop_of_a_finished_run() {
        for (reason, stop) in FINISHED {
            let (st, x, out) = one_shot(reason);
            assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS, "{reason}");
            assert_eq!(x, [1.0, 2.0]);
            assert_eq!(out.stop, stop, "{reason}");
            assert_eq!((out.value, out.steps, out.grad_norm), (2.5, 4, 0.5));
        }
    }

    #[test]
    fn a_one_shot_refuses_a_run_still_iterating_and_writes_nothing() {
        let (st, x, out) = one_shot(StopReason::Iterating);
        assert_eq!(st, rgmin_status_t::RGMIN_INTERNAL_ERROR);
        assert_eq!(x, [7.0, 7.0]);
        assert_eq!(out.steps, 99);
        assert_eq!(out.stop, rgmin_stop_t::RGMIN_STOP_TOLERANCE);
        let message = unsafe { CStr::from_ptr(rgmin_last_error()) };
        assert!(message.to_string_lossy().contains("still iterating"));
    }
}

#[cfg(test)]
mod fire_config_tests {
    use super::*;

    fn control() -> rgmin_control_t {
        rgmin_control_t::default()
    }

    #[test]
    fn set_fire_config_keeps_the_two_step_overshoot_cap() {
        let ctrl = control();
        unsafe {
            let session = rgmin_solver_create(rgmin_method_t::RGMIN_FIRE2, &ctrl, 2);
            assert!(!session.is_null());
            assert!(!(*session).solver.fire_caps_two_step_overshoot());
            assert_eq!(rgmin_solver_set_fire_cap_two_step_overshoot(session, 1), 0);
            assert!((*session).solver.fire_caps_two_step_overshoot());
            assert_eq!(
                rgmin_solver_set_fire_config(session, 0.1, 1.0, 20, 1.1, 0.5, 0.25, 0.99),
                0
            );
            assert!((*session).solver.fire_caps_two_step_overshoot());
            assert_eq!(rgmin_solver_set_fire_cap_two_step_overshoot(session, 0), 0);
            assert_eq!(
                rgmin_solver_set_fire_config(session, 0.1, 1.0, 20, 1.1, 0.5, 0.25, 0.99),
                0
            );
            assert!(!(*session).solver.fire_caps_two_step_overshoot());
            rgmin_solver_free(session);
        }
    }

    #[test]
    fn push_pair_names_the_refusal_on_a_session_that_is_not_lbfgs() {
        let ctrl = control();
        let vector = [1.0, 0.5];
        unsafe {
            let session = rgmin_solver_create(rgmin_method_t::RGMIN_FIRE, &ctrl, 2);
            assert!(!session.is_null());
            set_last_error("");
            assert_eq!(
                rgmin_solver_push_pair(session, vector.as_ptr(), vector.as_ptr(), 2),
                1
            );
            let message = CStr::from_ptr(rgmin_last_error()).to_string_lossy();
            assert!(message.contains("rgmin_solver_push_pair"), "{message}");
            rgmin_solver_free(session);
        }
    }
}
