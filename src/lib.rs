//! Local first-order minimization over eindir objectives.
//!
//! This crate is the Rust rewrite of the C++ xtsci-optimize (its
//! xtensor heritage is where the old name came from). Conjugacy,
//! restart, and line search stay independent. Nonlinear CG is Nocedal and
//! Wright algorithm 5.4. Quasi-Newton methods (BFGS, L-BFGS, SR1, SR2),
//! Adam, steepest descent, and particle swarm share the same eindir
//! `DifferentiableObjective` handle. C and C++ reach these solvers
//! through an `rgmin_solver_t` session (`create` / `step` / `free`)
//! and the one-shot `rgmin_minimize` wrappers.
//!
//! The production unconstrained local method is [`Lbfgs`] with the eOn
//! cap ([`crate::LbfgsStep::Capped`] at [`EON_MAX_MOVE`]): limited-memory
//! BFGS (Nocedal-Wright 7.4) and no line search. The strong Wolfe
//! conditions (algorithms 3.5 and 3.6) are
//! [`crate::LbfgsStep::Wolfe`], and that search is opt-in.
//! [`lbfgs_direction`] applies a caller-supplied initial inverse Hessian
//! and does not evaluate an objective. [`minimize_lbfgs`] is the
//! cold-start dispatch used by [`minimize_method`].
//! [`minimize_rlbfgs`] is cautious limited-memory Riemannian BFGS. It
//! does not replace [`Lbfgs`].

#![warn(missing_docs)]
// Numerical kernels take their state as explicit arguments, and the
// small dense algebra indexes by position on purpose.
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

#[macro_use]
mod config;

/// AAA rational approximation and barycentric evaluation.
pub mod aaa;
/// Line-search strategies (Brent, Armijo, Goldstein, Wolfe/zoom).
pub mod linesearch;
/// Method selector (NLCG, BFGS family, Adam, steepest descent, PSO).
pub mod method;
/// Nonlinear conjugate-gradient conjugacy and restart.
pub mod nlcg;

/// Complex-contour inverse Laplace transforms (fixed-Talbot and Weeks/Laguerre)
/// and orthonormal Laguerre series evaluation.
pub mod inverse_laplace;
/// Multidimensional Laplace-anchored integration: Split-Laplace / Rue INLA CCD,
/// Pareto-Smoothed Importance Sampling (PSIS), and Neal slice MCMC + Meng–Wong bridge sampling.
pub mod laplace_quad;

mod accept;
mod adam;
/// Log-determinant and inertia of a banded symmetric matrix.
pub mod banded;
mod bb;
#[cfg(feature = "highs")]
mod box_objective;
mod cell;
/// Opt-in cell and position objective in ASE cell-filter coordinates.
pub mod cell_filter;
/// A-posteriori Newton--Kantorovich, adjoint, Morse-gap and
/// log-determinant bounds.
pub mod certificate;
/// Chord Newton: one factored Jacobian for several steps.
pub mod chord;
mod compact_tr;
/// CON checkpoint of an accepted point. Compiled only with `readcon`.
#[cfg(feature = "readcon")]
pub mod con_checkpoint;
/// `rgconf` Cap'n Proto patch overlay. Compiled with `conf`.
#[cfg(feature = "conf")]
pub mod conf;
/// Natural-parameter continuation of a solution branch.
pub mod continuation;
mod control;
mod diis;
/// Constrained BAOAB and RATTLE on an embedded manifold.
pub mod dynamics;
mod eon_cg;
mod error;
/// C ABI, gated behind the `capi` feature.
#[cfg(feature = "capi")]
#[allow(non_camel_case_types, missing_docs)]
pub mod ffi;
/// FIRE / FIRE 2.0 inertial first-order steps.
pub mod fire;
/// Gaussian-process-accelerated local geometry optimizer (GPMin).
pub mod gpmin;
/// GROMACS `integrator = steep` and `integrator = cg` rules.
pub mod gromacs;
/// Holonomic distance constraints (SHAKE, LINCS, SETTLE and RATTLE).
pub mod holonomic;
/// Matrix-free Newton: Hessian actions and Steihaug-Toint CG.
pub mod hvp;
/// Sella IRCTrustRegion / Gonzalez--Schlegel mass-weighted sphere.
pub mod irc_trust;
/// Restarted flexible GMRES, Eisenstat-Walker forcing, and unrestarted
/// right-preconditioned GMRES with typed telemetry.
pub mod krylov;
/// Persistent L-BFGS (Nocedal-Wright 7.4): the eOn cap by default,
/// strong Wolfe on request.
pub mod lbfgs;
mod lbfgs_plateau;
/// L-BFGS quadratic model solved by HiGHS.
#[cfg(feature = "highs")]
pub mod lbfgs_qp;
mod level_set;
/// Sparse Lindh model Hessian (`H0^{-1}` apply). The session preconditioner
/// is [`precon::Lindh`].
pub mod lindh;
/// Matrix-free lowest Hessian eigenpair and the block of k lowest pairs.
pub mod lowest_mode;
/// Sixth-order Magnus steps and the Padé matrix exponential.
pub mod magnus;
/// Matrix-free preconditioned MINRES with true-residual certification.
pub mod minres;
/// Moré and Wild computational-noise estimate and difference steps.
pub mod noise;
mod portable;

mod chase_eps;
/// DLA-Future partial-spectrum window.
pub mod dlaf_kind;
/// Closed EigenExa algorithm selection.
pub mod eigenexa_kind;
/// ELPA stage and spectrum settings.
pub mod elpa_kind;
/// Typed HiGHS solver and callback settings.
pub mod highs_kind;
#[cfg(feature = "libkrylov")]
mod libkrylov_eps;
#[cfg(feature = "primme")]
mod primme_eps;
#[cfg(feature = "slepc")]
mod slepc_eps;
/// Closed options for optional lowest-mode backends.
pub mod slepc_kind;

mod frozen;
/// Scalar majorant and radii-polynomial comparisons.
pub mod majorant;
/// Embedded Riemannian manifolds (manopt_cpp proj / retr / transp).
pub mod manifold;
/// MDMin: velocity Verlet with the velocity reset onto the force.
pub mod mdmin;
mod minimize;
/// Shifted Newton and Banerjee RFO on a dense Hessian.
pub mod newton;
mod observer;
/// ODE12r: adaptive first-order integration of the force.
pub mod ode12r;
mod oracle;
/// Bordered cyclic block determinants without the period product.
pub mod periodic;
/// Linear-storage factorization of periodic block-tridiagonal matrices.
pub mod periodic_block;
/// Extended-precision products of short periodic transfer matrices.
///
/// Omitted when `capi` is also enabled, so the C static library does
/// not link GMP and MPFR. `--features periodic-product` builds it.
#[cfg(all(feature = "periodic-product", not(feature = "capi")))]
pub mod periodic_product;
/// Geometry preconditioners: Exp, Lindh, and the bonded FF metric.
pub mod precon;
mod pso;
mod qn;
/// Sella QuasiNewton / QuasiNewtonIRC restricted step.
pub mod qn_irc;
mod qn_step;
/// Standard coordinates for central composite designs and one-dimensional rules.
pub mod quadrature;
/// Quick-min projection and Euler step.
pub mod quickmin;
/// Riemannian nonlinear conjugate gradient on the existing retraction.
pub mod rcg;
mod report;
mod restricted_trust;
/// Eckart projector and Horn / Coutsias alignment.
pub mod rigid;
/// Cautious limited-memory Riemannian BFGS (Huang, Absil, Gallivan).
pub mod rlbfgs;
/// Bracketed scalar roots by bisection and by Brent's method, and the place
/// where a yes/no question changes its answer.
pub mod root;
/// Tangent-space truncated conjugate gradients and trust-radius updates.
pub mod rtr;
/// Partitioned RFO steps that keep climbing the same mode of a cluster.
pub mod saddle_climb;
/// Moller scaled conjugate gradient (damped-model step, no line search).
pub mod scg;
/// Symmetric secant updates (PSB, SR1, Bofill) of a dense Hessian model.
pub mod secant;
/// Sella RFO, P-RFO, and restricted atomic step.
pub mod sella_step;
mod session;
/// Matrix-free Krylov primitives: preconditioned CG, deflated thick-restart
/// Lanczos, Gauss/Gauss-Radau Lanczos quadrature, and deflated SLQ log-determinant.
pub mod slq;
/// Small symmetric eigensolves and the secular trust step.
pub mod small_eigen;
mod sphere_lbfgs;
/// Stabilized quasi-Newton steps for noisy gradients, free or under
/// linear constraints.
pub mod sqnm;
mod stationary;
mod step;
/// One outer iteration. rgsaddle calls this; the host owns the loop.
pub mod stepper;
mod stop;
/// Dense dogleg and Sella trust-region steps.
pub mod trust;
/// Training-set memory and cap selection.
pub mod tune;
/// The vector seam: solver algebra behind one interface.
pub mod vecops;
/// Hardware-aware adaptive precision batching backed by `rgweave`.
pub mod weave;

pub use aaa::{AaaParams, Barycentric, Pole, aaa, chebyshev_pade_poles};
pub use accept::Accept;
pub use adam::{minimize_adam, minimize_adam_observed};
pub use banded::{BandedError, BandedLogDet, BandedOptions, BandedSymmetric, LeadingElimination};
pub use bb::bb1_length;
pub use cell_filter::{CellCoordinates, CellFilter, CellFilterError, CellSample};
pub use certificate::{
    AdjointFunctionalBar, CertificateError, FeedbackLogDet, InverseResidualBound, KantorovichBall,
    LogDetChange, MorseGap, SignedBlockProfile, SignedLogDetChange, adjoint_functional_bar,
    block_inverse_bounds, certify_morse_gap, feedback_logdet_direct, feedback_logdet_gate,
    feedback_logdet_majorant, feedback_logdet_scaled, inverse_residual_bound, kantorovich_ball,
    log_det_change, partitioned_inverse_bounds, signed_block_profile,
};
pub use chord::{
    ChordError, ChordMeasure, ChordOptions, ChordProblem, ChordResult, ChordSolution, ChordStatus,
    ChordStep, JacobianSource, chord_newton,
};
#[cfg(feature = "readcon")]
pub use con_checkpoint::{read_checkpoint, write_checkpoint};
pub use continuation::{
    ContinuationError, NaturalBranch, NaturalOptions, NaturalPath, StepControl, continue_natural,
};
pub use control::{Control, NoiseFloor, StopNorm};
pub use dlaf_kind::DlaFutureParams;
pub use dynamics::{
    DynamicsError, DynamicsReport, LangevinConfig, NveConfig, PhasePoint, PlanarWall, baoab, rattle,
};
pub use eigenexa_kind::{EigenExaAlgo, EigenExaParams};
pub use elpa_kind::{ElpaParams, ElpaSpectrum, ElpaStage, elpa_config, elpa_spectrum};
pub use eon_cg::{EonCg, EonCgReport, minimize_eon_cg, minimize_eon_cg_observed};
pub use error::{Error, Result};
pub use fire::{
    Fire2Extras, FireConfig, FireKind, FirePreset, FireTrace, FireVariant, guenole2020,
};
pub use gpmin::{
    GPMIN_DEFAULT_HYPERPARAM_MAXITER, GPMIN_DEFAULT_HYPERPARAM_TOL, GPMIN_DEFAULT_MAX_REFINEMENTS,
    GPMIN_DEFAULT_NOISE, GPMIN_DEFAULT_SCALE, GPMIN_DEFAULT_SURROGATE_MAXITER,
    GPMIN_DEFAULT_SURROGATE_MEMORY, GPMIN_DEFAULT_WEIGHT, GPMIN_UPDATED_BATCH_SIZE,
    GPMIN_UPDATED_BOUNDS, GPMIN_UPDATED_NOISE, GPMIN_UPDATED_SCALE, GPMIN_UPDATED_WEIGHT,
    GaussianProcess, GpMin, GpMinConfig, PriorStrategy, SquaredExponentialKernel,
    default_surrogate_gtol,
};
pub use gromacs::{
    GROMACS_CG_BETA_CAP, GROMACS_CG_EMSTEP_DEFAULT, GROMACS_CG_NSTCGSTEEP_DEFAULT,
    GROMACS_CG_WOLFE_C1, GROMACS_CG_WOLFE_C2, GROMACS_CG_WOLFE_MAXITER,
    GROMACS_LBFGS_LINESEARCH_MAXITER, GROMACS_LBFGS_MINSTEP_CHARACTERISTIC,
    GROMACS_LBFGS_NCORR_DEFAULT, GROMACS_LBFGS_REAL_EPS, GROMACS_LBFGS_RESET_STEP,
    GROMACS_LBFGS_STEP_REDUCTION, GROMACS_STEEP_EMSTEP_DEFAULT, GROMACS_STEEP_GROW,
    GROMACS_STEEP_MAX_CONSTRAINT_SHRINKS, GROMACS_STEEP_MIN_USTEP, GROMACS_STEEP_SHRINK,
    GROMACS_STEEP_SHRINK_BUDGET_CAP, GromacsCg, GromacsCgConfig, GromacsLbfgs, GromacsLbfgsConfig,
    GromacsSteep, GromacsSteepConfig, gromacs_lbfgs_energy_rise,
    gromacs_steep_max_constraint_shrinks,
};
pub use highs_kind::{
    HighsCCallback, HighsCallback, HighsCallbackKind, HighsCrossover, HighsOptions, HighsSolverKind,
};
pub use holonomic::{
    ConstraintAlgorithm, ConstraintError, ConstraintReport, ConstraintSolver, DistanceConstraints,
};
pub use hvp::{
    FdHvp, HessianVector, HvpOracle, IdentityPrecond, NystromPrecond, Preconditioner,
    TryHessianVector, minimize_newton_cg, minimize_newton_cg_observed, minimize_newton_cg_precond,
    minimize_newton_cg_precond_observed, polish_hvp, steihaug_cg, steihaug_pcg,
};
pub use irc_trust::{IrcTrust, sqrt_masses_3n};
pub use krylov::{
    BatchOperatorError, BlockGmresFailure, EisenstatWalker, Fgmres, FgmresReport, FgmresStatus,
    FgmresStep, GmresFailure, GmresOptions, GmresRun, GmresStatus, Identity as KrylovIdentity,
    IdentityError as KrylovIdentityError, KrylovIteration, KrylovObserver, KrylovRecord,
    KrylovRefusal, LinearOperator, NoObserver, Preconditioner as KrylovPreconditioner, fgmres,
    gmres_right, gmres_right_block,
};
pub use lbfgs::{
    EON_FINITE_DIFFERENCE, EON_INVERSE_CURVATURE, EON_MAX_MOVE, GradNorm, LBFGSB_FACTR,
    LBFGSB_FTOL, Lbfgs, LbfgsBuilder, LbfgsH0, LbfgsPairs, LbfgsStep, lbfgs_bb2_inverse_scale,
    lbfgs_direction, lbfgs_exclude_nonpositive_block,
};
#[cfg(feature = "highs")]
pub use lbfgs_qp::HighsStep;
pub use level_set::LevelSetConstraint;
pub use lindh::{LindhSpec, apply_inverse};
pub use linesearch::{
    LineSearch, LineSearchOptions, LineSearchResult, LineSearchStopReason, SearchStep,
    SuppliedSearch,
};
pub use lowest_mode::{
    ApplyBlockPreconditioner, ApplyHessian, ApplyPreconditioner, Block3Jacobi, BlockLobpcg,
    BlockLobpcgOptions, BlockResidualStop, BlockRitzProducts, DENSE_EIGEN_CUTOFF, DiagonalJacobi,
    EigenParams, Eigenpair, Eigenpairs, EigensolverKind, LowestMode, PreconditionerKind,
    TryApplyHessian, lowest_eigenpair, lowest_eigenpairs, lowest_eigenpairs_precond,
    lowest_eigenpairs_projected, lowest_mode, lowest_mode_chase, lowest_mode_dense,
    lowest_mode_dlaf, lowest_mode_eigenexa, lowest_mode_libkrylov, lowest_mode_precond,
    lowest_mode_precond_with, lowest_mode_primme, lowest_mode_slepc, lowest_mode_with,
    try_block_lobpcg, try_lowest_eigenpairs, try_lowest_eigenpairs_precond,
};
#[cfg(feature = "descriptor")]
pub use manifold::DescriptorManifold;
pub use manifold::{
    AffineHyperplane, CenteredMatrix, ComplexCircle, Constant, ConstraintReaction,
    EuclideanComplex, Grassmann, Hyperbolic, Manifold, ManifoldFactor, ManifoldKind, MassMetric,
    Multinomial, MultinomialDoublyStochastic, MultinomialSymmetric, Oblique, PoincareBall,
    Positive, RiemannianManifold, SkewSymmetric, Spd, SpdMetric, SphereComplex, StiefelNp,
    StiefelRetraction, Symmetric, Unitary, constraint_reaction, tangent_dimension,
};
pub use mdmin::{ASE_DT as MDMIN_DT, ASE_MAXSTEP as MDMIN_MAXSTEP, MdMinState, mdmin_displacement};
pub use method::Method;
pub use minimize::{
    minimize, minimize_gromacs_lbfgs, minimize_method, minimize_method_hess,
    minimize_method_hess_observed, minimize_method_hvp, minimize_method_hvp_observed,
    minimize_method_observed,
};
pub use minres::{
    BoundedKrylovSolve, MinresAcceptance, MinresError, MinresFailure, MinresOptions, MinresRun,
    MinresStatus, MinresVector, minres_solve_bounded, minres_solve_precond,
    minres_solve_precond_with, minres_solve_with,
};
pub use newton::{
    BunchKaufman, HessianObjective, HessianOracle, LdlError, LdlInertiaBound, NewtonKind,
    ShiftedLdlCertificate, ShiftedLdlRefusal, backward_error_floor, certify_shifted_ldlt_inertia,
    ldl_inertia_with_backward_bound, minimize_newton, minimize_newton_observed,
    newton_decrement_acceptable, polish_newton,
};
pub use nlcg::{Conjugacy, ConjugacyContext, Restart};
pub use noise::{
    DEFAULT_M, NoiseEstimate, NoiseFlag, ValueGradientNoise, ecnoise, estimate_second,
    estimate_third, forward_step, gradient_dr, line_values, next_spacing, sample_gradient_noise,
    sample_gradient_noise_k, sample_noise, sample_value_gradient_noise,
};
pub use observer::{IterationObserver, IterationView, ObserverSignal};
pub use ode12r::{
    Ode12rScheme, Ode12rState, Ode12rVerdict, inf_norm as ode12r_inf_norm,
    local_error as ode12r_local_error, taken_step as ode12r_taken_step,
};
pub use oracle::Oracle;
pub use precon::exp_gate_open;
pub use precon::{
    AngleTerm, BondTerm, DEFAULT_PRECON_RTOL, DihedralTerm, Exp, ExpParams, ExpPcKind, Ff,
    FfParams, FfTerms, GeometryKind, Ghost, Lindh, LindhParams, MorseTerm, N_LINDH, N_PAR_ASSEMBLE,
    N_PAR_EXP_APPLY, N_PAR_EXP_SOLVE, N_PAR_LINDH_APPLY, N_PAR_LINDH_SOLVE, Neighbours,
    OptimizerFamily, PreconChoice, PreconSpec, bonded_terms, bonded_terms_in_cell, estimate_mu,
    max_atom_displacement, nearest_neighbour_distance, needs_rebuild, select_precon, sine_probe,
};
#[cfg(feature = "descriptor")]
pub use precon::{DescriptorParams, DescriptorPrecon};
pub use pso::{minimize_pso, minimize_pso_observed};
pub use qn::{
    SR1_DENOMINATOR_SKIP, minimize_bfgs, minimize_lbfgs, minimize_sd, minimize_sr1, minimize_sr2,
};
pub use qn_irc::{
    BfgsModel, HESSIAN_CURVATURE_FLOOR, bfgs_hessian_update, bfgs_hessian_update_checked, mw_pair,
    qn_get_s, qn_irc_get_s, qn_irc_restricted, qn_irc_restricted_identity, qn_restricted, to_mw,
};
pub use qn_step::QnStep;
pub use quickmin::{
    QuickMinOptions, QuickMinState, quickmin_baseline, quickmin_displacement, quickmin_project,
    quickmin_rescale_velocity,
};
pub use rcg::{
    RCG_GRAD_TOL, RCG_HAGER_ZHANG_ETA, RCG_INITIAL_STEP, RCG_MAX_ITER, RCG_WOLFE_C1, RCG_WOLFE_C2,
    RCG_WOLFE_MAX_ITER, RcgBeta, RcgMin, RcgOptions, RcgTransport, minimize_rcg, scaled_transport,
};
pub use report::{Report, Status, StopReason, UnresolvedCurvature};
pub use rigid::{
    RigidMode, RigidRequest, RigidWorkspace, SuperpositionError, align_rigid,
    quaternion_from_spectrum, rigid_quaternion, rigid_rotation, rotation_about_origin,
};
pub use rlbfgs::{
    HUANG_ARMIJO, HUANG_BACKTRACK, HUANG_CAUTIOUS_SLOPE, HUANG_GRADIENT_RATIO,
    HUANG_LINESEARCH_MAX, HUANG_MEMORY, Rlbfgs, minimize_rlbfgs, minimize_rlbfgs_observed,
};
pub use saddle_climb::SaddleClimb;
pub use scg::{
    DirectionalCurvature, ScgOptions, ScgParams, ScgStepTolerance, minimize_scg,
    minimize_scg_exact, minimize_scg_exact_with_options, minimize_scg_exact_with_options_observed,
    minimize_scg_with_options, minimize_scg_with_options_observed,
};
pub use sella_step::{prfo_restricted, ras_clip, rfo_get_s, rfo_restricted, ts_bfgs_update};
pub use session::Solver;
pub use session::drive::EonFeat;
pub use slepc_kind::{SlepcParams, SlepcPmat, SlepcStKind};
pub use slq::{
    DeflatedPair, ExtremePairsConfig, ExtremePairsReport, HutchPpConfig, PcgConfig, PcgResult,
    PcgStatus, ProbeStrategy, QuadratureEstimate, SlqConfig, SlqDeflation, SlqHutchPpOptions,
    SlqLogDetReport, SlqMoments, SlqStoppingRule, TridiagEigh, gauss_radau_tridiag,
    lanczos_extreme_pairs, lanczos_quadrature_fn, lanczos_quadrature_log, pcg_solve,
    slq_logdet_deflated, slq_logdet_deflated_with_cv, slq_logdet_hutchpp, student_t_quantile,
    sym_eigh, tridiag_eigh,
};
pub use small_eigen::{
    SmallEigenError, SymmetricEig, TridiagVectors, TridiagonalEig, TrustStep, jacobi_symmetric,
    jacobi_symmetric_fixed, jacobi_symmetric_limited, symmetric_eigh, symmetric_tridiagonalized,
    tridiagonal_eig, tridiagonal_eig_in_place, trust_region_step,
};
pub use sqnm::{Sqnm, SqnmConfig, SqnmPlane, SqnmStep};
pub use stationary::{
    LowestCurvature, NegativeSpectrum, PathSettings, STATIONARY_FORMAT, SolverIdentity,
    StationaryError, StationaryPoint,
};
pub use step::DEFAULT_ATOM_MAXMOVE;
pub use stepper::Stepper;
pub use trust::{RestrictedStep, TrustRegion};
pub use tune::{TrainRow, select_train_setting};
pub use weave::{
    GpHyperparamGridResult, WeaveSolverBatcher, default_gp_cholesky_budget,
    default_krylov_dot_budget, shared_executor as weave_executor, topology_par_chunk_len,
};
