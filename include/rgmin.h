#ifndef RGMIN_H
#define RGMIN_H

/* Crate version. cargo cinstall ships this header. */
#define RGMIN_H_MAJOR 2
#define RGMIN_H_MINOR 6
#define RGMIN_H_PATCH 1

#ifdef __cplusplus
extern "C" {
#endif

#include <stddef.h>
#include <stdint.h>
#include <dlpack/dlpack.h>

/* dlpack names the struct and does not typedef it. C requires the alias.
 * C++ already accepts the struct name as a type. */
typedef struct DLManagedTensorVersioned DLManagedTensorVersioned;

/* The direct eindir entry point only needs opaque handles here. Consumers
 * that use eindir_core's constructors can include its full header first.
 * librgmin re-exports eindir-core's C ABI (eindir_core_abi_*,
 * eindir_core_version, eindir_last_error, eindir_objective_* including
 * the descriptor queries, and eindir_try_objective_*), so a caller of
 * rgmin_minimize_eindir that links only librgmin builds the objective
 * with eindir_objective_new and the stamp with eindir_core_abi_stamp.
 * eindir-core's header declares them. */
#if defined(__has_include)
#  if __has_include(<eindir-core.h>)
#    include <eindir-core.h>
#  else
typedef struct eindir_objective_t eindir_objective_t;
typedef struct eindir_abi_stamp_t eindir_abi_stamp_t;
#  endif
#else
#  include <eindir-core.h>
#endif

/** \file rgmin.h
 *  \brief C ABI for dest rgmin.
 *
 *  Solvers live in Rust. This header is the C entry:
 *  \ref rgmin_minimize over dlpk \c DLManagedTensorVersioned tensors.
 *  include/xts.h is a compatibility alias for old hosts.
 *
 *  Every struct a caller fills in starts from its initializer, which
 *  returns the Rust defaults: \ref rgmin_control_default,
 *  \ref rgmin_exp_default, \ref rgmin_scg_params_default,
 *  \ref rgmin_scg_options_default, \ref rgmin_rcg_options_default,
 *  \ref rgmin_rlbfgs_default, \ref rgmin_eigen_params_default,
 *  \ref rgmin_eigen_options_default and \ref rgmin_precon_init. Assign
 *  only the fields to change. A field added in a later revision then
 *  holds its default. In an uninitialised struct it holds stack bytes,
 *  and in a zeroed one it holds 0, which is not always the default.
 */

/** Status of an ABI call. */
typedef enum rgmin_status_t {
    RGMIN_SUCCESS = 0,
    RGMIN_INVALID_PARAMETER = 1,
    RGMIN_INTERNAL_ERROR = 2,
    /** Tensor device is not CPU. The ABI stays stable for a later CUDA path. */
    RGMIN_UNSUPPORTED_DEVICE = 3,
    /** Named eigensolver is not linked in this build. */
    RGMIN_UNAVAILABLE = 4,
    /** A distance constraint set was refused or could not be met.
     *  \ref rgmin_last_constraint_error names the kind. ABI minor 31. */
    RGMIN_CONSTRAINT_ERROR = 5,
    /** An opt-in unmet stop. \c x and \c out still hold the report.
     *  ABI minor 49. */
    RGMIN_UNMET_STOP = 6,
    /** Strict convergence failed. \c x and \c out still hold the report.
     *  ABI minor 55. */
    RGMIN_NOT_CONVERGED = 7,
    /** Dense Hessian update left every stored bit unchanged.
     *  The formula stored the same bits, or an SR1 step, gradient
     *  change, or denominator was not finite. A curvature-floor
     *  refusal is \ref RGMIN_HESSIAN_CURVATURE_REFUSED.
     *  ABI minor 73. Before ABI minor 77 this code also reported
     *  the floor. */
    RGMIN_HESSIAN_UPDATE_SKIPPED = 8,
    /** Curvature floor refused a dense Hessian update. The buffer
     *  is unchanged and \ref rgmin_last_error names the product.
     *  ABI minor 77. */
    RGMIN_HESSIAN_CURVATURE_REFUSED = 9
} rgmin_status_t;

/** Compatibility identity for this C ABI. */
typedef struct rgmin_abi_stamp_t {
    uint16_t abi_major;
    uint16_t abi_minor;
    uint16_t layout_revision;
} rgmin_abi_stamp_t;

#define RGMIN_ABI_VERSION_MAJOR 1
#define RGMIN_ABI_VERSION_MINOR 87
/* 37 linesearch, 38 lbfgs_direction, 39 rgmin_lowest_eigenpairs.
 * 40 is the 0.6.0 union with the 0.5.2 C surface.
 * 41 rgmin_manifold_handle_t, 42 rgmin_lowest_eigenpairs_ex,
 * 43 rgmin_lbfgs_pairs_push_rho, 44 rgmin_solver_set_power,
 * 45 rgmin_solver_set_lbfgs_trust (Burdakov ray, not set_lbfgs_trust),
 * 46 rgmin_control_default and the other struct initializers,
 * 47 level-set constraint setters,
 * 48 rgmin_solver_set_fire_cap_two_step_overshoot,
 * 49 stop reasons LINE_SEARCH and POLISH_UNMET, RGMIN_UNMET_STOP,
 *    the two session setters, rgmin_backward_error_floor, and the
 *    *_opts one-shots. rgmin_control_t is unchanged.
 * 50 etol and max_evals stops, RGMIN_STOP_ENERGY_TOLERANCE and
 *    RGMIN_STOP_EVAL_BUDGET. rgmin_control_t is unchanged.
 * 51 rgmin_minimize_rlbfgs and rgmin_rlbfgs_default. rgmin_control_t
 *    is unchanged.
 * 52 RGMIN_GROMACS_STEEP, RGMIN_STOP_MACHINE_PRECISION,
 *    rgmin_solver_set_gromacs_steep, and
 *    rgmin_gromacs_steep_max_constraint_shrinks.
 * 53 rgmin_minimize_eindir_opts. rgmin_control_t is unchanged.
 * 54 RGMIN_GROMACS_CG and rgmin_solver_set_gromacs_cg.
 * 55 require_convergence, the report converged flag,
 *    RGMIN_NOT_CONVERGED, and rgmin_solver_set_require_convergence.
 * 56 rgmin_manifold_rigid_quotient, rgmin_rtr_tcg_solve,
 *    rgmin_rtr_radius_update, rgmin_lowest_eigenpair_on_manifold,
 *    rgmin_lowest_eigenpairs_projected. rgmin_control_t is unchanged.
 * 57 RGMIN_STOP_LINE_SEARCH_ROUNDING. rgmin_control_t is unchanged.
 * 64 stop-reporting fixes and eindir one-shots that name the called
 *    entry in rgmin_last_error while preserving callback-failure errors.
 *    No C symbols or struct layouts change.
 * 65 RGMIN_RCG, rgmin_rcg_options_t, rgmin_rcg_options_default and
 *    rgmin_minimize_rcg. rgmin_rcg_options_t is a new struct, so the
 *    layout revision stays 6.
 * 66 rgmin_vec_precond_fn, rgmin_minimize_hvp_precond and
 *    rgmin_minimize_hvp_precond_sized. No struct changes, so the layout
 *    revision stays 6.
 * 67 RGMIN_GROMACS_LBFGS and rgmin_solver_set_gromacs_lbfgs.
 *    rgmin_control_t is unchanged.
 * 68 noise_eps_f on rgmin_control_t and RGMIN_CONTROL_REVISION6_SIZE.
 *    The struct grows, so the layout revision becomes 7.
 * 69 rgmin_solver_set_fixed_h0 and rgmin_solver_set_ase_linesearch.
 *    rgmin_control_t is unchanged.
 * 72 rgmin_solver_set_highs_time_limit and rgmin_solver_highs_timeouts.
 *    No struct changes, so the layout revision stays 7.
 * 73 rgmin_bfgs_hessian_update, the dense BFGS Hessian update, and
 *    RGMIN_HESSIAN_UPDATE_SKIPPED (8, after RGMIN_NOT_CONVERGED).
 *    No struct changes, so the layout revision stays 7.
 * 74 rgmin_solver_set_cg_probe. No struct changes, so the layout
 *    revision stays 7.
 * 75 rgmin_sr1_hessian_update, the dense SR1 Hessian update.
 *    No struct changes, so the layout revision stays 7.
 * 76 rgmin_lbfgs_bb2_inverse_scale and
 *    rgmin_lbfgs_exclude_nonpositive_block. The scale is (s . y) / (y . y)
 *    when that quotient is finite and positive, and the caller's fallback
 *    otherwise. The block helper zeros one s and y span whose index-order
 *    dot is finite and not positive. No struct changes, so the layout
 *    revision stays 7.
 * 77 RGMIN_HESSIAN_CURVATURE_REFUSED (9, after
 *    RGMIN_HESSIAN_UPDATE_SKIPPED), RGMIN_HESSIAN_CURVATURE_FLOOR, and
 *    RGMIN_SR1_DENOMINATOR_SKIP. A curvature-floor refusal from
 *    rgmin_bfgs_hessian_update or rgmin_sr1_hessian_update returns
 *    the new status and rgmin_last_error names the product. Code 8
 *    stays the no-op in which the formula stores the same bits, and
 *    the SR1 no-op for a step, gradient change, or denominator that
 *    is not finite. Before this minor the floor refusal returned
 *    code 8. No struct changes, so the layout revision stays 7.
 * 78 rgmin_solver_set_exp_mu_floor. A finite exponential energy-scale
 *    estimate below 1 becomes 1 when the floor is on. The default is
 *    off. No struct changes, so the layout revision stays 7.
 * 79 rgmin_solver_set_masses returns rgmin_status_t. A mass table that
 *    is not one mass per atom returns RGMIN_INVALID_PARAMETER and leaves
 *    the stored table unchanged. An empty table or a null pointer still
 *    clears to unit mass. A null session returns RGMIN_INVALID_PARAMETER.
 *    No struct changes, so the layout revision stays 7.
 * 80 rgmin_solver_set_cell_block. No struct changes, so the layout
 *    revision stays 7.
 * 81 optional observer and observer_user on rgmin_control_t,
 *    RGMIN_STOP_OBSERVER, and RGMIN_CONTROL_REVISION7_SIZE.
 *    The struct grows, so the layout revision becomes 8.
 * 82 rgmin_solver_set_fire_config. A FIRE session takes dt, dt_max,
 *    n_min, f_inc, f_dec, alpha and f_alpha. alpha may be zero. n_min
 *    above PTRDIFF_MAX is refused. The two-step overshoot cap stays.
 *    No struct changes, so the layout revision stays 8.
 * 83 RGMIN_MDMIN. The time step is istep, the per-atom cap is the
 *    session atom cap, and a positive maxmove also caps the Euclidean
 *    step. No struct changes, so the layout revision stays 8.
 * 84 rgmin_ccd_layout and rgmin_ccd_point. Layout revision 8.
 * 85 rgmin_solver_unresolved_curvature. Layout revision 8.
 * 86 rgmin_legendre_rule. Layout revision 8.
 * 87 rgmin_solver_set_precon_lattice, a geometry preconditioner in any
 *    periodic cell, and rgmin_precon_hessian, the model Hessian of the
 *    Lindh and the bonded metric. No struct changes, so the layout
 *    revision stays 8. */
#define RGMIN_ABI_LAYOUT_REVISION 8
/* Layout revision 8. rgmin_control_t is maxiter, gtol, istep, memory,
 * maxmove, noise_eps, noise_c, require_convergence, noise_eps_f,
 * observer, observer_user. Revision 7 ended at noise_eps_f.
 * Revision 6 ended at require_convergence. maxmove > 0 is the
 * Euclidean cap; 0 keeps the defaults, including the default per-atom
 * cap; a negative value leaves every step cap off.
 * rgmin_report_t is value, steps, grad_norm, stop, converged.
 * Revision 5 was value, steps, grad_norm, stop. Both sides shipped
 * those structs as revision 4 with different fields, so the union was
 * revision 5. */

/** Solver selector. \c RGMIN_LBFGS is the production unconstrained method. */
typedef enum rgmin_method_t {
    RGMIN_POLAK_RIBIERE = 0,
    RGMIN_FLETCHER_REEVES = 1,
    RGMIN_BFGS = 2,
    RGMIN_LBFGS = 3,
    RGMIN_SR1 = 4,
    RGMIN_ADAM = 5,
    RGMIN_STEEPEST = 6,
    RGMIN_SR2 = 7,
    RGMIN_PSO = 8,
    RGMIN_HESTENES_STIEFEL = 9,
    RGMIN_DAI_YUAN = 10,
    RGMIN_CONJUGATE_DESCENT = 11,
    RGMIN_HAGER_ZHANG = 12,
    RGMIN_LIU_STOREY = 13,
    RGMIN_FR_PR = 14,
    RGMIN_NEWTON = 15,
    RGMIN_RFO = 16,
    RGMIN_FIRE = 17,
    RGMIN_BB = 18,
    RGMIN_DOGLEG = 19,
    RGMIN_FIRE2 = 20,
    /** Quick-min. Released 0.5.2 discriminant. */
    RGMIN_QUICKMIN = 21,
    /** Pulay residual subspace. memory 0 means 6 stored pairs. */
    RGMIN_DIIS = 22,
    /** ODE12r: adaptive Euler on the (preconditioned) force. */
    RGMIN_ODE12R = 23,
    /** Steihaug-Toint Newton-CG. Released 0.5.2 discriminant. */
    RGMIN_NEWTON_CG = 24,
    /** Newton-CG with a Nyström preconditioner. Released 0.5.2 discriminant. */
    RGMIN_NEWTON_PCG = 25,
    /** Polak-Ribiere-Polyak, max(0, beta). Develop surface, past the released slots. */
    RGMIN_POLAK_RIBIERE_PLUS = 26,
    /** Polak-Ribiere with the eOn Powell restart at 0.5. Develop surface. */
    RGMIN_EON_CG = 27,
    /** GROMACS integrator = steep. ABI minor 52. */
    RGMIN_GROMACS_STEEP = 28,
    /** GROMACS-style Polak-Ribiere direction update with strong-Wolfe line search. ABI minor 54. */
    RGMIN_GROMACS_CG = 29,
    /** Riemannian CG. PRP+ and the scaled transport. ABI minor 65.
     *  rgmin_minimize_rcg carries the other coefficients. */
    RGMIN_RCG = 30,
    /** GROMACS integrator = l-bfgs. ABI minor 67. */
    RGMIN_GROMACS_LBFGS = 31,
    /** MDMin. ABI minor 83. The time step is the control istep; the per-atom cap is the session atom cap.
     *  A positive maxmove also caps the Euclidean length of the step. */
    RGMIN_MDMIN = 32
} rgmin_method_t;

/** Parse a method token. Case is ignored; hyphens and spaces match underscores.
 *  \c newton-cg and \c newton_cg are the same method. Returns
 *  \c RGMIN_INVALID_PARAMETER on an unknown or non-UTF-8 name. */
rgmin_status_t rgmin_method_from_name(const char *name, rgmin_method_t *out);

/** Conjugacy coefficient β. Closed leaf subset of dest Conjugacy
 *  (src/nlcg). Integers are dest declaration order. Hybrid stays
 *  Rust-only. This is not rgmin_method_t (that enum is the solver axis). */
typedef enum rgmin_conjugacy_t {
    RGMIN_CONJUGACY_FLETCHER_REEVES = 0,
    RGMIN_CONJUGACY_POLAK_RIBIERE = 1,
    RGMIN_CONJUGACY_HESTENES_STIEFEL = 2,
    RGMIN_CONJUGACY_DAI_YUAN = 3,
    RGMIN_CONJUGACY_CONJUGATE_DESCENT = 4,
    RGMIN_CONJUGACY_HAGER_ZHANG = 5,
    RGMIN_CONJUGACY_LIU_STOREY = 6,
    RGMIN_CONJUGACY_FR_PR = 7,
    /** max(0, Polak-Ribiere). Leaf 8. ABI minor 35. */
    RGMIN_CONJUGACY_POLAK_RIBIERE_PLUS = 8
} rgmin_conjugacy_t;
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(rgmin_conjugacy_t) == sizeof(int32_t),
               "rgmin_conjugacy_t is i32-wide; do not build this header with -fshort-enums");
#endif

/**
 * Why a finished minimization stopped. A session step that has not
 * stopped reports \c RGMIN_STOP_BUDGET. No code names a run in progress.
 */
typedef enum rgmin_stop_t {
    RGMIN_STOP_TOLERANCE = 0,
    RGMIN_STOP_NOISE_FLOOR = 1,
    RGMIN_STOP_STEP_TOLERANCE = 2,
    RGMIN_STOP_BUDGET = 3,
    /** No step was accepted. ABI minor 49. */
    RGMIN_STOP_LINE_SEARCH = 4,
    /** A backward-error polish did not meet its test. ABI minor 49. */
    RGMIN_STOP_POLISH_UNMET = 5,
    /** The relative energy change between accepted steps fell below the
     *  rgmin_solver_set_etol value. ABI minor 50. */
    RGMIN_STOP_ENERGY_TOLERANCE = 6,
    /** The rgmin_solver_set_max_evals budget was spent. ABI minor 50. */
    RGMIN_STOP_EVAL_BUDGET = 7,
    /** GROMACS-style steep or conjugate-gradient minimization could not
     *  represent another coordinate change. ABI minor 52. */
    RGMIN_STOP_MACHINE_PRECISION = 8,
    /** Wolfe zoom stopped when rounding blocked progress. ABI minor 57. */
    RGMIN_STOP_LINE_SEARCH_ROUNDING = 9,
    /** A host observer requested an early stop. ABI minor 81. */
    RGMIN_STOP_OBSERVER = 10
} rgmin_stop_t;
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(rgmin_stop_t) == sizeof(int32_t),
               "rgmin_stop_t is i32-wide; do not build this header with -fshort-enums");
#endif

/** Outer-loop controls. Start from \ref rgmin_control_default and assign
 *  the fields to change. Neither an uninitialised nor a zeroed struct is
 *  the default. A stray positive \c noise_eps turns on the noise-floor
 *  stop. \c memory is the L-BFGS pair cap; 0 selects the method's own.
 *  \c istep <= 0 selects 1. An energy-tested steepest, BFGS, SR1, SR2, BB or
 *  unpreconditioned CG session then takes min(1, 1/||g||) at its first
 *  step as the step scale, until rgmin_solver_forget or
 *  rgmin_solver_rebase. */

/** Decision returned by \ref rgmin_observer_fn. ABI minor 81. */
typedef enum rgmin_observer_action_t {
    RGMIN_OBSERVER_CONTINUE = 0,
    RGMIN_OBSERVER_STOP = 1
} rgmin_observer_action_t;
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(rgmin_observer_action_t) == sizeof(int32_t),
               "rgmin_observer_action_t is i32-wide; do not build this header with -fshort-enums");
#endif

/** Called once per accepted iteration. \a x points at \a n doubles that
 *  are valid only during the callback. \a grad_norm is the stationarity
 *  measure the minimizer already reports, and \a step_length is the
 *  Euclidean length of the accepted coordinate change. Particle swarm
 *  passes a non-finite \a grad_norm. Return \c RGMIN_OBSERVER_STOP to
 *  end the run with \c RGMIN_STOP_OBSERVER. A null function pointer
 *  leaves the hook off. The one-shot, Hessian, Hessian-vector, eindir,
 *  SCG and Riemannian L-BFGS entries read it when \c ctrl_size covers
 *  these fields. \c rgmin_solver_create does not. ABI minor 81. */
typedef rgmin_observer_action_t (*rgmin_observer_fn)(void *user, size_t iteration,
                                                     const double *x, size_t n, double value,
                                                     double grad_norm, double step_length);

typedef struct rgmin_control_t {
    size_t maxiter;
    double gtol;
    double istep;
    size_t memory;
    /** > 0 Euclidean cap; 0 or NaN keeps defaults (including the per-atom
     *  cap); < 0 or +inf leaves every step cap off. Layout revision 5. */
    double maxmove;
    /** Gradient-projection noise. <= 0 leaves the floor off. */
    double noise_eps;
    /** Floor factor. <= 0 selects 3. */
    double noise_c;
    /** Nonzero returns RGMIN_NOT_CONVERGED when the gradient norm is
     *  not below gtol. Zero keeps the report. ABI minor 55. */
    int32_t require_convergence;
    /** Noise of the objective value. <= 0 leaves the value test off.
     *  With \c c the floor factor \c noise_c, a line search that finds
     *  no trial whose decrease clears \c c * noise_eps_f, and a
     *  Newton-CG trust region trial that is refused while its model
     *  predicts a reduction of at most \c c * noise_eps_f, stop with
     *  \c RGMIN_STOP_NOISE_FLOOR at the last accepted point, which is
     *  written to \c x. It acts with or without a positive
     *  \c noise_eps. A few units in the last place of the objective
     *  value is the rounding noise of a value computed in double
     *  precision. ABI minor 68, layout revision 7. */
    double noise_eps_f;
    /** Per-iteration observer. Null leaves the hook off. ABI minor 81,
     *  layout revision 8. */
    rgmin_observer_fn observer;
    /** Passed through to \c observer. */
    void *observer_user;
} rgmin_control_t;
/** \c sizeof(rgmin_control_t) for a layout revision 5 caller: the
 *  fields through \c noise_c. ABI minor 55. */
#define RGMIN_CONTROL_REVISION5_SIZE offsetof(rgmin_control_t, require_convergence)
/** \c sizeof(rgmin_control_t) for a layout revision 6 caller: the
 *  fields through \c require_convergence. ABI minor 68. */
#define RGMIN_CONTROL_REVISION6_SIZE offsetof(rgmin_control_t, noise_eps_f)
/** \c sizeof(rgmin_control_t) for a layout revision 7 caller: the
 *  fields through \c noise_eps_f. ABI minor 81. */
#define RGMIN_CONTROL_REVISION7_SIZE offsetof(rgmin_control_t, observer)
/** Fill \a c with the Rust \c Control::default for a caller that
 *  compiled \a struct_size as \c sizeof(rgmin_control_t).
 *  \c RGMIN_CONTROL_REVISION5_SIZE writes the fields through
 *  \c noise_c, \c RGMIN_CONTROL_REVISION6_SIZE the fields through
 *  \c require_convergence, and \c RGMIN_CONTROL_REVISION7_SIZE the
 *  fields through \c noise_eps_f. A size of at least this header's
 *  struct writes every field, including a null \c observer, and leaves
 *  the bytes past them alone. A null \a c or any other size writes
 *  nothing and returns \c RGMIN_INVALID_PARAMETER. ABI minor 55. */
rgmin_status_t rgmin_control_init(rgmin_control_t *c, size_t struct_size);
/** Overlay one framed Cap'n Proto `OptimizerPatch` on
 *  \ref rgmin_control_default and write that record to \a out.
 *  An unset patch arm keeps the default, including gtol 1e-5, istep 1,
 *  maxiter 100, and L-BFGS memory 0 (ten pairs). Returns 0 on success.
 *  A null \a bytes or \a out, a frame that does not decode, or a method
 *  this crate does not run (`rtr`, `samm`, `spectralCg`, `boxLbfgsB`,
 *  `projectedGradient`, `highsLpQp`, `prfo`) returns a nonzero
 *  \ref rgmin_status_t. The symbol is exported when the crate is built
 *  with the `capi` and `conf` features. \c rgmin_control_t is unchanged.
 *  The C record has no slot for the stop norm, the energy tolerance,
 *  or the force-call cap, so those patch arms are not stored. */
rgmin_status_t rgmin_control_from_capnp(const uint8_t *bytes, size_t len,
                                        rgmin_control_t *out);
/** Rust \c Control::default: maxiter 100, gtol 1e-5, istep 1, memory 0
 *  (10 L-BFGS pairs, 6 for DIIS), maxmove 0 (the default caps),
 *  noise_eps 0 (no floor), noise_c 3, require_convergence 0,
 *  noise_eps_f 0 (no value test), and a null observer. ABI minor 46.
 *
 *  Each entry that takes a \c rgmin_control_t is an inline function
 *  here that passes \c sizeof(rgmin_control_t) to its \c _sized
 *  symbol, so the library reads the fields this header declares and
 *  writes the \c rgmin_report_t it declares. The exported symbol of
 *  the plain name, which a binary built against layout revision 5
 *  calls, reads and writes only the revision 5 fields, and
 *  \c require_convergence keeps its default 0 there. */
static inline rgmin_control_t rgmin_control_default(void) {
    rgmin_control_t c;
    (void)rgmin_control_init(&c, sizeof c);
    return c;
}

/** First-order floor \c n * eps * (1 + |value| + sum |x_i|), with
 *  \c eps the IEEE-754 binary64 unit roundoff. A null \a x or \a n of
 *  0 uses an empty coordinate vector. ABI minor 49. */
double rgmin_backward_error_floor(double value, const double *x, size_t n);

/** Result of \ref rgmin_minimize. */
typedef struct rgmin_report_t {
    double value;
    size_t steps;
    double grad_norm;
    /** Which stop produced this report. */
    rgmin_stop_t stop;
    /** Nonzero when grad_norm is below gtol. */
    int32_t converged;
} rgmin_report_t;

typedef rgmin_status_t (*rgmin_eval_fn)(void *user, const DLManagedTensorVersioned *x,
                                    double *value_out);
typedef rgmin_status_t (*rgmin_grad_fn)(void *user, const DLManagedTensorVersioned *x,
                                    DLManagedTensorVersioned *grad_out);
typedef rgmin_status_t (*rgmin_hess_fn)(void *user, const DLManagedTensorVersioned *x,
                                    DLManagedTensorVersioned *hess_out);
/** Fused (f, grad). One geometry, one host potential call. */
typedef rgmin_status_t (*rgmin_evalgrad_fn)(void *user,
                                        const DLManagedTensorVersioned *x,
                                        double *value_out,
                                        DLManagedTensorVersioned *grad_out);

/** Crate version string. */
const char *rgmin_version(void);
/** Return the C ABI compatibility identity for this build. */
rgmin_abi_stamp_t rgmin_abi_stamp(void);
/** Return nonzero when a stamp is compatible with this build. */
int32_t rgmin_abi_compatible(const rgmin_abi_stamp_t *stamp);
/** Return the number of points, number of corners and effective radius.
 *  Use the number of independent coordinates for dimension. A finite
 *  nonpositive radius selects sqrt(dimension + 2). Set include_corners to
 *  0 or 1. In one dimension the two axial probes cover both corners.
 *  All outputs must be distinct and writable. A null output, zero dimension,
 *  unrepresentable size, invalid flag or nonfinite radius returns
 *  RGMIN_INVALID_PARAMETER without writing any output. ABI minor 84. */
rgmin_status_t rgmin_ccd_layout(size_t dimension, double radius, int32_t include_corners,
                                size_t *points, size_t *corners, double *effective_radius);
/** Write one zero-based point with the same inputs as rgmin_ccd_layout.
 *  The centre comes first, then the positive and negative probe for each
 *  axis, then the corners in increasing mask order. Bit zero sets the sign
 *  of the first coordinate. A set bit means positive. The caller supplies
 *  at least dimension writable doubles. An invalid design or index, null
 *  buffer or short capacity returns RGMIN_INVALID_PARAMETER without writes.
 *  The caller supplies weights separately. ABI minor 84. */
rgmin_status_t rgmin_ccd_point(size_t dimension, double radius, int32_t include_corners,
                               size_t index, double *out, size_t capacity);
/** Ordered nodes and weights for the integral on [-1,1].
 *  Set endpoints to 0 for Gauss-Legendre (count >= 1), or 1 for
 *  Gauss-Lobatto-Legendre (count >= 2, including both endpoints).
 *  Supply two disjoint writable buffers with capacity >= count doubles.
 *  count must fit int32_t and each buffer extent must fit ptrdiff_t.
 *  Invalid input returns RGMIN_INVALID_PARAMETER. Any failure leaves both
 *  buffers unchanged. ABI minor 86. */
rgmin_status_t rgmin_legendre_rule(size_t count, int32_t endpoints, double *nodes,
                                   double *weights, size_t capacity);
/** Thread-local detail of the last failing call on this thread.
 *  The pointer is borrowed. It stays valid until the next rgmin call
 *  on this thread, and the caller does not free it. Null when this
 *  thread has not stored an error. */
const char *rgmin_last_error(void);
/** The same borrowed string as \ref rgmin_last_error. */
const char *rgmin_last_error_message(void);
/** Borrow a CPU f64 buffer as a dlpk tensor. Rust: rgmin_tensor_borrow_cpu_f64. */
DLManagedTensorVersioned *rgmin_tensor_borrow_cpu_f64(double *data, size_t n);
/** Free a tensor from rgmin_tensor_borrow_cpu_f64. */
void rgmin_tensor_free(DLManagedTensorVersioned *tensor);
/** \ref rgmin_minimize_opts for a caller that passes
 *  \c sizeof(rgmin_control_t) as \a ctrl_size.
 *  \c RGMIN_CONTROL_REVISION5_SIZE reads the revision 5 fields and
 *  writes \a out up to \c stop. \c RGMIN_CONTROL_REVISION6_SIZE reads
 *  through \c require_convergence and writes \c converged.
 *  \c RGMIN_CONTROL_REVISION7_SIZE also reads \c noise_eps_f. A size of
 *  at least this header's struct also reads \c observer. Any other
 *  size returns \c RGMIN_INVALID_PARAMETER. ABI minor 55. */
rgmin_status_t rgmin_minimize_opts_sized(rgmin_eval_fn eval, rgmin_grad_fn grad, void *user,
                            DLManagedTensorVersioned *x, const rgmin_control_t *ctrl,
                            size_t ctrl_size, rgmin_method_t method, int error_on_unmet,
                            int backward_polish, rgmin_report_t *out);
/**
 * Minimize from \a x in place.
 *
 * \param eval  Value callback.
 * \param grad  Gradient callback.
 * \param user  Passed through to both callbacks.
 * \param x     CPU f64 state (updated on success).
 * \param ctrl  Iteration / L-BFGS memory controls.
 * \param method Solver. \c RGMIN_LBFGS is the production choice.
 * \param out   Filled on success.
 *
 * A zero \c ctrl->maxiter takes no step and leaves \a x as it is. \a out
 * then holds the value and gradient norm at \a x with
 * \c RGMIN_STOP_TOLERANCE below \c gtol, \c RGMIN_STOP_NOISE_FLOOR under
 * the noise floor, else \c RGMIN_STOP_BUDGET. \ref rgmin_minimize_hess,
 * \ref rgmin_minimize_hvp and \ref rgmin_minimize_eindir do the same.
 */
static inline rgmin_status_t rgmin_minimize(rgmin_eval_fn eval, rgmin_grad_fn grad, void *user,
                            DLManagedTensorVersioned *x, const rgmin_control_t *ctrl,
                            rgmin_method_t method, rgmin_report_t *out) {
    return rgmin_minimize_opts_sized(eval, grad, user, x, ctrl, sizeof(rgmin_control_t),
                                     method, 0, 0, out);
}
/** \ref rgmin_minimize with the two opt-in flags. Nonzero
 *  \a error_on_unmet writes \a x and \a out, then returns
 *  \c RGMIN_UNMET_STOP. \a backward_polish does not change this entry:
 *  it has no Hessian. ABI minor 49. */
static inline rgmin_status_t rgmin_minimize_opts(rgmin_eval_fn eval, rgmin_grad_fn grad, void *user,
                            DLManagedTensorVersioned *x, const rgmin_control_t *ctrl,
                            rgmin_method_t method, int error_on_unmet,
                            int backward_polish, rgmin_report_t *out) {
    return rgmin_minimize_opts_sized(eval, grad, user, x, ctrl, sizeof(rgmin_control_t),
                                     method, error_on_unmet, backward_polish, out);
}
/** \ref rgmin_minimize_hess_opts with \a ctrl_size read as in
 *  \ref rgmin_minimize_opts_sized. ABI minor 55. */
rgmin_status_t rgmin_minimize_hess_opts_sized(rgmin_eval_fn eval, rgmin_grad_fn grad,
                               rgmin_hess_fn hess, void *user,
                               DLManagedTensorVersioned *x,
                               const rgmin_control_t *ctrl, size_t ctrl_size,
                               rgmin_method_t method, int error_on_unmet,
                               int backward_polish, rgmin_report_t *out);
/**
 * Newton / RFO. \a hess writes a length-\c n*n row-major Hessian.
 * \c method is \c RGMIN_NEWTON or \c RGMIN_RFO.
 */
static inline rgmin_status_t rgmin_minimize_hess(rgmin_eval_fn eval, rgmin_grad_fn grad,
                               rgmin_hess_fn hess, void *user,
                               DLManagedTensorVersioned *x,
                               const rgmin_control_t *ctrl, rgmin_method_t method,
                               rgmin_report_t *out) {
    return rgmin_minimize_hess_opts_sized(eval, grad, hess, user, x, ctrl,
                                          sizeof(rgmin_control_t), method, 0, 0, out);
}
/** \ref rgmin_minimize_hess with the two opt-in flags. Nonzero
 *  \a backward_polish polishes on the supplied Hessian. ABI minor 49. */
static inline rgmin_status_t rgmin_minimize_hess_opts(rgmin_eval_fn eval, rgmin_grad_fn grad,
                               rgmin_hess_fn hess, void *user,
                               DLManagedTensorVersioned *x,
                               const rgmin_control_t *ctrl, rgmin_method_t method,
                               int error_on_unmet, int backward_polish,
                               rgmin_report_t *out) {
    return rgmin_minimize_hess_opts_sized(eval, grad, hess, user, x, ctrl,
                                          sizeof(rgmin_control_t), method, error_on_unmet,
                                          backward_polish, out);
}

/** \ref rgmin_minimize_eindir with \a ctrl_size read as in
 *  \ref rgmin_minimize_opts_sized. ABI minor 55. */
rgmin_status_t rgmin_minimize_eindir_sized(
    const eindir_objective_t *objective, const eindir_abi_stamp_t *stamp,
    DLManagedTensorVersioned *x, const rgmin_control_t *ctrl, size_t ctrl_size,
    rgmin_method_t method, rgmin_report_t *out);
/**
 * Minimize an eindir-compatible objective without taking ownership of it.
 * The stamp must be compatible with this build and include an analytic
 * gradient. The caller retains ownership of an objective.
 */
static inline rgmin_status_t rgmin_minimize_eindir(
    const eindir_objective_t *objective, const eindir_abi_stamp_t *stamp,
    DLManagedTensorVersioned *x, const rgmin_control_t *ctrl, rgmin_method_t method,
    rgmin_report_t *out) {
    return rgmin_minimize_eindir_sized(objective, stamp, x, ctrl, sizeof(rgmin_control_t),
                                       method, out);
}
/** \ref rgmin_minimize_eindir_opts with \a ctrl_size read as in
 *  \ref rgmin_minimize_opts_sized. */
rgmin_status_t rgmin_minimize_eindir_opts_sized(
    const eindir_objective_t *objective, const eindir_abi_stamp_t *stamp,
    DLManagedTensorVersioned *x, const rgmin_control_t *ctrl, size_t ctrl_size,
    rgmin_method_t method, int error_on_unmet, int backward_polish, rgmin_report_t *out);
/** \ref rgmin_minimize_eindir with the two opt-in flags. Nonzero
 *  \a error_on_unmet writes \a x and \a out, then returns
 *  \c RGMIN_UNMET_STOP. \a backward_polish does not change this entry:
 *  it has no Hessian. ABI minor 53. */
static inline rgmin_status_t rgmin_minimize_eindir_opts(
    const eindir_objective_t *objective, const eindir_abi_stamp_t *stamp,
    DLManagedTensorVersioned *x, const rgmin_control_t *ctrl, rgmin_method_t method,
    int error_on_unmet, int backward_polish, rgmin_report_t *out) {
    return rgmin_minimize_eindir_opts_sized(objective, stamp, x, ctrl, sizeof(rgmin_control_t),
                                            method, error_on_unmet, backward_polish, out);
}

/**
 * Opaque session. Algorithm memory (L-BFGS pairs, NLCG directions,
 * dense H, Adam moments, PSO swarm) lives here. \c x stays a dlpk
 * tensor. Callbacks are arguments of each step, not stored.
 */
typedef struct rgmin_solver_t rgmin_solver_t;

/** \ref rgmin_solver_create with \a ctrl_size read as in
 *  \ref rgmin_minimize_opts_sized. Each step of the session writes the
 *  \c rgmin_report_t of that layout. Null on any other size.
 *  ABI minor 55. */
rgmin_solver_t *rgmin_solver_create_sized(rgmin_method_t method, const rgmin_control_t *ctrl,
                                      size_t ctrl_size, size_t dim);
/** Allocate a session. \a dim is the length of \c x. Null on error.
 *  This inline function calls \ref rgmin_solver_create_sized.
 *
 *  Since 0.6.0 the session opens with \c RGMIN_ACCEPT_ENERGY, where 0.5
 *  opened with \c RGMIN_ACCEPT_NONE. The default L-BFGS step is the eOn
 *  cap, which runs no energy test under either. Line searches, strong
 *  Wolfe L-BFGS included, take the same value window under both. Under
 *  the energy policy a step that is not line-searched (BB, the Hessian
 *  steps) backtracks on a rise above 1e-8, a \c ctrl->istep at or below
 *  zero opens steepest descent, unpreconditioned nonlinear CG, BFGS,
 *  SR1, SR2 and BB with a unit-length step, and BFGS, SR1 and SR2
 *  rescale their first step before the first update.
 *  Call \ref rgmin_solver_set_accept with \c RGMIN_ACCEPT_NONE after
 *  this for the 0.5 behaviour. */
static inline rgmin_solver_t *rgmin_solver_create(rgmin_method_t method,
                                               const rgmin_control_t *ctrl, size_t dim) {
    return rgmin_solver_create_sized(method, ctrl, sizeof(rgmin_control_t), dim);
}
/** Release a session from \ref rgmin_solver_create. */
void rgmin_solver_free(rgmin_solver_t *solver);
/** Drop method memory. The next step is a cold start from the current \c x. */
void rgmin_solver_forget(rgmin_solver_t *solver);

/// Keep the method memory, drop the point: the next step evaluates the
/// objective afresh at the current `x` with the initial step scale and an
/// empty acceptance window, preconditioned by the retained curvature. The
/// restart for a sequence of related objectives.
void rgmin_solver_rebase(rgmin_solver_t *solver);
/** Drop only the cached evaluation; method memory, step scale and acceptance
 *  window stay. For an oracle that changes between steps at the same point.
 *  ABI minor 28. */
void rgmin_solver_forget_evaluation(rgmin_solver_t *solver);

/** Euclidean step cap for the next \ref rgmin_solver_step (saddle \c max_move).
 *  Positive and finite: the cap. Zero or NaN: the defaults. Negative or
 *  infinite: every step cap off, the default per-atom cap included and
 *  one set by \ref rgmin_solver_set_atom_maxmove. */
void rgmin_solver_set_maxmove(rgmin_solver_t *solver, double maxmove);
/** How an L-BFGS session uses a caller Hessian (eOn \c lbfgs_step). */
typedef enum rgmin_qn_step_t {
    RGMIN_QN_LBFGS = 0,
    RGMIN_QN_NEWTON = 1,
    RGMIN_QN_RFO = 2
} rgmin_qn_step_t;
/** Two-loop + H0, or Newton/RFO on P. Legal with \ref rgmin_solver_step_hess. */
void rgmin_solver_set_qn_step(rgmin_solver_t *solver, rgmin_qn_step_t step);
/** Exponential preconditioner parameters. NaN selects a default or an estimate.
 *  Start from \ref rgmin_exp_default. ABI minor 28. */
typedef struct rgmin_exp_t {
    double a;
    double c_stab;
    double mu;
    double r_nn;
    double r_cut;
    double length_x;
    double length_y;
    double length_z;
    int32_t recalc_mu;
} rgmin_exp_t;
/** Rust \c ExpParams::default: a 3, c_stab 0.1, NaN mu, r_nn and r_cut
 *  (estimated, the paper's rule, no cutoff), lengths 0 (no cell) and
 *  recalc_mu 0. ABI minor 46. */
rgmin_exp_t rgmin_exp_default(void);
/** Install the Packwood exponential preconditioner.
 *  \c length_x, \c length_y and \c length_z are the edges of an
 *  orthorhombic cell; a component <= 0 leaves that axis open. With a null
 *  \a distance every pair is measured at the point of a step, to its
 *  nearest image in that cell. Otherwise every entry is one image with its
 *  distance, and a pair that reaches several images in a small cell has an
 *  entry for each of them. \a anchor_i is null when \a nanchor is 0.
 *  \c mu NaN leaves the energy scale to the session, see
 *  \ref rgmin_solver_set_precon. \c recalc_mu nonzero assembles the matrix
 *  and probes the scale at every step, with one more gradient each time. */
rgmin_status_t rgmin_solver_set_exp(rgmin_solver_t *solver, const rgmin_exp_t *params,
                                    const uint32_t *pair_i, const uint32_t *pair_j,
                                    const double *distance, size_t npair,
                                    const uint32_t *anchor_i, const double *anchor_r,
                                    size_t nanchor);
/** Drop the preconditioner installed by \ref rgmin_solver_set_exp. */
void rgmin_solver_clear_exp(rgmin_solver_t *solver);
/** Energy scale of that preconditioner. NaN without one and before a step
 *  has given it a scale. */
double rgmin_solver_exp_mu(const rgmin_solver_t *solver);
/** Raise an estimate of the exponential energy scale below 1 to 1.
 *  Nonzero \a on sets the floor and zero clears it. The default is off.
 *  A caller-supplied scale is not replaced. \ref rgmin_solver_set_exp and
 *  \ref rgmin_solver_set_precon install the preconditioner with the
 *  floor off. A null solver, or a solver with no exponential
 *  preconditioner, returns \c RGMIN_INVALID_PARAMETER and
 *  \ref rgmin_last_error names this function. A successful call clears
 *  a stale error. ABI minor 78. */
rgmin_status_t rgmin_solver_set_exp_mu_floor(rgmin_solver_t *solver, int on);

/** Which geometry preconditioner \ref rgmin_solver_set_precon installs.
 *  ABI minor 32. */
typedef enum rgmin_precon_kind_t {
    RGMIN_PRECON_NONE = 0,
    RGMIN_PRECON_EXP = 1,
    RGMIN_PRECON_LINDH = 2,
    RGMIN_PRECON_FF = 3,
    RGMIN_PRECON_AUTO = 4
} rgmin_precon_kind_t;
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(rgmin_precon_kind_t) == sizeof(int32_t),
               "rgmin_precon_kind_t is i32-wide; do not build this header with -fshort-enums");
#endif
/** \ref rgmin_precon_t::geometry_kind for \c RGMIN_PRECON_AUTO. */
#define RGMIN_GEOM_BULK 0
#define RGMIN_GEOM_SURFACE 1
#define RGMIN_GEOM_MOLECULE 2
#define RGMIN_GEOM_CLUSTER 3
/** One harmonic bond. Indices are \c uint32_t free-atom numbers. */
typedef struct rgmin_bond_t {
    uint32_t i, j;
    double k;
} rgmin_bond_t;
/** One harmonic angle at \c vertex. Indices are \c uint32_t. */
typedef struct rgmin_angle_t {
    uint32_t i, vertex, k;
    double k_theta;
} rgmin_angle_t;
/** Parameters for every geometry preconditioner. Start from
 *  \ref rgmin_precon_init.
 *
 *  \c struct_size is \c sizeof(rgmin_precon_t). This revision rejects a
 *  smaller value. A larger future struct is accepted; bytes past the
 *  fields this build knows stay unread.
 *  \c kind is \c uint32_t and holds a \c RGMIN_PRECON_* value.
 *  \c c_stab, \c mu, \c r_cut, and \c exp_a are NaN or <= 0 for the
 *  default. The default of \c mu leaves the energy scale to the session,
 *  see \ref rgmin_solver_set_precon. \c exp_a is the Exp exponent A
 *  (default 3).
 *  \c cell holds orthorhombic lengths; a component <= 0 leaves that
 *  axis open. \ref rgmin_solver_set_precon_lattice takes other cells.
 *  \c numbers and \c natoms are the free atoms (Lindh, AUTO).
 *  Ghost pointers are null when \c nghost is 0. Neighbour indices
 *  (\c nbr_i, \c nbr_j) and anchor indices (\c anchor_i) are
 *  \c size_t. Bond and angle indices are \c uint32_t. \c nbr_r holds
 *  the distance of each entry, which is then one image of a pair. Null
 *  measures every pair at the point of a step, to its nearest image in
 *  the cell. \c anchor_i bonds a free atom to a frozen atom at distance
 *  \c anchor_r. \c dihedrals nonzero adds the torsions of the Lindh
 *  metric. \ref rgmin_precon_init sets it to 1.
 *
 *  Morse bonds and FF harmonic torsions are Rust-only
 *  (\c MorseTerm, \c DihedralTerm). They are not fields of this struct.
 *  Every index is checked against \c dim/3 inside
 *  \ref rgmin_solver_set_precon. */
typedef struct rgmin_precon_t {
    uint32_t struct_size;
    uint32_t kind;
    double c_stab, mu, r_cut;
    double cell[3];
    const int32_t *numbers;
    size_t natoms;
    const int32_t *ghost_z;
    const double *ghost_pos;
    size_t nghost;
    const size_t *nbr_i;
    const size_t *nbr_j;
    const double *nbr_r;
    size_t npairs;
    const size_t *anchor_i;
    const double *anchor_r;
    size_t nanchor;
    double exp_a;
    const rgmin_bond_t *bonds;
    size_t nbonds;
    const rgmin_angle_t *angles;
    size_t nangles;
    int32_t dihedrals;
    int32_t geometry_kind;
} rgmin_precon_t;
/** Zero \a p, set \c struct_size, and select \a kind. Optional doubles
 *  are NaN so the defaults apply. */
void rgmin_precon_init(rgmin_precon_t *p, rgmin_precon_kind_t kind);
/** Install, replace, or clear the geometry preconditioner.
 *  \c RGMIN_PRECON_NONE clears it. \c RGMIN_PRECON_AUTO calls Rust
 *  \c select_precon with this session's method, so the caller does
 *  not pass an optimiser family. FIRE resolves to the identity.
 *  A force field is present when \c nbonds or \c nangles is nonzero,
 *  and it is used only for a covalent molecule or cluster.
 *  Indices are rejected here.
 *
 *  An L-BFGS session in Euclidean coordinates, without distance
 *  constraints and without a level set, assembles the matrix at every point
 *  it steps from. With \c mu at NaN it takes the energy scale from its last
 *  step, and 1 for the first one, which the step cap limits. The metric then
 *  costs no evaluation of the objective. Every other session keeps the
 *  matrix until an atom has moved half a nearest-neighbour distance. It
 *  finds the scale at its first step with one more gradient. */
rgmin_status_t rgmin_solver_set_precon(rgmin_solver_t *s, const rgmin_precon_t *p);
/** \ref rgmin_solver_set_precon in any periodic cell. \a lattice holds
 *  three lattice vectors in rows, 9 numbers in the length unit of the
 *  coordinates. A row of zeros leaves its axis open. The vectors take the
 *  place of \c p->cell, and a call that sets both is refused. Null reads
 *  \c p->cell.
 *
 *  The Lindh metric takes every image of an atom that is close enough.
 *  The bonded metric takes the nearest image of the atoms of a term, and
 *  the exponential metric does so for a list without distances. The cell
 *  is also the period of a probe for the energy scale.
 *  ABI minor 87. */
rgmin_status_t rgmin_solver_set_precon_lattice(rgmin_solver_t *s, const rgmin_precon_t *p,
                                               const double *lattice);
/** Model Hessian of a bonded metric at \a x. \c p->kind is
 *  \c RGMIN_PRECON_LINDH, in eV/A^2 for coordinates in A, or
 *  \c RGMIN_PRECON_FF, in the units of its force constants. The matrix is
 *  the metric without \c c_stab and \c mu. It covers the free atoms, and
 *  their terms with the ghosts of \a p are in it. \a lattice is the one of
 *  \ref rgmin_solver_set_precon_lattice.
 *
 *  \a x holds \a n coordinates, xyz per atom. \a hessian receives
 *  \a n * \a n numbers by rows. The matrix is symmetric to the last bit.
 *  It is a sum of squares, so no eigenvalue is negative beyond rounding.
 *  A refusal leaves \a hessian as it is, and \ref rgmin_last_error names
 *  the reason. ABI minor 87. */
rgmin_status_t rgmin_precon_hessian(const rgmin_precon_t *p, const double *lattice,
                                    const double *x, size_t n, double *hessian);
/** Drop whichever geometry preconditioner is installed. */
void rgmin_solver_clear_precon(rgmin_solver_t *s);
/** Energy scale of the installed geometry preconditioner, as the last step
 *  shows it. NaN without one and before a step has given it a scale. */
double rgmin_solver_precon_scale(const rgmin_solver_t *s);

/** How a session takes a proposed step (eOn lbfgs_accept). */
typedef enum rgmin_accept_t {
    RGMIN_ACCEPT_NONE = 0,
    RGMIN_ACCEPT_ENERGY = 1,
    RGMIN_ACCEPT_NONMONOTONE = 2,
    /** Clipped step, one oracle, no line search. Released 0.5.2. */
    RGMIN_ACCEPT_STEP = 3
} rgmin_accept_t;
/** Acceptance rule for each step (eOn `lbfgs_accept`). Legal on any session.
 *  \ref rgmin_solver_create opens with \c RGMIN_ACCEPT_ENERGY. A session
 *  built from Rust with `Solver::new` opens with \c RGMIN_ACCEPT_NONE. */
void rgmin_solver_set_accept(rgmin_solver_t *solver, rgmin_accept_t accept);
/** GROMACS steep parameters on a RGMIN_GROMACS_STEEP session.
 *  Returns 0, or 1 on a null session, an invalid shrink factor, or a
 *  session that is not RGMIN_GROMACS_STEEP.
 *  max_constraint_shrinks is an exact budget, including 0: 0 returns
 *  RGMIN_CONSTRAINT_ERROR on the first failed projection, and a positive
 *  value allows that many consecutive failed projections before the
 *  error, while the displacement is still at least rgmin's displacement
 *  floor. A failure that crosses that floor returns
 *  RGMIN_STOP_MACHINE_PRECISION and keeps the last accepted point.
 *  ABI minor 52. */
int32_t rgmin_solver_set_gromacs_steep(rgmin_solver_t *solver, double shrink,
                                       uint32_t max_constraint_shrinks);
/** Largest consecutive failed-projection budget from a GROMACS steep
 *  step size and shrink factor before the displacement falls below
 *  rgmin's displacement floor. Invalid input gives 0. The result is
 *  capped to bound construction time. ABI minor 52. */
uint32_t rgmin_gromacs_steep_max_constraint_shrinks(double step_size, double shrink);
/** Configure the GROMACS-style conjugate-gradient direction update on a
 *  RGMIN_GROMACS_CG session (paired with rgmin's strong-Wolfe line search).
 *  nstcgsteep == 0 turns the periodic steepest-descent restart off, as in
 *  GROMACS. Returns 0, or 1 on a null session or a session that is not
 *  RGMIN_GROMACS_CG. ABI minor 54. */
int32_t rgmin_solver_set_gromacs_cg(rgmin_solver_t *solver, uint32_t nstcgsteep);
/** Configure the GROMACS L-BFGS correction memory on a
 *  RGMIN_GROMACS_LBFGS session. nbfgscorr is the number of stored
 *  displacement and gradient pairs; zero is rejected. Returns 0, or 1
 *  on a null session, a zero count, or a session that is not
 *  RGMIN_GROMACS_LBFGS. ABI minor 67. */
int32_t rgmin_solver_set_gromacs_lbfgs(rgmin_solver_t *solver, uint32_t nbfgscorr);

/** FIRE schedule. */
typedef enum rgmin_fire_variant_t {
    RGMIN_FIRE_RGMIN = 0,
    RGMIN_FIRE_GUENOLE2020 = 1
} rgmin_fire_variant_t;
/** Select the FIRE schedule. A no-op on a session that is not FIRE. */
void rgmin_solver_set_fire_variant(rgmin_solver_t *solver,
                                   rgmin_fire_variant_t variant);
/** Split a quick-min session at `at`: atoms `[0, at)`, cell `[at, n)`.
 *  Returns RGMIN_INVALID_PARAMETER when the session is not quick-min or
 *  `at` is not an interior index. ABI minor 29. */
rgmin_status_t rgmin_solver_set_quickmin_cell(rgmin_solver_t *solver, size_t at);
/** Quick-min options: the rgmin default, the eOn step (fixed time step,
 *  no clamp rescale), or one projection per atom. A no-op on other
 *  sessions. ABI minor 33. */
typedef enum rgmin_quickmin_variant_t {
    RGMIN_QUICKMIN_RGMIN = 0,
    RGMIN_QUICKMIN_EON = 1,
    RGMIN_QUICKMIN_PER_ATOM = 2
} rgmin_quickmin_variant_t;
/** Select the quick-min options. A no-op on a session that is not
 *  quick-min. The velocity and the time step restart; the cell split of
 *  \ref rgmin_solver_set_quickmin_cell stays. */
void rgmin_solver_set_quickmin_variant(rgmin_solver_t *solver,
                                       rgmin_quickmin_variant_t variant);

/** Approximate Wolfe value window of the session's Euclidean line searches,
 * under every rgmin_accept_t, in place of the default four-epsilon window.
 * Reject negative or nonfinite values without changing the session.
 * Zero permits no rise. Gradient stopping is unchanged, and the
 * RGMIN_ACCEPT_ENERGY backtracking of a step that is not line-searched
 * keeps its absolute 1e-8 rise.
 */
rgmin_status_t rgmin_solver_set_objective_roundoff(rgmin_solver_t *solver,
                                                  double relative);

/** Gradient norm a session compares to \c gtol and writes to
 *  \c rgmin_report_t.grad_norm. MAX_ATOM is the largest norm over
 *  (x, y, z) triples (ASE fmax, eOn max_atom, LAMMPS max). INF is the
 *  largest absolute component (eOn max_component, LAMMPS inf). RMS is
 *  the two-norm over sqrt(n) (eOn rms), ABI minor 32. */
typedef enum rgmin_stop_norm_t {
    RGMIN_STOP_NORM_TWO = 0,
    RGMIN_STOP_NORM_MAX_ATOM = 1,
    RGMIN_STOP_NORM_INF = 2,
    RGMIN_STOP_NORM_RMS = 3
} rgmin_stop_norm_t;
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(rgmin_stop_norm_t) == sizeof(int32_t),
               "rgmin_stop_norm_t is i32-wide; do not build this header with -fshort-enums");
#endif
/** Select the stop norm. TWO is the default. Returns 0, or 1 on a null
 *  session or an unknown integer. ABI minor 29. */
int32_t rgmin_solver_set_stop_norm(rgmin_solver_t *solver, rgmin_stop_norm_t norm);
/** Read \c [at, dim) as cell coordinates, such as the box degrees of
 *  freedom a variable-cell relaxation appends to the 3N atom coordinates.
 *  The per-atom cap and MAX_ATOM then group only \c [0, at) in (x, y, z)
 *  triples and count each cell coordinate on its own. Under the per-atom
 *  cap a cell coordinate moves at most \a maxmove in one step; a longer
 *  step is scaled down as a whole. A non-positive or NaN \a maxmove
 *  bounds it by the per-atom cap and +inf leaves it free. Without a
 *  per-atom cap the cell is not capped either. \a at is a multiple of 3
 *  no larger than \c dim; \c at == dim removes the block. Sessions on a
 *  manifold other than the Euclidean one ignore it. Returns
 *  RGMIN_INVALID_PARAMETER on a null session or a refused \a at.
 *  ABI minor 80. */
rgmin_status_t rgmin_solver_set_cell_block(rgmin_solver_t *solver, size_t at,
                                           double maxmove);
/** Nonzero opts a later run into \c RGMIN_UNMET_STOP. One step is
 *  unchanged. ABI minor 49. */
void rgmin_solver_set_error_on_unmet(rgmin_solver_t *solver, int32_t on);
/** Record the backward-error polish flag. A session step does not
 *  form a Hessian. ABI minor 49. */
void rgmin_solver_set_backward_polish(rgmin_solver_t *solver, int32_t on);
/** Nonzero opts a later run into \c RGMIN_NOT_CONVERGED. A step stays
 *  \c RGMIN_SUCCESS, except that a steepest, BFGS, nonlinear CG or Adam
 *  step that took no move and left its state unchanged reports
 *  \c RGMIN_STOP_STEP_TOLERANCE. ABI minor 55. */
void rgmin_solver_set_require_convergence(rgmin_solver_t *solver, int32_t on);
/** FIRE 2.0 parameter set. GUENOLE2020 is Table 1 of Guenole et al.,
 *  Comput. Mater. Sci. 175, 109584 (2020): dt_max 10 dt, dt_min
 *  0.02 dt, N_delay 20, alpha_start 0.25, f_inc 1.1, f_dec 0.5,
 *  f_alpha 0.99, 2000 non-positive-power steps. */
typedef enum rgmin_fire_preset_t {
    RGMIN_FIRE_PRESET_DEFAULT = 0,
    RGMIN_FIRE_PRESET_GUENOLE2020 = 1
} rgmin_fire_preset_t;
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(rgmin_fire_preset_t) == sizeof(int32_t),
               "rgmin_fire_preset_t is i32-wide; do not build this header with -fshort-enums");
#endif
/** Select the FIRE 2.0 parameter set and restart the integrator from
 *  \c istep. Returns 0, or 1 on a null session, an unknown integer or
 *  a session that is not RGMIN_FIRE2. ABI minor 30. */
int32_t rgmin_solver_set_fire_preset(rgmin_solver_t *solver, rgmin_fire_preset_t preset);
/** ABC-FIRE (Echeverri Restrepo and Andric, Comput. Mater. Sci. 218,
 *  111978 (2023)) on when \c on is nonzero. The per-atom cap, else
 *  \c maxmove, bounds each displacement component. Returns 0, or 1 on
 *  a null session or a session that is not RGMIN_FIRE2. ABI minor 30. */
int32_t rgmin_solver_set_fire_abc(rgmin_solver_t *solver, int32_t on);
/** FIRE integrator parameters. Clears the velocity and keeps the
 *  two-step overshoot cap. On GUENOLE2020 the time-step floor becomes
 *  0.02 dt; a supplied dt_max is kept. On a session that has stepped,
 *  parameters that restate the preset and its cap with a shorter \c dt
 *  keep the floor of the opening step. \c dt and \c dt_max are finite
 *  and positive with \c dt <= \c dt_max. \c f_inc is finite and greater
 *  than 1. \c f_dec and \c f_alpha are in (0, 1). \c alpha is in
 *  [0, 1), so zero is accepted. \c n_min must not exceed PTRDIFF_MAX.
 *  Returns 0, or 1 on a null session, a session that is not FIRE, or a
 *  value outside those ranges. ABI minor 82. */
int32_t rgmin_solver_set_fire_config(rgmin_solver_t *solver, double dt, double dt_max,
                                     size_t n_min, double f_inc, double f_dec, double alpha,
                                     double f_alpha);
/** Opt into capping `dt_max` after one downhill step followed by an
 *  uphill one on FIRE 2.0. Returns 0, or 1 on a null session or a
 *  session that is not RGMIN_FIRE2. ABI minor 48. */
int32_t rgmin_solver_set_fire_cap_two_step_overshoot(rgmin_solver_t *solver, int32_t on);
/** Per-atom cap of the default eOn L-BFGS step. The first step probes
 *  curvature. A proposal at least as long as the cap clears the memory
 *  and steps along H0 times the force. A positive \c max_atom sets the
 *  cap. A non-positive value restores 0.2. Returns 0, or 1 on a null
 *  session, a session that is not RGMIN_LBFGS, a non-finite cap, a
 *  non-Euclidean manifold, a distance-constraint set, or HiGHS.
 *  ABI minor 35. */
int32_t rgmin_solver_set_lbfgs_capped(rgmin_solver_t *solver, double max_atom);
/** ASE length control: shorten the two-loop step and keep the pairs.
 *  A non-positive cap restores 0.2. Same refusal rules as
 *  rgmin_solver_set_lbfgs_capped. ABI minor 35. */
int32_t rgmin_solver_set_lbfgs_scaled(rgmin_solver_t *solver, double max_atom);
/** Opt into the strong Wolfe line search. The default L-BFGS session
 *  does not search a line. Returns 0, or 1 on a null session or a
 *  session that is not RGMIN_LBFGS. ABI minor 34. */
int32_t rgmin_solver_set_lbfgs_wolfe(rgmin_solver_t *solver);
/** Initial inverse-Hessian scale on BFGS or L-BFGS. A fresh BFGS
 *  matrix becomes \c h0 I, and L-BFGS keeps this scale instead of the
 *  Nocedal-Wright \c sy/yy scale. Returns 0, or 1 on a null session, a
 *  non-positive or non-finite scale, or another method. ABI minor 69. */
int32_t rgmin_solver_set_fixed_h0(rgmin_solver_t *solver, double h0);
/** Run the line search of ASE 3.29 on a BFGS or L-BFGS session with
 *  step-multiplier bound \c stpmax. It opens at the unit step, the
 *  per-atom cap limits each increment rather than the whole step, and
 *  a failed search moves nothing. A non-positive finite per-atom cap
 *  is ASE's maxstep, so zero scales each increment to zero. \c c1,
 *  \c c2 and the evaluation budget come from the session's Wolfe
 *  search. On L-BFGS this opts into that plain Wolfe step and turns
 *  the geometry step off, as SolverConfig does for linesearch "ase",
 *  so a default L-BFGS session can step. A \c stpmax below 1 is
 *  accepted and fails each search, as in ASE. Returns 0, or 1 on a null
 *  session, a NaN \c stpmax, or another method, leaving the session as
 *  it was. ABI minor 69. */
int32_t rgmin_solver_set_ase_linesearch(rgmin_solver_t *solver, double stpmax);
/** Burdakov ray-truncation radius for session L-BFGS. A non-positive,
 *  NaN or infinite radius turns it off and still returns 0. This is
 *  not the Newton-model radius. Returns 0, or 1 on a null session.
 *  ABI minor 45. */
int32_t rgmin_solver_set_lbfgs_trust(rgmin_solver_t *solver, double radius);
/** Current Burdakov radius, or 0 when it is off or \c solver is null. */
double rgmin_solver_lbfgs_trust_radius(const rgmin_solver_t *solver);
/** Stop when the relative energy change between accepted steps falls
 *  below \c etol, the LAMMPS <tt>minimize etol</tt> test: with E the
 *  energy after an accepted step and E' the one before,
 *  |E - E'| < etol * 0.5 * (|E| + |E'| + sqrt(DBL_EPSILON)). Off until
 *  set. A negative or non-finite value, a null session, and a particle
 *  swarm session (it has no accepted-step energy sequence) return
 *  RGMIN_INVALID_PARAMETER and leave the session as it was; the reason
 *  is in rgmin_last_error. The finished step reports
 *  RGMIN_STOP_ENERGY_TOLERANCE, unless the gradient stop also holds, in
 *  which case the gradient stop wins and the step reports
 *  RGMIN_STOP_TOLERANCE. ABI minor 50. */
rgmin_status_t rgmin_solver_set_etol(rgmin_solver_t *solver, double etol);
/** Turn the energy-change stop off. ABI minor 50. */
void rgmin_solver_clear_etol(rgmin_solver_t *solver);
/** Stop once the session has made \c max_evals objective evaluations,
 *  the LAMMPS <tt>minimize maxeval</tt> test. Line-search trials count.
 *  The budget is read after each outer step, so the step that crosses it
 *  finishes and \ref rgmin_solver_evals can exceed \c max_evals by that
 *  step's evaluations. Zero or a null session returns
 *  RGMIN_INVALID_PARAMETER. Off until set. ABI minor 50. */
rgmin_status_t rgmin_solver_set_max_evals(rgmin_solver_t *solver, size_t max_evals);
/** Turn the evaluation budget off. ABI minor 50. */
void rgmin_solver_clear_max_evals(rgmin_solver_t *solver);
/** Objective evaluations the session's steps have made, the count
 *  rgmin_solver_set_max_evals compares. Zero for a null session.
 *  ABI minor 50. */
size_t rgmin_solver_evals(const rgmin_solver_t *solver);
/** Per-atom cap (eOn \c maxAtomMotionAppliedV). While the L-BFGS step
 *  is the default cap, this replaces that cap. After
 *  rgmin_solver_set_lbfgs_wolfe, and without a distance constraint set,
 *  this selects the geometry step and ignores \ref rgmin_solver_set_accept.
 *  With a set, L-BFGS keeps its
 *  two-loop step under the acceptance mode and the cap scales each trial
 *  before it returns to the set. A nominal steepest trial at least 64 times the cap takes one
 *  finite-difference curvature probe, clipped to the objective bounds.
 *  Ordinary starts use 0.1 I and a five-value nonmonotone window.
 *  An installed geometry preconditioner takes the place of the probe and
 *  of 0.1 I, also in the steepest fallbacks. Newton and dogleg scale a
 *  saddle kick to this length. Non-positive or non-finite clears it. A cleared
 *  cap is no cap, including the default eOn length. A session that never
 *  sets one keeps that default. */
void rgmin_solver_set_atom_maxmove(rgmin_solver_t *solver, double maxmove);
/** Capped Cartesian L-BFGS takes the geometry step: eOn's L-BFGS with a
 *  finite-difference or sy/yy initial curvature, resets on negative
 *  curvature, and an energy test with halvings. Nonzero turns it on; off,
 *  the per-atom cap only clips the two-loop trial. Needs a per-atom cap.
 *  Unset, a Wolfe session with an explicit per-atom cap takes this step;
 *  off keeps its strong Wolfe search under the cap. */
void rgmin_solver_set_geometry_step(rgmin_solver_t *solver, int32_t enabled);
/** eOn `lbfgs_project_rigid`. Nonzero declares a molecule and selects
 *  \c RGMIN_RIGID_AUTO; zero forces the Euclidean projection off. A
 *  quotient manifold still projects. */
void rgmin_solver_set_project_rigid(rgmin_solver_t *solver, int32_t enabled);
/** 0 off, 1 auto, 2 translation, 3 translation and rotation.
 *  Nonzero on \ref rgmin_solver_set_project_rigid is auto. */
typedef enum rgmin_rigid_mode_t {
    RGMIN_RIGID_OFF = 0,
    RGMIN_RIGID_AUTO = 1,
    RGMIN_RIGID_TRANSLATION = 2,
    RGMIN_RIGID_TRANSLATION_ROTATION = 3
} rgmin_rigid_mode_t;
/** Rigid-motion projection mode, an \ref rgmin_rigid_mode_t value. */
void rgmin_solver_set_rigid_mode(rgmin_solver_t *solver, int32_t mode);
/** Project in the Cartesian mass inner product `sum m_i u_i . v_i`. Turns
 *  the mass-weighted chart off. A raw force should leave this at zero. */
void rgmin_solver_set_rigid_mass_metric(rgmin_solver_t *solver, int32_t enabled);
/** The coordinates are `q_i = sqrt(m_i) x_i`, so the metric is Euclidean.
 *  Turns the Cartesian mass metric off; the two switches are not both on. */
void rgmin_solver_set_rigid_mass_weighted(rgmin_solver_t *solver, int32_t enabled);
/** Periodic axes. A slab is (1, 1, 0). */
void rgmin_solver_set_pbc_axes(rgmin_solver_t *solver, int32_t x, int32_t y, int32_t z);
/** Length 3N. A nonzero byte freezes that coordinate. NULL clears the mask. */
void rgmin_solver_set_frozen(rgmin_solver_t *solver, const uint8_t *frozen, size_t len);
/** Broken translations, then broken rotations. The host sets both. */
void rgmin_solver_set_broken_axes(rgmin_solver_t *solver, int32_t tx, int32_t ty,
                                int32_t tz, int32_t rx, int32_t ry, int32_t rz);
/** Al-Baali extra updates of the newest L-BFGS pair. Accepted and without
 *  effect: a replayed newest pair leaves the BFGS map unchanged. */
void rgmin_solver_set_extra_updates(rgmin_solver_t *solver, size_t extra);
/** Li-Fukushima cautious pair filter of L-BFGS: a pair `(s, y)` is dropped
 *  when `s . y < eps |s|^2 |g|^alpha`. `eps <= 0` turns the filter off. */
void rgmin_solver_set_cautious(rgmin_solver_t *solver, double eps, double alpha);
/** Opt-in L-BFGS NEB guards: distance, angle and curvature resets and an
 *  empty-memory scale of 0.01. Nonzero enables; other methods ignore it.
 *  ABI minor 28. */
void rgmin_solver_set_lbfgs_neb_guards(rgmin_solver_t *solver, int32_t enabled);

/** HiGHS feasible-set step. Nonzero enables it. Returns 0, or 1 if this
 *  build has no highs feature. */
int32_t rgmin_solver_set_highs(rgmin_solver_t *solver, int32_t enabled);
/** Per-coordinate box on \c x+p. A NULL side is unbounded. \a n is the
 *  length of each non-NULL side and must match the session dimension.
 *  Returns 0, or 1 if this build has no highs feature. */
int32_t rgmin_solver_set_box(rgmin_solver_t *solver, const double *lower,
                           const double *upper, size_t n);
/** L_inf trust radius on the HiGHS step. Non-positive clears it.
 *  Returns 0, or 1 if this build has no highs feature. */
int32_t rgmin_solver_set_trust(rgmin_solver_t *solver, double radius);
/** Alias with the same radius and feature contract. */
int32_t rgmin_solver_set_highs_trust(rgmin_solver_t *solver, double radius);

/** Append one sparse equality \c a.p = rhs. \a idx / \a coef length \a nnz.
 *  Returns 0, or 1 if this build has no highs feature. */
int32_t rgmin_solver_add_equality(rgmin_solver_t *solver, const size_t *idx,
                                const double *coef, size_t nnz, double rhs);
/** Drop every stored HiGHS equality. Returns 0, or 1 without highs. */
int32_t rgmin_solver_clear_equalities(rgmin_solver_t *solver);
/** HiGHS `solver` token. Constrained dest defaults to
 *  \c RGMIN_HIGHS_IPM. Unknown integers return 1. Returns 0, or 1
 *  without highs. */
typedef enum rgmin_highs_solver_t {
    RGMIN_HIGHS_CHOOSE = 0,
    RGMIN_HIGHS_SIMPLEX = 1,
    RGMIN_HIGHS_IPM = 2,
    RGMIN_HIGHS_IPX = 3,
    RGMIN_HIGHS_HIPO = 4,
    RGMIN_HIGHS_PDLP = 5,
    RGMIN_HIGHS_HIPDLP = 6,
    RGMIN_HIGHS_QPASM = 7
} rgmin_highs_solver_t;
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(rgmin_highs_solver_t) == sizeof(int32_t),
               "rgmin_highs_solver_t is i32-wide; do not build this header with -fshort-enums");
#endif
/** HiGHS solver for the constrained step. Unknown integers return 1. */
int32_t rgmin_solver_set_highs_solver(rgmin_solver_t *solver,
                                      rgmin_highs_solver_t kind);
/** HiGHS `run_crossover`. Constrained dest defaults to
 *  \c RGMIN_HIGHS_CROSSOVER_OFF. Unknown integers return 1. */
typedef enum rgmin_highs_crossover_t {
    RGMIN_HIGHS_CROSSOVER_CHOOSE = 0,
    RGMIN_HIGHS_CROSSOVER_ON = 1,
    RGMIN_HIGHS_CROSSOVER_OFF = 2
} rgmin_highs_crossover_t;
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(rgmin_highs_crossover_t) == sizeof(int32_t),
               "rgmin_highs_crossover_t is i32-wide; do not build this header with -fshort-enums");
#endif
/** Set HiGHS `run_crossover`. Unknown integers return 1. */
int32_t rgmin_solver_set_highs_crossover(rgmin_solver_t *solver,
                                         rgmin_highs_crossover_t kind);
/** Seconds one HiGHS solve may run. A finite positive value adds a
 *  wall-clock limit to the L-BFGS projection QP and replaces the 1.0 s of
 *  the feasible step QP. Zero or a negative value clears it, so the
 *  projection QP has no wall-clock limit again and runs on its fixed
 *  iteration budget. NaN or an infinite value returns 1 and leaves the
 *  limit as it was. Returns 0, or 1 on a NULL solver or a build without
 *  the highs feature. A step the constraints must shape that reaches the
 *  limit returns \c RGMIN_INVALID_PARAMETER, and \ref rgmin_last_error
 *  names the time limit. A projection QP that uses up its iteration
 *  budget fails the same way, and \ref rgmin_last_error names the
 *  iteration limit. ABI minor 72. */
int32_t rgmin_solver_set_highs_time_limit(rgmin_solver_t *solver, double seconds);
/** Hessian steps whose HiGHS solve reached its time limit and fell back
 *  to the step the session takes without HiGHS. Zero for a NULL solver,
 *  a session that takes no Hessian step, and a build without highs.
 *  ABI minor 72. */
size_t rgmin_solver_highs_timeouts(const rgmin_solver_t *solver);
/** HiGHS callback kind. Integers match HiGHS `HighsCallbackType`. */
typedef enum rgmin_highs_cb_kind_t {
    RGMIN_HIGHS_CB_LOGGING = 0,
    RGMIN_HIGHS_CB_SIMPLEX_INTERRUPT = 1,
    RGMIN_HIGHS_CB_IPM_INTERRUPT = 2
} rgmin_highs_cb_kind_t;
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(rgmin_highs_cb_kind_t) == sizeof(int32_t),
               "rgmin_highs_cb_kind_t is i32-wide; do not build this header with -fshort-enums");
#endif
/** HiGHS user callback. \a interrupt nonzero stops the solve.
 *  Stored on the session for every later constrained step. A NULL \a cb
 *  clears it. \a cb and \a user stay valid until cleared or the session
 *  is freed, and may be called from any thread that steps the session. */
typedef void (*rgmin_highs_callback_t)(int32_t kind, const char *message,
                                       int32_t *interrupt, void *user);
/** Install the HiGHS callback of \ref rgmin_highs_callback_t. A NULL `cb`
 *  clears it. */
int32_t rgmin_solver_set_highs_callback(rgmin_solver_t *solver,
                                        rgmin_highs_callback_t cb, void *user);
/** Embedded manifold. Euclidean is the default.
 *  Molecular clusters use RIGID_QUOTIENT (Sella Cartesian T+R,
 *  R^{3N}/SE(3)) or MW_RIGID (Page-McIver / Sella IRC Eckart).
 *  SO3 is length 9; SE3 is length 12. Oblique is n-by-m via
 *  rgmin_solver_set_oblique. Stiefel p>1 is rgmin_solver_set_stiefel.
 *  Token 7 is SPD, affine-invariant, packed row-major n*n. Token 8 is
 *  Grassmann Gr(n,1) of the packed length, or the Gr(n,p) that
 *  rgmin_solver_set_factor_shape names. Token 9 is the hyperboloid,
 *  packed length at least 2. Token 10 is the Poincare ball. Token 23 is
 *  U(n), interleaved row-major 2n^2, with n from rgmin_solver_set_unitary
 *  (default 1).
 *  Token 15 is skew-symmetric n-by-n, n >= 2.
 *  Token 16 is complex Euclidean C^n, packed interleaved, length 2n.
 *  Token 17 is the singleton {A} of packed length n (constantfactory).
 *  Token 18 is doubly-stochastic n-by-n (multinomialdoublystochasticfactory).
 *  Token 19 is symmetric doubly-stochastic n-by-n
 *  (multinomialsymmetricfactory).
 *  Token 20 is the complex unit sphere C^n, packed interleaved, length 2n.
 *  Token 21 is the positive orthant of packed length n (positivefactory).
 *  Token 22 is centered m-by-n matrices (centeredmatrixfactory). */
typedef enum rgmin_manifold_t {
    RGMIN_MANIFOLD_EUCLIDEAN = 0,
    RGMIN_MANIFOLD_SPHERE = 1,
    RGMIN_MANIFOLD_SO3 = 2,
    RGMIN_MANIFOLD_STIEFEL = 3,
    RGMIN_MANIFOLD_SE3 = 4,
    RGMIN_MANIFOLD_RIGID_QUOTIENT = 5,
    RGMIN_MANIFOLD_MW_RIGID = 6,
    RGMIN_MANIFOLD_OBLIQUE = 11,
    RGMIN_MANIFOLD_MULTINOMIAL = 12,
    RGMIN_MANIFOLD_COMPLEX_CIRCLE = 13,
    RGMIN_MANIFOLD_SYMMETRIC = 14,
    RGMIN_MANIFOLD_SKEWSYMMETRIC = 15,
    RGMIN_MANIFOLD_EUCLIDEAN_COMPLEX = 16,
    RGMIN_MANIFOLD_CONSTANT = 17,
    RGMIN_MANIFOLD_MULTINOMIAL_DS = 18,
    RGMIN_MANIFOLD_MULTINOMIAL_SYM = 19,
    RGMIN_MANIFOLD_SPHERE_COMPLEX = 20,
    RGMIN_MANIFOLD_SPD = 7,
    RGMIN_MANIFOLD_GRASSMANN = 8,
    RGMIN_MANIFOLD_HYPERBOLIC = 9,
    RGMIN_MANIFOLD_POINCARE = 10,
    RGMIN_MANIFOLD_POSITIVE = 21,
    RGMIN_MANIFOLD_CENTERED_MATRIX = 22,
    RGMIN_MANIFOLD_UNITARY = 23
} rgmin_manifold_t;
/** Select the session manifold by token. Tokens that carry a shape start
 *  at the defaults their entries name; the setters below give the shape. */
void rgmin_solver_set_manifold(rgmin_solver_t *solver, rgmin_manifold_t manifold);
/** Oblique OB(n,m): product of m unit spheres in R^n, column-major. */
void rgmin_solver_set_oblique(rgmin_solver_t *solver, size_t n, size_t m);
/** Stiefel St(n,p). p = 1 is the sphere packing. p > 1 is n*p. */
void rgmin_solver_set_stiefel(rgmin_solver_t *solver, size_t n, size_t p);
/** n unit-modulus complex numbers. Packed interleaved, length 2n. */
void rgmin_solver_set_complex_circle(rgmin_solver_t *solver, size_t n);
/** Complex Euclidean C^n. Packed interleaved, length 2n. */
void rgmin_solver_set_euclidean_complex(rgmin_solver_t *solver, size_t n);
/** Singleton of packed length n. manopt constantfactory. */
void rgmin_solver_set_constant(rgmin_solver_t *solver, size_t n);
/** Doubly-stochastic n-by-n, packed n*n. manopt
 *  multinomialdoublystochasticfactory. Token 18 defaults to n = 2. */
void rgmin_solver_set_multinomial_ds(rgmin_solver_t *solver, size_t n);
/** Symmetric doubly-stochastic n-by-n, packed n*n. manopt
 *  multinomialsymmetricfactory. Token 19 defaults to n = 2. */
void rgmin_solver_set_multinomial_sym(rgmin_solver_t *solver, size_t n);
/** Complex unit sphere in C^n. Packed interleaved, length 2n.
 *  manopt spherecomplexfactory. Token 20 defaults to n = 1. */
void rgmin_solver_set_sphere_complex(rgmin_solver_t *solver, size_t n);
/** Positive orthant of packed length n. manopt positivefactory.
 *  Token 21 defaults to n = 1. */
void rgmin_solver_set_positive(rgmin_solver_t *solver, size_t n);
/** Centered m-by-n matrices, packed m*n. manopt centeredmatrixfactory.
 *  Token 22 defaults to 2-by-2 centered columns. center_rows != 0
 *  centers rows. */
void rgmin_solver_set_centered_matrix(rgmin_solver_t *solver, size_t m, size_t n,
                                    int32_t center_rows);
/** Gr(n,p) for token 8 (Grassmann). A zero dimension clears the shape, and
 *  the session then reads Gr(len,1). */
void rgmin_solver_set_factor_shape(rgmin_solver_t *solver, size_t n, size_t p);
/** U(n), packed interleaved row-major, length 2n^2. Token 23. */
void rgmin_solver_set_unitary(rgmin_solver_t *solver, size_t n);

/** Cartesian power: count unit-weight copies of the shape-free manifold
 *  token factor (EUCLIDEAN, SPHERE, SO3, STIEFEL, SE3, RIGID_QUOTIENT,
 *  MW_RIGID, MULTINOMIAL, SYMMETRIC, SKEWSYMMETRIC), each of packed
 *  length block. manopt powermanifold. MW_RIGID copies read
 *  rgmin_solver_set_masses as one molecule reused on every copy or as
 *  every copy's masses in order. Returns 0, or 1 on a null session, a
 *  token whose shape needs its own setter, or a block the factor cannot
 *  hold; the manifold is then unchanged. ABI minor 44. */
int32_t rgmin_solver_set_power(rgmin_solver_t *solver, int32_t factor, size_t block,
                               size_t count);
/** Per-atom masses for MW_RIGID. n_atoms == 0 or masses == NULL
 *  restores unit mass and returns RGMIN_SUCCESS. A table that is not
 *  one mass per atom returns RGMIN_INVALID_PARAMETER and leaves the
 *  stored table unchanged. A null session returns
 *  RGMIN_INVALID_PARAMETER. Set the manifold first: a step returns
 *  RGMIN_INVALID_PARAMETER while the stored table does not fit the
 *  manifold. ABI minor 79. */
rgmin_status_t rgmin_solver_set_masses(rgmin_solver_t *solver,
                                       const double *masses, size_t n_atoms);
/** Periodic cell. Nonzero drops rotation (Sella proj_rot): R^{3N}/T(3). */
void rgmin_solver_set_periodic(rgmin_solver_t *solver, int32_t enabled);

/** Why a distance constraint set was refused or could not be met.
 *  Integers follow the Rust ConstraintError variants. ABI minor 31. */
typedef enum rgmin_constraint_error_t {
    /** The last error on this thread was not a constraint error. */
    RGMIN_CONSTRAINT_NONE = 0,
    /** Pairs, lengths or options that describe no set. */
    RGMIN_CONSTRAINT_MALFORMED = 1,
    /** A pair names an atom past the end of the coordinates. */
    RGMIN_CONSTRAINT_OUT_OF_RANGE = 2,
    /** A mass that is not positive and finite. */
    RGMIN_CONSTRAINT_MASS = 3,
    /** A session setting the set cannot run with: a manifold other than
     *  Euclidean, a geometry preconditioner, the HiGHS step, a
     *  periodic cell, PSO, or rigid projection at an active bound. */
    RGMIN_CONSTRAINT_UNSUPPORTED = 4,
    /** SHAKE, LINCS or the tangent solve spent its derived budget. */
    RGMIN_CONSTRAINT_NOT_CONVERGED = 5,
    /** A bond turned too far from its anchor direction. */
    RGMIN_CONSTRAINT_REVERSED = 6,
    /** The constraints of a block are linearly dependent. */
    RGMIN_CONSTRAINT_DEPENDENT = 7,
    /** LINCS was requested on a block where its expansion diverges. */
    RGMIN_CONSTRAINT_LINCS_UNSAFE = 8,
    /** SETTLE has no solution for a rigid triangle. */
    RGMIN_CONSTRAINT_SETTLE_DEGENERATE = 9,
    /** A constrained atom reached its coordinate bounds. */
    RGMIN_CONSTRAINT_BOUND = 10,
    /** A coordinate, mass or residual is not finite. */
    RGMIN_CONSTRAINT_NON_FINITE = 11
} rgmin_constraint_error_t;
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(rgmin_constraint_error_t) == sizeof(int32_t),
               "rgmin_constraint_error_t is i32-wide; do not build this header with -fshort-enums");
#endif
/** Kind of the last error on this thread when it was a constraint error,
 *  else RGMIN_CONSTRAINT_NONE. ABI minor 31. */
rgmin_constraint_error_t rgmin_last_constraint_error(void);
/** Solver for the blocks SETTLE does not take. ABI minor 31. */
typedef enum rgmin_constraint_solver_t {
    /** LINCS where its expansion converges at least as fast per pass as
     *  the Gauss-Seidel bound of SHAKE, SHAKE elsewhere. */
    RGMIN_CONSTRAINT_SOLVER_AUTO = 0,
    /** Gauss-Seidel SHAKE on every block. */
    RGMIN_CONSTRAINT_SOLVER_SHAKE = 1,
    /** LINCS on every block. A diverging block is RGMIN_CONSTRAINT_LINCS_UNSAFE. */
    RGMIN_CONSTRAINT_SOLVER_LINCS = 2
} rgmin_constraint_solver_t;
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(rgmin_constraint_solver_t) == sizeof(int32_t),
               "rgmin_constraint_solver_t is i32-wide; do not build this header with -fshort-enums");
#endif
/** Opaque set of distances |x_i - x_j| = d over packed 3 N coordinates.
 *  A session copies it, so the caller frees it whenever it likes. */
typedef struct rgmin_constraints_t rgmin_constraints_t;
/** Fix |x_i - x_j| = lengths[k] for pairs (pair_i[k], pair_j[k]), with unit
 *  masses, the automatic solver, SETTLE on rigid triangles and the
 *  rounding floor as tolerance. Null on bad arguments, with
 *  rgmin_last_error and rgmin_last_constraint_error set. ABI minor 31. */
rgmin_constraints_t *rgmin_constraints_create(const uint32_t *pair_i, const uint32_t *pair_j,
                                              const double *lengths, size_t npair);
/** Fix each pair at its distance in \a x of length \a n. ABI minor 31. */
rgmin_constraints_t *rgmin_constraints_create_at(const uint32_t *pair_i,
                                                 const uint32_t *pair_j, size_t npair,
                                                 const double *x, size_t n);
/** Release a set. Null is a no-op. */
void rgmin_constraints_free(rgmin_constraints_t *set);
/** One mass per atom; corrections and projections use the metric M^-1. */
rgmin_status_t rgmin_constraints_set_masses(rgmin_constraints_t *set, const double *masses,
                                            size_t n_atoms);
/** Solver for the blocks SETTLE does not take. An unknown integer is
 *  RGMIN_INVALID_PARAMETER. */
rgmin_status_t rgmin_constraints_set_solver(rgmin_constraints_t *set,
                                            rgmin_constraint_solver_t solver);
/** SETTLE on rigid triangles when \a on is nonzero (the default). */
rgmin_status_t rgmin_constraints_set_settle(rgmin_constraints_t *set, int32_t on);
/** Relative tolerance on |d^2 - r^2| / (2 d^2), the GROMACS shake-tol
 *  measure. Zero (the default) is the rounding floor of each constraint,
 *  and a smaller tolerance is raised to it. */
rgmin_status_t rgmin_constraints_set_tolerance(rgmin_constraints_t *set, double tolerance);
/** Fix the LINCS expansion order (GROMACS lincs-order). Zero derives it. */
rgmin_status_t rgmin_constraints_set_lincs_order(rgmin_constraints_t *set, size_t order);
/** Largest ratio of a relative residual to its tolerance at \a x: at most
 *  one when every constraint is met. NaN on a null argument, a length the
 *  set does not fit, or a non-finite residual. */
double rgmin_constraints_excess(const rgmin_constraints_t *set, const double *x, size_t n);
/** Return \a x to the set by corrections along the bonds of \a anchor, the
 *  point \a x was stepped from. On an error \a x is unchanged. */
rgmin_status_t rgmin_constraints_constrain(const rgmin_constraints_t *set,
                                           const double *anchor, double *x, size_t n);
/** Copy \a set into the session. Every later step keeps each constraint to
 *  its tolerance. Methods and Accept modes all run on the set; a setting
 *  the set cannot run with is RGMIN_CONSTRAINT_ERROR here or at the next
 *  step, and a step that cannot meet the set leaves \a x unchanged.
 *  ABI minor 31. */
rgmin_status_t rgmin_solver_set_distance_constraints(rgmin_solver_t *solver,
                                                     const rgmin_constraints_t *set);
/** Drop the session's set and its method memory. ABI minor 31. */
void rgmin_solver_clear_distance_constraints(rgmin_solver_t *solver);
/** Keep points on the level set `value(x) = target`. ABI minor 47. */
rgmin_status_t rgmin_solver_set_level_set(rgmin_solver_t *solver, double target);
/** Drop the session's level-set constraint. ABI minor 47. */
void rgmin_solver_clear_level_set(rgmin_solver_t *solver);
/**
 * One outer iteration: direction, line search, curvature update.
 * \a eval and \a grad are valid for this call only. \a x is in/out.
 *
 * \c out->stop is \c RGMIN_STOP_BUDGET while the fit goes on. With a zero
 * \c maxiter an L-BFGS session reports \c RGMIN_STOP_STEP_TOLERANCE once
 * max(n, 2) consecutive accepted steps move \a x while ||g|| stays at or
 * above gtol, the value stays inside the objective roundoff window
 * (\ref rgmin_solver_set_objective_roundoff, else four epsilon relative)
 * and ||g|| inside sqrt(eps) relative, both of the first of those steps.
 * The objective cannot resolve the progress those steps make, so a
 * caller's loop ends there. A positive \c maxiter never reports it.
 * The \c _fg variant behaves the same.
 * FIRE, FIRE 2.0 and quick-min return \c RGMIN_INTERNAL_ERROR when the
 * trial leaves the wide box an unbounded objective uses.
 * \ref rgmin_last_error says the step crosses the coordinate box, and
 * \a x stays at the last accepted point. A tighter objective box still
 * clips, and a coordinate box set on the session still clips.
 */
rgmin_status_t rgmin_solver_step(rgmin_solver_t *solver, rgmin_eval_fn eval,
                             rgmin_grad_fn grad, void *user,
                             DLManagedTensorVersioned *x, rgmin_report_t *out);
/** One Newton / RFO iteration. \a hess writes a length-\c n*n Hessian.
 *
 *  Newton and dogleg look for an unstable direction before they report
 *  \c RGMIN_STOP_TOLERANCE. They test each one that \a hess has with two or
 *  four calls of the objective beside the point, so a Hessian with noise
 *  names no saddle that the gradient does not have. When the gradient leaves
 *  a doubt, \ref rgmin_solver_unresolved_curvature gives it. When that check
 *  fails, or the point is a saddle
 *  and the session has left four already, its limit, the call returns
 *  \c RGMIN_INTERNAL_ERROR, \ref rgmin_last_error says that the point was not
 *  shown to be a minimum, and \a x stays as it was before the step. */
rgmin_status_t rgmin_solver_step_hess(rgmin_solver_t *solver, rgmin_eval_fn eval,
                                  rgmin_grad_fn grad, rgmin_hess_fn hess,
                                  void *user, DLManagedTensorVersioned *x,
                                  rgmin_report_t *out);
/** The doubt that the last successful step has about its minimum. Only
 *  \ref rgmin_solver_step_hess and \ref rgmin_solver_step_hess_fg with Newton
 *  or dogleg can have one.
 *
 *  Returns 1 when a direction along which the Hessian curves down has a
 *  change of the gradient that is smaller than its error, and 0 when the last
 *  step left no doubt, or for a null solver. \a hessian is the curvature in
 *  the Hessian, \a measured the one that the gradient gives, and \a error the
 *  bound on its error, each for a direction of unit length. With a 0 the
 *  outputs stay as they were. Each can be null. ABI minor 85. */
int32_t rgmin_solver_unresolved_curvature(const rgmin_solver_t *solver, double *hessian,
                                          double *measured, double *error);
/** Like \ref rgmin_solver_step with one fused (f, g) callback. */
rgmin_status_t rgmin_solver_step_fg(rgmin_solver_t *solver, rgmin_evalgrad_fn evalgrad,
                                void *user, DLManagedTensorVersioned *x,
                                rgmin_report_t *out);
/** Like \ref rgmin_solver_step_hess with one fused (f, g) callback. */
rgmin_status_t rgmin_solver_step_hess_fg(rgmin_solver_t *solver,
                                     rgmin_evalgrad_fn evalgrad, rgmin_hess_fn hess,
                                     void *user, DLManagedTensorVersioned *x,
                                     rgmin_report_t *out);
/** Record `s = x+ - x`, `y = g+ - g` from the caller's previous outer.
 *  Does not evaluate. Returns 0 on success. A near-zero `y` is refused
 *  by the L-BFGS pair gate and still returns 0. */
int32_t rgmin_solver_push_pair(rgmin_solver_t *solver, const double *s,
                             const double *y, size_t n);
/** Packed length of x. A null session returns zero. */
size_t rgmin_solver_dim(const rgmin_solver_t *solver);
/** Outer steps completed. A null session returns zero. */
size_t rgmin_solver_steps(const rgmin_solver_t *solver);
/** Gradient evaluations on this session. Null returns zero.
 *  A finite-difference product is \ref rgmin_solver_hvp_calls, not a gradient. */
size_t rgmin_solver_gradient_calls(const rgmin_solver_t *solver);
/** Hessian-vector products on this session. Null returns zero.
 *  Analytic and forward-difference products each count as one. */
size_t rgmin_solver_hvp_calls(const rgmin_solver_t *solver);
/** Number of accepted L-BFGS pairs. Null and other methods return zero. */
size_t rgmin_solver_pair_count(const rgmin_solver_t *solver);
/** Copy the gradient behind the last successful step report into
 *  \a out. \a n must equal the session dimension. Fails before the
 *  first step. ABI minor 29. */
rgmin_status_t rgmin_solver_report_gradient(const rgmin_solver_t *solver,
                                            double *out, size_t n);
/** Line-search rule for \ref rgmin_linesearch. Integers are stable. */
typedef enum rgmin_linesearch_kind_t {
    /** Brent on a golden-section bracket. */
    RGMIN_LINESEARCH_BRENT = 0,
    /** Armijo backtracking. */
    RGMIN_LINESEARCH_BACKTRACKING = 1,
    /** Goldstein two-sided condition. */
    RGMIN_LINESEARCH_GOLDSTEIN = 2,
    /** Strong Wolfe with zoom. */
    RGMIN_LINESEARCH_WOLFE = 3
} rgmin_linesearch_kind_t;
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(rgmin_linesearch_kind_t) == sizeof(int32_t),
               "rgmin_linesearch_kind_t is i32-wide; do not build this header with -fshort-enums");
#endif
/** Reject invalid constants or a zero trial limit without changing the session.
 *  The 0.5.2 header spelled this kind \c rgmin_linesearch_t. That name is
 *  the opaque search handle added with \ref rgmin_linesearch. */
rgmin_status_t rgmin_solver_set_linesearch(rgmin_solver_t *solver,
                                         rgmin_linesearch_kind_t kind,
                                         double c1, double c2, size_t maxiter);
/** Secant probe for unconstrained session nonlinear CG. A positive
 *  finite \c length takes one extra gradient per step at that distance
 *  along the unit search direction and steps by the one-dimensional
 *  Newton length (Sheppard, Terrell, and Henkelman, J. Chem. Phys. 128,
 *  134106 (2008), https://doi.org/10.1063/1.2841941). The unit direction
 *  has length 1 in the manifold metric. On a curved session the
 *  direction and the probe are projected onto the tangent space, both
 *  gradients are the Riemannian gradients, and each slope is the metric
 *  inner product of that gradient with the retraction velocity. Sphere
 *  and Stiefel use the induced Euclidean metric. After an accepted step
 *  the next direction is built from the preconditioned Riemannian
 *  gradient. A
 *  positive-curvature step is still clipped by the session caps. For
 *  f = x^2/2 at x = 1 and probe 1e-6 the Newton length is 1, the
 *  default per-atom cap 0.2 leaves x at 0.8, and clearing both caps
 *  leaves x at 0. Curvature that is not positive and finite uses a
 *  positive finite per-atom cap as the coefficient of the unit
 *  direction, then the Euclidean \c maxmove cap, then \c istep times
 *  the Euclidean length of the direction. When that length is not
 *  positive and finite, the step uses the norm of the direction. On a
 *  flat kind that coefficient is the Euclidean length of the whole
 *  step, not the largest-atom scaling of the trial clip. A direction
 *  that is not strictly downhill, or a trial replaced by the steepest
 *  fallback, restarts from steepest descent in the installed metric.
 *  Zero clears the probe and returns success. A negative, NaN, or
 *  infinite length returns \c RGMIN_INVALID_PARAMETER and leaves any
 *  installed probe in place. \ref rgmin_last_error names this function
 *  and the value. A successful call clears a stale error. GROMACS CG,
 *  Riemannian CG, and a constrained session ignore the length. This
 *  function stores it and other methods do not read it. The C++
 *  SolverConfig option and both Python bindings reject a method that
 *  is not nonlinear CG. Returns 0, or 1 on a null solver or a rejected
 *  length. ABI minor 74. */
rgmin_status_t rgmin_solver_set_cg_probe(rgmin_solver_t *solver, double length);


/** Opaque caller-driven line search. The search does not call an objective. */
typedef struct rgmin_linesearch rgmin_linesearch_t;

/** Start a line search from `x` along `dir`.
 *  The first \ref rgmin_linesearch call supplies the energy and gradient
 *  at `x`. Later calls supply them at the trial the previous call wrote.
 *  Null on a null pointer, a zero length, or an unknown kind. */
rgmin_linesearch_t *rgmin_linesearch_create(rgmin_linesearch_kind_t kind,
                                            const double *x, const double *dir,
                                            size_t n, double istep, double c1,
                                            double c2, double beta, size_t maxiter,
                                            double tol);
/** Advance the search with the caller's energy and gradient.
 *  Returns 0 and sets `*need_eval` to 1 when `x_out` is the next trial,
 *  or to 0 when `x_out` is the accepted point (`*value` and `*alpha` are
 *  then the accepted energy and absolute step). Returns 1 on a null
 *  argument or a gradient whose length is not the search dimension.
 *  The search never calls an objective. */
int32_t rgmin_linesearch(rgmin_linesearch_t *search, double f, const double *g,
                         double *x_out, double *alpha, double *value,
                         int32_t *need_eval);
/** Release a search from \ref rgmin_linesearch_create. Null is a no-op. */
void rgmin_linesearch_free(rgmin_linesearch_t *search);

/** Opaque `(s, y)` memory for \ref rgmin_lbfgs_direction.
 *  The handle accumulates pairs and does not evaluate an objective. */
typedef struct rgmin_lbfgs_pairs rgmin_lbfgs_pairs_t;

/** Apply H0 to `v`, writing `n` doubles to `out`. Return 0 on success.
 *  The callback is not an objective and must not call back into the
 *  same pair handle. */
typedef int32_t (*rgmin_h0_fn)(void *user, const double *v, double *out, size_t n);

/** Pair memory of dimension `n`. `capacity` 0 keeps ten pairs.
 *  Null when `n` is 0. */
rgmin_lbfgs_pairs_t *rgmin_lbfgs_pairs_create(size_t n, size_t capacity);
/** Append one pair. On success, `*stored` is 1 when the pair was kept
 *  and 0 when the curvature gate declined it. `stored` may be NULL.
 *  A length other than the handle dimension is \c RGMIN_INVALID_PARAMETER. */
rgmin_status_t rgmin_lbfgs_pairs_push(rgmin_lbfgs_pairs_t *pairs, const double *s,
                                      const double *y, size_t n, int32_t *stored);
/** Append one pair with the caller's `rho` in place of `1 / (s . y)`.
 *  The pair passes the curvature gate of \ref rgmin_lbfgs_pairs_push
 *  first, and a `rho` that is not finite and positive is declined.
 *  A declined pair returns success with `*stored` 0. `stored` may be
 *  NULL. A length other than the handle dimension is
 *  \c RGMIN_INVALID_PARAMETER. ABI minor 43. */
rgmin_status_t rgmin_lbfgs_pairs_push_rho(rgmin_lbfgs_pairs_t *pairs, const double *s,
                                          const double *y, double rho, size_t n,
                                          int32_t *stored);
/** Number of stored pairs. A null handle returns zero. */
size_t rgmin_lbfgs_pairs_count(const rgmin_lbfgs_pairs_t *pairs);
/** Drop every stored pair. A null handle is a no-op. */
void rgmin_lbfgs_pairs_clear(rgmin_lbfgs_pairs_t *pairs);
/** Release a handle from \ref rgmin_lbfgs_pairs_create. Null is a no-op. */
void rgmin_lbfgs_pairs_free(rgmin_lbfgs_pairs_t *pairs);
/** Direction `-H g`. Pass `h0_diag` or `apply_h0`, not both and not
 *  neither. An empty memory writes `-H0 g`. Does not evaluate an
 *  objective. A diagonal whose entries are all `gamma` is
 *  `H0 = gamma I`. `apply_h0` is called once, on the residual of the
 *  backward loop that starts from `grad`; the direction is `-H g` when
 *  that map is linear. ABI minor 38. */
rgmin_status_t rgmin_lbfgs_direction(const rgmin_lbfgs_pairs_t *pairs,
                                     const double *grad, const double *h0_diag,
                                     rgmin_h0_fn apply_h0, void *user, double *dir,
                                     size_t n);
/** Barzilai-Borwein BB2 inverse-Hessian scale `(s . y) / (y . y)`.
 *  Returns the quotient when `n` is positive, both pointers are
 *  non-null, `s . y` is finite and positive, `y . y` is finite and
 *  positive, and the quotient is finite and positive. Every other
 *  case returns `fallback`. A null pointer, `n == 0`, and a byte
 *  length that does not fit are not read. Any other call reads both
 *  buffers in full. The dot is the index-order sum. A constant
 *  `h0_diag` equal to the result matches `LbfgsH0::Scale` bit for
 *  bit (`H0 = gamma I`). Pass that diagonal to
 *  \ref rgmin_lbfgs_direction. ABI minor 76. */
double rgmin_lbfgs_bb2_inverse_scale(const double *s, const double *y,
                                     size_t n, double fallback);
/** Zero the span of an L-BFGS pair whose curvature is not positive.
 *  When both pointers are non-null, `length` is positive, and
 *  `offset + length` fits in `n` and in a slice, let `c` be the
 *  index-order dot of that span. When `c` is finite and `c <= 0`,
 *  both spans are set to 0. Every other combination, including a
 *  null pointer, a bad span, and an overflowing `offset + length`,
 *  leaves the buffers as passed. A null pointer, a zero length, an
 *  offset or length that overflows, and a span past `n` are not read.
 *  Any valid span is read in full before either buffer is written.
 *  The two regions may alias. ABI minor 76. */
void rgmin_lbfgs_exclude_nonpositive_block(double *s, double *y, size_t n,
                                           size_t offset, size_t length);

/** Two-loop `d = -H g` with no evaluation and no push. Empty memory
 *  is steepest descent (`-g`). Writes \a n entries to \a dir. */
rgmin_status_t rgmin_solver_search_direction(rgmin_solver_t *solver,
                                          const double *grad, double *dir,
                                          size_t n);

/** Riemannian CG coefficient, transport and line search.
 *  Start from \ref rgmin_rcg_options_default. ABI minor 65.
 *
 *  \c beta is 0 for Fletcher-Reeves, 1 for PRP+ (a negative Polak-Ribiere
 *  coefficient is replaced by zero) and 2 for Hager-Zhang.
 *  \c transport is 0 for the scaled transport and 1 for the identity.
 *  \c linesearch is 0 for the strong Wolfe search and 1 for Brent
 *  (\c LineSearch::default). Any other integer is
 *  \c RGMIN_INVALID_PARAMETER.
 *  \c grad_tol is the Riemannian gradient norm that stops the run. It
 *  must be finite and not negative. \c max_iter is the iteration cap.
 *  \c initial_step is the length of the first trial displacement. It
 *  must be finite and positive. Anything else is
 *  \c RGMIN_INVALID_PARAMETER. */
typedef struct rgmin_rcg_options_t {
    int32_t beta;
    int32_t transport;
    int32_t linesearch;
    double grad_tol;
    size_t max_iter;
    double initial_step;
} rgmin_rcg_options_t;

/** Rust \c RcgOptions::default, which a NULL \a options selects:
 *  PRP+, the scaled transport, the strong Wolfe search, and the named
 *  gradient tolerance, iteration cap and opening length. ABI minor 65. */
rgmin_rcg_options_t rgmin_rcg_options_default(void);

/** Riemannian CG on Euclidean space. \a options NULL selects
 *  \ref rgmin_rcg_options_default. \a x is updated in place and \a out
 *  is written on success. A non-finite \a x, a NULL \a x, \a eval,
 *  \a grad or \a out, an unknown tag, or a tolerance or step that
 *  \ref rgmin_rcg_options_t refuses returns
 *  \c RGMIN_INVALID_PARAMETER and leaves \a x as it was. So does a
 *  line-search trial whose retraction slope cannot be resolved. A panic
 *  is \c RGMIN_INTERNAL_ERROR. */
rgmin_status_t rgmin_minimize_rcg(rgmin_eval_fn eval, rgmin_grad_fn grad, void *user,
                                  DLManagedTensorVersioned *x,
                                  const rgmin_rcg_options_t *options, rgmin_report_t *out);

/** Directional curvature `d^T H(x) d`. Non-success falls back to the probe. */
typedef rgmin_status_t (*rgmin_curv_fn)(void *user, const DLManagedTensorVersioned *x,
                                    const DLManagedTensorVersioned *d,
                                    double *curv_out);

/** Møller SCG damping, tolerances and conjugacy. Start from
 *  \ref rgmin_scg_params_default. */
typedef struct rgmin_scg_params_t {
    double sigma0;
    double lambda;
    double lambda_limit;
    double tol_sol;
    double tol_func;
    /** Leaf conjugacy. Literal: 0 is Fletcher-Reeves. Values outside
     *  0..8 are \c RGMIN_INVALID_PARAMETER. 8 is Polak-Ribiere-Plus.
     *  Ignored when \a params is NULL (Netlab Polak-Ribiere). */
    rgmin_conjugacy_t conjugacy;
} rgmin_scg_params_t;
/** The record a NULL \a params stands for: Rust \c ScgParams::default
 *  (sigma0 1e-4, lambda 1, lambda_limit 1e60, tol_sol 1e-6, tol_func
 *  1e-8) with \c RGMIN_CONJUGACY_POLAK_RIBIERE. ABI minor 46. */
rgmin_scg_params_t rgmin_scg_params_default(void);

/** Accepted-step SCG convergence rule. Both require objective convergence. */
typedef enum rgmin_scg_step_tolerance_t {
    /** ||alpha d||_inf < tol_sol. */
    RGMIN_SCG_ABSOLUTE_INFINITY = 0,
    /** ||alpha d||_2 < tol_sol * (1 + ||accepted x||_2). */
    RGMIN_SCG_RELATIVE_EUCLIDEAN = 1
} rgmin_scg_step_tolerance_t;

/** Optional SCG policies, separate from the stable parameter record.
 *  Start from \ref rgmin_scg_options_default. */
typedef struct rgmin_scg_options_t {
    /** Literal rgmin_scg_step_tolerance_t. Unknown integers are rejected. */
    int32_t step_tolerance;
} rgmin_scg_options_t;
/** Rust \c ScgOptions::default, which a NULL \a options selects:
 *  \c RGMIN_SCG_ABSOLUTE_INFINITY. ABI minor 46. */
rgmin_scg_options_t rgmin_scg_options_default(void);

/** \ref rgmin_minimize_scg_with_options with \a ctrl_size read as in
 *  \ref rgmin_minimize_opts_sized. ABI minor 55. */
rgmin_status_t rgmin_minimize_scg_with_options_sized(
    rgmin_eval_fn eval, rgmin_grad_fn grad, rgmin_curv_fn curv, void *user,
    DLManagedTensorVersioned *x, const rgmin_control_t *ctrl, size_t ctrl_size,
    const rgmin_scg_params_t *params, const rgmin_scg_options_t *options,
    rgmin_report_t *out);
/**
 * Møller SCG. \a curv may be NULL (finite-difference probe).
 * This inline function calls \ref rgmin_minimize_scg_with_options_sized.
 *
 * \a params NULL selects ScgParams defaults, Polak-Ribiere, and
 * Restart::Never. A filled \a params takes \c conjugacy literally
 * (0 is Fletcher-Reeves). Restart is not a C token; the waist
 * passes Never. Møller n-success reset stays inside the Rust loop.
 * gpr_optim RgminScg.inl writes \c RGMIN_CONJUGACY_LIU_STOREY. In-tree
 * SCG.inl does not call this entry.
 *
 * A positive \c ctrl->maxmove is the Euclidean cap. Zero keeps the
 * defaults. A negative value leaves every step cap off.
 *
 * A zero \c ctrl->maxiter also stops, with \c RGMIN_STOP_STEP_TOLERANCE
 * while ||g|| is at or above gtol, after max(n, 2) consecutive accepted
 * steps that pass \c tol_func and never reduce ||g||. A positive
 * \c ctrl->maxiter is unaffected.
 */
static inline rgmin_status_t rgmin_minimize_scg(rgmin_eval_fn eval, rgmin_grad_fn grad,
                                rgmin_curv_fn curv, void *user, DLManagedTensorVersioned *x,
                                const rgmin_control_t *ctrl,
                                const rgmin_scg_params_t *params, rgmin_report_t *out) {
    return rgmin_minimize_scg_with_options_sized(eval, grad, curv, user, x, ctrl,
                                                 sizeof(rgmin_control_t), params, NULL, out);
}
/** SCG with explicit convergence policy. NULL options selects the legacy rule. */
static inline rgmin_status_t rgmin_minimize_scg_with_options(
    rgmin_eval_fn eval, rgmin_grad_fn grad, rgmin_curv_fn curv, void *user,
    DLManagedTensorVersioned *x, const rgmin_control_t *ctrl,
    const rgmin_scg_params_t *params, const rgmin_scg_options_t *options,
    rgmin_report_t *out) {
    return rgmin_minimize_scg_with_options_sized(eval, grad, curv, user, x, ctrl,
                                                 sizeof(rgmin_control_t), params, options, out);
}

/** Cautious limited-memory Riemannian BFGS. Start from
 *  \ref rgmin_rlbfgs_default. ABI minor 51. */
typedef struct rgmin_rlbfgs_t {
    size_t memory;
    double cautious_slope;
    double armijo;
    double backtrack;
    size_t linesearch_max;
    double grad_ratio;
} rgmin_rlbfgs_t;
/** The record a NULL \a params stands for: Rust \c Rlbfgs::default.
 *  ABI minor 51. */
rgmin_rlbfgs_t rgmin_rlbfgs_default(void);

/** \ref rgmin_minimize_rlbfgs with \a ctrl_size read as in
 *  \ref rgmin_minimize_opts_sized. ABI minor 55. */
rgmin_status_t rgmin_minimize_rlbfgs_sized(rgmin_eval_fn eval, rgmin_grad_fn grad, void *user,
                                     DLManagedTensorVersioned *x, const rgmin_control_t *ctrl,
                                     size_t ctrl_size, const rgmin_rlbfgs_t *params,
                                     rgmin_manifold_t manifold, rgmin_report_t *out);
/** Cautious limited-memory Riemannian BFGS on \a manifold.
 *  NULL \a params selects \ref rgmin_rlbfgs_default. \a manifold uses
 *  the same default shapes as \ref rgmin_solver_set_manifold.
 *  A positive \c ctrl->maxmove caps the ambient trial length. Zero
 *  leaves that cap off. ABI minor 51. */
static inline rgmin_status_t rgmin_minimize_rlbfgs(rgmin_eval_fn eval, rgmin_grad_fn grad,
                                     void *user, DLManagedTensorVersioned *x,
                                     const rgmin_control_t *ctrl,
                                     const rgmin_rlbfgs_t *params, rgmin_manifold_t manifold,
                                     rgmin_report_t *out) {
    return rgmin_minimize_rlbfgs_sized(eval, grad, user, x, ctrl, sizeof(rgmin_control_t),
                                       params, manifold, out);
}




/** Closed eigensolver tag. Integers match schema/eigen.capnp. */
typedef enum rgmin_eigen_kind_t {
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
    RGMIN_EIGEN_LIBKRYLOV = 15
} rgmin_eigen_kind_t;

/** Typed lowest-mode parameters. Start from \ref rgmin_eigen_params_default. */
typedef struct rgmin_eigen_params_t {
    /** Literal rgmin_eigen_kind_t. Unknown integers are RGMIN_INVALID_PARAMETER. */
    int32_t kind;
    uint32_t nev;
    uint32_t krylov;
    uint32_t max_iter;
    double tol;
} rgmin_eigen_params_t;
/** Rust \c EigenParams::default, the record a NULL \a params stands for:
 *  \c RGMIN_EIGEN_LANCZOS, nev 1, and krylov, max_iter and tol 0 (the
 *  solver's own choices). ABI minor 46. */
rgmin_eigen_params_t rgmin_eigen_params_default(void);

typedef struct rgmin_lowest_mode_t {
    double value;
    size_t actions;
} rgmin_lowest_mode_t;

typedef rgmin_status_t (*rgmin_hvp_fn)(void *user, const DLManagedTensorVersioned *x,
                                   const DLManagedTensorVersioned *v,
                                   DLManagedTensorVersioned *hv_out);

/** Apply preconditioner T to one row-major n-by-m block. \a block and
 *  \a out have rank 2 and shape (n, m). A null function pointer at
 *  \ref rgmin_lowest_eigenpairs_ex is the identity and is not called.
 *  ABI minor 42. */
typedef rgmin_status_t (*rgmin_precond_fn)(void *user, const DLManagedTensorVersioned *block,
                                       DLManagedTensorVersioned *out);

/**
 * Matrix-free lowest Hessian eigenpair. \a params NULL is Lanczos.
 * Unlinked kinds return \c RGMIN_UNAVAILABLE. The vector is written
 * to \a mode_out. A \a seed that is not finite, or is zero for Lanczos,
 * LOBPCG and the dimer, returns \c RGMIN_INVALID_PARAMETER. A search that
 * ends at its limit returns its best pair with \c RGMIN_SUCCESS:
 * \ref rgmin_lowest_eigenpairs_ex tells whether a pair has converged.
 */
rgmin_status_t rgmin_lowest_eigenpair(rgmin_hvp_fn hvp, void *user,
                                    const DLManagedTensorVersioned *x,
                                    const DLManagedTensorVersioned *seed,
                                    DLManagedTensorVersioned *mode_out,
                                    const rgmin_eigen_params_t *params,
                                    rgmin_lowest_mode_t *out);

/** \ref rgmin_minimize_hvp_opts with \a ctrl_size read as in
 *  \ref rgmin_minimize_opts_sized. ABI minor 55. */
rgmin_status_t rgmin_minimize_hvp_opts_sized(rgmin_eval_fn eval, rgmin_grad_fn grad,
                              rgmin_hvp_fn hvp, void *user,
                              DLManagedTensorVersioned *x,
                              const rgmin_control_t *ctrl, size_t ctrl_size,
                              rgmin_method_t method, int error_on_unmet,
                              int backward_polish, rgmin_report_t *out);
/** Steihaug-Toint Newton-CG. \a hvp writes \c H(x) v. \c method is
 *  \c RGMIN_NEWTON_CG or \c RGMIN_NEWTON_PCG. No dense Hessian is formed. */
static inline rgmin_status_t rgmin_minimize_hvp(rgmin_eval_fn eval, rgmin_grad_fn grad,
                              rgmin_hvp_fn hvp, void *user,
                              DLManagedTensorVersioned *x,
                              const rgmin_control_t *ctrl, rgmin_method_t method,
                              rgmin_report_t *out) {
    return rgmin_minimize_hvp_opts_sized(eval, grad, hvp, user, x, ctrl,
                                         sizeof(rgmin_control_t), method, 0, 0, out);
}
/** \ref rgmin_minimize_hvp with the two opt-in flags. Nonzero
 *  \a backward_polish polishes from the Hessian-vector product.
 *  ABI minor 49. */
static inline rgmin_status_t rgmin_minimize_hvp_opts(rgmin_eval_fn eval, rgmin_grad_fn grad,
                              rgmin_hvp_fn hvp, void *user,
                              DLManagedTensorVersioned *x,
                              const rgmin_control_t *ctrl, rgmin_method_t method,
                              int error_on_unmet, int backward_polish,
                              rgmin_report_t *out) {
    return rgmin_minimize_hvp_opts_sized(eval, grad, hvp, user, x, ctrl,
                                         sizeof(rgmin_control_t), method, error_on_unmet,
                                         backward_polish, out);
}
/** Apply the inverse of a preconditioner P to one vector: \a z_out = P^{-1}
 *  \a r for symmetric positive definite P. Both tensors are rank 1 and
 *  length n, valid for this call only. A null pointer at
 *  \ref rgmin_minimize_hvp_precond is the identity and is not called.
 *  ABI minor 66. */
typedef rgmin_status_t (*rgmin_vec_precond_fn)(void *user, const DLManagedTensorVersioned *r,
                                               DLManagedTensorVersioned *z_out);
/** \ref rgmin_minimize_hvp_precond with \a ctrl_size read as in
 *  \ref rgmin_minimize_opts_sized. ABI minor 66. */
rgmin_status_t rgmin_minimize_hvp_precond_sized(
    rgmin_evalgrad_fn evalgrad, rgmin_hvp_fn hvp, rgmin_vec_precond_fn precond, void *user,
    DLManagedTensorVersioned *x, const rgmin_control_t *ctrl, size_t ctrl_size,
    int error_on_unmet, int backward_polish, rgmin_report_t *out);
/**
 * Trust-region Newton-CG under a caller preconditioner. \a evalgrad writes
 * the value and gradient, \a hvp writes H(x) v, and \a precond applies P^{-1}
 * to one residual; NULL is the identity. \a user reaches all three
 * callbacks. P takes no iterate and stays fixed for the solve. \a ctrl
 * \c istep seeds the trust radius and \c maxmove caps it. A callback that
 * returns a non-success status aborts the solve with that status and
 * leaves \a x and \a out as they were; \ref rgmin_last_error names the
 * callback. Negative curvature is followed to the trust boundary, not
 * refused. One outer iteration allocates 10 length-n arrays and one inner CG
 * iteration 2. ABI minor 66.
 */
static inline rgmin_status_t rgmin_minimize_hvp_precond(
    rgmin_evalgrad_fn evalgrad, rgmin_hvp_fn hvp, rgmin_vec_precond_fn precond, void *user,
    DLManagedTensorVersioned *x, const rgmin_control_t *ctrl, int error_on_unmet,
    int backward_polish, rgmin_report_t *out) {
    return rgmin_minimize_hvp_precond_sized(evalgrad, hvp, precond, user, x, ctrl,
                                            sizeof(rgmin_control_t), error_on_unmet,
                                            backward_polish, out);
}
/** One Steihaug-Toint iteration. Legal on \c RGMIN_NEWTON_CG and
 *  \c RGMIN_NEWTON_PCG. \a hvp is a product, not a matrix. */
rgmin_status_t rgmin_solver_step_hvp(rgmin_solver_t *solver, rgmin_eval_fn eval,
                                 rgmin_grad_fn grad, rgmin_hvp_fn hvp, void *user,
                                 DLManagedTensorVersioned *x, rgmin_report_t *out);



/** Separate backend settings. ChASE reads both fields. Block LOBPCG
 *  ignores them. A null pointer selects the defaults. The base
 *  parameter record retains its layout. Start from
 *  \ref rgmin_eigen_options_default. */
typedef struct rgmin_eigen_options_t {
    /** ChASE filter degree. Zero selects the backend default. */
    uint32_t degree;
    /** ChASE extra search dimensions. Zero selects the backend default. */
    uint32_t extra;
} rgmin_eigen_options_t;
/** The ChASE settings of Rust \c EigenParams::default, which a NULL
 *  \a options selects: degree 0 and extra 0. ABI minor 46. */
rgmin_eigen_options_t rgmin_eigen_options_default(void);

/** One pair from \ref rgmin_lowest_eigenpairs. \c actions is the product
 *  count of the whole solve. ABI minor 39. */
typedef struct rgmin_eigenpair_t {
    double value;
    size_t actions;
} rgmin_eigenpair_t;

/**
 * k lowest eigenpairs of a symmetric product (block LOBPCG, Knyazev 2001).
 * \a seed and \a modes_out are row-major n-by-k: rank 2 with shape (n, k),
 * or rank 1 of length n*k. They may alias. \a values_out and \a pairs_out
 * have length k, values ascending. Each \c actions field is the product
 * count of the solve. \a params NULL selects tol 1e-8 and
 * max_iter = max(n, 8). \a options NULL is accepted; this matrix-free
 * solve ignores ChASE degree and extra. An unlinked \a params->kind
 * returns \c RGMIN_UNAVAILABLE. k = 0, k > n, and non-finite input return
 * \c RGMIN_INVALID_PARAMETER. ABI minor 39. This record layout stays.
 * Residuals, converged flags, and a preconditioner are
 * \ref rgmin_lowest_eigenpairs_ex.
 */
rgmin_status_t rgmin_lowest_eigenpairs(
    rgmin_hvp_fn hvp, void *user, const DLManagedTensorVersioned *x,
    const DLManagedTensorVersioned *seed, DLManagedTensorVersioned *modes_out,
    DLManagedTensorVersioned *values_out, const rgmin_eigen_params_t *params,
    const rgmin_eigen_options_t *options, rgmin_eigenpair_t *pairs_out, size_t k);

/** One pair from \ref rgmin_lowest_eigenpairs_ex. The first two fields
 *  match \ref rgmin_eigenpair_t. \c residual is ||Hv - lambda v|| and
 *  \c converged is 1 when that residual met the tolerance. ABI minor 42. */
typedef struct rgmin_eigenpair_ex_t {
    double value;
    size_t actions;
    double residual;
    int32_t converged;
} rgmin_eigenpair_ex_t;

/**
 * \ref rgmin_lowest_eigenpairs with each pair's residual and converged
 * flag, and an optional preconditioner. \a precond NULL is the identity
 * and is not called; values and vectors then match
 * \ref rgmin_lowest_eigenpairs bit for bit. \a precond applies T to one
 * row-major n-by-m block. \a pairs_out has length k. ABI minor 42.
 * \ref rgmin_eigenpair_t is unchanged.
 */
rgmin_status_t rgmin_lowest_eigenpairs_ex(
    rgmin_hvp_fn hvp, void *user, rgmin_precond_fn precond, void *precond_user,
    const DLManagedTensorVersioned *x, const DLManagedTensorVersioned *seed,
    DLManagedTensorVersioned *modes_out, DLManagedTensorVersioned *values_out,
    const rgmin_eigen_params_t *params, const rgmin_eigen_options_t *options,
    rgmin_eigenpair_ex_t *pairs_out, size_t k);

/**
 * Lowest Hessian eigenpair with separate optional backend settings.
 * Matrix-free backends ignore the ChASE degree and extra dimensions.
 * A null options pointer selects the backend defaults. The callback and
 * tensor requirements match rgmin_lowest_eigenpair.
 */
rgmin_status_t rgmin_lowest_eigenpair_with_options(
    rgmin_hvp_fn hvp, void *user, const DLManagedTensorVersioned *x,
    const DLManagedTensorVersioned *seed, DLManagedTensorVersioned *mode_out,
    const rgmin_eigen_params_t *params, const rgmin_eigen_options_t *options,
    rgmin_lowest_mode_t *out);

/** Caller-owned Eckart buffers. One per image. */
typedef struct rgmin_rigid_workspace rgmin_rigid_workspace_t;
/** Empty workspace, owned by the caller. Release it with
 *  \ref rgmin_rigid_workspace_free. */
rgmin_rigid_workspace_t *rgmin_rigid_workspace_new(void);
/** Free a workspace from \ref rgmin_rigid_workspace_new. NULL is a no-op. */
void rgmin_rigid_workspace_free(rgmin_rigid_workspace_t *ws);
/** Rank of the last projection, or Hessian projection, on this workspace;
 *  0 for NULL. */
size_t rgmin_rigid_workspace_rank(const rgmin_rigid_workspace_t *ws);
/** P v in place. n_mass == 0 is unit mass. frozen == NULL is no freeze. */
rgmin_status_t rgmin_rigid_project(
    rgmin_rigid_workspace_t *ws, double *v, size_t n, const double *pos,
    const double *masses, size_t n_mass, int32_t mode,
    int32_t mass_weighted_coords, int32_t mass_metric, int32_t pbc_x, int32_t pbc_y,
    int32_t pbc_z, const uint8_t *frozen, int32_t broken_tx, int32_t broken_ty,
    int32_t broken_tz, int32_t broken_rx, int32_t broken_ry, int32_t broken_rz);
/** Row-major H of length n*n becomes P H P. */
rgmin_status_t rgmin_rigid_project_hessian(
    rgmin_rigid_workspace_t *ws, double *h, size_t n, const double *pos,
    const double *masses, size_t n_mass, int32_t mode,
    int32_t mass_weighted_coords, int32_t mass_metric, int32_t pbc_x, int32_t pbc_y,
    int32_t pbc_z, const uint8_t *frozen, int32_t broken_tx, int32_t broken_ty,
    int32_t broken_tz, int32_t broken_rx, int32_t broken_ry, int32_t broken_rz);
/** Horn / Coutsias. Any periodic axis skips the rotation. */
rgmin_status_t rgmin_rigid_align(double *mobile, const double *reference, size_t n,
                             const double *masses, size_t n_mass, int32_t pbc_x,
                             int32_t pbc_y, int32_t pbc_z, double *rmsd);

/** \defgroup manifold Riemannian manifold handles (ABI minor 41)
 *
 *  An \ref rgmin_manifold_handle_t is a Stiefel St(n, p), an SPD(p) or a
 *  product of them. \ref rgmin_manifold_t is the unrelated session token
 *  of \ref rgmin_solver_set_manifold.
 *
 *  Every buffer is caller-owned, column-major, and \c len doubles long,
 *  where \c len is \ref rgmin_manifold_len:
 *  - Stiefel: an n-by-p frame with X^T X = I, \c len = n*p.
 *  - SPD: a p-by-p symmetric positive definite matrix, \c len = p*p.
 *  - Product: the factors' blocks one after another, in factor order.
 *  Tangent vectors and Euclidean gradients use the packing of the point.
 *
 *  Each call returns \c RGMIN_SUCCESS, or \c RGMIN_INVALID_PARAMETER on a
 *  null pointer, a \c len other than the packed length, a non-finite
 *  entry, an SPD point that is not symmetric positive definite, or a
 *  rank-deficient Stiefel retraction; \ref rgmin_last_error names the
 *  cause. Inputs are copied first and outputs are written only on
 *  success, so an output may alias an input.
 *  @{ */

/** Opaque manifold. Create with \ref rgmin_manifold_stiefel,
 *  \ref rgmin_manifold_spd or \ref rgmin_manifold_product; release with
 *  \ref rgmin_manifold_free. */
typedef struct rgmin_manifold_handle rgmin_manifold_handle_t;

/** Stiefel retraction for \ref rgmin_manifold_stiefel. */
typedef enum rgmin_stiefel_retraction_t {
    /** Q factor of X + V with a positive diagonal R. First order. */
    RGMIN_STIEFEL_QR = 0,
    /** Polar factor (X + V) ((X + V)^T (X + V))^{-1/2}. Second order. */
    RGMIN_STIEFEL_POLAR = 1
} rgmin_stiefel_retraction_t;

/** SPD metric for \ref rgmin_manifold_spd. */
typedef enum rgmin_spd_metric_t {
    /** <U, V>_X = tr(X^{-1} U X^{-1} V). */
    RGMIN_SPD_AFFINE_INVARIANT = 0,
    /** <U, V>_X = <Dlog(X)[U], Dlog(X)[V]>_F. */
    RGMIN_SPD_LOG_EUCLIDEAN = 1
} rgmin_spd_metric_t;

/** St(n, p), 1 <= p <= n, under the embedded metric. \a retraction is an
 *  \ref rgmin_stiefel_retraction_t value. Null on a bad shape or an
 *  unknown retraction. */
rgmin_manifold_handle_t *rgmin_manifold_stiefel(size_t n, size_t p, int32_t retraction);
/** SPD(p), p >= 1. \a metric is an \ref rgmin_spd_metric_t value. The
 *  retraction is the exponential of the metric. Null on p = 0 or an
 *  unknown metric. */
rgmin_manifold_handle_t *rgmin_manifold_spd(size_t p, int32_t metric);
/** Molecular or cluster quotient R^{3N}/SE(3) (periodic == 0) or
 *  R^{3N}/T(3) (periodic != 0). Packed length is 3 * n_atoms. Null when
 *  n_atoms == 0. ABI minor 56. */
rgmin_manifold_handle_t *rgmin_manifold_rigid_quotient(size_t n_atoms, int32_t periodic);
/** Product of \a count handles in order. The factors are copied; the
 *  caller still frees each one. Null on a null array or entry, or
 *  \a count = 0. */
rgmin_manifold_handle_t *rgmin_manifold_product(const rgmin_manifold_handle_t *const *factors,
                                                size_t count);
/** Release a handle. Null is a no-op. */
void rgmin_manifold_free(rgmin_manifold_handle_t *manifold);
/** Packed length of one point. A null handle returns 0. */
size_t rgmin_manifold_len(const rgmin_manifold_handle_t *manifold);

/** Tangent projection of the ambient \a v at \a x.
 *  Stiefel: V - X sym(X^T V). SPD: sym(V). */
rgmin_status_t rgmin_manifold_project(const rgmin_manifold_handle_t *manifold, const double *x,
                                      const double *v, double *out, size_t len);
/** Riemannian gradient at \a x from the Euclidean gradient \a egrad.
 *  Stiefel: the projection. SPD affine-invariant: X sym(G) X.
 *  SPD log-Euclidean: Dlog(X)^{-2}[sym(G)]. */
rgmin_status_t rgmin_manifold_egrad_to_rgrad(const rgmin_manifold_handle_t *manifold,
                                             const double *x, const double *egrad, double *out,
                                             size_t len);
/** Retraction of the step \a v at \a x. Stiefel: the handle's QR or polar
 *  retraction. SPD: the exponential of the metric. */
rgmin_status_t rgmin_manifold_retract(const rgmin_manifold_handle_t *manifold, const double *x,
                                      const double *v, double *out, size_t len);
/** Riemannian exponential at \a x; \a v is projected to the tangent space
 *  first. Stiefel: the embedded-metric geodesic (Edelman, Arias, Smith
 *  1998). SPD: the geodesic of the metric. */
rgmin_status_t rgmin_manifold_exp(const rgmin_manifold_handle_t *manifold, const double *x,
                                  const double *v, double *out, size_t len);
/** Riemannian logarithm of \a y at \a x, the inverse of
 *  \ref rgmin_manifold_exp. A handle with a Stiefel factor returns
 *  \c RGMIN_INVALID_PARAMETER. */
rgmin_status_t rgmin_manifold_log(const rgmin_manifold_handle_t *manifold, const double *x,
                                  const double *y, double *out, size_t len);
/** Vector transport of \a v from \a x_from to \a x_to. Stiefel: projection
 *  at \a x_to. SPD: parallel transport of the metric. */
rgmin_status_t rgmin_manifold_transport(const rgmin_manifold_handle_t *manifold,
                                        const double *x_from, const double *x_to,
                                        const double *v, double *out, size_t len);
/** Riemannian inner product of the tangents \a u and \a v at \a x, written
 *  to \a *out. The product metric is the sum of the factor metrics. */
rgmin_status_t rgmin_manifold_inner(const rgmin_manifold_handle_t *manifold, const double *x,
                                    const double *u, const double *v, double *out, size_t len);
/** One Riemannian gradient step. \a rgrad_out is the Riemannian gradient
 *  of \a egrad at \a x; \a x_out is the retraction of -t * rgrad_out at
 *  \a x. \a t must be finite. \a rgrad_out and \a x_out must not alias
 *  each other. */
rgmin_status_t rgmin_manifold_gradient_step(const rgmin_manifold_handle_t *manifold,
                                            const double *x, const double *egrad, double t,
                                            double *rgrad_out, double *x_out, size_t len);

/** Termination reason of \ref rgmin_rtr_tcg_solve. ABI minor 56. */
typedef enum rgmin_tcg_stop_t {
    /** Negative curvature. The step lies on the trust boundary. */
    RGMIN_TCG_NEGATIVE_CURVATURE = 0,
    /** The step was cut on the trust sphere. */
    RGMIN_TCG_BOUNDARY = 1,
    /** The residual met the inner stopping rule. */
    RGMIN_TCG_RESIDUAL = 2,
    /** The iteration budget ran out. */
    RGMIN_TCG_MAX_ITER = 3,
    /** The projected gradient is zero. */
    RGMIN_TCG_ZERO_GRADIENT = 4
} rgmin_tcg_stop_t;

/** Result of \ref rgmin_rtr_tcg_solve. ABI minor 56. */
typedef struct rgmin_rtr_tcg_result_t {
    double model_decrease;
    /** Step length in the selected manifold metric; Euclidean for null. */
    double eta_norm;
    int32_t stop;
    size_t iterations;
} rgmin_rtr_tcg_result_t;

/** Steihaug-Toint truncated CG on \a manifold's tangent space at \a x.
 *
 *  \a grad is the Euclidean gradient and \a hvp the Euclidean Hessian
 *  action at \a x. A non-null \a manifold builds the model in its own
 *  metric: the gradient is the Riemannian gradient of \a grad, the Hessian
 *  is the Riemannian gradient of the action (the Gauss-Newton part, with no
 *  Weingarten term), and the inner products, the trust ball of radius
 *  \a radius, and \c eta_norm are measured in that metric. This holds for
 *  the affine-invariant and log-Euclidean SPD factors as well as Stiefel and
 *  the rigid quotient, and \c eta_norm is the value to give
 *  \ref rgmin_rtr_radius_update. A null manifold is Euclidean.
 *
 *  A Hessian action that is not finite, or an \a hvp that fails, ends the
 *  iteration at once. The call then returns RGMIN_INTERNAL_ERROR and leaves
 *  \a eta_out and \a out untouched. \a eta_out may alias \a x or \a grad;
 *  \a out must not overlap any vector buffer. ABI minor 56. */
rgmin_status_t rgmin_rtr_tcg_solve(const rgmin_manifold_handle_t *manifold, rgmin_hvp_fn hvp,
                                   void *user, const double *x, const double *grad, double radius,
                                   double theta, double kappa, size_t maxiter, double *eta_out,
                                   size_t len, rgmin_rtr_tcg_result_t *out);

/** Absil-Baker-Gallivan trust-region radius update. ABI minor 56.
 *  Accepts when actual/predicted is above 1/10. Shrinks by 1/4 below
 *  1/4. Doubles above 3/4 when the step lies on the boundary, never
 *  past \a radius_max. A \c *radius above \a radius_max is clamped to
 *  \a radius_max before the update and the call still succeeds, so the
 *  radius it leaves never exceeds the maximum. \a accepted_out may be
 *  null. */
rgmin_status_t rgmin_rtr_radius_update(double *radius, double radius_max, double actual_decrease,
                                       double model_decrease, double eta_norm,
                                       int32_t *accepted_out);

/** Lowest Hessian eigenpair on \a manifold's tangent space at \a x.
 *  A null manifold is Euclidean. The built-in solvers (Lanczos,
 *  Rayleigh-Ritz, Jacobi-Davidson, LOBPCG and the dimer) project the seed,
 *  every operator and preconditioner action, and the returned mode.
 *  PRIMME, libkrylov and SLEPc cannot honor a projector, so they are refused
 *  with RGMIN_INVALID_PARAMETER on a non-null \a manifold, before any
 *  backend is called and whether or not it is linked. A null \a manifold
 *  reaches them as it does \ref rgmin_lowest_eigenpair_with_options. A
 *  manifold that leaves no tangent direction also returns
 *  RGMIN_INVALID_PARAMETER. \a mode_out may alias \a x or \a seed. \a out
 *  must not overlap tensor storage. Neither is written on failure.
 *  ABI minor 56. */
rgmin_status_t rgmin_lowest_eigenpair_on_manifold(
    const rgmin_manifold_handle_t *manifold, rgmin_hvp_fn hvp, void *user,
    const DLManagedTensorVersioned *x, const DLManagedTensorVersioned *seed,
    DLManagedTensorVersioned *mode_out, const rgmin_eigen_params_t *params,
    const rgmin_eigen_options_t *options, rgmin_lowest_mode_t *out);

/** \ref rgmin_lowest_eigenpairs_ex on \a manifold's tangent space at \a x.
 *  A null manifold matches that entry. \a modes_out and \a values_out may
 *  each alias \a x or \a seed, but must not overlap each other or
 *  \a pairs_out. ABI minor 56. */
rgmin_status_t rgmin_lowest_eigenpairs_projected(
    const rgmin_manifold_handle_t *manifold, rgmin_hvp_fn hvp, void *user,
    rgmin_precond_fn precond, void *precond_user, const DLManagedTensorVersioned *x,
    const DLManagedTensorVersioned *seed, DLManagedTensorVersioned *modes_out,
    DLManagedTensorVersioned *values_out, const rgmin_eigen_params_t *params,
    const rgmin_eigen_options_t *options, rgmin_eigenpair_ex_t *pairs_out, size_t k);

/** Absolute floor for a dense Hessian curvature product.
 *  \c rgmin_bfgs_hessian_update compares \c vecops::dot of
 *  \a gradient_change and \a step, and the absolute value of
 *  \c vecops::dot of \a step and \a hessian times \a step, with this
 *  value. \c rgmin_sr1_hessian_update compares the absolute value of
 *  the product \c d . s that \c sr1_hessian_update forms with this
 *  value. A product at most this value is
 *  \ref RGMIN_HESSIAN_CURVATURE_REFUSED. ABI minor 77. */
#define RGMIN_HESSIAN_CURVATURE_FLOOR 1e-12

/** Relative factor on the SR1 denominator.
 *  \c rgmin_sr1_hessian_update refuses the pair when the absolute
 *  value of \c d . s is below this factor times \c vecops::nrm2 of
 *  \c d times \c vecops::nrm2 of \a step. \c d is \a gradient_change
 *  minus \a hessian times \a step. The product \c d . s is the one
 *  \c sr1_hessian_update forms. ABI minor 77. */
#define RGMIN_SR1_DENOMINATOR_SKIP 1e-8

/** Dense BFGS update of a symmetric Hessian (Nocedal and Wright 6.19).
 *  \a hessian is row-major \a n by \a n and is updated in place.
 *  \a step and \a gradient_change each have length \a n. A symmetric
 *  finite input gives a bit-symmetric output.
 *  Returns \c RGMIN_SUCCESS when a stored bit changes. Returns
 *  \c RGMIN_HESSIAN_CURVATURE_REFUSED, leaves the buffer unchanged,
 *  and sets \c rgmin_last_error, when the product of
 *  \a gradient_change and \a step is at most
 *  \ref RGMIN_HESSIAN_CURVATURE_FLOOR, or when the absolute value of
 *  \a step transpose times \a hessian times \a step is at most that
 *  floor. The first product is tested first, and the error names
 *  that product when both are at most the floor. A negative product
 *  of \a gradient_change and \a step is that refusal. A negative
 *  \a step transpose times \a hessian times \a step whose absolute
 *  value is above the floor is applied. Both products are
 *  \c vecops::dot, the same product \c bfgs_hessian_update uses.
 *  The entry and \c bfgs_hessian_update share that one formula.
 *  Returns \c RGMIN_HESSIAN_UPDATE_SKIPPED, and leaves the buffer
 *  unchanged, when the formula writes the same bits.
 *  \c rgmin_last_error is not set on that skip. Before ABI minor 77
 *  the floor refusal returned \c RGMIN_HESSIAN_UPDATE_SKIPPED. Code 8
 *  keeps that name and the same-bits no-op. Callers that treated
 *  code 8 as the floor refusal now read
 *  \c RGMIN_HESSIAN_CURVATURE_REFUSED.
 *  Returns \c RGMIN_INVALID_PARAMETER when \a n is not positive or a
 *  pointer is NULL. \c rgmin_last_error names that refusal. An \a n
 *  whose matrix does not fit returns \c RGMIN_INTERNAL_ERROR, and
 *  \c rgmin_last_error names that failure.
 *  ABI minor 73. The floor status and \ref RGMIN_HESSIAN_CURVATURE_FLOOR
 *  are ABI minor 77. */
rgmin_status_t rgmin_bfgs_hessian_update(int64_t n, double *hessian, const double *step,
                                         const double *gradient_change);

/** Dense SR1 update of a Hessian (Nocedal and Wright 6.24).
 *  \a hessian is row-major \a n by \a n and is updated in place.
 *  \a step and \a gradient_change each have length \a n.
 *  With \a d equal to \a gradient_change minus \a hessian times
 *  \a step, the update adds the outer product of \a d with itself
 *  divided by the product of \a d and \a step.
 *  Returns \c RGMIN_SUCCESS when a stored bit changes. Returns
 *  \c RGMIN_HESSIAN_CURVATURE_REFUSED, leaves the buffer unchanged,
 *  and sets \c rgmin_last_error, when the absolute value of that
 *  product is at most \ref RGMIN_HESSIAN_CURVATURE_FLOOR, or when
 *  that absolute value is below \ref RGMIN_SR1_DENOMINATOR_SKIP
 *  times the Euclidean length of \a d times the Euclidean length of
 *  \a step. The absolute comparison is tested first, and the error
 *  names the product against the floor it hit. The lengths are
 *  \c vecops::nrm2, the ones \c sr1_hessian_update uses, and the
 *  product is the one that function forms. The entry calls
 *  \c sr1_hessian_update, so there is one copy of the formula.
 *  Returns \c RGMIN_HESSIAN_UPDATE_SKIPPED, and leaves the buffer
 *  unchanged, when \a step or \a gradient_change is not finite, when
 *  the product is not finite, or when the correction writes the same
 *  bits. \c rgmin_last_error is not set on that skip. Before ABI
 *  minor 77 the floor refusals returned
 *  \c RGMIN_HESSIAN_UPDATE_SKIPPED.
 *  Returns \c RGMIN_INVALID_PARAMETER when \a n is not positive or a
 *  pointer is NULL. \c rgmin_last_error names that refusal. An \a n
 *  whose matrix does not fit returns \c RGMIN_INTERNAL_ERROR, and
 *  \c rgmin_last_error names that failure.
 *  ABI minor 75. The floor status and the two floor constants are
 *  ABI minor 77. */
rgmin_status_t rgmin_sr1_hessian_update(int64_t n, double *hessian, const double *step,
                                        const double *gradient_change);
/** @} */

#ifdef __cplusplus
}
#endif

#endif /* RGMIN_H */
