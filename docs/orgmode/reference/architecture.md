# Architecture

## Architecture

`rgmin` has an hourglass interface, the design in [Stefanus Du Toit's "Hourglass Interfaces for C++ APIs" (CppCon 2014)](https://github.com/CppCon/CppCon2014/tree/master/Presentations/Hourglass%20Interfaces%20for%20C%2B%2B%20APIs). The core of [metatensor](https://docs.metatensor.org/latest/devdoc/architecture.html) has the same layout: Rust behind a C interface, with a header-only C++ wrapper on top. The wide top is the code that calls the solvers, the wide bottom is the Rust code that implements them, and the narrow middle, the *waist*, is one small C application binary interface (ABI) between them. The waist is the only way from C and C++ to the solvers. No solver is written a second time above it. Rust hosts such as rgsaddle use the crate directly and never cross the waist.

### Layer diagram

<figure>
<img src="../../figures/architecture/hourglass.png" />
<figcaption>C and C++ headers at the top, the C ABI in the middle, and the Rust modules it calls at the bottom.</figcaption>
</figure>

The top row is the public headers under `include/` and the `#include` edges between them. `include/rgmin.h` declares the functions of the waist and `src/ffi.rs` defines the same ones. The bottom box lists the modules `src/ffi.rs` takes types and functions from. Every vector that crosses the waist is a DLPack `DLManagedTensorVersioned` from the **dlpk** crate, so a later device path keeps the same functions.

`docs/figures/architecture/draw_hourglass.py` draws the figure from the headers and `src/` with Graphviz `dot`. It stops if the header and the Rust source name different functions. Redraw the figure after changing a header or the C ABI:

``` bash
python3 docs/figures/architecture/draw_hourglass.py
```

### Objects

`Lbfgs`  
Persistent pair history, two-loop recursion, eOn cap by default. `LbfgsStep::Wolfe` opts into the line search. Hopping chains hold this type (anneal `WarmLbfgs` is a handle).

`Sqnm`  
Points and gradients of the last moves. One call is one step on the planes the host gives. It stays outside `Method` and `Solver`, with no C entry.

`Solver`  
Method-agnostic session. One `step` is one outer iteration. The C type `rgmin_solver_t` is a pointer to this.

`StopReason`  
Typed stop on `Report`, beside `Status`. `converged()` is the `gtol` stop, including a last step that meets it. `MaxIter` is a spent budget and stays `Ok` unless `Control::with_error_on_unmet` is set, in which case the error is `Error::StopUnmet` and carries the report. A zero iteration budget is that same unmet stop. `LineSearchFailed` is a budget spent without accepting a step. An L-BFGS run that never moves reports it from `minimize_method`, `Solver::run`, `Solver::run_gauged`, `rgmin_minimize` and Python `minimize` alike. The C++ one-shots throw `rgmin::StopUnmetError` and Python `minimize` raises `rgmin.StopUnmetError`. Each is a runtime error that carries the report of the stop, as `report()` and `.report`. `StopReason::Iterating` is a step still in progress and has no C code of its own. A session step that has not stopped reports `RGMIN_STOP_BUDGET`. A finished one-shot never reports it, and the C one-shots return `RGMIN_INTERNAL_ERROR` if one did.

`backward_error_floor`  
`n * eps * (1 + |V| + sum |x_i|)` with `eps` equal to `f64::EPSILON`. `with_backward_polish` takes a shifted Newton or RFO step from a supplied Hessian or Hessian-vector product. The point is accepted only when the Newton decrement, every coordinate step, and the gradient norm sit under that scale. A short step that misses the gradient test is not converged. An unmet polish is `StopReason::PolishUnmet`. The C names are `rgmin_backward_error_floor`, `rgmin_solver_set_error_on_unmet`, `rgmin_solver_set_backward_polish`, and the `*_opts` one-shots, which include `rgmin_minimize_eindir_opts`. `xts.h` aliases `RGMIN_UNMET_STOP`, `RGMIN_STOP_LINE_SEARCH`, `RGMIN_STOP_POLISH_UNMET`, `RGMIN_STOP_MACHINE_PRECISION`, and `RGMIN_STOP_LINE_SEARCH_ROUNDING`. `RGMIN_UNMET_STOP` is status 6. `RGMIN_STOP_LINE_SEARCH` is 4, `RGMIN_STOP_POLISH_UNMET` is 5, `RGMIN_STOP_ENERGY_TOLERANCE` is 6, `RGMIN_STOP_EVAL_BUDGET` is 7, `RGMIN_STOP_MACHINE_PRECISION` is 8, and `RGMIN_STOP_LINE_SEARCH_ROUNDING` is 9.

`minimize_method`  
Cold-start dispatch for every `Method`.

`LineSearch::Wolfe`  
Nocedal-Wright 3.5 / 3.6. The default line search of a session's line-searched methods, BFGS among them. The default L-BFGS step does not search a line.

`Oracle`  
Closure adapter that implements `DifferentiableObjective` for a fused `(f, g)` function.

`ecnoise`  
Moré-Wild difference table for the noise in an energy or in one projection of the gradient, plus the 2012 forward and gradient steps (Algorithm 5.1, separate from the noise table). One uniform projection has variance `tr(Σ) / n`. `Control::noise_floor` stops at `c * sqrt(n_free) * eps_g` with `Status::NoiseFloor`, after the `gtol` test. The same stop fires when a line search finds no trial whose decrease clears `c * eps_f`, and when a Newton-CG trust region trial is refused while its model predicts at most `c * eps_f`.

`rgmin_solver_create` / `rgmin_solver_step` / `rgmin_solver_free`  
The session half of the waist. Callbacks are arguments of each step, not stored on the handle. `include/rgmin.h` sets `abi_major` 1, `abi_minor` 87 and `layout_revision` 8. Minor 49 adds `StopReason` on the report, the opt-in unmet-stop error, and the backward-error polish. A zero iteration budget follows the same unmet-stop policy. Minor 50 adds the energy and evaluation stops. Minor 51 adds `rgmin_minimize_rlbfgs` and `rgmin_rlbfgs_default`. Minor 52 adds `RGMIN_GROMACS_STEEP`, `RGMIN_STOP_MACHINE_PRECISION`, `rgmin_solver_set_gromacs_steep`, and `rgmin_gromacs_steep_max_constraint_shrinks`. Minor 53 adds `rgmin_minimize_eindir_opts`, the eindir one-shot with the same two flags. `rgmin_control_t` is unchanged. Minor 54 adds `RGMIN_GROMACS_CG` and `rgmin_solver_set_gromacs_cg`. Minor 55 adds `require_convergence` on `rgmin_control_t`, `converged` on `rgmin_report_t`, `RGMIN_NOT_CONVERGED`, `rgmin_solver_set_require_convergence`, `rgmin_control_init`, and a `_sized` form of each entry that reads a `rgmin_control_t`. The plain exported entries read and write the layout revision 5 structs. Minor 56 adds `rgmin_manifold_rigid_quotient`, `rgmin_rtr_tcg_solve`, `rgmin_rtr_radius_update`, `rgmin_lowest_eigenpair_on_manifold` and `rgmin_lowest_eigenpairs_projected`. Minor 57 adds `RGMIN_STOP_LINE_SEARCH_ROUNDING`. `rgmin_control_t` is unchanged. Minor 64 covers this branch's stop-reporting and eindir callback-error fixes without a layout change. Minor 65 adds `RGMIN_RCG`, `rgmin_rcg_options_t`, `rgmin_rcg_options_default` and `rgmin_minimize_rcg`. The new struct leaves every existing struct as it was, so the layout revision stays 6. Minor 66 adds `rgmin_vec_precond_fn`, `rgmin_minimize_hvp_precond` and `rgmin_minimize_hvp_precond_sized`. No struct changes, so the layout revision stays 6. Minor 67 adds `RGMIN_GROMACS_LBFGS` and `rgmin_solver_set_gromacs_lbfgs`. `rgmin_control_t` is unchanged. Minor 68 adds `noise_eps_f` on `rgmin_control_t` and `RGMIN_CONTROL_REVISION6_SIZE`; the struct grows, so the layout revision becomes 7. Minor 69 adds `rgmin_solver_set_fixed_h0` and `rgmin_solver_set_ase_linesearch`. Minor 72 adds `rgmin_solver_set_highs_time_limit` and `rgmin_solver_highs_timeouts`. No struct changes, so the layout revision stays 7. Minor 73 adds `rgmin_bfgs_hessian_update`, the dense BFGS Hessian update of Nocedal and Wright equation 6.19, and `RGMIN_HESSIAN_UPDATE_SKIPPED` (8, the `rgmin_status_t` value after `RGMIN_NOT_CONVERGED`). The matrix is row-major and updated in place. A symmetric finite input gives a bit-symmetric output. The products are `vecops::dot`. A stored bit that changes returns `RGMIN_SUCCESS`. From minor 77 the product of the step and the gradient change at most `RGMIN_HESSIAN_CURVATURE_FLOOR`, or the absolute value of the step transpose times the Hessian times the step at most that floor, returns `RGMIN_HESSIAN_CURVATURE_REFUSED` and leaves the buffer unchanged. Code 8 remains the formula that stores the same bits. No struct changes, so the layout revision stays 7. Minor 74 adds `rgmin_solver_set_cg_probe`, the Sheppard, Terrell and Henkelman secant step for unconstrained nonlinear CG. The step length is slope/curvature. Curvature that is not positive and finite uses a positive finite per-atom cap as the coefficient of the unit direction, then the Euclidean cap, then `istep` times the Euclidean length of the direction, and the direction norm when that length is not positive and finite. No struct changes, so the layout revision stays 7. Minor 75 adds `rgmin_sr1_hessian_update`, the dense SR1 Hessian update of Nocedal and Wright equation 6.24. The matrix is row-major and updated in place. With `d = y - B s` a stored bit that changes returns `RGMIN_SUCCESS`. The lengths are `vecops::nrm2` and the product is the one `sr1_hessian_update` forms. From minor 77 the absolute floor `RGMIN_HESSIAN_CURVATURE_FLOOR` and the relative factor `RGMIN_SR1_DENOMINATOR_SKIP` return `RGMIN_HESSIAN_CURVATURE_REFUSED`. Code 8 remains a step, gradient change, or denominator that is not finite, and a correction that stores the same bits. The entry calls `sr1_hessian_update`. No struct changes, so the layout revision stays 7. Minor 76 adds `rgmin_lbfgs_bb2_inverse_scale` and `rgmin_lbfgs_exclude_nonpositive_block`. The scale is `(s·y)/(y·y)` when that quotient is finite and positive, and the caller's fallback otherwise. The block helper zeros one `s` and `y` span whose index-order dot is finite and not positive. Both products are `vecops::dot_ordered`. No struct changes, so the layout revision stays 7. Minor 77 adds `RGMIN_HESSIAN_CURVATURE_REFUSED` (9, after `RGMIN_HESSIAN_UPDATE_SKIPPED`), `RGMIN_HESSIAN_CURVATURE_FLOOR`, and `RGMIN_SR1_DENOMINATOR_SKIP`. A curvature-floor refusal from the dense BFGS or SR1 update returns the new status, leaves the buffer unchanged, and `rgmin_last_error` names the product. Code 8 stays the same-bits no-op. SR1 returns 8 without setting `rgmin_last_error` when the update is non-finite. Before this minor the floor refusal returned code 8. No struct changes, so the layout revision stays 7. Minor 78 adds `rgmin_solver_set_exp_mu_floor`. With the floor on, the next exponential energy-scale estimate that is finite and below 1 becomes 1. The default is off. No struct changes, so the layout revision stays 7. Minor 80 adds `rgmin_solver_set_cell_block`. No struct changes, so the layout revision stays 7. Minor 81 adds optional `observer` and `observer_user` on `rgmin_control_t`, `RGMIN_STOP_OBSERVER`, and `RGMIN_CONTROL_REVISION7_SIZE`. The struct grows, so the layout revision becomes 8. Minor 82 adds `rgmin_solver_set_fire_config`. It refuses an `n_min` above `PTRDIFF_MAX` and an `alpha` outside \[0, 1), and it keeps the two-step overshoot cap. No struct changes, so the layout revision stays 8. Minor 83 adds `RGMIN_MDMIN`. The time step is `istep`, the per-atom cap is the session atom cap, and a positive `maxmove` also caps the Euclidean step. No struct changes, so the layout revision stays 8. Minor 84 adds `rgmin_ccd_layout` and `rgmin_ccd_point`. They share the standard coordinates used by the Laplace integral. The layout revision stays 8. Minor 85 adds `rgmin_solver_unresolved_curvature`, the doubt that a Newton or dogleg session has about its minimum. No struct changes. Minor 86 adds `rgmin_legendre_rule`. For an integral over one coordinate on `[-1, 1]`, the caller chooses interior nodes or a rule that includes the two boundaries. The two-node rule with both boundaries gives coordinates `(-1, 1)` and weights `(1, 1)`. Both rules call `gauss-jacobi-quad` through the Rust quadrature module. Minor 87 adds `rgmin_solver_set_precon_lattice` and `rgmin_precon_hessian`. The lattice vectors stand beside `rgmin_precon_t`, so no struct changes and the layout revision stays 8. `rgmin_abi_compatible` checks the major version and the layout revision only.

`CentralComposite`  
Each point has one coordinate per independent direction. For two directions and the default radius 2, index 0 gives `(0, 0)`. Indices 1 to 4 give `(2, 0)`, `(-2, 0)`, `(0, 2)` and `(0, -2)`. With corners enabled, indices 5 to 8 give all four sign choices of `(sqrt(2), sqrt(2))`, starting with both negative. The first coordinate changes sign at every corner. A caller maps a point `z` to `mode + scale * z` and chooses the weights. A scale with three rows and two columns maps the same nine points into three model parameters with one linear constraint.

`DistanceConstraints`  
Holonomic atom-pair distances for a session. SHAKE, LINCS and SETTLE return each trial to the set. The C type `rgmin_constraints_t` is a pointer to this.

`ManifoldKind`  
Embedded geometry. Euclidean is the identity. Every kind implements `project` / `retract` / `transport`, for example Sphere, SO(3), Stiefel `St(n,1)`, SE(3), Spd and a product. lists the kinds.

`rgmin_minimize`  
First-order / quasi-Newton C entry. CPU f64 tensors only; other devices return `RGMIN_UNSUPPORTED_DEVICE`.

`rgmin_minimize_hess`  
Newton / RFO C entry. Caller supplies a dense row-major Hessian. This entry calls a separate Newton/RFO solver rather than an L-BFGS option.

`Solver::set_precon` / `rgmin_solver_set_precon`  
Exp, Lindh, the bonded metric, or `select_precon`. ABI minor 32. `rgmin_solver_set_precon_lattice` is the entry for a periodic cell of any shape. ABI minor 87.

`Lindh::hessian`, `Ff::hessian` / `rgmin_precon_hessian`  
The dense matrix behind the Lindh and the bonded metric, without a session. ABI minor 87.

`rgmin_solver_set_quickmin_variant`  
Quick-min options from C: `RGMIN_QUICKMIN_RGMIN`, `RGMIN_QUICKMIN_EON`, `RGMIN_QUICKMIN_PER_ATOM`. ABI minor 33. `rgmin_solver_precon_scale` is the energy scale `μ` as the last step shows it.

`select_precon`  
L-BFGS and CG: Exp at 100 atoms for bulk, surface, and a metal cluster (ASE `PreconLBFGS`). Lindh for a covalent molecule or cluster up to `N_LINDH`. Bonded metric when that caller has a force field and every element is covalent. FIRE auto is the identity.

| C kind | Rust | role |
|----|----|----|
| `RGMIN_PRECON_EXP` | `PreconSpec::Exp` | `H_0 = (μ P)^{-1}` for L-BFGS, metric for CG |
| `RGMIN_PRECON_LINDH` | `PreconSpec::Lindh` | model Hessian, same solve |
| `RGMIN_PRECON_FF` | `PreconSpec::Ff` | bonded metric, harmonic terms on the C struct |
| `RGMIN_PRECON_AUTO` | `select_precon` | the session method plus the how-to table |
| `RGMIN_PRECON_NONE` | `clear_precon` | drop the metric |

### What does not live here

- Simulated annealing, basin hopping, and catalogue logic stay in anneal.
- Objective algebra stays in eindir.
- Sketch-map style collective variables stay in landfold.
