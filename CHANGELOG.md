# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

<!-- towncrier release notes start -->

## [2.6.1] - 2027-01-02

### Changed

- `rgmin` uses `rgsafemath-core` 0.28.1, whose certified inverse sine and inverse cosine kernels stay within 0.501 units in the last place across the unit interval. `SaddleClimb` builds its rigid basis views without an expect call.


## [2.6.0] - 2027-01-01

### Added

- `try_block_lobpcg` solves block LOBPCG with a fallible product. `BlockResidualStop` selects the relative or the absolute residual. `BlockResidualStop::Absolute` accepts a zero tolerance. `BlockRitzProducts` reuses the mixed images or refreshes them. `BlockLobpcgOptions` carries both choices and the direction. A capped solve returns its conjugate direction. A solve that meets the residual returns none. Passing that direction into the next solve is optional. The old direction can raise the next residual.
- C and Fortran callers can use `rgmin_legendre_rule` to obtain the same ordered Gauss and Lobatto nodes and weights as Rust callers. ABI minor 86 keeps layout revision 8.
- `LowestMode` has the new fields `residual` and `converged`, which tell whether `lowest_mode` and `lowest_eigenpair` found an eigenpair or stopped at their limit.
- `minres_solve_with` and `minres_solve_precond_with` run MINRES under `MinresOptions`. A trust radius stops the solve where the iterates leave a ball in the original unknowns, and `MinresAcceptance::Recurrence` accepts an iterate without another operator product. An absolute tolerance can stand beside the relative one. `MinresRun` and `MinresFailure` hold the residual of every iterate. `minres_solve_bounded` and `minres_solve_precond` give the same results as before.
- `Lindh::hessian` and `Ff::hessian` return a dense model Hessian for the free atoms. The matrix omits `c_stab` and `mu`. Its entries have units of eV per square angstrom for Lindh and the units of the supplied curvatures for bonded terms. Call `rgmin_precon_hessian` in C, `Precon::hessian` in C++ or `rgmin.lindh_hessian` in Python.
- The geometry metrics take any periodic cell. Rust has `ExpParams::with_cell`, `LindhParams::with_cell`, `FfParams::with_cell` and `bonded_terms_in_cell`. C has `rgmin_solver_set_precon_lattice`, which takes three lattice vectors beside an unchanged `rgmin_precon_t`. A zero vector leaves its direction open. The C++ class `Precon` gains `lattice`, and with `ghosts` and `dihedrals` it can store frozen atoms and torsions. This addition bumps the ABI minor version to 87 and changes no struct.
- `ExpParams`, `LindhParams` and `FfParams` gain `with_rtol`, `with_warm_start` and `with_threads`, and `Solver` gains `set_threads` and `threads`. A geometry metric works on one thread unless it is given more or its caller runs inside of a Rayon pool, and a small one stays on one thread. `Exp::assemble_batch` and `Exp::solve_batch` share the threads among the images of a band. `Exp::solve_counted` and `Exp::solve_iterations` return the number of steps of a solve, `Exp::stored_nonzeros` and `Exp::csr_bytes` the size of the matrix, and `DescriptorPrecon::rebuild_radius` the length that `needs_rebuild` takes for a descriptor metric. `precon::dot` is the dot product of the solves.
- `root::bisect_predicate` finds the place where a yes/no question changes its answer. Midpoints are arithmetic or geometric, and the search goes to neighbouring floating-point numbers, to a tolerance, or through a number of halvings. Both sides of the change come back.
- `SaddleClimb` picks the modes that `prfo_restricted` climbs in a saddle search of a cluster. It never climbs a turn or a shift of all the atoms together, also with held atoms, and it keeps climbing the same mode when another one becomes the lowest. The tutorial "Saddle" shows a whole search.

### Changed

- The solvers use the elementary functions in `rgsafemath-core` for pair weights, rotations, curvature steps and residual norms. A host math library can round a last bit differently and change the iteration at which a stopping test passes.
- `BfgsModel::eigh` takes milliseconds in place of tens of milliseconds at 128 rows, and a reaction path that calls it at every step speeds up with it. It now reduces the matrix to tridiagonal form instead of rotating it. The error of an eigenvalue is a rounding of the largest one, so small eigenvalues of rows in different units keep fewer digits than before. `symmetric_eigh` still keeps those digits. `sym_eigh` and `symmetric_tridiagonalized` take the same reduction, which is faster than their old one and keeps the small eigenvalues of a smoothly graded matrix. The last digits of these three functions and of `Sqnm` change. They are the same on every processor.
- The Lindh metric includes the torsions unless `dihedrals` turns them off, also after `rgmin_precon_init`. An L-BFGS relaxation of 16 water molecules, of dodecane or of eicosane needs 22 % fewer force calls with them (geometric mean over 512 starts each). An angle or a torsion counts in that metric when the product of its weights is at least 3e-3. Every pair of bonds had an angle, however weak they were. Most of the weak terms of a metal are gone with it, and its relaxation needs the same number of force calls.
- The bonded metrics use linkcell 0.12 and minimage 0.6 for pair lists and lattice images. The descriptor and structure adapters use rgdesc-core 0.6 and readcon-core 0.29. Legendre rules use gauss-jacobi-quad 0.6.6.
- The exponential metric stores one sparse row per atom and shares its entries between the three Cartesian coordinates. Its default preconditioner uses an incomplete Cholesky factor with zero fill. The Lindh and bonded metrics store 3 by 3 blocks and use their diagonal blocks to precondition the solve.
- rgmin uses `rgsafemath-core` 0.27.1, which minimage 0.6 asks for. No result changed in the recorded trajectories of all methods, nor in matrix products, eigenvalues, the Gaussian-process minimizer and the Laplace integrals, down to the last bit on an x86-64 processor with AVX-512.
- Dogleg, Newton-CG and stopping tests share the Morse and Lennard-Jones pair derivatives from rgpot. The bulk fixtures use readcon for coordinates and minimage for periodic separations.
- Automatic SIMD selection and CPU-specific tests use the same compensated vector kernels. Each worker receives the choice made on the calling thread.

### Fixed

- The exponential metric measures a pair without a distance to its nearest image in the cell of `ExpParams::lengths`, `rgmin_exp_t` or `rgmin_precon_t`. It used to take the straight distance, so the bonds across a periodic boundary had almost no weight. A list with distances may contain multiple images of a pair, as in a small cell. Their weights add up, and an image that is listed in both directions counts once. Only the first entry of a pair used to count. The distance of an atom from its own image now counts for `r_nn`, as it does in ASE.
- Fortran callers can set the lattice and evaluate the model Hessian. Pass the three lattice vectors as the columns of a 3 by 3 array.
- The Lindh metric of a system with frozen atoms is the free block of the metric of all its atoms. Angles and torsions that hold a bond between two frozen atoms were missing.
- A session with HiGHS and neither a box, a trust radius nor an equality gave the quadratic program the raw Hessian. Where that has a negative curvature the run could stop moving far above the minimum. It now gets the same convex model as with a box: the model of the rational function optimization step, or the shifted Hessian.
- With HiGHS a step no longer becomes zero near a minimum. HiGHS drops every entry of at most `1e-4` from its answer to a problem with bounds alone, and still reports an optimum. So Newton, the rational function optimization step and the projections of `lbfgs_qp` could stop while there was still a force. HiGHS now gets the step in a unit that fits its size.
- `symmetric_eigh`, `jacobi_symmetric` and `jacobi_symmetric_fixed` no longer stop with `SweepLimit` on matrices whose repeated eigenvalues belong to rows of different sizes. The solvers inside the crate that use the same sweeps got NaN there, and a Newton or dogleg session could report a saddle point as converged.
- The Lindh and bonded metrics use the same certified exponential as the solver. The Lindh start matrix shares its bond assembly with the preconditioner. Each pair of transposed entries uses the same rounded value.
- The C preconditioner reads its torsion setting from the Rust Lindh model. Both include dihedrals by default.
- The Lindh metric with `dihedrals` counts every torsion. A chain `i j k l` was left out when the number of `i` was above that of `l`, so the matrix depended on the atom ordering.
- `lowest_mode` and `lowest_eigenpair` refuse a start vector that is not finite, or is zero for Lanczos, LOBPCG and the dimer, with `Error::EigenInput`. They returned the value 0 with a zero vector. The C interface returns `RGMIN_INVALID_PARAMETER`.
- When no bond reaches a free atom, the Lindh probe takes its length from the free sites and their periodic images. A geometry without a distinct neighbour keeps the unit length.
- The positive definite matrix manifold now uses the same certified exponential and logarithm for its spectral maps as the other manifolds.
- The one-shot `minimize_newton` no longer reports a saddle point as converged. It looks for an unstable direction first and leaves the point along it, as a Newton session does, and returns `Error::MinimumUnverified` when that check fails. A converged run takes one more Hessian. A Newton or dogleg run that left four saddles reported the next point as converged without a check. It now checks that point too: a minimum is converged, and a fifth saddle is `Error::MinimumUnverified`. The same check now covers a run with a zero budget, a backward-error polish after Newton or dogleg, a session with HiGHS constraints and the `etol` stop, which no longer ends a run where the Hessian has an unstable direction. A Newton or dogleg session on a sphere or another curved manifold could report a maximum as converged. The check now uses the curvature along the manifold, and a minimum on an active bound no longer counts as a saddle. The check asks the force on both sides of the point whether an unstable direction of the Hessian matches the force surface. A molecule whose Hessian comes from finite differences, or from another potential, therefore converges. When the force cannot decide, the run converges and `Report::unresolved_curvature` (C: `rgmin_solver_unresolved_curvature`) says so.
- Bonded metrics pass open directions to linkcell. Atoms separated by a short finite distance in an open system no longer have to fit in a nonsingular periodic box.
- In a periodic cell the Lindh metric counts every image that is close enough to bond, and so do the bends of the start matrix. Only the nearest image of a pair counted, so a small cell had another metric than its supercell.
- `periodic_product_spectrum` no longer prints its error estimates to the standard error stream.
- A minimization with the rational function optimization (RFO) step no longer runs along the turns of a free cluster until its steps are used up. Close to a minimum a turn can have a small negative curvature, and the step followed it to its limit. The step now takes the size of each curvature of the Hessian. Where the Hessian is positive definite it is the same step as before, and elsewhere it is shorter. This applies to a session, `minimize_newton`, constraints, HiGHS and `rfo_restricted` with order 0. `rfo_get_s` is as before.
- The saddle step `prfo_restricted` no longer runs along a second mode with a negative curvature and almost no force until the search has used up its steps. The modes that it does not climb go to a minimum, and they now take the size of their curvature. Where all of those curvatures are positive the step is as before.
- A straight angle has a bending stiffness in the Lindh metric, the bonded metric and the start matrix of `Solver::set_lindh_model`. It had none. Within 10 degrees of straight a second plane of bending fades in, and a straight angle bends in both. A torsion fades out between 20 and 10 degrees of a leg from the central bond. Its stiffness grew without limit as the leg turned onto the central bond.
- Newton and dogleg sessions no longer report convergence when their check for an unstable direction failed. They return the new `Error::MinimumUnverified`, and the C interface returns `RGMIN_INTERNAL_ERROR` with the reason in `rgmin_last_error`. Above 160 coordinates the check could overlook an unstable direction and report a saddle point as converged. It now finds that direction and leaves the point.


## [2.5.0] - 2026-12-30

### Added

- The Rust, C and Fortran interfaces return the centre, axial probes and optional corners of a central composite design one point at a time. The Laplace integral uses the same coordinates. ABI minor 84 keeps layout revision 8.


## [2.4.0] - 2026-12-30

### Added

- Added feedback-cycle log-determinant and inertia certificates (`feedback_logdet_majorant`, `feedback_logdet_gate`, `feedback_logdet_scaled`), signed block perturbation profiles (`signed_block_profile`), and outward Neumann inverse residual bounds (`inverse_residual_bound`) delegating outward arithmetic to `rgsafemath_core`.


## [2.3.4] - 2026-12-30

### Changed

- CON checkpoints preserve isotope masses in separate type blocks. Each atom keeps its coordinates and fixed axes. Mixing a missing mass with a known mass for the same element still fails before the writer opens the file.
- The central composite rule reuses all axial evaluations. For five dimensions
  it calls the target 42 times instead of 52 after evaluating the mode. The axial
  estimate and the full estimate keep their own weights and summation order.
- The constraint solver, the positive definite manifold and the descriptor metric pass matrices directly to rgsafemath. Each factorization avoids copying an entire square matrix.
- The minimizers, Gauss-Jacobi quadrature and optional rgdesc charts use the same rgsafemath release. The configuration reader uses rgconf 0.10, and the checkpoint reader uses readcon-core 0.27.4. Rust 1.91.1 builds the full set of features.


## [2.3.3] - 2026-12-29

### Changed

- Run the LJ38 and Pt7 trajectory probes without importing the test runner in each child. The checks compare the frames, energies and digests under the same NumPy, Python and Rayon settings.

### Fixed

- Check the CPU paths used by the ASE trajectory tests against NumPy's dispatch flags, including the structured runtime report in NumPy 2.6.
- Keep a Memcheck log per MPI rank. Match the indexed `writev` argument on the PMIx event thread in Ubuntu 26.04 so that the three-rank cell comparison runs to completion.


## [2.3.2] - 2026-12-29

### Fixed

- Check the source history against the 1 MiB limit without exemptions for generated documentation. The build verifies both large references against the tracked SHA-256 manifest.


## [2.3.1] - 2026-12-28

### Fixed

- Synced `python/rgmin/_core.pyi` with the `rgmin.minimize` callback `types.SimpleNamespace` signature and added a narrow Valgrind Memcheck suppression for OpenMPI 5 / PMIx `pmix_ptl_base_send_handler` `writev` padding bytes in the LAMMPS plugin CI suite.


## [2.3.0] - 2026-12-28

### Added

- A standalone Meson installation includes the C and C++ headers and `rgmin.pc`. The package records whether HiGHS is available. The installed C and C++ clients exercise the same ABI as a cargo-c installation.
- Added `rgmin.optimize.ODE12r`, `MDMin`, `PreconLBFGS` and `PreconFIRE`. `ODE12r` follows the ASE 3.29 class (`rtol` 0.01, extrapolate-3 step length, no per-atom cap). `MDMin` is a session method, `mdmin`, at ABI minor 83: the time step is `istep`, the per-atom cap is the session atom cap, and a positive `maxmove` also caps the Euclidean length of the step. `PreconLBFGS` and `PreconFIRE` follow ASE 3.29: `None` and `'ID'` leave the metric off, `'Exp'` installs the exponential metric on a Cartesian 3N layout, and `precon='auto'` keeps ASE's small-system rule. Any other preconditioner kind raises `ValueError`. A restart file written by any of the four replays in a new optimizer of the same class.
- Added a general per-iteration observer hook across the minimizers.

  - Rust: `IterationObserver` on one-shot and session methods, Newton and dogleg, Newton-CG and Newton-PCG, Riemannian L-BFGS, Riemannian trust region, and the eOn CG step. The view is a flat coordinate vector plus the value, a stationarity scalar, and the Euclidean length of the accepted step. An unset observer does not allocate and is not called. A stop uses `ObserverRequested`, which `require_convergence` does not turn into `NotConverged`. PSO does not form a gradient for the observer, so that scalar is not finite, and an observed swarm evaluates the objective as often as an unobserved one.
  - C ABI: `rgmin_control_t` carries optional `observer` and `observer_user` (ABI minor 81, layout revision 8), `RGMIN_STOP_OBSERVER` and `XTS_STOP_OBSERVER`. One-shot, Hessian, Hessian-vector, eindir, SCG and Riemannian L-BFGS entries call it. `rgmin_solver_create` does not.
  - Python: `rgmin.minimize(..., callback=...)` receives `x`, `fun`, `nit`, `grad_norm` and `step_length`. `StopIteration` stops with `Stop.OBSERVER`, which `require_convergence=True` does not raise on.
- C++ callers can use `rgmin::TensorHandle` to release a borrowed DLPack descriptor on return or exception. Both block eigensolvers share the same shape checks and descriptor ownership.
- Constrained BAOAB and RATTLE integrate on any embedded manifold.

  Positions move by the geodesic when every mass is the same positive number, by one RATTLE step when a curved chart has unequal or frozen masses, or by the straight RATTLE step on a flat constraint. Momenta are projected in the mass metric.
  An affine hyperplane reproduces the flat inverse-mass step, including specular planar walls.
  The sphere and a product of circles are covered by the same call.
- Fortran 2008 modules `rgmin` and `rgmin_ffi` bind the C ABI, and `rgmin_capnp` binds `rgmin_control_from_capnp` for a library built with `capi` and `conf`.
  Copies of one session handle share one owner, and the first finalizer frees it.
  An empty L-BFGS handle returns `RGMIN_INVALID_PARAMETER` from `push` and `count`.
  `create` and `adopt` on one stale copy attach a new owner.
  Other copies stay dead.
  The modules follow C ABI minor 83 and layout revision 8.
  `set_observer` installs a Fortran observer on `rgmin_control_t`.
  `rgmin_solver_set_cell_block`, `rgmin_solver_set_fire_config` and `RGMIN_MDMIN` are bound.
- Meson consumers can read `rgmin_has_highs` from the subproject to check for the box and trust-region setters before compiling their own code.
- The LAMMPS plugin `min_style rgmin` relaxes the box with `fix box/relax` and other fixes that add global degrees of freedom.
  The box coordinates join the atom coordinates in the rgmin vector, with the fix forces as their negative gradient.
  The per-atom cap `dmax` bounds the atoms and the fix's `vmax` bounds each box coordinate, as in `min_style cg`.
  Methods `lbfgs`, `sd` and `bb` support it; `fire` and `fire2` refuse it, as LAMMPS damped dynamics styles do, and so does `min_modify trust`.
- `FireConfig::with_dt_min` sets the smallest time step of a FIRE session in `Solver::set_fire_config`. A caller that shortens the current step can then keep the floor of its opening step. Without it the floor stays as before: `0.02 * dt` on the Guenole 2020 preset, unchanged on the default preset.
- `Solver::set_cell_block(at, maxmove)` reads `[at, dim)` as cell coordinates, such as the box degrees of freedom of a variable-cell relaxation.
  The per-atom cap groups only the atoms in triples and bounds each cell coordinate by `maxmove`.
  `StopNorm::MaxAtom` counts each cell coordinate on its own.
  C callers use `rgmin_solver_set_cell_block` at ABI minor 80, and `xts.h` spells it `xts_solver_set_cell_block`.
- `Solver::set_fire_metric_kick` makes FIRE 2.0 kick and mix along the geometry metric image `P^{-1} F`. It is off by default, so the kick stays the raw force. A session that is not FIRE 2.0 returns `Error::NeedFire2`.
- `min_style rgmin` now maps LAMMPS FIRE keyword overrides (`delaystep`, `dtgrow`, `dtshrink`, `alpha0`, `alphashrink`, `tmax`) onto rgmin through the C ABI `rgmin_solver_set_fire_config` instead of rejecting all FIRE parameter edits, while `min_modify tmin`, `halfstepback`, `initialdelay`, `vdfmax`, and non-`eulerimplicit` `integrator` values fail with one-keyword errors that name the unsupported setting.
  From ABI minor 82, `rgmin_solver_set_fire_config` refuses an `n_min` above `PTRDIFF_MAX`, where a negative `int` converted to `size_t` lands.
  `alpha0` may be zero. LAMMPS stores that value with no range check, and the mix multiplies by alpha, so a zero start does not grow.

### Changed

- A FIRE session that has stepped keeps its Guenole 2020 time-step floor when `Solver::set_fire_config` or `rgmin_solver_set_fire_config` restates the preset with a shorter `dt`: the same delay, factors and `alpha`, and the cap of ten times the opening step. rgsaddle makes this call when a dimer search retreats. Every other config still sets the floor to `0.02 * dt`.
- Dogleg reuses the Hessian when it shrinks the trust radius at an unchanged
  Cartesian point. Moving even one coordinate by a single bit or clearing the
  evaluation cache forces a fresh Hessian. Call `forget_evaluation` when the
  objective changes at fixed coordinates.
- The crate depends on eindir-core 0.8, from 0.8.1, with the `capi` feature. Objectives written against eindir-core 0.6 do not implement this crate's traits, so a program that implements them takes eindir-core 0.8 as well, and an `eindir_objective_t` from that revision (objective layout 1) is refused by `rgmin_minimize_eindir` before a callback runs. The eindir family string remains `eindir.objective`. eindir-core 0.8.1 reports ABI minor 2 and objective layout 3. librgmin keeps re-exporting that C ABI, which now also includes `eindir_objective_descriptor`, `eindir_objective_descriptor_compatible`, and the six `eindir_try_objective_` symbols. rgpot-core 3.8.0 still depends on eindir-core 0.6 and exports those same C names, so one binary cannot link it with this crate.
- The documentation build generates the API inventory and full manual from source and verifies their SHA-256 hashes. A clean checkout can check both without writing files.
- `Exp` stores the Packwood et al. (2016) isotropic preconditioner `P = A ⊗ I_3` once as an `N × N` scalar CSR graph instead of a `3×` scalar-expanded `3N × 3N` CSR, cutting stored nonzeros by `3×` (`stored_nonzeros`, `csr_bytes`) and matrix-vector bandwidth by roughly `3×`.
  Preconditioner PCG solves now precondition `Exp` with zero-fill incomplete Cholesky (`ExpPcKind::BlockIc0`, default; `ExpPcKind::Jacobi` opt-in) on 1,024-atom diagonal blocks and `Lindh`/`Ff` with exact `3 × 3` symmetric per-atom blocks, reuse workspace buffers with Rayleigh-projected warm starts (`with_warm_start`), stop at a configurable tolerance relative to the force norm (`DEFAULT_PRECON_RTOL = 1e-8`, `with_rtol`), and reduce dot products (`precon::dot`) without heap allocations.
  `ExpParams`, `LindhParams`, `FfParams` (`with_threads`), `Solver` (`set_threads`, `threads`), and the batch helpers `Exp::assemble_batch` and `Exp::solve_batch` thread preconditioner assembly and PCG deterministically while keeping `threads = 1` serial by default.
- `Solver::set_fire_config` and `rgmin_solver_set_fire_config` now reject a non-finite or non-positive `dt` or `dt_max`, a `dt` above `dt_max`, an `f_inc` that is not finite and greater than 1, an `f_dec` or `f_alpha` outside (0, 1), and an `alpha` outside [0, 1). Zero `alpha` is accepted. The pyo3 session binding raises `ValueError` for the same inputs.
- `min_style rgmin` with `method fire` now applies LAMMPS's `delaystep` (default 20, mapped to `n_min`) and `alpha0` (default 0.25, mapped to `alpha`) alongside `dtgrow`, `dtshrink`, `alphashrink`, and `tmax`, replacing the previous `FireConfig::default()` values (`n_min` 5 and `alpha` 0.1).
  Iteration counts for FIRE 1.0 runs under `min_style rgmin` change as a result.
- `rgmin.ase.LBFGS` follows the ASE constructor. `memory` defaults to 100, `alpha` must be positive and finite, and `eon_cap=False` selects ASE length control with `H0 = I / alpha`. A cell filter keeps strong Wolfe search. `rgmin.ase.FIRE` and `rgmin.ase.FIRE2` take ASE's time-step arguments, and a positive `maxstep` is a Euclidean cap. `rgmin.ase.BFGS` scales the objective by `1/alpha`. `Solver` exposes the session controls those classes use and refuses a `push_pair` argument that is not a C-contiguous float64 array.
- `rgmin.ase` follows the ASE 3.29 optimizer contract for evaluation-log restart and the `FIRE` and `FIRE2` constructor keywords. `LBFGS` keeps rgmin's capped eOn step by default and offers ASE length control with `eon_cap=False`. `Newton`, `RFO`, and `Dogleg` require an explicit Hessian instead of synthesizing one with finite differences.
  ABI minor 82 adds `rgmin_solver_set_fire_config`. The Python `Solver` binds it with `set_fixed_h0`, `push_pair`, `forget`, and the step-cap and FIRE setters, and each claims the session as `step` does.
  `tests/python/test_ase_upstream.py` runs ASE's optimizer tests over every `rgmin.ase` class.

### Fixed

- A capped L-BFGS step that clears its pairs after an eOn proposal that is too long or uphill now steps along the installed geometry inverse `P^{-1} F`. The scalar curvature is used only when no inverse is installed or its solve fails.
- A negative or infinite `Solver::set_maxmove`, `rgmin_solver_set_maxmove` and Python `Solver.set_maxmove` now turn off a per-atom cap that was set earlier, as well as the default one. Before, a cap set with `set_atom_maxmove` or at construction stayed in force. The stored eOn or scaled L-BFGS length returns to 0.2.
- Generated documentation links use the published site from `pyproject.toml`, and the public API inventory matches the current sources.
- Kept first-order method overlay state out of the solver step stack frame, preventing undefined inactive enum storage from reaching optimized conditional loads under Valgrind.
- Meson replaces the Rust static library only when its bytes change. An unchanged Cargo build leaves consumers up to date.
- The 3×3 SPD block inverse in the geometry preconditioner now floors the leading 2×2 minor at eps*s^2 and the determinant at eps*s^3, where s is the largest absolute entry of the block, instead of an absolute threshold. Exact scale invariance of acceptance decisions and preconditioned actions holds for power-of-two scales, and exactly singular minors are still rejected.

  `tests/precon_scaling.rs` now defines its near-zero pair-distance floor from machine epsilon (`sqrt(f64::EPSILON)`) with an explicit rationale comment, replacing a bare literal tolerance.
- `Solver::set_fire_config` and `rgmin_solver_set_fire_config` set the Guenole 2020 time-step floor to `0.02 * dt` when they change the start step, including the published schedule. The floor had stayed at the value taken when the preset was selected. A `dt_max` supplied with the config is kept, and the default preset's floor is unchanged.
- `rgmin.ase.BFGSLineSearch` and `rgmin.ase.LBFGSLineSearch` accept the legacy `step(forces)` argument and ignore it, as the other `rgmin.ase` classes and ASE do.
- `rgmin.ase.FIRE2` floors the session time step at `0.02 * dt`, ASE's `dtmin` for that `dt`. The floor was set from the session's start step before `dt` was applied.


## [2.2.2] - 2026-12-26

### Fixed

- Production code in `src/` now returns typed errors or explicit fallbacks in place of `.unwrap()` and `.expect()`. Policy, docs export, adoption metrics, and `meson_cargo_build.py` delegate to shared workflows, and `version.yml` drops a duplicate `concurrency` block.


## [2.2.1] - 2026-12-24

### Changed

- GPMin, the Laplace bridge, the holonomic projector and the descriptor metric take their Cholesky factor from rgsafemath-core 0.12. GPMin adds no jitter, the Laplace bridge keeps its jitter ladder, and the multivariate Student density takes its log-gamma from the same library. A Laplace bridge whose inverse Hessian overflows returns `SingularHessian`.
- `student_t_quantile` keeps its arguments and its two checks. The critical value is the certified Student quantile at half the tail probability. On 24 pairs, degrees of freedom 1, 2, 3, 5, 30 and 1000 and tails 0.5, 0.05, 1e-3 and 1e-8, the relative error against the 50-digit reference is at most 1e-14.

### Fixed

- The SPD manifold accepts a pivot that is positive and finite. A well-conditioned 2 by 2 matrix scaled by 1e-20 was refused by an absolute pivot floor of 1e-18; its solution now has a relative error of at most 1e-12. The retraction still tries the shifts 0, then 1e-14, times four, for 40 attempts.
- `rgmin::aaa` and `Barycentric::poles` no longer refuse valid samples with "the pole iteration did not converge". The pole search asked for a smaller denominator than its own rounding allows, which failed in about one of a thousand searches; it now settles a pole within the rounding of that sum.
- `rgmin::aaa` with cleanup ends its growth where the rounding of the samples decides the weights. The growth used to pass its best fit and run on to the support cap, and the cleaned result could miss a residual of 1e-12 for `cos(50 x)` when the samples changed in their last bit. The result is now as good as the samples allow and has the same bits on every host. `cos(50 x)` takes a hundredth and `cos(100 x)` a twentieth of the time.
- `tridiagonal_eig` and the solvers built on it return the same bits on every host. Their rotations take the length of a pair from the `libm` crate and no longer from the math library of the host.


## [2.2.0] - 2026-12-24

### Added

- `Error::StepCrossesBox` says that FIRE, FIRE 2.0 or quick-min refused a trial outside the wide box of an unbounded objective. The C functions return `RGMIN_INTERNAL_ERROR` with the same text.
- `Solver::set_rigid_rotation_axis` and `RigidWorkspace::set_kept_rotation` name one axis whose rotation stays a rigid motion when a periodic cell has dropped the coordinate rotations. A wire along the diagonal of its cell has such an axis.
- `jacobi_symmetric_fixed` solves the leading block of a fixed-size symmetric matrix on the stack with the rotations of `jacobi_symmetric`.
- `rigid_rotation` and `rigid_quaternion` return the proper rotation that places one cloud of points on another, with or without masses (Horn 1987). `rotation_about_origin` subtracts no centre, for mass-weighted coordinates. When several rotations fit equally well, they take the one closest to the identity. `quaternion_from_spectrum` makes the same choice from the spectrum of a Horn matrix, with the tolerance below which the caller counts two eigenvalues as equal, so that a derivative of the quaternion can use the same one. `SuperpositionError` names what is wrong with the input.
- `root::brent` finds a bracketed root by inverse quadratic interpolation with a forced bisection. A value that is not finite and a search that reaches its limit are errors, the latter with the last bracket.
- `tridiagonal_eig_in_place` returns every eigenpair of a symmetric tridiagonal matrix in slices of the caller and allocates nothing. A loop that solves one small matrix per iteration keeps its storage between the solves.

### Changed

- The README comes from README.org. The documentation build checks the copy used by Cargo and the release task refreshes the dependency versions.
- The manual uses Snapper's WebAssembly sentence splitter when readers choose one sentence per line.
- `gauss_legendre` takes its rule from the `gauss-jacobi-quad` crate. Up to 200 points every node and every weight is the double nearest to the exact value. Nodes were off by up to 4.5 units in the last place and weights by up to 9.3e-13 of their value. A rule below 64 points takes 1 to 13 microseconds longer, and one with 200 points a third of the time. More than `i32::MAX` points give the new `QuadratureError::TooManyNodes`.

### Fixed

- A Barzilai-Borwein direction keeps every positive finite spectral length. A curvature of 1e13 used to be shortened to the floor 1e-12. A pair that measures no positive curvature still uses the fixed step.
- A cleared per-atom cap is no cap. `set_atom_maxmove` with a non-positive value used to write the default eOn length back into an L-BFGS session, so the step stayed capped. The default remains only when the setter was never called. The options of a Python or C++ `SolverConfig` keep their rule: on the default L-BFGS step a non-positive `maxstep` restores 0.2, and a negative `maxmove` takes the cap off. FIRE, FIRE 2.0 and quick-min refuse a trial that leaves the wide box an unbounded objective uses, with `Error::StepCrossesBox`, and leave the last accepted point in place. A tighter objective box still clips, and a coordinate box set on the session still clips.
- A linear or nearly linear molecule loses its rigid motions and nothing else. The three coordinate rotations share one lever, and a pivot below 1e-10 of the leading column was dropped, so the small rotation about the axis of a slightly bent chain stayed in the gradient. With two atoms of a straight chain pinned, the rotation about the chain is only rounding; it was counted as a motion, and the projection removed part of the force on the free atoms. When the atoms lie within 1e-3 of the lever from a line, the rotation about that line is now built by itself and kept when it exceeds the rounding of the coordinates. Any other molecule without pinned atoms keeps the bits of its projection.
- A nonzero byte from `Solver::set_frozen` keeps that coordinate at the bits the step started from. The force on it can be nonzero, and a Newton, RFO, dogleg or Newton-CG step no longer follows a negative curvature there. The convergence report scores the free coordinates only. A particle swarm evaluates only points with the frozen value, and a product with weights other than one keeps it too.
- A step that would keep a non-finite value or gradient returns `Error::Oracle` (`oracle: non-finite value or gradient`) and leaves the last finite point in place. A line search, FIRE's halving and the default L-BFGS force retry still try a shorter step first, and a Barzilai-Borwein step is refused without an error when a shorter one inside the step cap has a finite answer. `Accept::Step`, `Accept::Energy` and `Accept::Nonmonotone` refuse such a trial as they did, without `Error::Oracle`.
- The Rust installation commands in the README, manual and first example follow the crate version and minimum Rust version. The Python tutorial starts both calculations at the same point and checks the result of the first step.
- The box and moving-plane examples run as complete programs against the released crate.
- The manual links each page to its Org source. The changelog links to the release notes and the performance page to the script that reads the benchmark tables.
- The rigid motions that leave pinned atoms in place are exact to rounding. The small eigenproblem behind them stopped after 48 rotations, converged or not, so up to 1e-7 of the rotation about two pinned atoms stayed in the gradient, and in rare geometries all of it.
- The stabilized quasi-Newton length is described beside the rule it follows. Schaefer, Ghasemi, Roy and Goedecker multiply the unmeasured length by 1.1 when the cosine of the angle between the gradient and the preconditioned gradient is above 0.2, and by 0.85 otherwise. `Sqnm` uses the length from the reference program of the COMPASS paper: 1.05 while successive gradients agree and the step was not capped, 0.99 when they agree after a cap, and 0.85 otherwise.
- `align_rigid` places an almost straight chain without an arbitrary turn about its line. A chain of four atoms 1e-8 off a line that was only shifted came back up to 2.6e-8 away from its reference, because the rounding of the squared coordinates decided that turn. It comes back within 3e-15 now. When several rotations fit equally well, the one closest to the identity is taken.
- `rfo_get_s`, `rfo_restricted` and `prfo_restricted` return the step where an eigenvalue of the augmented matrix is above the largest number. The step was NaN there since 2.1.0.


## [2.1.0] - 2026-12-23

### Added

- `small_eigen` solves a small symmetric eigenproblem and the trust step `(B + λ I) s = -g`. Cyclic Jacobi returns eigenvalues in ascending order with eigenvectors and bounds on the residual and the loss of orthogonality. A symmetric tridiagonal matrix returns its eigenvalues and, on request, the first components or every eigenvector. The trust step includes the hard case and both signs of the null-space component.

### Changed

- `BfgsModel::eigh` returns its eigenvalues in ascending order. The rotations stop when each coupling is small against its own two diagonal entries, not against the largest entry of the matrix, so a small eigenvalue keeps its digits.

### Fixed

- The capped L-BFGS step, the L-BFGS step under a trust radius, the SR trust step and the Newton-CG step remove only the rigid motions that are symmetries of the session. With frozen coordinates, periodic axes, broken axes, the mass metric or mass-weighted coordinates they removed all three translations and all three rotations in unit mass. A slab with frozen atoms moved, although its frozen coordinates had no force, and a run could report convergence there; a cell could not turn its atoms, and a molecule in a field could not move along the field. A free molecule in unit mass keeps its steps bit for bit.


## [2.0.0] - 2026-12-23

### Added

- Stabilized quasi-Newton steps after Schaefer, Ghasemi, Roy, and Goedecker (J. Chem. Phys. 142, 034112, 2015): `Sqnm` measures the Hessian from the last moves and bounds each curvature with its residue. `Sqnm::step_constrained` steps on planes that turn with the iterate and returns the direction that changes a constraint at the lowest energy, as double-ended saddle searches need (Sommer-Jörgensen and Goedecker, J. Chem. Phys. 160, 064110, 2024).
- `StationaryPoint` records a point from a session report: value, gradient with its Euclidean norm and largest component, stop, evaluations, and the solver with its settings (`Solver::stationary_point`). The caller adds the lowest mode and the certified number of negative eigenvalues it computed there. Building the record does not evaluate the objective.
- `bb1_length(s, y)` is the Barzilai-Borwein length `(s · s) / (s · y)` of a move and the change of the gradient along it, or `None` where the pair measures no positive curvature.

### Changed

- **Breaking:** The `descriptor` feature uses `rgdesc-core` 0.4. Its types are part of `PreconSpec::Descriptor`, `PreconSpec::DescriptorBand`, `Solver::set_descriptor` and `DescriptorManifold`, so a caller moves to `rgdesc-core` 0.4 together with rgmin. A `CellSpec` whose diagonal has a negative edge finds all its neighbours. `librgmin` built with `descriptor` no longer exports the `minimage_` names; they were never part of `include/rgmin.h`.
- **Breaking:** `MwRigid` carries its masses and is no longer a unit struct, so it is not `Copy`. `MwRigid::new` is unit mass and agrees with `RigidQuotient`. `MwRigid::with_masses` projects in the chart `q_i = sqrt(m_i) x_i`, where a translation is `sqrt(m_i) d` and a rotation is `w × q_i`. `MwRigid::periodic` removes only the three translations. `Manifold::required_dim` refuses a vector whose atom count is not the length of the table. `RigidWorkspace::project`, `project_at_anchor`, `project_hessian` and `project_hessian_at_anchor` return `Result`: a table of another length is `Error::MassCount` and leaves the vector or the matrix unchanged.
- **Breaking:** `Solver::set_masses` returns `Result` and refuses a table that is not one mass per atom with `Error::MassCount`. The stored table then stays as it was. An empty table still clears to unit mass. A product of `MwRigid` factors accepts one molecule reused on every factor of that atom count, or the masses of every factor in order. Set the manifold first: a step returns `Error::MassCount` while the stored table does not fit the manifold. `rgmin_solver_set_masses` returns `rgmin_status_t`: `RGMIN_SUCCESS`, or `RGMIN_INVALID_PARAMETER` for a null session or a refused table. This is ABI minor 79. No struct changes, so the layout revision stays 7. `rgmin::Solver::set_masses` in `rgmin/optimize.hpp` returns that status.
- The `conf` feature accepts `rgconf` 0.6, 0.7 and 0.8. The schemas it reads (`common`, `convergence` and `optimizer`) have the same fields in all three, so a host that builds with any of them keeps a single copy.
- The `readcon` feature uses `readcon-core` 0.27.3, and `read_checkpoint` also reads CON 4 files. `write_checkpoint` keeps writing CON 3.1 with the same bytes as before, so a host with an older reader still opens the file. `readcon-core` builds zlib-ng from source, which needs CMake and a C compiler outside Windows. `librgmin` built with `readcon` no longer exports the `rkr_` names; they were never part of `include/rgmin.h`.
- `cargo cinstall` installs the shared library as `librgmin.so.2`, because cargo-c names it after the major version of the crate. The C ABI major stays 1 (`RGMIN_ABI_VERSION_MAJOR`) and the minor is 79, so a program linked with `librgmin.so.1` only has to be linked again.
- rgmin uses `rgsafemath-core` 0.11. The compensated sums and products keep their bits. `ln(1 + x)` inside `log_sum_exp` is rounded more exactly, so the importance-sampling and bridge estimates of `laplace_quad` can change in the last digits: by at most `1.8e-15` in the logarithm over 40 integrals.

### Fixed

- On a manifold that is not flat, the Barzilai-Borwein pair is the transported displacement and the transported gradient difference at the accepted point. A flat manifold keeps the ambient difference.
- Stored L-BFGS pairs on a manifold that is not flat are transported to the present point before a direction is built and before a new pair is stored. A flat manifold does not transport them. The sphere and Stiefel line-search path transports with the manifold of the session.
- `Conjugacy::beta`, `Conjugacy::beta_metric` and `minimize_rcg` compare a product only with products of the same unit. An absolute floor near the machine epsilon set the coefficient to zero for gradients below about 1.5e-8, so a conjugate-gradient run that close to a minimum went on as steepest descent: with Fletcher-Reeves a quadratic of condition 1000 took 17205 evaluations at coordinates of 1e-9, against 43 at coordinates of 1. A curvature `y · d` or a slope `g · d` within the rounding of its own terms still restarts.
- `Method::Bb` takes the spectral length of every move that measures a positive curvature. A pair with `s · y` below 1e-12 fell back to the fixed step `istep`, so a run went on in fixed steps once its moves were that short.
- `write_checkpoint` takes a cell with zero lattice vectors, as a slab, a wire or a molecule has it: the box length is zero, the angles at it are 90 degrees, and `read_checkpoint` reads the file. A cell with a NaN or an infinity is refused before the file is touched. Both used to give a file with NaN angles that `read_checkpoint` refused.

### Security

- The lock files take `serde_json` 1.0.157, which fixes RUSTSEC-2026-0649, RUSTSEC-2026-0650 and RUSTSEC-2026-0659, and `serde` 1.0.230 in place of the withdrawn 1.0.229. `deny.toml` states the dependency policy, and a weekly workflow compares both lock files with the advisory database.


## [1.8.0] - 2026-12-23

### Added

- `BunchKaufman` has `log_abs_det`, `solve_in_place` for several right-hand sides and `inverse`.
- `banded::BandedSymmetric` returns the log-determinant and the inertia of a symmetric matrix that is banded and positive definite except for a small block and a dense border. A Cholesky factorization inside the envelope removes the positive definite rows, and `BunchKaufman` factors the rest.
- `certificate::log_det_change` bounds the change of a log-determinant under a symmetric perturbation and certifies that the inertia stays. `block_inverse_bounds` and `partitioned_inverse_bounds` supply the norms of the inverse it needs.
- `chord::chord_newton` solves `F(x) = 0` with one factored Jacobian for several steps. A problem offers its Jacobians in levels, from a carried or coarse one to the exact one, and the solve moves up a level when the present one stops contracting. `ChordOptions` holds the tolerance, the residual floor of a noisy evaluator and an optional secant refresh.
- `continuation::continue_natural` follows a solution branch over given parameter values. It halves the step after a failed corrector and loosens the corrector before the last value. `StepControl::Contraction` chooses the step from the contraction of the corrector.


## [1.7.0] - 2026-12-22

### Changed

- Upgrade `rgsafemath-core` to `0.10.1` and delegate `vecops::nrm2_scaled` to `rgsafemath_core::blue_norm2`, adding runtime-detected x86_64 FMA scalar EFT helpers (`two_prod_fma3`, `dot_ordered_fma`, `dot3_fma`, `dot_iter_fma`, `dot_short_fma`, `diff_sq_short_fma`) gated on the `simd` feature, `RGMIN_SIMD`, and `force_simd_path("scalar")`, plus compensated reductions and numerical hardening across `minres`, `rcg`, `inverse_laplace`, `laplace_quad`, and hyperbolic/unitary manifolds.
- The portable bodies of `vecops::dot`, `sum` and `nrm2_diff` are separate functions, compiled once each. rustc 1.100.1 crashes in its SLP vectorizer on a release build when the body of `nrm2_diff` is expanded in every scalar arm of the dispatch. The results keep the same bits.

### Fixed

- Allow the `simd`-gated x86_64 FMA scalar EFT helpers in `isa-allow.toml` so static ISA audit accepts VEX-encoded FMA instructions guarded by `is_x86_feature_detected!("fma")`.
- Preserve the tangent-space invariant in `rcg::feasible_tangent` when Dykstra projection does not converge on a curved manifold.

## [1.6.2] - 2026-12-20

### Fixed

- The golden frames of the Lennard-Jones and Pt7 runs in the Python test suite follow the compensated solver reductions of 1.6.0, so the wheel builds pass their tests.

## [1.6.1] - 2026-12-20

### Fixed

- The golden digests of the Lennard-Jones, Pt7 and quadratic L-BFGS runs in the Python test suite follow the compensated solver reductions of 1.6.0, so the wheel builds pass their tests again.


## [1.6.0] - 2026-12-20

### Added

- `LbfgsPairs::push_positive` stores a pair whose compensated curvature product is finite and positive, including a product below the relative gate of `push`. The stored `rho` is still `1 / (s · y)`, and `direction` runs the same two-loop.
- `manifold::horizontal_basis_cols` is public. It returns the orthonormal basis of the horizontal tangent space that `DescriptorManifold` and the descriptor preconditioner use: the unfrozen coordinates when any coordinate is frozen, otherwise the coordinates with rigid translations (periodic cells) or rigid translations and rotations (isolated systems) projected out. Callers that assemble a pullback metric from their own Jacobian share this one construction.

### Changed

- Inner products, norms and accumulated sums in the solvers are compensated with the error-free transforms of `rgsafemath-core`. `vecops::dot`, `sum`, `nrm2` and `dot_ordered` keep a second word of rounding errors, and `vecops::Dot2`, `Acc`, `gemv` and `gemm` carry the same arithmetic to matrix products and scalar loops, so regrouping a reduction moves its result by at most one rounding of the final word. Values can differ from earlier releases in the last bits, and iteration counts of ill-conditioned runs can shift. The eOn conjugate-gradient port and the AAA fit keep plain sums: the first is pinned to eOn's evaluation counts, and the Jacobi stop of the second is the rounding bound of a plain inner product.
- `DescriptorManifold` and `DescriptorPrecon` take the free-cell OAS sample count from `rgdesc_core::oas_sample_count` through `PullbackMetric`. The horizontal pullback does not count Jacobian rows itself. The `descriptor` feature now requires `rgdesc-core` 0.3.0.
- `DescriptorPrecon` takes its unit-trace pullback metric from `rgdesc_core::PullbackMetric` instead of assembling the Gram matrix and the OAS coefficient itself. The preconditioner and `DescriptorManifold` now share one assembly.

### Fixed

- `DescriptorManifold` no longer offers its truncated geodesic step and first-order connection transport as `Manifold::exp` and `Manifold::parallel_transport_along`. Riemannian L-BFGS preferred that pair over the isometric transport, so stored curvature pairs changed metric length between iterations and a capped step could move several times the cap. The two maps remain available as `geodesic_step` and `connection_transport`; the driver now steps through `retract` and carries pairs through the isometric `transport`.
- `QuickMinOptions::eon` keeps the plain sums of the eOn quick-min step. The compensated kernels stay on the FIRE-style session. A force sitting on a stopping threshold was moving that pinned step by one iteration.


## [1.5.0] - 2026-12-19

### Added

- `PreconSpec::DescriptorBand` preconditions a chain of images with the descriptor pullback metric. Each image gets the same horizontal unit-trace OAS metric as `PreconSpec::Descriptor`, assembled at that image, and the band metric is their block diagonal. The rebuild radius is the smallest over the images. `precon::descriptor::assemble_images` exposes the assembly.


## [1.4.0] - 2026-12-18

### Added

- `DescriptorManifold` now carries the Levi-Civita geometry of the rgdesc 0.2.0
  pullback metric: an exact geodesic exponential map, a curvature-adaptive
  geodesic retraction (`with_geodesic_retraction`), parallel transport, and the
  Christoffel contraction, plus normal, sectional, Ricci and scalar curvature
  reports. `with_unit_trace` selects the unit-trace OAS-shrunk metric, and
  `with_frozen_atoms` / `with_frozen_coordinates` restrict it to the free
  coordinates. The `descriptor` feature now requires rgdesc-core 0.2.0.

### Fixed

- The Armijo search in `minimize_rlbfgs` now opens at t = 1.
  This is a user-visible change against v1.3.0.
  The opt-in `maxmove` cap still limits the first trial.
  A moved trial that does not lower the value is rejected.


## [1.3.0] - 2026-12-17

### Added

- `ExpParams::floor_mu` and `Solver::set_exp_mu_floor` replace a finite exponential energy-scale estimate below 1 with 1, matching ASE 3.29.0 `Exp.estimate_mu`.
  The default stays off, so a positive estimate below 1 is kept, and a caller-supplied scale is not replaced.
  `rgmin_solver_set_exp_mu_floor` exposes the same floor at ABI minor 78, with no struct change.
- `Solver::set_fire_mix_pre_kick` opts a FIRE 2.0 session into reading the mix norm from the velocity before the Euler kick.
  The default stays off, so a session that never calls it keeps its previous steps.

### Changed

- - `DescriptorManifold` (`DescriptorManifold::oas`) and `DescriptorPrecon` now default to parameter-free Oracle Approximating Shrinkage (OAS) regularization with unit-trace horizontal metric normalization, exact horizontal/rigid embedding, compensated `dot2` Gram assembly, and a bit-exact single-entry coordinate cache.
  - `Solver` installs descriptor preconditioners with metric-whitened Oren-Luenberger scaling (`gamma_k = (s_k^T y_k) / (y_k^T P^{-1} y_k)`), physical nearest-neighbor rebuild thresholds, and descent-direction Rayleigh-quotient initial scale estimation.
  - `Rlbfgs` evaluates `StopNorm::MaxAtom` on the horizontal projected Euclidean force and uses safeguarded quadratic backtracking within the Armijo search.

### Fixed

- - RLBFGS ends the line search when a trial step leaves the point unchanged. With quadratic backtracking, alpha could shrink below the resolution of the coordinates; Armijo then accepted the unchanged point and the solver reported `MaxIter` instead of `LineSearchFailed`.
- - `DescriptorPrecon` derives its default rebuild radius from the median minimum-image nearest-neighbor distance. The maximum over atoms grew with any departed fragment and ignored periodic images.


## [1.2.3] - 2026-12-17

### Added

- Feature `conf` bridges rgconf v0.4.0 Cap'n Proto patches.

### Fixed

- `rgsafemath-core` 0.6.0 comes from crates.io.
  The source revision pin is gone.
  `Neumaier`, `Sum2`, and `dot2` keep the same call sites.

## [1.2.2] - 2026-12-17

### Fixed

- The diagonal initial-Hessian check builds the dense product form with the Python standard library.
  The two-loop direction is unchanged, and the check no longer needs NumPy.


## [1.2.1] - 2026-12-17

### Fixed

- The lowest-eigenpairs tutorial scales the vector before the floating cast, so the Hessian-vector product keeps a floating dtype.

## [1.2.0] - 2026-12-16

### Added

- The `descriptor` feature adds `DescriptorManifold` and `DescriptorPrecon`.
  They build a scale-normalized pullback metric from an `rgdesc` descriptor, `J^T J + lambda I`, and assemble that Gram matrix with compensated `dot2`.

### Changed

- Rigid centres accumulate with `Sum2`, GP model energy with `Neumaier`, and the trust, RTR, and Hessian-vector boundary roots use the Citardauq formula.
  PSIS tail weights use `exp_m1` and `ln_1p`.
- The minimum supported Rust version is now 1.89, matching `rgsafemath-core` 0.2.0.

### Fixed

- Below the cliff, the sheet map puts the point on the hypot graph.
  The graph keeps the spatial tail and sets time to `hypot(1, ||s||)`.
  Past the cliff, a point inside the sheet guard stays bit for bit
  unchanged.
  The guard keeps a strictly timelike point when `|q - 1| / time^2` is at
  most `8 * n * eps`, including a one-ulp gap.
  On the collapsed graph and outside that guard, time moves up one ulp
  when its squares fit.
  The same rule applies on one axis and on a shared norm.
  A component whose own square overflows still uses the hypot graph when
  that graph is strictly timelike.
  The origin is returned when the rebuilt graph time's square overflows.
  The origin is returned when a collapsed vector's component squares do
  not fit.
  A finite step whose exponential image is not finite returns the origin.
  The sheet map returns the origin for an infinite spatial coordinate and
  no NaN.
  An infinite spatial step from the origin returns the origin when the
  image time is not finite.
  Every other same-length infinite tangent stays NaN.
  An infinite base coordinate with an infinite tangent returns NaN.
  An equal pair on the cone is lifted onto the sheet.
  A point whose squares fit keeps its spatial tail unless the spatial
  norm's next square overflows, and then the tail moves down by the
  smallest scale step that lowers the norm.
  A zero step on `[1e10, 1.3407807929942596e154]` returns
  `[1.3407807929942596e154, 1.3407807929942594e154]`.
  One downward ulp of scale can leave a seven-component norm unchanged.
  The smallest later step that lowers the norm passes the guard.
  A spacelike input is lifted onto the sheet.
  A lower-sheet input below the cliff is time-reflected.
  Past the cliff, a finite negative time whose square fits moves to
  `next_up` of the spatial norm when that candidate passes the guard.
  At s = 2^26 on a length-2 axis, every such time lands on
  `[next_up(s), s]`.
  Positive gaps of 1 through 8 ulps on that axis are kept unchanged.
  `retract([67108864.0000000447034836, 67108864], 0)` returns its input.
  On that axis, nudging of positive gaps starts at 9 ulps.
  A positive gap of 9 ulps lands on `[next_up(s), s]`.
  A length-3 tail with the same norm keeps 12 positive ulps and nudges
  the 13th to `next_up` of the norm.
  The tangent length cancels the two largest squares, and the public norm
  uses that length.
  A NaN coordinate in a same-length base point or tangent stays NaN.
  A length mismatch is checked first.
- The Wolfe zoom in `Lbfgs::minimize` and `Lbfgs::minimize_box` now
  takes the midpoint when the far bracket value is out of scale with
  the near end. The reusable line search already uses this test. When
  the unscaled cubic discriminant overflows, the zoom uses the scaled
  cubic, and keeps that minimizer only inside the central eighty
  percent of the bracket.


## [1.1.2] - 2026-12-08

### Changed

- Removed `myst-parser` from the Org-mode Sphinx documentation build and updated GitHub Actions artifact pins.


## [1.1.1] - 2026-12-06

### Changed

- `rgmin::laplace_quad`: replaced bare numeric literals with `f64::EPSILON`-derived
  finite-difference steps (`ε^{1/3}`, `ε^{1/4}`), golden-section iteration bounds,
  and Cholesky jitter scales; derived the 1D Split-Laplace core radius from the
  target refinement tolerance `c = √(-2 ln tol)` and added adaptive Gauss–Legendre
  order doubling (`gl_initial_order` up to `gl_max_order`) plus configurable
  `bridge_agreement_sigmas` on `LaplaceQuadOptions`; named and cited all
  Zhang–Stephens (2009), Vehtari et al. (2024), Neal (2003), and Rue et al. (2009)
  algorithm constants.

## [1.1.0] - 2026-12-06

### Added

- `rgmin::laplace_quad`: general `d`-dimensional Laplace-anchored numerical
  integration combining three self-diagnosing tiers with zero external linear
  algebra dependencies:
  - Tier 1: 1D Split-Laplace core (`±6σ` Gauss–Legendre via
    `rgmin::quadrature::gauss_legendre` with optional `breakpoints_1d` seams)
    plus arctan far tails, and `d ≥ 2` Rue (2009) INLA Central Composite Design
    (CCD) / axial quadrature in standardized eigen-coordinates.
  - Tier 2: multivariate Student-`t_ν` Pareto-Smoothed Importance Sampling
    (PSIS-Laplace) exposing Zhang & Stephens (2009) / Vehtari et al. (2024)
    Generalized Pareto upper-tail shape `k̂`, smoothed log weights, and Kish
    effective sample size (`ESS`).
  - Tier 3: affine-invariant random-direction Neal (2003) Algorithm 4 doubling
    slice MCMC with exact ray-box clipping paired with Meng & Wong (1996)
    optimal bridge sampling centered on the empirical posterior covariance
    (Gronau et al. 2020), Frühwirth–Schnatter (2004) relative RMSE, and
    per-coordinate posterior mean, standard deviation, skewness, and excess
    kurtosis.
  - Entry points `integrate_laplace_nd`, `integrate_laplace_nd_at_mode`,
    `integrate_laplace_1d`, and reusable primitives `fit_gpd_zhang_stephens`,
    `psis_smooth_log_weights`, `bridge_sampling_log_z`, and
    `log_mv_student_t_density`.
- Runnable benchmark example `examples/tutorial_laplace_quad.rs` covering 1D
  skewed Gamma, 1D boundary-truncated half-Gaussian, 2D curved Rosenbrock
  banana, and 3D correlated Gaussian densities.
- Diátaxis tutorial (`docs/source/tutorials/laplace-quad.rst`) and explanation
  (`docs/source/explanation/laplace-quad.rst`) pages with benchmark diagnostic
  figure `docs/source/_static/laplace-quad-tiers.png`.

## [1.0.0] - 2026-12-04

### Fixed

- SCG now stops on a rejected trial that meets two tests.
  The gradient must be below the stationarity test.
  That test compares `||g||^2` with `f64::EPSILON`.
  The rise must sit within eight machine epsilons of the current value.
  The bound is relative to the larger magnitude.
  Without this stop, each rejection raises the damping.
  The next trial is then a different nearby point.
  The loop keeps rejecting stationary in-window trials.
  The search wanders across many nearby points.
  An accepted step happens to stop the run.
  Without the new arm the jitter -2 test reports 19 steps instead of 1.
  The C entry point `rgmin_minimize_scg` takes the same path.


## [0.10.0] - 2026-12-03

### Added

- Opt-in quadratic, backtrack, and forcezero line searches following the
  LAMMPS `min_modify line` styles. The Rust path is
  `rgmin::nlcg::lammps_line`. Default solvers do not call it.
- `LbfgsPairs::push_damped` stores Powell's damped gradient change, and
  `LbfgsPairs::push_damped_initial` does so with `B s = s / inverse_hessian`.
  `secant::POWELL_CURVATURE_FRACTION` is 0.2. `Lbfgs::minimize` does not
  call either method, so a default relaxation is unchanged.

### Changed

- C: a dense BFGS or SR1 curvature-floor refusal now returns
  `RGMIN_HESSIAN_CURVATURE_REFUSED` (9) and leaves the buffer unchanged.
  Earlier releases reported that floor refusal as
  `RGMIN_HESSIAN_UPDATE_SKIPPED` (8). `rgmin_last_error` names the
  product. BFGS compares `vecops::dot` of the gradient change and the
  step, then the absolute value of `vecops::dot` of the step and the
  Hessian times the step, with `RGMIN_HESSIAN_CURVATURE_FLOOR`. SR1
  compares the absolute value of the `d . s` product
  `sr1_hessian_update` forms with that floor, then with
  `RGMIN_SR1_DENOMINATOR_SKIP` times `vecops::nrm2` of `d` times
  `vecops::nrm2` of the step. `RGMIN_HESSIAN_UPDATE_SKIPPED` stays 8 and
  means the formula stored the same bits. For SR1 it also means the
  step, the gradient change, or the denominator is not finite. The skip
  does not set `rgmin_last_error`. Callers that treated code 8 as that
  refusal now read the new status. The BFGS and SR1 entries still share
  one formula each with the Rust update. ABI minor 77. No struct
  changes, so the layout revision stays 7.

### Fixed

- The Rust `bfgs_hessian_update` again returns nothing, as in 0.9.0.
  It still leaves the matrix unchanged when the curvature check refuses
  the pair. `bfgs_hessian_update_checked` returns whether any stored
  bit changed, so a refused pair or a formula that writes the same
  bits returns false.


## [0.9.1] - 2026-11-29

### Added

- C: `rgmin_bfgs_hessian_update` applies the dense BFGS Hessian update
  (Nocedal and Wright, equation 6.19) in place to a row-major `n` by
  `n` matrix. A symmetric finite input gives a bit-symmetric output. It returns
  `RGMIN_SUCCESS` (0) when a stored bit changes,
  `RGMIN_HESSIAN_UPDATE_SKIPPED` (8, the `rgmin_status_t` value after
  `RGMIN_NOT_CONVERGED`) when the product of the gradient change and the
  step is at most `1e-12` (a negative product included), or the absolute
  value of `s` transpose `H` `s` is at most `1e-12`, or the formula
  writes the same bits (the buffer is unchanged). A negative `s`
  transpose `H` `s` whose absolute value is above `1e-12` is applied.
  It returns `RGMIN_INVALID_PARAMETER` (1) when `n` is not positive or a
  pointer is null, and `rgmin_last_error` names that refusal. The
  curvature product is `vecops::dot`. The entry calls
  `bfgs_hessian_update`. `xts.h` aliases the entry and the skip status.
  ABI minor 73. No struct changes, so the layout revision stays 7.
- C: `rgmin_sr1_hessian_update` applies the dense SR1 Hessian update
  (Nocedal and Wright, equation 6.24) in place to a row-major `n` by
  `n` matrix. With `d = y - B s` it adds the outer product of `d` with
  itself divided by `d . s`. It returns `RGMIN_SUCCESS` (0) when a
  stored bit changes, and `RGMIN_HESSIAN_UPDATE_SKIPPED` (8) when the
  absolute value of `d . s` is at most `1e-12`, or that absolute value
  is below `1e-8 |d| |s|`, or the step or the gradient change is not
  finite, or `d . s` is not finite, or the correction writes the same
  bits (the buffer is unchanged). It returns `RGMIN_INVALID_PARAMETER`
  (1) when `n` is not positive or a pointer is null, and
  `rgmin_last_error` names that refusal. An `n` whose matrix does not
  fit returns `RGMIN_INTERNAL_ERROR`. The lengths are `vecops::nrm2`
  and the product is the one `sr1_hessian_update` forms. The entry
  calls `sr1_hessian_update`. `xts.h` aliases the entry. ABI minor 75.
  No struct changes, so the layout revision stays 7.
- L-BFGS hosts can take the Barzilai-Borwein BB2 inverse-Hessian scale
  and drop one curvature span. `lbfgs_bb2_inverse_scale` returns
  `(s·y)/(y·y)` when that quotient is finite and positive, and the
  caller's fallback otherwise. `lbfgs_exclude_nonpositive_block` zeros
  the `s` and `y` span whose index-order dot is finite and not positive.
  Both products are `vecops::dot_ordered`. C:
  `rgmin_lbfgs_bb2_inverse_scale` and
  `rgmin_lbfgs_exclude_nonpositive_block`, with the `xts_lbfgs_*`
  aliases and the C++ wrappers. Pass the scale to `lbfgs_direction` as
  `LbfgsH0::Scale`. ABI minor 76. No struct changes, so the layout
  revision stays 7.
- Session nonlinear CG can take an opt-in secant step.
  `Solver::set_cg_probe` with a positive finite length spends one extra
  gradient along the unit search direction and steps by the
  one-dimensional Newton length (Sheppard, Terrell, and Henkelman,
  J. Chem. Phys. 128, 134106 (2008), https://doi.org/10.1063/1.2841941).
  The unit direction has length 1 in the manifold metric. On a curved
  session the direction and the probe are projected onto the tangent
  space, both gradients are the Riemannian gradients, and each slope is
  the metric inner product of that gradient with the retraction
  velocity. Sphere and Stiefel use the induced Euclidean metric. After
  an accepted step the next direction is built from the preconditioned
  Riemannian gradient. A positive-curvature step is still clipped by the session
  caps. For f = x^2/2 at x = 1 and probe 1e-6 the Newton length is 1,
  the default per-atom cap 0.2 leaves x at 0.8, and clearing both caps
  leaves x at 0. Curvature that is not positive and finite uses a
  positive finite per-atom cap as the coefficient of the unit direction,
  then the Euclidean cap, then `istep` times the Euclidean length of the
  direction, and the direction norm when that length is not positive and
  finite. On a flat kind that coefficient is the Euclidean length of the
  whole step, not the largest-atom scaling of the trial clip. The
  stored direction is unscaled. A refused trial or an uphill direction
  restarts from steepest descent. Zero clears the probe. A
  negative, NaN, or infinite length is rejected and leaves any installed
  probe in place. Leaving the probe unset keeps the line search.
  `rgmin_solver_set_cg_probe`, the C++ `cg_probe`
  option, and the Python `cg_probe` keyword set the same length. ABI
  minor 74. No struct changes, so the layout revision stays 7.


## [0.9.0] - 2026-11-28

### Added

- Add a matrix-free preconditioned MINRES solver with an iteration bound, certified true preconditioned residuals, robust breakdown detection, and the last finite iterate on failure, for symmetric indefinite systems such as Newton steps on saddle surfaces.
- Added Riemannian conjugate gradients as `minimize_rcg` and `Method::Rcg` (token `rcg`).
  The retraction, tangent projection and vector transport are the ones the manifold, the level-set hook and the holonomic bond set already provide.
  The coefficient is Fletcher-Reeves, PRP+ or Hager-Zhang.
  The transport is scaled when it lengthens a vector, or the identity in the Euclidean case.
  A direction that loses descent is replaced by the negative Riemannian gradient.
  In a session the method honours `maxmove` and the per-atom cap, composes a distance constraint set with the configured manifold, takes its gradient, tangent projection and transport from the session, including rigid quotients, products with rigid blocks and periodic sessions, keeps every trial in the objective's box, and clears its direction when a level-set retraction moves the point.
  A distance constraint set with masses steps along the cut gradient raised by the inverse masses, and its stop and report read the cut gradient.
  A start with no retraction in the box, or one that putting on its bonds moves out of the box, returns `Error::OffManifold` before the objective reads a point.
  Each Wolfe slope is the Euclidean gradient against the velocity of the retraction curve, the derivative of the value along it, so the strong Wolfe tests hold on the Poincare ball and the hyperboloid as well.
  A step that stalls on the energy noise floor keeps its start and the direction and step memory held there, and reports `NoiseFloor`.
  `RcgOptions::validate` refuses a non-finite or negative tolerance and a non-finite or non-positive initial step with `Error::InvalidControl`, and a projection or retraction that fails, or a retraction slope that cannot be resolved, is returned as a typed error.
  The Python session accepts `rcg`, and `rgmin.optimize.RiemannianCG` runs it from ASE with the default per-atom cap off unless `maxstep` is set.
  `Manifold::to_tangent` projects a vector that is not a gradient, such as the velocity of a curve, and is the identity on the Poincare ball, whose `project` converts a gradient.
  The C ABI adds `RGMIN_RCG`, `rgmin_rcg_options_t`, `rgmin_rcg_options_default` and `rgmin_minimize_rcg` at minor 65 with the layout revision left at 6, `xts.h` aliases them as `XTS_RCG`, `xts_rcg_options_t`, `xts_rcg_options_default` and `xts_minimize_rcg`, and the C++ and nanobind method enums list `Rcg`.
- Added `RiemannianManifold::rigid_quotient` for the quotient `R^{3N}/SE(3)`, and `R^{3N}/T(3)` when the cell is periodic. Projection removes translations, and rotations as well on the isolated quotient. The retraction is the horizontal lift `x + v`.

  LOBPCG now honors the same tangent projector Lanczos already applies. `lowest_eigenpairs_projected` returns the block pairs on that subspace, matching a dense eigenproblem with the rigid modes removed.

  Exposed the quotient, one Steihaug-Toint truncated CG step (`rgmin_rtr_tcg_solve`), the Absil-Baker-Gallivan radius update (`rgmin_rtr_radius_update`), and the projected eigenpair entries (`rgmin_lowest_eigenpair_on_manifold`, `rgmin_lowest_eigenpairs_projected`) at ABI minor 56. `rgmin_control_t` is unchanged.
- Added `codemeta.json` (CodeMeta 2.0) and `.zenodo.json` beside `CITATION.cff`, with the same title, version, licence, repository, abstract and author. `CITATION.cff` now titles the software `rgmin`, takes its abstract from the README, gives the author's email and affiliation, and names the Zenodo concept DOI and the 0.8.0 record. Each file states the version separately, so a release changes all three by hand, as it does `Cargo.toml`.
- Added `minimize_newton_cg_precond`, which runs the trust-region Newton-CG loop under a caller `Preconditioner`.
  `minimize_newton_cg` is the same loop with `IdentityPrecond` and keeps its iterates.
  The C ABI adds `rgmin_vec_precond_fn`, `rgmin_minimize_hvp_precond` and `rgmin_minimize_hvp_precond_sized` at minor 66 with the layout revision left at 6.
  The entry takes a fused value-and-gradient callback, a Hessian action and an optional preconditioner inverse (null is the identity), one `user` pointer for all three, and returns the status of the first callback that fails.
  `xts.h` aliases them as `xts_vec_precond_fn` and `xts_minimize_hvp_precond`.
- Added `rgmin::aaa`, the AAA rational fit of Nakatsukasa, Sète and Trefethen (SIAM J. Sci. Comput. 40 (2018) A1494-A1522), with `aaa`, `AaaParams`, `Barycentric`, `Pole` and `chebyshev_pade_poles`, and `Error::Aaa` for its refusals.
  `AaaParams` defaults to the paper's relative tolerance `1e-13` and 100 support points, and the support never takes every sample. The fit runs on samples mapped to `[-1, 1]` and values scaled by a power of two, so it is the same for data at `1e-200` and `1e200`. The weights come from a Householder `R` factor and one-sided Jacobi with an `n EPSILON` relative stop and a sweep budget that is refused when exceeded.
  Numerical Froissart doublets, poles with a residue below `cleanup_tol · max|f|` times the sample half-width, are removed with their nearest support point before the weights are solved again. A zero weight is removed the same way, so every returned weight is nonzero. `Barycentric::poles` returns every pole and `Barycentric::poles_near_interval` the real and complex poles within one interval width of the samples, with residues.
- Added standard-form Bunch-Kaufman symmetric indefinite `LDL^T` factorization (`BunchKaufman`, `LdlError`), explicit-constant backward-error and pivot-growth bounds (`LdlInertiaBound`, `ldl_inertia_with_backward_bound`), and two-shift Loewner-sandwich inertia certification (`certify_shifted_ldlt_inertia`, `ShiftedLdlCertificate`, `ShiftedLdlRefusal`).
- Added unrestarted matrix-free GMRES with right preconditioning: `gmres_right` for one right-hand side and `gmres_right_block` for several independent ones whose Arnoldi directions share one batched operator call per iteration. Operators and preconditioners are fallible, every iteration streams to a `KrylovObserver`, and every reported residual is the true `‖b - A x‖` in the original system rather than the Givens estimate. Both solvers start at the zero vector. The initial relative residual is 1, so a tolerance of 1 or more returns that vector as `Converged` with no operator or preconditioner application.
  Refusals are typed (`KrylovRefusal`) and carry the full `KrylovRecord` collected before them. A zero Arnoldi subdiagonal with a nonzero rotated diagonal marks an invariant subspace, and the run returns `Converged` when the true residual meets the tolerance and `Stagnated` otherwise. When the rotated diagonal vanishes as well, the projected system is singular and is refused as `SingularProjectedSystem`; that refusal, like a non-finite rotation refused as `NonFinite`, ends its record with an iteration that carries the true residual of the unchanged iterate. A non-finite value anywhere in the solve, including a NaN residual or a residual target `rtol ‖b‖` that overflows, is refused as `NonFinite` before it can report `Converged`, and the block solver refuses exactly what the scalar solver refuses.
  The error types implement `Display` and `std::error::Error`, and `GmresOptions`, `KrylovIteration`, `KrylovRecord` and `GmresRun` are non-exhaustive with `Default` and `with_*` setters.
  The restarted flexible `fgmres`, its `Fgmres` options and report types, and `EisenstatWalker` are unchanged.
- C: `rgmin_solver_set_highs_time_limit` sets the HiGHS time limit on a
  session, where zero or a negative value clears it and NaN or an infinite
  value is refused and leaves the limit as it was. `rgmin_solver_highs_timeouts`
  reads the count of Hessian steps that fell back after a solve reached the
  limit. A step that cannot fall back returns `RGMIN_INVALID_PARAMETER`, and
  `rgmin_last_error` names the time limit, or the iteration limit when a
  projection QP used up its budget. The C++ `Solver` wraps both as
  `set_highs_time_limit` and `highs_timeouts`, and `xts.h` aliases them.
  ABI minor 72.
- GROMACS `integrator = l-bfgs` energy minimization is available as `Method::GromacsLbfgs`, with `GromacsLbfgsConfig` and `GromacsLbfgs`.
  It includes the `do_lbfgs` correction recursion, line search, and memory reset, and it rebuilds the direction across rebase or external coordinate moves.
  `nbfgscorr`, `emtol`, `emstep`, and `nsteps` map from the MDP options, and the stop is the maximum atomic force.
  C ABI minor 67 adds `RGMIN_GROMACS_LBFGS` and `rgmin_solver_set_gromacs_lbfgs`.
  Python exposes `GromacsLbfgs`.
- Newton-CG stops at the rounding floor of the objective value when the caller states that floor.
  With `NoiseFloor::with_eps_f` set on `Control::noise_floor`, `minimize_newton_cg`, `minimize_newton_cg_precond` and the `newton-cg` and `newton-pcg` sessions stop with `Status::NoiseFloor` at the last accepted point when a trust region trial is refused while the model predicts a reduction of at most `c * eps_f`.
  Without `eps_f` such a run still shrinks the radius to its floor and returns `Error::TrustCollapsed`.
  The report keeps the gradient norm at that point, so `converged` is not set above `gtol` and `require_convergence` still returns `Error::NotConverged`.
  `NoiseFloor::model_below_energy_noise` is the test.
  The C ABI adds `noise_eps_f` to `rgmin_control_t` and `RGMIN_CONTROL_REVISION6_SIZE` at minor 68, and the layout revision becomes 7.
  A positive `noise_eps_f` is `eps_f` with or without a positive `noise_eps`, and the stop is `RGMIN_STOP_NOISE_FLOOR` with `x` at the last accepted point.
  A binary built against revision 6 keeps its 64-byte control: the `_sized` entries and `rgmin_control_init` accept that size and leave `noise_eps_f` at 0.
  `rgmin_abi_compatible` returns 0 for a caller that reports layout revision 6, as for any layout revision other than this build's.
- Python gains `rgmin.RigidQuotient(n_atoms, periodic=False)`, the constructor for the rigid quotient factor, which can also sit inside a `rgmin.Product`. The extension crate matches `ManifoldFactor` with a wildcard arm, since the enum is non-exhaustive.
- The C ABI reference and `include/rgmin.h` now document that librgmin re-exports the eindir-core C ABI (`eindir_core_abi_compatible`, `eindir_core_abi_family`, `eindir_core_abi_stamp`, `eindir_core_version`, `eindir_last_error` and the `eindir_objective_` functions `new`, `free`, `eval`, `grad`, `has_grad`, `dim`, `bounds_low` and `bounds_high`) as public API. A C caller of `rgmin_minimize_eindir` that links only librgmin builds its objective and ABI stamp through these names, which librgmin has exported since 0.7.0. The export check in CI now fails when one of them goes missing or when eindir-core exports a name not on that list.
- The Context7 docs workflow runs on each push to `develop`.
  It exports every tracked Org file to Markdown, copies the authored Markdown and reStructuredText that have no Org source, writes `context7.json`, and publishes that tree as one parentless commit on the orphan branch `context7-docs`.
- The optional `periodic-product` feature adds `periodic_product::periodic_product_spectrum`, which multiplies short real transfer matrices at a chosen binary precision and returns the multipliers of the product as log-moduli and arguments.
  It checks the determinant identity and pairs the multipliers into reciprocal pairs, with an allowance for each pair taken from the working precision, the size of the factors and the sensitivity of each eigenvalue.
  The feature pulls in `rug` and `gmp-mpfr-sys`, which are LGPL-3.0 or later and build GMP and MPFR with autotools. When `capi` is also enabled the module is left out, so the C static library does not link GMP.
- `CellFilter` relaxes Cartesian positions and the periodic cell together. `CellFilter::frechet` stores the ASE Frechet block `exp_cell_factor * log(cell_factor * F)`, and `CellFilter::deformation` stores the `UnitCellFilter` block `cell_factor * F`. Both factors default to the number of atoms. The value is the enthalpy `E + P V`, and the gradient is its derivative, including an external scalar pressure. `with_mask` holds entries of the deformation gradient at the identity. `with_hydrostatic_strain` keeps the cell a scalar multiple of the reference cell. Existing optimizers minimize the wrapper unchanged, and every previous constructor keeps its default.
- `Control::with_require_convergence` opts into
  `Error::NotConverged(Box<Report>)` when a finished run is still not
  below `gtol`. The default stays `Ok`. `Report.converged` records the
  result. The comparison is `grad_norm < gtol`, so a gradient exactly
  at `gtol` is not converged. GPMin's standalone `run` uses that
  comparison and returns through the same path as the other minimizers,
  so `Report.converged` is set and `require_convergence` and
  `error_on_unmet` apply. Its session step uses the same comparison
  for a machine-precision stall.
  A strict run stops early as `StepTolerance` only when an accepted step
  leaves the point unchanged and the next iteration would repeat it. A
  rejected trust region trial or a rejected adaptive step is not a stall,
  so a run that converges by default converges identically when strict.
  C ABI minor 55 and layout revision 6 add the control field, the report
  flag, `RGMIN_NOT_CONVERGED`, and `rgmin_solver_set_require_convergence`.
  A binary built against revision 5 keeps its 56-byte control and
  report through `stop`; `rgmin.h` routes each entry to a `_sized`
  symbol so a rebuilt caller has `require_convergence` read, and
  `rgmin_control_init` fills either layout.
  C++ throws `rgmin::NotConverged` and Python `minimize` raises
  `rgmin.NotConverged`; both carry the report.
- `Solver::set_highs_time_limit` sets `HighsOptions::time_limit` on a session.
  It refuses a value that is NaN, infinite or not positive, keeps the limit as
  it was, and returns false in a build without the `highs` feature.

  A HiGHS solve that reaches a wall-clock limit is now `Error::HighsTimedOut`,
  which carries the limit the solve ran under, instead of a generic status
  string. A projection QP that uses up its fixed iteration budget is
  `Error::HighsIterationLimit`. The projection QP still has no hidden
  wall-clock cap. The Hessian step used to discard a timeout and fall through to
  the shifted Newton, RFO or L-BFGS step without a trace. It still falls
  through, since the step can go on without the QP, and `Solver::highs_timeouts`
  counts each fallback. A step the box, trust radius or equalities must shape
  returns the error.
- `pcg_solve` can return the iterate it reached instead of refusing: `PcgConfig::partial` reports `PcgStatus::NonPositiveCurvature` or `PcgStatus::IterationLimit` in the new `PcgResult::status`, and `PcgConfig::certify` set to `false` skips the operator application that certifies the true residual.
- `rgmin.ase.BFGSLineSearch`, its `QuasiNewton` alias, and `rgmin.ase.LBFGSLineSearch` match the ASE 3.29.0 constructors and run a port of ASE's line search on the Rust BFGS and L-BFGS sessions. `maxstep` limits each trial increment of an atom, `stpmax` bounds the step multiplier, and a failed search raises `RuntimeError("LineSearch failed!")` as in ASE.
  `h0` and `linesearch="ase"` are opt-in `SolverConfig` keys, and `stpmax` requires `linesearch="ase"`. Existing defaults are unchanged. The C entries `rgmin_solver_set_fixed_h0` and `rgmin_solver_set_ase_linesearch` are ABI minor 69.

### Changed

- New integration tests check the rigid quotient projector against an independent dense reference at scales from 1e-10 to 1e10, assert the exact horizontal rank on the regular stratum and on the singular ones (one atom, coincident atoms, collinear atoms), and cover the retraction, the refused logarithm, transport and the Euclidean metric.
- The rustdoc and the manifold reference now describe the rigid quotient factor: its operations, the regular stratum where it is a manifold, and the singular configurations (one atom, coincident atoms, collinear atoms) where the projection stays valid but the quotient is not a manifold and the tangent dimension changes.
- `ManifoldFactor` and the `SecantKind::Sr1` variant are `#[non_exhaustive]`. A match over `ManifoldFactor` outside rgmin needs a wildcard arm, and `SecantKind::Sr1` is built through its constructor instead of a struct expression, so this release is 0.9.0 rather than 0.8.1.

### Fixed

- A session coordinate box set with `Solver::set_box` (`rgmin_solver_set_box`
  in C) now bounds movement accounting too. Projecting a start onto that box
  is no longer counted as a step, so an L-BFGS run that never moves past the
  projection reports `LineSearchFailed` instead of `MaxIter`, and the
  energy-tolerance stop and the L-BFGS plateau check no longer read the
  projection as an accepted step.
- A strong Wolfe search that spends its expansion budget without a bracket and without a point meeting the curvature condition no longer returns the best decreasing point.
  It reports a refused search, as the other failed searches do.
  The capped eOn step of the default L-BFGS is unchanged.
- A strong Wolfe zoom no longer accepts a bracket endpoint that meets Armijo and misses the curvature condition, and it no longer falls back to a decreasing trial that only formed the bracket.
  A trial whose slope is not finite contracts the bracket as a non-finite value does.
- An updated BFGS inverse Hessian keeps its pairs when `h0` is set again, and a refused constrained BFGS step restores `h0 I`. A non-positive ASE `maxstep` scales each increment, so zero leaves the trial where it started, and a non-finite increment is not evaluated. `rgmin_solver_set_ase_linesearch` opts a default L-BFGS session into the plain Wolfe step. A zero direction, an empty position, or a non-finite opening slope fails the ASE search before any evaluation. A `BFGSLineSearch` or `LBFGSLineSearch` restart counts the evaluations it replays, so `force_calls`, `function_calls`, and the logged force-call column continue from the recorded run.
- Apply the manifold tangent projector to every single-eigenpair solver path, including Rayleigh-Ritz.
- Borrowed DLPack tensors keep valid shape and stride pointers, and the C entries form output slices from the raw tensor pointer instead of from a shared slice, so they no longer break the Rust aliasing rules.
- Convert panics in the tCG and manifold single-eigenpair C entries into the established internal-error status.
- Keep the dimer axis on the tangent space when it solves under a projector, so it no longer drifts into the removed directions and reports their curvature.
- Made every matrix-free eigensolver solve the tangent-projected operator, reseed rigid starts, and keep correction preconditioners tangent.
- Made the manifold eigenpair and projected C APIs safe for documented in-place output buffers.
- Made the rigid-motion projector scale invariant. Translation and rotation candidates are now normalized by their own reference norm before the rank test, so uniformly shrinking or growing a non-collinear cluster no longer drops its rotations or its translations from the projector.
- PRIMME, libkrylov and SLEPc are now refused with `Error::ProjectorUnsupported` when the projector is not the identity, before any backend is called. They solve the operator they are given, so a projector could leave a vertical direction as the lowest pair and return a zero vector with a stale eigenvalue. A projector that leaves no direction, or a solve whose vector vanishes under the projection, returns `Error::ProjectedSolve` instead of a zero vector or amplified rounding noise. The documentation now says which solvers honor the projector.
- Pinned the ASE contract job to a reachable upstream revision and made the
  default HiGHS projection work bound independent of machine load.
- Powell symmetric Broyden, SR1, and Bofill updates normalise the step and the residual and scale each outer product once by `|r|/|s|`. A step near `1e100` with a model near `1e-180`, and a step near `1e-80` with a model near `1e160`, meet the secant condition. The step is rescaled by a power of two before the model product is formed, and `|r|/|s|` is evaluated from the exponents of the two peaks, so steps and gradient changes with components anywhere from `1e-300` to `1e300` are accepted whenever the correction fits in an `f64`. A pair that cannot produce a finite correction returns an error or a skip and leaves the model unchanged.
- Python `minimize` now measures a no-move L-BFGS run from the point after
  projection onto objective bounds. It previously copied `x0` before the
  projection, so a run that never left the projected point reported
  `Stop.BUDGET` instead of `Stop.LINE_SEARCH`.
- Reseed Lanczos when tangent projection removes a rigid start vector instead of returning a spurious zero eigenpair.
- Riemannian CG sends a conjugate direction, a restarted steepest direction, and a box-feasible tangent through the tangent projection. On the Poincare ball that projection is the identity, so those directions keep their length, and the factor \(1/\lambda_x^2\) stays on the Riemannian gradient.
- Session and one-shot minimization now measure movement from the point after
  projection onto objective bounds. An out-of-bounds starting point therefore
  produces the same termination reason, iteration count, and final coordinates
  through both APIs.
- Strong-Wolfe zoom now stops with `LineSearchRounding` when machine precision
  can no longer resolve its bracket or objective values. L-BFGS keeps the best
  measured Armijo decrease and does not retry from steepest descent. C ABI minor
  57 adds `RGMIN_STOP_LINE_SEARCH_ROUNDING`; Python exposes
  `Stop.LINE_SEARCH_ROUNDING`.
- The ASE BFGS line search skips an inverse-Hessian pair when the step length is not positive or the absolute directional derivative did not fall, as ASE does, and it still declines a pair with nonpositive curvature.
  BFGSLineSearch and LBFGSLineSearch leave the opening evaluation out of the force-call count, as ASE does, and a positional use_line_search raises TypeError.
  A maxstep of zero stops that search before a non-finite trial. That stop is intentional: ASE scales the next zero increment by 0/0.
- The shared and static libraries no longer export the internal `install_auto`
  helper behind `RGMIN_PRECON_AUTO` as an unprefixed C symbol. CI now fails when
  either library exports a name outside the `rgmin_` namespace, other than the C
  ABI of eindir-core or readcon-core and toolchain names, or an `rgmin_` name
  missing from `include/rgmin.h` and the ABI baseline.
- The sphere retraction of a zero point returns the first coordinate axis instead of the zero vector, so it always lands on the sphere. A Riemannian CG run from a zero start, including a zero-budget run, reads the objective there instead of at the origin, off the sphere.
- `HighsOptions::time_limit` overrides that are negative, `NaN`, or infinite are
  rejected with `Error::HighsTimeLimit` before reaching HiGHS on both the
  projection and feasible step QP solves.
- `Manifold::inner` and `Manifold::norm` on the Poincare ball are the conformal metric \(\lambda_x^2\, u^\top v\) with \(\lambda_x = 2 / (1 - \|x\|^2)\), and on the hyperboloid the Minkowski form, instead of the Euclidean product. These are the metrics in which each manifold's Riemannian gradient is defined, so the Riemannian CG norms, transport scaling and conjugacy coefficients, and the Riemannian L-BFGS and trust-region products now measure tangent vectors on both manifolds in the right metric.
- `RtrRadius::update` and `rgmin_rtr_radius_update` now clamp a radius above `radius_max` to the maximum before the update, so a successful call never leaves the radius above it.
- `Solver::run` and `Solver::run_gauged` now check the coordinate and
  objective dimensions against the session before a run starts. A
  mismatch returns `Error::Dim` instead of reaching the projection onto
  the bounds first.
- `StopUnmetError.report` is now owned by the exception. The binding moves
  the report into the exception it raises, the class carries a default
  `report`, and the stub declares the attribute, so an instance built
  directly as `rgmin.StopUnmetError("msg")` has a `report` instead of
  raising `AttributeError`.
- `error_on_unmet` now treats a `MachinePrecision` stop as unmet, as GROMACS
  does when it converges to machine precision but not to the requested `Fmax`.
  `StopReason::is_unmet`, `Solver::run`, the C `*_opts` one-shots
  (`RGMIN_UNMET_STOP`), and Python `minimize` (`StopUnmetError`) agree.
- `rgmin.ase.Optimizer.irun` now honours `max_evals`. ASE's loop asks
  `converged` to stop, which is true once a spent budget ends the run, so
  `irun` yielded `True` where `run` returns `False`. It now yields `False`
  while `stop` is `Stop.EVAL_BUDGET` and passes every other flag through.
- `rgmin_lowest_eigenpairs_projected` now runs behind the same unwind barrier as the other manifold entries and writes its mode and value tensors only after the solve, the projection and the Hessian callback have succeeded. A failing Hessian callback is reported as such, not as a projection failure, by the manifold eigenpair, block eigenpair and tCG entries.
- `rgmin_minimize_eindir` and `rgmin_minimize_eindir_opts` now name the
  symbol that was called in their error messages. The options entry used
  to report under the legacy name. A failing eindir callback no longer
  writes a fixed message on every refused trial: the entry sets the
  evaluation failure message after the run, only when the run ends in an
  oracle error, so a trial that recovers does not hide a later error.
- `rgmin_rtr_tcg_solve` on a manifold handle now runs the Riemannian subproblem, so SPD factors use their own metric for the trust ball and `eta_norm`. Truncated CG stops at the first Hessian action that is not finite instead of spending the whole iteration budget on it.


## [0.8.0] - 2026-11-22

### Added

- Added `rgmin::krylov`: restarted, right-preconditioned flexible GMRES
    (`fgmres`) with a caller-chosen product budget, an optional
    multi-cycle stagnation rule and a per-step observer, and the
    Eisenstat-Walker choice-2 forcing term (`EisenstatWalker`). Every
    cycle closes on a recomputed `b - A x`; only that residual converges
    a solve, is reported and restarts the next cycle.
- Added a generic level-set constraint `LevelSetConstraint` for `Solver` (`set_level_set` / `clear_level_set`) that projects trial directions onto the tangent space, retracts accepted points to `value(x)=target` by Newton along the oracle gradient, and reports explicit `Error::LevelSet*` failures when retraction data are invalid or Newton stalls.
  - Exposed level-set control through the C ABI (`rgmin_solver_set_level_set`, `rgmin_solver_clear_level_set`) and the Python session binding (`Session(..., level_set=...)`, `Session.set_level_set(...)`).
- Added an opt-in FIRE 2.0 stabilization that caps `dt_max` when an uphill
    reset follows one downhill move, preventing repeated semi-implicit-Euler
    overshoot cycles on stiff systems. The Guénolé 2020 schedule leaves it
    off by default.
  - Added per-step FIRE diagnostic tracing (`FireTrace`,
    `Solver::start_fire_trace`, `Solver::take_fire_trace`) recording `dt`,
    `dt_max`, `alpha`, `power`, `n_pos`, `half_step_backs`, and
    `clipped_moves`.
  - Added C ABI and Python toggles for `cap_two_step_overshoot`
    (`rgmin_solver_set_fire_cap_two_step_overshoot`, `xts` alias, C++
    wrapper, and `Session(..., cap_two_step_overshoot=...)`), and bumped
    `RGMIN_ABI_VERSION_MINOR` from 47 to 48.
- Added cautious limited-memory Riemannian BFGS, Algorithm 2 of Huang, Absil, and Gallivan (SIAM J. Optim. 28, 2018, doi:10.1137/17M1127582). `minimize_rlbfgs` takes a manifold, and `Rlbfgs` sets the memory, the cautious slope, the Armijo backtrack, and the relative gradient stop. The C entry is `rgmin_minimize_rlbfgs` with `rgmin_rlbfgs_default` at ABI minor 51. The default Euclidean L-BFGS step stays the capped eOn step.
- Added matrix-free stochastic Lanczos quadrature in `slq`: preconditioned CG, thick-restart extreme pairs, Gauss and Gauss-Radau quadratures, and deflated Hutch++ log-determinant estimates with Student-t intervals.
- Added opt-in `Control::etol` and `Control::max_evals`, the LAMMPS `minimize etol` and `maxeval` stops. `etol` stops a run when `|E_k - E_{k-1}| < etol * 0.5 * (|E_k| + |E_{k-1}| + sqrt(f64::EPSILON))` between accepted steps and reports `Status::EnergyTolerance`. `max_evals` counts objective evaluations, line-search trials included, and reports `Status::EvalBudget`. `Report::evals` and `Solver::evals()` hold the count. Both default to `None`, and every driver and session method honours them, with `Error::StopUnsupported` for `etol` on particle swarm and `Error::InvalidControl` for a negative or non-finite `etol` or a zero budget.
  - Exposed the stops through the C ABI (`rgmin_solver_set_etol`, `rgmin_solver_clear_etol`, `rgmin_solver_set_max_evals`, `rgmin_solver_clear_max_evals`, `rgmin_solver_evals`, `RGMIN_STOP_ENERGY_TOLERANCE`, `RGMIN_STOP_EVAL_BUDGET`, ABI minor 50), the C++ `Solver`, the Python `SolverConfig` (`etol=`, `max_evals=`), `Session`, and the `rgmin.ase` and `rgmin.optimize` optimizers, and the LAMMPS `min_style rgmin` plugin, which passes `minimize etol` to the core. The new how-to page on stopping rules maps them to LAMMPS and SciPy.
- The unmet stop now carries its report. C++ `minimize_fn`,
    `minimize_hess_fn` and `minimize_eindir` throw `rgmin::StopUnmetError`
    with `report()`, and Python `minimize` raises `rgmin.StopUnmetError`
    with `.report`. Both derive from the exception they threw before,
    `std::runtime_error` and `RuntimeError`, and keep the message.
- `Report` now carries a `StopReason` (`Converged`, `MaxIter`, `LineSearchFailed`, `NoiseFloor`, `StepTolerance`, `PolishUnmet`, `Iterating`) and `converged()`. A spent budget stays `Ok` with `Status::Budget`. `Control::with_error_on_unmet` returns `Error::StopUnmet` with the report, including when the iteration budget is zero. The gradient is tested after the last step as well as at the top of the loop. A budget in which no trial moves is `LineSearchFailed`.
  - `Control::with_backward_polish` takes a shifted Newton or RFO step on a supplied Hessian or Hessian-vector product. The point is accepted only when the Newton decrement, every coordinate step, and the gradient norm sit under `backward_error_floor`. The floor is `n * f64::EPSILON * (1 + |V| + sum |x_i|)`. A tiny step that misses the gradient test is `PolishUnmet`.
  - C ABI minor 49 adds `RGMIN_STOP_LINE_SEARCH`, `RGMIN_STOP_POLISH_UNMET`, `RGMIN_UNMET_STOP`, `rgmin_solver_set_error_on_unmet`, `rgmin_solver_set_backward_polish`, `rgmin_backward_error_floor`, and the `rgmin_minimize*_opts` entries. `xts.h` aliases the new status and stop constants. `rgmin_control_t` is unchanged. Python `SolverConfig` accepts the same two flags, `Report.converged` follows `Stop.TOLERANCE`, and `backward_error_floor` is the floor helper.
- Add a strict radii-polynomial comparison for a scalar majorant. Every bound in the comparison rounds upward and the margin rounds downward. A non-positive radius, a negative or non-finite bound, or an image that is not strictly inside the radius returns a typed refusal. Certificate fields are private and are read through getters.
- Add a-posteriori nonlinear certificates built from caller-supplied majorants: a Newton-Kantorovich existence radius, an adjoint functional bound with nonlinear and quadratic remainders, and a residual-robust Morse-gap test that returns a typed error when the gap cannot be certified.
- Added GPMin, the Gaussian-process-accelerated local geometry optimizer of Garijo del Río, Mortensen, and Jacobsen (Phys. Rev. B 100, 104103, 2019), as a general system-agnostic Rust stepper (`rgmin::GpMin`, `Method::GpMin`) with a matching `rgmin.optimize.GPMin` ASE drop-in and how-to documentation.
  `GpMinConfig` and `SquaredExponentialKernel` are non-exhaustive and are built from `Default` with `with_*` setters.
  The kernel default is ASE `GPMin` with `update_hyperparams` false: weight 1 and scale 0.4.
- Added GROMACS `integrator = steep` semantics across the Rust, C, C++, and Python APIs, including MDP-unit mapping and explicit tolerance, budget, and machine-precision stop reports.
- Added GROMACS-style `integrator = cg` energy minimization as `Method::GromacsCg` with `GromacsCgConfig` and `GromacsCg`, the C selector `RGMIN_GROMACS_CG` with `rgmin_solver_set_gromacs_cg`, C++ `rgmin::Method::GromacsCg` with `Solver::set_gromacs_cg`, and Python `gromacs_mdp_options(integrator="cg")` with `rgmin.optimize.GromacsCg`. It pairs the `do_cg` Polak-Ribière direction rules (`nstcgsteep` periodic restart, `|beta| <= 5` cap, steepest-descent fallback, `sqrt(eps) * |E|` downhill energy-rise tolerance, `MaxAtom` force norm) with `rgmin`'s strong-Wolfe line search (rather than GROMACS's own line search) and refuses holonomic constraints.
- Added `HighsOptions::time_limit` and `HighsOptions::with_time_limit`. A value
  replaces the time limit of both the projection and the feasible step HiGHS
  solves, and `None`, the default, keeps the 0.05 s and 1.0 s limits they had.
  The feasible step solve also reports a refused `parallel` or `threads` option
  as `Error::Highs` instead of ignoring it.
- Added a sixth-order Magnus propagator with an embedded fourth-order estimate and Padé matrix exponential.
- Added the `inverse_laplace` module: fixed-Talbot and Weeks (Möbius-Laguerre) complex-contour inverse Laplace kernels, orthonormal Laguerre series evaluation, and complex dense Gaussian elimination with an inverse infinity norm. Contour results are typed estimates, never certified bars. `TalbotConfig` and `WeeksConfig` are `non_exhaustive`, start from `Default`, and take chainable `with_*` setters. `TalbotConfig::sigma` shifts the Talbot contour, and the optional `singularity_re_max` and `singularity_im_max` bounds make `talbot_invert` refuse with `ContourMissesSingularity` when the contour cannot enclose them. `weeks_invert` samples off both DFT grids and refuses a Laguerre mode that aliases onto them with `AliasedLaguerreModes`, and `WeeksConfig::laguerre_degree` must be a multiple of 4. A disk majorant whose singularity lies inside the disk is refused, an observed dyadic Laguerre block that fails the finite-resolution `n^{-3/2}` model is refused, and collapsed or non-finite Talbot nodes, underflowed Laguerre seeds, and non-finite inputs are refused with typed errors.
- CI checks that every C function in `include/rgmin.h` has a doc comment (`scripts/check_header_docs.py`), that every DOI and URL in the tracked sources resolves (`scripts/check_links.py`), and that rustdoc builds with warnings as errors.
  The docs workflow builds with `-W` and fails when the tracked rst under `docs/source` is stale.
- New docs: how-tos and tutorials for the level-set constraint, the supplied line search and the caller-supplied L-BFGS `H0`, and a Python reference with every `SolverConfig` option and default and the maturin classes.
  The tutorials include the example programs that CI runs, and the Python quickstart blocks run as a test. The 18 C functions that had no doc comment are documented.
- The GROMACS cg symbols `RGMIN_GROMACS_CG` and `rgmin_solver_set_gromacs_cg` are ABI minor 54.
- `Solver::try_step_hvp` with the `TryHessianVector` trait, and
  `try_lowest_eigenpairs` / `try_lowest_eigenpairs_precond` with the
  `TryApplyHessian` trait, take host callbacks that can fail. On callbacks
  that succeed they take the steps of `step_hvp` and `lowest_eigenpairs`
  bit for bit. The first callback error ends the call as `Error::Host`,
  nothing is evaluated after it, and `x` and the session stay as they
  were before the step. A Newton-CG or Newton-PCG session with a chart or
  distance constraints returns `Error::FallibleUnsupported`. Any other
  method returns `Error::NeedHvp`. The C ABI and the Python binding are
  unchanged.
- `python -m pip install rgmin` installs the nanobind package from PyPI.
  A `vX.Y.Z` tag builds the sdist and the wheels for Linux (`manylinux_2_28`) on x86_64 and aarch64, macOS 14 or newer on arm64 and x86_64, and Windows on x86_64, tests every wheel, and uploads them to PyPI through trusted publishing.
  CPython 3.10 and 3.11 each get a wheel, one abi3 wheel serves 3.12 and newer, and the free-threaded 3.14t and 3.15t each get a wheel.
  The package version comes from `Cargo.toml`, and the upload stops unless the tag names that version.
- `rgmin::secant::update_symmetric` applies a Powell symmetric Broyden, SR1 or Bofill update to a dense row-major symmetric model, invariant under scaling of the step and gradient change.
- `rgmin_control_default`, `rgmin_exp_default`, `rgmin_scg_params_default`, `rgmin_scg_options_default`, `rgmin_eigen_params_default` and `rgmin_eigen_options_default` return the Rust defaults of the C records a caller fills in, bit for bit, at ABI minor 46. `xts.h` spells them `xts_*_default`.
  A C caller must start each record from its initializer, and `rgmin_precon_t` from `rgmin_precon_init`, then assign only the fields it changes. A field added later then holds its default rather than stack bytes or zero.
  The C++ wrappers, the LAMMPS plugin, the asv helper, the C tests and the C ABI docs start from them.
  In `rgmin_minimize_scg` and `rgmin_minimize_scg_with_options`, a null params or options pointer stands for the default record, which holds the values a null pointer selected before.
  `RGMIN_C_TEST_RUNNER` and `RGMIN_LAMMPS_RUNNER` put a runner such as valgrind in front of the C test consumers and the plugin tests' `lmp`, and CI runs both under valgrind.

### Changed

- The Brent line search now keeps its tolerance floor proportional to
    the abscissa, `f64::EPSILON * (|x| + 1 / 1024)`, instead of the fixed
    absolute `1e-12`. Searches whose minimum lies below `1e-12` in step
    length resolve it. Only Brent searches move: `LineSearch::search`,
    `search_from` and the one-shot `minimize` steps with
    `LineSearch::brent` or `LineSearch::default()`, the C one-shot
    `rgmin_minimize` family, which passes `LineSearch::default()`, a
    session after `set_linesearch` with Brent, including the constrained
    L-BFGS curve search, and the caller-driven `SuppliedSearch`,
    `rgmin_linesearch` and Python `LineSearch("brent", ...)`. The session
    default stays strong Wolfe and does not change. Results that were
    already resolved agree to rounding.
- GROMACS steepest descent multiplies a rejected displacement by 0.5, matching `do_steep` in GROMACS 2025.4. `GromacsSteepConfig::with_shrink` selects another factor in `(0, 1)`, including the reference manual's 0.2.
- Public output structs are non-exhaustive, so a later field stays compatible for callers that read the fields and match with `..`. This covers the matrix-free Lanczos outputs (`TridiagEigh`, `QuadratureEstimate`, `PcgResult`, `DeflatedPair`, `ExtremePairsReport`, `SlqLogDetReport`), the Gauss-Legendre and Lobatto results, the Magnus step and matrix exponential, and the eOn step record `EonFeat`. A caller that supplies its own deflation pair uses `DeflatedPair::new`. `LineSearchOptions` is non-exhaustive as well and still starts from `Default` or `with_objective_roundoff`. The C ABI is unchanged.

### Fixed

- An L-BFGS run that spends its budget without moving `x` is now
    `StopReason::LineSearchFailed` from `Solver::run` and
    `Solver::run_gauged`, as `minimize_method` and `rgmin_minimize`
    already reported it. Python `minimize` reports `Stop.LINE_SEARCH`
    for the same run, where it reported `Stop.BUDGET`.
- Non-finite starts and trials now fail before any clip bookkeeping is
    recorded in `step_first_order` (`src/session.rs:3710`) and `assess`
    (`src/session.rs:5237`), and `clip_free` (`src/session/constrained.rs:97`)
    keeps its finite-only coordinate clipping.
  - ABC-FIRE component clipping now leaves the velocity unchanged when
    `vmax <= 0` in `fire_clip_components` (`src/fire.rs:609`) instead of
    forcing every component to zero.
- Synced C ABI bookkeeping at minor 48: `tests/c_abi.rs`, the exported-name
    baseline (`scripts/abi_baseline.txt`), and the architecture docs now agree
    with `include/rgmin.h` / `src/ffi.rs`.
- The C ABI no longer folds `StopReason::Iterating` into
    `RGMIN_STOP_BUDGET` for a finished run. `Iterating` is a step in
    progress, so it has no `rgmin_stop_t` of its own and no code is
    renumbered. A session step that has not stopped still reports
    `RGMIN_STOP_BUDGET`, as documented. The one-shots now return
    `RGMIN_INTERNAL_ERROR` and write nothing if a finished run ever
    carried `Iterating`, which no driver does today.
- `irun` on every `rgmin.optimize` optimizer now yields `False` for a run that stopped with `stop == "EvalBudget"`, as `run` returns it. It yielded `True` there before, because the ASE loop stops by asking `converged`.
- `rgmin.optimize.GromacsSteep.run` and `irun` now return `False` when the session stops with `stop == "EvalBudget"`, matching the other ASE-style optimizers in `rgmin.optimize`.
  - `Solver::try_step_hvp` now validates `etol` and `max_evals`, counts objective evaluations into `Solver::evals()` and `Report::evals`, and applies `etol` and `max_evals` at the end of a successful step while rolling back the evaluation count and stop state on `Error::Host`.
  - `polish_newton`, `polish_hvp`, and the `backward_polish` passes of `minimize_method_hess`, `minimize_method_hvp`, `minimize_newton`, and `minimize_newton_cg` now count the objective evaluations made during the polish into `Report::evals`.
  - `minimize_rlbfgs` now evaluates `etol` and `max_evals` at the end of each outer iteration rather than after each rejected Armijo trial.
- `rgmin::minimize_eindir` ignored `Control::error_on_unmet`, so a spent
    budget came back as a report. It now throws, as `minimize_fn` and
    `minimize_hess_fn` do. The C ABI gains `rgmin_minimize_eindir_opts`,
    the eindir one-shot with the `error_on_unmet` and `backward_polish`
    flags, at ABI minor 53. `rgmin_minimize_eindir` is unchanged.
- A GROMACS steep trial that misses its distance constraints is rejected and the displacement shrinks, matching `do_steep`. Crossing `GROMACS_STEEP_MIN_USTEP` stops with `Status::MachinePrecision`. An explicit `GromacsSteepConfig::max_constraint_shrinks` that runs out while the displacement is still at least that floor returns `Error::Constraint`.
- A nonnegative certificate majorant of `-0.0` is returned as `+0.0`. The acceptance test compared the value with zero and used to keep the sign bit.
- A zero-budget `gromacs-steep` report now fails when a per-atom gradient norm is not finite. The previous reduction kept a finite atom through `std::max` and dropped the NaN.
- Certificate radii, remainders, and the Morse-gap `certified` field are documented as IEEE 754 binary64 estimates in the default round-to-nearest, ties-to-even mode. `certified` was previously described as a strict lower bound on the exact gap.
- Constrained FIRE 2.0 adapts `dt`, `n_pos` and `alpha` once per step. The preparation step already applies that update, and the forward step no longer applies it again, so a rollback shrinks `dt` by `f_dec` once and a downhill step counts `n_pos` once.
- Riemannian L-BFGS now rejects zero-curvature pairs, applies gradient
  tolerances in the manifold metric, and covers retraction fallback behavior.
- The C header, `src/ffi.rs`, the manifold modules and the manifold how-tos no longer call `rgmin_manifold_t` tokens 7-10 reserved.
  They are SPD, Grassmann, hyperboloid and Poincare ball, and token 23 is U(n). `rgmin_solver_set_manifold` has always mapped them.
- `Method::Diis` and `src/diis.rs` link to the 1984 paper by Császár and Pulay on geometry optimization by direct inversion in the iterative subspace.
  The Manopt links point at the JMLR page and the Holm reference at JSTOR, because the identifiers they used are not registered.
  The relax-morse tutorial quotes what `examples/relax_morse.rs` prints.
- The GROMACS steep symbols are ABI minor 52, and `xts.h` aliases `RGMIN_STOP_MACHINE_PRECISION`. The `1e-12` displacement floor and the default of 34 constraint shrinks are rgmin safeguards.
- The IRC trust projection treats a mass weight equal to its floor as present
  for both the degenerate axis and the radial divisor, so the two no longer
  disagree about that coordinate.
- The Python tests pass on macOS x86_64, where Apple's libm `exp` rounds one value on the Pt7 EMT trajectory down and glibc rounds it up.
  The Pt7 EMT digest, like the LJ38 one, is pinned on glibc only, and every other platform compares the Pt7 frames and energies with `tests/python/data/pt7_golden.json` within 1e-12, absolute in positions and relative in energies.
  Every platform still requires the Pt7 runs at 1, 2 and 8 Python threads and at 1, 2, 3 and 8 Rayon threads to match a reference run on the same machine bit for bit.
  Windows takes the same comparison, so `PT7_EMT_WINDOWS` and the dispatch-only `windows-pt7-digest` CI job that recorded it are gone.
- The bordered cyclic determinant in `rgmin::periodic` now scales `I - T_0` as one block for a single period. A transfer matrix with a unit diagonal entry and tiny couplings, such as `[[1, 1e-160], [1e-160, 2]]`, used to overflow two separately scaled terms into NaN. A non-finite triangular diagonal now returns a non-finite error instead of a NaN log-determinant.
- The bordered cyclic solver now rejects invalid border dimensions, non-finite inputs, and overflowing or non-finite norm estimates with specific errors instead of returning misleading determinant or singularity results.
- The public `StopUnmetError` stub keeps its `report` attribute typed without
  diverging from the generated extension stub.
- The shrink budget for a GROMACS steep session is now a closed-form logarithm, capped at `GROMACS_STEEP_SHRINK_BUDGET_CAP` (one million), so a shrink factor near one no longer walks a loop toward `u32::MAX` and hangs construction.
- Use an energy safeguarded L BFGS step for ASE cell filters so scaled
  cell deformation coordinates converge without accepting uphill steps.
- `GromacsSteepConfig::default().with_shrink(...)` derived `max_constraint_shrinks` from the canonical `emstep = 0.01`, not the session's actual `istep`. `Solver::set_gromacs_steep_config` and `GromacsSteep::set_config` now rederive that budget from the session's own step size unless `with_max_constraint_shrinks` fixed it, so a noncanonical Rust session gets a budget sized for its own displacement instead of exhausting constraints too early or too late.
- `Method::GromacsCg` now keeps `-z + beta * d` unscaled in its Polak-Ribiere direction update under `Accept::Step` instead of multiplying `-z` by `istep`, and `Solver::set_objective_roundoff` updates only the objective-roundoff window while preserving the `sqrt(eps)` downhill-rise tolerance installed for `Method::GromacsCg`.
- `Method::GromacsCg` now matches GROMACS `do_cg`'s `sqrt(GMX_REAL_EPS) * |E|` downhill energy-increase tolerance near machine precision, `rgmin.optimize.GromacsCg.run` and `irun` return `False` on an `EvalBudget` stop, `nsteps` step counting is pinned by analytic tests, and documentation and docstrings accurately state that `gromacs-cg` pairs the GROMACS-style direction update with `rgmin`'s strong-Wolfe line search.
- `Session("gromacs-steep")` no longer installs the generic per-atom displacement cap. An explicit `max_atom` still applies, and other methods keep that cap when the argument is omitted.
- `lanczos_quadrature_fn` no longer reports `bracketed: true` when the Lanczos recurrence terminates early on an invariant subspace. The function takes no lower bound, so it never forms a Gauss-Radau bracket, and every other return path already reported `false`. The flag is `true` only when a caller-supplied `lower_bound` produced a bracket, as `lanczos_quadrature_log` reports it.
- `minimize_scg`, `minimize_scg_exact`, and `rgmin_minimize_scg` now apply a positive finite `Control::maxmove` to every trial step, including retries after non-finite values.
  Bounded steps compare their measured change with the damped model at the shortened step; zero, negative, infinite, and NaN caps remain unbounded.
- `rgmin_minimize_hess_opts`, `rgmin_minimize_hvp_opts`,
  `rgmin_minimize_eindir` and `rgmin_minimize_scg_with_options` return
  `RGMIN_INVALID_PARAMETER` when the initial `x` is not finite, as
  `rgmin_minimize` does. A block tensor import such as the seed of
  `rgmin_lowest_eigenpairs` rejects a DLPack version other than 1.0 with the
  same status.
- `slq_logdet_hutchpp` no longer decides whether a Hutch++ sketch vector joins the trace subspace with an absolute `1e-14` cutoff. The residual `(A - M_cv) s` is now compared with `1e-12` times the larger of `||A s||` and `||M_cv s||`, so rescaling the operator `A -> c * A` keeps the same sketch vectors. At `c <= 1e-16` the old cutoff emptied the subspace and inflated the standard error, and at `c = 1e16` it promoted roundoff left by an exactly cancelling control variate into the subspace. A sketch whose operator scale is zero is dropped, and one whose scale is not finite is refused with an error.
- `slq_logdet_hutchpp` now drops a Hutch++ sketch vector that lies in the deflated subspace. When projecting out the kernel and deflated pairs left at most `1e-12` of the vector's norm, the remainder was kept and the power iteration normalised that roundoff into a basis vector of the trace subspace. The vector is now discarded, as the stochastic probes already do.

## [0.7.0] - 2026-11-22

### Changed

- No separate release notes were built for this tag. Its news fragments were collected into the 0.8.0 section above.

## [0.6.0] - 2026-11-13

### Added

- `Report::grad` is the gradient that `Report::grad_norm` measures. Sessions fill it, and one-shot drivers leave it `None`.
- The combined C surface is ABI minor 40. Minor 37 is linesearch, 38 is `rgmin_lbfgs_direction`, and 39 is `rgmin_lowest_eigenpairs`. The symbols new at 40 are the 0.5.2 C functions develop did not have, including `rgmin_minimize_scg_with_options` and `rgmin_solver_set_objective_roundoff`. `rgmin_control_t` gains `noise_eps` and `noise_c`. `rgmin_report_t` gains `stop`.
- `rgmin_minimize_scg_with_options` takes an explicit SCG step rule. Null options and `RGMIN_SCG_ABSOLUTE_INFINITY` keep the absolute infinity-norm rule. `RGMIN_SCG_RELATIVE_EUCLIDEAN` stops on `||alpha d||_2 < tol_sol * (1 + ||x||_2)`. `Solver::set_objective_roundoff` sets the relative value window of a Euclidean Wolfe search. A positive window can accept a rise inside that window and stop at a stationary point that the strict test refuses.
- `Lbfgs::ftol` turns on the relative-decrease stop of L-BFGS-B.
  A line-search step that passes the test ends `minimize`,
  `minimize_watched` and `minimize_recognized`.
  A step from `f_k` to `f_{k+1}` passes when `f_k - f_{k+1}` is at most
  `ftol` times the largest of `|f_k|`, `|f_{k+1}|` and 1.
  The default of zero turns the test off, so a default `Lbfgs` takes the
  same steps as before.
  `LBFGSB_FTOL` is the SciPy default, `LBFGSB_FACTR` (1e7) times the
  machine epsilon.
  On a 38-atom Lennard-Jones cluster from a jittered grid, `LBFGSB_FTOL`
  cuts the evaluations of a default `Lbfgs` from 415 to 316 and leaves the
  largest gradient component at 3.4e-3.
  `cargo run --release --example lbfgs_ftol` prints these runs. ([#8](https://github.com/OmniPotentRPC/rgmin/issues/8))
- `Lbfgs::minimize_on` and `Lbfgs::minimize_box_on` offer each accepted iterate to a callback as the iteration, the value, and the coordinates.
  Returning false ends the run at that point, as `minimize_watched` does.
  A caller can project those coordinates, a bond length or a height above a slab, without the solver storing that map.
  `minimize_watched` and `minimize_box_watched` keep their two-argument callbacks and call these methods.
  A start outside the box is clipped before the first `minimize_box_on` call. ([#15](https://github.com/OmniPotentRPC/rgmin/issues/15))
- Opt-in steps beside the eOn cap: per-atom-only CG, a quasi-Newton step that keeps its direction under the per-atom cap, a compact trust-region solve, a curvature gate on the exponential preconditioner, and a sparse Lindh model Hessian.
  None of them replaces the default. The cap stays the eOn client step.
- The Lindh model Hessian is built from a linked cell list and applied with Jacobi-preconditioned CG, so the factor is not refused above 700 atoms.
  It stays opt-in. On the held-out set it does not win every problem in the same basin as the eOn cap.
- The `strong_scale` example, behind the `par` feature, measures CPU
  strong scaling on one fixed FCC Morse crystal.
  It runs L-BFGS (m = 10) under the strong Wolfe search, and FIRE 2.0
  with the Guenole 2020 preset and a 0.2 Angstrom per-atom cap, on
  1, 2, 4, ... threads up to the physical cores.
  The CSV lists the hardware, threads, N, median wall time, force calls,
  iterations, final gradient norm, the largest coordinate deviation from
  1 thread, and the parallel efficiency.
  An untimed solve per pool checks that every L-BFGS step ran the line
  search and met the strong Wolfe conditions.
  CI runs a short smoke of it.
- The maturin package under `python/` builds `BFGS`, `LBFGS` and `FIRE` as ASE `Optimizer` subclasses.
  `LBFGS` uses ASE's length control unless `eon_cap=True`.
  The nanobind `rgmin.ase` classes released in 0.4.0 are unchanged.
- `Control::stop_norm` selects the norm that a `Solver` session compares to `gtol`.
  It defaults to `StopNorm::Two`, so a default `Control` stops where it did.
  `Solver::set_stop_norm` still replaces it on a live session.
  `StopNorm::Rms` is `||g||_2 / sqrt(n)`, the `rms` convergence metric of eOn.
  `Report::stop_norm` names the norm of `Report::grad_norm`, and drivers that run no session report `StopNorm::Two`.
  C: `RGMIN_STOP_NORM_RMS` is 3 and `XTS_STOP_NORM_RMS` aliases it, at `abi_minor` 32.
- `Lbfgs::approx_wolfe` is an opt-in approximate Wolfe test for the rounding floor.
  A positive value accepts a trial within that fraction of `abs(f)` of the start of a strong Wolfe search when the strong curvature test holds.
  Zero, the default, keeps the strict search.
  The eOn cap does not consult it. `LbfgsStep::Wolfe` and `Lbfgs::minimize_box` do.
- `Lbfgs::builder` sets the memory, the tolerance, and the step rule.
  `Lbfgs::capped` and `Lbfgs::scaled` select the strong Wolfe search when the cap is not a positive finite length.
- `LbfgsPairs::push_rho` stores a pair with the caller's `rho` in place of `1 / (s · y)`, for an L-BFGS direction with a caller-supplied `H0`. The pair passes the curvature gate of `LbfgsPairs::push` and `Lbfgs::record` first, and a `rho` that is not finite and positive is declined, so a pair with non-positive curvature never enters the two-loop. `LbfgsPairs`, `Lbfgs::two_loop` and the eOn capped step share one two-loop, so the direction from a capped session's pairs is that session's step bit for bit. C: `rgmin_lbfgs_pairs_push_rho`, ABI minor 43. `rgmin_lbfgs_direction` keeps its signature and minor 38. C++: `rgmin::LbfgsPairs::push_rho`. Python: `LbfgsPairs.push(s, y, rho=None)`.
- `LbfgsPairs`, `lbfgs_direction`, and `Lbfgs::two_loop_h0` return the L-BFGS direction `-H g` from stored `(s, y)` pairs and a caller-supplied initial inverse Hessian. `H0` is a scalar, a diagonal, or a callback that applies `H0` to one vector. The call does not evaluate an objective. A scalar `H0` equal to the factor `Lbfgs::two_loop` multiplies by matches that direction bit for bit. An empty memory returns `-H0 g`. C: `rgmin_lbfgs_pairs_create`, `rgmin_lbfgs_direction`, and the xts aliases. C++: `rgmin::LbfgsPairs`. Python: `LbfgsPairs`, with `H0` a float, a NumPy array, or a callable. ABI minor 38.
- `LbfgsStep::Capped` drops the L-BFGS line search and shortens each two-loop step to a per-atom cap.
  The initial inverse Hessian stays the Nocedal-Wright scale `(s·y)/(y·y)`.
  `Solver::set_lbfgs_step` installs the rule, and `rgmin_solver_set_lbfgs_capped` is the C entry.
  `abi_minor` 33.
- `ManifoldKind::Product` is the weighted Riemannian product of other kinds, with the metric `g = sum_i w_i g_i` for weights `w_i > 0`.
  `ManifoldKind::product` builds it from `ProductFactor` values, each a kind, a packed length and a weight, and `ManifoldKind::power` is manopt's `powermanifold`; `Solver::set_product` and `Solver::set_power` select them.
  Projection, retraction, transport, exponential, logarithm and parallel transport act per factor, a factor's gradient and Hessian are divided by its weight, and the distance is `sqrt(sum_i w_i d_i^2)`.
  A session steps a weighted product in the chart `z_i = sqrt(w_i) x_i`, so steepest descent, L-BFGS and the Newton-CG trust region run on it unchanged, and the iterates do not depend on the unit of a factor whose weight carries that unit.
  The exponential preconditioner, the Lindh model, `set_project_rigid` and the HiGHS box read raw coordinates and return `Error::ProductChart` on such a product.
  `MwRigid` and `RigidQuotient` factors project with the session's masses and periodic flag.
  `explanation/product-manifold` derives the geometry and compares it with manopt, Manopt.jl and Manifolds.jl, pymanopt and geomstats.
- `ManifoldKind::sphere_within(basis)` is the unit sphere of the span of the rows of `basis`, and `ManifoldKind::sphere_excluding(basis)` the unit sphere orthogonal to them, such as a unit normal that leaves a centre of mass in place.
  Both are `SubspaceSphere`, with the projection `P_U - x x^T`, the metric-projection retraction, and the sphere's exponential, logarithm, distance, parallel transport and Hessian.
  `Error::SubspaceBasis` reports an empty, non-finite or dependent basis, or excluded rows that span the whole space.
- `Manifold` gains manopt's `inner`, `norm`, `ehess2rhess`, `exp`, `log`, `dist`, `parallel_transport`, `parallel_transport_along`, `transport_is_isometric` and `typical_dist`.
  Their defaults keep every kind as it was: the Euclidean metric, and `None` where no closed form is supplied.
  Every kind but the multinomial and rigid kinds supplies its Riemannian Hessian, the sphere family, SO(3), SE(3), `Positive` and the linear kinds also their geodesics, and `Positive`, `Spd` and the doubly stochastic kinds expose the metrics their `egrad2rgrad` already used, as does the trait implementation of `RiemannianManifold`.
  `reference/product-manifold` lists what each kind supplies.
- `ProductFactor::with_metric` gives a factor a caller's `TangentMetric` `G_x`, self-adjoint and positive definite on each tangent space, so that its part of the product metric is `w g(u, G_x v)`.
  `egrad2rgrad` returns the factor's gradient times `(w G_x)^{-1}`, and `minimize_rtr` then has the iterates of manopt's truncated CG preconditioned by `(w G_x)^{-1}`.
  Such a product has no exponential, logarithm, distance or parallel transport, and sessions refuse it with `Error::ProductTangentMetric`.
- `RiemannianManifold` is a Stiefel manifold `St(n, p)` with a QR or polar retraction, an SPD cone `SPD(p)` under the affine-invariant or log-Euclidean metric, or a product of them.
  Each has projection, Riemannian gradient, retraction, exponential, SPD logarithm, transport, inner product and one gradient step on caller-owned column-major buffers.
  C: `rgmin_manifold_handle_t` and the `rgmin_manifold_*` functions, ABI minor 41.
  The C++ wrapper is `rgmin::Manifold`, and `xts_manifold_*` aliases the C entries.
  Python: `rgmin.Stiefel`, `rgmin.SPD` and `rgmin.Product` on NumPy arrays.
  `examples/tutorial_manifold_fit.py` is run in CI.
- `Solver::set_lbfgs_trust_radius` truncates the L-BFGS ray and updates the radius by Burdakov's Algorithm 1.
  It is off by default. `set_lbfgs_trust` stays the eOn Newton-model radius.
  The capped step stays the default until the radius is on, and the eOn fast path does not skip it.
  C: `rgmin_solver_set_lbfgs_trust` and `rgmin_solver_lbfgs_trust_radius`, ABI minor 45.
- `Stepper::step` is the one-iteration seam a host such as rgsaddle calls on `Solver`.
  `FireConfig::ase` is the ASE FIRE parameter set, and `Solver::set_fire_config` installs it.
- `SuppliedSearch` and `rgmin_linesearch` take a caller-supplied energy and gradient.
  The search does not call an objective. Its trials match `LineSearch::search`.
  ABI minor 37.
- `benches/ase_h2h.py` compares ASE 3.29 LBFGS, FIRE and BFGSLineSearch with rgmin capped L-BFGS, Wolfe L-BFGS, the geometry step and FIRE 2.0.
  Every arm uses fmax 0.01 and maxstep 0.2 on the same LJ7, LJ13, LJ38 and Morse Pt256 starts.
  The table is `benches/ase_h2h/results.md`.
- `lammps/` builds `min_style rgmin`, a LAMMPS plugin (`plugin load`, LAMMPS 22Jul2025 or later) that runs the rgmin `lbfgs`, `fire`, `fire2`, `sd` and `bb` sessions through the C ABI.
  `minimize etol ftol maxiter maxeval` keeps its meaning: `ftol` is the force norm of `min_modify norm` over the full force after fixes, and `etol` is the relative energy test of `min_style cg`.
  `min_modify method`, `memory`, `trust`, `linesearch`, `accept` and `istep` select and tune the session, and `dmax` is the per-atom step cap.
  `fix box/relax`, per-atom extra degrees of freedom and unknown keywords stop with an error.
  Under MPI every rank runs the same session on the full coordinate vector, and 1, 2 and 4 ranks take the same steps.
  `howto/lammps-migration` and `reference/lammps-min-style` document the plugin, and `benches/lammps_minstyle.py` compares it with `cg`, `sd`, `fire` and `quickmin`.
- `lowest_eigenpairs` is block LOBPCG for the k lowest eigenpairs of a symmetric Hessian product (Knyazev 2001).
  The seed is an n-by-k block. Each pair carries its residual and whether that residual met the tolerance.
  `k = 0`, `k` above the dimension, and a non-finite value or product return an error.
  C: `rgmin_lowest_eigenpairs`, `rgmin_eigenpair_t`, and `rgmin_eigen_options_t`.
  The C++ wrapper is `rgmin::lowest_eigenpairs`, and `xts_lowest_eigenpairs` aliases the C entry.
  `rgmin_lowest_eigenpairs` is ABI minor 39. `rgmin_lbfgs_direction` stays 38.
- `rgmin.lowest_eigenpairs` is the Python binding of block LOBPCG.
  It takes a Hessian-vector callable and a seed block and returns NumPy arrays.
  A pair that misses the tolerance raises `RuntimeError`.
  `examples/tutorial_lowest_eigenpairs.py` is run in CI.
- `rgmin.optimize` is a drop-in for `ase.optimize` on the maturin session.
  `BFGS`, `LBFGS`, `LBFGSLineSearch`, `FIRE` and `FIRE2` take ASE's constructor arguments and drive `self.optimizable`, so cell filters and `FixAtoms`, `FixedLine`, `FixCartesian` and `FixedPlane` work.
  The other gradient methods of `Session` have ASE-style classes. Importing `rgmin` does not import ASE.
  `Session` takes `h0`, `maxmove`, `preset`, `abc`, `accept` and `istep`, and can `push_pair`, `forget` and report `pair_count` and `steps`.
  `Adam` takes `learning_rate` (default 0.02) as its step scale.
  A restart file replays the recorded evaluations into a fresh session.
- `rgmin_last_error_message` is the borrowed string `rgmin_last_error` already returns.
  `rgmin_solver_dim` and `rgmin_solver_steps` read a const session, including a null one as zero.
  The C++ `Method` names `EonCg` and `PolakRibierePlus`. ABI minor 36.
- `rgmin_lowest_eigenpairs_ex` reports each pair's residual `||Hv − θv||` and a converged flag, and takes an optional preconditioner callback. A null preconditioner is the identity and matches `rgmin_lowest_eigenpairs` bit for bit. `rgmin_eigenpair_t` keeps the minor-39 layout. Python `lowest_eigenpairs` returns residuals and converged flags. `strict=False` returns those flags instead of raising `RuntimeError`. `precond` is a callable on an `(n, m)` block. ABI minor 42. Minor 40 is the union with the 0.5.2 C surface, and 41 is the manifold API.
- `rgmin_solver_set_power(solver, factor, block, count)` is `Solver::set_power` for the manifold tokens without shape parameters.
  `xts.h` aliases it and `rgmin::Solver::set_power` wraps it. `abi_minor` 44.
  Weighted products, subspace spheres, tangent metrics and gauges stay Rust only.
- `rtr::minimize_rtr_gauged` calls a gauge after every accepted step: a map to another representation of the same point, such as the pivot of a plane moved along the plane.
  The step is accepted on the value before the move, and the moved point is evaluated afresh.
  `Solver::run_gauged` calls the gauge before every session step but the first and rebases the session when it moves the point.
- `rtr::minimize_rtr` is the Riemannian trust region of Absil, Baker and Gallivan with Steihaug-Toint truncated CG, measured in `Manifold::inner`.
  Its Hessian action is `ehess2rhess`, Weingarten term included, where the kind supplies one, and the projected Euclidean action otherwise.
  `RtrOptions` takes the defaults of manopt's `trustregions`, and `RtrMin` returns the point, the value, the gradient norm and the outer, accepted and inner iteration counts.
  `rtr::truncated_cg_riemannian` is one inner solve in the manifold metric, for a caller that accepts or rejects steps itself with `RtrRadius`.
  `truncated_cg_projected` keeps the Euclidean inner product.
- `scripts/check_changelog.py` fails when `docs/newsfragments/` holds a fragment and the Unreleased section of `CHANGELOG.md` or `docs/orgmode/changelog.org` also holds a line.
  A file there whose type `towncrier.toml` does not name fails the same way.
  `towncrier build --draft` renders the fragments and changes no file.
- `towncrier.toml` reads the fragments in `docs/newsfragments/` again.
  `towncrier build` writes them into `CHANGELOG.md` under the Unreleased
  heading, above the newest release, with the six section types of Keep a
  Changelog.
- FIRE 2.0 stops when consecutive non-positive-power steps exceed
  `vdfmax`. The published schedule uses 2000, from Table 1 of Comput.
  Mater. Sci. 175 (2020) 109584. The stopping step does not move.

### Changed

- `rgmin_solver_create` opens a session with `RGMIN_ACCEPT_ENERGY`. In 0.5 it opened with `RGMIN_ACCEPT_NONE`. The Rust `Solver::new` default stays `Accept::None`. The default L-BFGS step is the eOn cap and runs no energy test under either policy, and line searches take the same value window under both. Under the energy policy a step that is not line-searched (BB, the Hessian steps) backtracks on a rise above 1e-8, a non-positive `istep` opens steepest descent, unpreconditioned nonlinear CG, BFGS, SR1, SR2 and BB with a unit-length step, and BFGS, SR1 and SR2 rescale their first step. To keep the 0.5 behaviour, call `rgmin_solver_set_accept(s, RGMIN_ACCEPT_NONE)` after `rgmin_solver_create`. The C++ `rgmin::Solver` follows the C default unless its configuration sets `accept`.
- A negative `maxmove` on `rgmin_control_t` leaves every step cap off, including the default per-atom cap. Zero keeps the defaults. A positive value is the Euclidean cap.
- SCG reductions stay in plain left-to-right order (`dot_ordered`), as released in 0.5.2. A positive finite `maxmove` also bounds every SCG trial. Other values leave that step unbounded.
- One-shot `minimize_method` keeps the line search the caller passes for L-BFGS, and `rgmin_minimize` keeps its Brent search.
- An interior point skips the bounds clip, and a Euclidean session keeps the gradient it already owns.
  Polak-Ribiere forms `g · (g - g_old)` in the dot product.
  A backtracking line search keeps its lowest trial without copying that vector.
  Both FIRE kinds build the post-step force, and only FIRE 1.0 mixes it.
  L-BFGS reuses the curvature dots stored with each pair.
  The Morse-chain iterates are unchanged.
- Every public configuration type is `#[non_exhaustive]` with chainable `with_*` setters, one per field, so a knob added later is not a breaking change.
  `Control`, `NoiseFloor`, `EigenParams`, `ScgParams`, `ScgOptions`, `HighsOptions`, `HighsStep`, `ExpParams`, `LindhParams`, `FfParams`, `SlepcParams`, `EigenExaParams`, `DlaFutureParams`, `ElpaParams`, `EonCg`, `QuickMinOptions`, `FireConfig`, `TrustRegion`, `IrcTrust`, `RtrRadius`, `LindhSpec` and `Report` are built from `default()` or a named constructor (`NoiseFloor::new`, `TrustRegion::new`, `IrcTrust::new`, `RtrRadius::new`, `LindhSpec::new`, `FireConfig::ase`, `Report::new`); a struct literal outside the crate no longer compiles.
  A setter for an `Option` field takes `impl Into<Option<T>>`: `Control::default().with_maxmove(0.2)` is `Some(0.2)`.
  The result types (`LowestMode`, `Eigenpair`, `Eigenpairs`, `RestrictedStep`, `TcgResult`, `EonCgReport`, `LineOutcome`, `NoiseEstimate`, `ValueGradientNoise`, `Ode12rVerdict`, `ConstraintReport`, `ElpaSpectrum`) are non-exhaustive as well.
  The parameterised variants of `Method`, `LineSearch`, `LbfgsStep`, `Restart` and `Conjugacy::Hybrid` are non-exhaustive; build them with `Method::lbfgs_with_memory`, `Method::diis_with_memory`, `Method::fire`, `Method::newton`, `Method::nlcg_with_restart`, `Method::adam_with`, `Method::pso_with`, `LineSearch::brent` / `backtracking` / `goldstein` / `wolfe`, `LbfgsStep::capped` / `scaled`, `Restart::njws_at` / `powell_at` and `Conjugacy::hybrid`, and match them with `..`.
  `LbfgsStep::default()` is still the eOn cap at `EON_MAX_MOVE`.
  Fallible entry points return `rgmin::Result`: `fire2_displacement` and `fire2_displacement_metric` stall with `Error::FireStalled` (the `Fire2Stalled` type is gone), `StiefelNp::new`, `Grassmann::new` and `Unitary::new` refuse a shape with `Error::ManifoldShape`, and `Vector::try_on` refuses a device with `Error::UnsupportedDevice` (the `UnsupportedDevice` type is gone).
  The how-to "Configure a solver" documents the pattern.
- L-BFGS no longer line-searches by default.
  The default step is the eOn cap: the longest atom moves at most `EON_MAX_MOVE` (0.2), the initial inverse Hessian is the Nocedal-Wright scale `(s·y)/(y·y)`, pairs are kept when the step is shortened, and a direction that is not descent clears the memory.
  `LbfgsStep::Wolfe` and `rgmin_solver_set_lbfgs_wolfe` opt into the strong Wolfe search.
  A non-positive cap passed to `rgmin_solver_set_lbfgs_capped` restores 0.2.
  `abi_minor` 34.
- The contributing guide asks for a towncrier fragment instead of an edit
  to `CHANGELOG.md`, and names the fragment types.
  It lists the clippy commands that CI runs with warnings denied on Rust
  1.88.0 and stable.

  The Unreleased sections stay empty, and `scripts/check_changelog.py` fails when a fragment is paired with an Unreleased line.
- The default L-BFGS step is the eOn line-search-free cap.
  The first step probes curvature over 0.01.
  A proposal at least as long as the cap clears the memory and steps along `H0` times the force.
  `LbfgsStep::Scaled` keeps the shorten-and-retain rule.
  FIRE 1.0 treats a zero power as downhill.
- The optional `readcon` feature takes readcon-core `=0.17.1` from crates.io instead of git `694e808`. The published crate's manifest matches that commit's, and the library sources the feature compiles are the same; the files that differ are behind readcon-core's `parallel` and `python` features, its tests, and its docs. A crate that depends on rgmin and on rgsaddle, which takes readcon-core from crates.io, now resolves a single readcon-core.
- The session sample of the quickstart runs the `Solver` until the
  gradient norm drops below 1e-4, with `Accept::Energy`.
  It used to take one step and check only that the energy was finite.
  The list of manifolds moved out of the tutorial into a link to the
  manifolds how-to.
- `Control` and `Report` each gain a public `stop_norm` field, and `StopNorm` gains the `Rms` variant.
  Set it with `Control::with_stop_norm`; an exhaustive `match` on `StopNorm` needs an `Rms` arm.
- `ManifoldKind` is no longer `Copy`, since a product and a subspace sphere share their geometry through an `Arc`; clone it where a copy was implied.
  `stiefel_p` and `as_str` take `&self`, and the new `Product` and `SubspaceSphere` variants extend exhaustive matches on the kind.

### Fixed

- A Wolfe L-BFGS session with an explicit per-atom cap took the geometry step even after `set_geometry_step(false)`.
  Its energy window could accept a rise, so the step met neither strong Wolfe condition.
  Off now keeps the strong Wolfe search, with the cap scaling each trial.
  Unset, the combination is still the geometry step.
- A backtracking or Goldstein `LineSearch` that ran out of trials returned its best point with the step length of its last trial.
  It now reports the step that produced that point.
- An L-BFGS session step whose own pair failed the curvature test also dropped the pair before it.
  It now keeps that pair.
- `minimize_scg`, `minimize_scg_exact` and `rgmin_minimize_scg` bound every trial step by a positive finite `Control::maxmove`, as that field documents.
  Before, scaled conjugate gradient (SCG) ignored it.
  The bound applies at the first trial and at each retry after a non-finite value.
  Zero, negative, infinite and NaN values leave SCG unbounded.
  Runs whose bound never binds give the same reports as before.
  The comparison ratio of a bounded step divides by the damped model's change at that step, as in Nocedal and Wright eq. 4.4.
  A short step therefore no longer halves the damping on an agreement as low as 0.375.
  The page `explanation/step-bounds` derives the ratio and sets out what can and cannot fix the size of a bound on log-hyperparameters.
- How-to samples that did not compile now do.
  The manifold sample defines its objective.
  The HiGHS sample fills the rest of `HighsStep` from `Default`.
  The intrinsic reaction coordinate (IRC) sample imports only what it uses.
  The C++ sample calls `rgmin::minimize_fn` from `rgmin/optimize.hpp`.
  The C samples include `rgmin.h`.
- `cargo cinstall` installs the hand-written `include/rgmin.h` and `dlpack/dlpack.h`.
  The header compiles as C and as C++.
  Version macros are `RGMIN_H_MAJOR`, `RGMIN_H_MINOR`, and `RGMIN_H_PATCH`.
  `HighsInt` stays out of the public header.
  Continuous integration (CI) installs into a prefix and compiles a C program and a C++ program against that header and the `rgmin` pkg-config file.
- The docs index and `reference/architecture` define the hourglass and its waist, the C ABI that C and C++ callers go through.
  A figure that `docs/figures/architecture/draw_hourglass.py` draws from the headers and `src/ffi.rs` replaces the old text diagram.
  The page gives the ABI version from `include/rgmin.h`, 1.29 with layout revision 4, instead of 1.9 with revision 2.
- The code of conduct, the security policy and the docs index name a contact, and the index links the issue tracker.
- A non-finite value or gradient is a refused answer in every line search and acceptance test.
  It never counts as a decrease.
  Every comparison against NaN is false, and `-inf` passes Armijo.
  Before this fix, `Lbfgs::minimize` doubled its step into an unanswered region and could accept a NaN or `-inf` value as the minimum.
  Now the strong Wolfe zoom bisects back.
  A non-finite start ends `Lbfgs::minimize`, `minimize_watched` and `minimize_recognized` at `x0` with value `+inf` after one evaluation.
  Before, they probed along a NaN direction.
  Brent, backtracking, Goldstein and Wolfe `LineSearch` searches score such a trial `+inf`.
  Given a non-finite start or direction, they return the start without probing.
  These methods return `Error::Oracle` when the start is not finite: steepest descent, nonlinear CG, Broyden-Fletcher-Goldfarb-Shanno (BFGS), L-BFGS, SR1, SR2 and Adam.
  So does a `Solver` step for every first-order method, BB and the fast inertial relaxation engine (FIRE) included.
  Energy and nonmonotone acceptance require a finite trial.
  A flat FIRE trial with no answer halves toward the start up to ten times, inside the clip box.
  FIRE, when no halving answers, and the geometry L-BFGS fallback return `Error::Oracle` instead of stepping into a non-finite answer.
  They leave `x`, the FIRE integrator and the L-BFGS curvature as they were, so a retry probes the same trial.
  Through the C ABI these errors arrive as `RGMIN_INTERNAL_ERROR` with no NaN or clipped-to-the-bound coordinate sent to the callback.
- An L-BFGS `Solver` step under `Accept::None` records the caller's move as a curvature pair before its one trial.
  A non-finite trial now takes that pair back, so the memory is as it was when the step returns `Error::Oracle`.
  Before, each retry from the moved point recorded the same pair again.
- The contributing page now gives the docs export command that the workflow runs, `cd docs && emacs --batch -l export.el`.
  Of the two commands it gave before, one failed and the other wrote nothing.
- On a curved manifold kind, a `Solver` step caps the tangent step and then retracts it, so every point it evaluates lies on the set.
  Before, the acceptance trial retracted, capped the chord and clipped, and then scored that point off the set.
  On the unit sphere with a 0.1 cap, steepest descent evaluated points 3.4e-2 off it, FIRE 6.2e-2 and FIRE 2.0 6.0e-3.
  A retraction that moves farther than the cap shrinks the step and retracts again, so a step on the positive orthant keeps the cap.
  A trial that the box clip would move is refused before the oracle sees it.
  FIRE and the FIRE 2.0 rollback use the same order.
  Dogleg on a curved kind steps in the tangent space, on the Hessian in an orthonormal basis of the tangent space, and its ratio compares the energy at the retracted point with that model.
  Before, it accepted `x + p` with no retraction, 0.113 off the sphere for `f = -x_3 + |x|^2 / 2`.
  On a curved kind the session no longer retracts and evaluates again after the step, except after the L-BFGS line search.
  Steepest descent on the sphere takes one oracle call per step instead of two.
  `Error::OffManifold` reports a FIRE step with no trial inside the box and the cap, and the C ABI returns it as `RGMIN_INVALID_PARAMETER`.
  Flat kinds keep the old order and the old numbers.
- On a curved manifold kind, Newton-CG and Newton-PCG retract their trust-region step, so every point the objective sees lies on the set.
  Before, they took `x + p`, and on the unit sphere with a 0.1 cap the worst evaluated point was 1.1e-1 off it.
  CG now runs on the model `P H P + (I - P)` for the tangent projection `P` of the kind, and flat kinds keep `x + p`.
  Where `P` is orthogonal, as on every curved kind but the three multinomial kinds, dogleg solves the same model.
- On a curved manifold kind, a `fire2` session projects its secant velocity onto the tangent space at the new point.
  Before, the normal part of that velocity reached 5.0e-2 of the speed on the unit sphere with a 0.1 cap.
- The cyclic Jacobi eigensolver no longer squares a rotation parameter `theta` above `1 / eps`, with eps the machine epsilon.
  Above that bound, the solver takes the tangent `t = 1 / (2 theta)`, the limit of the full formula.
  The Linear Algebra Package (LAPACK) takes the same branch in its one-sided Jacobi routines.
  The transition-state Broyden-Fletcher-Goldfarb-Shanno (TS-BFGS) update and the rational function optimization (RFO) step call this solver.
  An off-diagonal entry below about 3.7e-155 times its diagonal gap made `theta^2` overflow.
  With overflow trapped, the host stopped with the floating-point exception signal (SIGFPE); with the trap masked, the solver skipped the rotation.
  Every result that was finite before is unchanged.
- The Exp pair weight and the μ sine probe call `libm` `exp` and
  `sin`. The host math library does not agree between x86_64 and
  aarch64. A hash of those `f64` bits is locked in the test.
- A `Control::maxmove` or `Solver::set_maxmove` value that is not a positive finite length is no Euclidean cap on every path that reads it: the dogleg, Newton-CG and Newton-PCG trust ceilings in a session and in `minimize_method_hess`, `minimize_method_hvp` and `minimize_newton_cg`, the constrained trust step and clips, the FIRE fill of `Solver::run_fill`, and every step clip. Before, such a value pinned the session trust ceiling at the current radius, so the radius never grew, and pinned the `minimize_newton_cg` ceiling at its radius floor. `-inf` broke the constrained runs of steepest descent, nonlinear CG and QuickMin. The FIRE fill scaled a step by `cap / |step|`, so a negative cap reversed it and the run climbed, from 30.1 to 125 in six steps under `-1`. A negative or infinite value still turns the default per-atom cap off, and zero and NaN still keep it. The C `rgmin_solver_set_maxmove` reaches the same session paths and is fixed with them. The C signatures are unchanged.
- A zero iteration budget (`maxiter = 0`) now judges the start it was given. `Solver::run`, the `minimize_*` one-shots, `rgmin_minimize`, `rgmin_minimize_hess`, `rgmin_minimize_hvp`, `rgmin_minimize_eindir` and Python `minimize` evaluate `x` once, take no step, and report that value and gradient norm with `Tolerance` below `gtol`, `NoiseFloor` under the noise floor, else `Budget`. Before, `Solver::run` and Python `minimize` reported value 0 and gradient norm 0 (`Solver::run` with `Tolerance`) without an evaluation, and the FIRE, BB, QuickMin, ODE12r, DIIS, Newton-CG and dogleg one-shots reported `Budget` with an infinite gradient norm even at a stationary start. A positive budget also changed: `Solver::run` reports `Budget` instead of `Iterating` when it runs out, and `Solver::run` and those one-shots end on a step's `NoiseFloor` instead of stepping past it. The eOn CG report reads `converged` from the gradient it returns. `rgmin_minimize_scg` keeps `maxiter = 0` as no limit. The C signatures are unchanged.
- An L-BFGS session driven by the caller's own `Solver::step` loop (C `rgmin_solver_step`, `rgmin_solver_step_fg`, Python `Solver.step`) with no iteration budget (`maxiter = 0`) stops on a plateau the objective cannot resolve. After `max(n, 2)` consecutive accepted steps that move `x`, keep the value inside the objective roundoff window (`set_objective_roundoff`, else four epsilon relative) and keep the gradient norm within `sqrt(eps)` relative of the first of them while it is still at or above `gtol`, the step reports `Status::StepTolerance` (C `RGMIN_STOP_STEP_TOLERANCE`). Before, such a fit reported `Iterating` forever: on the default capped eOn step and on the strong Wolfe opt-in, whose approximate Wolfe test accepts steps of about `1e-10` with no measurable decrease. A single flat step, such as an overshoot, does not stop the fit. A positive `maxiter` reports what it did before, and `Solver::run`, `minimize_lbfgs` and the C and Python one-shots still read `maxiter = 0` as no steps. The C signature is unchanged.
- An ODE12r session step that no cap or bound shortened is judged at its own length `h`, and the next trial starts from the length the controller chose.
  Before, the session recomputed the taken length as `h |x' - x| / |dx|` for every move, and that ratio rounds to a few ulps below `h` about as often as not.
  An accepted move that rounded short then took the capped-move floor, so the next trial reused `h` in place of the shorter line-search or error-controlled length.
  Whether a step was floored depended on rounding alone: a change in the last bits of the forces, such as the libm Exp weight, moved the step count of a run.
  A capped or clipped move is judged and floored as before.
- An unconstrained Newton-CG or Newton-PCG `Solver::run` ends with the Riemannian gradient in its report.
  It reported the Euclidean gradient that its difference products keep, so on a curved manifold a run that stopped on a vanishing Riemannian gradient reported the normal part of the Euclidean one.
- Links between docs pages and links to the Lean proofs open on the built
  site.
  They were `file:` links, which the export turns into links to `.rst`
  files that the site does not serve.
  Links between pages are now `:doc:` roles, and the Lean links go to the
  files on GitHub.
- SCG with no iteration budget (`maxiter = 0`) stops on a flat plateau. After `max(n, 2)` consecutive accepted steps whose objective change passes `tol_func` and whose gradient norm never falls below its value at the first of them, it returns `Status::StepTolerance` (C `RGMIN_STOP_STEP_TOLERANCE`), or `Tolerance` or `NoiseFloor` when the gradient qualifies for those. Before, such a fit ran until `lambda_limit` and reported a gradient error, and it never returned when `lambda_limit` was at or above the internal damping cap of `1e100`. A single flat step, such as a Newton overshoot to a point of equal value, does not stop the fit. Fits with a positive `maxiter` follow the same trajectory as before. The C signature is unchanged.
- The FIRE fill step cap folds atom distances with iterators instead of an indexed `f64::max` loop.
  rustc 1.93 and 1.94 (LLVM 21) segfault in LoopVectorizePass on that indexed loop, so `cargo build --release` failed there.
  A non-positive or non-finite cap still leaves the trial alone.
  The rescaled coordinates match the indexed loops bit for bit.
- The table of manifold tokens in the manifolds how-to renders again.
  One row was a character short, so Sphinx dropped the whole table.
  The table now lists every token that the Org page lists, `Positive`
  included.
- The user docs describe the 0.6.0 code.
  L-BFGS takes the eOn step by default, with a per-atom cap and no line search, and `LbfgsStep::Wolfe` opts into the strong Wolfe search.
  A session's line search defaults to strong Wolfe for the methods that use one.
  The install guide covers crates.io, git, cargo-c, Meson, both Python packages and the LAMMPS plugin, and its commands run as written.
  The README, the reference pages and the contributing guide give the current ABI minor, methods, manifold kinds and CI rows.
  The LAMMPS benchmark table names the commit and crate version it was measured at.
  The Sphinx and rustdoc builds pass with warnings as errors.
- `Lbfgs::minimize_box` honors `ftol`, the same relative-decrease stop as `minimize`.
  A short gradient, a NaN bound, an inverted bound, or a bound of the wrong length ends the call at `+inf` instead of panicking.
- `Solver::set_atom_maxmove` and the C `rgmin_solver_set_atom_maxmove` treat a non-finite value as no per-atom cap, the same as a non-positive one. Before, infinity was stored as the cap, so an L-BFGS session took it as its eOn per-atom cap and its next step failed with "capped L-BFGS: the cap is not positive" (C `RGMIN_INVALID_PARAMETER`); the session now falls back to 0.2, as it does for zero. The C++ `Solver::set_atom_maxmove` and the `atom_maxmove` and `maxstep` options of `SolverConfig` take the same call.
- `Solver::set_objective_roundoff` and `rgmin_solver_set_objective_roundoff` apply under every acceptance policy. The window used to hold only under `Accept::None`, so a C session, which opens with `RGMIN_ACCEPT_ENERGY`, dropped back to the four-epsilon window in its strong Wolfe search. A rise inside the configured window, such as `2^-24` at a value of 100 with a window of `1e-6`, was refused, and the step stayed at its start after the whole line-search budget. It is accepted again with two evaluations, as in 0.5. Manifold searches keep their own acceptance, and the `Accept::Energy` backtracking of a step that is not line-searched keeps its absolute `1e-8` rise. The C signature is unchanged.
- `cargo clippy --all-targets` with warnings denied passes on Rust 1.88.0 and 1.99.1.
  It passes for each feature set that CI tests: the defaults, `capi`, `highs`, and all features.
  Every fix keeps the solvers' behaviour, and no public signature changes.
- `lowest_eigenpair` returns the Lanczos `Result`.
  An empty seed is `Error::Dim` instead of a panic that claimed Lanczos was not linked.
- `minimize_eon_cg` treats an `EonCg::max_move` that is not a positive finite length as no cap: neither the scalar clip nor the per-atom cap applies, and a step along non-positive curvature has length `EON_MAX_MOVE`. Before, a zero `max_move` left the run at its start, `-inf` turned the first step into NaN, and a negative finite `max_move` flipped the sign of the step at each clip, so a model step shorter than `-max_move` went uphill and a longer one was capped at that length. A positive finite `max_move` takes the same steps as before.
- `rgmin_solver_set_highs_callback` compiles when `capi` and `highs` are both on. It wraps the callback and its `user` pointer in `HighsCallback::new`, and a NULL callback clears it. The C signature is unchanged. `examples/compare_highs.rs` and the `highs` C tests build again.

## [0.5.2] - 2026-10-25

### Fixed

- SCG reduces its dot products and norms in plain left-to-right order
  again, so its trajectory reproduces the reference C++ implementation to
  the parity tolerance; the fused SIMD kernels of 0.5.0 had moved the
  iterates by roundoff that grew along the trajectory.

## [0.5.1] - 2026-10-25

### Changed

- A negative `maxmove` on `rgmin_control_t` leaves every step cap off,
  including the default per-atom cap, so a one-shot minimizer or a session
  over hyperparameters or weights can opt out without a session call.
  Zero keeps the defaults and a positive value is the Euclidean cap, as
  before.

## [0.5.0] - 2026-10-25

### Added

- Steihaug-Toint Newton-CG as `Method::NewtonCg` (`newton-cg`) and
  `Method::NewtonPcg` (`newton-pcg`, a rank-16 Nyström preconditioner
  rebuilt at the current point). `Solver::step` and `step_hess` run it
  with a forward-difference product; `Solver::step_hvp` and
  `minimize_method_hvp` take an analytic `H v`. The session counts
  `gradient_calls` and `hvp_calls` separately, so a harness can charge
  `gradient_calls + hvp_calls` force evaluations on this path. The C
  ABI adds `RGMIN_NEWTON_CG`, `RGMIN_NEWTON_PCG`,
  `rgmin_method_from_name`, `rgmin_minimize_hvp`,
  `rgmin_solver_step_hvp`, `rgmin_solver_gradient_calls` and
  `rgmin_solver_hvp_calls`; `Method::from_name` / `as_str` parse and
  print every method token (`newton-cg` and `newton_cg` are the same).
  `abi_minor` 36.
- The capped Cartesian L-BFGS geometry step, `Solver::set_geometry_step`
  (`rgmin_solver_set_geometry_step`): eOn's L-BFGS with a
  finite-difference inverse curvature on a severely clipped start and
  `0.1 I` otherwise, `s·y / y·y` after that, a reset when curvature is
  negative, the step exceeds the per-atom cap or opposes the force, the
  probe clipped to the objective bounds, and an energy test with at
  most ten halvings before a short steepest step. An installed
  exponential preconditioner is that step's initial inverse Hessian and
  the metric of its fallbacks. The step is an explicit opt-in because
  every Cartesian session already carries the default per-atom cap; off,
  the cap only clips the two-loop trial and the NEB guards apply.
- `cargo cinstall --features capi` installs the hand-written
  `include/rgmin.h`, the C++ wrappers and `dlpack/dlpack.h`, with the
  `rgmin` pkg-config file. The header carries `RGMIN_H_MAJOR`,
  `RGMIN_H_MINOR` and `RGMIN_H_PATCH`, which `build.rs` checks against
  the crate version, and stays plain C (no `HighsInt`, no namespace).
  `tests/cinstall/smoke.sh` installs into a prefix and compiles a C and
  a C++ program against it; CI runs it.

### Changed

- Newton and dogleg leave a first-order saddle. When the force is under
  the tolerance and the analytic Hessian has an eigenvalue below the
  stationarity floor, the session steps along that mode, scaled to the
  per-atom cap (or the initial step), at most four times per solve. The
  dogleg radius restarts from the initial step.

### Fixed

- Dogleg grows its trust radius past a per-atom cap. Nocedal and
  Wright, algorithm 4.1, grows Δ only when the trust step meets the
  boundary, and the clipped length made a boundary step look interior,
  so Δ froze at the cap and Morse bulk rebuilt the Hessian about 30
  times per start. Δ_max is now the Euclidean `maxmove` (or eight
  times the current radius) and the boundary test uses the dogleg
  length before the cap; the cap still limits the trial. Newton-CG
  follows the same rule.
- The default per-atom cap is chosen per method. A Cartesian
  session installs 0.2 for steepest descent, nonlinear CG, L-BFGS,
  SR1, SR2, Newton, RFO, FIRE 1.0, quick-min, DIIS,
  Barzilai-Borwein, Adam, and PSO. BFGS, dogleg, and FIRE 2.0 leave
  that default off. BFGS takes the length from a strong Wolfe line
  search (Nocedal and Wright, algorithms 3.5 and 3.6,
  https://doi.org/10.1007/978-0-387-40065-5). Dogleg keeps the step
  in a Euclidean trust region and updates the radius from the
  model-agreement ratio on that step (Nocedal and Wright, algorithm
  4.1). A per-atom clip after the dogleg point shortens a boundary
  step, the ratio update reads an interior length, and the radius
  stays put. The same clip also becomes the radius ceiling.
  FIRE 2.0 sizes the move with its own `dt` (Guénolé et al. 2020,
  https://doi.org/10.1016/j.commatsci.2020.109584, when that
  schedule is selected, and the FIRE 2.0 integrator otherwise).
  Newton keeps the cap: the session takes the shifted step under
  `Accept::None`, with no trust radius of its own. One-shot SR1
  and SR2 pass the cap into `sr_trust_limits` and then clip the
  trial with `scale_step_atom`. One-shot BFGS passes no atom cap
  into the line search. `scale_step_atom` limits the largest
  per-atom displacement. It does not limit the Euclidean norm of
  the whole step. `set_atom_maxmove` still applies to every method,
  including a value above 0.2. A non-positive value clears the cap,
  and that choice stays if `set_maxmove` or `set_manifold` runs later.
  A positive `Control.maxmove`, with no call to `set_atom_maxmove`, is
  the Euclidean step limit and leaves the per-atom default off. A
  non-Cartesian manifold has no default. Switching a FIRE session to
  the Guénolé schedule drops the implicit cap. Switching it back
  follows the kind then in force. The C setter is
  `rgmin_solver_set_atom_maxmove`. Python `maxstep` and `atom_maxmove`
  are that setter. `OptimizeControl.maxmove` is 0, so the C++
  `optimize` helper keeps the method's per-atom default. ASE
  `Optimizer.defaults` is `{"maxstep": 0.2}` in
  `ase/optimize/optimize.py` at tag 3.29.0,
  https://gitlab.com/ase/ase/-/blob/3.29.0/ase/optimize/optimize.py.
  eOn documents `max_move` as 0.2 Å,
  https://henkelmanlab.org/eon/optimizer.html. `OptimizerOptions.maxMove`
  is `0.2` in `schema/eon_params.capnp` at `4be157d4`,
  https://github.com/TheochemUI/eOn/blob/4be157d43265af6b1140aaac0e52e42add62693f/schema/eon_params.capnp.
  On the half-scaled seed-1 packing from `bench/atomistic` `lj38`,
  clearing the cap lets the first L-BFGS and BFGS atom move
  256.0348909921298. That cleared step is the BFGS default. The
  same start with Euclidean `maxmove` 1000 finishes in one L-BFGS
  step at energy -0.0000007684753483636236 with a pair of
  715.2615061441937. The L-BFGS default cap reaches tolerance in
  199 steps at -169.49430900932856 with maximum pair
  3.895343497108207. With the cap set to 0.2, BFGS on that start
  finishes in 540 steps at -166.8029675390938 with maximum pair
  4.185205749883185. The peak per-atom step was 0.2 for L-BFGS and
  0.20000000000000015 for that capped BFGS run.
- SR1 stores the direct Hessian and steps with dogleg when that model
  is positive definite, otherwise with the Cauchy point, inside a
  Nocedal-Wright trust region. A line search on the inverse SR1 Hessian
  flips the sign of an uphill direction and then skips the update.
- SR2 is Powell's symmetric Broyden update in that same trust region.
  The old rank-1 map was neither symmetric nor secant.
- DIIS searches along the GDIIS image `sum c_i (x_i - α g_i)` when that
  direction is downhill. A displacement past eight caps, an uphill
  image, or a step that does not lower the force drops the history and
  takes a steepest step. The line search chooses the length.
- Adam scales the Kingma-Ba direction to unit max-atom length and opens
  the next line search at the accepted step.

### Breaking

- `Method` is `#[non_exhaustive]`: a match on it outside rgmin needs a
  wildcard arm. It ships with the next minor release; a method added
  after it is an additive change.

### Added

- `Method::Ode12r` (C `RGMIN_ODE12R`, ABI minor 34): forward Euler on
  `P^{-1} F` with the embedded second-order error estimate, the
  residual-controlled acceptance and the adaptive step of Makri, Ortner
  and Kermode (J. Chem. Phys. 150, 094109, 2019), Sec. II C as written:
  the residual is the infinity norm of the force, the local error is
  half the step times the infinity norm of the preconditioned force
  difference (the authors' ASE `ode12r`), the line-search candidate is
  the length at which the force interpolant is shortest in the `P`-norm,
  and the step grows at most fourfold (`rtol = 0.1`, `c1 = 1e-2`,
  `c2 = 2`). `src/ode12r.rs` holds
  the rule (`Ode12rState::judge`), the session owns the clamps: a capped
  move is judged at the length it took, a rejected trial keeps the
  iterate and the next call retries from the cache with a shorter step,
  one oracle call per trial either way. An installed geometry
  preconditioner is the metric, so `set_exp` gives the ODE12r-Exp
  variant. `tests/ode12r_session.rs` counts the calls, checks the
  rejection, the cap and the chain with the Exp metric.
- Optional `readcon` feature, not in `default`. `write_checkpoint` and
  `read_checkpoint` in `src/con_checkpoint.rs` depend on readcon-core
  `=0.17.1` from git `694e808` (main) until that version is on
  crates.io. The writer is `ConFrameWriter::new`: RoundTrip, canonical
  off, precision omitted. A finite `Report.value` calls `set_energy`.
  A non-finite value omits the energy key. `Report` gains no path
  field. `minimize` and `Solver::step` do not open a path. The
  `default`, `capi`, `highs`, and `all-features` CI rows do not link
  the crate. A separate `cargo test --features readcon` row compares
  a fully specified fixture with `cmp`, checks the restored f64 bits,
  and checks that a minimization started from `read_checkpoint`
  matches one started from the same in-memory vector.
- Quick-min options: `QuickMinOptions` and `Solver::set_quickmin_options`,
  C `rgmin_solver_set_quickmin_variant` with `rgmin_quickmin_variant_t`
  (`RGMIN_QUICKMIN_RGMIN`, `RGMIN_QUICKMIN_EON`,
  `RGMIN_QUICKMIN_PER_ATOM`), ABI minor 33. `QuickMinOptions::eon` is
  the eOn `Quickmin::step`: fixed time step and a capped step that
  leaves the velocity alone. `QuickMinOptions::per_atom` projects each
  atom's velocity on its own force. On rgpot surfaces (5 starts each,
  per-atom cap 0.2) it takes 645 force calls on LJ38 from random
  packings against 1344 for the default (which converges 4 of 5) and
  2001 for the eOn options (none converge), 32.0 against 19.6 on the
  Pt7 island, and 28.2 against 27.6 on the EAM Al slab.
  `curvature_cap` bounds the time step by `c / sqrt(|y| / |s|)` from the
  last force difference. `validation/quickmin.py` (sympy) derives the
  stability limit `dt^2 lam < 4`, the descent-from-rest condition
  `dt^2 lam < 2` and an energy rise of the eOn step below both;
  `validation/quickmin.sollya` bounds the binary64 lengthening of the
  projected velocity; `formal/RgminContracts/QuickMin.lean` proves the
  projection keeps `v` a nonnegative multiple of `F`, never lengthens
  it, and that the capped move is a positive multiple of `F`.

## [0.4.0] - 2026-10-11

### Added

- Python package `rgmin`: a free-threaded nanobind module `rgmin._core`
  (`Method`, `SolverConfig`, `Solver`, `Report`, `minimize`) and
  `rgmin.ase.Optimizer` with one rgmin iteration per `step`. ASE is an
  extra. The wheel is built with scikit-build-core, Corrosion, and
  `nanobind_add_module(_core FREE_THREADED ...)`.
- Vector kernels (`dot`, `sum`, `nrm2`, `axpy`, `scale`, `mul_assign`,
  `div_assign_floor`) dispatch at runtime. `dot` and `axpy` accumulate
  with `f64::mul_add`. `dot` keeps eight partials, adds those pairs
  from `p0+p4` upward, then fuses the tail. The portable clone is that
  same `mul_add` loop and is the bit reference for every ISA. The
  `simd` feature, now default, compiles the loop with multiversion 0.9
  for `x86_64+avx512f+fma` (rustc >= 1.89), `x86_64+avx2+fma`,
  `aarch64+sve`, and `aarch64+neon`. `RGMIN_SIMD` selects a clone.
  A CPU that cannot run the selected clone stays on the portable path.
  The `par` feature folds each contiguous chunk of 4096 with that tree,
  then adds the chunk totals from the first index upward.
  The wall ratios below were measured on the unfused kernels.
  On this host (KVM, Intel Xeon family 6 model 207, AVX2 and AVX-512F)
  the auto path versus `main`, five interleaved process runs, had
  axpy geometric-mean wall ratios 0.940, 0.870, and 1.000 at
  n = 300, 30000, and 3000000. The n = 30000 Holm upper bound was
  0.886. Dot ratios were 1.034, 0.993, and 1.025, and none of those
  six auto comparisons was slower beyond its interval. The atomistic
  wall interval on lj38, pt7, and al contained 1 (geometric mean
  1.016). lj38 alone was above 1. Force counts matched. Páll and Hess,
  Comput. Phys. Commun. 184, 2641 (2013),
  https://doi.org/10.1016/j.cpc.2013.06.003. Dröge et al., Softw.
  Pract. Exp. 53, 176 (2023), https://doi.org/10.1002/spe.3075.
  Holm, Scand. J. Stat. 6, 65 (1979), https://www.jstor.org/stable/4615733.
- Geometry preconditioners install through `Solver::set_precon` and
  C `rgmin_solver_set_precon` (ABI minor 32): Exp, Lindh, the bonded
  metric, or `select_precon`.
- `rggate` (`bench/gate/`, pixi task `gate`) reads contract version 1
  of the atomistic CSV. The reference for a start is explicit, otherwise
  the baseline on that same start. `--reference lowest` opts into the
  lowest converged energy. Per-method curves count a converged run as a
  success. Inside a pair, Gehan scoring drops early censoring and basin
  splits from the call comparison. The BCa interval resamples systems
  and then starts. The walk is stratified by system. `dim` is the
  free coordinate count, and the energy window uses it. A split with
  unknown atom count is an upper bound. The cluster interval is printed
  from `--min-clusters` systems (default 10). Each pair is walked at
  `alpha` divided by the number of pairs. `decide_min` is the first
  time an all-wins or all-losses walk can cross. `--boundary agrapa`
  is one signed approximate-GRAPA stake, truncated at 3/4. Exit 0
  passes, 1 fails, 2 is undecided, and 3 is a contract or argument
  error. Goswami, AIP Adv. (2025),
  https://doi.org/10.1063/5.0283639. Dolan and Moré, Math. Program. 91,
  201 (2002), https://doi.org/10.1007/s101070100263. Moré and Wild,
  SIAM J. Optim. 20, 172 (2009), https://doi.org/10.1137/080724083.
  Gould and Scott, ACM TOMS 43 (2016),
  https://doi.org/10.1145/2950048. Kaplan and Meier, JASA 53, 457
  (1958), https://doi.org/10.1080/01621459.1958.10501452. Efron, JASA
  82, 171 (1987), https://doi.org/10.1080/01621459.1987.10478410.
  Howard, Ramdas, McAuliffe, and Sekhon, Ann. Stat. 49, 1055 (2021),
  https://doi.org/10.1214/20-AOS1991. Wald, Ann. Math. Stat. 16, 117
  (1945), https://doi.org/10.1214/aoms/1177731118. Waudby-Smith and
  Ramdas, J. R. Stat. Soc. B (2024),
  https://doi.org/10.1093/jrsssb/qkad009.
- ECnoise (`ecnoise`, `sample_noise`, `sample_gradient_noise`,
  `sample_gradient_noise_k`). Moré and Wild, SIAM J. Sci. Comput. 33,
  1292 (2011), https://doi.org/10.1137/100786125. The difference table
  uses `m + 1` samples at spacing `h` (default `m = 8`). `h` is the
  distance between samples, as in `ECnoise.m`, not the half-width of
  the stencil. The noise is the lowest order whose three estimates
  agree within a factor of 4 and whose column changes sign. A spacing
  that is too small (`inform` 2) is retried at `100 h`, and one that
  is too large (`inform` 3) at `h / 100`. `NoiseEstimate::declared`
  records a backend value and skips the samples. Gradient noise is
  the same table on `g(x + i h u) · w` with one counter-based unit
  vector `w`. For any covariance `Σ`, that projection has
  `E[eps_g²] = tr(Σ) / n` because `w` is uniform on the sphere, so
  `E[||e||²] = n * eps_g²`. `sample_gradient_noise_k` averages
  `eps_g²` over `k` directions. The normals use pure-Rust `libm`.
  `|f''|` and `|T|` are Moré and Wild, ACM Trans. Math. Softw. 38, 19
  (2012), Algorithm 5.1, https://doi.org/10.1145/2168773.2168777,
  not divided differences of the noise table. The forward step
  `8^{1/4} sqrt(eps_f / |f''|)` and the gradient probe
  `2 sqrt(eps_g / |T|)` use those estimates. A missing estimate uses
  the same clamp as a zero scale. The clamp is
  `[max(1e-16, 4 * ulp(max |x_i|)), 1]`. `NoiseFloor` stops at
  `c * sqrt(n_free) * eps_g` (`c = 3` by default) with
  `Status::NoiseFloor` after the `gtol` test. `NoiseFloor` also
  carries `eps_f`. A line search that finds no trial whose decrease
  clears `c * eps_f` is the same stop and keeps the pre-step point.
  `sample_value_gradient_noise` reads both from one stencil.
  `Status::StepTolerance`
  is SCG's step and objective stop while `||g||` is still above
  `gtol`. `Status` is `non_exhaustive`. The `par` feature evaluates
  the stencil by index.
- `Report` gains `status` and `Control` gains `noise_floor`
  (`NoiseFloor { eps_g, c, eps_f }`) in place of `noise_eps` and `noise_c`.
  The C ABI does not gain `eps_f`.
  Struct literals break. This ships with 0.4.0.
- C ABI (`abi_minor` 31, `layout_revision` 3): `rgmin_control_t`
  gains `noise_eps` and `noise_c` (`noise_eps <= 0` leaves the floor
  off, `noise_c <= 0` selects 3). `rgmin_report_t` gains `stop`
  (`RGMIN_STOP_TOLERANCE`, `RGMIN_STOP_NOISE_FLOOR`,
  `RGMIN_STOP_STEP_TOLERANCE`, `RGMIN_STOP_BUDGET`).
- Pulay residual subspace (`Method::Diis`, C `RGMIN_DIIS`, ABI minor 30).
  Coefficients on the stored gradients sum to one and minimize the
  combined residual. `memory` 0 keeps 6 pairs. One pair takes a
  steepest kick; two or more pairs move to the combination. The step
  does not line search on the oracle value. A kinetic
  preconditioner is not part of the step. Pulay, Chem. Phys. Lett.
  73, 393 (1980), https://doi.org/10.1016/0009-2614(80)80396-4.
  Wood and Zunger, J. Phys. A, 1343 (1985), has no DOI on this line.
- Quick-min (`Method::QuickMin`, C `RGMIN_QUICKMIN`, ABI minor 29).
  The reference step projects the velocity onto the force when that
  projection is non-negative and sets it to zero otherwise, then adds
  the time step times the force and moves by the time step times the
  updated velocity. The session also caps the displacement and rescales
  the velocity to the step that was taken, grows and shrinks the time
  step with FIRE's factors (a zero power does not shrink it), and can
  split atoms and cell into separate velocities
  (`Solver::set_quickmin_cell`, `rgmin_solver_set_quickmin_cell`).
- `LineSearch::search_from`: a line search from a point whose value and
  gradient are known, returning the accepted point with its value and
  gradient (`LineOutcome`) and bounded by an `alpha_max`.
- `Solver::forget_evaluation` drops the cached evaluation and keeps the
  method memory, for a host whose oracle changes between steps (a
  min-mode effective gradient after the mode moves, a band arming its
  climbing image).
- C ABI `rgmin_solver_set_linesearch` with `rgmin_linesearch_t`
  (`abi_minor` 11).
- `FireVariant` and `Solver::set_fire_variant` (C:
  `rgmin_solver_set_fire_variant`): `FireVariant::Guenole2020` runs
  FIRE 2.0 as Guénolé et al. 2020 algorithm 2 publishes it
  (`fire::fire2_displacement`, `fire::guenole2020`, `Fire2Extras`):
  half-step back and zeroed velocity on an uphill step, `dt_min`, the
  initial delay, and the mix after the kick, with Table 1 of Comput.
  Mater. Sci. 175 (2020) 109584, DOI 10.1016/j.commatsci.2020.109584.
  On rgpot surfaces (5 starts each, per-atom cap 0.2) it
  takes 26.0 force calls on the Pt7 island against 57.8 for
  `FireKind::V2`, 33.8 on the EAM Al slab against 67.4, and 871 on LJ38
  from random packings against 437, so the default stays. `validation/fire2.py` checks the mix bounds and
  the step's closed forms.
- `Lbfgs::precon_fallbacks` counts Hessian preconditioners that were
  not symmetric positive definite.
- `validation/`: sympy checks of the line-search interpolants and of
  the L-BFGS two-loop map; `bench/atomistic`: rgmin on rgpot potentials
  (LJ38, Pt7 on Pt(111), EAM Al slab) counting force calls.
- `formal/`: Lean 4 and Mathlib contracts for the Armijo step, the BFGS
  and L-BFGS inverse updates, the per-atom max-move clamp and FIRE
  mixing, each mapped to its Rust function and precondition in
  `formal/README.md`. `formal/check.sh` builds them and refuses a
  `sorry`, an `axiom` or a non-foundational axiom dependency.
- `include/rgmin.h` is the C header under the `rgmin_*` names, with
  `include/rgmin/optimize.hpp` as its C++ wrapper; `include/xts.h` and
  `include/xts/optimize.hpp` stay as aliases. The repository carries the
  DLPack header it includes (`include/dlpack/dlpack.h`).
- C ABI minor 27 adds, beside `set_linesearch` and `set_fire_variant`:
  - session reuse: `rgmin_solver_rebase` (keep the method memory, drop
    the point and the acceptance window), `rgmin_solver_push_pair`,
    `rgmin_solver_pair_count` and `rgmin_solver_search_direction` for a
    host that owns its outer loop;
  - `rgmin_solver_set_objective_roundoff`: the Hager-Zhang approximate
    Wolfe test with an explicit relative value window for Euclidean
    `RGMIN_ACCEPT_NONE` sessions (Rust: `LineSearch::search_from_with_options`);
  - feasible steps under HiGHS: `rgmin_solver_set_box`,
    `rgmin_solver_set_trust` (alias `rgmin_solver_set_highs_trust`),
    `rgmin_solver_add_equality`, `rgmin_solver_clear_equalities`,
    `rgmin_solver_set_highs_solver`, `rgmin_solver_set_highs_crossover`
    and `rgmin_solver_set_highs_callback`; a malformed box fails before
    the first objective call, and an accepted step that breaks an equality
    returns `RGMIN_INVALID_PARAMETER`, restores the start and clears the
    method memory;
  - manifolds 7 to 23 of `rgmin_manifold_t` (SPD, Grassmann,
    hyperbolic, Poincare, oblique, multinomial, complex circle,
    symmetric, skew-symmetric, complex Euclidean, constant, doubly
    stochastic and symmetric multinomial, complex sphere, positive,
    centred matrix, unitary) with their shape setters
    (`rgmin_solver_set_stiefel`, `_oblique`, `_factor_shape`,
    `_unitary` and the rest);
  - Moller scaled conjugate gradients, `rgmin_minimize_scg` and
    `rgmin_minimize_scg_with_options` (`RGMIN_SCG_RELATIVE_EUCLIDEAN`
    tests the accepted step against `1 + ||x||_2`);
  - `rgmin_lowest_eigenpair` and `rgmin_lowest_eigenpair_with_options`,
    the matrix-free lowest Hessian eigenpair on Lanczos or a linked
    backend (PRIMME, SLEPc, ChASE, libkrylov and the dense ones of
    `rgmin_eigen_kind_t`); an unlinked kind returns `RGMIN_UNAVAILABLE`.
- C ABI minor 28: `rgmin_solver_forget_evaluation` (the C side of
  `Solver::forget_evaluation`; `rgmin_solver_rebase` also resets the
  step scale and the acceptance window) and
  `rgmin_solver_set_lbfgs_neb_guards` (the C side of
  `Solver::set_lbfgs_neb_guards`), with `forget_evaluation()` and
  `set_lbfgs_neb_guards()` on the C++ `Solver` and `xts_` aliases.
- `Solver::set_lbfgs_neb_guards`: opt-in distance, angle and curvature
  resets of the L-BFGS memory and an empty-memory scale of 0.01, for a
  band whose projected force is not a gradient.
- L-BFGS model steps honour explicit coordinate bounds (`lbfgs_qp`), and
  the sphere L-BFGS steps along geodesics and keeps its pairs in the
  tangent space.

### Changed

- Nonlinear CG, with or without a metric, opens the line search with
  Nocedal-Wright equation 3.60 instead of resetting the trial to
  `control.istep` after every step. The descent fallback runs in both
  cases. `Conjugacy::PolakRibierePlus` is a new variant of the
  exhaustive `Conjugacy` enum: `max(β_PR, 0)` in the Euclidean product
  and in the metric product. A replaced metric restarts that recurrence
  at steepest descent.
- A session's default line search is strong Wolfe (`c1 = 1e-4`,
  `c2 = 0.9`, 20 trials) instead of Brent. Brent spent about 25 force
  calls per L-BFGS iteration and, under a per-atom cap, stalled LJ38 at
  `fmax` above 100. `LineSearch::default()` stays Brent.
- Line-searched steps reuse the value and gradient at the start and
  return the gradient at the accepted point: steepest descent, NLCG,
  BFGS, SR1, SR2, Adam and line-searched L-BFGS make no evaluation
  twice. L-BFGS under Wolfe goes from 3.2 to 1.1 force calls per
  iteration (LJ38 476 to 168, Pt7 31 to 10, Al slab 42 to 14 calls).
- The displacement cap bounds the line search (`alpha_max`) instead of
  rescaling its result, so the accepted value belongs to the accepted
  point.
- The strong-Wolfe zoom interpolates with the safeguarded More-Thuente
  cubic, then the quadratic, then the midpoint, and extrapolates within
  1.1 to 4 increments.

### Fixed

- The line-search zoom bisects when the far end of the bracket is not
  finite or differs from the near end by more than
  `1e3 (1 + |f(lo)| + |phi'(lo)| (hi - lo))`. Cubic and quadratic
  interpolation of such a value drove the trial to the clamp of the
  bracket and accepted a different first step than bisection.

- A first-order L-BFGS session pushes the secant of a displacement the
  caller made between steps, transported like an accepted step, on
  translation manifolds. `rebase` and `forget_evaluation` still drop it.

- A `Control::maxmove` (or per-atom cap) that is not positive and finite
  is no cap; `Some(-c)` reversed every capped step.
- FIRE uses `alpha` clamped to `[0, 1]` in the mix, so an out-of-range
  public field cannot lengthen the velocity.
- The Hessian-preconditioned two-loop solves by Cholesky and falls back
  to `gamma I` on a matrix that is not SPD; an indefinite Hessian that
  passed the pivoted solve gave an ascent direction.
- An uphill direction (indefinite SR1/SR2) is searched backwards by
  every line search; backtracking took the Armijo test with a positive
  slope.

- A session on a translation manifold (Euclidean, rigid quotients) no
  longer re-evaluates the accepted point after a no-op retract round
  trip.
- The cached-point test is relative to the coordinate size, so a host's
  ulp-level round trip of the iterate does not cost a force call.
- `extra_updates` replays the newest pair, which leaves the BFGS map
  unchanged; the two-loop map ignores it and says so.
- The 0.3.0 entry below says `Accept::None` takes the two-loop direction
  with one call; that path belongs to `Accept::Step`, and `Accept::None`
  keeps the line search.
- RFO selects the lowest augmented mode and keeps its model constraints
  after a rejected trial. The dense Sella trust step returns inside its
  radius, and quasi-Newton derivatives keep the shifted mode's sign.
- Sessions apply the requested gradient tolerance to their stopping
  test, honour an explicit step policy in the first-order methods, and
  refuse a nonfinite gradient at the last step check.
- The strong-Wolfe zoom keeps the feasible endpoint when it runs out of
  trials, and resolves steps at the energy's precision limit.
- L-BFGS records the last accepted pair of a session step alone. It
  keeps the accepted point when a feasible solve fails, and retries a
  stalled curvature with a bounded gradient step.
- NLCG forms gradient differences before its scalar products. SCG keeps
  convergence across limits and objective offsets, and restarts a
  cancelled direction while the gradient is not stationary.
- Manifold steps apply an accepted retraction once, keep the SPD metric
  gradient, and complete dependent unitary columns. The sphere passes on
  a failed constrained direction.
- Krylov basis pruning follows the residual tolerance. The libkrylov
  backend serializes ownership of its solver state, and linked
  matrix-free eigen backends stay available.

## [0.3.0] - 2026-09-30

### Added

- `Control::ftol_rel`: a relative slack on every energy-decrease test,
  `ft - ref <= ftol_rel * (|ref| + 1)`. It covers the line-search
  accept in the first-order methods and the `Accept::Energy` /
  `Accept::Nonmonotone` backtracking. `None` keeps the strict test.

### Fixed

- An L-BFGS session honours `set_accept`. `Accept::None` and
  `Accept::Nonmonotone` take the two-loop direction through the same
  accept path as BB and the Hessian-preconditioned step: one oracle call
  and the clipped step under `Accept::None`, no line search. A driver
  feeding a non-conservative projected force (NEB) gets a step every
  iteration. `Accept::Energy` keeps the line search.
- FIRE rescales its velocity by the ratio the maxmove clamp (or the
  bounds clip) applied to the trial move, so the power it adapts on
  measures the motion taken. Under a clamp that bound every step the
  velocity integral grew unbounded and `dt` grew with it.
- `set_atom_maxmove` binds the line-searched session arms (L-BFGS,
  steepest descent, NLCG, BFGS, SR1, SR2, Adam); they read only the
  Euclidean `maxmove`.

## [0.2.1] - 2026-09-19

### Fixed

- Quasi-Newton methods (BFGS, L-BFGS, SR1, SR2, and their session
  variants) open every line search at `Control::istep` instead of half
  the last accepted step. The halving is the steepest-descent heuristic;
  under a backtracking search, which only shrinks, it made the step
  collapse geometrically and L-BFGS stalled far from `gtol` on a smooth
  convex energy. Steepest descent, NLCG and Adam keep the halving.
  `Control::istep` is documented as the opening step.
- Rigid-motion removal runs through one Eckart workspace per session
  (`rigid` module): the basis is ranked by column-pivoted QR, frozen
  coordinates keep the combinations that do not move them, a periodic
  axis drops the rotations, and the host can mark broken translations
  and rotations. `Solver::set_rigid_mode` selects `Off`, `Auto`,
  `Translation` or `TranslationRotation`; `set_project_rigid(true)` is
  `Auto`; `set_pbc_axes`, `set_frozen`, `set_broken_axes`,
  `set_rigid_mass_metric` and `set_rigid_mass_weighted` declare the
  molecule. The session projects the step, the L-BFGS pairs and each
  L-BFGS trial direction, the FIRE force and the FIRE velocity (the
  velocity in the momentum metric), and the dogleg direction; Lanczos
  can project inside the product (`lowest_mode_with`). A Cartesian
  force is not run through the mass metric.
- `align_rigid` aligns two geometries by the Horn / Coutsias
  quaternion; a periodic axis skips the rotation.
- `MwRigid` stores `q = sqrt(m) x`. The chart metric is Euclidean in
  `q`. One atom is a quotient with three translations.
- The C ABI exports the rigid workspace, `rgmin_rigid_project`,
  `rgmin_rigid_project_hessian`, `rgmin_rigid_align`, and the solver
  setters; `rgmin.h` declares them, `xts.h` aliases them, and the C++
  session wraps the setters. `abi_minor` 35.
- Tests cover frozen ranks, a slab, and quaternion alignment. The
  crate root exports `RigidWorkspace` and `align_rigid`.
- Tests check that the projector is idempotent and symmetric in
  the active metric, and that a rigid motion of the geometry moves
  the projected vector.
- `align_rigid` is Horn / Coutsias. Any periodic axis leaves the
  rotation at identity and shifts the mobile cloud onto the
  reference centroid.
- `project_out_rot_trans` borrows one shared workspace. It no
  longer builds a private Gram-Schmidt basis.
- `RigidWorkspace` projects a vector and replaces `H` with `P H P`.
  The caller owns the buffers. The workspace is reused after the
  first call at a given size.
- Frozen coordinates are zeroed before the Eckart rank. One pin
  keeps three rotations, two pins keep one axis, and three
  non-collinear pins give rank 0.
- The Eckart basis is ranked with column-pivoted QR. The tolerance
  is relative to the leading R diagonal. The six-by-six frozen
  overlap is diagonalized.
- Eckart helpers live in `rgmin::rigid`. `RigidMode` names Off, Auto,
  Translation, and TranslationRotation. Auto is the integer
  `set_project_rigid(1)` will mean. Eckart vectors are weighted in
  the active metric.
- Exponential preconditioner (Packwood, Kermode, Mones, Bernstein,
  Woolley, Gould, Ortner, and Csányi, J. Chem. Phys. 144, 164109
  (2016), <https://doi.org/10.1063/1.4947024>).
  `Solver::set_exp` builds `P` from a caller neighbour list.
  L-BFGS uses `H0 = P^{-1}`. FIRE and nonlinear CG use `P` as the
  metric. A dense pair or Lindh matrix passed into the two-loop
  still wins. C: `rgmin_exp_t`, `rgmin_solver_set_exp`,
  `rgmin_solver_clear_exp`, `rgmin_solver_exp_mu`. The C++ session
  wraps those three as `set_exp`, `clear_exp`, and `exp_mu`.
  `abi_minor` 28.
- Steihaug-Toint Newton-CG as `Method::NewtonCg` (`newton-cg`) and
  `Method::NewtonPcg` (`newton-pcg`). `Method::from_name` parses the
  token. The session uses Hessian-vector products only: analytic via
  `Solver::step_hvp` / `minimize_method_hvp`, otherwise one forward
  difference of the known gradient. `control.maxmove` is the Euclidean
  trust-radius ceiling; a per-atom cap clips the accepted trial, and
  the boundary test uses the pre-clip length. `Solver::gradient_calls`
  and `Solver::hvp_calls` count the two separately.
  C: `RGMIN_NEWTON_CG`, `RGMIN_NEWTON_PCG`, `rgmin_method_from_name`,
  `rgmin_solver_step_hvp`, `rgmin_minimize_hvp`,
  `rgmin_solver_gradient_calls`, `rgmin_solver_hvp_calls`.
  `abi_minor` 27.
  Steihaug, SIAM J. Numer. Anal. 20 (1983),
  <https://doi.org/10.1137/0720042>.
  Nocedal and Wright, *Numerical Optimization*, chapter 7.
- HiGHS user callback (`rgmin_solver_set_highs_callback`) for
  logging and IPM interrupt. Constrained dest QPs are checked
  against SciPy `trust-constr` (and `linprog` `highs-ipm` on LPs).
  `abi_minor` 25.
- Closed HiGHS engine waist: `rgmin_highs_solver_t` (choose / simplex /
  ipm / ipx / hipo / pdlp / hipdlp / qpasm) and
  `rgmin_highs_crossover_t`. Constrained dest defaults to IPM with
  crossover off. `rgmin_solver_set_highs_solver` /
  `rgmin_solver_set_highs_crossover`. Unknown tokens return 1.
  `abi_minor` 24.
- `rgmin_solver_push_pair` and `rgmin_solver_search_direction` for a
  one-oracle-per-outer L-BFGS waist. `abi_minor` 23.

### Changed

- The default L-BFGS step is the eOn client's line-search-free cap, including the pieces the previous cap left out. The first step probes curvature over `EON_FINITE_DIFFERENCE` (0.01) and sets `H0 = 1/C` when that curvature is positive. Later steps use `(s·y)/(y·y)` when the quotient is positive, and `EON_INVERSE_CURVATURE` (0.01) otherwise. A proposal whose longest atom move is at least the cap clears the memory and steps along `H0` times the force. A direction that is not descent does the same. Negative curvature clears the memory and steps along the force at the cap. The cap only shortens a step. `LbfgsStep::Scaled` and `rgmin_solver_set_lbfgs_scaled` keep the previous rule, which shortens the two-loop step and retains the pairs. `LbfgsStep::Wolfe` remains the explicit strong Wolfe search. SciPy's CG coefficient `max(0, β_PR)` is `Conjugacy::PolakRibierePlus` (`prp`). The eOn conjugate-gradient restart, `|g·g_old| >= 0.5 ||g_old||^2`, is `Restart::powell` and the method token `eon-cg`. Hager-Zhang now applies the CG_DESCENT floor `β = max(β_N, -1 / (||d|| min(0.01, ||g_old||)))`. FIRE 1.0 treats a zero power as downhill, as the eOn client does. `abi_minor` 35.
- L-BFGS no longer line-searches by default. The default step is the eOn cap: the longest atom moves at most `EON_MAX_MOVE` (0.2), the initial inverse Hessian is the Nocedal-Wright scale `(s·y)/(y·y)`, pairs are kept when the step is shortened, and a direction that is not descent clears the memory. `LbfgsStep::Wolfe` and `rgmin_solver_set_lbfgs_wolfe` opt into the strong Wolfe search. `rgmin_solver_set_lbfgs_capped` with a non-positive cap restores 0.2 rather than the line search. `abi_minor` 34.

### Added

- Opt-in `Lbfgs::minimize_box` and `Lbfgs::minimize_box_watched` relax inside a box `lower <= x <= upper` with the generalized Cauchy point and the subspace minimization of L-BFGS-B (Byrd, Lu, Nocedal and Zhu 1995).
  Each direction ends at the subspace minimizer from the Cauchy point, and the strong Wolfe search stops at the box.
  `Lbfgs::minimize` keeps the eOn cap. `LbfgsStep::Wolfe` remains opt-in.
- `benches/ase_h2h.py` compares ASE 3.29 LBFGS, FIRE and BFGSLineSearch with rgmin capped L-BFGS, Wolfe L-BFGS, the geometry step and FIRE 2.0 on the same LJ7, LJ13, LJ38 and Morse Pt256 starts. Every arm uses fmax 0.01 and maxstep 0.2. The table is `benches/ase_h2h/results.md`.
- Opt-in capped L-BFGS for atomistic steps. `Lbfgs::capped` and `LbfgsStep::Capped` drop the line search. Each two-loop step is shortened so the longest per-atom displacement is at most the caller's cap, and the initial inverse Hessian stays the Nocedal-Wright scale `(s·y)/(y·y)`. An empty memory steps along the force at that length. Pairs are kept when the step is shortened. The default `LbfgsStep::Wolfe` is unchanged, and `set_atom_maxmove` still selects the geometry step. On LJ7 and LJ13 at atomic force 0.01 the geometry step uses fewer evaluations and the same energy, and on the extended Rosenbrock function with four or more coordinates the value near 3.98 is a local minimum in the basin of `(-1, 1, ..., 1)`. `Solver::set_lbfgs_step` installs the rule on a Euclidean L-BFGS session. C: `rgmin_solver_set_lbfgs_capped`, the C++ method `set_lbfgs_capped`, and the xts alias. `abi_minor` 33. `cargo run --release --example lbfgs_capped` prints force calls and median wall time.
- Opt-in holonomic distance constraints on every `Solver` method except particle swarm, under every `Accept` rule.
  `DistanceConstraints::at` fixes atom pairs at their lengths in a geometry, and `DistanceConstraints::new` takes the lengths as given.
  `with_masses` sets one mass per atom, and masses are one until it is called.
  Every correction and projection uses the inverse-mass metric.
  Trials return to the set along the bonds of the point they left.
  The Gauss-Seidel bond solver (SHAKE) of Ryckaert, Ciccotti and Berendsen (1977) and the linear constraint solver (LINCS) of Hess et al. (1997) do that.
  A rigid triangle such as three-site water goes to an analytic SETTLE (Miyamoto and Kollman 1992) for any masses and any shape.
  `ConstraintSolver::Auto` picks LINCS only where its expansion converges at least as fast as SHAKE.
  An explicit `ConstraintSolver::Lincs` on a block where the expansion diverges is `ConstraintError::LincsUnsafe`.
  Tolerances default to the rounding floor of each constraint.
  The coupling of each block sets the LINCS order and every iteration budget.
  RATTLE (Andersen 1983) projects directions and gradients onto the tangent space, and the stop test reads the projected gradient.
  The session projects the stored L-BFGS pairs, the conjugate-gradient and Barzilai-Borwein memory and the velocity of the fast inertial relaxation engine (FIRE) onto each new tangent space.
  Tangent pairs feed the Broyden-Fletcher-Goldfarb-Shanno (BFGS), SR1 and SR2 updates.
  L-BFGS runs its line search along the constrained curve under `Accept::Energy` and `Accept::Nonmonotone`.
  The Hessian of the Lagrangian on the tangent space drives Newton, rational function optimization (RFO), dogleg and Newton-CG.
  A failure is `Error::Constraint` with a typed `ConstraintError`, and leaves `x` and the method memory as they were.
  These settings return `ConstraintError::Unsupported`: manifolds other than Euclidean, the exponential preconditioner, the HiGHS step, a periodic cell, particle swarm, and rigid-mode projection at an active coordinate bound.
  Coordinate bounds act only on atoms outside every pair.
  When a trial takes a constrained atom to its bound, the step returns `ConstraintError::Bound`.
  C: `rgmin_constraints_t` with `rgmin_constraints_create`, `rgmin_constraints_create_at`, five setters, `rgmin_constraints_excess` and `rgmin_constraints_constrain`.
  `rgmin_solver_set_distance_constraints` and `rgmin_solver_clear_distance_constraints` install and drop a set.
  Failures return the new status `RGMIN_CONSTRAINT_ERROR`, and `rgmin_last_constraint_error` names the kind.
  `abi_minor` 31.
  The C++ wrapper has `rgmin::DistanceConstraints` and `rgmin::ConstraintError`, and the xts aliases follow.
  How-to `docs/orgmode/howto/constraints.org` and reference page `docs/orgmode/reference/constraints.org` describe them.
- `benchmarks/minimize.py` is an airspeed velocity (asv) suite that times one `rgmin_minimize` call on a convex quadratic in 16 and 64 dimensions.
  `snakemake -c 1` calibrates an upper bound for each benchmark from repeated runs of `develop`.
  `snakemake -c 1 pr_gate` exits non-zero when a benchmark is slower than that bound, and `benchflow/README.md` describes the workflow.
- Opt-in FIRE 2.0 parameter set and accelerated bias-corrected (ABC) FIRE on `fire2` sessions.
  `Solver::set_fire_preset(FirePreset::Guenole2020)` takes Guenole et al. 2020 Table 1 and keeps `dt` when a shrink would pass `dt_min` (Algorithm 2).
  `Solver::set_fire_abc` divides the mixed velocity by `1 - (1 - alpha)^(N+1)` (Echeverri Restrepo and Andric, Comput. Mater. Sci. 218, 111978 (2023)), as ASE `FIRE2(use_abc=True)` does.
  Under ABC the cap bounds each displacement component.
  C: `rgmin_fire_preset_t`, `rgmin_solver_set_fire_preset` and `rgmin_solver_set_fire_abc`; the C++ session and xts aliases follow.
  `abi_minor` 30.
  How-to `docs/orgmode/howto/fire.org` shows both.
  `benches/stop_norm.rs` adds the two settings and a mean step count.
- How-to `docs/orgmode/howto/install.org` shows how to install the 0.5.2 release from crates.io or the `develop` branch.
  It gives the dependencies and features of each route, the C library through cargo-c, and the SciPy the HiGHS tests need.
  The README, the index and the quickstart point to it.
- How-to `docs/orgmode/howto/cite.org` gives a BibTeX entry from `CITATION.cff` through cffconvert.
  It takes the version from `cargo tree`, since the record names no version on `develop` and an older one on `main`.
  The README, the index and the Pt256 tutorial point to it.
- Tutorial `docs/orgmode/tutorials/relax-morse.org`: relax the Pt256 Morse fixture with L-BFGS, FIRE and FIRE 2.0 through a `Solver` session.
  `examples/relax_morse.rs` is the program it runs.
  `docs/figures/relax-morse/` has the force-trace plot, the session diagram and the scripts that draw them.
- `CONTRIBUTING.md` names the issue tracker, the `develop` branch and the checks that CI runs.
  It points to the contributing page for the rest.
- Opt-in session stop norm.
  `Solver::set_stop_norm` takes a `StopNorm`: `Two` (the default, `||g||_2`), `MaxAtom` (the largest norm over `(x, y, z)` triples: ASE `fmax`, eOn `max_atom`, LAMMPS `max`), or `Inf` (the largest absolute component: eOn `max_component`, LAMMPS `inf`).
  Every session stop test and `Report::grad_norm` use it.
  The default path computes the same numbers as before.
  C: `rgmin_stop_norm_t`, `rgmin_solver_set_stop_norm` and `rgmin_solver_report_gradient`.
  The setter returns 1 for an unknown integer.
  The report call copies the gradient behind the last step report.
  The C++ session wraps them as `set_stop_norm` and `report_gradient`.
  xts aliases follow.
  `abi_minor` 29.
- `benches/stop_norm.rs` compares stop points of geometry L-BFGS and FIRE on LJ38 and Pt256 Morse under the two-norm and the max-atom norm.
- Exponential preconditioner (Packwood, Kermode, Mones, Bernstein, Woolley, Gould, Ortner, and Csányi, J. Chem. Phys. 144, 164109 (2016), <https://doi.org/10.1063/1.4947024>).
  `Solver::set_exp` builds `P` from a caller neighbour list.
  L-BFGS uses `H0 = P^{-1}`.
  FIRE and nonlinear CG use `P` as the metric.
  A dense pair or Lindh matrix passed into the two-loop still wins.
  C: `rgmin_exp_t`, `rgmin_solver_set_exp`, `rgmin_solver_clear_exp`, `rgmin_solver_exp_mu`.
  The C++ session wraps those three as `set_exp`, `clear_exp`, and `exp_mu`.
  `abi_minor` 28.
- Steihaug-Toint Newton-CG as `Method::NewtonCg` (`newton-cg`) and `Method::NewtonPcg` (`newton-pcg`).
  `Method::from_name` parses the token.
  The session uses Hessian-vector products only: analytic via `Solver::step_hvp` / `minimize_method_hvp`, otherwise one forward difference of the known gradient.
  `control.maxmove` is the Euclidean trust-radius ceiling; a per-atom cap clips the accepted trial, and the boundary test uses the pre-clip length.
  `Solver::gradient_calls` and `Solver::hvp_calls` count the two separately.
  C: `RGMIN_NEWTON_CG`, `RGMIN_NEWTON_PCG`, `rgmin_method_from_name`, `rgmin_solver_step_hvp`, `rgmin_minimize_hvp`, `rgmin_solver_gradient_calls`, `rgmin_solver_hvp_calls`.
  `abi_minor` 27.
  Steihaug, Society for Industrial and Applied Mathematics (SIAM) Journal on Numerical Analysis 20 (1983), <https://doi.org/10.1137/0720042>.
  Nocedal and Wright, *Numerical Optimization*, chapter 7.
- HiGHS user callback (`rgmin_solver_set_highs_callback`) for logging and for interrupting the interior point method (IPM).
  Constrained dest QPs are checked against SciPy `trust-constr` (and `linprog` `highs-ipm` on LPs).
  `abi_minor` 25.
- Closed HiGHS engine waist: `rgmin_highs_solver_t` (choose / simplex / ipm / ipx / hipo / pdlp / hipdlp / qpasm) and `rgmin_highs_crossover_t`.
  Constrained dest defaults to IPM with crossover off.
  `rgmin_solver_set_highs_solver` / `rgmin_solver_set_highs_crossover`.
  Unknown tokens return 1.
  `abi_minor` 24.
- `rgmin_solver_push_pair` and `rgmin_solver_search_direction` for a one-oracle-per-outer L-BFGS waist.
  `abi_minor` 23.

### Changed

- A default `meson install` of rgmin as the top-level project installs `librgmin.so` into `libdir`.
  `-Dwith_asv_helper=true` also builds and installs `librgmin_asv`, the timing helper that the asv suite loads.
- The README opens with what rgmin does.
  It spells out each method name on first use, along with IRC and the C application binary interface (ABI) terms.
- `Report` gains `grad: Option<Array1<f64>>`, the gradient that `grad_norm` measures.
  Sessions fill it and one-shot drivers leave it `None`.
  Code that builds a `Report` literal must set the field.
- `Error` is `#[non_exhaustive]` and gains `AcceptStalled`.
  That breaks code outside the crate that matches `Error` without a wildcard arm.
  Add a `_` arm, and later variants need no change.
- Newton and dogleg leave a first-order saddle.
  When the force is already under `gtol`, the report reads the analytic Hessian.
  The floor is `max(|gtol|, 1e-6, 1e-8 ||H||_F)`.
  A lowest eigenvalue below minus that floor steps along the mode, scaled to the per-atom cap, at most four times.
  The dogleg radius restarts from the initial step.
  A converged report costs one extra Hessian.
- The docs export installs Org 9.7 or newer from the Emacs Lisp Package Archive (ELPA) of the GNU's Not Unix (GNU) project before ox-rst.
  Pull requests run the Org export and the Sphinx build.
  The Pages deploy stays on a push to `main` or `workflow_dispatch`.
  A pull request has its own concurrency group, so it does not cancel a deploy.
  `pages: write` and `id-token: write` belong to the deploy job; the workflow token stays read-only.
- CI runs on pushes and pull requests to `develop` as well as `main`, and installs numpy and scipy for the HiGHS reference tests.
- Capped Cartesian L-BFGS now reserves its finite-difference curvature probe for nominal steps at least 64 times larger than the cap.
  Ordinary starts use a `0.1 I` inverse scale and five-value nonmonotone acceptance.
  An installed exponential preconditioner replaces that scalar seed, including those steepest fallbacks.
  Uncapped L-BFGS keeps the two-loop step and the Wolfe search.
  A HiGHS feasible set and a non-Euclidean manifold stay on that path.
- FIRE 2.0 now follows Guénolé et al.'s semi-implicit update order, half-step-back uphill correction with a fresh corrected-point force, initial time-step delay, 2,000-step non-positive-power limit, and cap-consistent velocity.
  An installed exponential preconditioner uses `P` as the metric: power is `F · v`, and the kick and the mix use `P^{-1} F`.
- Dogleg updates its trust radius from the dogleg step.
  Its Euclidean ceiling is `maxmove` rather than a per-atom displacement cap.
  A cap still limits the accepted trial.
  Nocedal and Wright, algorithm 4.1.
  The 0.2 per-atom default added in 0.4.1 used that cap as the ceiling and fed the clipped length to the boundary test, so the radius stayed near its initial value on Morse bulk.
- The crate is `rgmin`, at `OmniPotentRPC/rgmin`; it was `xtsci-optimize` under `HaoZeke`.
  The C ABI renames with it in one pre-publication sweep, to `rgmin_*` symbols and `rgmin.h`.
  The `xts::optimize` C++ namespace remains for source compatibility.
- The strong-Wolfe zoom proposes cubic-Hermite trials with both bracket slopes (Nocedal-Wright eq. 3.59) behind interior guards; measured on the LJ75 hopping battery this cut force calls per hop from 46 to 43.
- Every solver's length-n algebra flows through the `vecops` seam.
  The seam carries a DLPack-device-tagged `Vector` handle.
  Construction refuses a device tag without a kernel backend and never stages it through the host.
- Under `Accept::None`, an L-BFGS trial on a curved kind that the box refuses returns `Error::OffManifold` instead of `Error::Oracle`.
  The message of `Error::OffManifold` now covers L-BFGS as well as `Method::Fire`.

### Added

- `rgmin_solver_set_box`: per-coordinate HiGHS box on `x + p`.
  A NULL side is unbounded.
  Same status as `set_highs` (0, or 1 without the `highs` feature).
  `rgmin_solver_set_trust` sets the L_inf radius; `rgmin_solver_add_equality` / `rgmin_solver_clear_equalities` carry `a · p = rhs`.
  `HighsStep.lo` / `hi` are per-coordinate vectors (length 1 is uniform).
  `abi_minor` 22.
- `ManifoldKind::CenteredMatrix`: manopt `centeredmatrixfactory`.
  Packed row-major `m n`.
  Projection is the centering operator (`X 1 = 0` by default, or `1^T X = 0`), retraction is `X + U` then center, transport is the identity.
  C token 22.
  Tokens 7-10 stay reserved.
  `abi_minor` 21.
- `ManifoldKind::Positive`: manopt `positivefactory`.
  Packed length `n` (positive orthant / positive reals).
  Projection is the identity, retraction is `x ⊙ exp(v ⊘ x)`, transport is the identity.
  C token 21.
  Tokens 7-10 stay reserved.
  `abi_minor` 20.
- `ManifoldKind::SphereComplex`: manopt `spherecomplexfactory`.
  Interleaved `(re, im)` pairs of length `2 n`.
  Projection is `v - Re(x^* v) x`, retraction is `(x+v)/||x+v||`, transport is projection at arrival.
  C token 20.
  Tokens 7-10 stay reserved.
  `abi_minor` 19.
- `ManifoldKind::MultinomialSymmetric`: manopt `multinomialsymmetricfactory`.
  Packed row-major `n^2`, `n >= 2`.
  Fisher-orthogonal projection solves `(I + X) alpha = V 1`, retraction is `X ⊙ exp(V ⊘ X)` then Sinkhorn then symmetrize, transport is projection at arrival.
  C token 19.
  Tokens 7-10 stay reserved.
  `abi_minor` 18.
- `ManifoldKind::MultinomialDoublyStochastic`: manopt `multinomialdoublystochasticfactory`.
  Packed row-major `n^2`, `n >= 2`.
  Fisher-orthogonal projection solves the `[I X; X^T I]` saddle, retraction is `X ⊙ exp(V ⊘ X)` then Sinkhorn, transport is projection at arrival.
  C token 18.
  Tokens 7-10 stay reserved.
  `abi_minor` 17.
- `ManifoldKind::Constant`: manopt `constantfactory`.
  Singleton of packed length `n`.
  Projection and transport are the zero tangent, retraction is the fixed point.
  C token 17.
  Tokens 7-10 stay reserved.
- `ManifoldKind::EuclideanComplex`: manopt `euclideancomplexfactory(n)`.
  Interleaved `(re, im)` pairs of length `2 n`.
  Projection is the identity, retraction is `x + v`, transport is the identity.
  C token 16.
  Tokens 7-10 stay reserved.
- `ManifoldKind::SkewSymmetric`: manopt `skewsymmetricfactory`.
  Packed row-major `n^2`, `n >= 2`.
  Projection is `multiskew` (`0.5 (A - A^T)`), retraction is `X + U`, transport is the identity.
  C token 15.
- `ManifoldKind::Symmetric`: manopt `symmetricfactory`.
  Packed row-major `n^2`.
  Projection is symmetrization, retraction is `X + U`, transport is the identity.
  C token 14.
- `ManifoldKind::ComplexCircle`: manopt `complexcirclefactory(n)`, interleaved `(re, im)` pairs of length `2 n`.
  Projection and retraction keep each pair on `S^1`.
  C token 13.
- Typed lowest-mode waist: closed `EigensolverKind` (Lanczos through EigenExa, `schema/eigen.capnp`) and `EigenParams` (`nev`, `krylov`, `max_iter`, `tol`).
  Lanczos, Rayleigh-Ritz, Jacobi-Davidson, and LOBPCG run matrix-free.
  Other named backends return `Error::EigenUnavailable` / `RGMIN_UNAVAILABLE`.
  No string keys.
- Matrix-free Newton: the `HessianVector` trait, a finite-difference action wrapper, Steihaug-Toint CG inside a Nocedal-Wright trust region (`minimize_newton_cg`), and preconditioned CG with the Conn-Gould-Toint metric recurrences (`steihaug_pcg`).
- `NystromPrecond`: the Frangella-Tropp-Udell randomized sketch as a CG preconditioner; randomness lives only in the sketch, and the test suite pins the preconditioned step to the plain step.
- `minimize_recognized`: per-iterate basin recognition with the caller's substitute carried out under a flag.
- Lean proofs (Mathlib) for the zoom guard and its geometric envelope, the Steihaug boundary root, preconditioner scale invariance, the bounds on the trust-radius update, and the sketch's positive semidefiniteness, indexed in `docs/orgmode/reference/proofs.org`.
- Diataxis explanation pages deriving the line search, the secant family, trust regions, the scaled conjugate gradient (SCG) method, and the randomized preconditioning.

### Fixed

- A non-finite gradient can no longer satisfy the convergence test under either gradient norm.
- The energy-accept fallback faces the same test as the step it replaces.
  If the fallback also fails, the report gives the position unmoved.
- Session nonlinear CG restarts from steepest descent after `Accept::Energy` or `Accept::Nonmonotone` refuses a step.
  The refused direction used to be retried from the same point.
  Polak-Ribiere on boxed Rosenbrock 2D from `(-1.2, 1.0)` stayed at `f = 3.742860`.
  `Accept::None` is unchanged.
- Session Barzilai-Borwein drops its stored `(s, y)` pair after `Accept::Energy` or `Accept::Nonmonotone` refuses a step, so the next call starts from the `istep` length.
  The refused spectral length used to be retried from the same point.
  On boxed Rosenbrock 2D from `(-1.2, 1.0)` the energy stayed at `f = 0.116646`.
  `Accept::None` is unchanged.
- Session BFGS and SR1 under `Accept::Energy` or `Accept::Nonmonotone` take `istep` along the starting identity and rescale it by `s·y / y·y` (Nocedal-Wright 6.20) before the first update, as L-BFGS does with an empty memory.
  The raw `-g` step rose on all ten halvings, so on boxed Rosenbrock 2D from `(-1.2, 1.0)` they stayed at `f = 24.2`.
  A refused step resets the matrix to that identity, so SR1 no longer retries an uphill direction from the same point.
  `Accept::None` is unchanged.
- SR2 is a symmetric secant update.
  The `sr2.hpp` map `B += δ (y + Bs)^T / (δ·s)`, with `δ = y - Bs`, gives `B+ s - y = 2 (s·Bs) δ / (δ·s)`.
  It broke the secant equation (Nocedal-Wright 6.6) and left `B` asymmetric.
  Once `s·Bs` exceeded `s·y`, it doubled `B` along `s` on every step, so the steps halved and SR2 stalled away from a stationary point.
  SR2 now applies Powell's symmetrization with `c = y + Bs`: `B += (δ c^T + c δ^T) / (c·s) - (δ·s) c c^T / (c·s)^2`.
  With `a = s·y` and `b = s·Bs` both nonzero, that is the Broyden class (6.32) with `φ = a (a - b) / (a + b)^2`.
  It is not Powell symmetric Broyden (`c = s`).
  A symmetric `B` stays exactly symmetric in floating point.
- Session SR2 under `Accept::Energy` or `Accept::Nonmonotone` starts as BFGS and SR1 do.
  It takes `istep` along `B = I`, sets `B = I y·y / s·y` before the first update, and resets `B` to `I` after a refused step.
  On boxed Rosenbrock 2D from `(-1.2, 1.0)` it used to stay at `f = 24.2`.
  `Accept::None` is unchanged.
- A C session created with `istep = 0` sets its step scale to `min(1, 1/||g||)` at the first energy-tested steepest, BFGS, SR1, SR2, BB, or unpreconditioned CG step.
  The scale outlasts that step and stays until `forget` or `rebase`.
  Steepest descent and CG multiply every later gradient term by it, so the cap shortens all their steps.
  BFGS, SR1, and SR2 use it while the matrix is the starting identity, and BB when it has no pair or no positive curvature.
  SciPy BFGS starts its search at `min(1, 1.01/||g||)`, and L-BFGS-B at `1/||d||`.
  The raw `-g` step rose on every energy halving, so from `(-1.2, 1.0)` on Rosenbrock 2D these sessions stayed at `f = 24.2`.
  A positive `istep` and `Accept::None` are unchanged.
- Session steepest descent, nonlinear CG, BB, BFGS, SR1, and SR2 return `Error::AcceptStalled` when `Accept::Energy` or `Accept::Nonmonotone` refuses the steepest restart that follows a refused step.
  Each later call would retry that restart from the same point, at eleven oracle calls per step.
  C sessions report `RGMIN_INTERNAL_ERROR`.
  `Accept::None` is unchanged.
- Failed C callbacks return NaN-filled gradients and Hessians rather than fabricated zeros or identity matrices.
- The foreign function interface (FFI) waist reuses standing DLPack shells per solve instead of allocating per evaluation: +26 percent evaluations per second at n=30, +19 percent at n=225, identical trajectories.
- HiGHS thread setup serializes through `std::sync::Once` instead of racing on the environment.
- The `par` feature keeps vectors under 65536 elements on the serial path.
  At those sizes the rayon reductions measured slower than serial.

## [0.2.0]

Rust rewrite of the C++ xtsci-optimize: solvers over eindir `DifferentiableObjective`, session C ABI, manifolds, HiGHS-projected steps.
The C++ xtensor history is `0.0.1` on the previous `main`.
