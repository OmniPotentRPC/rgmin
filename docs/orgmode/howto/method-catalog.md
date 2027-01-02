# Run every method family

## Run every method family

This page routes to every solver method in the crate. Each row names the constructor or token, a runnable example, and the primary literature. The linked focused page explains the parameters without repeating that material here.

### Optimizers

The session driver in `examples/tutorial_session.rs` constructs `Solver::new(Method::lbfgs(), Control::default(), 2)`. A `Method` value in the second column replaces `Method::lbfgs()` in that call. `minimize_rlbfgs`, `Solver::set_fire_abc`, and `minimize_scg` are not `Method` values. `examples/tutorial_newton.rs` calls `minimize_newton` with `NewtonKind::Shifted` only. The commands are:

``` console
cargo run --locked --example tutorial_session
cargo run --locked --example tutorial_newton
```

| Method | Constructor or token | Runnable guide | Literature |
|----|----|----|----|
| Steepest descent | `Method::Steepest` |  | Nocedal and Wright, [10.1007/978-0-387-40065-5](https://doi.org/10.1007/978-0-387-40065-5) |
| GROMACS conjugate gradient | `Method::GromacsCg` |  | GROMACS 2025.4 `do_cg`, [nstcgsteep](https://manual.gromacs.org/current/user-guide/mdp-options.html#mdp-nstcgsteep) |
| GROMACS steepest descent | `Method::GromacsSteep` |  | GROMACS integrator steep. The refused-trial factor defaults to 0.5. |
| GROMACS L-BFGS | `Method::GromacsLbfgs` |  | GROMACS 2023.3 `do_lbfgs`. The correction-pair default is 10. |
| Gaussian process minimizer | `Method::GpMin` |  | Garijo del Río, Mortensen, and Jacobsen, [10.1103/PhysRevB.100.104103](https://doi.org/10.1103/PhysRevB.100.104103) |
| Riemannian conjugate gradient | `Method::rcg()` |  | Sato, [10.1007/978-3-030-62391-3](https://doi.org/10.1007/978-3-030-62391-3) |
| Riemannian L-BFGS | `minimize_rlbfgs` |  | Huang, Absil, and Gallivan, [10.1137/17M1127582](https://doi.org/10.1137/17M1127582); limited-memory two-loop, Huang, Gallivan, and Absil, [10.1137/140955483](https://doi.org/10.1137/140955483) |
| L-BFGS | `Method::lbfgs()` |  | Nocedal, [10.1090/S0025-5718-1980-0572855-7](https://doi.org/10.1090/S0025-5718-1980-0572855-7) |
| BFGS | `Method::Bfgs` |  | Fletcher, [10.1093/comjnl/13.3.317](https://doi.org/10.1093/comjnl/13.3.317) |
| SR1 | `Method::Sr1` | `cargo test --test quasi` | Nocedal and Wright, [10.1007/978-0-387-40065-5](https://doi.org/10.1007/978-0-387-40065-5) |
| SR2 | `Method::Sr2` | `cargo test --test quasi` | Powell, A new algorithm for unconstrained optimization, in Nonlinear Programming, Academic Press, 1970. |
| Adam | `Method::adam()` | `cargo test --test first_order_step_policy` | Kingma and Ba, [10.48550/arXiv.1412.6980](https://doi.org/10.48550/arXiv.1412.6980) |
| Particle swarm | `Method::pso()` | `cargo test --test pso` | Kennedy and Eberhart, [10.1109/ICNN.1995.488968](https://doi.org/10.1109/ICNN.1995.488968) |
| FIRE 1.0 | `Method::fire(FireKind::V1)` |  | Bitzek et al., [10.1103/PhysRevLett.97.170201](https://doi.org/10.1103/PhysRevLett.97.170201) |
| FIRE 2.0 | `Method::fire(FireKind::V2)` |  | Guénolé et al., [10.1016/j.commatsci.2020.109584](https://doi.org/10.1016/j.commatsci.2020.109584) |
| ABC-FIRE | `Solver::set_fire_abc(true)` |  | Echeverri Restrepo and Andric, [10.1016/j.commatsci.2022.111978](https://doi.org/10.1016/j.commatsci.2022.111978) |
| Barzilai-Borwein | `Method::Bb` | `cargo test --test first_order_step_policy` | Barzilai and Borwein, [10.1093/imanum/8.1.141](https://doi.org/10.1093/imanum/8.1.141) |
| Quick-min | `Method::QuickMin` | `cargo test --test quickmin_options` | Projects the velocity onto the force when that inner product is non-negative, and sets the velocity to zero otherwise, then takes an Euler step. |
| MDMin | `Method::MdMin` | `cargo test --test mdmin_session` | Velocity Verlet. An uphill projection clears the velocity; a downhill projection replaces it. |
| ODE12r | `Method::Ode12r` | `cargo test --test ode12r_session` | Makri, Ortner, and Kermode, [10.1063/1.5064465](https://doi.org/10.1063/1.5064465) |
| GDIIS | `Method::diis()` | `cargo test --features capi --test c_abi` | Császár and Pulay, [10.1016/S0022-2860(84)87198-7](https://doi.org/10.1016/S0022-2860(84)87198-7) |
| Scaled conjugate gradient | `minimize_scg` |  | Møller, [10.1016/S0893-6080(05)80056-5](https://doi.org/10.1016/S0893-6080(05)80056-5) |
| eOn conjugate gradient | `Method::eon_cg()` |  | The token selects the Polak-Ribiere coefficient and `Restart::powell` at threshold 0.5. `should_restart` compares the gradient with the previous gradient, and `minimize_eon_cg` compares the force with the previous force: the previous direction is kept only when the absolute inner product of the new gradient with the previous gradient is less than half the squared norm of the previous gradient. A session step calls `should_restart_metric` with `z = P^{-1} g` when a metric is installed, and with `z = g` otherwise. Polak and Ribiere, [10.1051/m2an/196903r100351](https://doi.org/10.1051/m2an/196903r100351) |

`examples/tutorial_cg.rs` starts from `EonCg::default()`, sets the gradient tolerance and the iteration cap, and calls `minimize_eon_cg`. The file names no `Conjugacy` value. Run it with `cargo run --locked --example tutorial_cg`.

| Coefficient | Rust value | Literature |
|----|----|----|
| Fletcher-Reeves | `Conjugacy::FletcherReeves` | Fletcher and Reeves, [10.1093/comjnl/7.2.149](https://doi.org/10.1093/comjnl/7.2.149) |
| Polak-Ribiere | `Conjugacy::PolakRibiere` | Polak and Ribiere, [10.1051/m2an/196903r100351](https://doi.org/10.1051/m2an/196903r100351); Nocedal and Wright, [10.1007/978-0-387-40065-5](https://doi.org/10.1007/978-0-387-40065-5) |
| Polak-Ribiere plus | `Conjugacy::PolakRibierePlus` | Gilbert and Nocedal, [10.1137/0802003](https://doi.org/10.1137/0802003); Nocedal and Wright, [10.1007/978-0-387-40065-5](https://doi.org/10.1007/978-0-387-40065-5) |
| Hestenes-Stiefel | `Conjugacy::HestenesStiefel` | Hestenes and Stiefel, [10.6028/jres.049.044](https://doi.org/10.6028/jres.049.044) |
| Dai-Yuan | `Conjugacy::DaiYuan` | Dai and Yuan, [10.1137/S1052623497318992](https://doi.org/10.1137/S1052623497318992) |
| Conjugate descent | `Conjugacy::ConjugateDescent` | Fletcher, Practical Methods of Optimization, 2nd ed., Wiley, 1987, reissued as [10.1002/9781118723203](https://doi.org/10.1002/9781118723203), whose record is dated 2000 |
| Hager-Zhang | `Conjugacy::HagerZhang` | Hager and Zhang, [10.1137/030601880](https://doi.org/10.1137/030601880) |
| Liu-Storey | `Conjugacy::LiuStorey` | Liu and Storey, [10.1007/BF00940464](https://doi.org/10.1007/BF00940464) |
| FR-PR hybrid | `Conjugacy::FrPr` | Nocedal and Wright, [10.1007/978-0-387-40065-5](https://doi.org/10.1007/978-0-387-40065-5) |
| Bounded hybrid | `Conjugacy::hybrid(a, b, take_max)` | The larger or the smaller of the two child coefficients, distinct from the Gilbert-Nocedal hybrid. |

### Line searches

`examples/tutorial_linesearch.rs` builds only `LineSearch::wolfe` and drives `SuppliedSearch` with the value and gradient the caller supplies:

``` console
cargo run --locked --example tutorial_linesearch
```

| Search | Constructor | Literature |
|----|----|----|
| Brent | `LineSearch::brent(maxiter, tol)` | Brent, Algorithms for Minimization without Derivatives (1973). |
| Armijo backtracking | `LineSearch::backtracking(c, beta, maxiter)` | Nocedal and Wright, [10.1007/978-0-387-40065-5](https://doi.org/10.1007/978-0-387-40065-5) |
| Goldstein | `LineSearch::goldstein(c, beta, maxiter)` | Goldstein, [10.1137/0303013](https://doi.org/10.1137/0303013) |
| Strong Wolfe | `LineSearch::wolfe(c1, c2, maxiter)` | Armijo and strong curvature. Wolfe, [10.1137/1011036](https://doi.org/10.1137/1011036), states the one-sided curvature test. |

is the runnable guide. explains termination and interpolation.

### Trust regions

`examples/tutorial_newton.rs` runs only `NewtonKind::Shifted`. `examples/tutorial_saddle.rs` climbs to a first-order saddle with `SaddleClimb`. `cargo test --test newton_cg_morse` runs the two matrix free forms. `cargo test --test irc_trust` runs the mass weighted IRC sphere.

| Method | Entry | Literature |
|----|----|----|
| Shifted Newton | `Method::newton(NewtonKind::Shifted)` | Banerjee et al., [10.1021/j100247a015](https://doi.org/10.1021/j100247a015) |
| Rational function optimization | `Method::newton(NewtonKind::Rfo)` | Baker, [10.1002/jcc.540070402](https://doi.org/10.1002/jcc.540070402) |
| Dense dogleg | `Method::Dogleg` | Nocedal and Wright, [10.1007/978-0-387-40065-5](https://doi.org/10.1007/978-0-387-40065-5) |
| Newton-CG | `Method::NewtonCg` | Steihaug, [10.1137/0720042](https://doi.org/10.1137/0720042) |
| Nyström Newton-PCG | `Method::NewtonPcg` | Frangella, Tropp, and Udell, [10.1137/21M1466244](https://doi.org/10.1137/21M1466244) |
| Riemannian trust region | `rtr::minimize_rtr` | Absil, Mahony, and Sepulchre, [10.1515/9781400830244](https://doi.org/10.1515/9781400830244) |
| IRC trust sphere | `IrcTrust` | Gonzalez and Schlegel, [10.1063/1.456010](https://doi.org/10.1063/1.456010) |

gives the model and radius rules.

### Manifolds and retractions

lists every `ManifoldKind` token, its packing, projection, retraction, transport, Rust setup, and C setup. Run all factory examples with:

``` console
cargo test --locked --test manifold_factories --test manifold_public_helpers
python -m pytest python/tests/test_manifold.py -q
```

The QR and polar Stiefel retractions are `StiefelRetraction::Qr` and `StiefelRetraction::Polar`. SPD uses `SpdMetric::AffineInvariant` or `SpdMetric::LogEuclidean`. Products, powers, subspace spheres, rigid quotients, and all token factories use the same runnable page. The primary references are Absil, Mahony, and Sepulchre, [10.1515/9781400830244](https://doi.org/10.1515/9781400830244), and Boumal, [10.1017/9781009166164](https://doi.org/10.1017/9781009166164). The mass weighted rigid layer follows Page and McIver, [10.1063/1.454172](https://doi.org/10.1063/1.454172).

### Preconditioners

gives a runnable `Solver::set_precon` example. Run the complete examples with `cargo test --locked --test precon`.

| Method | Entry | Literature |
|----|----|----|
| Identity | `PreconChoice::Identity` | Nocedal and Wright, [10.1007/978-0-387-40065-5](https://doi.org/10.1007/978-0-387-40065-5) |
| Exponential geometry | `PreconSpec::Exp` | Packwood et al., [10.1063/1.4947024](https://doi.org/10.1063/1.4947024) |
| Lindh model | `PreconSpec::Lindh` | Lindh et al., [10.1016/0009-2614(95)00646-L](https://doi.org/10.1016/0009-2614(95)00646-L) |
| Bonded force field | `PreconSpec::Ff` | Makri, Ortner, and Kermode, [10.1063/1.5064465](https://doi.org/10.1063/1.5064465) |
| Diagonal Jacobi | `DiagonalJacobi` | Inverse-diagonal scaling of the residual. Davidson, [10.1016/0021-9991(75)90065-0](https://doi.org/10.1016/0021-9991(75)90065-0), defines the Davidson eigensolver. |
| Three by three block Jacobi | `Block3Jacobi` | Inverse 3-by-3 blocks on a 3N packing, a block generalization of the diagonal preconditioner in Davidson, [10.1016/0021-9991(75)90065-0](https://doi.org/10.1016/0021-9991(75)90065-0). |
| Nyström | `NystromPrecond` | Frangella, Tropp, and Udell, [10.1137/21M1466244](https://doi.org/10.1137/21M1466244) |

### Eigensolver backends

`examples/tutorial_lowest_eigenpairs.py` calls `lowest_eigenpairs`, block LOBPCG. `cargo test --locked --test eigen_options_capi` passes kind 0 (`EigensolverKind::Lanczos`) and rejects kind 271. It does not call the other `EigensolverKind` values. Linked backend integration runs through the `backends` CI job.

Goswami, Gunde, and Jónsson, [10.3389/fchem.2026.1807063](https://doi.org/10.3389/fchem.2026.1807063), pair CI-NEB with minimum-mode following. Goswami et al., [10.1021/acs.jctc.5c00866](https://doi.org/10.1021/acs.jctc.5c00866), use a dimer to estimate the lowest Hessian eigenmode inside minimum-mode following. Neither paper describes rgmin's EigensolverKind layer.

| Backend | Token | Literature |
|----|----|----|
| Lanczos | `EigensolverKind::Lanczos` | Lanczos, [10.6028/jres.045.026](https://doi.org/10.6028/jres.045.026) |
| Rayleigh-Ritz | `EigensolverKind::RayleighRitz` | Residual-expanded projection, the `gpr_optim` `lowestEigenpairRayleighRitz` routine. |
| Jacobi-Davidson | `EigensolverKind::JacobiDavidson` | Sleijpen and Van der Vorst, [10.1137/S0895479894270427](https://doi.org/10.1137/S0895479894270427) |
| LOBPCG | `EigensolverKind::Lobpcg` | Knyazev, [10.1137/S1064827500366124](https://doi.org/10.1137/S1064827500366124) |
| PRIMME | `EigensolverKind::Primme` | Stathopoulos and McCombs, [10.1145/1731022.1731031](https://doi.org/10.1145/1731022.1731031) |
| SLEPc | `EigensolverKind::Slepc` | Hernandez, Roman, and Vidal, [10.1145/1089014.1089019](https://doi.org/10.1145/1089014.1089019) |
| ChASE | `EigensolverKind::Chase` | Winkelmann, Springer, and Di Napoli, [10.1145/3313828](https://doi.org/10.1145/3313828) |
| ELPA and ELPA2 | `EigensolverKind::Elpa`, `EigensolverKind::Elpa2` | Marek et al., [10.1088/0953-8984/26/21/213201](https://doi.org/10.1088/0953-8984/26/21/213201) |
| SLATE | `EigensolverKind::Slate` | Gates, Kurzak, Charara, YarKhan, and Dongarra, [10.1145/3295500.3356223](https://doi.org/10.1145/3295500.3356223) |
| MAGMA | `EigensolverKind::Magma` | Tomov, Dongarra, and Baboulin, [10.1016/j.parco.2009.12.005](https://doi.org/10.1016/j.parco.2009.12.005) |
| cuSOLVER | `EigensolverKind::Cusolver` | NVIDIA, [cuSOLVER documentation](https://docs.nvidia.com/cuda/cusolver/) |
| DLA-Future | `EigensolverKind::DlaFuture` | Solcà, Simberg, Meli, Invernizzi, Reverdell, and Biddiscombe, |
| EigenExa | `EigensolverKind::EigenExa` | Imamura, Yamada, and Machida, [10.15669/pnst.2.643](https://doi.org/10.15669/pnst.2.643) |
| Dimer | `EigensolverKind::Dimer` | Goswami et al., [10.1021/acs.jctc.5c00866](https://doi.org/10.1021/acs.jctc.5c00866) |
| libkrylov | `EigensolverKind::Libkrylov` | Rappoport, Bekoe, Mohanam, Le, George, Shen, and Furche, [10.1002/jcc.27068](https://doi.org/10.1002/jcc.27068) |

### Krylov linear solvers

`gmres_right` and `gmres_right_block` are unrestarted right-preconditioned GMRES. Saad and Schultz, [10.1137/0907058](https://doi.org/10.1137/0907058). `GmresOptions::default` is `unrestarted(1e-8)`: the relative residual tolerance is 1e-8, and `max_iterations` is unset, so the cap is the system dimension. `GmresStatus` is `Converged`, `ZeroRightHandSide`, `Exhausted`, or `Stagnated`. A refusal is `GmresFailure` and carries a `KrylovRefusal` of `EmptySystem`, `Dimension`, `Tolerance`, `ZeroIterationBudget`, `NonFinite`, or `SingularProjectedSystem`.

`fgmres` is restarted flexible GMRES. Saad, [10.1137/0914028](https://doi.org/10.1137/0914028). `Fgmres::default` uses `rtol` 1e-8, `restart` 30, `max_products` 1000, and `stagnation` `None`. `FgmresStatus` is `Converged`, `Exhausted`, `Stagnated`, or `Breakdown`.

`minres_solve_bounded` and `minres_solve_precond` are matrix-free MINRES. The bounded solve stops on a recomputed true preconditioned residual. Paige and Saunders, [10.1137/0712047](https://doi.org/10.1137/0712047).

`minres_solve_with` and `minres_solve_precond_with` take `MinresOptions`. `with_radius` keeps the solution in a ball around zero, measured in the unknowns of the system and not of the preconditioner. The solve ends where the iterates first leave the ball, with `MinresStatus::TrustBoundary`. `with_acceptance(MinresAcceptance::Recurrence)` accepts on the residual of the recurrence and saves the product that recomputes it. `with_abs_tol` sets a floor for the residual norm beside the relative tolerance. `MinresRun::residual_history` stores the relative residual of every iterate.

``` rust
use rgmin::{MinresAcceptance, MinresOptions, MinresStatus, minres_solve_with};

let options = MinresOptions::new(1e-10, 3)
    .with_radius(1.0)
    .with_acceptance(MinresAcceptance::Recurrence);
let run = minres_solve_with(
    |v: &[f64]| Ok::<_, std::convert::Infallible>(vec![4.0 * v[0], -3.0 * v[1], 8.0 * v[2]]),
    &[4.0, -6.0, 16.0],
    |r| r.to_vec(),
    |z| z.to_vec(),
    options,
)?;
assert_eq!(run.status, MinresStatus::TrustBoundary);
```

### Constraints

contains runnable Rust, C, and C++ examples. Run the implementations with `cargo test --locked --test holonomic`.

| Algorithm | Selection | Literature |
|----|----|----|
| SHAKE | `ConstraintSolver::Shake` | Ryckaert, Ciccotti, and Berendsen, [10.1016/0021-9991(77)90098-5](https://doi.org/10.1016/0021-9991(77)90098-5) |
| LINCS | `ConstraintSolver::Lincs` | Hess, Bekker, Berendsen, and Fraaije, [J. Comput. Chem. 18, 1463 (1997)](https://doi.org/10.1002/(SICI)1096-987X(199709)18:12%3C1463::AID-JCC4%3E3.0.CO;2-H) |
| SETTLE | `with_settle(true)` | Miyamoto and Kollman, [10.1002/jcc.540130805](https://doi.org/10.1002/jcc.540130805) |
| RATTLE projection | `ConstraintAlgorithm::Rattle` | Andersen, [10.1016/0021-9991(83)90014-1](https://doi.org/10.1016/0021-9991(83)90014-1) |
