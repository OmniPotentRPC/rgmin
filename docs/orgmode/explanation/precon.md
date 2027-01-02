# Exp, Lindh, and the bonded metric

## Exp, Lindh, and the bonded metric

Three sparse symmetric positive definite matrices share one conjugate-gradient solver and one rule for the matrix and its energy scale between the steps of a session. Exp is preconditioned by an incomplete Cholesky factor. Lindh and the bonded metric are preconditioned by the inverses of their 3 by 3 diagonal blocks; the stiff bonds of an atom couple its three coordinates.

### Exp

Packwood, Kermode, Mones, Bernstein, Woolley, Gould, Ortner, and Csányi, J. Chem. Phys. 144, 164109 (2016), <https://doi.org/10.1063/1.4947024>.

The caller supplies the neighbour list. The weight on a pair is `exp(-A (r / r_nn - 1))` with `A = 3`. Off-diagonal blocks are `-μ c_ij I_3`. The diagonal is `μ (C_stab + sum_j c_ij) I_3` with `C_stab = 0.1`. In a periodic cell `c_ij` is the sum over the images of the pair, so a supercell has the matrix of its cell. A list without distances gives every pair its nearest image. `r_nn` is the largest per-atom nearest-neighbour distance, where the own image of an atom is a neighbour too.

Because `P = A (x) I_3` is the Kronecker product of an `N x N` scalar graph matrix `A` with `I_3`, `Exp` stores `A` once in scalar CSR form (`2 E + N` entries rather than `3 (2 E + N)`) and applies each row to all three Cartesian components at once, which cuts CSR memory and matrix-vector memory traffic by `3x`. The sums of a row run in a fixed order and the weights use one portable libm, so the matrix and a product have the same bits on every host.

For `μ > 0` and `C_stab > 0`, `A` has positive diagonal entries, nonpositive off-diagonal entries, and strict row-sum margin `μ C_stab`, so `A` is a symmetric M-matrix. Its inner PCG preconditioner defaults to `ExpPcKind::BlockIc0`: zero-fill incomplete Cholesky (Meijerink and van der Vorst, Math. Comp. 31, 148 (1977), <https://doi.org/10.1090/S0025-5718-1977-0438681-4>) on fixed 1,024-atom diagonal blocks of `A`, with `ExpPcKind::Jacobi` retained as an opt-in diagonal preconditioner. The entries of the factor below the diagonal are single precision. On 3x3x3, 4x4x4, and 6x6x6 copper vacancy Morse supercells (107, 255, and 863 atoms; Makri, Ortner, and Kermode, J. Chem. Phys. 150, 094109 (2019), <https://doi.org/10.1063/1.5064465>), `BlockIc0` stores the full global IC(0) factor in a single block and cuts cold PCG iterations from 20, 25, and 36 down to 8, 9, and 12.

### Lindh

Lindh, Bernhardsson, Karlström, and Malmqvist, Chem. Phys. Lett. 241, 423 (1995), <https://doi.org/10.1016/0009-2614(95)00646-L>.

The matrix is a model Hessian, a sum of squares `k (dq/dx) (dq/dx)^T` over the distances, the angles and the torsions of the bonded atoms. `with_dihedrals(false)` leaves the torsions out. A pair at the distance `r` has the weight `ρ = exp(α (r_ref² - r²))`. The paper gives `α` and `r_ref` for every pair of element rows: H and He, Li to Ne, Na and heavier.

| coordinate | force constant |
|----|----|
| distance i j | 0.45 ρ<sub>ij</sub> hartree/bohr² |
| angle i j k | 0.15 ρ<sub>ij</sub> ρ<sub>jk</sub> hartree/rad² |
| torsion i j k l | 0.005 ρ<sub>ij</sub> ρ<sub>jk</sub> ρ<sub>kl</sub> hartree/rad² |

A pair is a bond at a weight of at least 1e-3. An angle or a torsion counts when the product of its weights is at least 3e-3. A bend of that product has 0.012 eV/rad², which for an atom 1 Å from the vertex is an eighth of the default `c_stab`. When `r_cut` is set, every pair below it is a bond and every chain of bonds counts. `select_precon` takes this metric for H, B, C, N, O, F, Si, P, S, and Cl only.

In a periodic cell a pair is a bond for every image that is close enough, so a supercell has the matrix of its cell. A term counts when one of its atoms is free. The matrix of a system with frozen atoms is therefore the free block of the matrix of all its atoms.

A straight angle has no plane of its own, and it bends in two. The second plane fades in where the angle is within 10 degrees of straight. A torsion has no value where one of its legs is collinear with the central bond. It fades out between 20 and 10 degrees from that central bond.

The terms are added in the order of the atom numbers, and the exponential is the portable libm, so the bits of the matrix depend on neither the thread count nor the host.

The solves of this metric and of the bonded one are preconditioned by the inverses of the 3 by 3 diagonal blocks. A block that is almost singular, with a leading minor below 1e-12 in units of its largest diagonal entry, has the inverse of its diagonal instead. The rule applies in any unit of energy and length.

### Bonded metric

Makri, Ortner, and Kermode, J. Chem. Phys. 150, 094109 (2019), <https://doi.org/10.1063/1.5064465>, when the curvatures are that field's. The matrix is the reduced (absolute-curvature) Hessian, which matches ASE `FF` with `hessian='reduced'`. ASE's default is `spectral`. `bonded_terms` with caller-supplied constants is the same matrix and is a bonded geometric metric until those constants are the field's. `bonded_terms_in_cell` finds the bonds and angles of a periodic cell. A pair of atoms is one bond there, to the nearest image.

Harmonic bonds and angles, Morse bonds, and harmonic torsions are the Rust terms. The C struct carries the harmonic bonds and angles. Morse and the FF torsion stay in Rust. The flag `dihedrals` is the one of Lindh's torsions. Angles and torsions near a line follow the rules of the Lindh metric. There ASE leaves a straight angle without stiffness.

### Which one

`select_precon` reads the geometry, the atomic numbers, and the optimiser. `RGMIN_PRECON_AUTO` uses the session's own method, so C does not pass the family.

| optimizer | geometry | atoms | elements | field | choice |
|----|----|----|----|----|----|
| FIRE | any | any | any | any | identity |
| L-BFGS, CG | bulk, surface | \>= 100 | any | ignored | Exp |
| L-BFGS, CG | bulk, surface | \< 100 | any | ignored | identity |
| L-BFGS, CG | molecule, cluster | \<= N<sub>LINDH</sub> | Lindh set | no | Lindh |
| L-BFGS, CG | molecule, cluster | \> N<sub>LINDH</sub> | Lindh set | no | Exp at \>= 100, else identity |
| L-BFGS, CG | molecule, cluster | any | Lindh set | yes | bonded metric |
| L-BFGS, CG | molecule, cluster | \>= 100 | metal or noble gas | ignored | Exp |
| L-BFGS, CG | molecule, cluster | \< 100 | metal or noble gas | ignored | identity |

The 100-atom line is ASE's `PreconLBFGS` rule. The bench has no bulk below 100 atoms and no Cu147. The copper vacancy, 2047 atoms, is the bulk row that uses Exp (L-BFGS 16 calls with none, 11 with Exp). Water is the Lindh molecule (L-BFGS 5 calls, the same as none). Ar38 and Pt7 are the identity clusters. Lindh on lj38 ends at −164.88 against −167.77. The bonded metric on pt7 takes 18, 29, and 78 calls against 10, 18, and 49, and on lj38 it ends at −166.65, so the field is taken only for the covalent set.

`N_LINDH` is 2,000.

### The solve

A solve is preconditioned conjugate gradients. It stops when `||r||_2 <= rtol ||b||_2`. In a session that finds the energy scale itself `rtol` is 1e-3, because the matrix is a model there and a closer solve with it saves no step. With a scale of the caller, and for a matrix outside of a session, it is `DEFAULT_PRECON_RTOL = 1e-8`. `with_rtol` sets another tolerance. A metric keeps the vectors of its solves, so a further solve allocates only its result vector. With `with_warm_start(true)`, the default, a solve starts from the multiple of the last solution that is closest to the new one in the norm of `P`, when that start leaves less than 95 % of the residual. A clone of a metric has a last solution of its own.

A dot product (`precon::dot`) takes one compensated sum for each chunk of 1,024 numbers and adds the chunk values with `two_sum` along one binary tree. The rows of a product and that tree depend on the matrix and on the length of the vectors alone, so 1, 2, 3, and 8 threads give the same bits.

### Threads

A metric works on one thread by default. `with_threads(t)` on `ExpParams`, `LindhParams`, or `FfParams`, or `Solver::set_threads(t)`, gives it `t` threads. A metric without a number uses the Rayon pool that its caller runs on, and `with_threads(1)` keeps it on one thread there.

The loops of a product and of a solve are cut into pieces of about 20 µs; waking a thread for less work costs more than it saves. Exp also computes its weights and its incomplete factor on these threads. The assembly of the Lindh and of the bonded metric runs on the calling thread. A metric below `N_PAR_EXP_APPLY`, `N_PAR_EXP_SOLVE`, `N_PAR_LINDH_APPLY`, `N_PAR_LINDH_SOLVE`, or `N_PAR_ASSEMBLE` atoms stays on one thread for that operation, whatever number is set.

For a band such as NEB, `Exp::assemble_batch` and `Exp::solve_batch` share the threads among the images and return the results in the order of the images.

### H0 and the metric

L-BFGS multiplies its compact Hessian approximation by an initial scale. Installing `P` sets that scale to `P^{-1}`, which is one application of the solve. The two-loop recurrence then runs in the Euclidean pair inner product, started from a Newton step in `P`.

Nonlinear CG needs the inner product that defines conjugacy, and that is the one of `P`. The search direction starts from `-P^{-1} g`. The same `μ` that scales `P` scales the direction, so the first trial step along it is order 1. Opening the line search at the control step (0.01 in the bench) spends multiple extrapolations climbing back to that step. The opening trial is Nocedal-Wright equation 3.60, and 1 on the first iteration when a metric is installed. A rebuilt `P` restarts the recurrence at steepest descent because the stored `P^{-1} g` was formed with the old matrix.

FIRE 2.0 accelerates and mixes its velocity along `P^{-1} F`, with lengths measured in `P`, when `Solver::set_fire_metric_kick(true)` is set or `FireVariant::Guenole2020` is chosen. Without either it follows the raw force and leaves the metric unused. FIRE 1.0 accelerates along the raw force and mixes toward `P^{-1} F`.

### The matrix and the energy scale in a session

The metric is `μ P`. A model of the geometry gives the ratios of the stiffnesses, and the energy scale `μ` fits their size to the objective. `with_mu` sets a scale that stays. Without it the session finds the scale, in a way that depends on the method.

L-BFGS forms each direction anew from its pairs and from `H_0`, so the matrix and the scale can change at every step. A session assembles the matrix at every point it steps from; a stiff bond that has turned is soft along its old direction. The scale comes from the last step. With its displacement `s` and the change `y` of the gradient over it,

``` example
μ = (yᵀ P⁻¹ y) / |sᵀ y|
```

(Oren and Luenberger, Management Science 20, 845 (1974), <https://doi.org/10.1287/mnsc.20.5.845>). That ratio is the length of `y` to the length of `s` in the metric, over the cosine of the angle between them. The cosine counts as at least 0.1; a step at right angles to its change of the gradient would show a scale without bound. A step of negative curvature gives the size of that curvature. One loose solve gives `yᵀ P⁻¹ y` to about 1e-3. The first step has no step before it, takes `μ = 1` and ends at the step cap. No part of this evaluates the objective.

Exp with the distances of the caller is one matrix until the caller installs another list. The descriptor metric costs more than a step, so it stays until an atom has moved half its rebuild radius, and a probe gives its first scale.

Nonlinear CG restarts in a new matrix, and FIRE mixes its velocity in the old one. These two, steepest descent and ODE12r therefore keep the matrix until an atom has moved half a nearest-neighbour distance, and find `μ` once with a probe: the Rayleigh quotient of a sine displacement against the matrix at `μ = 1`, equations 14 and 15 of Packwood et al. The gradient at the displaced point is an extra force evaluation and is counted with the other force calls. `with_recalc_mu(true)` assembles and probes at every step of any session.

ASE's `estimate_mu` replaces a value below 1 with 1. rgmin keeps the estimate by default; that floor is in eV/Å² and so depends on the units of energy and length. `ExpParams::floor_mu`, `Solver::set_exp_mu_floor` and `rgmin_solver_set_exp_mu_floor` turn it on. An estimate that is not finite leaves the previous scale, or 1 when none exists.
