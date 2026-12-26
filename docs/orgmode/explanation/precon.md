# Exp, Lindh, and the bonded metric

## Exp, Lindh, and the bonded metric

Three sparse symmetric positive definite matrices share one conjugate-gradient solver and one rebuild rule. The matrix is held until the largest atomic move exceeds half the nearest-neighbour distance.

### Exp

Packwood, Kermode, Mones, Bernstein, Woolley, Gould, Ortner, and Csányi, J. Chem. Phys. 144, 164109 (2016), <https://doi.org/10.1063/1.4947024>.

The caller supplies the neighbour list. The weight on a pair is `exp(-A (r / r_nn - 1))` with `A = 3`. Off-diagonal blocks are `-μ c_ij I_3`. The diagonal is `μ (C_stab + sum_j c_ij) I_3` with `C_stab = 0.1`. Because `P = A ⊗ I_3` is the Kronecker product of an `N × N` scalar graph matrix `A` with `I_3`, `Exp` stores `A` once in scalar CSR form (`2 E + N` entries rather than `3 (2 E + N)`) and applies each row across all three Cartesian components at once, cutting CSR memory and matrix-vector bandwidth by `3×` while keeping `Exp::apply` bit-identical.

For `μ > 0` and `C_stab > 0`, `A` has positive diagonal entries, nonpositive off-diagonal entries, and strict row-sum margin `μ C_stab`, so `A` is a symmetric M-matrix. Its inner PCG preconditioner defaults to `ExpPcKind::BlockIc0`: zero-fill incomplete Cholesky (Meijerink and van der Vorst, Math. Comp. 31, 148 (1977), <https://doi.org/10.1090/S0025-5718-1977-0438681-4>) on fixed 1,024-atom diagonal blocks of `A`, with `ExpPcKind::Jacobi` retained as an opt-in diagonal preconditioner. On 3×3×3, 4×4×4, and 6×6×6 copper vacancy Morse supercells (107, 255, and 863 atoms; Makri, Ortner, and Kermode, J. Chem. Phys. 150, 094109 (2019), <https://doi.org/10.1063/1.5064465>), `BlockIc0` holds the full global IC(0) factor in a single block and cuts cold PCG iterations from 20, 25, and 36 down to 8, 9, and 12. The 3×3 SPD block inverse floors the leading 2×2 minor at eps\*s<sup>2</sup> and the determinant at eps\*s<sup>3</sup>, where s is the largest absolute entry of the block. Exact scale invariance holds for power-of-two scales.

`r_nn` is the largest per-atom nearest-neighbour distance. `μ` is the Rayleigh quotient of a sine probe against this matrix at `μ = 1`. The probe's shifted gradient is an extra force evaluation and is counted with the other force calls. ASE's `estimate_mu` replaces a value below 1 with 1. rgmin keeps the quotient by default. That cap is in eV/Å², so it is not invariant under a change of energy or length unit. `ExpParams::floor_mu`, `Solver::set_exp_mu_floor` and `rgmin_solver_set_exp_mu_floor` opt into the cap for a finite estimate. A ratio that is not finite stays an error, and the session keeps the previous scale, or 1 if it has none. The pair weight and the sine probe use one portable libm, so those bits match on x86<sub>64</sub> and aarch64.

### Lindh

Lindh, Bernhardsson, Karlström, and Malmqvist, Chem. Phys. Lett. 241, 423 (1995), <https://doi.org/10.1016/0009-2614(95)00646-L>.

The weights come from the paper's element tables for H, B, C, N, O, F, Si, P, S, and Cl. A metal or a noble gas is not in those tables. Pairs inside the cutoff come from a cell list: bins in lexicographic order, then the pairs sorted by atom index, so the matrix does not depend on the thread count.

### Bonded metric

Makri, Ortner, and Kermode, J. Chem. Phys. 150, 094109 (2019), <https://doi.org/10.1063/1.5064465>, when the curvatures are that field's. The matrix is the reduced (absolute-curvature) Hessian, which matches ASE `FF` with `hessian='reduced'`. ASE's default is `spectral`. `bonded_terms` with caller-supplied constants is the same matrix and is a bonded geometric metric until those constants are the field's. Harmonic bonds and angles, Morse bonds, and harmonic torsions are the Rust terms. The C struct carries the harmonic bonds and angles. Morse and the FF torsion stay in Rust. The Lindh torsion is a separate flag.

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

`N_LINDH` is 2,000. `Lindh` and `Ff` invert exact `3 × 3` symmetric per-atom diagonal blocks inside PCG instead of scalar diagonals. Across consecutive solves on a held metric, PCG reuses its workspace buffers, projects the previous solution onto the one-dimensional `P`-orthogonal Rayleigh subspace when that reduces the residual (`warm_start = true`), and stops when `||r||_2 <= rtol ||b||_2` relative to the force norm (`DEFAULT_PRECON_RTOL = 1e-8`; Packwood et al. 2016; Makri, Ortner, and Kermode 2019). Every PCG dot product (`precon::dot`) takes one compensated inner product per fixed 1,024-element leaf and adds the leaves with `two_sum` along a chunk-aligned binary split, with zero heap allocations.

Serial execution (`threads = 1`) is the default outside an installed multi-thread Rayon pool. Setting `with_threads(t)` on `ExpParams`, `LindhParams`, or `FfParams`, or `Solver::set_threads(t)`, threads pair assembly, block-IC(0) and `3 × 3` block-Jacobi construction, matrix-vector products, preconditioner solves, dot reductions, and PCG vector updates across `t` workers (`with_threads(1)` forces serial even inside an outer pool). When `threads` is unset inside an active Rayon pool under the `par` feature, ambient parallel loops engage at 512 atoms (`N_PAR_ASSEMBLE`, `N_PAR_EXP_APPLY`, `N_PAR_EXP_SOLVE`, `N_PAR_LINDH_APPLY`, `N_PAR_LINDH_SOLVE`). Because block boundaries and dot reduction trees depend only on vector length, 1, 2, 3, and 8 threads produce identical floating-point results. For multi-image band methods such as NEB, `Exp::assemble_batch` and `Exp::solve_batch` parallelize across images in slice order without nested pool oversubscription.

### H0 and the metric

L-BFGS multiplies its compact Hessian approximation by an initial scale. Installing `P` sets that scale to `P^{-1}`, which is one application of the solve. The two-loop recurrence then runs in the Euclidean pair inner product, started from a Newton step in `P`.

Nonlinear CG and FIRE need the inner product that defines conjugacy and the velocity mix. Both use `P` itself: the search direction is `-P^{-1} g`, and the FIRE velocity is mixed with that direction. The same `μ` that scales `P` scales the direction, so the first trial step along it is order 1. Opening the line search at the control step (0.01 in the bench) spends several extrapolations climbing back to that step. The opening trial is Nocedal-Wright equation 3.60, and 1 on the first iteration when a metric is installed. A rebuilt `P` restarts the recurrence at steepest descent because the stored `P^{-1} g` was formed with the old matrix.
