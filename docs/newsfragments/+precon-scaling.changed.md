`Exp` stores its matrix `P = A ⊗ I_3` once, with one row of `A` for each atom, instead of three times in a `3N × 3N` matrix. Its solves are preconditioned with a zero-fill incomplete Cholesky factor of `A` (`ExpPcKind::BlockIc0`) instead of the diagonal, which stays available as `ExpPcKind::Jacobi`.

`Lindh` and `Ff` are stored in 3 by 3 blocks, and the inverses of the diagonal blocks precondition their solves. A block that is almost singular, with a leading minor below 1e-12 in units of its largest diagonal entry, takes the inverse of its diagonal.

A solve with a geometry metric stops at a residual of 1e-8 relative to its right-hand side (`DEFAULT_PRECON_RTOL`) and starts from the last solution where that helps. Matrices and solutions have the same bits for any number of threads.
