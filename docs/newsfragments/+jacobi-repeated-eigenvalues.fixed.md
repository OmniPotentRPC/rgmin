`symmetric_eigh`, `jacobi_symmetric` and `jacobi_symmetric_fixed` no longer stop with `SweepLimit` on matrices whose repeated eigenvalues belong to rows of different sizes.
The solvers inside the crate that use the same sweeps got NaN there, and a Newton or dogleg session could report a saddle point as converged.
