# Constrain an IRC step to the mass-weighted sphere

## Constrain an IRC step to the mass-weighted sphere

The inner Gonzalez-Schlegel / Sella IRC step is not `ManifoldKind::Sphere` (the unit sphere about the origin). It is an equality on `MwRigid`:

``` math
\|(s + d_1)\odot\sqrt{m}\| = dx.
```

`IrcTrust` is that restricted step. `lowest_mode` is the matrix-free kick (one extremal Hessian pair from `H v`, not a full ELPA / SLATE spectrum) . Dispatch is the closed `EigensolverKind` in `schema/eigen.capnp`: Lanczos (default), Rayleigh-Ritz, Jacobi-Davidson, LOBPCG. PRIMME, SLEPc, ChASE, ELPA, ELPA2, SLATE, MAGMA, cuSOLVER, DLA-Future, and EigenExa return `Error::EigenUnavailable` until linked . No string key exists. The session that owns forward and reverse branches lives in [rgsaddle](https://github.com/OmniPotentRPC/rgsaddle) (`IrcSession`).

### Rust

``` rust
use ndarray::array;
use rgmin::IrcTrust;

let masses = [1.0, 16.0];
let d1 = array![0.1, 0.0, 0.0, 0.0, 0.0, 0.0];
let tr = IrcTrust::from_atom_masses(d1, &masses, 0.2);
let s = array![0.5, 0.1, -0.2, 0.3, 0.0, 0.4];
let p = tr.project(&s);
assert!(tr.on_bound(&p, 1e-12));
```

The kick uses `lowest_eigenpair` (Lanczos) or `lowest_mode` with an `EigenParams` on a `HessianVector` (analytic or `FdHvp`). The answer of both carries `converged` and `residual`. A search that ends at its limit returns its best pair with `converged` false, so read it before you follow the mode. A start vector that is not finite, or is zero for Lanczos, LOBPCG and the dimer, is `Error::EigenInput`. `lowest_eigenpairs` is the block form: the k lowest pairs from the same product, for an index-k search. Each pair carries its residual. `lowest_eigenpairs_precond` applies `T` to that residual block. `try_lowest_eigenpairs` and `try_lowest_eigenpairs_precond` are those solves when the product can fail: the first error is `Error::Host`, and nothing is evaluated after it. `try_block_lobpcg` is that fallible solve with `BlockLobpcgOptions`. `BlockResidualStop` selects the relative residual or an absolute residual `||r|| <= tol` that accepts zero. `BlockRitzProducts` selects a fresh product on the Ritz block or the mixed images from the last expansion. The options also take a conjugate direction carried from a solve that stopped on the iteration cap. A solve that meets the residual returns no direction. Passing that direction into the next solve is optional. The old direction can raise the next residual. The result is a `BlockLobpcg`. Default Krylov dimension is small. Do not form the dense Hessian just to pick the imaginary mode. Unlinked backends fail closed.

### What this is not

- `ManifoldKind::Sphere`: unit $`S^{n-1}`$ about 0.
- A full `heev` of a 3N Hessian. ELPA / SLATE belong behind `n >= 512` and a Hessian that already exists. See the rgsaddle MEP tutorial.
