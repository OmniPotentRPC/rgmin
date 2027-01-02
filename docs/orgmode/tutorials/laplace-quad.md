# Laplace, PSIS, and Bridge Quadrature

`rgmin::laplace_quad` evaluates normalizing integrals $`Z = \int_\Omega \exp(\ell(x))\,dx`$ in arbitrary dimension $`d \ge 1`$ around the mode $`x_{\mathrm{MAP}}`$ and observed information $`H_{\mathrm{MAP}} = -\nabla^2 \ell(x_{\mathrm{MAP}})`$.

Run the complete benchmark tutorial (1D skewed Gamma, 1D half-Gaussian, 2D Rosenbrock banana, and 3D correlated Gaussian):

``` bash
cargo run --release --example tutorial_laplace_quad
```

When `(x_MAP, H_MAP)` is already available from `minimize_newton` or `minimize_scg`, call `integrate_laplace_nd_at_mode` directly to reuse the factorized Hessian. See `explanation/laplace-quad` for the derivation of the three tiers and the Pareto $`\hat{k}`$ reliability diagnostic.
