# Adaptive Laplace, PSIS, and Bridge Quadrature in d Dimensions

`rgmin::laplace_quad` evaluates normalizing integrals $`Z = \int_\Omega \exp(\ell(x))\,dx`$ on an arbitrary $`d`$-dimensional box $`\Omega = \prod_{i=1}^d [a_i, b_i]`$ by factoring out the local Laplace baseline $`\ln Z_{\mathrm{Lap}} = \frac{d}{2}\ln(2\pi) - \frac{1}{2}\ln\det H_{\mathrm{MAP}} + \ell(x_{\mathrm{MAP}})`$ and computing the non-Gaussian correction $`\ln C_{\mathrm{dyn}} = \ln(Z / Z_{\mathrm{Lap}})`$ through three self-diagnosing tiers.

Tier 1 runs the 1D Split-Laplace core ($`\pm c\sigma`$ Gauss-Legendre with $`c = \sqrt{-2\ln\mathrm{tol}}`$, adaptive order doubling, and optional interior breakpoints) plus arctan far tails, or $`d \ge 2`$ Rue (2009) INLA Central Composite Design (CCD) quadrature in standardized eigen-coordinates.

Tier 2 runs multivariate Student-$`t_\nu`$ PSIS-Laplace with Zhang & Stephens (2009) / Vehtari et al. (2024) Generalized Pareto upper-tail shape $`\hat{k}`$ and Kish effective sample size.

Tier 3 runs affine-invariant random-direction Neal (2003) Algorithm 4 doubling slice MCMC paired with Meng & Wong (1996) optimal bridge sampling centered on the empirical posterior mean and covariance, plus Fruhwirth-Schnatter relative RMSE and posterior moments.

See `examples/tutorial_laplace_quad.rs` for the runnable 1D/2D/3D benchmark suite and `docs/source/_static/laplace-quad-tiers.png` for the benchmark error and $`\hat{k}`$ diagnostic figure.
