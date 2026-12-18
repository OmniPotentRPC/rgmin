=============================================================
Adaptive Laplace, PSIS, and Bridge Quadrature in d Dimensions
=============================================================

    :Author: Rohit Goswami

.. contents::

``rgmin::laplace_quad`` evaluates normalizing integrals
:math:`Z = \int_\Omega \exp(\ell(x))\,dx` on an arbitrary :math:`d`-dimensional box
:math:`\Omega = \prod_{i=1}^d [a_i, b_i]` by factoring out the local Laplace
baseline :math:`\ln Z_{\mathrm{Lap}} = \frac{d}{2}\ln(2\pi) - \frac{1}{2}\ln\det H_{\mathrm{MAP}} + \ell(x_{\mathrm{MAP}})`
and computing the non-Gaussian correction :math:`\ln C_{\mathrm{dyn}} = \ln(Z / Z_{\mathrm{Lap}})`
through three self-diagnosing tiers:

1. **Tier 1**: 1D Split-Laplace core (:math:`\pm c\sigma` Gauss–Legendre with
   :math:`c = \sqrt{-2\ln\mathrm{tol}}`, adaptive order doubling, and optional
   interior breakpoints) plus arctan far tails, or :math:`d \ge 2` Rue (2009) INLA
   Central Composite Design (CCD) quadrature in standardized eigen-coordinates.

2. **Tier 2**: Multivariate Student-:math:`t_\nu` PSIS-Laplace with Zhang & Stephens
   (2009) / Vehtari et al. (2024) Generalized Pareto upper-tail shape :math:`\hat{k}`
   and Kish effective sample size.

3. **Tier 3**: Affine-invariant random-direction Neal (2003) Algorithm 4 doubling
   slice MCMC paired with Meng & Wong (1996) optimal bridge sampling centered
   on the empirical posterior mean and covariance, plus Frühwirth–Schnatter
   relative RMSE and posterior moments.

See ``examples/tutorial_laplace_quad.rs`` for the runnable 1D/2D/3D benchmark
suite and ``docs/source/_static/laplace-quad-tiers.png`` for the benchmark error
and :math:`\hat{k}` diagnostic figure.
