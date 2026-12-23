========================================
Solution branches and their determinants
========================================


Three parts of the crate serve a problem ``F(x, λ) = 0`` whose Jacobian is
symmetric, indefinite and far more expensive than a residual. The
periodic orbit of a given period, with the fluctuation determinant around
it, is the example they were written for. ``continue_natural`` carries a
solution from one parameter value to the next, ``chord_newton`` corrects
it, and ``BandedSymmetric`` returns the log-determinant and the inertia of
the Hessian at the end. Each is a function or a type that a host calls
directly. None of them is a ``Method`` of the ``Solver``.

Continuation in the parameter itself
------------------------------------

``continue_natural`` visits a list of parameter values, the stations.
Between two folds a branch is a function of the parameter, and the host
wants it at values it already has: a temperature grid, a list of fields.
The corrector is then an ordinary solve at fixed ``λ``. It keeps its own
discretization, its constraint rows and its symmetric Jacobian. An
arclength equation would border that Jacobian with an unsymmetric row and
column, and would end at parameter values nobody asked for.

At a fold ``F_x`` is singular and ``x(λ)`` ends. No step length passes it,
and the driver returns ``ContinuationError::Stalled``. Following the curve
through the fold takes the arclength as the parameter (Keller 1983,
`10.1137/0904039 <https://doi.org/10.1137/0904039>`_) :cite:`kellerBorderingAlgorithmPath1983`,
or in full (Allgower and Georg 2003, chapters 2 and 6,
`10.1137/1.9780898719154 <https://doi.org/10.1137/1.9780898719154>`_) :cite:`allgowerIntroductionNumericalContinuation2003`.
The crate has no arclength driver.

``StepControl::Stations`` tries the whole way to the next station and
halves the step after a failed corrector. ``StepControl::Contraction``
takes the step from an error model instead. The contraction ``Θ₀`` of the
first two Newton corrections with one factor bounds the distance between
the predicted point and the branch in the affine covariant norm. For a
predictor of order ``p`` the factor from the observed contraction to the
wanted one is ``(g(Θ̄) / g(Θ₀))^(1/p)`` with ``g(Θ) = sqrt(1 + 4 Θ) - 1``
(Deuflhard 2011, section 5.1,
`10.1007/978-3-642-23899-4 <https://doi.org/10.1007/978-3-642-23899-4>`_) :cite:`deuflhardNewtonMethodsNonlinear2011`.
The model needs a Jacobian taken at the predicted point. A coarse or
carried one puts a floor under ``Θ₀`` that no step length removes, and
``Stations`` is the control to use with it.

A point before the last station only carries the next prediction.
``Leg::tolerance_scale`` loosens its corrector, by ten by default.

Chord corrections
-----------------

``chord_newton`` keeps one factored Jacobian for several steps. A step then
costs one residual and one backsolve. The iteration converges linearly,
at about the relative error of the Jacobian, to the root of the exact
residual (Kelley 1995, chapter 5,
`10.1137/1.9781611970944 <https://doi.org/10.1137/1.9781611970944>`_) :cite:`kelleyIterativeMethodsLinear1995`.
``ChordProblem::levels`` orders the Jacobians a problem can offer from the
cheapest to the exact one, and the solve moves up a level when the
present one stops contracting.

Newton-GMRES and the other Krylov methods of the crate solve the same
equations with products alone. They fit when a product is cheap and the
spectrum is clustered. The chord iteration fits when the Jacobian is
small enough to factor and its assembly dominates, because the same
factor also gives the inertia that tells a saddle of index one from the
others.

An evaluator with noise has a residual floor. A step that fails from a
fresh Jacobian below ``ChordOptions::floor`` ends the solve with
``ChordStatus::AtFloor``, because no Jacobian lowers the residual further
(Tisseur 2001,
`10.1137/S0895479899359837 <https://doi.org/10.1137/S0895479899359837>`_) :cite:`tisseurNewtonsMethodFloating2001`.
``ChordOptions::secant`` updates an approximate Jacobian from the accepted
steps. ``SecantKind::Bofill`` is the update for indefinite symmetric ones
(Bofill 1994,
`10.1002/jcc.540150102 <https://doi.org/10.1002/jcc.540150102>`_) :cite:`bofillUpdatedHessianMatrix1994`.

Log-determinant and inertia of a banded matrix
----------------------------------------------

The Hessian of an action in a frequency basis couples each frequency to
its neighbours only, up to couplings that decay with the distance. The
high frequencies are positive definite. The few negative and soft
directions sit among the low ones, and the constraint vectors of a
bordered determinant couple to every row. With the low frequencies and
the border in the last block,

::

    A = [H, C; C^T, L],    S = L - C^T H^{-1} C,
    log|det A| = log det H + log|det S|,    In(A) = In(H) + In(S).

The second line is Haynsworth's inertia additivity (Haynsworth 1968,
`10.1016/0024-3795(68)90050-5 <https://doi.org/10.1016/0024-3795(68)90050-5>`_) :cite:`haynsworthDeterminationInertiaPartitioned1968`.
``BandedSymmetric::eliminate`` removes ``H`` by a Cholesky factorization
inside the envelope of the rows, which fills nothing outside it (Jennings
1966,
`10.1093/comjnl/9.3.281 <https://doi.org/10.1093/comjnl/9.3.281>`_) :cite:`jenningsCompactStorageScheme1966`.
It stops at the first pivot that is not positive, so a finished
elimination shows that ``H`` is positive definite up to the backward error
of the factorization (Higham 2002, section 10.1,
`10.1137/1.9780898718027 <https://doi.org/10.1137/1.9780898718027>`_) :cite:`highamAccuracyStabilityNumerical2002`.
Every negative eigenvalue of ``A`` is then one of the small matrix ``S``,
which ``BunchKaufman`` factors with pivoting (Bunch and Kaufman 1977,
`10.1090/S0025-5718-1977-0428694-0 <https://doi.org/10.1090/S0025-5718-1977-0428694-0>`_) :cite:`bunchStableMethodsCalculating1977`.

A band factorization with symmetric pivoting over all rows does not need
to know where the negative directions are. Its interchanges widen the
band, and keeping them inside a bounded one costs an extra reduction
after every pivot (Irony and Toledo 2006,
`10.1137/040610106 <https://doi.org/10.1137/040610106>`_) :cite:`ironySnapbackPivotingMethod2006`.
Here the host knows a small set of rows that holds them, and a wrong
guess is an error, not a wrong inertia. ``elimination_flops`` counts the
work for an envelope, about ``n b²`` for ``n`` rows of half-bandwidth ``b``
against ``n³ / 3`` for a dense factorization.

What a dropped coupling costs
-----------------------------

Truncating the couplings beyond a distance replaces ``A`` by ``A - E``.
``log_det_change`` bounds the difference of the two log-determinants from
the norms of the blocks of the inverse and of ``E``. The first-order term
``tr(A^{-1} E)`` is bounded by nuclear norms and the rest by
``y² / (2 (1 - y))``, where ``y`` is a Frobenius norm of ``A^{-1} E`` scaled by
the inverse (Simon 1977,
`10.1016/0001-8708(77)90057-3 <https://doi.org/10.1016/0001-8708(77)90057-3>`_) :cite:`simonNotesInfiniteDeterminants1977`.
The bound exists only for ``y < 1``, and then the inertia is that of ``A``.

The inverse is never formed. ``block_inverse_bounds`` bounds its blocks by
the inverse of a comparison matrix with one row per block, which exists
when the diagonal blocks outweigh the couplings (Robert 1969,
`10.1016/0024-3795(69)90029-9 <https://doi.org/10.1016/0024-3795(69)90029-9>`_) :cite:`robertBlocsHmatricesConvergence1969`.
The high frequencies satisfy that. ``partitioned_inverse_bounds`` joins
them with the exact inverse of the small matrix ``S``. The bounds are
evaluated in ``f64`` without outward rounding, and they cover the dropped
couplings, not the rounding of the factorization.
