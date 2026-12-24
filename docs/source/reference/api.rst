

API reference
-------------

Two published surfaces, one implementation.

Rust
~~~~

``cargo doc --no-deps`` in a checkout.
The crate root is ``rgmin``.
The types a host works with:

.. table::

    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | Type                                                                  | Role                                                                                                            |
    +=======================================================================+=================================================================================================================+
    | ``Solver``                                                            | One stepper step. Hosts own the loop.                                                                           |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``Lbfgs``                                                             | Persistent limited-memory quasi-Newton; ``minimize_box`` keeps iterates in bounds.                              |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``Sqnm``                                                              | Stabilized quasi-Newton steps, free or on planes that move with the iterate.                                    |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``bb1_length``                                                        | Barzilai-Borwein length of a move, ``None`` where it measures no positive curvature.                            |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``Method`` / ``Control`` / ``LineSearch``                             | Which step, and how far.                                                                                        |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``ManifoldKind``                                                      | ``project`` / ``retract`` / ``transport``.                                                                      |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``RiemannianManifold``                                                | Stiefel, SPD and product handles; see the manifold page.                                                        |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``IrcTrust``                                                          | GS2 / Sella MW-sphere equality.                                                                                 |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``lowest_eigenpair`` / ``lowest_mode``                                | Matrix-free lowest Hessian pair.                                                                                |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``lowest_eigenpairs``                                                 | Block LOBPCG. Residuals and an optional ``T`` (Knyazev 2001).                                                   |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``EigensolverKind`` / ``EigenParams``                                 | Closed eigen waist.                                                                                             |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``HessianVector`` / ``FdHvp``                                         | ``H v`` without forming ``H``.                                                                                  |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``TryHessianVector``                                                  | The same callbacks, each one allowed to fail.                                                                   |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``Solver::step_hvp``                                                  | Analytic product for ``newton-cg`` / ``newton-pcg``.                                                            |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``Solver::try_step_hvp``                                              | That step. The first host error is ``Error::Host``.                                                             |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``TryApplyHessian``                                                   | A block-eigen product that can fail.                                                                            |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``try_lowest_eigenpairs``                                             | ``lowest_eigenpairs`` on that product, without ``T``.                                                           |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``try_lowest_eigenpairs_precond``                                     | ``lowest_eigenpairs_precond`` on that product, with an optional ``T``.                                          |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``kantorovich_ball`` / ``KantorovichBall``                            | Newton--Kantorovich existence ball from supplied majorants (Kantorovich and Akilov 1982; Gragg and Tapia 1974). |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``adjoint_functional_bar`` / ``AdjointFunctionalBar``                 | Dual-weighted residual functional bound and remainder (Becker and Rannacher 2001).                              |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``certify_morse_gap`` / ``MorseGap``                                  | Self-adjoint spectral gap certified by Weyl's inequality (Weyl 1912).                                           |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``log_det_change`` / ``LogDetChange``                                 | Bound on the change of a log-determinant under a symmetric perturbation (Simon 1977).                           |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``block_inverse_bounds`` / ``partitioned_inverse_bounds``             | Norm bounds on the blocks of an inverse from norms of the matrix (Robert 1969).                                 |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``chord_newton`` / ``ChordProblem`` / ``ChordOptions``                | Newton corrections with one factored Jacobian per level (Kelley 1995).                                          |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``continue_natural`` / ``NaturalBranch`` / ``NaturalOptions``         | A solution branch over given parameter values (Deuflhard 2011).                                                 |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``BandedSymmetric`` / ``BandedLogDet``                                | Log-determinant and inertia of a banded matrix with a dense border (Haynsworth 1968).                           |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``BunchKaufman``                                                      | Factor, solves, inverse, log-determinant and inertia of a dense symmetric matrix (Bunch and Kaufman 1977).      |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``jacobi_symmetric`` / ``jacobi_symmetric_fixed``                     | Eigenpairs of a small symmetric matrix, on the heap or on the stack (Demmel and Veselić 1992).                  |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``tridiagonal_eig`` / ``tridiagonal_eig_in_place``                    | Eigenpairs of a symmetric tridiagonal matrix, in new storage or in slices of the caller (Parlett 1998).         |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``rigid_rotation`` / ``rigid_quaternion`` / ``rotation_about_origin`` | The proper rotation that places one cloud of points on another (Horn 1987; Kabsch 1976).                        |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``quaternion_from_spectrum``                                          | The quaternion of a Horn matrix from its spectrum, with a tie that the caller names.                            |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+
    | ``root::brent`` / ``root::bisect``                                    | A root of one variable inside a bracket (Brent 1971).                                                           |
    +-----------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------+

``newton-cg`` and ``newton-pcg`` are ``Method::from_name`` tokens. The
session counts ``gradient_calls`` and ``hvp_calls`` separately. A
forward-difference product on ``step`` costs one gradient and is
charged as a product.

``kantorovich_ball``, ``adjoint_functional_bar``, and ``certify_morse_gap``
combine caller-supplied majorants in standard ``f64`` floating-point
arithmetic without outward rounding. Given a primal norm and its
induced operator norm, a Jacobian Lipschitz bound on ``B(x0, 2 eta)``
suffices for the Kantorovich ball (`10.1016/B978-0-08-023036-8.50024-2 <https://doi.org/10.1016/B978-0-08-023036-8.50024-2>`_,
`10.1137/0711002 <https://doi.org/10.1137/0711002>`_) :cite:`kantorovichNewtonsMethod1982,graggOptimalErrorBounds1974`.
``adjoint_functional_bar`` pairs ``first_order = |lambda^T F(x0)|`` for an
exact adjoint ``J(x0)^T lambda = grad q(x0)`` with ``gradient_norm`` in the
dual norm and ``hessian_bound`` in the induced operator norm from the
primal space to its dual (`10.1017/S0962492901000010 <https://doi.org/10.1017/S0962492901000010>`_)
:cite:`beckerOptimalControlApproach2001`. ``certify_morse_gap``
requires ``operator_lipschitz`` to bound the spectral-norm Lipschitz
constant of the projected self-adjoint operator and subtracts that
perturbation plus ``eigensolver_roundoff`` from ``computed_gap`` by Weyl's
inequality (`10.1007/BF01456804 <https://doi.org/10.1007/BF01456804>`_)
:cite:`weylAsymptotischeVerteilungsgesetzEigenwerte1912`.

``log_det_change`` bounds ``log|det(A + E)| - log|det A|`` from tables of
block norms: the first-order term ``tr(A^{-1} E)`` by nuclear norms and
the rest by a Frobenius norm that has to stay below one
(`10.1016/0001-8708(77)90057-3 <https://doi.org/10.1016/0001-8708(77)90057-3>`_)
:cite:`simonNotesInfiniteDeterminants1977`. The same condition
keeps the inertia. ``block_inverse_bounds`` supplies the norms of the
inverse for a matrix whose diagonal blocks outweigh its couplings
(`10.1016/0024-3795(69)90029-9 <https://doi.org/10.1016/0024-3795(69)90029-9>`_)
:cite:`robertBlocsHmatricesConvergence1969`, and
``partitioned_inverse_bounds`` adds a block that was eliminated to a
dense Schur complement.

``chord_newton``, ``continue_natural`` and ``BandedSymmetric`` are called
directly. They are no ``Method`` of the ``Solver``, and the C ABI does not
carry them. :doc:`explanation/branches <../explanation/branches>`
states where each of them applies.

The generated Sphinx pages under ``crates/rgmin/`` (when the docs
environment is built with ``sphinxcontrib-rust``) are the same
rustdoc, exported.

.. table::

    +---------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------+
    | Type                                                                                                    | Role                                                              |
    +=========================================================================================================+===================================================================+
    | ``magnus::magnus_step`` / ``magnus::MagnusStep``                                                        | Sixth-order Magnus map with an embedded fourth-order exponential. |
    +---------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------+
    | ``magnus::expm`` / ``magnus::Exponential`` / ``magnus::gauss_legendre_three`` / ``magnus::MagnusError`` | Padé matrix exponential, Gauss-Legendre nodes and typed refusal.  |
    +---------------------------------------------------------------------------------------------------------+-------------------------------------------------------------------+

C
~

``include/rgmin.h`` is the C ABI. ``cargo cinstall`` installs that
header and ``dlpack/dlpack.h``. ``include/xts.h`` is the compatibility
alias. The hourglass is ``rgmin_solver_create`` /
``rgmin_solver_step`` / ``rgmin_solver_free``, plus ``rgmin_minimize``.
Tensors are dlpk ``DLManagedTensorVersioned``. HTML for this waist
is Doxygen plus doxyYoda; see :doc:`howto/doxygen <../howto/doxygen>`.

``rgmin_minimize_eindir`` takes an ``eindir_objective_t`` and an
``eindir_abi_stamp_t`` that no ``rgmin_`` function builds. librgmin
therefore re-exports the C ABI of eindir-core as public API:
``eindir_core_abi_compatible``, ``eindir_core_abi_family``,
``eindir_core_abi_stamp``, ``eindir_core_version``, ``eindir_last_error`` and
the ``eindir_objective_`` functions ``new``, ``free``, ``eval``, ``grad``,
``has_grad``, ``dim``, ``bounds_low`` and ``bounds_high``. A C caller that links
only librgmin builds the objective with ``eindir_objective_new`` and the
stamp with ``eindir_core_abi_stamp``. These names have been exported
since 0.7.0, and ``scripts/check_exports.py`` fails if one goes missing
or if eindir-core exports a name not on this list.

What belongs next door
~~~~~~~~~~~~~~~~~~~~~~

Band, min-mode, and IRC **sessions** are `rgsaddle <https://github.com/OmniPotentRPC/rgsaddle>`_. Potentials
are `rgpot <https://github.com/OmniPotentRPC/rgpot>`_.
