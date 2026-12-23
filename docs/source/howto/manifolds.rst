

Retract onto an embedded manifold
---------------------------------

The default geometry is ambient Euclidean space. A session can
retract each trial point onto an embedded Riemannian manifold
through ``Solver::set_manifold`` / ``rgmin_solver_set_manifold``.

The contract is manopt\ :sub:`cpp`\'s ``AbstractManifold`` on a rank-1 f64
vector: ``project``, ``retract``, ``transport``. Citations:

- Absil, Mahony, Sepulchre, *Optimization Algorithms on Matrix Manifolds*
  (`10.1515/9781400830244 <https://doi.org/10.1515/9781400830244>`_).

- Boumal, *An Introduction to Optimization on Smooth Manifolds*
  (`10.1017/9781009166164 <https://doi.org/10.1017/9781009166164>`_).

- Boumal, Mishra, Absil, Sepulchre, Manopt
  (`JMLR 15, 1455 (2014) <https://jmlr.org/papers/v15/boumal14a.html>`_).

- Huang, Absil, Gallivan, Hand, ROPTLIB
  (`10.1145/3218822 <https://doi.org/10.1145/3218822>`_).

Tokens
~~~~~~

.. table::

    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | Token                                                                 | Packing                                                                                              | Retraction                                |
    +=======================================================================+======================================================================================================+===========================================+
    | ``Euclidean``                                                         | length ``n``                                                                                         | ``x + v``                                 |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | ``RigidQuotient``                                                     | 3N Cartesians, N >= 2                                                                                | horizontal lift ``x + v``                 |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | ``MwRigid``                                                           | same; masses on the session                                                                          | same; Eckart inner product                |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | ``Sphere``                                                            | unit vector, length ``n``                                                                            | ``(x+v)/norm(x+v)``                       |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | ``So3``                                                               | row-major ``R``, length 9                                                                            | QR with positive diagonal                 |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | ``Stiefel``                                                           | ``St(n,1)``: same as the sphere                                                                      | same as the sphere                        |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | ``StiefelP { n, p }``                                                 | column-major ``n x p``, length ``n p``                                                               | thin QR of ``X + U``                      |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | ``Se3``                                                               | row-major ``R`` then ``t``, length 12                                                                | SO(3) on the rotation, Euclidean on ``t`` |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | ``Oblique { n, m }``                                                  | column-major ``n x m``, length ``n m``                                                               | column-wise ``(x+v)/norm``                |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | ``Multinomial``                                                       | simplex, length ``n >= 2``                                                                           | ``x odot exp(v oslash x)``, renormalize   |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | ``ComplexCircle { n }``                                               | interleaved ``(re, im)``, length ``2 n``                                                             | ``sign(z+v)`` per pair                    |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | ``Symmetric``                                                         | row-major ``n x n``, length ``n^2``                                                                  | ``X + U`` then ``multisym``               |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | ``SkewSymmetric``                                                     | row-major ``n x n``, length ``n^2``, ``n >= 2``                                                      | ``X + U`` then ``multiskew``              |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | ``EuclideanComplex { n }``                                            | interleaved ``(re, im)``, length ``2 n``                                                             | ``x + v``                                 |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | ``Constant { n }``                                                    | singleton of length ``n``                                                                            | the fixed point                           |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | ``Positive { n }``                                                    | positive orthant, length ``n``                                                                       | ``x odot exp(v oslash x)``                |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | ``Spd``                                                               | row-major ``n x n``, length ``n^2``, a perfect square                                                | ``symm(X + U + U X^{-1} U / 2)``          |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | ``Grassmann``, ``GrassmannP { n, p }``                                | column-major ``n x p`` frame, length ``n p``; ``Grassmann`` is Gr(len, 1) until ``set_factor_shape`` | polar factor of ``X + U``                 |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | ``Hyperbolic``                                                        | hyperboloid point, time-like entry first, length ``n >= 2``                                          | the exponential map                       |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | ``PoincareBall``                                                      | open unit ball, length ``k``                                                                         | the exponential map by Möbius addition    |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | ``Unitary { n }``                                                     | interleaved ``(re, im)`` row-major ``n x n``, length ``2 n^2``                                       | unique QR of ``U + V``                    |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | ``MultinomialDoublyStochastic { n }``, ``MultinomialSymmetric { n }`` | row-major ``n x n``, length ``n^2``                                                                  | ``X odot exp(V oslash X)``, then Sinkhorn |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | ``SphereComplex { n }``                                               | interleaved ``(re, im)``, length ``2 n``                                                             | ``(x+v)/norm(x+v)``                       |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | ``CenteredMatrix { m, n, rows }``                                     | row-major ``m x n``, length ``m n``                                                                  | ``X + U``, then center                    |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+
    | ``Product``                                                           | the factor packings end to end                                                                       | each factor's retraction                  |
    +-----------------------------------------------------------------------+------------------------------------------------------------------------------------------------------+-------------------------------------------+

An isolated molecule or cluster lives on ``RigidQuotient``
(``R^{3N}/SE(3)``): Sella Cartesian ``fix_translation`` plus
``fix_rotation`` (Hermes, Sarsfield, Zádor, JCTC 2022,
https://doi.org/10.1021/acs.jctc.2c00395). ``MwRigid`` is the same quotient
with the Page–McIver mass-weighted metric used by Sella IRC and
gpr\ :sub:`optim`\ ``IRCDriver`` (https://doi.org/10.1063/1.454172,
https://doi.org/10.1063/1.434152). Call ``set_masses`` or ``MwRigid::with_masses``
with N atomic masses. In ``q`` a translation is ``sqrt(m_i) d`` and a
rotation is ``w × q_i``. Unit mass makes ``MwRigid`` identical to
``RigidQuotient``. ``MwRigid::periodic`` removes only translations.

``Sphere``, ``So3``, ``Stiefel``, ``Se3``, ``ComplexCircle``,
``EuclideanComplex``, and ``Constant`` are matrix-manifold embeddings.
``So3`` rejects any length other than 9. ``Se3`` rejects any length
other than 12. ``ComplexCircle { n }`` and ``EuclideanComplex { n }``
reject any length other than ``2 n``. ``Constant { n }`` rejects any
length other than ``n``. They do not pack or prefix-interpret a
3N cluster.

Euclidean is the default. Existing eOn / rgpot / eindir paths do
not change until a host calls the setter.

Rust
~~~~

.. code:: rust

    use eindir_core::objectives::Rosenbrock;
    use ndarray::array;
    use rgmin::{Control, ManifoldKind, Method, Solver};

    let obj = Rosenbrock::<3>::new();
    let n = (3.0_f64).sqrt();
    let mut x = array![1.0 / n, 1.0 / n, 1.0 / n];
    let mut solver = Solver::new(Method::Steepest, Control::default(), 3);
    solver.set_manifold(ManifoldKind::Sphere);
    let _ = solver.step(&obj, &mut x).unwrap();
    assert!((x.dot(&x) - 1.0).abs() < 1e-12);

On a curved kind a step projects its increment onto the tangent space.
The step is capped there and then retracted.
The objective sees only retracted points.
A trial that the box would move is refused before any oracle call.
Here ``P`` is the projection of the kind onto the tangent space.
Newton-CG and Newton-PCG solve the model ``P H P + (I - P)``.
Dogleg solves the model ``Z^T H Z`` with the gradient ``Z^T g``, for an orthonormal basis ``Z`` of the tangent space, and maps its point back through ``Z``.
Its Newton and Cauchy points are then tangent, and the trust radius bounds the step that is retracted.
On the sphere dogleg writes the same model in ambient form, ``P^T H P + (I - P)^T (I - P)`` with ``P = I - x x^T``.
Where ``P`` is an orthogonal projection, the dogleg model equals ``P H P + (I - P)`` on the tangent space, so dogleg and Newton-CG/PCG solve one model.
That is so on every curved kind but the three multinomial kinds.
Their Fisher projection is oblique, and there the two models differ.
A ``fire2`` session applies ``P`` to its velocity.
That projection is at each new point.
A refused trial under ``Method::Fire`` returns ``Error::OffManifold``.
So does a refused L-BFGS trial under ``Accept::None``.
Under ``Accept::Energy`` and ``Accept::Nonmonotone``, L-BFGS on the sphere and on Stiefel searches on the set.
On the other curved kinds the L-BFGS line search runs in ambient space.
Its Wolfe probes evaluate ``x + a d`` off the set.
The step is retracted once, after the search.
Flat kinds keep the old order of retraction, cap and box clip.

C
~

.. code:: c

    rgmin_solver_set_manifold(s, RGMIN_MANIFOLD_RIGID_QUOTIENT);
    rgmin_solver_set_manifold(s, RGMIN_MANIFOLD_MW_RIGID);
    if (rgmin_solver_set_masses(s, masses, n_atoms) != RGMIN_SUCCESS) {
        /* n_atoms is not one mass per atom: the stored table is unchanged. */
    }
    rgmin_solver_set_manifold(s, RGMIN_MANIFOLD_SPHERE);
    rgmin_solver_set_manifold(s, RGMIN_MANIFOLD_SO3);
    rgmin_solver_set_manifold(s, RGMIN_MANIFOLD_STIEFEL);
    rgmin_solver_set_stiefel(s, 5, 2);
    rgmin_solver_set_manifold(s, RGMIN_MANIFOLD_SE3);
    rgmin_solver_set_oblique(s, 3, 2);
    rgmin_solver_set_manifold(s, RGMIN_MANIFOLD_MULTINOMIAL);
    rgmin_solver_set_complex_circle(s, 4);
    rgmin_solver_set_euclidean_complex(s, 3);
    rgmin_solver_set_constant(s, 4);
    rgmin_solver_set_multinomial_ds(s, 3);
    rgmin_solver_set_multinomial_sym(s, 3);
    rgmin_solver_set_sphere_complex(s, 3);
    rgmin_solver_set_manifold(s, RGMIN_MANIFOLD_SYMMETRIC);
    rgmin_solver_set_manifold(s, RGMIN_MANIFOLD_SKEWSYMMETRIC);
    rgmin_solver_set_manifold(s, RGMIN_MANIFOLD_EUCLIDEAN_COMPLEX);
    rgmin_solver_set_manifold(s, RGMIN_MANIFOLD_CONSTANT);
    rgmin_solver_set_power(s, RGMIN_MANIFOLD_SO3, 9, 2);
    rgmin_solver_set_manifold(s, RGMIN_MANIFOLD_EUCLIDEAN);

Changing the manifold drops method memory (``forget``).

L-BFGS on the unit sphere
~~~~~~~~~~~~~~~~~~~~~~~~~

For ``Sphere`` (or ``Stiefel`` with one column), use ``Accept::Energy``
to minimize the supplied scalar objective with L-BFGS. The line search
evaluates the normalized extension
:math:`F(z)=f(z/\lVert z\rVert)`, so every objective evaluation lies on
the sphere. Its Euclidean gradient is
:math:`(I-uu^T)\nabla f(u)/\lVert z\rVert`, with
:math:`u=z/\lVert z\rVert`. Omitting the denominator changes the
directional derivative used by the Wolfe conditions.

The session transports every retained curvature pair into the accepted
point's tangent space and forms the new pair there. The caller keeps the
session between steps. ``Accept::None`` requests the unfiltered step and
does not select a line search.

For a symmetric matrix :math:`H`, minimizing :math:`f(u)=u^T H u/2` on
this sphere gives a lowest eigenvector at a minimum. An arbitrary
stationary point can be a higher eigenvector; a small projected gradient
alone does not certify that the lowest eigenvalue has been found.

Products and powers
~~~~~~~~~~~~~~~~~~~

``ManifoldKind::Product`` is the weighted Riemannian product of other kinds, with the metric :math:`g = \sum_i w_i\, g_i`.
``Solver::set_product`` takes the factors in packing order, each a kind, a packed length and a weight:

.. code:: rust

    use rgmin::manifold::ProductFactor;
    use rgmin::{Control, ManifoldKind, Method, Solver};

    let n = 3;
    let mut solver = Solver::new(Method::lbfgs(), Control::default(), 2 * n);
    solver.set_product([
        ProductFactor::new(ManifoldKind::Euclidean, n).with_weight(0.25),
        ProductFactor::new(ManifoldKind::Sphere, n),
    ])?;

A point is the factor points end to end, here a position ``p`` and then a unit normal, of length ``2 n``.
The weight of a factor fixes how its steps are measured against those of the others.
For a position in length units next to a unit vector, take :math:`w_p = \ell^{-2}` for a length :math:`\ell` over which the objective changes, and the iterates no longer depend on the unit of length.
:doc:`../explanation/product-manifold` derives that choice, and :doc:`../reference/product-manifold` lists the operations of every factor kind.

With a weight other than one the session steps in the metric chart :math:`z_i = \sqrt{w_i}\, x_i`.
Points, gradients and reports stay in the coordinates of the factors.
The exponential preconditioner, the Lindh model, ``set_project_rigid`` and the HiGHS box read raw coordinates, and a step with any of them returns ``Error::ProductChart``.
``MwRigid`` and ``RigidQuotient`` factors project block by block with the session's masses and periodic flag.

``Solver::set_power(kind, block, count)`` is manopt's ``powermanifold``, ``count`` unit-weight copies of one kind.
It returns ``false`` and keeps the manifold when the kind cannot hold ``block``.
From C, ``rgmin_solver_set_power`` does the same for the tokens without shape parameters; weighted products are Rust only.

Steepest descent, L-BFGS and the Newton-CG trust region step on a product unchanged.
``rtr::minimize_rtr`` runs the Riemannian trust region in the product metric with the full Riemannian Hessian, Weingarten term included.

Subspace spheres, tangent metrics and gauges
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``ManifoldKind::sphere_within(basis)`` is the unit sphere of the span of the rows of ``basis``, and ``ManifoldKind::sphere_excluding(basis)`` the unit sphere orthogonal to them.
The rows need not be orthonormal; dependent rows return ``Error::SubspaceBasis``.
A unit normal over :math:`N` atoms that must not move their centre of mass excludes the three translations:

.. code:: rust

    use std::sync::Arc;

    use ndarray::{Array1, Array2};
    use rgmin::ManifoldKind;
    use rgmin::manifold::{ProductFactor, ProductManifold, TangentMetric};
    use rgmin::rtr::{RtrOptions, minimize_rtr_gauged};

    let atoms = 4;
    let n = 3 * atoms;
    let mut translations = Array2::zeros((3, n));
    for a in 0..atoms {
        for k in 0..3 {
            translations[[k, 3 * a + k]] = 1.0;
        }
    }
    let normal = ManifoldKind::sphere_excluding(translations)?;

A ``TangentMetric`` on a product factor makes its part of the metric :math:`w\, g(u, G_x v)` for an operator :math:`G_x` that maps each tangent space to itself and is self-adjoint and positive definite there.
``egrad2rgrad`` then returns :math:`w^{-1} G_x^{-1}` times the factor's gradient, and ``rtr::minimize_rtr`` runs its trust region in this metric, with the iterates of truncated CG in the unweighted metric preconditioned by :math:`(w\, G_x)^{-1}`.
Masses on a position factor are such a metric:

.. code:: rust

    struct Masses(Array1<f64>);

    impl TangentMetric for Masses {
        fn apply(&self, _x: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
            &self.0 * v
        }
        fn solve(&self, _x: &Array1<f64>, r: &Array1<f64>) -> Array1<f64> {
            r / &self.0
        }
    }

    let masses = Array1::from_elem(n, 12.0);
    let product = ProductManifold::new([
        ProductFactor::new(ManifoldKind::Euclidean, n).with_metric(Arc::new(Masses(masses))),
        ProductFactor::new(normal, n),
    ])?;

A product with a tangent metric returns ``None`` for the exponential, logarithm, distance and parallel transport, and a session refuses it with ``Error::ProductTangentMetric``; run it with ``rtr::minimize_rtr``.

A gauge replaces the iterate with another representation of the same point, such as the pivot of a plane moved along the plane.
``rtr::minimize_rtr_gauged`` calls it after every accepted step, with ``value``, ``egrad`` and ``ehess`` the cost and its Euclidean derivatives:

.. code:: rust

    let out = minimize_rtr_gauged(
        &product,
        x0,
        |x| value(x),
        |x| egrad(x),
        |x, v| ehess(x, v),
        |x| recentre(x),
        RtrOptions::default(),
    );

The step is accepted on the value before the move, and the gradient is evaluated again at the moved point.
``Solver::run_gauged(&objective, &mut x, gauge)`` calls the gauge before every session step but the first and rebases the session when it moves the point.

``egrad`` and ``ehess`` may differentiate any smooth extension of the cost to the ambient space, the same one for both.
The Riemannian Hessian adds the Weingarten term, which removes the dependence on the extension; :doc:`../explanation/product-manifold` derives the convention for spheres.

Packing notes
~~~~~~~~~~~~~

- ``RigidQuotient`` is 3N Cartesians. Isolated: kernel of three
  translations and three infinitesimal rotations
  (``R^{3N}/SE(3)``). Periodic: Sella ``proj_rot = false``, so only
  translations (``R^{3N}/T(3)``) via ``rgmin_solver_set_periodic``.
  TRIC coordinates use a different chart with the same packing here.

- ``MwRigid`` is the same 3N packing of ``q = sqrt(m) x``. Masses are
  per atom (length N). A translation in that chart is ``sqrt(m_i) d``
  and a rotation is ``w × q_i``. The IRC path itself is steepest
  descent in that metric, not a separate token.

- ``So3`` is a 9-vector, row-major. The tangent projection returns
  the embedded vector ``R Omega``, not the skew factor alone.

- ``Se3`` is twelve numbers: the same 9-vector, then a translation.
  It is one rigid body, not N atoms.

- ``Stiefel`` is ``St(n,1)``. ``StiefelP { n, p }`` / ``set_stiefel(n, p)``
  is manopt ``stiefelfactory`` for ``p > 1``: column-major ``n p``,
  projection ``U - X sym(X^T U)``, QR retraction. A 3N cluster is
  not this packing.

- ``Oblique { n, m }`` is manopt ``obliquefactory``: product of ``m``
  unit spheres in ``R^n``, column-major ``n m``. It is not the
  sphere and not a 3N cluster.

- ``Multinomial`` is manopt ``multinomialfactory`` at ``m = 1``: the
  relative interior of the simplex with the Fisher metric.
  Length ``n >= 2``.

- ``ComplexCircle { n }`` is manopt ``complexcirclefactory(n)``:
  interleaved ``(re, im)`` pairs, length ``2 n``. Each pair is
  independently unit-modulus. It is not the sphere :math:`S^{2n-1}`
  and not a 3N cluster.

- ``Symmetric`` is manopt ``symmetricfactory``: an ``n x n`` real
  symmetric matrix packed row-major (``n^2``). Projection is
  symmetrization. Retraction is ``X + U``. Transport is the
  identity. It is not the SPD cone and not a 3N cluster.

- ``SkewSymmetric`` is manopt ``skewsymmetricfactory``: an ``n x n``
  real skew-symmetric matrix packed row-major (``n^2``, ``n >= 2``).
  Projection is ``multiskew`` (``0.5 (A - A^T)``). Retraction is
  ``X + U``. Transport is the identity. It is not the symmetric
  subspace and not a 3N cluster.

- ``EuclideanComplex { n }`` is manopt ``euclideancomplexfactory(n)``:
  interleaved ``(re, im)`` pairs, length ``2 n``. Projection is the
  identity. Retraction is ``x + v``. Transport is the identity.
  It is not the sphere, not ``(S^1)^n``, and not a 3N cluster.
  C token 16 (``rgmin_solver_set_euclidean_complex``).

- ``Constant { n }`` is manopt ``constantfactory``: a singleton of
  packed length ``n``. Projection and transport are the zero
  tangent. Retraction is the fixed point. It is not the sphere
  and not a 3N cluster. C token 17 (``rgmin_solver_set_constant``).

- ``MultinomialDoublyStochastic { n }`` is manopt
  ``multinomialdoublystochasticfactory``: an ``n x n`` positive
  doubly-stochastic matrix packed row-major (``n^2``, ``n >= 2``).
  Projection is Fisher-orthogonal onto ``V 1 = V^T 1 = 0``.
  Retraction is ``X ⊙ exp(V ⊘ X)`` then Sinkhorn. Transport is
  projection at arrival. It is distinct from the simplex, the sphere,
  and a 3N cluster. C token 18
  (``rgmin_solver_set_multinomial_ds``).

- ``MultinomialSymmetric { n }`` is manopt
  ``multinomialsymmetricfactory``: an ``n x n`` positive symmetric
  doubly-stochastic matrix packed row-major (``n^2``, ``n >= 2``).
  Projection is Fisher-orthogonal onto symmetric ``V 1 = 0``.
  Retraction is ``X ⊙ exp(V ⊘ X)`` then Sinkhorn then symmetrize.
  Transport is projection at arrival. It is distinct from the simplex,
  the unsigned Birkhoff polytope, the sphere, and a 3N
  cluster. C token 19 (``rgmin_solver_set_multinomial_sym``).

- ``SphereComplex { n }`` is manopt ``spherecomplexfactory``: the
  unit sphere in ``C^n``, interleaved ``(re, im)``, length ``2 n``.
  Projection is ``u - Re(x^* u) x``. Retraction is
  ``(x+v)/||x+v||``. Transport is projection at arrival. It is
  not the real sphere token, not ``(S^1)^n``, and not a 3N
  cluster. C token 20 (``rgmin_solver_set_sphere_complex``).

- ``Positive { n }`` is manopt ``positivefactory``: the open
  positive orthant of packed length ``n``. Projection is the
  identity. Retraction is ``x odot exp(v oslash x)``. Transport
  is the identity. It is distinct from the sphere, the simplex, and
  a 3N cluster. C token 21 (``rgmin_solver_set_positive``).

- ``CenteredMatrix { m, n, rows }`` is manopt
  ``centeredmatrixfactory``: an ``m x n`` matrix packed row-major
  (``m n``) with ``X 1 = 0`` (``rows = nil``, default) or
  ``1^T X = 0`` (``rows = t``). Projection is the centering operator.
  Retraction is ``X + U`` then center. Transport is the identity.
  It is not the sphere and not a 3N cluster. C token 22
  (``rgmin_solver_set_centered_matrix``).

- ``Spd`` is manopt ``sympositivedefinitefactory`` with the
  affine-invariant metric. The Riemannian gradient is
  ``X sym(egrad) X``. C token 7.

- ``Grassmann`` and ``GrassmannP { n, p }`` are manopt
  ``grassmannfactory``. ``Grassmann`` reads Gr(len, 1) until
  ``set_factor_shape(n, p)`` (C ``rgmin_solver_set_factor_shape``) names
  the frame; a zero dimension clears it. C token 8.

- ``Hyperbolic`` is manopt ``hyperbolicfactory``, the hyperboloid model
  in the Minkowski form. C token 9.

- ``PoincareBall`` is manopt ``poincareballfactory``: the tangent space
  is the ambient space and the metric is conformal with factor
  ``2 / (1 - norm(x)^2)``. C token 10.

- ``Unitary { n }`` is manopt ``unitaryfactory(n)`` at one block. C token
  23 selects ``n = 1``; ``rgmin_solver_set_unitary(s, n)`` sets ``n``.

- ``Product`` packs its factors end to end in the order given. A
  product inside a product is flattened and the weights multiply.
  ``Oblique { n, m }`` stays the token for a power of spheres.

- ``DescriptorManifold`` (enabled with ``--features descriptor``) equips the
  horizontal space ``R^{3N}/SE(3)`` (or ``R^{3N}/T(3)`` for periodic cells)
  with the unit-trace pullback metric of any ``rgdesc`` structural
  descriptor (SOAP, ACE, Morse pair, or inverse distance).
  ``DescriptorManifold::oas`` selects closed-form Oracle Approximating
  Shrinkage (OAS) with zero hand-tuned damping constants, compensated
  ``dot2`` Gram assembly, and a bit-exact single-entry coordinate cache.
  Pass it directly to ``Rlbfgs`` / ``Rcg``; with ``StopNorm::MaxAtom``,
  convergence is checked on the physical horizontal Euclidean force.

- ``set_project_rigid`` is the same horizontal projection as
  ``RigidQuotient`` and stays available on Euclidean.
