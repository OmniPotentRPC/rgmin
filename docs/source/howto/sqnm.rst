

Step on planes that move (SQNM)
-------------------------------

``Sqnm`` takes stabilized quasi-Newton steps :cite:`schaeferStabilizedQuasinewtonOptimization2015` under linear constraints that change from step to step.
It measures the Hessian from the last moves, carries that history onto the new planes, and returns the direction that changes a constraint at the lowest energy.
Double-ended saddle searches need all three: two images relax while the distance between them is held and then shortened :cite:`sommerjorgensenCompassDoubleendedSaddle2024`.
Every step takes one evaluation and no line search.
:doc:`../explanation/quasi-newton` derives the step.

Create a project as in :doc:`../tutorials/quickstart` and use the released crate with its default features.
The two examples are independent. Put each one in ``src/main.rs`` and run ``cargo run``.

Take a free step
~~~~~~~~~~~~~~~~

``Sqnm`` holds the history.
You hold the point, evaluate the surface and decide when to stop.

.. code:: rust

    use ndarray::{Array1, array};
    use rgmin::{Sqnm, SqnmConfig};

    fn main() -> rgmin::Result<()> {
        let curvature = array![1.0, 4.0, 25.0];
        let surface = |x: &Array1<f64>| {
            let gradient = &curvature * x;
            (0.5 * x.dot(&gradient), gradient)
        };
        let mut sqnm = Sqnm::new(3, SqnmConfig::new(0.04))?;
        let mut x = array![1.0, -0.5, 0.2];
        for _ in 0..40 {
            let (energy, gradient) = surface(&x);
            if gradient.dot(&gradient).sqrt() < 1e-10 {
                break;
            }
            x = sqnm.step(x.view(), energy, gradient.view())?.point();
        }
        assert!(x.iter().all(|v| v.abs() < 1e-10));
        println!("Point {x:?}");
        Ok(())
    }

The step starts from ``SqnmStep::origin``.
That is the point you gave, unless the energy rose by more than ``max_rise``.
Then the point is refused and the step starts again from the one before, so always continue from ``point()``.

Step on a plane that turns
~~~~~~~~~~~~~~~~~~~~~~~~~~

``step_constrained`` takes the planes ``normal . x = offset`` of this step.
They may differ from those of the last step: the stored points are moved onto them and the stored gradients lose their parts across them.
This sample keeps a point at distance 1 from the origin with the tangent plane of the sphere.

.. code:: rust

    use ndarray::{Array1, array};
    use rgmin::{Sqnm, SqnmConfig, SqnmPlane};

    fn main() -> rgmin::Result<()> {
        let curvature = array![1.0, 4.0, 25.0];
        let mut sqnm = Sqnm::new(3, SqnmConfig::new(0.04).with_max_move(0.2))?;
        let mut x: Array1<f64> = array![0.6, 0.0, 0.8];
        for _ in 0..60 {
            let gradient = &curvature * &x;
            let normal = &x / x.dot(&x).sqrt();
            let plane = SqnmPlane::new(normal.view(), 1.0);
            x = sqnm
                .step_constrained(x.view(), gradient.view(), &[plane], None)?
                .point();
        }
        // The lowest point of the sphere is the softest axis.
        assert!((x[0] - 1.0).abs() < 1e-12 && x[2].abs() < 1e-12);
        println!("Point {x:?}");
        Ok(())
    }

The free step approaches the origin. With the turning plane the point approaches ``(1, 0, 0)`` instead.
In a checkout, ``cargo test --doc`` checks the module and ``step_constrained`` examples.

A point farther from the planes than ``max_move`` goes that far and the history starts again.
A host that has no energy can call ``step_constrained`` without planes for the free step.

Hold a quantity, then change it
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Give the gradient of the quantity as the last argument.
The step then has no part along it, and ``SqnmStep::response`` is ``H^-1 n`` for the unit vector ``n`` along that gradient.
Adding ``response * d / (n . response)`` changes ``n . x`` by ``d`` at the lowest energy of the model.
A search that holds the distance between two images relaxes with the step and shortens the distance with the response.

Settings
~~~~~~~~

.. table::

    +--------------+---------+----------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
    | Field        | Default | Meaning                                                                                                                                                                    |
    +==============+=========+============================================================================================================================================================================+
    | ``alpha0``   | none    | Inverse curvature of the first step ``-alpha0 g``, and the smallest one used outside the measured directions. The inverse of the largest curvature of the surface is safe. |
    +--------------+---------+----------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
    | ``history``  | 10      | Moves the model holds.                                                                                                                                                     |
    +--------------+---------+----------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
    | ``max_rise`` | 0       | Largest rise of the energy that ``step`` keeps. Set it to the noise of the energy; infinity keeps every point.                                                             |
    +--------------+---------+----------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
    | ``max_move`` | off     | Longest move of one atom in one step.                                                                                                                                      |
    +--------------+---------+----------------------------------------------------------------------------------------------------------------------------------------------------------------------------+

``alpha0`` carries the units of the problem, so ``SqnmConfig::new`` asks for it.

When a call is refused
~~~~~~~~~~~~~~~~~~~~~~

An error leaves the history as it was, so you can correct the argument and call again.

- ``Error::Sqnm`` names a setting without a meaning, or a normal that is zero, not finite, or in the span of the others.

- ``Error::Dim`` is a vector of the wrong length.

- ``Error::Oracle`` is a point, energy or gradient that is not finite.

A step that overflows also returns an error, and then the history starts again.

When to use something else
~~~~~~~~~~~~~~~~~~~~~~~~~~

- A free relaxation needs fewer evaluations with L-BFGS (:doc:`../tutorials/lbfgs`).
  From 40 distorted starts of a cluster of 38 Lennard-Jones atoms, the mean to a root-mean-square gradient of 1e-6 was 57 evaluations with the default ``Solver`` session and 68 with ``Sqnm``.
  With Gaussian noise of 0.01 on every force component it was 26 and 34 down to a gradient of 0.02.

- Bounds on coordinates belong to ``Lbfgs::minimize_box`` (:doc:`lbfgs-box`), and planes that stay in place to the ``highs`` feature (:doc:`highs-qp`).

- Fixed bond lengths belong to ``DistanceConstraints`` (:doc:`constraints`).

- A constraint that is a manifold, such as the sphere above, keeps its own curvature in a Riemannian session (:doc:`manifolds`).
