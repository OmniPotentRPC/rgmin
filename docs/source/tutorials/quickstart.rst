

Quickstart
----------

Minimize the two-dimensional Rosenbrock function from ``(-1.2, 1.0)``.
The initial value is 24.2. Both squared terms vanish at ``(1, 1)``, so the minimum value is zero.
The default L-BFGS step caps the displacement at 0.2 and takes no line search.

What you will need
~~~~~~~~~~~~~~~~~~

Use Rust 1.89 or newer to create a project and install the release from crates.io.

.. code:: bash

    cargo new rosenbrock
    cd rosenbrock
    cargo add rgmin@=2.2.1 ndarray@0.17 eindir-core@0.6.0

Each sample below is a whole program. Put it in ``src/main.rs`` and run it with ``cargo run``.
The same programs are ``examples/tutorial_quickstart.rs`` and ``examples/tutorial_session.rs`` in the repository, and continuous integration runs both.

To follow the ``develop`` branch instead, take rgmin from git as :doc:`../howto/install` shows.
``eindir-core`` 0.6 still comes from crates.io, so the samples below compile on either route.

Minimize with a closure
~~~~~~~~~~~~~~~~~~~~~~~

The closure returns the function value and the two partial derivatives.
If a calculator gives forces, change their sign to obtain the gradient.

.. code:: rust

    //! Minimize the 2-D Rosenbrock banana with the default L-BFGS step.
    //!
    //! `cargo run --example tutorial_quickstart`

    use ndarray::array;
    use rgmin::Lbfgs;

    fn main() {
        let mut opt = Lbfgs::default();
        let x0 = array![-1.2, 1.0];
        let (_f, x, _evals) = opt.minimize(x0.view(), 200, |x| {
            let a = 1.0 - x[0];
            let b = x[1] - x[0] * x[0];
            Some((
                a * a + 100.0 * b * b,
                array![-2.0 * a - 400.0 * x[0] * b, 200.0 * b],
            ))
        });
        assert!(x[0] > 0.9);
    }

The example exits silently when the assertion passes.
To inspect the point and the value, add ``println!("{x:?} f={_f}");`` before the assertion.

Take one step per call
~~~~~~~~~~~~~~~~~~~~~~

Hosts that already own an outer loop hold a ``Solver`` and call ``step`` once per iteration.
The loop stops when the gradient norm drops below 1e-4 or the step count reaches 200.

.. code:: rust

    //! Drive a `Solver` one step at a time, and stop when the host says so.
    //!
    //! `cargo run --example tutorial_session`

    use eindir_core::objectives::Rosenbrock;
    use ndarray::array;
    use rgmin::{Accept, Control, Method, Solver};

    fn main() {
        let obj = Rosenbrock::<2>::new();
        let mut x = array![-1.2, 1.0];
        let mut solver = Solver::new(Method::lbfgs(), Control::default(), 2);
        solver.set_accept(Accept::Energy);
        let mut steps = 0;
        loop {
            let rep = solver.step(&obj, &mut x).unwrap();
            steps += 1;
            if rep.grad_norm < 1e-4 || steps == 200 {
                break;
            }
        }
        assert!((x[0] - 1.0).abs() < 1e-3 && (x[1] - 1.0).abs() < 1e-3);
    }

``Accept::Energy`` makes each step refuse a rise in the energy.
The default, ``Accept::None``, takes every step without that check, for hosts that have forces but no energy.
The session uses the same line-search-free cap unless the caller sets ``LbfgsStep::Wolfe``.

:doc:`Relax a platinum crystal <relax-morse>` runs that loop to convergence on a 256-atom system.

:doc:`Retract onto an embedded manifold <../howto/manifolds>` shows how ``set_manifold`` keeps each step on a sphere, a rigid-body quotient or another set.

Check the result
~~~~~~~~~~~~~~~~

The last assertion checks that each coordinate lies within 0.001 of 1.
Reaching the step limit alone says nothing about the gradient.
Inspect ``rep.grad_norm`` on the last step before accepting a result from a different objective.
The :doc:`stopping guide <../howto/stopping>` describes the other reasons a run can end.
