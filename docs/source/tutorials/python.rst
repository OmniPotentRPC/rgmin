

A quadratic in Python
---------------------

Install the package from PyPI, then minimize
:math:`f(x) = \tfrac12 x \cdot x`.

.. code:: bash

    python -m pip install rgmin

A checkout that can build the Rust static library installs the same
package with ``python -m pip install .`` from the repository root.

.. code:: python

    import numpy as np
    import rgmin

    def f_and_grad(x):
        return 0.5 * float(x @ x), np.array(x, copy=True)

    start = np.array([1.0, -2.0, 0.5], dtype=np.float64)
    x0 = start.copy()
    report, x = rgmin.minimize(f_and_grad, x0, method="lbfgs", gtol=1e-12)
    print(report.stop, report.grad_norm, x)
    assert report.grad_norm < 1e-8

The gradient of this quadratic is the point itself.
The assertion checks the distance from the origin.
Read ``report.stop`` to see whether the run reached the requested tolerance.
:doc:`The Python reference <../reference/python>` lists the stop codes.

``minimize`` updates the contiguous float64 vector ``x0`` in place.
Pass a fresh copy of ``start`` to take one step from the same initial point.

.. code:: python

    config = rgmin.SolverConfig("lbfgs", memory=20)
    solver = rgmin.Solver(start.size, config)
    trial = start.copy()
    step = solver.step(f_and_grad, trial)
    print(step.value, trial)
    assert step.value < f_and_grad(start)[0]

ASE is a separate install, ``python -m pip install 'rgmin[ase]'``.
``import rgmin`` does not import ASE.
If ``rgmin.SolverConfig`` is missing, check which package the interpreter loaded with ``print(rgmin.__file__)``.
The :doc:`two bindings <../howto/python>` share the import name and need separate environments.
