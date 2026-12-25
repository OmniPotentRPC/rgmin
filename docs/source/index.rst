
===============
rgmin
===============

:Author: `Rohit Goswami <https://rgoswami.me>`_

.. raw:: html

   <p class="rgmin-hero">
     <img class="rgmin-hero-logo rgmin-hero-logo--light"
          src="_static/rgmin-logo-light.webp"
          alt="rgmin logo"
          width="420"
          height="84"
          loading="eager" />
     <img class="rgmin-hero-logo rgmin-hero-logo--dark"
          src="_static/rgmin-logo-dark.webp"
          alt="rgmin logo"
          width="420"
          height="84"
          loading="eager" />
   </p>

Find a minimum
--------------

``rgmin`` finds a local minimum of a smooth function from its value and gradient.
Run the :doc:`Rust example <tutorials/quickstart>` to minimize the Rosenbrock function from ``(-1.2, 1.0)``.
Its minimum is at ``(1, 1)``.
The :doc:`Python example <tutorials/python>` starts from a NumPy array and checks the final gradient.

With Rust 1.89 or newer, add the tutorial dependencies in a Cargo project.

.. code:: bash

    cargo add rgmin@=2.2.1 ndarray@0.17 eindir-core@0.6.0

:doc:`howto/install` covers the build options, the Python packages and
the LAMMPS plugin.
For C and C++, start with :doc:`howto/c-abi`.
Fortran programs use :doc:`howto/fortran`.
For a calculation that stops before reaching the requested tolerance, check :doc:`howto/stopping`.

Choose who takes the steps
--------------------------

Use ``Lbfgs::minimize`` to let the solver run the whole minimization.
When the host program owns the loop, a ``Solver`` session takes one step each time the host calls it.
The step can stay on an embedded manifold (``Euclidean``, ``MwRigid``, ``Sphere``, and the rest).
A session can also keep atom pairs at fixed distances, with the SHAKE, LINCS and SETTLE solvers of molecular dynamics.
It is the local-minimization crate of the OmniPotentRPC family, beside `rgpot <https://github.com/OmniPotentRPC/rgpot>`_ and `rgsaddle <https://github.com/OmniPotentRPC/rgsaddle>`_.

The solvers are written only in Rust.
C and C++ call them through one small C application binary interface (ABI), ``include/rgmin.h`` (``rgmin_solver_t`` / ``rgmin_minimize``).
Vectors cross it as DLPack ``DLManagedTensorVersioned`` tensors from the **dlpk** crate.
``include/rgmin/optimize.hpp`` is the C++ wrapper and ``include/xts/xtensor.hpp`` adapts ``xt::xarray``.
``include/xts.h`` and ``include/xts/optimize.hpp`` keep the old ``xts`` names for existing hosts.
There is no second solver implementation in C++.
:doc:`reference/architecture` draws these layers.

The production unconstrained local method is limited-memory BFGS
without a line search: the eOn cap of 0.2, a curvature probe on the
first step, and a memory reset when the proposal is at least that
long. ``LbfgsStep::Scaled`` keeps a shortened pair.
``LbfgsStep::Wolfe`` opts into the strong Wolfe search (Nocedal and
Wright algorithms 3.5 and 3.6). Hopping chains keep that solver's pair
history on ``Lbfgs``; anneal's ``WarmLbfgs`` is a thin handle around it.

Saddle, band, and IRC sessions live in ``rgsaddle``. They consume this
crate's ``Solver``; they do not grow a second optimizer.

.. toctree::
   :maxdepth: 2
   :caption: Tutorials

   tutorials/quickstart
   tutorials/lbfgs
   tutorials/fire
   tutorials/cg
   tutorials/bfgs
   tutorials/newton
   tutorials/scg
   tutorials/rlbfgs
   tutorials/rcg
   tutorials/linesearch
   tutorials/lbfgs-direction
   tutorials/eigenpairs
   tutorials/python
   tutorials/manifold-fit
   tutorials/laplace-quad
   tutorials/migration
   tutorials/relax-morse

.. toctree::
   :maxdepth: 2
   :caption: How-To Guides

   howto/install
   howto/session
   howto/configure
   howto/fire
   howto/strong-scaling
   howto/constraints
   howto/level-set
   howto/noise
   howto/stopping
   howto/manifolds
   howto/irc
   howto/embed-anneal
   howto/highs-qp
   howto/lbfgs-box
   howto/sqnm
   howto/c-abi
   howto/fortran
   howto/python
   howto/ase-migration
   howto/ase-bench
   howto/lammps-migration
   howto/gromacs-steep
   howto/gpmin
   howto/gromacs-cg
   howto/gromacs-lbfgs
   howto/precon
   howto/doxygen
   howto/bench-gate
   howto/cite

.. toctree::
   :maxdepth: 2
   :caption: Explanation

   explanation/linesearch
   explanation/python-threads
   explanation/quickmin
   explanation/diis
   explanation/ecnoise
   explanation/quasi-newton
   explanation/trust-region
   explanation/scg
   explanation/step-bounds
   explanation/performance
   explanation/randomized
   explanation/simd
   explanation/precon
   explanation/product-manifold
   explanation/laplace-quad
   explanation/branches

.. toctree::
   :maxdepth: 2
   :caption: Reference

   reference/architecture
   reference/api
   reference/constraints
   reference/python
   reference/lammps-min-style
   reference/gromacs-steep
   reference/gromacs-cg
   reference/gromacs-lbfgs
   reference/manifold
   reference/product-manifold
   reference/periodic
   reference/cell-filter
   reference/sota
   reference/proofs
   reference/bibliography
   changelog

.. toctree::
   :maxdepth: 2
   :caption: Development

   contributing/index
   stats

Contact
-------

Ask questions and report bugs on the `issue tracker <https://github.com/OmniPotentRPC/rgmin/issues>`_.
Report a security problem privately by email to the maintainer, Rohit Goswami, at `rgoswami@ieee.org <mailto:rgoswami@ieee.org>`_, as `SECURITY.md <https://github.com/OmniPotentRPC/rgmin/blob/main/SECURITY.md>`_ describes.
The same address takes reports under the `code of conduct <https://github.com/OmniPotentRPC/rgmin/blob/main/CODE_OF_CONDUCT.md>`_.

Citation
--------

If you use rgmin in published work, cite it with ``CITATION.cff`` and add the version or commit you ran.
:doc:`howto/cite` gives a BibTeX entry and shows where to find the version.

License
-------

MIT.
