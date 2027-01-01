# MIT License
# Copyright 2026 Rohit Goswami
"""Geometry optimization through rgmin.

Importing this package does not import ASE. The ASE optimizer classes
are loaded on first use. The extension module is either the maturin
session binding or the nanobind solver binding; this module exposes
whichever symbols that build provides, including ``lowest_eigenpairs``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

import rgmin._core as _core

__version__ = getattr(_core, "__version__", None)
if __version__ is None:
    __version__ = getattr(_core, "version", None)

_OPTIMIZERS = frozenset(
    {
        "Adam",
        "BFGS",
        "BarzilaiBorwein",
        "CG",
        "ConjugateDescent",
        "DaiYuan",
        "EonCG",
        "FIRE",
        "FIRE2",
        "FRPR",
        "FletcherReeves",
        "GPMin",
        "GromacsCg",
        "GromacsLbfgs",
        "GromacsSteep",
        "MDMin",
        "ODE12r",
        "PreconFIRE",
        "PreconLBFGS",
        "HagerZhang",
        "HestenesStiefel",
        "LBFGS",
        "LBFGSLineSearch",
        "LiuStorey",
        "NewtonCG",
        "NewtonPCG",
        "PolakRibiere",
        "RiemannianCG",
        "SR1",
        "SR2",
        "SteepestDescent",
    }
)

_EXPORTS = [
    "BFGS",
    "FIRE",
    "FIRE2",
    "GPMin",
    "GromacsCg",
    "GromacsLbfgs",
    "GromacsSteep",
    "LBFGS",
    "MDMin",
    "ODE12r",
    "PreconFIRE",
    "PreconLBFGS",
    "LBFGSLineSearch",
    "LbfgsPairs",
    "LineSearch",
    "Method",
    "NotConverged",
    "NumericalError",
    "Product",
    "Report",
    "RigidQuotient",
    "SPD",
    "Session",
    "Solver",
    "SolverConfig",
    "Stiefel",
    "Stop",
    "StopUnmetError",
    "__version__",
    "backward_error_floor",
    "lindh_hessian",
    "lowest_eigenpairs",
    "minimize",
    "gromacs_mdp_options",
]


def _repeating(cell: Any, pbc: Any) -> np.ndarray | None:
    """The lattice vectors of the axes that repeat, and zeros in the other rows."""
    if cell is None:
        rows = np.zeros((3, 3))
    else:
        rows = np.array(cell, dtype=np.float64)
        if rows.shape == (3,):
            rows = np.diag(rows)
        if rows.shape != (3, 3):
            raise ValueError("cell must hold three lengths or three lattice vectors")
    present = rows.any(axis=1)
    if pbc is not None:
        repeats = np.broadcast_to(np.asarray(pbc, dtype=bool), (3,))
        if np.any(repeats & ~present):
            raise ValueError("a periodic axis needs a lattice vector")
        rows = np.where(repeats[:, None], rows, 0.0)
    return np.ascontiguousarray(rows) if rows.any() else None


def lindh_hessian(
    positions: Any,
    numbers: Any,
    *,
    cell: Any = None,
    pbc: Any = None,
    fixed: Any = None,
    dihedrals: bool = True,
    r_cut: float | None = None,
) -> np.ndarray:
    """Lindh model Hessian of the free atoms, in eV/A^2.

    ``positions`` has shape ``(N, 3)`` in Angstrom and ``numbers`` holds
    the N atomic numbers. The result is the symmetric ``(3 n, 3 n)`` matrix
    of the n free atoms, in their order. It is the sum of a harmonic term
    for every bond, angle and torsion of Lindh, Bernhardsson, Karlstrom and
    Malmqvist (1995). ``dihedrals=False`` leaves the torsions out. No
    eigenvalue is negative beyond rounding, so the matrix can start a
    quasi-Newton method.

    The rows of ``cell`` are the lattice vectors, and three numbers are the
    edges of an orthorhombic box. ``pbc`` says which axes repeat, for all
    three or for each. Omitted, every axis with a vector repeats.

    ``fixed`` is a boolean mask or the indices of atoms that do not move.
    They act on the free atoms and have no rows. With ``r_cut`` the bonds
    are the pairs below that distance in Angstrom. Omitted, they are the
    pairs with a weight of at least 1e-3 in the model, and an angle or a
    torsion counts when the product of its weights is at least 3e-3.

    A wrong shape, a value that is not finite, and a periodic axis without
    a vector are ``ValueError``.
    """
    native = getattr(_core, "lindh_hessian", None)
    if native is None:
        raise AttributeError("this rgmin build has no lindh_hessian")
    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3)")
    given = np.asarray(numbers)
    numbers = given.astype(np.int32)
    if numbers.shape != positions.shape[:1] or not np.array_equal(numbers, given):
        raise ValueError("numbers must hold one integer per atom")
    if r_cut is not None:
        r_cut = float(r_cut)
        if not (np.isfinite(r_cut) and r_cut > 0.0):
            raise ValueError("r_cut must be a positive length")
    free = np.ones(len(positions), dtype=bool)
    fixed = np.asarray([] if fixed is None else fixed)
    if fixed.size:
        free[fixed] = False
    order = 3 * np.count_nonzero(free)
    hessian = np.empty((order, order))
    native(
        np.ascontiguousarray(positions[free]),
        numbers[free],
        _repeating(cell, pbc),
        np.ascontiguousarray(positions[~free]),
        numbers[~free],
        r_cut,
        bool(dihedrals),
        hessian,
    )
    return hessian


def lowest_eigenpairs(
    hvp, x0_block, *, x=None, tol=1e-8, max_iter=None, precond=None, strict=True
):
    """Lowest eigenpairs of a symmetric product.

    ``hvp(x, v)`` returns ``H(x) v`` without forming ``H``.
    ``x0_block`` has shape ``(n, k)``, one column per starting vector.
    Block LOBPCG (Knyazev 2001) returns the values ascending, the
    vectors as the columns of an ``(n, k)`` array, the residual norms
    ``||H v - lambda v||``, and a boolean converged flag per pair.
    ``x`` is the point where the product is taken; omitted, it is the origin.

    ``precond(block)`` applies ``T`` to an ``(n, m)`` block. Omitted,
    ``T`` is the identity. The default tolerance is ``1e-8``.
    ``max_iter`` defaults to ``max(n, 8)`` block expansions.
    ``strict=True`` raises ``RuntimeError`` when a pair misses the
    tolerance. ``strict=False`` returns the per-pair flags instead.
    ``k = 0``, ``k`` above ``n``, and a non-finite value or product
    are ``ValueError``.
    """
    native = getattr(_core, "lowest_eigenpairs", None)
    if native is None:
        raise AttributeError("this rgmin build has no lowest_eigenpairs")
    block = np.asarray(x0_block, dtype=np.float64)
    if block.ndim != 2:
        raise ValueError("x0_block must have shape (n, k)")
    point = None if x is None else np.asarray(x, dtype=np.float64).reshape(-1)

    def product(point, vector):
        out = hvp(np.asarray(point, dtype=np.float64), np.asarray(vector, dtype=np.float64))
        return np.asarray(out, dtype=np.float64).reshape(-1).tolist()

    def apply_t(rows):
        assert precond is not None
        incoming = np.asarray(rows, dtype=np.float64)
        out = np.asarray(precond(incoming), dtype=np.float64)
        if out.shape != incoming.shape:
            raise ValueError("preconditioner must return shape (n, m)")
        return out.reshape(incoming.shape).tolist()

    values, columns, residuals, converged = native(
        product,
        block.tolist(),
        None if point is None else point.tolist(),
        tol=tol,
        max_iter=max_iter,
        precond=None if precond is None else apply_t,
    )
    values = np.asarray(values, dtype=np.float64)
    vectors = np.asarray(columns, dtype=np.float64).T
    residuals = np.asarray(residuals, dtype=np.float64)
    converged = np.asarray(converged, dtype=bool)
    if strict and not bool(np.all(converged)):
        raise RuntimeError("lowest eigenpairs did not meet the residual tolerance")
    return values, vectors, residuals, converged


def minimize(
    f_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    x0: np.ndarray,
    method: str | Any = "lbfgs",
    **options: Any,
) -> tuple[Any, np.ndarray]:
    """Minimize ``f_and_grad`` in place and return ``(report, x)``.

    ``callback``, when given, is called after each accepted iterate with
    ``x``, ``fun``, ``nit``, ``grad_norm`` and ``step_length``. Raising
    ``StopIteration`` from it stops with ``Stop.OBSERVER``.
    """
    native = getattr(_core, "minimize", None)
    if native is None:
        raise AttributeError("this rgmin build has no minimize")
    report, x = native(f_and_grad, x0, method, **options)
    return report, x


_SolverConfigBase: Any = getattr(_core, "SolverConfig", object)


class SolverConfig(_SolverConfigBase):
    """Validated optimizer options.

    Unknown keywords raise ``ValueError`` and name the valid options.
    A Cartesian solver installs a per-atom cap of 0.2 unless the method
    already limits the step. BFGS, dogleg, FIRE 2.0, GROMACS steep and
    Riemannian CG start without that cap. ``maxstep`` or ``atom_maxmove`` replaces it on every
    method. A non-positive value clears it, except on the default
    L-BFGS step, where it restores 0.2.

    The default ``"lbfgs"`` step is the line-search-free eOn step.
    ``linesearch="wolfe"`` opts into the strong Wolfe search. Both
    keep every atom move within ``maxstep``. ``h0`` scales the initial
    inverse Hessian of ``bfgs`` and ``lbfgs``. ``linesearch="ase"``
    runs a port of ASE's line search on those two methods, and
    ``stpmax`` bounds its step multiplier. ``h0``, ``linesearch="ase"``
    and ``stpmax`` are opt-in. A finite non-positive ``maxstep`` then
    scales each increment, including to zero. A ``linesearch`` the
    chosen step ignores raises ``ValueError``.

    ``Solver`` takes the native configuration type, so this class
    derives from it rather than wrapping it.
    """

    def __init__(self, method: str | Any = "lbfgs", **options: Any) -> None:
        if _SolverConfigBase is object:
            raise AttributeError("this rgmin build has no SolverConfig")
        super().__init__(method, **options)


def __getattr__(name: str):
    if name == "gromacs_mdp_options":
        from rgmin._gromacs import gromacs_mdp_options

        return gromacs_mdp_options
    if name in _OPTIMIZERS:
        from rgmin import optimize

        return getattr(optimize, name)
    if name in {"Product", "RigidQuotient", "SPD", "Stiefel"}:
        from rgmin import manifold

        return getattr(manifold, name)
    if hasattr(_core, name):
        return getattr(_core, name)
    raise AttributeError(f"module 'rgmin' has no attribute {name}")


__all__ = _EXPORTS
