"""Free-threaded bindings for the rgmin geometry optimizer."""

from collections.abc import Callable
import enum
import types

import numpy
from numpy.typing import NDArray


class NumericalError(ArithmeticError):
    pass

class StopUnmetError(RuntimeError):
    """
    Raised when ``error_on_unmet`` is set and the run stops short of its criterion. ``report`` is the ``Report`` of that stop.
    """

    report: Report = ...

class Method(enum.IntEnum):
    """
    Geometry-optimization method. Members are UPPER_SNAKE. CamelCase names are aliases of the same values.
    """

    POLAK_RIBIERE = 0

    FLETCHER_REEVES = 1

    BFGS = 2

    LBFGS = 3

    SR1 = 4

    ADAM = 5

    STEEPEST = 6

    SR2 = 7

    PSO = 8

    HESTENES_STIEFEL = 9

    DAI_YUAN = 10

    CONJUGATE_DESCENT = 11

    HAGER_ZHANG = 12

    LIU_STOREY = 13

    FR_PR = 14

    NEWTON = 15

    RFO = 16

    FIRE = 17

    BB = 18

    DOGLEG = 19

    FIRE2 = 20

    QUICK_MIN = 21

    DIIS = 22

    ODE12R = 23

    GROMACS_STEEP = 28

    GROMACS_CG = 29

    RCG = 30

    GROMACS_LBFGS = 31

    MDMIN = 32

    PolakRibiere = 0

    FletcherReeves = 1

    Bfgs = 2

    Lbfgs = 3

    Sr1 = 4

    Adam = 5

    Steepest = 6

    Sr2 = 7

    Pso = 8

    HestenesStiefel = 9

    DaiYuan = 10

    ConjugateDescent = 11

    HagerZhang = 12

    LiuStorey = 13

    FrPr = 14

    Newton = 15

    Rfo = 16

    Fire = 17

    Bb = 18

    Dogleg = 19

    Fire2 = 20

    QuickMin = 21

    Diis = 22

    Ode12r = 23

    GromacsSteep = 28

    GromacsCg = 29

    Rcg = 30

    GromacsLbfgs = 31

    MdMin = 32

class Stop(enum.IntEnum):
    """
    Why a step or a run ended. Members are UPPER_SNAKE. CamelCase names are aliases of the same values.
    """

    TOLERANCE = 0

    NOISE_FLOOR = 1

    STEP_TOLERANCE = 2

    BUDGET = 3

    LINE_SEARCH = 4

    LINE_SEARCH_ROUNDING = 9

    POLISH_UNMET = 5

    ENERGY_TOLERANCE = 6

    EVAL_BUDGET = 7

    MACHINE_PRECISION = 8

    OBSERVER = 10

    Tolerance = 0

    NoiseFloor = 1

    StepTolerance = 2

    Budget = 3

    LineSearch = 4

    LineSearchRounding = 9

    PolishUnmet = 5

    EnergyTolerance = 6

    EvalBudget = 7

    MachinePrecision = 8

    Observer = 10

class Report:
    """Result of one optimizer step or of ``minimize``."""

    @property
    def value(self) -> float:
        """Scalar value at the accepted point."""

    @property
    def steps(self) -> int:
        """Number of oracle evaluations used."""

    @property
    def grad_norm(self) -> float:
        """Norm of the gradient."""

    @property
    def stop(self) -> Stop:
        """The ``Stop`` reason."""

    def converged(self) -> bool:
        """True when ``stop`` is ``TOLERANCE``."""

class NotConverged(RuntimeError):
    """
    Raised when ``require_convergence`` is set and the gradient norm is still above ``gtol``. ``report`` is the terminal ``Report``.
    """

    @property
    def report(self) -> Report:
        """The terminal ``Report`` of the unconverged run."""

class SolverConfig:
    """
    Validated, immutable optimizer options. Unknown keywords raise ``ValueError`` listing the valid options. A Cartesian solver installs a per-atom cap of 0.2 (ASE maxstep, eOn max_move) unless the method already limits the step. BFGS, dogleg, and FIRE 2.0 start without that cap. ``maxstep`` or ``atom_maxmove`` replaces it on every method. A non-positive value clears it. A positive ``maxmove`` is the Euclidean step limit and leaves the per-atom default off. ``h0`` and ``linesearch="ase"`` are opt-in: ``h0`` scales the initial inverse Hessian of BFGS and L-BFGS, and ``linesearch="ase"`` runs a port of ASE's line search on those two methods, with ``stpmax`` bounding its step multiplier. Omitting both leaves the session defaults. ``cg_probe`` is the secant probe length of a conjugate-gradient method; omitted, that method line-searches. Zero clears it. A negative, NaN, or infinite length is rejected and leaves any installed probe in place. Another method rejects it.
    """

    def __init__(self, method: str | Method = 'lbfgs', **kwargs) -> None: ...

    @property
    def method(self) -> Method: ...

    @property
    def method_name(self) -> str: ...

    def error_on_unmet(self) -> bool:
        """Whether an unmet stop raises."""

    def backward_polish(self) -> bool:
        """Whether a Hessian one-shot polishes to the backward-error floor."""

    def require_convergence(self) -> bool:
        """Whether a run still above ``gtol`` raises ``NotConverged``."""

    @staticmethod
    def valid_options() -> str: ...

    @staticmethod
    def valid_methods() -> str: ...

class Solver:
    """Move-only optimizer bound to one coordinate length."""

    def __init__(self, n: int, config: SolverConfig) -> None: ...

    @property
    def dim(self) -> int: ...

    @property
    def evals(self) -> int:
        """Objective evaluations the steps of this solver have made."""

    @property
    def unresolved_curvature(self) -> tuple[float, float, float] | None:
        """
        Doubt of the last ``step_hess`` about its minimum, or ``None``: a curvature below zero in the Hessian, the one the gradient gives, and its error.
        """

    @property
    def method(self) -> Method: ...

    def step(self, f_and_grad: Callable[[NDArray[numpy.float64]], tuple[float, NDArray[numpy.float64]]], x: NDArray[numpy.float64]) -> Report:
        """Take one step. ``f_and_grad(x)`` returns ``(value, gradient)``."""

    def step_hess(self, f_and_grad: Callable[[NDArray[numpy.float64]], tuple[float, NDArray[numpy.float64]]], hessian: Callable[[NDArray[numpy.float64]], NDArray[numpy.float64]], x: NDArray[numpy.float64]) -> Report:
        """
        One Newton, RFO, or dogleg step. ``hessian(x)`` returns an ``(n, n)`` matrix.
        """

    def forget(self) -> None:
        """
        Drop the method memory. The next step starts from the point it is given.
        """

    def pair_count(self) -> int:
        """Stored L-BFGS pairs."""

    def push_pair(self, s: object, y: object) -> None:
        """
        Store one L-BFGS pair ``(s, y)``. Each vector must be a C-contiguous float64 array of length ``dim``; any other dtype or layout raises ``TypeError``. A pair the curvature gate rejects is declined.
        """

    def set_maxmove(self, cap: float) -> None:
        """Euclidean step cap. A negative or infinite value clears every cap."""

    def set_atom_maxmove(self, cap: float) -> None:
        """Per-atom step cap. A non-positive value clears it."""

    def set_lbfgs_scaled(self, cap: float) -> None:
        """ASE length control. A non-positive cap restores 0.2."""

    def set_fixed_h0(self, h0: float) -> None:
        """
        Initial inverse-Hessian scale on BFGS or L-BFGS. A non-positive or non-finite value is refused.
        """

    def set_fire_config(self, dt: float, dt_max: float, n_min: int, f_inc: float, f_dec: float, alpha: float, f_alpha: float) -> None:
        """FIRE integrator parameters. The velocity is cleared."""

    def set_fire_preset(self, name: str) -> None:
        """FIRE 2.0 parameter set. ``guenole2020`` is Table 1 of Guenole 2020."""

    def set_fire_abc(self, on: bool) -> None:
        """ABC-FIRE on a FIRE 2.0 session."""

def minimize(f_and_grad: Callable[[NDArray[numpy.float64]], tuple[float, NDArray[numpy.float64]]], x0: NDArray[numpy.float64], method: object, *, callback: Callable[[types.SimpleNamespace], object] | None = None, **kwargs) -> tuple[Report, NDArray[numpy.float64]]:
    """
    Minimize ``f_and_grad`` in place and return ``(report, x)``. ``callback``, when given, is called after each accepted iterate with an object carrying ``x``, ``fun``, ``nit``, ``grad_norm`` and ``step_length``; raising ``StopIteration`` from it ends the run with ``Stop.OBSERVER``. ``require_convergence=True`` raises ``NotConverged``, a ``RuntimeError`` that carries the terminal ``Report`` as ``.report``, when the gradient norm is still above ``gtol`` and the stop is not ``OBSERVER``. ``error_on_unmet=True`` raises ``StopUnmetError``, a ``RuntimeError`` that carries the ``Report`` as ``.report``, when the stop is ``BUDGET``, ``LINE_SEARCH``, ``LINE_SEARCH_ROUNDING``, ``MACHINE_PRECISION``, ``POLISH_UNMET``, or ``EVAL_BUDGET``. ``backward_polish`` is stored on the session and is not used by this step loop, which does not form a Hessian.
    """

def backward_error_floor(value: float, x: object) -> float:
    """First-order floor ``n * eps * (1 + |value| + sum |x_i|)``."""

def lindh_hessian(positions: NDArray[numpy.float64], numbers: NDArray[numpy.int32], lattice: NDArray[numpy.float64] | None, frozen_positions: NDArray[numpy.float64], frozen_numbers: NDArray[numpy.int32], r_cut: float | None, dihedrals: bool, hessian: NDArray[numpy.float64]) -> None:
    """
    Lindh model Hessian of the free atoms, written into ``hessian`` by rows. ``rgmin.lindh_hessian`` wraps this function.
    """

def gromacs_steep_max_constraint_shrinks(istep: float, shrink: float) -> int:
    """Closed-form capped constraint-failure budget for ``gromacs-steep``."""
