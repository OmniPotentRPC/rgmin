from collections.abc import Callable
from typing import Any

import numpy
from numpy.typing import ArrayLike, NDArray

from rgmin import _core
from rgmin._core import Method as Method
from rgmin._core import NotConverged as NotConverged
from rgmin._core import NumericalError as NumericalError
from rgmin._core import Report as Report
from rgmin._core import Solver as Solver
from rgmin._core import Stop as Stop
from rgmin._maturin import LbfgsPairs as LbfgsPairs
from rgmin._maturin import LineSearch as LineSearch
from rgmin._maturin import Session as Session
from rgmin.manifold import SPD as SPD
from rgmin.manifold import Product as Product
from rgmin.manifold import RigidQuotient as RigidQuotient
from rgmin.manifold import Stiefel as Stiefel

class StopUnmetError(_core.StopUnmetError):
    report: Report

__version__: str

class SolverConfig(_core.SolverConfig):
    """Session options.

    ``h0`` scales the initial inverse Hessian of ``bfgs`` and ``lbfgs``.
    ``linesearch="ase"`` runs a port of ASE's line search on those two
    methods, and ``stpmax`` bounds its step multiplier. Both are opt-in.
    Omitting them leaves the session defaults.
    """

    def __init__(self, method: str | Method = "lbfgs", **options: Any) -> None: ...

class IntermediateResult:
    x: NDArray[numpy.float64]
    fun: float
    nit: int
    grad_norm: float
    step_length: float

def minimize(
    f_and_grad: Callable[[NDArray[numpy.float64]], tuple[float, NDArray[numpy.float64]]],
    x0: NDArray[numpy.float64],
    method: str | Method = "lbfgs",
    *,
    callback: Callable[[IntermediateResult], Any] | None = None,
    **options: Any,
) -> tuple[Report, NDArray[numpy.float64]]: ...

def gromacs_mdp_options(mdp: Any = None, /, **overrides: object) -> dict[str, Any]: ...

def lindh_hessian(
    positions: ArrayLike,
    numbers: ArrayLike,
    *,
    cell: ArrayLike | None = None,
    pbc: ArrayLike | None = None,
    fixed: ArrayLike | None = None,
    dihedrals: bool = False,
    r_cut: float | None = None,
) -> NDArray[numpy.float64]: ...

def lowest_eigenpairs(
    hvp: Callable[[Any, Any], Any],
    x0_block: Any,
    *,
    x: Any = None,
    tol: float = 1e-8,
    max_iter: int | None = None,
    precond: Callable[[Any], Any] | None = None,
    strict: bool = True,
) -> tuple[Any, Any, Any, Any]: ...

class BFGS:
    maxstep: float
    alpha: float
    def __init__(
        self,
        atoms: Any,
        restart: Any = None,
        logfile: Any = "-",
        trajectory: Any = None,
        append_trajectory: bool = False,
        maxstep: float | None = None,
        alpha: float | None = None,
        **kwargs: Any,
    ) -> None: ...
    def run(self, fmax: float = 0.05, steps: int | None = None) -> bool: ...
    def step(self, forces: Any = None) -> None: ...
    def attach(
        self,
        function: Callable[..., Any],
        interval: int = 1,
        *args: Any,
        **kwargs: Any,
    ) -> None: ...
    def converged(self, forces: Any = None) -> bool: ...

class GPMin:
    scale: float
    weight: float
    noise: float
    batch_size: int | None
    bounds: float | bool | None
    update_prior_strategy: str
    update_hyperparams: bool
    maxstep: float
    def __init__(
        self,
        atoms: Any,
        restart: Any = None,
        logfile: Any = "-",
        trajectory: Any = None,
        prior: Any = None,
        kernel: Any = None,
        noise: float | None = None,
        weight: float | None = None,
        scale: float | None = None,
        batch_size: int | None = None,
        bounds: float | bool | None = None,
        update_prior_strategy: str = "maximum",
        update_hyperparams: bool = False,
        *,
        maxstep: float | None = None,
        max_refinements: int | None = None,
        **kwargs: Any,
    ) -> None: ...
    def run(self, fmax: float = 0.05, steps: int | None = None) -> bool: ...
    def step(self, forces: Any = None) -> None: ...
    def attach(
        self,
        function: Callable[..., Any],
        interval: int = 1,
        *args: Any,
        **kwargs: Any,
    ) -> None: ...
    def converged(self, forces: Any = None) -> bool: ...
    @property
    def hyperparameters(self) -> tuple[float, float, float]: ...

class GromacsSteep:
    emtol: float
    emstep: float
    gromacs_nsteps: int
    shrink: float | None
    max_constraint_shrinks: int | None
    maxstep: float
    def __init__(
        self,
        atoms: Any,
        restart: Any = None,
        logfile: Any = "-",
        trajectory: Any = None,
        append_trajectory: bool = False,
        *,
        emtol: float = 10.0,
        emstep: float = 0.01,
        nsteps: int = -1,
        shrink: float | None = None,
        max_constraint_shrinks: int | None = None,
        **kwargs: Any,
    ) -> None: ...
    def run(self, fmax: float | None = None, steps: int | None = None) -> bool: ...
    def step(self, forces: Any = None) -> None: ...

class GromacsCg:
    emtol: float
    emstep: float
    gromacs_nsteps: int
    nstcgsteep: int
    maxstep: float
    def __init__(
        self,
        atoms: Any,
        restart: Any = None,
        logfile: Any = "-",
        trajectory: Any = None,
        append_trajectory: bool = False,
        *,
        emtol: float = 10.0,
        emstep: float = 0.01,
        nsteps: int = -1,
        nstcgsteep: int = 1000,
        constraints: str = "none",
        **kwargs: Any,
    ) -> None: ...
    def run(self, fmax: float | None = None, steps: int | None = None) -> bool: ...
    def step(self, forces: Any = None) -> None: ...

class GromacsLbfgs:
    emtol: float
    emstep: float
    gromacs_nsteps: int
    nbfgscorr: int
    maxstep: float
    def __init__(
        self,
        atoms: Any,
        restart: Any = None,
        logfile: Any = "-",
        trajectory: Any = None,
        append_trajectory: bool = False,
        *,
        emtol: float = 10.0,
        emstep: float = 0.01,
        nsteps: int = -1,
        nbfgscorr: int = 10,
        constraints: str = "none",
        **kwargs: Any,
    ) -> None: ...
    def run(self, fmax: float | None = None, steps: int | None = None) -> bool: ...
    def step(self, forces: Any = None) -> None: ...

class LBFGS:
    maxstep: float
    memory: int
    damping: float
    alpha: float
    use_line_search: bool
    eon_cap: bool
    def __init__(
        self,
        atoms: Any,
        restart: Any = None,
        logfile: Any = "-",
        trajectory: Any = None,
        maxstep: float | None = None,
        memory: int = 100,
        damping: float = 1.0,
        alpha: float = 70.0,
        use_line_search: bool = False,
        eon_cap: bool = False,
        **kwargs: Any,
    ) -> None: ...
    def run(self, fmax: float = 0.05, steps: int | None = None) -> bool: ...
    def step(self, forces: Any = None) -> None: ...
    def attach(
        self,
        function: Callable[..., Any],
        interval: int = 1,
        *args: Any,
        **kwargs: Any,
    ) -> None: ...
    def converged(self, forces: Any = None) -> bool: ...

class FIRE:
    maxstep: float
    dt: float
    dtmax: float
    Nmin: int
    finc: float
    fdec: float
    astart: float
    fa: float
    a: float
    downhill_check: bool
    position_reset_callback: Any
    def __init__(
        self,
        atoms: Any,
        restart: Any = None,
        logfile: Any = "-",
        trajectory: Any = None,
        dt: float = 0.1,
        maxstep: float | None = None,
        maxmove: float | None = None,
        dtmax: float = 1.0,
        Nmin: int = 5,
        finc: float = 1.1,
        fdec: float = 0.5,
        astart: float = 0.1,
        fa: float = 0.99,
        a: float = 0.1,
        downhill_check: bool = False,
        position_reset_callback: Any = None,
        **kwargs: Any,
    ) -> None: ...
    def run(self, fmax: float = 0.05, steps: int | None = None) -> bool: ...
    def step(self, forces: Any = None) -> None: ...
    def attach(
        self,
        function: Callable[..., Any],
        interval: int = 1,
        *args: Any,
        **kwargs: Any,
    ) -> None: ...
    def converged(self, forces: Any = None) -> bool: ...

class ODE12r:
    alpha: float
    rtol: float
    verbose: int
    callback_always: bool
    precon: Any
    def __init__(
        self,
        atoms: Any,
        logfile: Any = "-",
        trajectory: Any = None,
        callback_always: bool = False,
        alpha: float = 1.0,
        precon: Any = None,
        verbose: int = 0,
        rtol: float = 0.01,
        **kwargs: Any,
    ) -> None: ...
    def run(self, fmax: float = 0.05, steps: int | None = None) -> bool: ...
    def step(self, forces: Any = None) -> None: ...

class MDMin:
    dt: float
    maxstep: float
    def __init__(
        self,
        atoms: Any,
        restart: Any = None,
        logfile: Any = "-",
        trajectory: Any = None,
        dt: float | None = None,
        maxstep: float | None = None,
        **kwargs: Any,
    ) -> None: ...
    def run(self, fmax: float = 0.05, steps: int | None = None) -> bool: ...
    def step(self, forces: Any = None) -> None: ...

class PreconLBFGS:
    maxstep: float
    memory: int
    damping: float
    precon: Any
    use_armijo: bool
    c1: float
    c2: float
    def __init__(
        self,
        atoms: Any,
        restart: Any = None,
        logfile: Any = "-",
        trajectory: Any = None,
        maxstep: float | None = None,
        memory: int = 100,
        damping: float = 1.0,
        alpha: float = 70.0,
        precon: Any = "auto",
        variable_cell: bool = False,
        use_armijo: bool = True,
        c1: float = 0.23,
        c2: float = 0.46,
        a_min: float | None = None,
        rigid_units: Any = None,
        rotation_factors: Any = None,
        Hinv: Any = None,
        **kwargs: Any,
    ) -> None: ...
    def run(self, fmax: float = 0.05, steps: int | None = None) -> bool: ...
    def step(self, forces: Any = None) -> None: ...

class PreconFIRE:
    maxstep: float
    dt: float
    theta: float
    precon: Any
    use_armijo: bool
    def __init__(
        self,
        atoms: Any,
        restart: Any = None,
        logfile: Any = "-",
        trajectory: Any = None,
        dt: float = 0.1,
        maxmove: float = 0.2,
        dtmax: float = 1.0,
        Nmin: int = 5,
        finc: float = 1.1,
        fdec: float = 0.5,
        astart: float = 0.1,
        fa: float = 0.99,
        a: float = 0.1,
        theta: float = 0.1,
        precon: Any = None,
        use_armijo: bool = True,
        variable_cell: bool = False,
        **kwargs: Any,
    ) -> None: ...
    def run(self, fmax: float = 0.05, steps: int | None = None) -> bool: ...
    def step(self, forces: Any = None) -> None: ...
