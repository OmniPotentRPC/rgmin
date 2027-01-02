# Moving an ASE script to rgmin.optimize

## Moving an ASE script to rgmin.optimize

The maturin package `python/` provides `rgmin.optimize`. Replace

``` python
from ase.optimize import BFGS, LBFGS, FIRE
```

with

``` python
from rgmin.optimize import BFGS, LBFGS, FIRE
```

`LBFGSLineSearch`, `FIRE2`, `GPMin`, `ODE12r`, `MDMin`, `PreconLBFGS` and `PreconFIRE` match those ASE names (see for GPMin hyperparameters and step-cap behavior). `ODE12r` uses the ASE 3.29 class tolerance and has no per-atom cap. `MDMin` takes `dt` and `maxstep` with ASE's defaults. `PreconLBFGS` and `PreconFIRE` follow the ASE 3.29 names. `None` and `'ID'` leave the metric off, and `'Exp'` installs rgmin's exponential metric when the coordinates are a Cartesian `3N` vector. `precon='auto'` keeps ASE's rule for systems under 100 atoms, and any other kind raises `ValueError`. On a cell filter the metric stays off and the underlying L-BFGS or FIRE step runs. The other gradient methods of `Session` are `SR1`, `SR2`, `SteepestDescent`, `BarzilaiBorwein`, `Adam`, the nonlinear CG family, `EonCG`, `NewtonCG` and `NewtonPCG`. Importing `rgmin` does not import ASE. The classes do, when they are constructed.

Each class is an `ase.optimize.optimize.Optimizer`. `run`, `irun`, `attach`, `trajectory` and `logfile` are ASE's. The step reads and writes `self.optimizable`, so `FixAtoms`, `FixedLine`, `FixCartesian`, `FixedPlane` and the cell filters work.

`LBFGS` uses ASE's length control unless `eon_cap=True`. `Adam` takes `learning_rate` (default 0.02) as the session step scale. On this line the session normalizes Adam's direction to unit per-atom length before that scale, and `maxstep` still caps the longest atom. `BFGS` and `FIRE` on a cell filter reach the same minimum as ASE; their iterates are not ASE's, because the 0.6.0 session rescales the first BFGS step and integrates FIRE on its own schedule. `LBFGS` on the same filters keeps ASE's iterates.

A restart file replays the recorded evaluations into a fresh session and refuses a file written by another class or with parameters that no longer match. The nanobind classes live in `rgmin.ase`. They use the same evaluation log (`rgmin-replay-1`) and the same ASE constructor contract as this package. `rgmin.ase.LBFGS` keeps the eOn probe unless `eon_cap=False`, which selects ASE length control and `H0 = I / alpha` when there is no line search. A cell filter on that class keeps strong Wolfe search. `rgmin.ase.FIRE` and `rgmin.ase.FIRE2` take ASE's time-step arguments, and a positive `maxstep` is a Euclidean cap. `rgmin.ase.BFGS` scales the objective by `1/alpha`. The conformance table is on the migration page.

`rgmin.ase.BFGSLineSearch` is also exported as `QuasiNewton`. `rgmin.ase.LBFGSLineSearch` subclasses `rgmin.ase.LBFGS`. Both match the ASE 3.29.0 constructors ([BFGSLineSearch](https://gitlab.com/ase/ase/-/blob/3.29.0/ase/optimize/bfgslinesearch.py), [LBFGSLineSearch](https://gitlab.com/ase/ase/-/blob/3.29.0/ase/optimize/lbfgs.py), [QuasiNewton](https://gitlab.com/ase/ase/-/blob/3.29.0/ase/optimize/__init__.py)). `c1=0.23`, `c2=0.46`, `alpha`, `stpmax=50`, `memory=100`, and `maxstep` are the ASE values. `alpha` is the fixed inverse-Hessian scale `1/alpha` on the Rust BFGS or L-BFGS session. The session runs a port of ASE's [LineSearch](https://gitlab.com/ase/ase/-/blob/3.29.0/ase/utils/linesearch.py). The first trial is the full quasi-Newton step and `stpmax` bounds the step multiplier. `maxstep` limits how far an atom moves from one trial to the next, so one step can move an atom further than `maxstep`. A failed search leaves the atoms where they were and raises `RuntimeError("LineSearch failed!")`, as ASE does. An opening step above `stpmax`, so any `stpmax` below 1, fails that way. ASE 3.29 ends a search successfully on its warnings, including a trial at `stpmax`, and so does rgmin. `damping` is stored and, as in ASE, does not scale a line-search step.

Five differences remain. The search stops after `linesearch_maxiter` trials, 20 by default, where ASE has no limit; running out raises the same `RuntimeError`. A `maxstep` of zero is a safety stop: ASE scales a later zero increment by 0/0 and the search does not finish, while rgmin keeps the first trial at the start and stops before the oracle sees a non-finite coordinate. The BFGS update skips a pair when ASE does, on `no_update`, a nonpositive step length, or a directional derivative whose magnitude did not fall, and it still declines a pair with nonpositive curvature. ASE's unconditional L-BFGS pair is not reproduced. A `maxmove` is refused: capping the step there would run outside ASE's search. `restart` replays the rgmin evaluation log; it does not read ASE's Hessian JSON, and `replay_trajectory` is not ASE's Hessian replay. The BFGS line-search log adds ASE's force-call column. The L-BFGS line-search log keeps the shared `Step`, `Time`, `Energy`, `fmax` columns.
