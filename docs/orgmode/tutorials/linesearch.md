# A line search on values you already have

## A line search on values you already have

A host that owns the potential cannot hand it to a library: it counts every force call itself, and a second call inside the optimizer would spoil the count. `SuppliedSearch` turns the search around. The host passes the energy and gradient at the start, then at each trial the search names, and the search says either "evaluate here next" or "accepted". It never calls an objective.

The search constants are the strong Wolfe ones, `LineSearch::wolfe(c1, c2, maxiter)` with `c1 < c2`. The example runs `LineSearch::search` on a closure first, then drives `SuppliedSearch` over the same function, and asserts that the two accept the same step length and the same point. explains the rules.

The listing is `examples/tutorial_linesearch.rs`, whole. Continuous integration runs it, so it is the program as it builds.

``` rust
//! Caller-supplied line search. The example is run in CI.
//!
//! `SuppliedSearch` takes the energy and gradient the caller already
//! has. It asks for the next trial and never calls an objective. The
//! accepted point is the one `LineSearch::search` returns.

use ndarray::{Array1, array};
use rgmin::{LineSearch, SearchStep, SuppliedSearch};

fn quad(x: f64) -> (f64, f64) {
    let z = x - 1.0;
    (z * z, 2.0 * z)
}

fn main() {
    let kind = LineSearch::wolfe(1e-4, 0.9, 20);
    let start = array![0.0];
    let dir = array![1.0];
    let (from_library, _, alpha_library) = kind.search(
        |x| {
            let (f, g) = quad(x[0]);
            (f, array![g])
        },
        start.view(),
        dir.view(),
        0.25,
    );
    let mut search = SuppliedSearch::new(kind, start.view(), dir.view(), 0.25);
    let (f0, g0) = quad(0.0);
    let mut step = search.offer(f0, array![g0].view());
    let accepted = loop {
        match step {
            SearchStep::Evaluate { x, .. } => {
                let (f, g) = quad(x[0]);
                step = search.offer(f, array![g].view());
            }
            SearchStep::Accepted { x, alpha, .. } => {
                assert!((alpha - alpha_library).abs() < 1e-12);
                break x;
            }
        }
    };
    assert!((accepted[0] - from_library[0]).abs() < 1e-12);
    let _: Array1<f64> = accepted;
}
```

The same loop is the C entry `rgmin_linesearch` and the Python class `rgmin.LineSearch` of the maturin package.

## LAMMPS quadratic, backtrack, and forcezero

These searches are opt-in. No default solver calls them, and the C and Python entries above do not grow a symbol for them. The Rust path is `rgmin::nlcg::lammps_line::search`. It takes a direction, the objective value, the directional derivative, a coordinate bound `dmax`, and a probe. The probe reports the value and the directional derivative at the start plus a coefficient times the direction.

The styles follow `src/min_linesearch.cpp` in LAMMPS commit 298d74992c38296279a7d13cf96c0a706dd4eca6. Quadratic is the LAMMPS default: `src/min.cpp` sets `linestyle` to 1, and the enum in `src/min.h` lists `QUADRATIC` second. Backtrack and forcezero are the other two general styles. The spin styles are not implemented. LAMMPS extra per-atom and global degrees of freedom are not modelled. The LAMMPS comment names Nocedal and Wright procedure 3.1 for backtrack and a Dennis and Schnabel model for the quadratic search.

The objective value uses the caller's energy unit. `EMACH` is 1.0e-8 and the forcezero rise `FORCEZERO_ZERO_ENERGY` is 1e-12, both absolute in that unit. There is no division by an atom count. A caller who wants the LAMMPS `thermo_modify norm yes` tests divides the value and the slope before the call.

The slope is the directional derivative, in energy per unit coefficient. LAMMPS stores the force, the negative gradient, so its force projection is the negation of this slope. `EPS_QUAD` is 1.0e-28 and applies to the absolute projection and to the change in that projection. `dmax` uses the coordinate unit. The LAMMPS default is 0.1. The coefficient is dimensionless.

`ALPHA_MAX` is 1.0, `ALPHA_REDUCE` is 0.5, `BACKTRACK_SLOPE` is 0.4, and `QUADRATIC_TOL` is 0.1. Quadratic and backtrack open at the minimum of 1.0 and `dmax` divided by the largest absolute direction component. Forcezero does not apply that cap of 1.0. Its limit is `dmax` divided by the same component. Its opening increment is the minimum of half that limit and the maximum of 1.0e-28 and one tenth of the absolute value divided by the initial force projection. `FORCEZERO_GRAD_TOL` is 0.1, `FORCEZERO_ALPHA_FACT` is 0.1, `FORCEZERO_MIN_ALPHA_FAC` is 1e-14, and `FORCEZERO_LIMIT_BOOST` is 4.0.

A slope that is not strictly downhill returns `NotDownhill` and does not probe. A downhill slope with a zero direction returns `ZeroDirection`. A non-finite input returns `Invalid`. A negative `dmax` is refused after those two checks. LAMMPS would build a negative limit. `dmax` of zero is kept: backtrack accepts the start in one probe, and quadratic resets because the projection change is zero.

The returned coefficient is the one that reaches the accepted point. When the quadratic projection is kept, the coefficient is the projected step. LAMMPS leaves its alpha argument at the backtracking trial and moves the atoms inside the step routine. A refused projection keeps the projected energy for the next residual and keeps the trial projection for the next secant. Whether coefficient 0 is probed depends on the stop. `Success` returns the accepted coefficient and does not probe the start again. `NotDownhill` and `ZeroDirection` return before any probe. `Invalid` returns the supplied start value. A refused input makes no probe. A non-finite probe returns from that trial. When that trial's coefficient is not 0, coefficient 0 is not probed. A non-finite probe at coefficient 0, including a reset, does call the probe at the start, discards that value, and still returns the supplied start value. The probe budget and a non-finite forcezero increment return before the next probe. `ZeroAlpha`, `EnergyTolerance`, and `ZeroQuadratic` probe coefficient 0 and return that value. Quadratic returns `ZeroAlpha` when the coefficient is not positive or the promised decrease is no larger than `EMACH`, whether or not the last trial descended. Backtrack uses that same exit, then returns `ZeroAlpha` only when the last trial did not descend and `EnergyTolerance` when it did.

A search that has not returned after 10000 probes returns `Invalid`. The LAMMPS routines have no such cap. Forcezero with `dmax` equal to zero does not terminate in LAMMPS. It hits this cap.

`steepest` walks along the negative gradient and calls the same search. It stops when the infinity norm of the gradient is strictly below `gtol`. `gtol` uses the unit of one gradient component. Each direction is the negation of the gradient, so the coordinate step is the coefficient times that negated gradient. `dmax` limits the largest absolute component of that step once the line style has capped the coefficient. A failed search leaves the coordinates unchanged. No default minimizer calls `steepest`.
