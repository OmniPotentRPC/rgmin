# Copyright (c) 2026 Rohit Goswami
# SPDX-License-Identifier: MIT
"""Solver, minimize, and option validation."""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import pytest

import rgmin


def _quad(x: np.ndarray) -> tuple[float, np.ndarray]:
    return 0.5 * float(x @ x), np.array(x, dtype=np.float64, copy=True)


def test_minimize_quadratic() -> None:
    x = np.array([1.0, -2.0, 0.5], dtype=np.float64)
    report, out = rgmin.minimize(_quad, x, method="lbfgs", gtol=1e-12, maxiter=30)
    assert out is x
    assert report.grad_norm < 1e-8
    assert abs(report.value) < 1e-12
    assert report.stop == rgmin.Stop.Tolerance


def test_push_pair_stores_a_contiguous_float64_pair() -> None:
    solver = rgmin.Solver(3, rgmin.SolverConfig("lbfgs"))
    s = np.array([0.1, 0.2, 0.3])
    solver.push_pair(s, 2.0 * s)
    assert solver.pair_count() == 1


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(lambda: np.array([0.1, 0.2, 0.3], dtype=np.float32), id="float32"),
        pytest.param(lambda: np.array([0.1, 0.2, 0.3], dtype=np.int64), id="int64"),
        pytest.param(lambda: np.arange(0.1, 0.7, 0.1)[::2], id="strided"),
        pytest.param(lambda: [0.1, 0.2, 0.3], id="list"),
    ],
)
@pytest.mark.parametrize("position", ["s", "y"])
def test_push_pair_refuses_anything_but_contiguous_float64(
    bad: Callable[[], object], position: str
) -> None:
    solver = rgmin.Solver(3, rgmin.SolverConfig("lbfgs"))
    good = np.array([0.1, 0.2, 0.3])
    pair = {"s": good, "y": good}
    pair[position] = bad()
    with pytest.raises(TypeError, match=f"{position} must be a C-contiguous"):
        solver.push_pair(pair["s"], pair["y"])
    assert solver.pair_count() == 0


def test_push_pair_does_not_copy_a_strided_view_into_the_session() -> None:
    solver = rgmin.Solver(3, rgmin.SolverConfig("lbfgs"))
    view = np.arange(0.1, 0.7, 0.1)[::2]
    assert not view.flags["C_CONTIGUOUS"]
    with pytest.raises(TypeError):
        solver.push_pair(view, view)
    solver.push_pair(np.ascontiguousarray(view), np.ascontiguousarray(view))
    assert solver.pair_count() == 1


def test_solver_config_round_trip() -> None:
    config = rgmin.SolverConfig("lbfgs", memory=20, maxstep=0.2)
    solver = rgmin.Solver(4, config)
    assert solver.dim == 4
    assert solver.method == rgmin.Method.Lbfgs
    assert config.method_name == "lbfgs"
    x = np.ones(4)
    report = solver.step(_quad, x)
    assert np.isfinite(report.value)


def test_riemannian_cg_round_trip() -> None:
    config = rgmin.SolverConfig("rcg", maxiter=2)
    solver = rgmin.Solver(4, config)
    assert solver.method == rgmin.Method.Rcg
    assert rgmin.Method.RCG == rgmin.Method.Rcg
    assert config.method_name == "rcg"
    assert "rcg" in rgmin.SolverConfig.valid_methods()


def test_cg_probe_is_only_for_conjugate_gradients() -> None:
    with pytest.raises(ValueError, match="cg_probe"):
        rgmin.SolverConfig("lbfgs", cg_probe=0.01)
    config = rgmin.SolverConfig(
        "polak_ribiere", cg_probe=0.01, maxiter=4, istep=0.2
    )
    assert "cg_probe" in rgmin.SolverConfig.valid_options()
    solver = rgmin.Solver(3, config)

    def well(x: np.ndarray) -> tuple[float, np.ndarray]:
        r2 = float(x @ x)
        return -0.5 * r2 + 0.25 * r2 * r2, x * (r2 - 1.0)

    calls = {"n": 0}

    def counted(x: np.ndarray) -> tuple[float, np.ndarray]:
        calls["n"] += 1
        return well(x)

    point = np.array([0.1, 0.0, 0.0])
    report = solver.step(counted, point)
    probed = calls["n"]
    assert abs(float(point[0]) - 0.3) < 1e-8
    assert np.isfinite(report.value)
    calls["n"] = 0
    plain = rgmin.Solver(3, rgmin.SolverConfig("polak_ribiere", maxiter=4, istep=0.2))
    other = np.array([0.1, 0.0, 0.0])
    plain.step(counted, other)
    assert calls["n"] != probed


def test_cg_probe_rejects_a_bad_length() -> None:
    for length in (-0.01, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="cg_probe"):
            rgmin.SolverConfig("polak_ribiere", cg_probe=length)
    config = rgmin.SolverConfig("polak_ribiere", cg_probe=0.0, maxiter=4, istep=0.2)
    solver = rgmin.Solver(3, config)

    def well(x: np.ndarray) -> tuple[float, np.ndarray]:
        r2 = float(x @ x)
        return -0.5 * r2 + 0.25 * r2 * r2, x * (r2 - 1.0)

    calls = {"n": 0}

    def counted(x: np.ndarray) -> tuple[float, np.ndarray]:
        calls["n"] += 1
        return well(x)

    point = np.array([0.1, 0.0, 0.0])
    solver.step(counted, point)
    cleared = calls["n"]
    calls["n"] = 0
    probed = rgmin.Solver(
        3, rgmin.SolverConfig("polak_ribiere", cg_probe=0.01, maxiter=4, istep=0.2)
    )
    landed = np.array([0.1, 0.0, 0.0])
    probed.step(counted, landed)
    assert abs(float(landed[0]) - 0.3) < 1e-8
    assert calls["n"] != cleared


def test_unknown_option_lists_valid_names() -> None:
    with pytest.raises(ValueError, match="valid options") as exc:
        rgmin.SolverConfig("lbfgs", not_an_option=1.0)
    message = str(exc.value)
    assert "memory" in message
    assert "maxstep" in message


def test_unknown_method_lists_valid_names() -> None:
    with pytest.raises(ValueError, match="valid methods") as exc:
        rgmin.SolverConfig("no-such-method")
    assert "lbfgs" in str(exc.value)


def test_method_is_int_enum() -> None:
    assert issubclass(rgmin.Method, int)
    assert int(rgmin.Method.Lbfgs) == 3
    assert rgmin.Method.Fire == 17


def test_bad_rank_and_length() -> None:
    config = rgmin.SolverConfig("sd", maxiter=2)
    solver = rgmin.Solver(3, config)
    with pytest.raises(ValueError, match="rank 1"):
        solver.step(_quad, np.ones((3, 1)))
    with pytest.raises(ValueError, match="expected shape"):
        solver.step(_quad, np.ones(2))


def test_dtype_and_order() -> None:
    config = rgmin.SolverConfig("sd", maxiter=1)
    solver = rgmin.Solver(4, config)
    with pytest.raises(TypeError):
        solver.step(_quad, np.ones(4, dtype=np.float32))
    sliced = np.ones(8)[::2]
    assert not sliced.flags.c_contiguous
    with pytest.raises(TypeError):
        solver.step(_quad, sliced)


def test_nonfinite_objective() -> None:
    def bad(x: np.ndarray) -> tuple[float, np.ndarray]:
        return float("nan"), np.zeros_like(x)

    x = np.zeros(2)
    with pytest.raises(rgmin.NumericalError):
        rgmin.minimize(bad, x, method="sd", maxiter=1)  # noqa: the call must raise


def test_callback_exception_is_reraised() -> None:
    def boom(x: np.ndarray) -> tuple[float, np.ndarray]:
        raise KeyError("from-callback")

    x = np.zeros(2)
    with pytest.raises(KeyError, match="from-callback"):
        rgmin.minimize(boom, x, method="sd", maxiter=1)


def test_negative_zero_and_subnormal_are_finite() -> None:
    def fg(x: np.ndarray) -> tuple[float, np.ndarray]:
        return 0.5 * float(x @ x), np.array(x, dtype=np.float64, copy=True)

    x = np.array([-0.0, np.ldexp(1.0, -1074)], dtype=np.float64)
    report, _out = rgmin.minimize(fg, x, method="sd", maxiter=5, gtol=1e-16)
    assert np.isfinite(report.value)


def test_callback_array_outlives_step() -> None:
    kept: dict[str, np.ndarray] = {}

    def fg(x: np.ndarray) -> tuple[float, np.ndarray]:
        kept["x"] = x
        return 0.5 * float(x @ x), np.array(x, dtype=np.float64, copy=True)

    x = np.array([1.0, -1.0])
    rgmin.Solver(2, rgmin.SolverConfig("sd", maxiter=1)).step(fg, x)
    stored = kept["x"]
    assert not np.shares_memory(stored, x)
    stored[0] = 42.0
    assert x[0] != 42.0
    assert np.isfinite(stored).all()


def test_count_options_require_ints() -> None:
    rgmin.SolverConfig(
        "lbfgs",
        memory=4,
        maxiter=3,
        linesearch="wolfe",
        linesearch_maxiter=8,
        extra_updates=1,
    )
    with pytest.raises(ValueError, match="must be an int"):
        rgmin.SolverConfig("lbfgs", memory=1.5)
    with pytest.raises(ValueError, match="must be >= 0"):
        rgmin.SolverConfig("lbfgs", maxiter=-1)
    with pytest.raises(ValueError, match="must be >= 1"):
        rgmin.SolverConfig("lbfgs", linesearch_maxiter=0)


def test_minimize_rejects_converted_inputs() -> None:
    with pytest.raises(TypeError):
        rgmin.minimize(_quad, [1.0, 2.0], method="sd", maxiter=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        rgmin.minimize(_quad, np.ones(2, dtype=np.float32), method="sd", maxiter=1)


def test_count_option_overflow_is_value_error() -> None:
    with pytest.raises(ValueError, match="out of range"):
        rgmin.SolverConfig("lbfgs", memory=2**70)


def test_callback_must_return_a_pair() -> None:
    def bad(x: np.ndarray) -> float:
        return 0.0

    x = np.zeros(2)
    with pytest.raises(TypeError, match="f_and_grad"):
        rgmin.Solver(2, rgmin.SolverConfig("sd", maxiter=1)).step(bad, x)  # type: ignore[arg-type]


def test_linesearch_constants_require_a_kind() -> None:
    with pytest.raises(ValueError, match="linesearch"):
        rgmin.SolverConfig("lbfgs", c1=1e-3)
    rgmin.SolverConfig("lbfgs", linesearch="wolfe", c1=1e-3, c2=0.5, linesearch_maxiter=4)


def test_step_without_hessian_is_runtime_error() -> None:
    solver = rgmin.Solver(2, rgmin.SolverConfig("newton", maxiter=1))
    with pytest.raises(RuntimeError, match="Hessian"):
        solver.step(_quad, np.ones(2))


def test_step_hess_quadratic() -> None:
    def fg(x: np.ndarray) -> tuple[float, np.ndarray]:
        gradient = np.array([x[0], 4.0 * x[1]])
        return 0.5 * float(x[0] ** 2 + 4.0 * x[1] ** 2), gradient

    def hessian(x: np.ndarray) -> np.ndarray:
        return np.diag([1.0, 4.0])

    x = np.array([1.0, 1.0])
    # The Newton step has length sqrt(2), past the default per-atom cap.
    solver = rgmin.Solver(2, rgmin.SolverConfig("newton", maxiter=5, gtol=1e-12, maxstep=0))
    report = solver.step_hess(fg, hessian, x)
    assert report.grad_norm < 1e-8
    assert np.allclose(x, 0.0)


def test_unresolved_curvature_is_the_doubt_of_the_last_step() -> None:
    def fg(x: np.ndarray) -> tuple[float, np.ndarray]:
        # A constant force on one side only, below ``gtol``.
        side = -5e-4 if x[0] > 0.0 else 0.0
        return 0.5 * float(x[1] ** 2), np.array([side, x[1]])

    def hessian(x: np.ndarray) -> np.ndarray:
        return np.diag([-1e-2, 1.0])

    solver = rgmin.Solver(2, rgmin.SolverConfig("newton", maxiter=5, gtol=1e-3))
    assert solver.unresolved_curvature is None
    assert solver.step_hess(fg, hessian, np.zeros(2)).converged
    doubt = solver.unresolved_curvature
    assert doubt is not None
    claimed, measured, error = doubt
    assert claimed == pytest.approx(-1e-2)
    assert abs(measured) <= error


def test_free_threaded_import_disables_the_gil() -> None:
    import subprocess
    import sys

    if not hasattr(sys, "_is_gil_enabled") or sys._is_gil_enabled():
        pytest.skip("this interpreter holds the GIL")
    code = (
        "import importlib.util, sys, rgmin\n"
        "if importlib.util.find_spec('ase') is not None:\n"
        "    import rgmin.ase\n"
        "assert sys._is_gil_enabled() is False\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_import_does_not_pull_ase() -> None:
    import subprocess
    import sys

    code = (
        "import sys, rgmin; "
        "rgmin.gromacs_mdp_options(); "
        "assert 'ase' not in sys.modules; "
        "assert 'rgmin.ase' not in sys.modules; "
        "assert rgmin.__version__"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_distribution_version_is_the_crate_version() -> None:
    from importlib import metadata

    from packaging.version import Version

    try:
        installed = metadata.version("rgmin")
    except metadata.PackageNotFoundError:
        pytest.skip("rgmin is not installed as a distribution")
    assert Version(installed) == Version(rgmin.__version__)


def test_gromacs_steep_mdp_and_zero_budget() -> None:
    options = rgmin.gromacs_mdp_options({"integrator": "steep", "emtol": 10.0, "emstep": 0.01, "nsteps": 25})
    method = options.pop("method")
    x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    report, out = rgmin.minimize(_quad, x, method, **options)
    assert out is x
    assert report.stop == rgmin.Stop.TOLERANCE
    assert report.grad_norm < options["gtol"]

    # Zero-budget check uses MaxAtom (per-atom max force), not Euclidean L2.
    # Two atoms with gradients (0.6, 0, 0) and (0.6, 0, 0): MaxAtom = 0.6 < 0.7 < L2.
    def two_atoms(v: np.ndarray) -> tuple[float, np.ndarray]:
        return float(0.6 * (v[0] + v[3])), np.array([0.6, 0.0, 0.0, 0.6, 0.0, 0.0], dtype=np.float64)

    rep_zero, _ = rgmin.minimize(
        two_atoms, np.zeros(6, dtype=np.float64), "gromacs-steep", gtol=0.7, maxiter=0
    )
    assert rep_zero.grad_norm == pytest.approx(0.6)
    assert rep_zero.stop == rgmin.Stop.TOLERANCE

    def nan_after_a_finite_atom(v: np.ndarray) -> tuple[float, np.ndarray]:
        gradient = np.zeros_like(v)
        gradient[0] = 1.0
        gradient[3] = np.nan
        return 0.0, gradient

    with pytest.raises(rgmin.NumericalError, match="non-finite max-atom gradient norm"):
        rgmin.minimize(
            nan_after_a_finite_atom,
            np.zeros(6, dtype=np.float64),
            "gromacs-steep",
            maxiter=0,
        )

    def slope(v: np.ndarray) -> tuple[float, np.ndarray]:
        return float(v[0]), np.array([1.0, 0.0, 0.0], dtype=np.float64)

    rep_mp, x_mp = rgmin.minimize(
        slope, np.array([1.0, 0.0, 0.0], dtype=np.float64), "gromacs-steep", gtol=0.0, istep=1e-18, maxiter=5
    )
    assert rep_mp.stop == rgmin.Stop.MACHINE_PRECISION
    assert x_mp[0] == 1.0

    with pytest.raises(rgmin.StopUnmetError) as unmet:
        rgmin.minimize(
            slope,
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
            "gromacs-steep",
            gtol=0.0,
            istep=1e-18,
            maxiter=5,
            error_on_unmet=True,
        )
    assert unmet.value.report.stop == rgmin.Stop.MACHINE_PRECISION

    rep_cfg, x_cfg = rgmin.minimize(
        _quad,
        np.array([0.3], dtype=np.float64),
        "gromacs-steep",
        maxiter=3,
        istep=0.5,
        shrink=0.2,
        max_constraint_shrinks=1,
    )
    assert rep_cfg.stop in {rgmin.Stop.BUDGET, rgmin.Stop.TOLERANCE}
    assert x_cfg.shape == (1,)


def test_gromacs_cg_mdp_and_zero_budget() -> None:
    options = rgmin.gromacs_mdp_options(
        {"integrator": "cg", "emtol": 10.0, "emstep": 0.01, "nsteps": 25, "nstcgsteep": 4}
    )
    assert options["nstcgsteep"] == 4
    method = options.pop("method")
    assert method == "gromacs-cg"
    x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    report, out = rgmin.minimize(_quad, x, method, **options)
    assert out is x
    assert report.stop == rgmin.Stop.TOLERANCE
    assert report.grad_norm < options["gtol"]

    # Zero-budget check uses MaxAtom (per-atom max force), not Euclidean L2.
    def two_atoms(v: np.ndarray) -> tuple[float, np.ndarray]:
        return float(0.6 * (v[0] + v[3])), np.array([0.6, 0.0, 0.0, 0.6, 0.0, 0.0], dtype=np.float64)

    rep_zero, _ = rgmin.minimize(
        two_atoms, np.zeros(6, dtype=np.float64), "gromacs-cg", gtol=0.7, maxiter=0
    )
    assert rep_zero.grad_norm == pytest.approx(0.6)
    assert rep_zero.stop == rgmin.Stop.TOLERANCE

    def nan_after_a_finite_atom(v: np.ndarray) -> tuple[float, np.ndarray]:
        gradient = np.zeros_like(v)
        gradient[0] = 1.0
        gradient[3] = np.nan
        return 0.0, gradient

    with pytest.raises(rgmin.NumericalError, match="non-finite max-atom gradient norm"):
        rgmin.minimize(
            nan_after_a_finite_atom,
            np.zeros(6, dtype=np.float64),
            "gromacs-cg",
            maxiter=0,
        )

    def slope(v: np.ndarray) -> tuple[float, np.ndarray]:
        return float(v[0]), np.array([1.0, 0.0, 0.0], dtype=np.float64)

    rep_mp, x_mp = rgmin.minimize(
        slope, np.array([1.0, 0.0, 0.0], dtype=np.float64), "gromacs-cg", gtol=0.0, istep=1e-18, maxiter=5
    )
    assert rep_mp.stop == rgmin.Stop.MACHINE_PRECISION
    assert x_mp[0] == 1.0

    zero_options = rgmin.gromacs_mdp_options(integrator="cg", nsteps=25, nstcgsteep=0)
    assert zero_options.pop("method") == "gromacs-cg"
    assert zero_options["nstcgsteep"] == 0
    rep_zero_period, _ = rgmin.minimize(_quad, np.array([1.0, 0.0, 0.0], dtype=np.float64), "gromacs-cg", **zero_options)
    assert rep_zero_period.stop == rgmin.Stop.TOLERANCE

    with pytest.raises(ValueError, match="nstcgsteep"):
        rgmin.minimize(_quad, np.array([0.3], dtype=np.float64), "gromacs-cg", nstcgsteep=-1)

    with pytest.raises(ValueError, match="gromacs-cg"):
        rgmin.minimize(_quad, np.array([0.3], dtype=np.float64), "gromacs-steep", nstcgsteep=10)


def test_gromacs_lbfgs_mdp_memory_and_method_enum() -> None:
    options = rgmin.gromacs_mdp_options(
        {
            "integrator": "l-bfgs",
            "emtol": 1e-3,
            "emstep": 0.1,
            "nsteps": 100,
            "nbfgscorr": 3,
        }
    )
    method = options.pop("method")
    point = np.array([3.0, -4.0, 1.0], dtype=np.float64)
    report, out = rgmin.minimize(_quad, point, method, **options)
    assert out is point
    assert report.stop == rgmin.Stop.TOLERANCE
    assert report.grad_norm < options["gtol"]
    assert rgmin.Method.GROMACS_LBFGS == rgmin.Method.GromacsLbfgs

    with pytest.raises(ValueError, match="nbfgscorr"):
        rgmin.minimize(_quad, np.array([0.3], dtype=np.float64), method, nbfgscorr=0)
    with pytest.raises(ValueError, match="mystery_key"):
        rgmin.gromacs_mdp_options({"integrator": "l-bfgs", "mystery_key": 1})


def test_gromacs_shrink_budget_near_one_is_capped_and_fast() -> None:
    shrink = float(np.nextafter(1.0, 0.0))
    start = time.perf_counter()
    budget = rgmin.gromacs_steep_max_constraint_shrinks(0.1, shrink)
    elapsed = time.perf_counter() - start
    assert budget == 1_000_000
    assert elapsed < 1.0


def test_gromacs_zero_budget_accepts_large_finite_max_atom_gradient() -> None:
    def huge_atom(_v: np.ndarray) -> tuple[float, np.ndarray]:
        gradient = np.array([1e200, 0.0, 0.0], dtype=np.float64)
        return 0.0, gradient

    report, _ = rgmin.minimize(
        huge_atom, np.zeros(3, dtype=np.float64), "gromacs-steep", gtol=0.0, maxiter=0
    )
    assert np.isfinite(report.grad_norm)
    assert report.grad_norm == pytest.approx(1e200)


def test_gromacs_cg_minimize_step_counts_and_unlimited() -> None:
    import sys

    def quad_fn(v: np.ndarray) -> tuple[float, np.ndarray]:
        return float(0.5 * (v[0] ** 2 + 4.0 * v[1] ** 2 + v[2] ** 2)), np.array(
            [v[0], 4.0 * v[1], v[2]], dtype=np.float64
        )

    for budget in (0, 1, 2):
        opts = rgmin.gromacs_mdp_options(
            {"integrator": "cg", "emtol": 1e-6, "emstep": 0.05, "nsteps": budget}
        )
        method = opts.pop("method")
        rep, _ = rgmin.minimize(quad_fn, np.array([4.0, 1.0, 0.0]), method, **opts)
        assert rep.steps == budget
        assert rep.stop == rgmin.Stop.BUDGET

    opts_unlim = rgmin.gromacs_mdp_options(
        {"integrator": "cg", "emtol": 1e-6, "emstep": 0.05, "nsteps": -1}
    )
    assert opts_unlim["maxiter"] == sys.maxsize
    method_unlim = opts_unlim.pop("method")
    rep_unlim, _ = rgmin.minimize(quad_fn, np.array([4.0, 1.0, 0.0]), method_unlim, **opts_unlim)
    assert rep_unlim.stop == rgmin.Stop.TOLERANCE
    assert rep_unlim.steps == 3


def test_iteration_callback_can_stop_with_stopiteration() -> None:
    projection: list[tuple[float, float]] = []

    def cb(state: object) -> None:
        point = state.x  # type: ignore[attr-defined]
        projection.append((float(point[0]), float(point[1] - point[0])))
        if len(projection) >= 3:
            raise StopIteration

    report, _ = rgmin.minimize(_quad, np.array([1.0, -0.5]), method="sd", maxiter=30, callback=cb)
    assert report.stop == rgmin.Stop.OBSERVER
    assert len(projection) == 3


@pytest.mark.parametrize("method", ("adam", "pso"))
def test_adam_and_pso_callbacks_run_and_stop(method: str) -> None:
    seen: list[int] = []

    def cb(state: object) -> None:
        seen.append(int(state.nit))  # type: ignore[attr-defined]
        if len(seen) >= 3:
            raise StopIteration

    report, _ = rgmin.minimize(
        _quad, np.array([1.0, -0.5]), method=method, maxiter=50, gtol=1e-16, callback=cb
    )
    assert report.stop == rgmin.Stop.OBSERVER
    assert seen == [1, 2, 3]


def test_callback_sees_only_accepted_trust_region_iterates() -> None:
    def rosen(x: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = float(x[0]), float(x[1])
        value = 100.0 * (b - a * a) ** 2 + (1.0 - a) ** 2
        grad = np.array([-400.0 * a * (b - a * a) - 2.0 * (1.0 - a), 200.0 * (b - a * a)])
        return value, grad

    states: list[tuple[np.ndarray, float]] = []

    def cb(state: object) -> None:
        states.append((np.array(state.x, copy=True), float(state.step_length)))  # type: ignore[attr-defined]

    report, _ = rgmin.minimize(
        rosen, np.array([0.0, 3.0]), method="sr1", maxiter=300, gtol=1e-8, istep=0.1, callback=cb
    )
    assert report.stop == rgmin.Stop.TOLERANCE
    assert 2 <= len(states) < report.steps
    assert all(length > 0.0 for _, length in states)
    for (before, _), (after, _) in zip(states, states[1:]):
        assert not np.array_equal(before, after)


def test_callback_stop_is_not_a_convergence_failure() -> None:
    def cb(state: object) -> None:
        raise StopIteration

    report, _ = rgmin.minimize(
        _quad,
        np.array([1.0, -0.5]),
        method="lbfgs",
        maxiter=30,
        gtol=1e-12,
        require_convergence=True,
        callback=cb,
    )
    assert report.stop == rgmin.Stop.OBSERVER
    assert not report.converged()


@pytest.mark.parametrize(
    "method",
    [
        "fire",
        "fire2",
        "bb",
        "quickmin",
        "ode12r",
        "diis",
        "gromacs-steep",
        "newton-cg",
        "newton-pcg",
        "gromacs-cg",
    ],
)
def test_session_callback_sees_the_iterate_that_ends_the_run(method: str) -> None:
    states: list[tuple[np.ndarray, float]] = []

    def cb(state: object) -> None:
        states.append((np.array(state.x, copy=True), float(state.grad_norm)))  # type: ignore[attr-defined]

    report, x = rgmin.minimize(
        _quad, np.array([1.0, -0.5]), method=method, maxiter=500, gtol=1e-6, callback=cb
    )
    assert report.stop == rgmin.Stop.TOLERANCE
    last_x, last_grad_norm = states[-1]
    np.testing.assert_array_equal(last_x, x)
    assert last_grad_norm == report.grad_norm
    assert last_grad_norm < 1e-6
