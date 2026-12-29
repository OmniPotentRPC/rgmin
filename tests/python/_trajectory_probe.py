# Copyright (c) 2026 Rohit Goswami
# SPDX-License-Identifier: MIT
"""Run LJ38 and Pt7 in a fresh interpreter with the requested dispatch."""

from __future__ import annotations

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

_STEPS = 5


def _blocked(name: str) -> bool:
    return name in {"X86_V3", "X86_V4"} or name.startswith("AVX512")


def assert_numpy_dispatch_disabled() -> None:
    """Confirm this process disabled NumPy's AVX-512 and X86_V3/V4 paths.

    Cross-check the runtime report against the enabled dispatch targets.
    CPUID bits outside that list can stay enabled. This pins the NumPy
    kernels used by ASE's LennardJones and EMT calculators.
    """
    import contextlib
    import inspect
    import io
    import re

    from numpy._core._multiarray_umath import __cpu_dispatch__, __cpu_features__

    buffer = io.StringIO()
    # Keep the child process's JSON stream free of optional dependency warnings.
    with contextlib.redirect_stdout(buffer):
        if "mode" in inspect.signature(np.show_runtime).parameters:
            report = np.show_runtime(mode="dicts")
            (simd,) = (block["simd_extensions"] for block in report if "simd_extensions" in block)
            found = simd["found"]
        else:
            # NumPy through 2.5 only prints the report.
            assert np.show_runtime() is None
            match = re.search(r"'found': \[(.*?)\]", buffer.getvalue(), re.DOTALL)
            assert match is not None
            found = re.findall(r"'([^']+)'", match.group(1))
    assert found == [name for name in __cpu_dispatch__ if __cpu_features__[name]]
    for name in found:
        assert not _blocked(name), name
    for name in __cpu_dispatch__:
        if _blocked(name):
            assert not __cpu_features__[name], name


def _lj38() -> object:
    from ase import Atoms
    from ase.calculators.lj import LennardJones

    positions = np.random.default_rng(38).normal(scale=0.8, size=(38, 3))
    atoms = Atoms(numbers=[1] * 38, positions=positions)
    atoms.calc = LennardJones()
    return atoms


def _pt7() -> object:
    from ase import Atoms
    from ase.calculators.emt import EMT

    a = 2.7
    base = np.array(
        [
            [0.0, 0.0, 0.0],
            [a, 0.0, 0.0],
            [-a, 0.0, 0.0],
            [0.0, a, 0.0],
            [0.0, -a, 0.0],
            [0.0, 0.0, a],
            [0.0, 0.0, -a],
        ]
    )
    atoms = Atoms("Pt7", positions=base + np.random.default_rng(7).normal(scale=0.02, size=base.shape))
    atoms.calc = EMT()
    return atoms


def _trajectory(kind: str, energies: list[float] | None = None) -> list[np.ndarray]:
    """Positions at every frame of the five-step run. Energies only on request."""
    from rgmin.ase import LBFGS

    atoms = {"lj38": _lj38, "pt7": _pt7}[kind]()
    frames: list[np.ndarray] = []

    def grab() -> None:
        frames.append(np.array(atoms.get_positions(), dtype=np.float64))
        if energies is not None:
            energies.append(float(atoms.get_potential_energy()))

    opt = LBFGS(atoms, logfile=None, maxstep=0.1)
    opt.attach(grab, interval=1)
    opt.run(fmax=0.0, steps=_STEPS)
    return frames


def trajectory_sha256(kind: str) -> str:
    positions = np.asarray(_trajectory(kind), dtype=np.float64)
    return hashlib.sha256(positions.tobytes()).hexdigest()


def main() -> None:
    action, *args = sys.argv[1:]
    if action == "dispatch":
        from numpy._core._multiarray_umath import __cpu_dispatch__

        print(json.dumps([name for name in __cpu_dispatch__ if _blocked(name)]))
        return

    assert_numpy_dispatch_disabled()
    if action == "frames":
        kind, probe = args
        energies: list[float] = []
        frames = _trajectory(kind, energies)
        record: dict[str, object] = {
            "energies": energies,
            "positions": [frame.tolist() for frame in frames],
        }
        value = np.array([float.fromhex(probe)])
        if kind == "pt7":
            record["exp"] = float(np.exp(value)[0])
        else:
            record["cube"] = float((value**3)[0])
        print(json.dumps(record))
    elif action == "threads":
        (kind,) = args
        for workers in (1, 2, 8):
            with ThreadPoolExecutor(max_workers=workers) as pool:
                hashes = list(pool.map(trajectory_sha256, [kind] * workers))
            if len(set(hashes)) != 1:
                raise AssertionError(hashes)
            print(hashes[0] if kind == "pt7" else " ".join(hashes))
    elif action == "once":
        (kind,) = args
        print(trajectory_sha256(kind))
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main()
