# Copyright (c) 2026 Rohit Goswami
# SPDX-License-Identifier: MIT
"""``rgmin.lindh_hessian`` in both extension modules.

``tests/model_hessian.rs`` checks the model. These tests check what the
Python function adds: the units, the order of the atoms, the cell and the
periodic axes, the fixed atoms, and the refusals.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from rgmin import lindh_hessian

HOWTO = (
    Path(__file__).resolve().parents[2] / "docs" / "orgmode" / "howto" / "python.org"
)
HARTREE = 27.211386245988
BOHR = 0.529177210903

# Hydrogen peroxide with a water molecule beside it.
NUMBERS = [8, 8, 1, 1, 8, 1, 1]
POSITIONS = np.array(
    [
        [0.00, 0.72, 0.03],
        [0.02, -0.73, 0.00],
        [0.78, 0.89, 0.49],
        [-0.79, -0.90, 0.47],
        [2.35, 0.41, 1.02],
        [2.91, 1.17, 0.84],
        [2.92, -0.31, 1.27],
    ]
)
# Three vectors without a right angle, with bonds across every face.
CELL = np.array([[5.1, 0.0, 0.0], [0.9, 3.2, 0.0], [-0.4, 0.7, 2.7]])


def blocks(atoms: list[int]) -> np.ndarray:
    """Rows of a matrix that belong to ``atoms``."""
    return (3 * np.asarray(atoms)[:, None] + np.arange(3)).ravel()


def test_a_pair_is_a_spring_of_the_published_strength() -> None:
    at = np.array([[0.1, -0.2, 0.3], [0.4, 0.3, 0.7]])
    length = np.linalg.norm(at[1] - at[0])
    along = (at[1] - at[0]) / length
    # Two hydrogen atoms: alpha is 1 / bohr^2 and the reference 1.35 bohr.
    weight = np.exp(1.35**2 - (length / BOHR) ** 2)
    spring = 0.45 * weight * HARTREE / BOHR**2 * np.outer(along, along)
    expect = np.block([[spring, -spring], [-spring, spring]])
    np.testing.assert_allclose(
        lindh_hessian(at, [1, 1]), expect, rtol=1e-13, atol=1e-13
    )


def test_the_matrix_can_start_a_minimizer() -> None:
    matrix = lindh_hessian(POSITIONS, NUMBERS, dihedrals=True)
    assert matrix.shape == (21, 21)
    np.testing.assert_array_equal(matrix, matrix.T)
    values = np.linalg.eigvalsh(matrix)
    slack = 1e-12 * values[-1]
    assert np.count_nonzero(np.abs(values) < slack) == 6
    assert values[6] > 1e-4
    shift = np.tile(np.eye(3), (7, 1))
    assert np.abs(matrix @ shift).max() < slack


def test_torsions_only_add_stiffness() -> None:
    plain = lindh_hessian(POSITIONS, NUMBERS)
    added = np.linalg.eigvalsh(
        lindh_hessian(POSITIONS, NUMBERS, dihedrals=True) - plain
    )
    assert added[0] > -1e-12 * np.linalg.norm(plain, 2)
    assert added[-1] > 1e-3


def test_the_rows_follow_the_atoms() -> None:
    order = [5, 2, 0, 6, 3, 1, 4]
    whole = lindh_hessian(POSITIONS, NUMBERS, dihedrals=True)
    mixed = lindh_hessian(POSITIONS[order], np.array(NUMBERS)[order], dihedrals=True)
    rows = blocks(order)
    np.testing.assert_allclose(mixed, whole[np.ix_(rows, rows)], rtol=0, atol=1e-11)


@pytest.mark.parametrize("cell", [None, CELL])
def test_fixed_atoms_have_no_rows_and_still_act(cell: np.ndarray | None) -> None:
    whole = lindh_hessian(POSITIONS, NUMBERS, cell=cell, dihedrals=True)
    fixed = [1, 4, 6]
    rows = blocks([0, 2, 3, 5])
    expect = whole[np.ix_(rows, rows)]
    mask = np.isin(np.arange(7), fixed)
    for given in (fixed, mask, mask.tolist(), np.array([-6, 4, -1])):
        part = lindh_hessian(POSITIONS, NUMBERS, cell=cell, fixed=given, dihedrals=True)
        np.testing.assert_allclose(part, expect, rtol=0, atol=1e-11)
    for nothing in ([], np.zeros(7, dtype=bool)):
        same = lindh_hessian(
            POSITIONS, NUMBERS, cell=cell, fixed=nothing, dihedrals=True
        )
        np.testing.assert_array_equal(same, whole)


def test_only_the_named_axes_repeat() -> None:
    def matrix(**box: object) -> np.ndarray:
        return lindh_hessian(POSITIONS, NUMBERS, dihedrals=True, **box)  # type: ignore[arg-type]

    alone = matrix()
    whole = matrix(cell=CELL)
    assert np.abs(whole - alone).max() > 1e-3
    np.testing.assert_array_equal(matrix(cell=CELL, pbc=True), whole)
    np.testing.assert_array_equal(matrix(cell=CELL, pbc=False), alone)
    np.testing.assert_array_equal(matrix(cell=np.zeros((3, 3)), pbc=[False] * 3), alone)
    np.testing.assert_array_equal(matrix(pbc=False), alone)
    chain = matrix(cell=CELL, pbc=(True, False, False))
    np.testing.assert_array_equal(matrix(cell=[CELL[0], [0, 0, 0], [0, 0, 0]]), chain)
    assert np.abs(chain - alone).max() > 1e-3
    assert np.abs(chain - whole).max() > 1e-3
    np.testing.assert_array_equal(
        matrix(cell=[4.0, 4.5, 5.0]), matrix(cell=np.diag([4.0, 4.5, 5.0]))
    )


def test_an_atom_may_be_named_by_any_of_its_images() -> None:
    whole = lindh_hessian(POSITIONS, NUMBERS, cell=CELL, dihedrals=True)
    moved = (
        POSITIONS
        + np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [0, -2, 0],
                [3, 1, -1],
                [0, 0, 1],
                [-1, 1, 0],
                [0, 0, 0],
            ]
        )
        @ CELL
    )
    again = lindh_hessian(moved, NUMBERS, cell=CELL, dihedrals=True)
    np.testing.assert_allclose(again, whole, rtol=0, atol=1e-10)


def test_the_cutoff_names_the_bonds() -> None:
    pair = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.0]])
    assert not lindh_hessian(pair, [1, 1]).any()
    assert not lindh_hessian(pair, [1, 1], r_cut=2.9).any()
    assert lindh_hessian(pair, [1, 1], r_cut=3.1)[2, 2] > 0.0


def test_the_layout_of_the_input_does_not_matter() -> None:
    expect = lindh_hessian(POSITIONS, NUMBERS, fixed=[3])
    reversed_view = POSITIONS[:, ::-1][:, ::-1]
    for given in (np.asfortranarray(POSITIONS), reversed_view, POSITIONS.tolist()):
        np.testing.assert_array_equal(lindh_hessian(given, NUMBERS, fixed=[3]), expect)
    for numbers in (
        np.array(NUMBERS, dtype=np.int64),
        np.array(NUMBERS, dtype=np.uint8),
        tuple(NUMBERS),
    ):
        np.testing.assert_array_equal(
            lindh_hessian(POSITIONS, numbers, fixed=[3]), expect
        )
    frozen = POSITIONS.copy()
    frozen.setflags(write=False)
    np.testing.assert_array_equal(lindh_hessian(frozen, NUMBERS, fixed=[3]), expect)


@pytest.mark.parametrize(
    ("change", "text"),
    [
        ({"positions": POSITIONS.ravel()}, r"shape \(N, 3\)"),
        ({"positions": POSITIONS[:, :2]}, r"shape \(N, 3\)"),
        ({"positions": np.full((7, 3), np.nan)}, "not finite"),
        ({"numbers": NUMBERS[:-1]}, "one integer per atom"),
        ({"numbers": [8.5, *NUMBERS[1:]]}, "one integer per atom"),
        ({"numbers": [0, *NUMBERS[1:]]}, "atomic number"),
        ({"cell": np.eye(2)}, "three lattice vectors"),
        ({"cell": [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]]}, "cell|lattice"),
        ({"cell": np.full((3, 3), np.inf)}, "cell|lattice"),
        ({"pbc": True}, "needs a lattice vector"),
        (
            {"cell": [CELL[0], CELL[1], [0, 0, 0]], "pbc": True},
            "needs a lattice vector",
        ),
        ({"fixed": range(7)}, "multiple of 3"),
        ({"r_cut": -1.0}, "r_cut"),
    ],
)
def test_an_input_without_a_matrix_is_refused(
    change: dict[str, object], text: str
) -> None:
    given: dict[str, object] = {"positions": POSITIONS, "numbers": NUMBERS, **change}
    with pytest.raises(ValueError, match=text):
        lindh_hessian(**given)  # type: ignore[arg-type]


def test_a_fixed_atom_has_to_exist() -> None:
    with pytest.raises(IndexError):
        lindh_hessian(POSITIONS, NUMBERS, fixed=[7])


def test_the_howto_runs_as_written() -> None:
    if not HOWTO.is_file():
        pytest.skip("docs are not part of this checkout")
    section = HOWTO.read_text().split("\n* Model Hessian\n")[1].split("\n* ")[0]
    blocks = re.findall(r"^#\+begin_src python\n(.*?)^#\+end_src", section, re.S | re.M)
    assert len(blocks) == 2
    scope: dict[str, np.ndarray] = {}
    for source, order in zip(blocks, (27, 24), strict=True):
        exec(compile(source, str(HOWTO), "exec"), scope)
        assert scope["hessian"].shape == (order, order)
