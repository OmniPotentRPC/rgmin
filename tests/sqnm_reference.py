#!/usr/bin/env python3
"""Reference steps for ``rgmin::Sqnm``, in dense NumPy matrices.

The equations are those of ``src/sqnm.rs`` in another form. The subspace
comes from the singular value decomposition of the scaled moves, not from
the eigenvectors of their overlap. Points and gradients reach the planes
through pseudo-inverses. A step under a constraint solves the bordered
system of the model Hessian.

stdout holds one ``case.call.name value...`` line for each vector: the
arguments of every call, then the ``origin``, the ``step`` and the
``response`` it has to give. ``case.settings`` holds ``alpha0 history
max_rise max_move``. The points of the calls are partly the ones the steps
propose and partly set by hand, so that every branch of the method runs.
No branch is a matter of rounding: ``above`` refuses such a comparison.

Remint: ``uv run --python 3.12 --with numpy==2.5.1 python
tests/sqnm_reference.py > tests/data/sqnm_reference.txt``.
"""
from collections import Counter

import numpy as np


def above(values, threshold):
    assert np.min(np.abs(values - threshold)) > 1e-6 * threshold
    return values > threshold


class Reference:
    def __init__(self, name, dim, alpha0, history, max_rise, max_move):
        self.name, self.dim, self.calls = name, dim, 0
        self.alpha0, self.history = alpha0, history
        self.max_rise, self.max_move = max_rise, max_move
        self.alpha, self.points, self.gradients = alpha0, [], []
        self.energy, self.capped, self.branches = None, False, Counter()
        self.write("settings", [alpha0, history, max_rise, max_move])

    def write(self, name, values):
        key = f"{self.name}.{name}"
        print(key, *(repr(float(v)) for v in np.ravel(values)))

    def record(self, **vectors):
        for name, values in vectors.items():
            if values is not None:
                self.write(f"{self.calls:02d}.{name}", values)

    def cap(self, move):
        longest = np.sqrt((move.reshape(-1, 3) ** 2).sum(axis=1)).max()
        short = above(longest, self.max_move)
        return (move * self.max_move / longest if short else move), short

    def store(self, x, gradient):
        self.points = (self.points + [x])[-self.history - 1 :]
        self.gradients = (self.gradients + [gradient])[-self.history - 1 :]

    def inverse_hessian(self):
        eye = np.eye(self.dim)
        if len(self.points) < 2:
            return self.alpha * eye
        moves = np.diff(self.points, axis=0).T
        lengths = np.linalg.norm(moves, axis=0)
        changes = np.diff(self.gradients, axis=0).T / lengths
        left, s, right = np.linalg.svd(moves / lengths, full_matrices=False)
        keep = above((s / s[0]) ** 2, 1e-4)
        self.branches["dropped direction"] += int((~keep).sum())
        basis = left[:, keep]
        images = changes @ right[keep].T / s[keep]
        product = basis.T @ images
        h, v = np.linalg.eigh(0.5 * (product + product.T))
        self.branches["negative curvature"] += int((h < 0).sum())
        basis, images = basis @ v, images @ v
        residue = np.linalg.norm(images - basis * h, axis=0)
        inner = basis @ np.diag(1.0 / np.hypot(h, residue)) @ basis.T
        return self.alpha * (eye - basis @ basis.T) + inner

    def advance(self, normal=None):
        if len(self.points) > 1:
            across = np.eye(self.dim)
            if normal is not None:
                across = across - np.outer(normal, normal)
            before, after = (across @ g for g in self.gradients[-2:])
            cosine = before @ after / np.linalg.norm(before) / np.linalg.norm(after)
            growing = above(cosine, 0.2)
            factor = (0.99 if self.capped else 1.05) if growing else 0.85
            self.branches[f"alpha times {factor}"] += 1
            self.alpha = np.clip(factor * self.alpha, self.alpha0, 1e3 * self.alpha0)
        inverse, gradient = self.inverse_hessian(), self.gradients[-1]
        if normal is None:
            step, response = -inverse @ gradient, None
        else:
            hessian, column = np.linalg.inv(inverse), normal[:, None]
            bordered = np.block([[hessian, column], [column.T, np.zeros((1, 1))]])
            step = np.linalg.solve(bordered, np.append(-gradient, 0.0))[:-1]
            response = np.linalg.solve(hessian, normal)
        step, self.capped = self.cap(step)
        self.branches["capped step"] += int(self.capped)
        origin = self.points[-1]
        self.record(origin=origin, step=step, response=response)
        self.calls += 1
        return origin + step, response

    def step(self, x, energy, gradient):
        self.record(x=x, energy=energy, gradient=gradient)
        rises = self.energy is not None and above(energy - self.energy, self.max_rise)
        if rises and len(self.points) > 1:
            self.branches["refused point"] += 1
            self.alpha = max(0.5 * self.alpha, self.alpha0)
            self.points, self.gradients = self.points[-1:], self.gradients[-1:]
        else:
            self.branches["kept rise"] += int(rises)
            self.store(x, gradient)
            self.energy = energy
        return self.advance()

    def step_constrained(self, x, gradient, normals, offsets, normal):
        self.record(x=x, gradient=gradient, offsets=offsets, normal=normal)
        self.record(planes=np.array(normals))
        rows = np.array(normals).reshape(len(offsets), self.dim)
        back = np.linalg.pinv(rows)
        across = np.eye(self.dim) - back @ rows
        self.store(x, gradient)
        self.energy = None
        self.gradients = [across @ g for g in self.gradients]
        shifts = [back @ (np.array(offsets) - rows @ p) for p in self.points]
        shifts[-1], short = self.cap(shifts[-1])
        self.points = [p + s for p, s in zip(self.points, shifts)]
        if short:
            self.branches["point far from the planes"] += 1
            self.points, self.gradients = self.points[-1:], self.gradients[-1:]
            self.alpha = self.alpha0
        unit = across @ normal
        return self.advance(unit / np.linalg.norm(unit))

    def require(self, *branches):
        missing = [b for b in branches if not self.branches[b]]
        assert not missing, f"{self.name} never reached {missing}: {self.branches}"


STIFFNESS = np.array([1.0, 3.0, 9.0, 27.0, -2.0, 5.0])
COUPLING = 0.7


def surface(x):
    """A quartic with a saddle at the origin and coupled coordinates."""
    energy = 0.5 * STIFFNESS @ x**2 + COUPLING * x[:-1] @ x[1:] + 0.25 * np.sum(x**4)
    gradient = STIFFNESS * x + x**3
    gradient[:-1] += COUPLING * x[1:]
    gradient[1:] += COUPLING * x[:-1]
    return energy, gradient


def free():
    run = Reference("free", 6, 0.02, 4, 1e-3, 0.3)
    x = np.array([0.9, -0.7, 0.4, 0.3, 0.05, -0.6])
    energy, gradient = surface(x)
    # The first step of a history is kept although the energy rises.
    x, _ = run.step(x, energy - 10.0, gradient)
    for call in range(1, 30):
        if call in (9, 17):
            x = x + 0.4 * np.array([0.3, -1.0, 0.6, 1.0, 0.2, 0.7])
        if call == 13:
            # Two moves along one line repeat one direction.
            x = run.points[-1] + 1.001 * (run.points[-1] - run.points[-2])
        x, _ = run.step(x, *surface(x))
    run.require(
        "kept rise",
        "refused point",
        "dropped direction",
        "negative curvature",
        "alpha times 1.05",
        "alpha times 0.99",
        "alpha times 0.85",
        "capped step",
    )


def constrained():
    run = Reference("constrained", 6, 0.02, 3, float("inf"), 0.1)
    x = np.array([0.5, -0.3, 0.2, 0.1, 0.4, -0.2])
    plane = np.array([1.0, 2.0, -1.0, 0.5, 0.3, 0.0])
    second = np.array([0.0, 0.4, 0.2, -0.1, 1.0, 0.8])
    normal = np.array([0.2, -0.5, 1.0, 0.3, -0.7, 0.6])
    turn = np.array([0.4, 0.1, -0.3, 0.8, 0.2, -0.5])
    for call in range(24):
        planes = [plane + 0.02 * call * turn, second][: 1 + call // 8 % 2]
        offsets = [0.1 * np.sin(0.4 * call), 0.3][: len(planes)]
        if call == 19:
            x = x + 0.3 * plane
        n = normal - 0.01 * call * turn
        x, response = run.step_constrained(x, surface(x)[1], planes, offsets, n)
        # The host moves along the normal at the lowest energy.
        x = x + 0.03 * np.cos(0.5 * call) * response / np.linalg.norm(response)
    run.require(
        "point far from the planes",
        "alpha times 1.05",
        "alpha times 0.99",
        "alpha times 0.85",
        "capped step",
    )


if __name__ == "__main__":
    free()
    constrained()
