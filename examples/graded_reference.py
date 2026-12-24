#!/usr/bin/env python3
"""Reference smallest eigenvalues of the graded family in graded_cutoff.

Reads lines `n solver lambda nanos repeats` on stdin. Prints each line
again with the relative error of `lambda` against an eigendecomposition
whose precision is at least 256 bits.
"""

import sys
from typing import Any

from mpmath import mp

STRIDE = 8
GUARD_BITS = 128


def working_precision(n: int) -> int:
    """Bits for the reference.

    The family spans `16 (n - 1)` bits from the largest diagonal entry to
    the smallest. The working precision is at least 256 bits, and it keeps
    `GUARD_BITS` extra bits beyond that span.
    """
    span = 16 * (n - 1)
    return max(256, span + GUARD_BITS)


def graded(n: int) -> Any:
    """The matrix of the family at order `n`, as an mpmath matrix."""
    scale = [mp.power(2, -STRIDE * i) for i in range(n)]
    matrix = mp.matrix(n)
    for i in range(n):
        for j in range(n):
            weight = mp.mpf(1) if i == j else mp.mpf("0.5")
            matrix[i, j] = scale[i] * weight * scale[j]
    return matrix


def main() -> None:
    cache: dict[int, tuple[int, Any]] = {}
    print("n solver prec lambda_min reference rel_err nanos repeats")
    for line in sys.stdin:
        parts = line.split()
        if len(parts) != 5:
            continue
        n = int(parts[0])
        solver = parts[1]
        got = mp.mpf(parts[2])
        nanos = parts[3]
        repeats = parts[4]
        if n not in cache:
            mp.prec = working_precision(n)
            values = mp.eigsy(graded(n), eigvals_only=True)
            cache[n] = (mp.prec, values[0])
        prec, ref = cache[n]
        mp.prec = prec
        rel = abs(got - ref) / abs(ref)
        print(
            n,
            solver,
            prec,
            mp.nstr(got, 20, strip_zeros=False),
            mp.nstr(ref, 20, strip_zeros=False),
            mp.nstr(rel, 8, strip_zeros=False),
            nanos,
            repeats,
            sep=" ",
        )


if __name__ == "__main__":
    main()
