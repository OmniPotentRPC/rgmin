# Positive definite gradient and retraction contract

For a symmetric positive definite matrix X, the metric is `tr(X^{-1} U X^{-1} V)`. A Euclidean gradient G maps to the Riemannian gradient `X sym(G) X`. The symbolic check verifies this identity for a general nonsingular symmetric 2 by 2 matrix and a symmetric tangent. Positive definiteness defines the metric domain.

The retraction gives `X + U + U X^{-1} U / 2` when the factorization needs no ridge. A pivot is accepted when it is positive and finite, including a well-conditioned matrix whose entries are small. The ridge, when one is needed, is 0, then 1e-14, then that value times four, for 40 attempts. On a positive scalar diagonal its value is `((x+u)^2+x^2)/(2x)`, which is strictly positive. Lean verifies that scalar identity and positivity. Applying the retraction to the chord of its accepted point adds `(R_x(u)-x)^2/(2x)`. So an accepted point and a tangent cannot be interchanged.

The diagonal fixture has `x=2` and `u`-2/5=. One retraction gives `41/25`; retraction of its chord gives `4181/2500`. The strict Sollya driver checks two binary64 scalar evaluations against those exact values. It does not establish an error bound for a general Cholesky solve, a ridge fallback, or an arbitrary-dimensional matrix product. The Rust tests check the implementation and the two-call contract for initial and accepted points.

The symbolic and floating checks run with `python3 validation/check_spd_retraction.py`, with SymPy and Sollya available. For Lean, run `lake env lean Rgmin/SpdRetraction.lean` from `proofs/lean` with the dependencies in its manifest.
