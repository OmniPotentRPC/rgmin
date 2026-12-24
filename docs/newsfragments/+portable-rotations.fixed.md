`tridiagonal_eig` and the solvers built on it return the same bits on every host. Their rotations take the length of a pair from the `libm` crate and no longer from the math library of the host.
