# The Lindh model Hessian as the start matrix of L-BFGS

Nine problems of `beat.md` and three arms:

- `eon` is L-BFGS with a memory of 20 and a per-atom cap of 0.2.
- `lindh` is the same rule with the model Hessian as `H0`
  (`Solver::set_lindh_model`).
- `lindh-atom` keeps the direction of the model when a step is longer
  than the cap, and scales it so that the longest atom moves by the
  cap (`Solver::set_lbfgs_model_atom`).

A run ends when the largest gradient of an atom is below 0.01, on
water below 0.05.

## Calls from many starts

```
cargo run --release --locked --example bench_algo -- --lindh-starts bench/raw/lindh-starts.csv
```

A start is the geometry of the problem with a uniform move of at most
0.05 (0.03 for Lennard-Jones) added to every coordinate. The columns
of the arms are mean force calls. A ratio is the geometric mean of the
calls divided by those of `eon` from the same start, with its standard
error.

| problem | atoms | starts | eon | lindh | ratio | lindh-atom | ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| LJ75 | 75 | 1024 | 211.6 | 155.3 | 0.740 ± 0.010 | 144.0 | 0.678 ± 0.010 |
| LJ98 | 98 | 1024 | 181.2 | 127.8 | 0.715 ± 0.008 | 115.9 | 0.643 ± 0.008 |
| LJ150 | 150 | 1024 | 431.8 | 297.8 | 0.700 ± 0.010 | 293.0 | 0.688 ± 0.011 |
| Morse Pt slab | 576 | 1024 | 22.6 | 16.2 | 0.717 ± 0.003 | 13.3 | 0.591 ± 0.002 |
| Gupta Pt slab | 1024 | 1024 | 12.9 | 10.0 | 0.777 ± 0.002 | 10.0 | 0.777 ± 0.002 |
| Gupta Cu slab | 4704 | 256 | 12.0 | 7.0 | 0.583 ± 0.000 | 7.0 | 0.583 ± 0.000 |
| Gupta Pt nano | 675 | 1024 | 16.8 | 12.8 | 0.762 ± 0.001 | 11.8 | 0.704 ± 0.001 |
| Gupta Cu nano | 2347 | 256 | 16.0 | 10.7 | 0.670 ± 0.003 | 10.0 | 0.627 ± 0.001 |
| water 16 | 48 | 1024 | 727.4 | 278.2 | 0.383 ± 0.004 | 198.2 | 0.271 ± 0.003 |

All 23,040 runs converged. Both arms take fewer calls than `eon` on
every problem, `lindh` 22 to 62 % and `lindh-atom` 22 to 73 %. One
start decides nothing on a cluster: the calls of `eon` on LJ75 have a
standard deviation of 100 around their mean of 212.

The arms can end in different minima of a cluster. Against `eon` the
mean final energy of `lindh-atom` is lower by 0.61 ± 0.15 on LJ98 and
by 1.27 ± 0.38 on LJ150, and the same within two standard errors on
LJ75 and water. That of `lindh` is higher by 0.44 ± 0.15 on LJ75 and
the same within two standard errors on the other three. On the metals
the mean energies differ by at most 0.011, on the copper slab, which
is 2e-6 per atom.

## Cost of a step

```
cargo run --release --locked --example bench_algo -- --lindh bench/raw/lindh-scale.csv 5
```

Milliseconds on one core of an Intel Xeon Gold 6248R at 3.0 GHz with
rustc 1.89.0, medians of five runs from one start. `force` is one
force call, and the columns of the arms are the rest of one step.
`break-even` is the time of a force call above which `lindh-atom`
needs less time than `eon`, with the mean calls of the table above.

| problem | atoms | force | eon | lindh | lindh-atom | break-even |
|---|---:|---:|---:|---:|---:|---:|
| LJ75 | 75 | 0.168 | 0.024 | 0.344 | 0.360 | 0.69 |
| LJ98 | 98 | 0.286 | 0.029 | 0.473 | 0.468 | 0.75 |
| LJ150 | 150 | 0.682 | 0.086 | 0.918 | 0.896 | 1.6 |
| Morse Pt slab | 576 | 2.66 | 0.139 | 0.882 | 0.814 | 0.83 |
| Gupta Pt slab | 1024 | 7.88 | 0.205 | 1.420 | 1.421 | 4.0 |
| Gupta Cu slab | 4704 | 138 | 0.764 | 6.175 | 6.155 | 6.8 |
| Gupta Pt nano | 675 | 1.93 | 0.169 | 0.946 | 0.933 | 1.6 |
| Gupta Cu nano | 2347 | 14.2 | 0.493 | 3.557 | 3.548 | 4.6 |
| water 16 | 48 | 0.0147 | 0.017 | 0.089 | 0.091 | 0.011 |

The matrix is built again at every step. One build and one solve
beside one call of the test potential, which costs O(N²):

| system | atoms | force ms | build and solve ms | ratio |
|---|---:|---:|---:|---:|
| Gupta Cu slab | 4704 | 138.4 | 8.55 | 6.2 % |
| LJ cube | 103823 | 286069 | 409 | 0.14 % |

The terms are summed in 3 by 3 blocks. Conjugate gradients,
preconditioned by the inverses of the diagonal blocks, stop at a
relative residual of 1e-2 or after 32 products. An incomplete Cholesky
factor of the same sparsity took longer than the products it removed.

The raw rows are `raw/lindh-starts.csv`, `raw/lindh-scale.csv` and
`raw/lindh-overhead.csv`. `raw/lindh-basin.csv` records the accepted
steps of `eon` and `lindh-atom` from one start of LJ150, 233 and 170.
Each has a negative slope `g·s`, and none moves an atom by more than
0.2.

## Default

The model needs the atomic numbers, which a minimizer does not have.
It stays opt-in, and the eOn cap remains the default.
