`ExpParams::floor_mu` and `Solver::set_exp_mu_floor` replace a finite exponential energy-scale estimate below 1 with 1, matching ASE 3.29.0 `Exp.estimate_mu`.
The default stays off, so a positive estimate below 1 is kept, and a caller-supplied scale is not replaced.
