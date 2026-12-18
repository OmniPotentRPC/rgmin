The Armijo search in `minimize_rlbfgs` now opens at t = 1.
This is a user-visible change against v1.3.0.
The opt-in `maxmove` cap still limits the first trial.
A moved trial that does not lower the value is rejected.
