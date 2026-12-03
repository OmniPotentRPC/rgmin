SCG now stops on a rejected trial that meets two tests.
The gradient must be below the stationarity test.
That test compares `||g||^2` with `f64::EPSILON`.
The rise must sit within eight machine epsilons of the current value.
The bound is relative to the larger magnitude.
Without this stop, each rejection raises the damping.
The next trial is then a different nearby point.
The loop keeps rejecting stationary in-window trials.
The search wanders across many nearby points.
An accepted step happens to stop the run.
Without the new arm the jitter -2 test reports 19 steps instead of 1.
The C entry point `rgmin_minimize_scg` takes the same path.
