

Minimize inside a box
---------------------

Use ``Lbfgs::minimize_box`` when some coordinates have bounds and the minimum may sit on one of them.
It is limited-memory Broyden-Fletcher-Goldfarb-Shanno with bounds (L-BFGS-B), the method behind SciPy's ``method="L-BFGS-B"``.
:doc:`../explanation/quasi-newton` explains the step.

Create a project as in :doc:`../tutorials/quickstart` and use the released crate with its default features.
Put the example in ``src/main.rs`` and run ``cargo run``.

Relax inside the box
~~~~~~~~~~~~~~~~~~~~

Give one lower and one upper bound per coordinate.
A side with no bound is ``f64::NEG_INFINITY`` or ``f64::INFINITY``.
The objective returns the value and the gradient, or ``None`` to stop.

.. code:: rust

    use ndarray::{ArrayView1, array};
    use rgmin::Lbfgs;

    fn main() {
        // The minimum (2, -1) is outside the box, which stops x[0] at 1.
        let fg = |x: ArrayView1<f64>| {
            let f = (x[0] - 2.0).powi(2) + (x[1] + 1.0).powi(2);
            Some((f, array![2.0 * (x[0] - 2.0), 2.0 * (x[1] + 1.0)]))
        };
        let lower = array![f64::NEG_INFINITY, f64::NEG_INFINITY];
        let upper = array![1.0, f64::INFINITY];
        let mut opt = Lbfgs::default();
        let (f, x, _) = opt.minimize_box(array![0.0, 0.0].view(), lower.view(), upper.view(), 100, fg);
        assert_eq!(x[0], 1.0);
        assert!((x[1] + 1.0).abs() < 1e-6 && (f - 1.0).abs() < 1e-12);
        println!("Point {x:?}, value {f}");
    }

``minimize_box`` returns the value, the point and the evaluation count, as ``Lbfgs::minimize`` does.
The example prints a point near ``(1, -1)`` and a value near 1. The first coordinate stops at its upper bound.
In a checkout, ``cargo test --doc`` checks the example in the documentation of ``minimize_box``.

What the call does with the bounds
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- A start outside the box is clipped into it, and ``fg`` never sees a point outside.

- The run stops when the projected gradient ``x - clip(x - g, lower, upper)`` is below ``opt.gtol`` in ``opt.norm``.
  The run can end while the gradient presses a coordinate against its bound.

- The pairs stay in ``opt`` after the call, as with ``minimize``, and ``opt.forget()`` drops them.

- ``minimize_box_watched`` takes a second closure that sees each accepted iterate and can stop the run.

When to use something else
~~~~~~~~~~~~~~~~~~~~~~~~~~

- With no finite bound the Cauchy point meets no bend, and the reduced step is the two-loop direction up to rounding.
  The unit test ``unbounded_direction_is_the_two_loop_direction`` checks that to 1e-12.
  ``Lbfgs::minimize`` is a different rule. The default is the eOn cap.
  ``LbfgsStep::Wolfe`` is the strong Wolfe search that ``minimize_box`` runs along its direction.

- Use ``Lbfgs.highs`` to keep the two-loop direction and project it onto a box, a trust region or linear equalities (:doc:`highs-qp`).
  That route needs the ``highs`` feature.

- A ``Solver`` session does not take this mode yet.
