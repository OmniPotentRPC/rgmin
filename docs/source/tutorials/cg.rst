

Conjugate gradients
-------------------

Two steps share the Polak-Ribière coefficient. ``Method::eon_cg`` selects that coefficient and ``Restart::powell`` at threshold 0.5, and the session still line-searches. ``should_restart`` compares the gradient with the previous gradient. A session step calls ``should_restart_metric`` with ``z = P^{-1} g`` when a metric is installed, and with ``z = g`` otherwise. ``minimize_eon_cg`` is the client step: the previous direction is kept only when ``|g_k . g_{k-1}| < 0.5 |g_{k-1}|^2``, one curvature probe, no line search, then the per-atom cap.

``Solver::set_cg_probe`` gives that probe to an unconstrained session of nonlinear CG. A positive finite length is the distance of one extra gradient along the unit search direction. The step is the one-dimensional Newton length from the two directional derivatives (Sheppard, Terrell, and Henkelman, J. Chem. Phys. 128, 134106 (2008), `https://doi.org/10.1063/1.2841941 <https://doi.org/10.1063/1.2841941>`_). The unit direction has length 1 in the manifold metric. On a curved session the direction and the probe are projected onto the tangent space, both gradients are the Riemannian gradients, and each slope is the metric inner product of that gradient with the retraction velocity. Sphere and Stiefel use the induced Euclidean metric. After an accepted step the next direction is built from the preconditioned Riemannian gradient, and the downhill test uses the same metric. A positive-curvature step is still clipped by the session caps. For f = x\ :sup:`2`\/2 at x = 1 and probe 1e-6 the Newton length is 1, the default per-atom cap 0.2 leaves x at 0.8, and clearing both caps leaves x at 0. Curvature that is not positive and finite uses a positive finite per-atom cap as the coefficient of the unit direction, then the Euclidean cap, then ``istep`` times the Euclidean length of the direction, and the direction norm when that length is not positive and finite. On a flat kind that coefficient is the Euclidean length of the whole step, not the largest-atom scaling of the trial clip. The stored direction is unscaled. A refused trial or an uphill direction restarts from steepest descent. Zero clears the probe. A negative, NaN, or infinite length is rejected and leaves any installed probe in place. Leaving the probe unset keeps the line search.

The listing is ``examples/tutorial_cg.rs``, whole. Continuous integration runs it, so it is the program as it builds.

.. code:: rust

    //! Line-search-free conjugate gradients, the eOn client step.
    //!
    //! `cargo run --example tutorial_cg`

    use rgmin::{EonCg, minimize_eon_cg};

    fn main() {
        let mut x = vec![1.0, -2.0, 0.5];
        let opts = EonCg::default().with_gtol(1e-8).with_max_iter(200);
        let report = minimize_eon_cg(
            &mut x,
            |xs, gs| {
                let mut f = 0.0;
                for (x, g) in xs.iter().zip(gs.iter_mut()) {
                    f += x * x;
                    *g = 2.0 * x;
                }
                f
            },
            &opts,
        );
        assert!(report.converged, "grad {}", report.grad);
        assert!(report.energy < 1e-12, "energy {}", report.energy);
        assert!(x.iter().all(|v| v.abs() < 1e-5), "{x:?}");
    }

``Method::polak_ribiere_plus`` is SciPy's ``method="CG"``: ``max(0, β)``. The Python session named ``cg`` uses that coefficient with a strong Wolfe search, because SciPy does. The eOn client step does not.
