The Wolfe zoom in `Lbfgs::minimize` and `Lbfgs::minimize_box` now
takes the midpoint when the far bracket value is out of scale with
the near end. The reusable line search already uses this test. When
the unscaled cubic discriminant overflows, the zoom uses the scaled
cubic, and keeps that minimizer only inside the central eighty
percent of the bracket.
