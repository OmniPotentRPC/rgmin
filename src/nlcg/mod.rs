//! Nonlinear CG: conjugacy coefficient and restart.
//!
//! [`nlcg::lammps_line`] searches a direction. It does not read conjugacy state,
//! and no default solver calls it.

/// Quadratic, backtrack, and forcezero searches.
pub mod lammps_line;

use ndarray::ArrayView1;

/// Shared vectors for a β evaluation.
#[derive(Clone, Debug)]
pub struct ConjugacyContext<'a> {
    /// `g_k`.
    pub current_gradient: ArrayView1<'a, f64>,
    /// `g_{k-1}`.
    pub previous_gradient: ArrayView1<'a, f64>,
    /// `d_{k-1}` (search direction, already a descent direction).
    pub previous_direction: ArrayView1<'a, f64>,
}

/// Conjugacy coefficient β. Formulas are Nocedal and Wright chapter 5
/// (<https://doi.org/10.1007/978-0-387-40065-5>).
#[derive(Clone, Debug, PartialEq)]
pub enum Conjugacy {
    /// Fletcher-Reeves, NJWS 5.41a: `||g||^2 / ||g_old||^2`.
    ///
    /// Fletcher and Reeves, *Function minimization by conjugate gradients*,
    /// <https://doi.org/10.1093/comjnl/7.2.149>.
    FletcherReeves,
    /// Polak-Ribiere, NJWS 5.44: `g·(g - g_old) / ||g_old||^2`.
    ///
    /// Polak and Ribiere, *Note sur la convergence de methodes de directions
    /// conjuguees* (1969).
    PolakRibiere,
    /// Hestenes-Stiefel, NJWS 5.46: `g·y / (y·d_old)`.
    ///
    /// Hestenes and Stiefel, *Methods of Conjugate Gradients for Solving
    /// Linear Systems* (1952).
    HestenesStiefel,
    /// Dai-Yuan, NJWS 5.49: `||g||^2 / (d_old·y)`.
    ///
    /// Dai and Yuan, *A Nonlinear Conjugate Gradient Method with a Strong
    /// Global Convergence Property*, <https://doi.org/10.1137/S1052623497318992>.
    DaiYuan,
    /// Fletcher conjugate descent: `||g||^2 / (- d_old·g_old)`.
    ///
    /// Same denominator as Liu-Storey. Hager and Zhang review the formula
    /// in *A New Conjugate Gradient Method with Guaranteed Descent and an
    /// Efficient Line Search*, <https://doi.org/10.1137/030601880>.
    ConjugateDescent,
    /// Hager-Zhang (2005) eq. 1.3 / NJWS 5.50.
    ///
    /// Hager and Zhang, *A New Conjugate Gradient Method with Guaranteed
    /// Descent and an Efficient Line Search*,
    /// <https://doi.org/10.1137/030601880>. A non-finite value of the
    /// formula is 0, the same restart the other formulas take.
    HagerZhang,
    /// Liu-Storey (1991): `- g·y / (d_old·g_old)`.
    ///
    /// Liu and Storey, *Efficient generalized conjugate gradient algorithms,
    /// part 1: Theory*, <https://doi.org/10.1007/BF00940464>.
    LiuStorey,
    /// Gilbert-Nocedal FR-PR hybrid, NJWS 5.48.
    ///
    /// Nocedal and Wright, *Numerical Optimization*,
    /// <https://doi.org/10.1007/978-0-387-40065-5>.
    FrPr,
    /// Polak-Ribiere-Polyak `max(0, β_PR)`. SciPy `method="CG"` uses this
    /// form. A negative coefficient is replaced by a restart.
    ///
    /// Gilbert and Nocedal, *Global convergence properties of conjugate
    /// gradient methods for optimization*,
    /// <https://doi.org/10.1137/0802003>.
    PolakRibierePlus,
    /// xtsci `HybridizedConj`: `max` or `min` of two child β formulas.
    ///
    /// This is not the Gilbert-Nocedal FR-PR hybrid ([`Self::FrPr`]).
    #[non_exhaustive]
    Hybrid {
        /// First formula.
        a: Box<Conjugacy>,
        /// Second formula.
        b: Box<Conjugacy>,
        /// `true` is `max(β_a, β_b)`; `false` is `min`.
        take_max: bool,
    },
}

/// Restart when conjugacy is lost.
///
/// Nocedal and Wright, *Numerical Optimization*,
/// <https://doi.org/10.1007/978-0-387-40065-5>.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Restart {
    /// Never force β = 0.
    Never,
    /// NJWS 5.52: restart when `|g·g_old| / ||g||^2 >= threshold`.
    ///
    /// Nocedal and Wright, *Numerical Optimization*,
    /// <https://doi.org/10.1007/978-0-387-40065-5>.
    #[non_exhaustive]
    Njws {
        /// ν; book default is 0.1.
        threshold: f64,
    },
    /// eOn `ConjugateGradients::getStep`: restart when
    /// `|g·g_old| >= threshold * ||g_old||^2`. The client uses 0.5.
    #[non_exhaustive]
    Powell {
        /// Fraction of `||g_old||^2`. The eOn value is 0.5.
        threshold: f64,
    },
}

impl Restart {
    /// Default NJWS restart with ν = 0.1.
    pub fn njws() -> Self {
        Self::Njws { threshold: 0.1 }
    }

    /// eOn conjugate-gradient restart, threshold 0.5.
    pub fn powell() -> Self {
        Self::Powell { threshold: 0.5 }
    }

    /// NJWS restart at `threshold`.
    pub const fn njws_at(threshold: f64) -> Self {
        Self::Njws { threshold }
    }

    /// Powell restart at `threshold`.
    pub const fn powell_at(threshold: f64) -> Self {
        Self::Powell { threshold }
    }

    /// True when the next step should reset to steepest descent.
    pub fn should_restart(&self, ctx: &ConjugacyContext<'_>) -> bool {
        self.should_restart_metric(
            ctx.current_gradient,
            ctx.current_gradient,
            ctx.previous_gradient,
            ctx.previous_gradient,
        )
    }

    /// [`Self::should_restart`] in the metric `<u, v>_P`, with `z = P^{-1} g`.
    pub fn should_restart_metric(
        &self,
        g: ArrayView1<'_, f64>,
        z: ArrayView1<'_, f64>,
        g_old: ArrayView1<'_, f64>,
        z_old: ArrayView1<'_, f64>,
    ) -> bool {
        if g.len() != z.len() || g_old.len() != z_old.len() {
            return true;
        }
        match *self {
            Self::Never => false,
            Self::Njws { threshold } => {
                let gg = dot(g, z);
                if gg <= 0.0 {
                    return true;
                }
                let dev = dot(g, z_old).abs() / gg;
                dev >= threshold
            }
            Self::Powell { threshold } => {
                let gold = dot(g_old, z_old);
                if gold.is_nan() || gold <= 0.0 {
                    return true;
                }
                dot(g, z_old).abs() >= threshold * gold
            }
        }
    }
}

impl Conjugacy {
    /// Combine two formulas with `max` (`take_max`) or `min`.
    pub fn hybrid(a: Conjugacy, b: Conjugacy, take_max: bool) -> Self {
        Self::Hybrid {
            a: Box::new(a),
            b: Box::new(b),
            take_max,
        }
    }

    /// True when β reads the previous search direction.
    ///
    /// Fletcher-Reeves, Polak-Ribiere and FR-PR do not. A stored direction
    /// that already includes a step scale can be passed to them unchanged.
    pub(crate) fn coefficient_uses_direction(&self) -> bool {
        match self {
            Self::FletcherReeves | Self::PolakRibiere | Self::PolakRibierePlus | Self::FrPr => {
                false
            }
            Self::Hybrid { a, b, .. } => {
                a.coefficient_uses_direction() || b.coefficient_uses_direction()
            }
            Self::HestenesStiefel
            | Self::DaiYuan
            | Self::ConjugateDescent
            | Self::HagerZhang
            | Self::LiuStorey => true,
        }
    }

    /// β for this method. A denominator that is zero, lost in the rounding
    /// of its own terms, or `eps` beside the numerator gives 0. Every test
    /// compares products of one unit, so the unit of the gradient does not
    /// change β.
    pub fn beta(&self, ctx: &ConjugacyContext<'_>) -> f64 {
        let g = ctx.current_gradient;
        let gold = ctx.previous_gradient;
        let d = ctx.previous_direction;
        match self {
            Self::FletcherReeves => div(dot(g, g), dot(gold, gold)),
            // g · (g - g_old) without storing the difference.
            Self::PolakRibiere => div(dot_diff(g, g, gold), dot(gold, gold)),
            Self::PolakRibierePlus => Self::PolakRibiere.beta(ctx).max(0.0),
            Self::HestenesStiefel => {
                let y = &g - &gold;
                div(dot(g, y.view()), resolved_dot(y.view(), d))
            }
            Self::DaiYuan => {
                let y = &g - &gold;
                div(dot(g, g), resolved_dot(y.view(), d))
            }
            Self::ConjugateDescent => div(dot(g, g), -resolved_dot(d, gold)),
            Self::HagerZhang => {
                let y = &g - &gold;
                let y_d = resolved_dot(y.view(), d);
                if y_d == 0.0 {
                    return 0.0;
                }
                let y_g = dot(g, y.view());
                let yy = dot(y.view(), y.view());
                let d_g = dot(d, g);
                hager_zhang_beta(y_g, y_d, yy, d_g)
            }
            Self::LiuStorey => div(-dot_diff(g, g, gold), resolved_dot(d, gold)),
            Self::FrPr => {
                let beta_pr = Self::PolakRibiere.beta(ctx);
                let beta_fr = Self::FletcherReeves.beta(ctx);
                if beta_pr < -beta_fr {
                    -beta_fr
                } else if beta_pr.abs() <= beta_fr {
                    beta_pr
                } else {
                    beta_fr
                }
            }
            Self::Hybrid { a, b, take_max } => {
                let ba = a.beta(ctx);
                let bb = b.beta(ctx);
                if *take_max { ba.max(bb) } else { ba.min(bb) }
            }
        }
    }

    /// β in the metric whose Riesz gradient is `z = P^{-1} g`.
    ///
    /// Gradient norms use `g · z`. The Polak-Ribiere numerator is
    /// `z · (g - g_old)`, the preconditioned form. It equals
    /// `g · (z - z_old)` when both maps use the same SPD matrix.
    /// Inner products of a gradient with a direction stay `g · d`.
    /// Passing `z = g` and `z_old = g_old` equals [`Self::beta`].
    pub fn beta_metric(
        &self,
        ctx: &ConjugacyContext<'_>,
        z: ArrayView1<'_, f64>,
        z_old: ArrayView1<'_, f64>,
    ) -> f64 {
        let g = ctx.current_gradient;
        let gold = ctx.previous_gradient;
        let d = ctx.previous_direction;
        let gz = dot(g, z);
        let gz_old = dot(gold, z_old);
        // y is the Euclidean gradient change. The numerator z · y is the
        // preconditioned Polak-Ribiere product. It equals g · (z - z_old)
        // when both Riesz maps use the same SPD P. Polak-Ribiere forms
        // that product in place; the other formulas store y.
        let zy = dot_diff(z, g, gold);
        match self {
            Self::FletcherReeves => div(gz, gz_old),
            Self::PolakRibiere => div(zy, gz_old),
            Self::PolakRibierePlus => Self::PolakRibiere.beta_metric(ctx, z, z_old).max(0.0),
            Self::HestenesStiefel => {
                let y = &g - &gold;
                div(zy, resolved_dot(y.view(), d))
            }
            Self::DaiYuan => {
                let y = &g - &gold;
                div(gz, resolved_dot(y.view(), d))
            }
            Self::ConjugateDescent => div(gz, -resolved_dot(d, gold)),
            Self::HagerZhang => {
                let y = &g - &gold;
                let y_d = resolved_dot(y.view(), d);
                if y_d == 0.0 {
                    return 0.0;
                }
                let yz = &z - &z_old;
                let yy = dot(y.view(), yz.view());
                let d_g = dot(d, g);
                hager_zhang_beta(zy, y_d, yy, d_g)
            }
            Self::LiuStorey => div(-zy, resolved_dot(d, gold)),
            Self::FrPr => {
                let beta_pr = Self::PolakRibiere.beta_metric(ctx, z, z_old);
                let beta_fr = Self::FletcherReeves.beta_metric(ctx, z, z_old);
                if beta_pr < -beta_fr {
                    -beta_fr
                } else if beta_pr.abs() <= beta_fr {
                    beta_pr
                } else {
                    beta_fr
                }
            }
            Self::Hybrid { a, b, take_max } => {
                let ba = a.beta_metric(ctx, z, z_old);
                let bb = b.beta_metric(ctx, z, z_old);
                if *take_max { ba.max(bb) } else { ba.min(bb) }
            }
        }
    }
}

fn dot(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
    crate::vecops::dot_prefix(a, b)
}

/// `a · (b - c)`, each difference formed once before its product.
fn dot_diff(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>, c: ArrayView1<'_, f64>) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), c.len());
    crate::vecops::dot(a, (&b - &c).view())
}

/// `u · v`, or 0 when the sum is within the rounding of its own terms,
/// `|u · v| <= eps sum_i |u_i v_i|`.
///
/// `y · d` and `g_old · d` add terms of both signs. A sum that small has
/// no correct digit left, and a quotient over it would be noise.
pub(crate) fn resolved_dot(u: ArrayView1<'_, f64>, v: ArrayView1<'_, f64>) -> f64 {
    let sum = dot(u, v);
    let terms: f64 = u.iter().zip(v.iter()).map(|(a, b)| (a * b).abs()).sum();
    if sum.abs() <= f64::EPSILON * terms {
        0.0
    } else {
        sum
    }
}

/// Hager-Zhang equation 1.3. A non-finite product is a restart.
fn hager_zhang_beta(numer: f64, y_d: f64, yy: f64, d_g: f64) -> f64 {
    if !(numer.is_finite() && y_d.is_finite() && yy.is_finite() && d_g.is_finite()) {
        return 0.0;
    }
    let beta = numer / y_d - 2.0 * yy * d_g / (y_d * y_d);
    if beta.is_finite() { beta } else { 0.0 }
}

/// `num / den`, or 0 when `|den| <= eps |num|` or a value is not finite.
///
/// Both products have one unit, so the test has none. An absolute floor
/// has: the square of a gradient of 1e-9 lies below any floor near `eps`,
/// and with β = 0 a conjugate gradient run that close to a minimum
/// continues as steepest descent.
pub(crate) fn div(num: f64, den: f64) -> f64 {
    if !num.is_finite() || !den.is_finite() || den.abs() <= f64::EPSILON * num.abs() {
        0.0
    } else {
        num / den
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array1, array};

    #[test]
    fn polak_ribiere_matches_the_stored_difference_fold() {
        let n = 64;
        let g = Array1::from((0..n).map(|i| (i as f64 * 0.17).sin()).collect::<Vec<_>>());
        let gold = Array1::from((0..n).map(|i| (i as f64 * 0.11).cos()).collect::<Vec<_>>());
        let d = Array1::from((0..n).map(|i| (i as f64 * 0.05).sin()).collect::<Vec<_>>());
        let y = &g - &gold;
        let y_g = crate::vecops::dot(g.view(), y.view());
        assert_eq!(
            dot_diff(g.view(), g.view(), gold.view()).to_bits(),
            y_g.to_bits()
        );
        let ctx = ConjugacyContext {
            current_gradient: g.view(),
            previous_gradient: gold.view(),
            previous_direction: d.view(),
        };
        let gg_old = crate::vecops::dot(gold.view(), gold.view());
        assert_eq!(
            Conjugacy::PolakRibiere.beta(&ctx).to_bits(),
            (y_g / gg_old).to_bits()
        );
        let z = g.mapv(|v| v * 0.5);
        let z_old = gold.mapv(|v| v * 0.5);
        let zy = crate::vecops::dot(z.view(), y.view());
        let gz_old = crate::vecops::dot(gold.view(), z_old.view());
        assert_eq!(
            Conjugacy::PolakRibiere
                .beta_metric(&ctx, z.view(), z_old.view())
                .to_bits(),
            (zy / gz_old).to_bits()
        );
    }

    #[test]
    fn textbook_betas_on_orthogonal_gradients() {
        let g = array![1.0, 0.0];
        let gold = array![0.0, 1.0];
        let d = array![-1.0, 0.0];
        let ctx = ConjugacyContext {
            current_gradient: g.view(),
            previous_gradient: gold.view(),
            previous_direction: d.view(),
        };
        assert_eq!(Conjugacy::FletcherReeves.beta(&ctx), 1.0);
        assert_eq!(Conjugacy::PolakRibiere.beta(&ctx), 1.0);
        // y = [1, -1], y·d = -1, g·y = 1, β_HS = -1
        assert_eq!(Conjugacy::HestenesStiefel.beta(&ctx), -1.0);
        // β_DY = 1 / (d·y) = 1 / -1 = -1
        assert_eq!(Conjugacy::DaiYuan.beta(&ctx), -1.0);
        // d·g_old = 0, so CD and LS denominators vanish
        assert_eq!(Conjugacy::ConjugateDescent.beta(&ctx), 0.0);
        assert_eq!(Conjugacy::LiuStorey.beta(&ctx), 0.0);
        // ŷ form: y=[1,-1], ||y||^2=2, d·y=-1, d·g=-1
        // β_HZ = 1/(-1) - 2*2*(-1)/1 = -1 + 4 = 3
        assert_eq!(Conjugacy::HagerZhang.beta(&ctx), 3.0);
        // |β_PR| = |β_FR| = 1, so FR-PR returns β_PR
        assert_eq!(Conjugacy::FrPr.beta(&ctx), 1.0);
    }

    #[test]
    fn conjugate_descent_uses_minus_d_dot_g_old() {
        let g = array![2.0, 0.0];
        let gold = array![1.0, 0.0];
        let d = array![-1.0, 0.0];
        let ctx = ConjugacyContext {
            current_gradient: g.view(),
            previous_gradient: gold.view(),
            previous_direction: d.view(),
        };
        // ||g||^2 = 4, d·g_old = -1, β_CD = 4 / (-(-1)) = 4
        assert_eq!(Conjugacy::ConjugateDescent.beta(&ctx), 4.0);
        // g·y = 2, β_LS = -2 / (-1) = 2
        assert_eq!(Conjugacy::LiuStorey.beta(&ctx), 2.0);
        // β_FR = 4, β_PR = 2, |PR| < FR so FR-PR returns PR
        assert_eq!(Conjugacy::FrPr.beta(&ctx), 2.0);
        // HybridizedConj(PR, FR, max) is 4, not the Gilbert-Nocedal clamp.
        assert_eq!(
            Conjugacy::hybrid(Conjugacy::PolakRibiere, Conjugacy::FletcherReeves, true).beta(&ctx),
            4.0
        );
        // y=[1,0], ||y||^2=1, d·y=-1, d·g=-2
        // β_HZ = 2/(-1) - 2*1*(-2)/1 = -2 + 4 = 2
        assert_eq!(Conjugacy::HagerZhang.beta(&ctx), 2.0);
    }

    #[test]
    fn hybrid_pr_fr_take_max_is_max_of_the_two_betas() {
        let g = array![1.0, 0.0];
        let gold = array![0.0, 1.0];
        let d = array![-1.0, 0.0];
        let ctx = ConjugacyContext {
            current_gradient: g.view(),
            previous_gradient: gold.view(),
            previous_direction: d.view(),
        };
        let beta_pr = Conjugacy::PolakRibiere.beta(&ctx);
        let beta_fr = Conjugacy::FletcherReeves.beta(&ctx);
        let hybrid = Conjugacy::Hybrid {
            a: Box::new(Conjugacy::PolakRibiere),
            b: Box::new(Conjugacy::FletcherReeves),
            take_max: true,
        };
        assert_eq!(hybrid.beta(&ctx), beta_pr.max(beta_fr));
        assert_eq!(hybrid.beta(&ctx), 1.0);
        // Hybrid is max/min of the two formulas, not Gilbert-Nocedal FR-PR.
        let nested = Conjugacy::hybrid(
            Conjugacy::hybrid(Conjugacy::PolakRibiere, Conjugacy::FletcherReeves, true),
            Conjugacy::HestenesStiefel,
            false,
        );
        assert_eq!(nested.beta(&ctx), beta_pr.max(beta_fr).min(-1.0));
    }

    #[test]
    fn fr_pr_clamps_below_minus_fr_hybrid_does_not() {
        let g = array![1.0, 0.0];
        let gold = array![3.0, 1.0];
        let d = array![-3.0, -1.0];
        let ctx = ConjugacyContext {
            current_gradient: g.view(),
            previous_gradient: gold.view(),
            previous_direction: d.view(),
        };
        // ||g||^2 = 1, ||g_old||^2 = 10, g·y = -2
        // β_FR = 0.1, β_PR = -0.2; Gilbert-Nocedal 5.48 returns -β_FR
        assert_eq!(Conjugacy::FletcherReeves.beta(&ctx), 0.1);
        assert_eq!(Conjugacy::PolakRibiere.beta(&ctx), -0.2);
        assert_eq!(Conjugacy::PolakRibierePlus.beta(&ctx), 0.0);
        assert_eq!(Conjugacy::FrPr.beta(&ctx), -0.1);
        let take_max = Conjugacy::hybrid(Conjugacy::PolakRibiere, Conjugacy::FletcherReeves, true);
        let take_min = Conjugacy::hybrid(Conjugacy::PolakRibiere, Conjugacy::FletcherReeves, false);
        assert_eq!(take_max.beta(&ctx), 0.1);
        assert_eq!(take_min.beta(&ctx), -0.2);
        assert_ne!(take_max.beta(&ctx), Conjugacy::FrPr.beta(&ctx));
        assert_ne!(take_min.beta(&ctx), Conjugacy::FrPr.beta(&ctx));
    }

    #[test]
    fn liu_storey_is_the_gpr_optim_scg_inl_beta() {
        // SCG.inl: mu = p·r on the pre-step residual; after accept,
        // beta = (r_old - r).dot(r) / mu. That is Liu-Storey
        // -g·(g-g_old)/(d·g_old). Restart (d = -g_old) equals PR.
        let g = array![2.0, 0.0];
        let gold = array![1.0, 0.0];
        let d = -&gold;
        let ctx = ConjugacyContext {
            current_gradient: g.view(),
            previous_gradient: gold.view(),
            previous_direction: d.view(),
        };
        assert_eq!(
            Conjugacy::LiuStorey.beta(&ctx),
            Conjugacy::PolakRibiere.beta(&ctx)
        );
        assert_eq!(Conjugacy::LiuStorey.beta(&ctx), 2.0);

        let g2 = array![2.0, 1.0];
        let gold2 = array![1.0, 0.0];
        let d2 = array![-0.5, 1.0];
        let ctx2 = ConjugacyContext {
            current_gradient: g2.view(),
            previous_gradient: gold2.view(),
            previous_direction: d2.view(),
        };
        assert_eq!(Conjugacy::LiuStorey.beta(&ctx2), 6.0);
        assert_ne!(
            Conjugacy::LiuStorey.beta(&ctx2),
            Conjugacy::PolakRibiere.beta(&ctx2)
        );
    }

    #[test]
    fn njws_5_52_uses_current_gradient_norm() {
        let g = array![10.0, 0.0];
        let gold = array![0.5, 0.0];
        let d = array![-0.5, 0.0];
        let ctx = ConjugacyContext {
            current_gradient: g.view(),
            previous_gradient: gold.view(),
            previous_direction: d.view(),
        };
        // |g·g_old| / ||g||^2 = 5 / 100 = 0.05 < 0.1
        // The ||g_old||^2 form is 5 / 0.25 = 20, which is not 5.52.
        assert!(!Restart::njws().should_restart(&ctx));
        assert!(Restart::Njws { threshold: 0.04 }.should_restart(&ctx));

        let g2 = array![1.0, 0.0];
        let gold2 = array![0.2, 0.0];
        let ctx2 = ConjugacyContext {
            current_gradient: g2.view(),
            previous_gradient: gold2.view(),
            previous_direction: d.view(),
        };
        // |g·g_old| / ||g||^2 = 0.2 / 1 = 0.2 >= 0.1
        assert!(Restart::njws().should_restart(&ctx2));
        assert!(!Restart::Never.should_restart(&ctx2));
    }

    #[test]
    fn preconditioned_polak_ribiere_dots_z_with_the_gradient_change() {
        let g = array![1.0, 1.0];
        let gold = array![1.0, 0.0];
        let z = array![4.0, 0.5];
        let z_old = array![0.25, 2.0];
        let d = array![-1.0, 0.0];
        let ctx = ConjugacyContext {
            current_gradient: g.view(),
            previous_gradient: gold.view(),
            previous_direction: d.view(),
        };
        // y = (0, 1), z · y = 0.5, g_old · z_old = 0.25, β = 2.
        assert!(
            (Conjugacy::PolakRibiere.beta_metric(&ctx, z.view(), z_old.view()) - 2.0).abs() < 1e-12
        );
    }

    #[test]
    fn the_metric_beta_is_the_euclidean_beta_when_p_is_the_identity() {
        let g = array![1.0, -2.0, 0.5];
        let gold = array![0.25, 0.5, -1.0];
        let d = array![-0.5, 0.1, 0.2];
        let ctx = ConjugacyContext {
            current_gradient: g.view(),
            previous_gradient: gold.view(),
            previous_direction: d.view(),
        };
        for method in [
            Conjugacy::FletcherReeves,
            Conjugacy::PolakRibiere,
            Conjugacy::PolakRibierePlus,
            Conjugacy::HestenesStiefel,
            Conjugacy::DaiYuan,
            Conjugacy::ConjugateDescent,
            Conjugacy::HagerZhang,
            Conjugacy::LiuStorey,
            Conjugacy::FrPr,
        ] {
            let plain = method.beta(&ctx);
            let metric = method.beta_metric(&ctx, g.view(), gold.view());
            assert_eq!(plain, metric, "{method:?}");
        }
        assert_eq!(
            Restart::njws().should_restart_metric(g.view(), g.view(), gold.view(), gold.view()),
            Restart::njws().should_restart(&ctx)
        );
    }

    /// SciPy drops a negative Polak-Ribiere coefficient.
    #[test]
    fn polak_ribiere_plus_restarts_when_the_coefficient_is_negative() {
        let g = array![1.0, 0.0];
        let gold = array![2.0, 0.0];
        let d = array![-1.0, 0.0];
        let ctx = ConjugacyContext {
            current_gradient: g.view(),
            previous_gradient: gold.view(),
            previous_direction: d.view(),
        };
        assert!((Conjugacy::PolakRibiere.beta(&ctx) + 0.25).abs() < 1e-12);
        assert_eq!(Conjugacy::PolakRibierePlus.beta(&ctx), 0.0);
    }

    /// eOn restarts when `|g·g_old|` reaches half of `||g_old||^2`.
    /// NJWS with ν = 0.1 does not, because that test divides by `||g||^2`.
    #[test]
    fn powell_restart_matches_the_eon_threshold() {
        let g = array![1.0, 0.0];
        let gold = array![0.5, 0.0];
        let d = array![-1.0, 0.0];
        let ctx = ConjugacyContext {
            current_gradient: g.view(),
            previous_gradient: gold.view(),
            previous_direction: d.view(),
        };
        // |g·g_old| = 0.5, ||g_old||^2 = 0.25, ratio against the old norm is 2.
        // Against ||g||^2 = 1 the NJWS ratio is 0.5, above 0.1.
        assert!(Restart::powell().should_restart(&ctx));
        assert!(Restart::njws().should_restart(&ctx));
        let g = array![0.2, 0.0];
        let ctx = ConjugacyContext {
            current_gradient: g.view(),
            previous_gradient: gold.view(),
            previous_direction: d.view(),
        };
        // |g·g_old| = 0.1, half of 0.25 is 0.125, so Powell does not restart.
        // NJWS ratio is 0.1 / 0.04 = 2.5, so it does.
        assert!(!Restart::powell().should_restart(&ctx));
        assert!(Restart::njws().should_restart(&ctx));
    }
}
