//! Sella steppers that are not the IRC sphere: RFO, P-RFO, RAS.
//!
//! `RationalFunctionOptimization.get_s` and
//! `PartitionedRationalFunctionOptimization` from zadorlab/sella
//! `optimize/stepper.py`. `RestrictedAtomicStep` from
//! `optimize/restricted_step.py`. Trust-region \(\|s\|\le\delta\) for
//! QN is [`crate::qn_irc::qn_restricted`]. Algebra is [`crate::vecops`].

use crate::vecops::Dot2;
use ndarray::{Array1, Array2};

use crate::hvp::sym_eig_jacobi;
use crate::vecops::{axpy, dot, nrm2};

const DENOM_FLOOR: f64 = 1e-12;
const ALPHA_MAXITER: usize = 64;

/// Sella `RationalFunctionOptimization.get_s`.
///
/// Augmented matrix \(\alpha\begin{bmatrix}\alpha H & g\\ g^\top & 0\end{bmatrix}\);
/// the step is the `order`-th eigenvector, scaled by \(\alpha/V_{n}\).
///
/// Order 0 is the lowest one. Where `h` has a negative eigenvalue, that
/// eigenvector follows its mode without limit when `g` has almost no part
/// along it. A minimization takes [`rfo_restricted`] with order 0.
pub fn rfo_get_s(h: &Array2<f64>, g: &Array1<f64>, order: usize, alpha: f64) -> Array1<f64> {
    let n = g.len();
    if n == 0 || h.nrows() != n || h.ncols() != n {
        return Array1::zeros(n);
    }
    let a = alpha.max(0.0);
    let mut aug = Array2::<f64>::zeros((n + 1, n + 1));
    for i in 0..n {
        for j in 0..n {
            aug[(i, j)] = h[(i, j)] * a * a;
        }
        aug[(i, n)] = g[i] * a;
        aug[(n, i)] = g[i] * a;
    }
    // An eigenvalue is at most the largest sum of a row in magnitude, so
    // `n + 1` times the largest entry. Where that is above the largest number
    // the matrix is solved at a smaller scale, which leaves its eigenvectors
    // and the step as they are. The scale is a power of two, so no normal
    // number is rounded.
    let largest = aug.iter().fold(0.0_f64, |top, value| top.max(value.abs()));
    if largest > f64::MAX / (n + 1) as f64 {
        aug *= 1.0 / (n + 1).next_power_of_two() as f64;
    }
    let (evals, evecs) = sym_eig_jacobi(aug);
    let mut idxs: Vec<usize> = (0..=n).collect();
    idxs.sort_by(|&i, &j| {
        evals[i]
            .partial_cmp(&evals[j])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let col = idxs[order.min(n)];
    let mut denom = evecs[(n, col)];
    if denom.abs() < DENOM_FLOOR {
        denom = if denom == 0.0 {
            DENOM_FLOOR
        } else {
            denom.signum() * DENOM_FLOOR
        };
    }
    let mut s = Array1::zeros(n);
    for i in 0..n {
        s[i] = evecs[(i, col)] * a / denom;
    }
    s
}

/// A rational function optimization (RFO) model that goes to a minimum.
///
/// It is the model of [`rfo_get_s`] with order 0 on the Hessian with the size
/// `|λ|` of each of its eigenvalues. Without that the step follows a mode
/// with a negative `λ` as far as it may, however small the gradient along it
/// is. A turn of a free cluster is such a mode: its curvature has the size of
/// the force and the gradient has no part along it, so the step would leave
/// every minimum again.
pub(crate) struct Descent {
    /// Size of each eigenvalue of the Hessian.
    sizes: Array1<f64>,
    /// The eigenvectors, one in each column.
    modes: Array2<f64>,
    /// The gradient along each eigenvector.
    along: Array1<f64>,
    /// Whether the Hessian has a negative eigenvalue.
    #[cfg(feature = "highs")]
    bent_down: bool,
    /// The power of two that `sizes` and `along` are divided by.
    #[cfg(feature = "highs")]
    unit: f64,
}

impl Descent {
    pub(crate) fn new(h: &Array2<f64>, g: &Array1<f64>) -> Self {
        // The step has no unit of energy, but the squares in a norm leave the
        // range of numbers in an extreme one. A power of two rounds nothing.
        let largest = h
            .iter()
            .chain(g)
            .fold(0.0_f64, |top, value| top.max(value.abs()));
        let unit = if largest.is_normal() {
            f64::from_bits(largest.to_bits() & f64::INFINITY.to_bits())
        } else {
            1.0
        };
        let (values, modes) = sym_eig_jacobi(h / unit);
        Self {
            along: modes.t().dot2(&(g / unit)),
            #[cfg(feature = "highs")]
            unit,
            #[cfg(feature = "highs")]
            bent_down: values.iter().any(|&value| value < 0.0),
            sizes: values.mapv(f64::abs),
            modes,
        }
    }

    /// How far the lowest eigenvalue of the augmented matrix is below zero,
    /// for the scale `alpha` of [`rfo_get_s`].
    ///
    /// It is the root of `m = sum_i (a g_i)^2 / (a^2 |λ_i| + m)`. The right
    /// side falls with `m`, so there is one, and it is at most `a ||g||`.
    fn shift(&self, alpha: f64) -> f64 {
        let (mut low, mut high) = (0.0, alpha * nrm2(self.along.view()));
        let mut middle = 0.5 * high;
        // No comparison holds for a NaN, which ends the search.
        while low < middle && middle < high {
            let sum: f64 = self
                .along
                .iter()
                .zip(&self.sizes)
                .map(|(&g, &size)| {
                    let g = alpha * g;
                    g * (g / (alpha * alpha * size + middle))
                })
                .sum();
            if sum > middle {
                low = middle;
            } else {
                high = middle;
            }
            middle = low + 0.5 * (high - low);
        }
        high
    }

    pub(crate) fn step(&self, alpha: f64) -> Array1<f64> {
        let shift = self.shift(alpha);
        let along = Array1::from_shape_fn(self.along.len(), |i| {
            let g = alpha * self.along[i];
            if g == 0.0 {
                0.0
            } else {
                -alpha * (g / (alpha * alpha * self.sizes[i] + shift))
            }
        });
        self.modes.dot2(&along)
    }

    /// The Hessian whose Newton step is [`Self::step`] at scale 1. `h` is the
    /// Hessian of [`Self::new`].
    #[cfg(feature = "highs")]
    pub(crate) fn shifted_hessian(&self, h: &Array2<f64>) -> Array2<f64> {
        let mut shifted = if self.bent_down {
            (&self.modes * &self.sizes).dot2(&self.modes.t()) * self.unit
        } else {
            h.clone()
        };
        let shift = self.shift(1.0) * self.unit;
        shifted.diag_mut().mapv_inplace(|value| value + shift);
        shifted
    }
}

/// Sella TrustRegion + RFO: \(\|s\|\le\delta\). Alpha lives in \(\[0,1\]\);
/// \(\alpha=1\) is the unrestricted Banerjee step.
///
/// Order 0 goes to a minimum and takes the size of each curvature of `h`.
/// There it differs from Sella where `h` has a negative eigenvalue: Sella
/// follows that mode up to `delta` also when `g` has almost no part along it,
/// as for a turn of a free cluster.
pub fn rfo_restricted(h: &Array2<f64>, g: &Array1<f64>, order: usize, delta: f64) -> Array1<f64> {
    let n = g.len();
    if order == 0 && n > 0 && h.nrows() == n && h.ncols() == n {
        let model = Descent::new(h, g);
        return restricted(|alpha| model.step(alpha), delta);
    }
    signed_restricted(h, g, order, delta)
}

/// [`rfo_restricted`] as in Sella, with the sign of each curvature.
fn signed_restricted(h: &Array2<f64>, g: &Array1<f64>, order: usize, delta: f64) -> Array1<f64> {
    restricted(|alpha| rfo_get_s(h, g, order, alpha), delta)
}

fn restricted(step: impl Fn(f64) -> Array1<f64>, delta: f64) -> Array1<f64> {
    let s1 = step(1.0);
    let n1 = nrm2(s1.view());
    if n1 <= delta + 1e-14 {
        return s1;
    }
    let mut lo = 0.0;
    let mut hi = 1.0;
    let mut best = s1;
    for _ in 0..ALPHA_MAXITER {
        let mid = 0.5 * (lo + hi);
        let s = step(mid);
        let val = nrm2(s.view());
        best = s;
        if (val - delta).abs() <= 1e-10 {
            return best;
        }
        if val > delta {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    best
}

/// Sella `PartitionedRationalFunctionOptimization`: RFO in the
/// `order` uphill modes plus RFO in the downhill complement, then
/// a Euclidean trust clip.
///
/// The first `order` columns of `evecs` go uphill and keep the sign of their
/// curvature. The others go to a minimum, so they take the size of theirs, as
/// [`rfo_restricted`] does with order 0. Sella keeps the sign there too, and
/// then follows a second mode with a negative curvature up to `delta` also
/// when `g` has almost no part along it.
///
/// [`crate::SaddleClimb`] picks the uphill columns for a cluster.
pub fn prfo_restricted(
    evals: &Array1<f64>,
    evecs: &Array2<f64>,
    g: &Array1<f64>,
    order: usize,
    delta: f64,
) -> Array1<f64> {
    let n = g.len();
    let order = order.min(n);
    if n == 0 {
        return Array1::zeros(0);
    }
    let mut s = Array1::zeros(n);
    if order > 0 {
        let mut gmax = Array1::zeros(order);
        let mut hmax = Array2::<f64>::zeros((order, order));
        for i in 0..order {
            hmax[(i, i)] = evals[i];
            for k in 0..n {
                gmax[i] += evecs[(k, i)] * g[k];
            }
        }
        let smax = signed_restricted(&hmax, &gmax, order, delta);
        for i in 0..order {
            let mut col = Array1::zeros(n);
            for k in 0..n {
                col[k] = evecs[(k, i)];
            }
            axpy(smax[i], col.view(), &mut s);
        }
    }
    let nmin = n - order;
    if nmin > 0 {
        let mut gmin = Array1::zeros(nmin);
        let mut hmin = Array2::<f64>::zeros((nmin, nmin));
        for i in 0..nmin {
            hmin[(i, i)] = evals[order + i];
            for k in 0..n {
                gmin[i] += evecs[(k, order + i)] * g[k];
            }
        }
        let smin = rfo_restricted(&hmin, &gmin, 0, delta);
        for i in 0..nmin {
            let mut col = Array1::zeros(n);
            for k in 0..n {
                col[k] = evecs[(k, order + i)];
            }
            axpy(smin[i], col.view(), &mut s);
        }
    }
    let nrm = nrm2(s.view());
    if nrm > delta && nrm > 1e-16 {
        s.mapv_inplace(|v| v * (delta / nrm));
    }
    s
}

/// Sella `RestrictedAtomicStep`: scale so the largest per-atom
/// Euclidean displacement is \(\le\delta\). `s` is 3N Cartesian.
pub fn ras_clip(s: &Array1<f64>, delta: f64) -> Array1<f64> {
    let atoms = s.len() / 3;
    if atoms == 0 {
        let n = nrm2(s.view());
        if n <= delta || n <= 1e-16 {
            return s.clone();
        }
        return s * (delta / n);
    }
    let mut maxn = 0.0;
    for i in 0..atoms {
        let r = (s[3 * i] * s[3 * i] + s[3 * i + 1] * s[3 * i + 1] + s[3 * i + 2] * s[3 * i + 2])
            .sqrt();
        if r > maxn {
            maxn = r;
        }
    }
    if maxn <= delta || maxn <= 1e-16 {
        return s.clone();
    }
    s * (delta / maxn)
}

/// Sella `TS-BFGS` for a single pair (`hessian_update._MS_TS_BFGS`).
///
/// Uses \(|B|\) in the secant weight so a negative mode is not
/// forced positive. `B` is overwritten in place and symmetrized.
pub fn ts_bfgs_update(b: &mut Array2<f64>, s: &Array1<f64>, y: &Array1<f64>) {
    let n = s.len();
    if n == 0 || b.nrows() != n || b.ncols() != n {
        return;
    }
    if nrm2(s.view()) < 1e-8 {
        return;
    }
    let (lams, vecs) = sym_eig_jacobi(b.clone());
    let bs = b.dot2(s);
    let j = y - &bs;
    let mut vts = Array1::zeros(n);
    for i in 0..n {
        let mut acc = crate::vecops::Acc::new();
        for k in 0..n {
            acc.add_prod(vecs[(k, i)], s[k]);
        }
        vts[i] = lams[i].abs() * acc.value();
    }
    let mut absbs = Array1::zeros(n);
    for i in 0..n {
        let mut acc = crate::vecops::Acc::new();
        for k in 0..n {
            acc.add_prod(vecs[(i, k)], vts[k]);
        }
        absbs[i] = acc.value();
    }
    let sy = dot(s.view(), y.view());
    let sa = dot(s.view(), absbs.view());
    let denom = sy * sy + sa * sa;
    if denom.abs() < 1e-16 {
        return;
    }
    let mut u = Array1::zeros(n);
    for i in 0..n {
        u[i] = (sy * y[i] + sa * absbs[i]) / denom;
    }
    let js = dot(j.view(), s.view());
    for i in 0..n {
        for k in 0..n {
            b[(i, k)] += u[i] * j[k] + j[i] * u[k] - js * u[i] * u[k];
        }
    }
    for i in 0..n {
        for k in i + 1..n {
            let v = 0.5 * (b[(i, k)] + b[(k, i)]);
            b[(i, k)] = v;
            b[(k, i)] = v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn a_model_that_is_not_finite_gives_a_step_that_is_not() {
        let (hessian, gradient) = (Array2::<f64>::eye(3), array![0.5, 0.0, -0.1]);
        for bad in [f64::NAN, f64::INFINITY] {
            let full = Array2::from_elem((3, 3), bad);
            let mut one = hessian.clone();
            one[(1, 1)] = bad;
            let mut force = gradient.clone();
            force[2] = bad;
            for (h, g) in [(&one, &gradient), (&full, &gradient), (&hessian, &force)] {
                for delta in [0.1, f64::INFINITY] {
                    let step = rfo_restricted(h, g, 0, delta);
                    assert!(step.iter().any(|value| !value.is_finite()), "{step}");
                }
            }
        }
    }

    #[test]
    fn rfo_on_identity_points_downhill() {
        let h = Array2::<f64>::eye(2);
        let g = array![2.0, 0.0];
        let s = rfo_get_s(&h, &g, 0, 1.0);
        assert!(s[0] < 0.0, "s={s:?}");
        assert!(s[0].abs() > 1e-8);
    }

    /// The step has no unit of energy. In the last unit both outer eigenvalues
    /// of the augmented matrix are above the largest number.
    #[test]
    fn the_step_does_not_depend_on_the_unit_of_the_energy() {
        let h = array![[-0.5, 0.25], [0.25, 0.75]];
        let g = array![1.5, -1.5];
        for order in [0, 2] {
            let step = rfo_get_s(&h, &g, order, 1.0);
            assert!(step.iter().all(|value| value.is_finite()), "{step}");
            let short = rfo_restricted(&h, &g, order, 0.25);
            for exponent in [-900, 900, 1023] {
                let unit = 2.0_f64.powi(exponent);
                let (h, g) = (&h * unit, &g * unit);
                assert_eq!(rfo_get_s(&h, &g, order, 1.0), step, "2^{exponent}");
                assert_eq!(rfo_restricted(&h, &g, order, 0.25), short, "2^{exponent}");
            }
        }
    }

    #[test]
    fn rfo_restricted_sits_on_or_inside_delta() {
        let h = Array2::<f64>::eye(2);
        let g = array![8.0, 0.0];
        let s = rfo_restricted(&h, &g, 0, 0.25);
        let n = nrm2(s.view());
        assert!(n <= 0.25 + 1e-8, "||s||={n}");
        assert!(n > 0.1, "step vanished: {n}");
    }

    #[test]
    fn prfo_order_one_moves_along_the_soft_mode() {
        let evals = array![-1.0, 4.0];
        let evecs = Array2::<f64>::eye(2);
        let g = array![0.5, 0.4];
        let s = prfo_restricted(&evals, &evecs, &g, 1, 0.5);
        assert!(s[0].abs() > 1e-8, "no uphill component: {s:?}");
        assert!(nrm2(s.view()) <= 0.5 + 1e-8);
    }

    #[test]
    fn ts_bfgs_keeps_a_negative_mode() {
        let mut b = Array2::<f64>::zeros((2, 2));
        b[(0, 0)] = -1.0;
        b[(1, 1)] = 4.0;
        let s = array![0.0, 0.1];
        let y = array![0.0, 0.4];
        ts_bfgs_update(&mut b, &s, &y);
        let (evals, _) = crate::hvp::sym_eig_jacobi(b);
        assert!(
            evals.iter().any(|&e| e < 0.0),
            "TS-BFGS must keep the saddle mode: {evals:?}"
        );
    }

    #[test]
    fn ras_clip_scales_the_largest_atom() {
        let mut s = Array1::zeros(6);
        s[0] = 0.4;
        s[1] = 0.3;
        s[3] = 0.05;
        let c = ras_clip(&s, 0.1);
        let r0 = (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
        let r1 = (c[3] * c[3] + c[4] * c[4] + c[5] * c[5]).sqrt();
        assert!((r0 - 0.1).abs() < 1e-12, "r0={r0}");
        assert!(r1 < 0.1);
    }
}
