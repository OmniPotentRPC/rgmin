//! Hyperboloid model of \(H^{n-1}\). manopt `hyperbolicfactory`.
//!
//! A point is a length-`n` vector (`n >= 2`) on the upper sheet
//! \(\{ x : \langle x,x\rangle_L = -1,\ x_0 > 0 \}\) of the Minkowski form
//! \(\langle u,v\rangle_L = -u_0 v_0 + \sum_{i\ge 1} u_i v_i\).
//! Packed as time-like \(x_0\) then the space-like tail.
//! This is not the unit sphere and not a 3N cluster packing: a molecule
//! lives on [`super::RigidQuotient`].
//!
//! The metric is the Minkowski form restricted to the tangent space.
//! Projection \(v + \langle x,v\rangle_L / q\, x\), \(q = -\langle x,x\rangle_L\) (`q = 1` on the unit sheet).
//! Retraction is the exponential map
//! \(\cosh\|v\|_L\, x + \sinh(\|v\|_L)/\|v\|_L\, v\).
//! Below the cliff, the sheet map puts the point on the hypot graph.
//! The graph keeps the spatial tail and sets time to `hypot(1, ||s||)`.
//! Past the cliff, a point inside the sheet guard stays bit for bit
//! unchanged.
//! The guard keeps a strictly timelike point when `|q - 1| / time^2` is at
//! most `8 n \varepsilon`, including a one-ulp gap.
//! On the collapsed graph and outside that guard, time moves up one ulp
//! when its squares fit.
//! A component whose own square overflows still uses the hypot graph when
//! that graph is strictly timelike.
//! The origin is returned when the rebuilt graph time's square overflows.
//! The origin is returned when a collapsed vector's component squares do
//! not fit.
//! A finite step whose exponential image is not finite returns the origin.
//! The sheet map returns the origin for an infinite spatial coordinate and
//! no NaN.
//! An infinite spatial step from the origin returns the origin when the
//! image time is not finite.
//! Every other same-length infinite tangent stays NaN.
//! An infinite base coordinate with an infinite tangent returns NaN.
//! A point whose squares fit keeps its spatial tail unless the spatial
//! norm's next square overflows, and then the tail moves down by the
//! smallest scale step that lowers the norm.
//! A zero step on `[1e10, 1.3407807929942596e154]` returns
//! `[1.3407807929942596e154, 1.3407807929942594e154]`.
//! One downward ulp of scale can leave a seven-component norm unchanged.
//! The smallest later step that lowers the norm passes the guard.
//! A spacelike input is lifted onto the sheet.
//! A lower-sheet input below the cliff is time-reflected.
//! Past the cliff, a finite negative time whose square fits moves to
//! `next_up` of the spatial norm when that candidate has a finite square
//! and passes the sheet guard. The spatial tail stays put.
//! The size of that negative gap does not change the landing time.
//! At s = 2^26 on a length-2 axis, the one-ulp candidate passes the guard,
//! so every finite negative time whose square fits lands on
//! `[next_up(s), s]`.
//! Positive gaps of 1 through 8 ulps on that axis are kept unchanged.
//! `retract([67108864.0000000447034836, 67108864], 0)` returns its input.
//! On that axis, nudging of positive gaps starts at 9 ulps.
//! A positive gap of 9 ulps lands on `[next_up(s), s]`.
//! A shared norm at that radius uses the same `8 n \varepsilon` bound.
//! A length-3 tail keeps positive gaps of 1 through 12 ulps.
//! A positive gap of 13 ulps lands on `next_up` of the norm, and a finite
//! negative time on that tail lands there too.
//! The tangent length cancels the two largest squares, and the public norm
//! uses that length.
//! A NaN in a same-length base point or tangent stays NaN.
//! A length mismatch is checked first.
//! Transport is projection at the arrival point.
//! Ambient reductions go through [`crate::vecops`] (dlpk / rayon under
//! `par`).

use ndarray::{Array1, ArrayView1, s};

use crate::vecops;

use super::Manifold;

/// Hyperboloid \(H^{n-1}\) in the ambient Lorentz metric.
#[derive(Clone, Copy, Debug, Default)]
pub struct Hyperbolic;

/// Minkowski / Lorentz inner product on the ambient packing.
///
/// Computes `-x_0 y_0 + sum_{i>=1} x_i y_i` directly rather than adding
/// `+x_0 y_0` into an ambient dot product and subtracting `2 x_0 y_0`,
/// avoiding exponent doubling near the light cone and compensating the
/// time-like product with an FMA error-free transformation.
pub fn minkowski(x: ArrayView1<f64>, y: ArrayView1<f64>) -> f64 {
    let n = x.len().min(y.len());
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return -(x[0] * y[0]);
    }
    let w = x[0] * y[0];
    let err = x[0].mul_add(y[0], -w);
    if n == 2 {
        return x[1].mul_add(y[1], -w) - err;
    }
    let space = vecops::dot(x.slice(s![1..n]), y.slice(s![1..n]));
    (space - w) - err
}

/// Time-like component and space-like tail of a packed point.
pub fn unpack(x: &Array1<f64>) -> (f64, Array1<f64>) {
    if x.is_empty() {
        return (0.0, Array1::zeros(0));
    }
    (x[0], x.slice(s![1..]).to_owned())
}

/// Pack a time-like scalar in front of a space-like vector.
pub fn pack(time: f64, space: ArrayView1<f64>) -> Array1<f64> {
    let mut y = Array1::zeros(space.len() + 1);
    y[0] = time;
    y.slice_mut(s![1..]).assign(&space);
    y
}

/// `||x||_2` scaled by its largest absolute entry.
///
/// [`vecops::nrm2`] squares first, so a tail near `1e200` overflows
/// even though the norm itself is finite. Dividing by the max keeps
/// every square at most 1.
fn spatial_norm(space: ArrayView1<f64>) -> f64 {
    let mut max = 0.0_f64;
    for component in space.iter().copied() {
        max = max.max(component.abs());
    }
    if max == 0.0 {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for component in space.iter().copied() {
        let scaled = component / max;
        sum = scaled.mul_add(scaled, sum);
    }
    max * sum.sqrt()
}

/// Previous radial map: scale by `1/sqrt(-<y, y>_L)` onto the upper sheet.
///
/// A vector that is not safely timelike returns the origin. A NaN
/// comparison does not take that branch, so a NaN coordinate is scaled to
/// NaN rather than rewritten as a finite sheet point. An all-NaN result
/// uses one canonical payload. [`onto_sheet`] sends an infinite spatial
/// coordinate here only when some coordinate is NaN.
fn onto_sheet_radial(y: Array1<f64>) -> Array1<f64> {
    if y.len() < 2 {
        return y;
    }
    let q = -minkowski(y.view(), y.view());
    // `NaN <= 1e-16` is false, so a NaN scale does not return the origin.
    if q <= 1e-16 {
        return sheet_origin(y.len());
    }
    let mut z = y;
    let scale = 1.0 / q.sqrt();
    z.mapv_inplace(|c| c * scale);
    if z[0] < 0.0 {
        z.mapv_inplace(|c| -c);
    }
    canonical_nan_vector(z)
}

/// Origin `(1, 0, ..., 0)` of length `n`.
fn sheet_origin(n: usize) -> Array1<f64> {
    let mut origin = Array1::zeros(n);
    if n > 0 {
        origin[0] = 1.0;
    }
    origin
}

fn all_finite(y: &Array1<f64>) -> bool {
    y.iter().all(|component| component.is_finite())
}

/// One payload for every all-NaN vector, so a second retract matches bits.
fn canonical_nan_vector(y: Array1<f64>) -> Array1<f64> {
    if y.len() >= 2 && y.iter().all(|component| component.is_nan()) {
        Array1::from_elem(y.len(), f64::NAN)
    } else {
        y
    }
}

fn is_sheet_origin(y: &Array1<f64>) -> bool {
    !y.is_empty() && y[0] == 1.0 && y.iter().skip(1).all(|component| *component == 0.0)
}

/// Positive square root of `<v, v>_L`, or 0 when that product is not positive.
///
/// The two largest absolute entries are removed first. Opposite signs use
/// `(|a| - |b|)(|a| + |b|)`, so equal entries cancel before a smaller
/// square is added. Dividing by the max first drops that remainder:
/// `1 + (r / max)^2` rounds back to 1 when `|r|` is about `max * 1e-8`
/// or smaller. A positive finite [`minkowski`] product that stays within
/// half of this length keeps `sqrt(raw)`, so a representable step is
/// unchanged. A non-positive finite product is the swallowed-remainder
/// case and uses the cancelled length.
fn tangent_minkowski_length(v: ArrayView1<f64>) -> f64 {
    let raw = minkowski(v, v);
    let accurate = accurate_positive_length(v);
    if raw.is_finite() && raw > 0.0 {
        let naive = raw.sqrt();
        let scale = naive.max(accurate);
        if scale.is_finite() && (naive - accurate).abs() <= scale * 0.5 {
            return naive;
        }
    }
    accurate
}

fn square_sign(index: usize) -> f64 {
    if index == 0 { -1.0 } else { 1.0 }
}

/// `sqrt(max(<v, v>_L, 0))` after the leading pair has cancelled.
fn accurate_positive_length(v: ArrayView1<f64>) -> f64 {
    let n = v.len();
    if n < 2 {
        return 0.0;
    }
    if v.iter().any(|component| component.is_nan()) {
        return f64::NAN;
    }
    let mut i0 = 0usize;
    let mut m0 = v[0].abs();
    let mut i1 = 1usize;
    let mut m1 = v[1].abs();
    if m1 > m0 {
        i0 = 1;
        i1 = 0;
        m0 = m1;
        m1 = v[0].abs();
    }
    for index in 2..n {
        let magnitude = v[index].abs();
        if magnitude > m0 {
            i1 = i0;
            m1 = m0;
            i0 = index;
            m0 = magnitude;
        } else if magnitude > m1 {
            i1 = index;
            m1 = magnitude;
        }
    }
    if m0 == 0.0 {
        return 0.0;
    }
    // A non-finite entry is not a zero step. `+inf` length stays infinite;
    // an indeterminate product (NaN) stays NaN.
    if !m0.is_finite() {
        let raw = minkowski(v, v);
        if raw.is_nan() {
            return f64::NAN;
        }
        return raw.max(0.0).sqrt();
    }
    let u1 = m1 / m0;
    let u1_sq = u1 * u1;
    let u1_err = u1.mul_add(u1, -u1_sq);
    let s0 = square_sign(i0);
    let opposite = square_sign(i1) != s0;
    // `1 - u^2` or `1 + u^2`, with the product error put back.
    let pair = if opposite {
        s0 * ((1.0 - u1_sq) - u1_err)
    } else {
        s0 * ((1.0 + u1_sq) + u1_err)
    };
    // Equal leading entries cancel. The remainder is an unscaled sum of
    // squares: scaling that 1 by `1e154` lands in the subnormals and
    // `max * sqrt(scaled)` is no longer 1.
    if pair == 0.0 {
        return cancelled_remainder_length(v, i0, i1);
    }
    let mut q = pair;
    let mut finite_tail = 0.0_f64;
    let mut overflow_pos = 0.0_f64;
    for index in 0..n {
        if index == i0 || index == i1 {
            continue;
        }
        let magnitude = v[index].abs();
        if magnitude == 0.0 {
            continue;
        }
        let scaled = magnitude / m0;
        let scaled_sq = scaled * scaled;
        let sign = square_sign(index);
        if scaled_sq == 0.0 {
            let square = magnitude * magnitude;
            if square.is_finite() {
                finite_tail += sign * square;
            } else if sign > 0.0 {
                overflow_pos = rgsafemath_core::hypot_certified(overflow_pos, magnitude);
            } else {
                return 0.0;
            }
        } else {
            q += sign * scaled_sq;
        }
    }
    positive_length_from_parts(m0, q, finite_tail, overflow_pos)
}

fn cancelled_remainder_length(v: ArrayView1<f64>, skip_a: usize, skip_b: usize) -> f64 {
    // `pair == 0` cancels opposite signs, so one skipped index is time.
    // The remainder is spatial.
    let mut space: Vec<f64> = Vec::new();
    for (index, component) in v.iter().copied().enumerate() {
        if index == skip_a || index == skip_b || index == 0 || component == 0.0 {
            continue;
        }
        space.push(component.abs());
    }
    if space.len() == 1 {
        return space[0];
    }
    if space.is_empty() {
        return 0.0;
    }
    let mut reduced = Vec::with_capacity(space.len() + 1);
    reduced.push(0.0);
    reduced.extend(space);
    accurate_positive_length(ArrayView1::from(&reduced))
}

fn positive_length_from_parts(max_abs: f64, q: f64, finite_tail: f64, overflow_pos: f64) -> f64 {
    if q.is_nan() {
        return f64::NAN;
    }
    if !q.is_finite() {
        return if q.is_sign_positive() {
            f64::INFINITY
        } else {
            0.0
        };
    }
    if q > 0.0 {
        let main = max_abs * q.sqrt();
        if !main.is_finite() {
            return f64::INFINITY;
        }
        if finite_tail == 0.0 && overflow_pos == 0.0 {
            return main;
        }
        let main_sq = main * main;
        if !main_sq.is_finite() {
            return main;
        }
        let mut product = main_sq + finite_tail;
        if overflow_pos > 0.0 {
            let extra = overflow_pos * overflow_pos;
            if !extra.is_finite() {
                return f64::INFINITY;
            }
            product += extra;
        }
        return if product > 0.0 { product.sqrt() } else { 0.0 };
    }
    if q < 0.0 {
        return 0.0;
    }
    if overflow_pos > 0.0 {
        let base = if finite_tail > 0.0 {
            finite_tail.sqrt()
        } else {
            0.0
        };
        return rgsafemath_core::hypot_certified(base, overflow_pos);
    }
    if finite_tail > 0.0 {
        finite_tail.sqrt()
    } else {
        0.0
    }
}

/// Finite `q = -<y, y>_L` when time is strictly above the spatial norm.
///
/// Equal time and space fail. The value may be slightly negative: one ulp
/// of `time^2` is already larger than 1 past rapidity about 18.7, so a
/// real sheet split can land just on the spacelike side of the product.
fn sheet_ahead_product(y: &Array1<f64>) -> Option<f64> {
    if y.len() < 2 {
        return None;
    }
    let spatial = spatial_norm(y.slice(s![1..]));
    // `Greater` is strict. Equal bits and NaN both fail.
    let ahead = matches!(
        y[0].partial_cmp(&spatial),
        Some(std::cmp::Ordering::Greater)
    );
    if !ahead {
        return None;
    }
    let q = -minkowski(y.view(), y.view());
    if q.is_finite() { Some(q) } else { None }
}

/// Time is strictly above the spatial norm, and `|q - 1| / time^2` is
/// at most `8 n eps`.
///
/// A one-ulp gap has product `2 * time * ulp(time)`, which is strictly
/// timelike. The same bound accepts that gap on one axis and on a
/// shared norm.
/// A negative time never passes.
fn passes_sheet_guard(y: &Array1<f64>) -> bool {
    let Some(q) = sheet_ahead_product(y) else {
        return false;
    };
    let time_sq = y[0] * y[0];
    if !time_sq.is_finite() {
        return false;
    }
    let bound = 8.0 * (y.len() as f64) * f64::EPSILON * time_sq;
    (q - 1.0).abs() <= bound
}

fn component_squares_fit(y: &Array1<f64>) -> bool {
    y.iter()
        .all(|component| (component * component).is_finite())
        && minkowski(y.view(), y.view()).is_finite()
}

fn with_time(y: &Array1<f64>, time: f64) -> Array1<f64> {
    let mut z = y.clone();
    z[0] = time;
    z
}

/// One upward ulp of the spatial norm. The spatial tail stays put.
///
/// Time starts at the norm, so `next_up` is already strictly above the
/// tail. A second step would see the same tail and the same comparison.
/// The square of that time has to fit, and the point has to pass the
/// sheet guard. A wider gap only grows the residual.
fn nudge_time_up(y: &Array1<f64>, spatial: f64) -> Option<Array1<f64>> {
    let next = spatial.next_up();
    // A non-finite next has a non-finite square, so this test covers it.
    if !(next * next).is_finite() {
        return None;
    }
    let candidate = with_time(y, next);
    if passes_sheet_guard(&candidate) {
        Some(candidate)
    } else {
        None
    }
}

/// Downward scale steps until the spatial norm drops.
///
/// Used when raising time would overflow the square.
/// One step is a relative drop of `2^-53`.
/// The norm rounds `n` ratios, `n` fused squares, a square root, and
/// the final multiply, a few `n` ulps at this magnitude.
/// `4 n` steps cover a tail of length `n`.
/// A binade edge can hide the first ulp.
/// A step that does not lower the norm is skipped.
/// The first strictly timelike candidate is returned when it passes the
/// guard, and the walk stops with `None` when it misses.
/// The residual grows as the tail shrinks, so a later ulp is not a
/// better sheet point.
fn nudge_space_down(y: &Array1<f64>, time: f64) -> Option<Array1<f64>> {
    if !(time.is_finite() && (time * time).is_finite() && time > 0.0) {
        return None;
    }
    let mut scale = 1.0_f64;
    let mut previous = spatial_norm(y.slice(s![1..]));
    let steps = 4 * y.len().saturating_sub(1).max(1);
    for _ in 0..steps {
        let next = scale.next_down();
        if !(next.is_finite() && next > 0.0) {
            return None;
        }
        let mut candidate = y.clone();
        candidate[0] = time;
        for component in candidate.iter_mut().skip(1) {
            *component *= next;
        }
        if !component_squares_fit(&candidate) {
            return None;
        }
        let spatial = spatial_norm(candidate.slice(s![1..]));
        if spatial >= previous {
            scale = next;
            continue;
        }
        if time > spatial {
            return passes_sheet_guard(&candidate).then_some(candidate);
        }
        previous = spatial;
        scale = next;
    }
    None
}

/// Sheet point with this spatial tail.
///
/// Below the collapse of `hypot(1, ||s||)`, time is that hypot and the
/// tail is unchanged. Past the collapse, a strictly timelike point inside
/// the relative guard is unchanged. Any other finite point with squares
/// that fit is nudged until it is strictly timelike. An equal pair on the
/// cone is that nudge, or the hypot graph when the graph has not
/// collapsed.
fn project_finite(y: Array1<f64>) -> Array1<f64> {
    let n = y.len();
    let spatial = spatial_norm(y.slice(s![1..]));
    if !spatial.is_finite() {
        return sheet_origin(n);
    }
    let graph_time = rgsafemath_core::hypot_certified(1.0, spatial);
    if !(graph_time.is_finite() && (graph_time * graph_time).is_finite()) {
        return sheet_origin(n);
    }
    // Not collapsed: the graph is strictly timelike. Off-sheet input keeps
    // the spatial tail, a spacelike input is lifted, and a lower sheet is
    // time-reflected because this time is positive.
    if graph_time > spatial {
        return with_time(&y, graph_time);
    }
    if component_squares_fit(&y) && y[0] > spatial && passes_sheet_guard(&y) {
        return y;
    }
    if !component_squares_fit(&y) {
        return sheet_origin(n);
    }
    if let Some(nudged) = nudge_time_up(&y, spatial) {
        return nudged;
    }
    if let Some(nudged) = nudge_space_down(&y, graph_time) {
        return nudged;
    }
    sheet_origin(n)
}

/// Sheet point with the spatial tail, when that rebuilt point is kept.
///
/// A non-finite coordinate uses [`onto_sheet_radial`], except that an
/// infinite spatial coordinate with no NaN returns the origin before any
/// product. A finite vector uses [`project_finite`].
fn onto_sheet(y: Array1<f64>) -> Array1<f64> {
    if y.len() < 2 {
        return y;
    }
    if !all_finite(&y) {
        let any_nan = y.iter().any(|component| component.is_nan());
        let spatial_inf = y.iter().skip(1).any(|component| component.is_infinite());
        if spatial_inf && !any_nan {
            return sheet_origin(y.len());
        }
        return canonical_nan_vector(onto_sheet_radial(y));
    }
    project_finite(y)
}

impl Manifold for Hyperbolic {
    fn required_dim(&self, n: usize) -> Result<(), usize> {
        if n >= 2 { Ok(()) } else { Err(2) }
    }

    fn project(&self, x: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
        if x.len() != v.len() || x.is_empty() {
            return v.clone();
        }
        let s = minkowski(x.view(), v.view());
        // Level set `<x,x>_L = -q`. `v + s x` is orthogonal only for `q = 1`.
        // Past the cliff `q` is `Theta(eps * time^2)` (exactly 2 at 2^26).
        let q = -minkowski(x.view(), x.view());
        let coeff = if q.is_finite() && q != 0.0 { s / q } else { s };
        let mut out = v.clone();
        vecops::axpy(coeff, x.view(), &mut out);
        out
    }

    /// Exponential retraction, then the sheet projection.
    ///
    /// A finite base and a finite tangent return the origin when the
    /// exponential image is not finite, including when cosh and sinh of
    /// the length still fit. The length cancels the two largest squares
    /// before the remaining squares are added. A finite product that
    /// agrees with that length keeps its square root. A non-positive
    /// finite product uses that cancelled length, so it is not a zero
    /// step: `[1e150, -1e150, 0.5]` has length 0.5. A non-finite tangent
    /// whose product is NaN returns NaN. A NaN coordinate in a same-length
    /// base point or tangent stays NaN. A length mismatch is checked
    /// first.
    /// An infinite spatial step from the origin returns the origin when
    /// the image time is not finite.
    fn retract(&self, x: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
        if x.len() != v.len() || x.len() < 2 {
            return x.clone();
        }
        if x.iter().any(|component| component.is_nan())
            || v.iter().any(|component| component.is_nan())
        {
            return Array1::from_elem(x.len(), f64::NAN);
        }
        let v_finite = all_finite(v);
        let nrm = if v_finite {
            tangent_minkowski_length(v.view())
        } else {
            let raw = minkowski(v.view(), v.view());
            if raw.is_nan() {
                return Array1::from_elem(x.len(), f64::NAN);
            }
            raw.max(0.0).sqrt()
        };
        if nrm <= 1e-16 {
            return onto_sheet(x.clone());
        }
        let (sinh_nrm, chord) = rgsafemath_core::sinhcosh_certified(nrm);
        let inputs_finite = all_finite(x) && v_finite;
        if inputs_finite && (!chord.is_finite() || !sinh_nrm.is_finite()) {
            return sheet_origin(x.len());
        }
        let mut y = x * chord;
        vecops::axpy(sinh_nrm / nrm, v.view(), &mut y);
        // Finite cosh and sinh can still overflow the linear combination.
        if inputs_finite && !all_finite(&y) {
            return sheet_origin(x.len());
        }
        let image = onto_sheet(y);
        // An infinite step from the origin makes `0 * inf` in the linear
        // combination, so the image time is not finite. A finite strictly
        // timelike image has a finite `acosh` and is kept.
        if is_sheet_origin(x)
            && !is_sheet_origin(&image)
            && !rgsafemath_core::acosh_certified(image[0]).is_finite()
        {
            return sheet_origin(x.len());
        }
        canonical_nan_vector(image)
    }

    fn transport(&self, _x_from: &Array1<f64>, x_to: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
        self.project(x_to, v)
    }

    /// The Minkowski form, positive definite on the tangent space, in which
    /// [`Self::egrad2rgrad`] is the Riemannian gradient.
    fn inner(&self, _x: &Array1<f64>, u: &Array1<f64>, v: &Array1<f64>) -> f64 {
        minkowski(u.view(), v.view())
    }

    /// Cancelled Minkowski length. The default `sqrt(max(inner, 0))` is 0
    /// when the raw product drops a small square or overflows to NaN.
    /// `[1e200, 1e200, 1]` has length 1 and `[1e150, -1e150, 0.5]` has
    /// length 0.5. A positive finite product within half of this length
    /// still keeps `sqrt(raw)`.
    fn norm(&self, x: &Array1<f64>, v: &Array1<f64>) -> f64 {
        if v.len() >= 2 {
            tangent_minkowski_length(v.view())
        } else {
            self.inner(x, v, v).max(0.0).sqrt()
        }
    }

    fn egrad2rgrad(&self, x: &Array1<f64>, egrad: &Array1<f64>) -> Array1<f64> {
        if egrad.is_empty() {
            return egrad.clone();
        }
        let mut identified = egrad.clone();
        identified[0] = -identified[0];
        self.project(x, &identified)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn on_sheet(x: &Array1<f64>) -> bool {
        x.len() >= 2 && x[0] > 0.0 && (minkowski(x.view(), x.view()) + 1.0).abs() < 1e-12
    }

    #[test]
    fn retract_stays_on_the_hyperboloid() {
        let x = pack(2.0_f64.sqrt(), array![1.0, 0.0].view());
        let v = Hyperbolic.project(&x, &array![0.1, 0.3, -0.2]);
        let y = Hyperbolic.retract(&x, &v);
        assert!(on_sheet(&y), "left the hyperboloid {y:?}");
        assert_eq!(y.len(), 3);
    }

    #[test]
    fn project_is_minkowski_orthogonal() {
        let x = pack((1.0_f64 + 0.25 + 0.25).sqrt(), array![0.5, 0.5].view());
        let x = onto_sheet(x);
        let v = array![0.4, -0.2, 0.7];
        let t = Hyperbolic.project(&x, &v);
        assert!(minkowski(x.view(), t.view()).abs() < 1e-14);
    }

    #[test]
    fn pack_unpack_roundtrip() {
        let space = array![0.3, -0.4, 0.5];
        let x = pack(2.0, space.view());
        let (t, tail) = unpack(&x);
        assert!((t - 2.0).abs() < 1e-15);
        assert_eq!(tail, space);
        assert_eq!(x.len(), 4);
    }

    #[test]
    fn transport_is_tangent_at_arrival() {
        let x = onto_sheet(array![2.0, 1.0, 1.0]);
        let y = Hyperbolic.retract(&x, &Hyperbolic.project(&x, &array![0.2, 0.0, -0.1]));
        let w = Hyperbolic.transport(&x, &y, &array![0.3, 0.1, -0.4]);
        assert!(minkowski(y.view(), w.view()).abs() < 1e-12);
        assert!(on_sheet(&y));
    }

    #[test]
    fn egrad2rgrad_is_minkowski_not_euclidean() {
        let x = onto_sheet(array![2.0, 1.0, 1.0]);
        let egrad = array![0.5, 0.1, -0.2];
        let r = Hyperbolic.egrad2rgrad(&x, &egrad);
        let mut identified = egrad.clone();
        identified[0] = -identified[0];
        let want = Hyperbolic.project(&x, &identified);
        assert!((&r - &want).mapv(f64::abs).sum() < 1e-14);
        assert!(minkowski(x.view(), r.view()).abs() < 1e-14);
        let naive = Hyperbolic.project(&x, &egrad);
        assert!(vecops::nrm2((&r - &naive).view()) > 1e-8);
    }

    #[test]
    fn inner_is_the_minkowski_metric_of_the_gradient() {
        let x = onto_sheet(array![2.0, 1.0, 1.0]);
        let u = Hyperbolic.project(&x, &array![0.4, -0.2, 0.7]);
        let t = Hyperbolic.project(&x, &array![0.1, 0.3, -0.5]);
        let want = minkowski(u.view(), t.view());
        assert!((Hyperbolic.inner(&x, &u, &t) - want).abs() < 1e-15);
        assert!((Hyperbolic.inner(&x, &u, &t) - vecops::dot(u.view(), t.view())).abs() > 1e-3);
        // The metric product of the Riemannian gradient with a tangent
        // vector is the differential of the value along it.
        let egrad = array![0.5, 0.1, -0.2];
        let rgrad = Hyperbolic.egrad2rgrad(&x, &egrad);
        let slope = Hyperbolic.inner(&x, &rgrad, &t);
        let euclid = vecops::dot(egrad.view(), t.view());
        assert!((slope - euclid).abs() < 1e-14, "{slope} want {euclid}");
        // Positive definite on the tangent space, though the form is not.
        assert!(Hyperbolic.norm(&x, &t) > 0.0);
        assert!(minkowski(x.view(), x.view()) < 0.0);
    }

    #[test]
    fn geometry_is_not_the_sphere() {
        use crate::manifold::Sphere;
        let x = onto_sheet(array![1.5, 0.8, 0.6]);
        let v = Hyperbolic.project(&x, &array![0.2, -0.1, 0.3]);
        let yh = Hyperbolic.retract(&x, &v);
        let ys = Sphere.retract(&x, &v);
        let gap = vecops::nrm2((&yh - &ys).view());
        assert!(gap > 1e-6, "hyperboloid collapsed onto the sphere");
        assert!(on_sheet(&yh));
        let sphere_n = vecops::nrm2(ys.view());
        assert!((sphere_n - 1.0).abs() < 1e-12);
    }

    #[test]
    fn a_3n_cluster_is_not_reinterpreted() {
        // Six numbers can sit on H^5. They are not a two-atom cluster.
        let mut x = Array1::from_elem(6, 0.2);
        x[0] = (1.0_f64 + 5.0 * 0.04).sqrt();
        let v = Hyperbolic.project(&x, &Array1::from_elem(6, 0.05));
        let y = Hyperbolic.retract(&x, &v);
        assert_eq!(y.len(), 6);
        assert!(on_sheet(&y));
        assert!(Hyperbolic.required_dim(6).is_ok());
        assert!(Hyperbolic.required_dim(1).is_err());
        assert!(Hyperbolic.required_dim(2).is_ok());
    }

    #[test]
    fn minkowski_far_on_sheet_preserves_sheet_norm() {
        let rho = 12.0_f64;
        let space = rho.sinh();
        let raw = array![rho.cosh(), space];
        let q_raw = minkowski(raw.view(), raw.view());
        // Exact value for the rounded f64 pair `(x0, x1)`: -(x0 - x1)(x0 + x1).
        let exact_raw = -(raw[0] - raw[1]) * (raw[0] + raw[1]);
        assert!(
            (q_raw - exact_raw).abs() < 1e-12,
            "far hyperboloid minkowski(x, x) = {q_raw}, want {exact_raw}"
        );
        // Rounding of cosh and sinh leaves this pair off the sheet.
        // A zero tangent step rebuilds x0 = hypot(1, |x_s|) and keeps
        // the spatial tail. At this radius that time is sqrt(1 + x_s^2).
        let x = Hyperbolic.retract(&raw, &array![0.0, 0.0]);
        assert_eq!(x.len(), 2);
        assert_eq!(x[1], space);
        assert_eq!(x[0], (1.0 + space * space).sqrt());
        let q = minkowski(x.view(), x.view());
        let exact_for_pair = -(x[0] - x[1]) * (x[0] + x[1]);
        assert!(
            (q - exact_for_pair).abs() < 1e-12,
            "far hyperboloid minkowski(x, x) = {q}, want {exact_for_pair}"
        );
        let abs = (q + 1.0).abs();
        assert!(
            abs < 1e-6,
            "far hyperboloid minkowski(x, x) = {q}, left sheet"
        );
    }

    #[test]
    fn far_radii_keep_a_relative_sheet_residual() {
        // Absolute `|q + 1| < 1e-6` is the radius-12 check above. At 18.7
        // one ulp of `x0^2` is larger than 1, so the product is compared
        // with `x0^2`. Both stay strictly timelike and within 1 of the
        // sheet, so the rebuilt tail is kept.
        for rho in [12.0_f64, 18.7] {
            let space = rho.sinh();
            let raw = array![rho.cosh(), space];
            let y = Hyperbolic.retract(&raw, &array![0.0, 0.0]);
            assert!(
                y.iter().all(|component| component.is_finite()),
                "rho {rho} produced a non-finite point {y:?}"
            );
            assert!(y[0] > 0.0, "rho {rho} time {}", y[0]);
            assert_eq!(y.len(), 2);
            assert_eq!(y[1], space, "rho {rho} dropped the spatial tail");
            assert_eq!(y[0], 1.0_f64.hypot(space), "rho {rho} time");
            let q = minkowski(y.view(), y.view());
            let rel = (q + 1.0).abs() / (y[0] * y[0]).max(1.0);
            assert!(
                rel <= 8.0 * f64::EPSILON,
                "rho {rho} minkowski {q} relative residual {rel}"
            );
        }
    }

    #[test]
    fn nonfinite_sheet_inputs_keep_the_radial_fallback() {
        // A NaN comparison skips the origin branch, so the old scale
        // multiplies through and every coordinate becomes NaN.
        let expect_nan = |y: Array1<f64>| {
            assert_eq!(
                bits(&y),
                bits(&Array1::from_elem(y.len(), f64::NAN)),
                "expected canonical NaN, got {y:?}"
            );
        };
        expect_nan(onto_sheet(array![f64::NAN, 1.0]));
        expect_nan(onto_sheet(array![1.0, f64::NAN]));
        expect_nan(onto_sheet(array![f64::NAN, f64::NAN]));
        expect_nan(onto_sheet(array![f64::INFINITY, 1.0]));
        expect_nan(onto_sheet(array![f64::NEG_INFINITY, 1.0]));
        expect_nan(onto_sheet(array![1.0, 2.0, f64::NAN]));
        expect_nan(onto_sheet(array![f64::INFINITY, f64::NAN]));
        expect_nan(onto_sheet(array![f64::NAN, f64::INFINITY]));
        expect_nan(Hyperbolic.retract(&array![f64::NAN, 1.0], &array![0.0, 0.0]));
        // An infinite spatial tail is not safely timelike. The old map
        // returns the origin, including when another coordinate is finite.
        assert_eq!(onto_sheet(array![1.0, f64::INFINITY]), array![1.0, 0.0]);
        assert_eq!(onto_sheet(array![1.0, f64::NEG_INFINITY]), array![1.0, 0.0]);
        assert_eq!(
            onto_sheet(array![4.0, f64::INFINITY, -3.0]),
            array![1.0, 0.0, 0.0]
        );
        assert_eq!(
            Hyperbolic.retract(&array![1.0, f64::INFINITY], &array![0.0, 0.0]),
            array![1.0, 0.0]
        );
    }

    #[test]
    fn sheet_square_overflow_returns_the_origin() {
        // `hypot(1, 1e200)` is finite, but its square is not. The product
        // cannot be formed, so the origin is returned directly.
        assert_eq!(onto_sheet(array![0.0, 1.0e200]), array![1.0, 0.0]);
        assert_eq!(
            onto_sheet(array![0.0, -1.0e200, 3.0]),
            array![1.0, 0.0, 0.0]
        );
    }

    fn zero_retract(x: &Array1<f64>) -> Array1<f64> {
        Hyperbolic.retract(x, &Array1::zeros(x.len()))
    }

    fn bits(y: &Array1<f64>) -> Vec<u64> {
        y.iter().map(|component| component.to_bits()).collect()
    }

    fn assert_stable_on_sheet(y: &Array1<f64>) {
        assert!(
            y.iter().all(|component| component.is_finite()),
            "non-finite {y:?}"
        );
        assert!(y[0] > 0.0, "time {}", y[0]);
        assert!(passes_sheet_guard(y), "off sheet {y:?}");
        let again = zero_retract(y);
        assert_eq!(bits(&again), bits(y), "moved {y:?} -> {again:?}");
    }

    #[test]
    fn overflowing_coordinate_square_returns_the_origin() {
        let cases = [
            array![1.0e200, 1.0e8],
            array![-1.0e200, 1.0e8],
            array![1.0e200, 1.0e10],
            array![1.0e200, 1.0e20],
            array![1.0e160, 1.0e8],
            array![1.0e200, 1.0e153],
            array![2.0_f64.powi(512), 2.0_f64.powi(40)],
        ];
        for x in cases {
            let y = zero_retract(&x);
            let origin = sheet_origin(x.len());
            assert_eq!(bits(&y), bits(&origin), "{x:?} -> {y:?}");
            assert_eq!(bits(&zero_retract(&y)), bits(&origin));
            assert_eq!(bits(&onto_sheet(x)), bits(&origin));
        }
        let triple = array![1.0e180, 1.0e10, -3.0];
        let y = zero_retract(&triple);
        assert_eq!(y, array![1.0, 0.0, 0.0]);
        assert_eq!(zero_retract(&y), y);
        let wide = array![1.0e200, 1.0e10, -3.0];
        let y = zero_retract(&wide);
        assert_eq!(y, array![1.0, 0.0, 0.0]);
        assert_eq!(zero_retract(&y), y);
    }

    #[test]
    fn balanced_radius_18_82_is_bit_stable() {
        let rho = 18.82_f64;
        let share = rho.sinh() / 3.0_f64.sqrt();
        let y = zero_retract(&array![rho.cosh(), share, share, share]);
        assert_stable_on_sheet(&y);
    }

    #[test]
    fn large_finite_steps_return_the_origin() {
        let origin = array![1.0, 0.0];
        for rho in [710.0_f64, 710.5, 800.0, 1.0e300] {
            let y = Hyperbolic.retract(&origin, &array![0.0, rho]);
            assert_eq!(y, origin, "rho {rho} -> {y:?}");
            assert_eq!(zero_retract(&y), origin);
        }
        let y = Hyperbolic.retract(&array![1.0, 0.0, 0.0], &array![0.0, 0.0, 1.0e300]);
        assert_eq!(y, array![1.0, 0.0, 0.0]);
    }

    fn assert_origin(y: &Array1<f64>) {
        assert_eq!(bits(y), bits(&sheet_origin(y.len())), "{y:?}");
    }

    fn assert_canonical_nan(y: &Array1<f64>) {
        assert_eq!(
            bits(y),
            bits(&Array1::from_elem(y.len(), f64::NAN)),
            "{y:?}"
        );
    }

    #[test]
    fn nan_tangent_stays_nan() {
        let y = Hyperbolic.retract(&array![1.0, 0.0], &array![f64::NAN, 0.0]);
        assert_canonical_nan(&y);
        assert_canonical_nan(&zero_retract(&y));
        let y = Hyperbolic.retract(&array![f64::NAN, 1.0], &array![0.0, 1.0]);
        assert_canonical_nan(&y);
        assert_canonical_nan(&Hyperbolic.retract(&y, &array![0.0, 0.0]));
        // Length is checked before a NaN coordinate is read.
        let y = Hyperbolic.retract(&array![1.0, 0.0], &array![f64::NAN]);
        assert_eq!(y, array![1.0, 0.0]);
    }

    #[test]
    fn finite_image_overflow_returns_the_origin() {
        let rho12 = 12.0_f64;
        let raw12 = array![rho12.cosh(), rho12.sinh()];
        let v_raw = array![rho12.sinh() * 700.0, rho12.cosh() * 700.0];
        assert_origin(&Hyperbolic.retract(&raw12, &v_raw));
        let sheet12 = zero_retract(&raw12);
        assert_origin(&Hyperbolic.retract(&sheet12, &v_raw));

        let rho1 = 1.0_f64;
        let x1 = array![rho1.cosh(), rho1.sinh()];
        let v710 = array![rho1.sinh() * 710.0, rho1.cosh() * 710.0];
        assert_origin(&Hyperbolic.retract(&x1, &v710));
        assert_origin(&Hyperbolic.retract(&array![f64::MAX, 0.0], &array![0.0, 1.0]));
        assert_origin(&Hyperbolic.retract(&array![f64::MAX, 1.0], &array![0.0, 1.0]));
        assert_origin(&Hyperbolic.retract(&array![1.0e20, 0.0], &array![0.0, 670.0]));
        assert_origin(&Hyperbolic.retract(&array![1.0e20, 0.0, 0.0], &array![0.0, 670.0, 0.0]));
        let root3 = 3.0_f64.sqrt();
        assert_origin(
            &Hyperbolic.retract(&array![2.0, root3], &array![root3 * 710.0, 2.0 * 710.0]),
        );
        assert_origin(
            &Hyperbolic.retract(&array![2.0, root3], &array![-root3 * 710.0, -2.0 * 710.0]),
        );

        // Finite cosh, from the repaired radius-12 point. Length 698 and
        // 710.5 already land on the origin. Length 700 overflows the image.
        let geodesic = |length: f64| {
            let axis = Hyperbolic.project(&sheet12, &array![0.0, 1.0]);
            let scale = length / minkowski(axis.view(), axis.view()).sqrt();
            &axis * scale
        };
        for length in [698.0_f64, 700.0, 710.5] {
            let y = Hyperbolic.retract(&sheet12, &geodesic(length));
            assert_origin(&y);
        }
        for rho in [690.0_f64, 698.0, 700.0, 710.0, 710.5] {
            assert_origin(&Hyperbolic.retract(&sheet12, &array![0.0, rho]));
        }
    }

    #[test]
    fn scaled_tangent_length_rejects_spacelike_overflow() {
        let rho = 1.0_f64;
        let x = array![rho.cosh(), rho.sinh()];
        let stayed = zero_retract(&x);
        assert_origin(&Hyperbolic.retract(&x, &array![rho.sinh() * 1.0e160, rho.cosh() * 1.0e160]));
        let a = 1.0e200_f64;
        let next = a.next_up();
        assert_origin(&Hyperbolic.retract(&x, &array![-a, next]));
        assert_origin(&Hyperbolic.retract(&x, &array![0.0, a]));
        // Reduced square 0.75. The scaled length does not fit in cosh.
        for (v0, v1) in [(1.0e200, 2.0e200), (1.0e155, 2.0e155)] {
            let v = array![v0, v1];
            let max_abs = v1;
            let scaled = &v / max_abs;
            let acc = minkowski(scaled.view(), scaled.view());
            assert!((acc - 0.75).abs() < 1e-12, "{acc}");
            assert_origin(&Hyperbolic.retract(&x, &v));
        }
        let x3 = array![rho.cosh(), rho.sinh(), 0.0];
        assert_origin(&Hyperbolic.retract(&x3, &array![1.0e200, 2.0e200, 0.0]));
        // Equal components are a true null tangent.
        assert_eq!(bits(&Hyperbolic.retract(&x, &array![a, a])), bits(&stayed));
        assert_eq!(bits(&Hyperbolic.retract(&x, &array![-a, a])), bits(&stayed));
        // A timelike pair whose squares overflow stays a zero step.
        assert_eq!(
            bits(&Hyperbolic.retract(&x, &array![a, 1.0])),
            bits(&stayed)
        );
        assert_canonical_nan(&Hyperbolic.retract(&x, &array![f64::INFINITY, 0.0]));
        assert_canonical_nan(&Hyperbolic.retract(&x, &array![0.0, f64::INFINITY]));
        assert_canonical_nan(&Hyperbolic.retract(&x, &array![f64::INFINITY, f64::INFINITY]));
        let again = Hyperbolic.retract(&x, &array![f64::INFINITY, f64::INFINITY]);
        assert_canonical_nan(&zero_retract(&again));
    }

    #[test]
    fn infinite_spatial_tail_returns_the_origin() {
        let infs = [f64::INFINITY, f64::NEG_INFINITY];
        for time in [1.0e160, 1.0e180, 1.0e300] {
            for inf in infs {
                assert_origin(&zero_retract(&array![time, inf]));
                assert_origin(&zero_retract(&array![time, inf, -3.0]));
            }
        }
        for time in [1.0e200, -1.0e200] {
            for inf in infs {
                assert_origin(&zero_retract(&array![time, inf]));
                assert_origin(&zero_retract(&array![time, inf, -3.0]));
            }
        }
        for time in infs {
            for space in infs {
                assert_origin(&zero_retract(&array![time, space]));
                assert_origin(&zero_retract(&array![time, space, -3.0]));
            }
        }
        assert_origin(&zero_retract(&array![1.0, f64::INFINITY]));
        assert_origin(&zero_retract(&array![1.0, f64::NEG_INFINITY]));
        assert_canonical_nan(&zero_retract(&array![f64::INFINITY, 1.0]));
        assert_canonical_nan(&zero_retract(&array![f64::NEG_INFINITY, 1.0]));
        assert_origin(
            &Hyperbolic.retract(&array![f64::INFINITY, f64::INFINITY], &array![0.0, 0.0]),
        );
        assert_origin(
            &Hyperbolic.retract(&array![f64::INFINITY, f64::NEG_INFINITY], &array![0.0, 0.0]),
        );
        assert_origin(
            &Hyperbolic.retract(&array![f64::NEG_INFINITY, f64::INFINITY], &array![0.0, 0.0]),
        );
    }

    #[test]
    fn canonical_nan_retract_is_bit_identical() {
        let y = Hyperbolic.retract(&array![f64::INFINITY, 0.0, 0.0], &array![0.0, 1000.0, 0.0]);
        assert_canonical_nan(&y);
        assert_canonical_nan(&zero_retract(&y));
        assert_eq!(bits(&zero_retract(&y)), bits(&y));
    }

    #[test]
    fn hypot_guard_keeps_a_finite_square_that_does_not_fit() {
        // The square of 1e200 does not fit. The hypot graph does, so the
        // radial map is not used and the origin is not returned.
        let y = zero_retract(&array![1.0e200, 0.5]);
        assert_eq!(y[0], 1.0_f64.hypot(0.5));
        assert_eq!(y[1], 0.5);
        assert_stable_on_sheet(&y);
    }

    #[test]
    fn cancelling_tangent_keeps_the_remainder() {
        let rho = 1.0_f64;
        let x = array![rho.cosh(), rho.sinh()];
        let x3 = array![rho.cosh(), rho.sinh(), 0.0];
        assert_eq!(x3[2], 0.0);
        let stayed = zero_retract(&x);
        let stayed3 = zero_retract(&x3);

        // Exact product +1. The length-1 image is finite and its squares
        // do not pass the sheet rule, so the step is the origin rather
        // than the base left behind by a false zero length.
        let unit = array![1.0e200, 1.0e200, 1.0];
        assert_eq!(tangent_minkowski_length(unit.view()), 1.0);
        let y = Hyperbolic.retract(&x3, &unit);
        assert_origin(&y);
        assert_ne!(bits(&y), bits(&stayed3));
        let five = array![1.0e200, 1.0e200, 5.0];
        assert_eq!(tangent_minkowski_length(five.view()), 5.0);
        assert_origin(&Hyperbolic.retract(&x3, &five));
        // Squares of the 1e154 image still fit, so the step is a timelike
        // point rather than the base a false zero length would leave.
        let borderline = array![1.0e154, 1.0e154, 1.0];
        assert_eq!(tangent_minkowski_length(borderline.view()), 1.0);
        let nudged = Hyperbolic.retract(&x3, &borderline);
        assert!(!is_sheet_origin(&nudged), "{nudged:?}");
        assert_ne!(bits(&nudged), bits(&stayed3));
        assert_stable_on_sheet(&nudged);
        for tangent in [
            array![-1.0e200, -1.0e200, 1.0],
            array![1.0e200, -1.0e200, 1.0],
            array![1.0e155, 1.0e155, 1.0],
            array![1.0e160, 1.0e160, 1.0],
            array![1.0e161, 1.0e161, 1.0],
            array![1.0e170, 1.0e170, 1.0],
            array![1.0e180, 1.0e180, 1.0],
        ] {
            assert_eq!(tangent_minkowski_length(tangent.view()), 1.0);
            let y = Hyperbolic.retract(&x3, &tangent);
            assert_origin(&y);
            assert_ne!(bits(&y), bits(&stayed3));
        }
        // A length-1 boost whose squares fit lands on the radius-2 sheet.
        // `cosh(1)^2 - sinh(1)^2` is one ulp above 1, and libm `cosh`/`sinh`
        // do not make the composed boost bit-identical to `cosh(2)` on every
        // platform. The two sheet points stay within one ulp.
        let boost = array![rho.sinh(), rho.cosh()];
        let landed = Hyperbolic.retract(&x, &boost);
        let radius2 = zero_retract(&array![2.0_f64.cosh(), 2.0_f64.sinh()]);
        for (got, want) in landed.iter().zip(radius2.iter()) {
            let gap = got.to_bits().abs_diff(want.to_bits());
            assert!(gap <= 1, "boost {got} radius-2 {want} gap {gap}");
        }
        assert_stable_on_sheet(&landed);
        assert_stable_on_sheet(&radius2);
        assert!((landed[0].acosh() - 2.0).abs() <= 2.0 * f64::EPSILON * 2.0);
        let wide = array![rho.cosh(), rho.sinh(), 0.0, 0.0];
        let v4 = array![1.0e200, 1.0e200, 1.0, 0.0];
        assert_eq!(tangent_minkowski_length(v4.view()), 1.0);
        assert_origin(&Hyperbolic.retract(&wide, &v4));

        // Squares of 1e154 fit in f64. The raw product is the rounding
        // error of that square, not +1.
        let fitted = array![1.0e154, 1.0e154, 1.0];
        let raw = minkowski(fitted.view(), fitted.view());
        assert!(raw.is_finite() && raw != 1.0, "raw {raw}");
        assert_eq!(tangent_minkowski_length(fitted.view()), 1.0);

        let tiny = array![1.0e200, 1.0e200, 1.0e-8];
        assert_eq!(tangent_minkowski_length(tiny.view()), 1.0e-8);
        assert_origin(&Hyperbolic.retract(&x3, &tiny));
        let norm4 = array![1.0e200, -1.0e200, 4.0];
        assert_eq!(tangent_minkowski_length(norm4.view()), 4.0);
        assert_origin(&Hyperbolic.retract(&x3, &norm4));

        // At max 1e200 the old scaler kept a remainder of 1e192 and sent
        // 1e193 to the origin. Both true lengths miss cosh.
        for remainder in [1.0e192, 1.0e193] {
            let tangent = array![1.0e200, 1.0e200, remainder];
            assert_eq!(tangent_minkowski_length(tangent.view()), remainder);
            assert_origin(&Hyperbolic.retract(&x3, &tangent));
        }

        // True norm 0 and a timelike overflow stay on the base.
        assert_eq!(
            tangent_minkowski_length(array![-1.0e200, 1.0e200].view()),
            0.0
        );
        assert_eq!(tangent_minkowski_length(array![1.0e200, 1.0].view()), 0.0);
        assert_eq!(
            bits(&Hyperbolic.retract(&x, &array![-1.0e200, 1.0e200])),
            bits(&stayed)
        );
        assert_eq!(
            bits(&Hyperbolic.retract(&x, &array![1.0e200, 1.0])),
            bits(&stayed)
        );
        assert_eq!(
            bits(&Hyperbolic.retract(&x, &array![1.0e200, 1.0e200])),
            bits(&stayed)
        );
    }

    fn sheet_split(rho: f64, weights: &[f64]) -> Array1<f64> {
        let scale = weights
            .iter()
            .map(|weight| weight * weight)
            .sum::<f64>()
            .sqrt();
        let mut point = Array1::zeros(weights.len() + 1);
        point[0] = rho.cosh();
        let share = rho.sinh() / scale;
        for (slot, weight) in point.iter_mut().skip(1).zip(weights) {
            *slot = share * weight;
        }
        point
    }

    fn rapidity_near(got: f64, want: f64) -> bool {
        let scale = want.abs().max(1.0);
        (got - want).abs() <= 64.0 * f64::EPSILON * scale
    }

    fn assert_idempotent_sheet(y: &Array1<f64>) {
        assert!(y.iter().all(|component| component.is_finite()), "{y:?}");
        assert!(y[0] > 0.0, "time {}", y[0]);
        assert!(passes_sheet_guard(y), "off the guard {y:?}");
        assert_eq!(bits(&zero_retract(y)), bits(y), "{y:?}");
    }

    #[test]
    fn zero_step_keeps_sheet_rapidity_on_every_axis_count() {
        let radii = [
            1.0_f64, 12.0, 18.0, 18.7, 18.72, 19.0, 19.14, 19.5, 20.0, 22.0, 25.0,
        ];
        for rho in radii {
            let mut rapidities = Vec::new();
            for axes in [1usize, 2, 3, 32] {
                let weights = vec![1.0; axes];
                let point = sheet_split(rho, &weights);
                let y = zero_retract(&point);
                assert!(!is_sheet_origin(&y), "rho {rho} axes {axes} -> {y:?}");
                let radius = y[0].acosh();
                assert!(
                    rapidity_near(radius, rho),
                    "rho {rho} axes {axes} radius {radius}"
                );
                assert_idempotent_sheet(&y);
                if axes == 1 {
                    assert_eq!(y[1], point[1], "rho {rho}");
                }
                rapidities.push(radius);
            }
            let first = rapidities[0];
            for radius in &rapidities[1..] {
                assert!(
                    rapidity_near(*radius, first),
                    "rho {rho} rapidities {rapidities:?}"
                );
            }
        }
    }

    #[test]
    fn step_from_the_origin_lands_near_its_length() {
        let radii = [18.7_f64, 18.72, 19.14, 19.5, 20.0, 22.5, 25.0, 42.0];
        for rho in radii {
            let axis = Hyperbolic.retract(&array![1.0, 0.0], &array![0.0, rho]);
            assert!(!is_sheet_origin(&axis), "axis {rho} {axis:?}");
            assert!(
                rapidity_near(axis[0].acosh(), rho),
                "axis {rho} {}",
                axis[0].acosh()
            );
            assert_idempotent_sheet(&axis);

            let share = rho / 2.0_f64.sqrt();
            let diagonal = Hyperbolic.retract(&array![1.0, 0.0, 0.0], &array![0.0, share, share]);
            assert!(!is_sheet_origin(&diagonal), "diagonal {rho} {diagonal:?}");
            assert!(
                rapidity_near(diagonal[0].acosh(), rho),
                "diagonal {rho} {}",
                diagonal[0].acosh()
            );
            assert_idempotent_sheet(&diagonal);
            assert!(
                rapidity_near(diagonal[0].acosh(), axis[0].acosh()),
                "rho {rho} axis {} diagonal {}",
                axis[0].acosh(),
                diagonal[0].acosh()
            );
        }
    }

    fn mix64(state: &mut u64) -> f64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        let mantissa = (x >> 11) & ((1_u64 << 53) - 1);
        (mantissa as f64) / ((1_u64 << 53) as f64)
    }

    #[test]
    fn random_directions_past_the_cliff_stay_off_the_origin() {
        // Fixed seed, 2000 draws per cell. The notes record this table.
        let mut state = 0x5eed_u64;
        let dims = [2_usize, 3, 4, 8, 32];
        let ranges = [(18.7_f64, 19.5_f64), (19.5, 25.0)];
        let samples = 2000_u32;
        for &dim in &dims {
            for (lo, hi) in ranges {
                let mut origins = 0_u32;
                let mut worst = 0.0_f64;
                for _ in 0..samples {
                    let rho = lo + (hi - lo) * mix64(&mut state);
                    let mut direction = vec![0.0_f64; dim - 1];
                    let mut index = 0;
                    while index < direction.len() {
                        let u1 = mix64(&mut state).max(1.0e-12);
                        let u2 = mix64(&mut state);
                        let radius = (-2.0 * u1.ln()).sqrt();
                        let angle = 2.0 * std::f64::consts::PI * u2;
                        direction[index] = radius * angle.cos();
                        index += 1;
                        if index < direction.len() {
                            direction[index] = radius * angle.sin();
                            index += 1;
                        }
                    }
                    let norm = direction
                        .iter()
                        .map(|component| component * component)
                        .sum::<f64>()
                        .sqrt();
                    assert!(norm > 0.0, "dim {dim}");
                    let mut tangent = Array1::zeros(dim);
                    for (slot, component) in tangent.iter_mut().skip(1).zip(direction) {
                        *slot = rho * component / norm;
                    }
                    let mut base = Array1::zeros(dim);
                    base[0] = 1.0;
                    let y = Hyperbolic.retract(&base, &tangent);
                    if is_sheet_origin(&y) {
                        origins += 1;
                        continue;
                    }
                    worst = worst.max((y[0].acosh() - rho).abs());
                }
                assert_eq!(origins, 0, "dim {dim} [{lo}, {hi})");
                assert!(worst <= 1.0e-6, "dim {dim} [{lo}, {hi}) worst {worst}");
            }
        }
    }

    #[test]
    fn off_sheet_input_follows_the_hypot_graph() {
        let timelike = zero_retract(&array![5.0, 1.0, 0.0]);
        assert!((timelike[0] - 2.0_f64.sqrt()).abs() <= 4.0 * f64::EPSILON);
        assert_eq!(timelike[1], 1.0);
        assert_eq!(timelike[2], 0.0);
        assert_idempotent_sheet(&timelike);

        let spacelike = zero_retract(&array![1.0, 2.0, 0.0]);
        assert!((spacelike[0] - 5.0_f64.sqrt()).abs() <= 4.0 * f64::EPSILON);
        assert_eq!(spacelike[1], 2.0);
        assert_eq!(spacelike[2], 0.0);
        assert!(!is_sheet_origin(&spacelike));
        assert_idempotent_sheet(&spacelike);

        let rho = 1.0_f64;
        let lower = zero_retract(&array![-rho.cosh(), rho.sinh(), 0.0]);
        assert!(lower[0] > 0.0);
        assert!(lower[1] > 0.0, "antipode {lower:?}");
        assert!((lower[1] - rho.sinh()).abs() <= 4.0 * f64::EPSILON * rho.sinh());
        assert!(rapidity_near(lower[0].acosh(), rho), "{}", lower[0].acosh());
        assert_idempotent_sheet(&lower);

        let cone = zero_retract(&array![1.0, 1.0, 0.0]);
        assert!((cone[0] - 2.0_f64.sqrt()).abs() <= 4.0 * f64::EPSILON);
        assert_eq!(cone[1], 1.0);
        assert_eq!(cone[2], 0.0);
        let other = zero_retract(&array![3.0, 0.0, 3.0]);
        assert!((other[0] - 10.0_f64.sqrt()).abs() <= 4.0 * f64::EPSILON);
        assert_eq!(other[1], 0.0);
        assert_eq!(other[2], 3.0);
        assert!(!is_sheet_origin(&cone));
        assert!(!is_sheet_origin(&other));
        assert_idempotent_sheet(&cone);
        assert_idempotent_sheet(&other);
    }

    #[test]
    fn collapsed_cone_is_nudged_not_sent_to_the_origin() {
        let time = (1_u64 << 26) as f64;
        let pair = zero_retract(&array![time, time]);
        assert!(!is_sheet_origin(&pair), "{pair:?}");
        assert!(pair[0] > pair[1]);
        assert_eq!(pair[1], time);
        assert_idempotent_sheet(&pair);

        let tail = zero_retract(&array![0.0, 1.0e153]);
        assert!(!is_sheet_origin(&tail), "{tail:?}");
        assert_eq!(tail[1], 1.0e153);
        assert!(tail[0] > tail[1]);
        assert_idempotent_sheet(&tail);

        // At 2^26 every finite negative time whose square fits nudges to
        // one ulp, including a 1 ulp gap. Positive gaps of 1 through 8
        // ulps stay. The positive nudge starts at 9 ulps. The printed
        // 3-ulp time is the kept example.
        let s = (1_u64 << 26) as f64;
        let next = s.next_up();
        let mut above = s;
        for gap in 1..=9 {
            above = above.next_up();
            let positive = zero_retract(&array![above, s]);
            assert_eq!(positive[1].to_bits(), s.to_bits(), "gap {gap}");
            if gap <= 8 {
                assert_eq!(positive[0].to_bits(), above.to_bits(), "positive gap {gap}");
            } else {
                assert_eq!(positive[0].to_bits(), next.to_bits(), "positive gap {gap}");
            }
            let negative = zero_retract(&array![-above, s]);
            assert_eq!(negative[0].to_bits(), next.to_bits(), "negative gap {gap}");
            assert_eq!(negative[1].to_bits(), s.to_bits(), "negative gap {gap}");
        }
        for time in [-s, -1.0, -1.0e10, -1.0e154] {
            let negative = zero_retract(&array![time, s]);
            assert_eq!(negative[0].to_bits(), next.to_bits(), "{time}");
            assert_eq!(negative[1].to_bits(), s.to_bits(), "{time}");
        }
        #[allow(clippy::excessive_precision)]
        let literal = 67108864.0000000447034836_f64;
        let three = s.next_up().next_up().next_up();
        assert_eq!(literal.to_bits(), three.to_bits());
        let kept = zero_retract(&array![literal, s]);
        assert_eq!(kept[0].to_bits(), literal.to_bits());
        assert_eq!(kept[1].to_bits(), s.to_bits());
    }

    #[test]
    fn collapsed_tail_at_the_square_limit_moves_space_down() {
        // The component squares fit. The spatial norm's next square
        // overflows, so the tail moves down one ulp. Time stays on the
        // collapsed graph, and the result passes the sheet guard.
        // `[1.0, s]` and `[1e10, s]` both take this branch.
        let space: f64 = 1.3407807929942596e154;
        assert!((space * space).is_finite());
        assert!(!(space.next_up() * space.next_up()).is_finite());
        for time in [1.0_f64, 1.0e10] {
            let y = Hyperbolic.retract(&array![time, space], &array![0.0, 0.0]);
            assert_eq!(y[0].to_bits(), space.to_bits(), "time {time}");
            assert_eq!(y[1].to_bits(), space.next_down().to_bits(), "tail {time}");
            assert!(passes_sheet_guard(&y), "guard {time} {y:?}");
        }
    }

    fn square_limit_norm() -> f64 {
        let limit = 1.3407807929942596e154_f64;
        assert!((limit * limit).is_finite());
        assert!(!(limit.next_up() * limit.next_up()).is_finite());
        limit
    }

    /// Scale `weights` onto the square-limit norm, nudging the largest
    /// entry by ulps when the first scale misses those bits.
    fn place_on_square_limit(weights: &[f64]) -> Option<Vec<f64>> {
        let limit = square_limit_norm();
        let base = spatial_norm(ArrayView1::from(weights));
        if !(base.is_finite() && base > 0.0) {
            return None;
        }
        let mut tail: Vec<f64> = weights
            .iter()
            .map(|weight| weight * (limit / base))
            .collect();
        let mut index = 0usize;
        let mut mag = 0.0_f64;
        for (i, component) in tail.iter().enumerate() {
            if component.abs() > mag {
                mag = component.abs();
                index = i;
            }
        }
        let sign = if tail[index] < 0.0 { -1.0 } else { 1.0 };
        for _ in 0..256 {
            let norm = spatial_norm(ArrayView1::from(&tail));
            if norm.to_bits() == limit.to_bits() {
                return Some(tail);
            }
            if !norm.is_finite() {
                return None;
            }
            let next = if norm < limit {
                tail[index].abs().next_up()
            } else {
                tail[index].abs().next_down()
            };
            if !next.is_finite() || next == 0.0 || next == tail[index].abs() {
                return None;
            }
            tail[index] = sign * next;
        }
        None
    }

    fn assert_square_limit_sheet(tail: &[f64]) {
        let limit = square_limit_norm();
        assert_eq!(
            spatial_norm(ArrayView1::from(tail)).to_bits(),
            limit.to_bits()
        );
        let mut point = Array1::zeros(tail.len() + 1);
        point[0] = 1.0;
        for (i, component) in tail.iter().enumerate() {
            point[i + 1] = *component;
        }
        assert!(
            component_squares_fit(&point),
            "squares do not fit, len {}",
            tail.len()
        );
        let y = zero_retract(&point);
        assert!(!is_sheet_origin(&y), "origin len {} -> {y:?}", tail.len());
        assert!(passes_sheet_guard(&y), "guard len {} {y:?}", tail.len());
        assert_eq!(
            bits(&zero_retract(&y)),
            bits(&y),
            "moved len {}",
            tail.len()
        );
    }

    #[test]
    fn seven_component_square_limit_tail_does_not_collapse() {
        // Ten ulps above 2^511, five copies of 1.5 * 2^510, and one
        // component that lands the norm on the square-limit float.
        // An equal tail cannot: c * sqrt(7) skips that float.
        // One downward ulp of scale leaves the computed norm unchanged.
        // The next ulp lowers it and passes the guard.
        let mut max = 2.0_f64.powi(511);
        for _ in 0..10 {
            max = max.next_up();
        }
        let anchor = 1.5_f64 * 2.0_f64.powi(510);
        let free = f64::from_bits(0x5fcb_b67a_e858_4c3f);
        let tail = [max, anchor, anchor, anchor, anchor, anchor, free];
        let limit = square_limit_norm();
        assert_eq!(
            spatial_norm(ArrayView1::from(&tail)).to_bits(),
            limit.to_bits()
        );
        let once: Vec<f64> = tail
            .iter()
            .map(|component| component * 1.0_f64.next_down())
            .collect();
        assert!(
            spatial_norm(ArrayView1::from(&once)) >= limit,
            "one scale ulp already lowers the norm"
        );
        let mut scale = 1.0_f64;
        let mut lowered = once;
        for _ in 0..8 {
            scale = scale.next_down();
            let trial: Vec<f64> = tail.iter().map(|component| component * scale).collect();
            if spatial_norm(ArrayView1::from(&trial)) < limit {
                lowered = trial;
                break;
            }
        }
        assert!(
            spatial_norm(ArrayView1::from(&lowered)) < limit,
            "norm never dropped"
        );
        let mut point = Array1::zeros(tail.len() + 1);
        point[0] = 1.0;
        for (i, component) in tail.iter().enumerate() {
            point[i + 1] = *component;
        }
        assert!(component_squares_fit(&point));
        let y = zero_retract(&point);
        assert!(!is_sheet_origin(&y), "{y:?}");
        assert!(passes_sheet_guard(&y), "{y:?}");
        assert_eq!(y[0].to_bits(), limit.to_bits());
        for (i, component) in lowered.iter().enumerate() {
            assert_eq!(y[i + 1].to_bits(), component.to_bits(), "component {i}");
        }
        assert_eq!(bits(&zero_retract(&y)), bits(&y));
    }

    #[test]
    fn square_limit_tails_through_length_16_stay_on_the_sheet() {
        for n in 1..=16 {
            let equal = vec![1.0_f64; n];
            let mut ramp = Vec::with_capacity(n);
            let mut tiny = Vec::with_capacity(n);
            for i in 0..n {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                ramp.push(sign * (i as f64 + 1.0));
                tiny.push(if i == 0 { 1.0 } else { 1.0e-6 });
            }
            let mut checked = 0u32;
            for weights in [equal, ramp, tiny] {
                let Some(tail) = place_on_square_limit(&weights) else {
                    continue;
                };
                let mut point = Array1::zeros(tail.len() + 1);
                point[0] = 1.0;
                for (i, component) in tail.iter().enumerate() {
                    point[i + 1] = *component;
                }
                if !component_squares_fit(&point) {
                    continue;
                }
                assert_square_limit_sheet(&tail);
                checked += 1;
            }
            assert!(checked >= 1, "no square-limit tail of length {n}");
        }
    }

    #[test]
    fn shared_norm_at_the_cliff_nudges_later_than_the_axis() {
        // Same radius as the length-2 cliff, split across two axes.
        // The guard is `8 n eps`, so length 3 keeps twelve positive ulps
        // and nudges the thirteenth. A negative time takes that same step.
        let s = (1_u64 << 26) as f64;
        let tail_a = s * 0.6;
        let tail_b = s * 0.8;
        let norm = spatial_norm(array![tail_a, tail_b].view());
        assert_eq!(norm.to_bits(), s.to_bits());
        let next = norm.next_up();
        let mut time = norm;
        for gap in 1..=13 {
            time = time.next_up();
            let y = zero_retract(&array![time, tail_a, tail_b]);
            assert_eq!(y[1].to_bits(), tail_a.to_bits(), "gap {gap}");
            assert_eq!(y[2].to_bits(), tail_b.to_bits(), "gap {gap}");
            if gap <= 12 {
                assert_eq!(y[0].to_bits(), time.to_bits(), "kept gap {gap}");
            } else {
                assert_eq!(y[0].to_bits(), next.to_bits(), "nudged gap {gap}");
            }
            assert!(passes_sheet_guard(&y), "guard gap {gap}");
        }
        let negative = zero_retract(&array![-1.0, tail_a, tail_b]);
        assert_eq!(negative[0].to_bits(), next.to_bits());
        assert_eq!(negative[1].to_bits(), tail_a.to_bits());
        assert_eq!(negative[2].to_bits(), tail_b.to_bits());
        assert!(passes_sheet_guard(&negative));
    }

    #[test]
    fn scaled_sheet_pair_past_the_cliff_is_not_the_origin() {
        for (scale, radius) in [(10.0_f64, 18.0_f64), (2.0, 18.7), (100.0, 18.7)] {
            let raw = array![scale * radius.cosh(), scale * radius.sinh()];
            let y = zero_retract(&raw);
            assert!(!is_sheet_origin(&y), "{raw:?} -> {y:?}");
            assert_eq!(y[1].signum(), raw[1].signum());
            assert_idempotent_sheet(&y);
        }
    }

    #[test]
    fn split_below_the_cliff_stays_near_its_rapidity() {
        let shapes: &[&[f64]] = &[
            &[1.0],
            &[1.0, 1.0],
            &[0.6, 0.8],
            &[1.0, 1.0, 1.0],
            &[3.0, 4.0, 12.0],
        ];
        for rho in [1.0_f64, 12.0, 18.0, 18.5, 18.7, 18.71] {
            for weights in shapes {
                let point = sheet_split(rho, weights);
                let once = zero_retract(&point);
                assert!(!is_sheet_origin(&once), "rho {rho} {weights:?} -> {once:?}");
                assert_idempotent_sheet(&once);
                for (got, want) in once.iter().skip(1).zip(point.iter().skip(1)) {
                    assert_eq!(*got, *want, "rho {rho} {weights:?}");
                }
                assert!(
                    rapidity_near(once[0].acosh(), point[0].acosh()),
                    "rho {rho} {} vs {}",
                    once[0].acosh(),
                    point[0].acosh()
                );
            }
        }
    }

    #[test]
    fn long_geodesics_and_nonfinite_inputs_keep_their_fallbacks() {
        let sheet12 = zero_retract(&array![12.0_f64.cosh(), 12.0_f64.sinh()]);
        let mut length = 680.0_f64;
        while length <= 720.0 {
            let axis = Hyperbolic.project(&sheet12, &array![0.0, 1.0]);
            let scale = length / minkowski(axis.view(), axis.view()).sqrt();
            assert_origin(&Hyperbolic.retract(&sheet12, &(&axis * scale)));
            assert_origin(&Hyperbolic.retract(&sheet12, &array![0.0, length]));
            length += 2.0;
        }
        let origin = array![1.0, 0.0];
        let mut rho = 1.0_f64;
        while rho <= 18.7 {
            let y = Hyperbolic.retract(&origin, &array![0.0, rho]);
            assert!(
                rapidity_near(y[0].acosh(), rho),
                "rho {rho} {}",
                y[0].acosh()
            );
            rho += 0.5;
        }
        assert_canonical_nan(&Hyperbolic.retract(&array![1.0, 0.0], &array![f64::NAN, 0.0]));
        assert_canonical_nan(&zero_retract(&array![f64::NAN, 1.0]));
        assert_origin(&Hyperbolic.retract(&origin, &array![0.0, f64::INFINITY]));
        assert_canonical_nan(&zero_retract(&array![f64::INFINITY, 1.0]));
    }

    #[test]
    fn cancelling_image_keeps_a_timelike_tail() {
        let rho = 1.0_f64;
        let base = array![rho.cosh(), rho.sinh(), 0.0];
        let tangent = array![1.0e14, 1.0e14, 1.0];
        assert_eq!(tangent_minkowski_length(tangent.view()), 1.0);
        assert_eq!(Hyperbolic.norm(&base, &tangent), 1.0);
        let y = Hyperbolic.retract(&base, &tangent);
        assert!(!is_sheet_origin(&y), "{y:?}");
        assert!(y[1].abs() > 1.0e10, "{y:?}");
        assert_idempotent_sheet(&y);
        let half = array![1.0e150, -1.0e150, 0.5];
        assert_eq!(tangent_minkowski_length(half.view()), 0.5);
        assert_eq!(Hyperbolic.norm(&base, &half), 0.5);
        assert!(Hyperbolic.inner(&base, &half, &half) < 0.0);
        let unit = array![1.0e200, 1.0e200, 1.0];
        assert_eq!(Hyperbolic.norm(&base, &unit), 1.0);
    }

    /// Exponential image of a step from the sheet origin, before the sheet map.
    ///
    /// `None` when the length is a zero step or the image is not finite, or
    /// when time is not strictly above the spatial norm.
    fn finite_timelike_image(v: &Array1<f64>) -> Option<(f64, f64)> {
        let nrm = tangent_minkowski_length(v.view());
        if !(nrm > 1.0e-16 && nrm.is_finite()) {
            return None;
        }
        let chord = nrm.cosh();
        let sinh_nrm = nrm.sinh();
        if !(chord.is_finite() && sinh_nrm.is_finite()) {
            return None;
        }
        let scale = sinh_nrm / nrm;
        let time = chord + scale * v[0];
        let space = scale * v[1];
        if !(time.is_finite() && space.is_finite() && time > space.abs()) {
            return None;
        }
        Some((time, space))
    }

    #[test]
    fn off_tangent_step_from_the_origin_stays_on_the_sheet() {
        let origin = array![1.0, 0.0];
        // The sheet distance of these steps is not the tangent length.
        // The f64 image matches that distance, so the sheet point is kept.
        let pairs = [
            (10.0_f64, 10.1_f64),
            (50.0, 51.0),
            (100.0, 100.5),
            (100.0, 101.0),
            (1000.0, 1000.1),
            (-100.0, 100.05),
        ];
        for (time, space) in pairs {
            let tangent = array![time, space];
            let y = Hyperbolic.retract(&origin, &tangent);
            assert!(!is_sheet_origin(&y), "{tangent:?} -> {y:?}");
            assert_idempotent_sheet(&y);
            assert!(y[1] > 0.0, "{y:?}");
            let graph = 1.0_f64.hypot(y[1]);
            let gap = (y[0] - graph).abs();
            let tolerance = 8.0 * f64::EPSILON * graph.max(1.0);
            assert!(
                graph > y[1] && gap <= tolerance,
                "{tangent:?} time {} graph {graph} gap {gap}",
                y[0]
            );
            let length = tangent_minkowski_length(tangent.view());
            assert!(
                (y[0].acosh() - length).abs() > 1.0,
                "{tangent:?} rapidity {} length {length}",
                y[0].acosh()
            );
        }
        assert_origin(&Hyperbolic.retract(&origin, &array![0.0, 800.0]));

        // Euclidean length of the tangent, from 1e-3 through 1e3.
        let magnitudes: Vec<f64> = (0..=24)
            .map(|step| 10.0_f64.powf(-3.0 + 0.25 * f64::from(step)))
            .collect();
        let mut kept = 0_u32;
        let mut overflow_origin = 0_u32;
        for &radius in &magnitudes {
            for step in 0..64 {
                let angle = f64::from(step) * std::f64::consts::PI / 32.0;
                let (space_dir, time_dir) = angle.sin_cos();
                let tangent = array![radius * time_dir, radius * space_dir];
                let Some((time, space)) = finite_timelike_image(&tangent) else {
                    continue;
                };
                let image = array![time, space];
                let graph = 1.0_f64.hypot(space.abs());
                let squares_fit = component_squares_fit(&image)
                    && graph.is_finite()
                    && (graph * graph).is_finite();
                let y = Hyperbolic.retract(&origin, &tangent);
                if !squares_fit {
                    assert!(is_sheet_origin(&y), "{tangent:?} -> {y:?}");
                    overflow_origin += 1;
                    continue;
                }
                assert!(!is_sheet_origin(&y), "{tangent:?} -> {y:?}");
                assert_idempotent_sheet(&y);
                kept += 1;
            }
        }
        // Fitting squares stay off the origin. A finite image whose square
        // overflows still returns the origin, which the overflow tests lock.
        assert!(kept >= 500, "kept {kept}");
        assert!(overflow_origin >= 1, "overflow {overflow_origin}");
    }

    #[test]
    fn origin_rule_matches_overflow_nan_and_length_mismatch() {
        let origin = array![1.0, 0.0];
        // `cosh(710)` is not finite. The inputs themselves are finite.
        assert_origin(&Hyperbolic.retract(&origin, &array![0.0, 710.0]));
        // `cosh(670)` is finite. `1e20 * cosh(670)` is not.
        assert_origin(&Hyperbolic.retract(&array![1.0e20, 0.0], &array![0.0, 670.0]));

        let kept = Hyperbolic.retract(&array![1.0e200, 0.5], &array![0.0, 0.0]);
        let graph = 1.0_f64.hypot(0.5);
        let tolerance = 4.0 * f64::EPSILON * graph.max(1.0);
        assert!((kept[0] - graph).abs() <= tolerance, "{kept:?}");
        assert_eq!(kept[1], 0.5);
        assert!(!is_sheet_origin(&kept));

        // The length check runs before a NaN coordinate is read.
        assert_eq!(Hyperbolic.retract(&origin, &array![f64::NAN]), origin);
        assert_canonical_nan(
            &Hyperbolic.retract(&array![f64::NAN, f64::INFINITY], &array![0.0, 0.0]),
        );
        // Canonical NaN: an infinite tangent at cosh(1), and an infinite
        // tangent whose base already has an infinite coordinate.
        let rho = 1.0_f64;
        let sheet = array![rho.cosh(), rho.sinh()];
        assert_canonical_nan(&Hyperbolic.retract(&sheet, &array![0.0, f64::INFINITY]));
        assert_canonical_nan(&Hyperbolic.retract(
            &array![f64::INFINITY, f64::INFINITY],
            &array![0.0, f64::INFINITY],
        ));
        assert_canonical_nan(
            &Hyperbolic.retract(&array![f64::INFINITY, 0.0], &array![0.0, f64::INFINITY]),
        );
    }

    #[test]
    fn cliff_projection_is_minkowski_orthogonal() {
        let s = (1_u64 << 26) as f64;
        let x = zero_retract(&array![s, s]);
        assert_eq!(x[1].to_bits(), s.to_bits());
        assert!(x[0] > x[1]);
        let ambient = array![0.0, 1.0];
        let t = Hyperbolic.project(&x, &ambient);
        let residual = minkowski(x.view(), t.view()).abs();
        assert!(residual < 1.0, "residual {residual} t {t:?}");
        let prod = minkowski(x.view(), ambient.view());
        let mut classical = ambient.clone();
        classical[0] += prod * x[0];
        classical[1] += prod * x[1];
        let classical_residual = minkowski(x.view(), classical.view()).abs();
        assert!(classical_residual > 1.0e6, "classical {classical_residual}");
    }

    #[test]
    fn nonfinite_norm_does_not_look_like_zero() {
        let x = array![1.0, 0.0];
        assert!(Hyperbolic.norm(&x, &array![f64::NAN, 1.0]).is_nan());
        assert!(Hyperbolic.norm(&x, &array![1.0, f64::NAN]).is_nan());
        assert_eq!(
            Hyperbolic.norm(&x, &array![0.0, f64::INFINITY]),
            f64::INFINITY
        );
        assert!(
            Hyperbolic
                .norm(&x, &array![f64::INFINITY, f64::INFINITY])
                .is_nan()
        );
    }
}
