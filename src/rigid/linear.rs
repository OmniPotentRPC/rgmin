/// Share of the lever below which the rotation about the molecule's own
/// axis is built by itself.
///
/// The three coordinate rotations of a molecule along `(1, 1, 1)` are all
/// of the size of the lever, and only the last pivot of the factorization
/// shows that one combination of them is small. With `u` half of
/// [`f64::EPSILON`], each of the three columns brings a backward error of
/// at most `165 u` to that pivot: five reflections of `33 u`, `28 u` from
/// the rounding of the reflector and `5 u` from the update. The direction
/// that pivot leaves is good to `495 u` over the share, `6e-11` at this
/// value. A rotation about any axis is a rigid motion, so the column about
/// the axis itself has only the rounding of its own cross products, at any
/// share.
const NEARLY_LINEAR: f64 = 1.0e-3;

/// What the geometry says about the rotations about a set of axes.
enum Shape {
    /// The arms are shorter than the roundoff of the coordinates, so no
    /// rotation is a motion.
    Point,
    /// The molecule is a line, or nearly one, and its axis is in the span.
    Line(BodyAxis),
    /// Every axis in the span moves the atoms by more than
    /// [`NEARLY_LINEAR`] of the lever.
    Body,
}

/// Axis of a molecule that is linear or nearly so.
struct BodyAxis {
    /// The axis of the set this one replaces: the closest to it, so the
    /// others stay independent of it.
    slot: usize,
    axis: [f64; 3],
    /// Norm of the arms `s (x - com)`, with `s` the root of the mass.
    lever: f64,
    /// Mean of the computed arms, which rounding of `com` leaves, as a
    /// share of the lever.
    shift: [f64; 3],
    /// Largest norm that rounding alone gives the column about `axis`, as
    /// a share of the lever.
    roundoff: f64,
}

/// Axis of a set, or of its span, that lies closest to a line of atoms.
struct LongAxis {
    slot: usize,
    axis: [f64; 3],
    /// Second moment of the arms about `axis`.
    about: f64,
    /// Second moment of the arms about their centre.
    total: f64,
}

/// The moments of a line have rank one, so one product with them takes the
/// axis of the set that is closest to the line into the line.
fn long_axis(moments: &[[f64; 3]; 3], axes: &[[f64; 3]]) -> Option<LongAxis> {
    use crate::vecops::dot3;

    let image = |axis: &[f64; 3]| moments.map(|row| dot3(&row, axis));
    let along = |axis: &[f64; 3]| dot3(axis, &image(axis));
    let mut start = 0;
    for slot in 1..axes.len() {
        if along(&axes[slot]) > along(&axes[start]) {
            start = slot;
        }
    }
    let turned = image(&axes[start]);
    let mut weights = [0.0; 3];
    for (weight, axis) in weights.iter_mut().zip(axes) {
        *weight = dot3(&turned, axis);
    }
    let length = scaled_norm(&weights);
    if !(length > 0.0 && length.is_finite()) {
        return None;
    }
    let mut axis = [0.0; 3];
    let mut slot = 0;
    for (k, base) in axes.iter().enumerate() {
        if weights[k].abs() > weights[slot].abs() {
            slot = k;
        }
        for d in 0..3 {
            axis[d] += weights[k] / length * base[d];
        }
    }
    let total = moments[0][0] + moments[1][1] + moments[2][2];
    Some(LongAxis {
        slot,
        axis,
        about: total - along(&axis),
        total,
    })
}

/// Norm of the arms in the packed coordinates, the largest norm a rotation
/// about an axis of length 1 can have.
fn packed_lever(req: &RigidRequest<'_>, nat: usize, com: [f64; 3]) -> f64 {
    let (mut arms, mut scale) = (0.0, 0.0);
    for i in 0..nat {
        let s = trans_amp(req, i);
        for d in 0..3 {
            accumulate_norm(&mut arms, &mut scale, s * (cart(req, i, d) - com[d]));
        }
    }
    scale * arms.sqrt()
}

/// Whether plain sums already show that the molecule is no line.
///
/// Plain second moments of `nat` atoms are good to `nat u` of their trace.
/// The answer is yes only from twice the share of [`NEARLY_LINEAR`] on,
/// `4e-6` of the trace, where [`shape_of`] finds a body too. The largest arm
/// and the largest coordinate bound the roundoff it takes from the norms.
fn plainly_a_body(
    req: &RigidRequest<'_>,
    nat: usize,
    com: [f64; 3],
    axes: &[[f64; 3]],
    stored: f64,
) -> bool {
    let (mut arm, mut far) = (0.0_f64, 0.0_f64);
    for i in 0..nat {
        let s = com_mass(req, i).sqrt();
        for d in 0..3 {
            let x = cart(req, i, d);
            arm = arm.max((s * (x - com[d])).abs());
            far = far.max((s * x).abs());
        }
    }
    let spread = far / arm * ((3 * nat) as f64).sqrt();
    let roundoff = 0.5 * f64::EPSILON * (stored * spread + 16.0);
    if roundoff.partial_cmp(&NEARLY_LINEAR) != Some(std::cmp::Ordering::Less) {
        return false;
    }
    let mut moments = [[0.0; 3]; 3];
    for i in 0..nat {
        let s = com_mass(req, i).sqrt();
        let y = [0, 1, 2].map(|d| s * (cart(req, i, d) - com[d]) / arm);
        for a in 0..3 {
            for b in a..3 {
                moments[a][b] += y[a] * y[b];
            }
        }
    }
    for a in 1..3 {
        for b in 0..a {
            moments[a][b] = moments[b][a];
        }
    }
    long_axis(&moments, axes)
        .is_some_and(|long| long.about > 4.0 * NEARLY_LINEAR * NEARLY_LINEAR * long.total)
}

/// Orthonormal axes of the rotations a request keeps: the coordinate axes
/// it allows, and what the named axis adds to their span.
fn rotation_axes(rot: [bool; 3], named: Option<[f64; 3]>) -> ([[f64; 3]; 3], usize) {
    let mut axes = [[0.0; 3]; 3];
    let mut count = 0;
    for d in 0..3 {
        if rot[d] {
            axes[count][d] = 1.0;
            count += 1;
        }
    }
    if let Some(mut rest) = named {
        for d in 0..3 {
            if rot[d] {
                rest[d] = 0.0;
            }
        }
        let length = scaled_norm(&rest);
        // The named axis has length 1. A remainder at its rounding is an
        // axis the allowed ones already span.
        if length > f64::EPSILON {
            axes[count] = rest.map(|c| c / length);
            count += 1;
        }
    }
    (axes, count)
}

/// Whether one rotation about an axis in the span of `axes` is small.
///
/// `roundoff` bounds the column that a molecule on a line gets about its
/// own axis. Coordinates stored to `u |x|` put its atoms off the line by at
/// most `u` times the norm of `s x`. In the chart `q = sqrt(m) x` the root
/// and the quotient make that `3 u`. Everything else is relative to the
/// lever: `u` from `x - com`, `2 u` from the scaled arms, `9 u` from the
/// axis read off the second moments. The bound takes `16 u`. The error of
/// `com` moves every atom by the same vector, and `shift` takes it out.
fn shape_of(
    req: &RigidRequest<'_>,
    nat: usize,
    com: [f64; 3],
    axes: &[[f64; 3]],
) -> Shape {
    use crate::vecops::Acc;

    let stored = if req.mass_weighted_coords { 3.0 } else { 1.0 };
    if plainly_a_body(req, nat, com, axes, stored) {
        return Shape::Body;
    }
    let (mut arms, mut arms_scale) = (0.0, 0.0);
    let (mut spread, mut spread_scale) = (0.0, 0.0);
    for i in 0..nat {
        let s = com_mass(req, i).sqrt();
        for d in 0..3 {
            let x = cart(req, i, d);
            accumulate_norm(&mut arms, &mut arms_scale, s * (x - com[d]));
            accumulate_norm(&mut spread, &mut spread_scale, s * x);
        }
    }
    let lever = arms_scale * arms.sqrt();
    if lever == 0.0 {
        return Shape::Point;
    }
    let u = 0.5 * f64::EPSILON;
    // The quotient comes first, because the norm of coordinates near the
    // top of the range is no finite number.
    let roundoff = u * (stored * (spread_scale / lever) * spread.sqrt() + 16.0);
    if roundoff >= 1.0 {
        return Shape::Point;
    }

    let mut total = Acc::new();
    let mut first = [Acc::new(); 3];
    let mut second = [[Acc::new(); 3]; 3];
    for i in 0..nat {
        let s = com_mass(req, i).sqrt();
        let y = [0, 1, 2].map(|d| s * (cart(req, i, d) - com[d]) / lever);
        total.add_prod(s, s);
        for a in 0..3 {
            first[a].add_prod(s, y[a]);
            for b in a..3 {
                second[a][b].add_prod(y[a], y[b]);
            }
        }
    }
    let total = total.value();
    let shift = first.map(|sum| sum.value() / total);
    let mut moments = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in a..3 {
            moments[a][b] = second[a][b].value() - total * shift[a] * shift[b];
            moments[b][a] = moments[a][b];
        }
    }
    let Some(long) = long_axis(&moments, axes) else {
        return Shape::Body;
    };
    if long.about > (NEARLY_LINEAR * NEARLY_LINEAR * long.total).max(roundoff * roundoff) {
        return Shape::Body;
    }
    Shape::Line(BodyAxis {
        slot: long.slot,
        axis: long.axis,
        lever,
        shift,
        roundoff,
    })
}

impl RigidWorkspace {
    /// Append the rotation about the molecule's own axis when it is more
    /// than rounding. Its own norm divides it: the rows of a pinned atom are
    /// then compared with the motion and not with the lever, and the
    /// factorization has no small pivot to decide.
    fn push_line_rotation(
        &mut self,
        req: &RigidRequest<'_>,
        nat: usize,
        com: [f64; 3],
        line: &BodyAxis,
        m: usize,
    ) -> usize {
        let n = self.n;
        let (mut own, mut own_scale) = (0.0, 0.0);
        for i in 0..nat {
            let s = com_mass(req, i).sqrt();
            let amplitude = trans_amp(req, i);
            let z = [0, 1, 2].map(|d| (cart(req, i, d) - com[d]) / line.lever - line.shift[d]);
            for d in 0..3 {
                let (a, b) = ((d + 1) % 3, (d + 2) % 3);
                // Two nearly parallel vectors: the products cancel, so they
                // are kept unrounded until the difference.
                let mut cross = crate::vecops::Acc::new();
                cross.add_prod(z[a], line.axis[b]);
                cross.sub_prod(z[b], line.axis[a]);
                let cross = cross.value();
                accumulate_norm(&mut own, &mut own_scale, s * cross);
                self.cand[m * n + 3 * i + d] = amplitude * cross;
            }
        }
        let own = own_scale * own.sqrt();
        if own.partial_cmp(&line.roundoff) != Some(std::cmp::Ordering::Greater) {
            return m;
        }
        let column = &mut self.cand[m * n..(m + 1) * n];
        let length = scaled_norm(column);
        normalize_candidate(column, length);
        m + 1
    }
}
