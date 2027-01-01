//! Shared geometry of the bonded metrics.
//!
//! A [`Lattice`] has up to three periodic axes. [`pairs_in_range`] returns
//! every pair below a cutoff with the lattice shift of its second atom, so an
//! atom that reaches two images of one neighbour has two bonds. [`bend`] and
//! [`torsion_end`] are the derivatives of an angle and of one end of a
//! torsion, in the form the reduced Hessian `k (∂q/∂x)(∂q/∂x)^T` needs. Both
//! stay bounded where atoms lie on one line.
//!
//! The cell list is linkcell's and the nearest image is minimage's. Both pick
//! a vector kernel for the host, so only their integer shifts are taken. Every
//! vector and every distance is computed here from additions, products,
//! quotients and square roots, which round the same way on every host.

use linkcell::{Cell, cell_for_pbc, pairs_within};
use minimage::PartialCell;

use crate::error::{Error, Result};

/// A search reaches this much further than the cutoff. The pairs are measured
/// again here and held to the cutoff itself, so the list does not depend on
/// the last bit of the search.
const SEARCH_MARGIN: f64 = 1.0 + 1.0e-9;
/// Atoms closer than this, Å, are one site and form no bond.
const COINCIDENT: f64 = 1.0e-8;
/// Sine of the angle between two legs below which their plane is undefined.
const COLLINEAR: f64 = 1.0e-8;
/// Share of the squared width of a cell below which the square of a vector
/// needs no search for a nearer image. Half of the width is the limit, a
/// quarter of its square, and the rest leaves the ties to the search.
const CLEARLY_NEAR: f64 = 0.24;
/// Neighbours of an atom, on average, up to which two atoms count as nearest
/// neighbours. Close packing has 12, and a body-centred crystal has 14 in two
/// shells of nearly the same radius.
const CROWD: usize = 16;
/// Growth of the radius in the search for the nearest neighbours.
const GROWTH: f64 = 1.6;
/// Atoms whose nearest neighbours give the first radius of that search.
const SAMPLE: usize = 16;
/// Sine of 10 degrees.
const SIN_10: f64 = 0.173_648_177_666_930_35;
/// Sine of 20 degrees.
const SIN_20: f64 = 0.342_020_143_325_668_7;

pub(crate) fn require_atoms(positions_len: usize) -> Result<usize> {
    if !positions_len.is_multiple_of(3) || positions_len == 0 {
        return Err(Error::Precon {
            what: "positions length is not a positive multiple of 3",
        });
    }
    Ok(positions_len / 3)
}

pub(crate) fn pos_of(positions: &[f64], atom: usize) -> [f64; 3] {
    [
        positions[3 * atom],
        positions[3 * atom + 1],
        positions[3 * atom + 2],
    ]
}

pub(crate) fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

pub(crate) fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(crate) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn refused(err: linkcell::Error) -> Error {
    use linkcell::Error as Search;
    Error::Precon {
        what: match err {
            Search::TooManyCells | Search::TooManyImages => {
                "the cell is too thin for the pair cutoff"
            }
            Search::NonFinite => "a coordinate is not finite",
            Search::Overflow | Search::DistanceOverflow => {
                "a coordinate lies too many cells away from the origin"
            }
            _ => "the lattice vectors do not span a cell",
        },
    }
}

/// Up to three lattice vectors. An axis without one is open.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Lattice {
    /// Lattice vectors in rows. An open axis holds a unit vector normal to
    /// every periodic one.
    cell: Cell,
    periodic: [bool; 3],
    nearest: PartialCell,
    /// A vector with a smaller square has no nearer image, because every
    /// lattice vector is more than twice as long. Infinite without a periodic
    /// axis.
    clear: f64,
}

impl Lattice {
    /// Lattice vectors in rows, Å. A zero row leaves its axis open.
    pub(crate) fn new(rows: [[f64; 3]; 3]) -> Result<Self> {
        let periodic = rows.map(|row| row != [0.0; 3]);
        let cell = cell_for_pbc(rows, [0.0; 3], periodic).map_err(refused)?;
        let nearest = PartialCell::from_ase(cell.h(), periodic)
            .map_err(|_| refused(linkcell::Error::BadBox))?;
        let widths = cell.widths().into_iter().zip(periodic);
        let width = widths.filter(|(_, periodic)| *periodic);
        let width = width.fold(f64::INFINITY, |least, (w, _)| least.min(w));
        Ok(Self {
            cell,
            periodic,
            nearest,
            clear: CLEARLY_NEAR * width * width,
        })
    }

    /// Box edges along x, y and z, Å. A length that is not finite and positive
    /// leaves its axis open.
    pub(crate) fn orthorhombic(lengths: Option<[f64; 3]>) -> Result<Self> {
        let mut rows = [[0.0; 3]; 3];
        for (axis, length) in lengths.into_iter().flatten().enumerate() {
            if length.is_finite() && length > 0.0 {
                rows[axis][axis] = length;
            }
        }
        Self::new(rows)
    }

    /// The lattice of a parameter set that takes either form.
    pub(crate) fn of(cell: Option<[[f64; 3]; 3]>, lengths: Option<[f64; 3]>) -> Result<Self> {
        match (cell, lengths) {
            (Some(_), Some(_)) => Err(Error::Precon {
                what: "set the lattice vectors or the box lengths, not both",
            }),
            (Some(rows), None) => Self::new(rows),
            (None, lengths) => Self::orthorhombic(lengths),
        }
    }

    /// Extent of the periodic cell along x, y and z, Å. Zero along a direction
    /// that no lattice vector reaches.
    pub(crate) fn extents(&self) -> [f64; 3] {
        let h = self.cell.h();
        let mut extent = [0.0; 3];
        for axis in 0..3 {
            if self.periodic[axis] {
                for (e, along) in extent.iter_mut().zip(h[axis]) {
                    *e += along.abs();
                }
            }
        }
        extent
    }

    /// Vector from `a` to the nearest image of `b`.
    pub(crate) fn nearest(&self, a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        let raw = sub3(b, a);
        if self.periodic == [false; 3] || dot(raw, raw) < self.clear {
            return raw;
        }
        let moved = sub3(self.nearest.displacement_euclidean(a, b), raw);
        let (h, dual) = (self.cell.h(), self.cell.hinv());
        let mut d = raw;
        for axis in 0..3 {
            if self.periodic[axis] {
                let count = dot([dual[0][axis], dual[1][axis], dual[2][axis]], moved).round();
                if count != 0.0 {
                    d = std::array::from_fn(|k| d[k] + count * h[axis][k]);
                }
            }
        }
        d
    }

    /// Distance of an atom from its nearest own image, Å. Infinite in an open
    /// cell.
    fn own_image(&self) -> Result<f64> {
        let rows = self.cell.h().into_iter().zip(self.periodic);
        let lengths = rows.filter(|(_, periodic)| *periodic);
        let lengths = lengths.map(|(row, _)| norm(row));
        let shortest = lengths.fold(f64::INFINITY, f64::min);
        if !shortest.is_finite() {
            return Ok(shortest);
        }
        let images = pairs_in_range(&[[0.0; 3]], shortest * SEARCH_MARGIN, self)?;
        Ok(images.iter().map(|pair| pair.r).fold(shortest, f64::min))
    }

    /// A fully periodic box for a search that reaches `reach`, and the edge of
    /// its bins when that has to be longer than the search would choose.
    ///
    /// An open axis gets a period longer than the extent of the atoms plus the
    /// reach, so no pair crosses it. The period is a whole number of bins, so
    /// it stays the same while the atoms move a little. Bins grow until their
    /// number is in proportion to the number of atoms, which keeps two distant
    /// fragments from filling the space between them with empty bins.
    fn search_box(&self, pos: &[[f64; 3]], reach: f64) -> Result<(Cell, Option<f64>)> {
        let h = self.cell.h();
        let mut span = [0.0; 3];
        for axis in 0..3 {
            if !self.periodic[axis] {
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                for p in pos {
                    let along = dot(h[axis], *p);
                    lo = lo.min(along);
                    hi = hi.max(along);
                }
                span[axis] = hi - lo;
            }
        }
        let enough = 4.0 * pos.len() as f64 + 512.0;
        let mut edge = reach;
        loop {
            let mut rows = h;
            for axis in 0..3 {
                if !self.periodic[axis] {
                    let bins = ((span[axis] + reach) / edge).floor() + 1.0;
                    rows[axis] = scale3(h[axis], bins * edge);
                }
            }
            let cell = Cell::from_vectors(rows[0], rows[1], rows[2], [0.0; 3])
                .map_err(|_| refused(linkcell::Error::BadBox))?;
            let widths = cell.widths();
            let shortest = widths[0].min(widths[1]).min(widths[2]);
            let bins: f64 = widths
                .iter()
                .map(|w| (w / edge.min(shortest)).floor().max(1.0))
                .product();
            if bins <= enough || edge >= shortest {
                return Ok((cell, (edge > reach).then_some(edge)));
            }
            edge *= 2.0;
        }
    }
}

/// Two atoms below the cutoff, one of them an image.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ImagePair {
    pub i: usize,
    pub j: usize,
    /// Lattice vectors added to atom `j`.
    pub shift: [i32; 3],
    /// Vector from `i` to that image of `j`, Å.
    pub d: [f64; 3],
    /// Its length, Å.
    pub r: f64,
}

/// Every pair at a distance below `cutoff`, each once, sorted by its first
/// atom, its second atom and the shift.
///
/// The first atom has the lower number. An atom paired with its own image
/// appears once for the two opposite shifts.
pub(crate) fn pairs_in_range(
    pos: &[[f64; 3]],
    cutoff: f64,
    lattice: &Lattice,
) -> Result<Vec<ImagePair>> {
    if pos.is_empty() || !(cutoff.is_finite() && cutoff > 0.0) {
        return Ok(Vec::new());
    }
    let reach = cutoff * SEARCH_MARGIN;
    let (cell, edge) = lattice.search_box(pos, reach)?;
    let h = cell.h();
    let mut row = vec![0usize; pos.len() + 1];
    let mut found = Vec::new();
    for hit in pairs_within(pos, &cell, reach, None, edge, true).map_err(refused)? {
        let mut d = sub3(pos[hit.j], pos[hit.i]);
        for axis in 0..3 {
            if hit.shift[axis] != 0 {
                let count = f64::from(hit.shift[axis]);
                d = std::array::from_fn(|k| d[k] + count * h[axis][k]);
            }
        }
        let r = norm(d);
        if r > COINCIDENT && r < cutoff {
            row[hit.i + 1] += 1;
            found.push(ImagePair {
                i: hit.i,
                j: hit.j,
                shift: hit.shift,
                d,
                r,
            });
        }
    }
    for i in 0..pos.len() {
        row[i + 1] += row[i];
    }
    let mut next = row.clone();
    let mut pairs = found.clone();
    for pair in found {
        pairs[next[pair.i]] = pair;
        next[pair.i] += 1;
    }
    for i in 0..pos.len() {
        pairs[row[i]..row[i + 1]].sort_unstable_by_key(|p| (p.j, p.shift));
    }
    Ok(pairs)
}

/// The pairs `i < j` whose nearest images lie below `cutoff`, with that
/// distance, sorted by `(i, j)`.
pub(crate) fn nearest_pairs(
    pos: &[[f64; 3]],
    cutoff: f64,
    lattice: &Lattice,
) -> Result<Vec<(usize, usize, f64)>> {
    let mut nearest: Vec<(usize, usize, f64)> = Vec::new();
    for pair in pairs_in_range(pos, cutoff, lattice)? {
        if pair.i == pair.j {
            continue;
        }
        match nearest.last_mut() {
            Some((i, j, r)) if (*i, *j) == (pair.i, pair.j) => *r = r.min(pair.r),
            _ => nearest.push((pair.i, pair.j, pair.r)),
        }
    }
    Ok(nearest)
}

/// The largest distance of an atom from its nearest neighbour, which may be an
/// image. `None` when no two atoms are apart.
///
/// An atom far away from all others does not count, because its distance says
/// nothing about the bonds of the others. Such an atom has its nearest neighbour
/// further away than the radius within which the atoms have [`CROWD`]
/// neighbours on average.
pub(crate) fn spacing(pos: &[[f64; 3]], lattice: &Lattice) -> Result<Option<f64>> {
    if pos.is_empty() {
        return Ok(None);
    }
    if pos.iter().flatten().any(|v| !v.is_finite()) {
        return Err(refused(linkcell::Error::NonFinite));
    }
    let own = lattice.own_image()?;
    let mut least = own;
    for a in pos.iter().step_by(pos.len().div_ceil(SAMPLE).max(1)) {
        for b in pos {
            let r = norm(lattice.nearest(*a, *b));
            if r > COINCIDENT && r < least {
                least = r;
            }
        }
    }
    if !least.is_finite() {
        return Ok(None);
    }
    // No atom has its nearest neighbour beyond this.
    let most = if own.is_finite() { own } else { diagonal(pos) };
    let enough = (CROWD / 2).saturating_mul(pos.len());
    let mut reach = GROWTH * least;
    loop {
        if !reach.is_finite() {
            return Err(refused(linkcell::Error::DistanceOverflow));
        }
        let pairs = pairs_in_range(pos, reach, lattice)?;
        let mut nearest = vec![f64::INFINITY; pos.len()];
        for pair in &pairs {
            for atom in [pair.i, pair.j] {
                nearest[atom] = nearest[atom].min(pair.r);
            }
        }
        if pairs.len() > enough || reach > most || nearest.iter().all(|r| r.is_finite()) {
            let mut lengths: Vec<f64> = pairs.iter().map(|pair| pair.r).collect();
            let crowded = if lengths.len() > enough {
                *lengths.select_nth_unstable_by(enough, f64::total_cmp).1
            } else {
                f64::INFINITY
            };
            let counted = nearest
                .into_iter()
                .filter(|r| r.is_finite() && *r <= crowded);
            return Ok(counted.reduce(f64::max));
        }
        reach *= GROWTH;
    }
}

/// Diagonal of the box around the atoms.
fn diagonal(pos: &[[f64; 3]]) -> f64 {
    norm([0, 1, 2].map(|axis| {
        let along = pos.iter().map(|p| p[axis]);
        let least = along.clone().fold(f64::INFINITY, f64::min);
        along.fold(f64::NEG_INFINITY, f64::max) - least
    }))
}

/// Unit vector normal to the unit vector `u`.
fn normal_to(u: [f64; 3]) -> [f64; 3] {
    let mut axis = 0;
    for k in 1..3 {
        if u[k].abs() < u[axis].abs() {
            axis = k;
        }
    }
    let mut e = [0.0; 3];
    e[axis] = 1.0;
    let w = sub3(e, scale3(u, u[axis]));
    scale3(w, 1.0 / norm(w))
}

/// Derivatives of an angle in one of the planes it bends in. The vertex takes
/// the opposite of their sum.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bend {
    /// Share of the plane in the reduced Hessian.
    pub weight: f64,
    /// At the end of the first leg.
    pub a: [f64; 3],
    /// At the end of the second leg.
    pub b: [f64; 3],
}

/// The bend between two legs with the unit vectors `u` and `v` and the lengths
/// `ra` and `rb`.
///
/// The first entry is the derivative of the angle and has the weight 1. Two
/// legs in one line bend in every plane that holds the line, so the second
/// entry is the bend in the plane at a right angle to the first. Its weight is
/// 1 for a straight angle and falls smoothly to 0 where the angle is 10
/// degrees away from straight. The reduced Hessian is then a smooth function of
/// the coordinates, and a linear chain has a stiffness against bending.
pub(crate) fn bend(u: [f64; 3], ra: f64, v: [f64; 3], rb: f64) -> [Bend; 2] {
    let c = dot(u, v).clamp(-1.0, 1.0);
    let w = sub3(v, scale3(u, c));
    let s = norm(w);
    let p = if s > COLLINEAR {
        scale3(w, 1.0 / s)
    } else {
        normal_to(u)
    };
    let q = sub3(scale3(u, s), scale3(p, c));
    let n = cross(u, p);
    let same_side = if c < 0.0 { -1.0 } else { 1.0 };
    let from_line = s / SIN_10;
    let rest = (1.0 - from_line * from_line).max(0.0);
    [
        Bend {
            weight: 1.0,
            a: scale3(p, -1.0 / ra),
            b: scale3(q, -1.0 / rb),
        },
        Bend {
            weight: rest * rest,
            a: scale3(n, -1.0 / ra),
            b: scale3(n, same_side / rb),
        },
    ]
}

/// Derivatives of a torsion that belong to one of its ends.
///
/// The end atom takes `row`, the centre it is bonded to `near row` and the other
/// centre `far row`, with `1 + near + far = 0`. The derivative of the torsion is
/// the sum over its two ends.
pub(crate) struct TorsionEnd {
    pub row: [f64; 3],
    pub near: f64,
    pub far: f64,
    /// 0 for a leg within 10 degrees of the axis, 1 beyond 20 degrees, smooth
    /// in between. A torsion is undefined where a leg lies on the axis.
    pub weight: f64,
}

/// `leg` is the unit vector from a centre to its end atom and `r` its length.
/// `axis` is the unit vector from that centre to the other one and `d` its
/// length. `None` where the weight is zero.
pub(crate) fn torsion_end(leg: [f64; 3], r: f64, axis: [f64; 3], d: f64) -> Option<TorsionEnd> {
    let normal = cross(leg, axis);
    let sine2 = dot(normal, normal);
    let ramp = (sine2.sqrt() - SIN_10) / (SIN_20 - SIN_10);
    if ramp.is_nan() || ramp <= 0.0 {
        return None;
    }
    let ramp = ramp.min(1.0);
    let along = r * dot(leg, axis) / d;
    Some(TorsionEnd {
        row: scale3(normal, 1.0 / (r * sine2)),
        near: along - 1.0,
        far: -along,
        weight: ramp * ramp * (3.0 - 2.0 * ramp),
    })
}

/// Closed formulas of the derivatives, one term at a time, against which the
/// tests hold the factorized ones.
#[cfg(test)]
pub(crate) mod reference {
    use super::{cross, scale3};

    /// `a - b`, folded into the orthorhombic cell when a length is positive.
    pub(crate) fn mic(a: [f64; 3], b: [f64; 3], lengths: Option<[f64; 3]>) -> [f64; 3] {
        let mut d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        if let Some(len) = lengths {
            for k in 0..3 {
                if len[k].is_finite() && len[k] > 0.0 {
                    d[k] -= len[k] * (d[k] / len[k]).round();
                }
            }
        }
        d
    }

    pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
        crate::vecops::dot3(&a, &b)
    }

    pub(crate) fn norm3(a: [f64; 3]) -> f64 {
        dot3(a, a).sqrt()
    }

    pub(crate) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
    }

    /// `∂θ/∂x` at `(end, vertex, end)`. `None` when a leg vanishes or the
    /// angle is within `1e-3` of 0 or π.
    pub(crate) fn angle_grad(
        end_i: [f64; 3],
        vertex: [f64; 3],
        end_k: [f64; 3],
        lengths: Option<[f64; 3]>,
    ) -> Option<([f64; 3], [f64; 3], [f64; 3])> {
        let u = mic(end_i, vertex, lengths);
        let v = mic(end_k, vertex, lengths);
        let du = norm3(u);
        let dv = norm3(v);
        if du < 1e-12 || dv < 1e-12 {
            return None;
        }
        let eu = scale3(u, 1.0 / du);
        let ev = scale3(v, 1.0 / dv);
        let c = dot3(eu, ev).clamp(-1.0, 1.0);
        let s = (1.0 - c * c).sqrt();
        if s <= 1e-3 {
            return None;
        }
        let qu_ev = [ev[0] - c * eu[0], ev[1] - c * eu[1], ev[2] - c * eu[2]];
        let qv_eu = [eu[0] - c * ev[0], eu[1] - c * ev[1], eu[2] - c * ev[2]];
        let gi = scale3(qu_ev, -1.0 / (du * s));
        let gk = scale3(qv_eu, -1.0 / (dv * s));
        let gj = scale3(add3(gi, gk), -1.0);
        Some((gi, gj, gk))
    }

    /// `∂φ/∂x` for the torsion `(i, j, k, l)`. `None` when a cross product
    /// vanishes.
    pub(crate) fn dihedral_grad(
        pi: [f64; 3],
        pj: [f64; 3],
        pk: [f64; 3],
        pl: [f64; 3],
        lengths: Option<[f64; 3]>,
    ) -> Option<[[f64; 3]; 4]> {
        let rij = mic(pi, pj, lengths);
        let rkj = mic(pk, pj, lengths);
        let rkl = mic(pk, pl, lengths);
        let dkj = norm3(rkj);
        if dkj < 1e-12 {
            return None;
        }
        let dkj2 = dkj * dkj;
        let rmj = cross(rij, rkj);
        let rnk = cross(rkj, rkl);
        let dmj2 = dot3(rmj, rmj);
        let dnk2 = dot3(rnk, rnk);
        if dmj2 < 1e-16 || dnk2 < 1e-16 {
            return None;
        }
        let dddri = scale3(rmj, dkj / dmj2);
        let dddrl = scale3(rnk, -dkj / dnk2);
        let rijrkj = dot3(rij, rkj);
        let rkjrkl = dot3(rkj, rkl);
        let gj = add3(
            scale3(dddri, rijrkj / dkj2 - 1.0),
            scale3(dddrl, -rkjrkl / dkj2),
        );
        let gk = add3(
            scale3(dddrl, rkjrkl / dkj2 - 1.0),
            scale3(dddri, -rijrkj / dkj2),
        );
        Some([dddri, gj, gk, dddrl])
    }
}

#[cfg(test)]
mod tests {
    use super::reference::{angle_grad, dihedral_grad, mic, norm3};
    use super::*;

    fn pairs_in_range(
        pos: &[[f64; 3]],
        cutoff: f64,
        lengths: Option<[f64; 3]>,
    ) -> Vec<(usize, usize, f64)> {
        let lattice = Lattice::orthorhombic(lengths).expect("box");
        nearest_pairs(pos, cutoff, &lattice).expect("pairs")
    }

    fn brute(pos: &[[f64; 3]], cutoff: f64, lengths: Option<[f64; 3]>) -> Vec<(usize, usize, f64)> {
        let mut out = Vec::new();
        for i in 0..pos.len() {
            for j in (i + 1)..pos.len() {
                let d = mic(pos[i], pos[j], lengths);
                let r = norm3(d);
                if r.is_finite() && r > 1e-8 && r < cutoff {
                    out.push((i, j, r));
                }
            }
        }
        out
    }

    #[test]
    fn the_cell_list_matches_all_pairs() {
        let mut pos = Vec::new();
        for i in 0..40 {
            pos.push([
                (i % 5) as f64 * 1.2,
                (i / 5) as f64 * 1.35,
                ((i * 3) % 7) as f64 * 0.4,
            ]);
        }
        let cutoff = 2.5;
        let got = pairs_in_range(&pos, cutoff, None);
        let expect = brute(&pos, cutoff, None);
        assert_eq!(got.len(), expect.len());
        for (a, b) in got.iter().zip(&expect) {
            assert_eq!(a.0, b.0);
            assert_eq!(a.1, b.1);
            assert!((a.2 - b.2).abs() < 1e-12);
        }
        let lengths = Some([6.0, 5.5, 4.0]);
        let got = pairs_in_range(&pos, cutoff, lengths);
        let expect = brute(&pos, cutoff, lengths);
        assert_eq!(got.len(), expect.len());
        for (a, b) in got.iter().zip(&expect) {
            assert_eq!((a.0, a.1), (b.0, b.1));
            assert!((a.2 - b.2).abs() < 1e-12);
        }
    }

    /// Points of a low-discrepancy sequence, some of them outside the cell.
    fn scattered(n: usize, scale: f64) -> Vec<[f64; 3]> {
        (1..=n)
            .map(|i| {
                [0.754_877_666, 0.569_840_291, 0.430_159_709]
                    .map(|step| ((i as f64 * step).fract() * 1.6 - 0.3) * scale)
            })
            .collect()
    }

    /// Every pair of `pos` below `cutoff`, by a loop over the shifts.
    fn every_image(
        pos: &[[f64; 3]],
        cutoff: f64,
        rows: [[f64; 3]; 3],
        most: i32,
    ) -> Vec<(usize, usize, [i32; 3], f64)> {
        let range = |axis: usize| {
            if rows[axis] == [0.0; 3] {
                0..=0
            } else {
                -most..=most
            }
        };
        let mut out = Vec::new();
        for i in 0..pos.len() {
            for j in i..pos.len() {
                for a in range(0) {
                    for b in range(1) {
                        for c in range(2) {
                            let shift = [a, b, c];
                            let lower = shift.iter().find(|s| **s != 0).is_some_and(|s| *s < 0);
                            if i == j && !lower {
                                continue;
                            }
                            let mut d = sub3(pos[j], pos[i]);
                            for axis in 0..3 {
                                for k in 0..3 {
                                    d[k] += f64::from(shift[axis]) * rows[axis][k];
                                }
                            }
                            if norm(d) > 1e-8 && norm(d) < cutoff {
                                out.push((i, j, shift, norm(d)));
                            }
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn a_narrow_cell_gives_every_image_of_a_neighbour() {
        let sheared = [[2.6, 0.0, 0.0], [1.1, 2.9, 0.0], [-0.7, 0.8, 3.1]];
        let slab = [[2.6, 0.0, 0.0], [1.1, 2.9, 0.0], [0.0; 3]];
        let wire = [[0.0; 3], [0.4, 2.9, 0.3], [0.0; 3]];
        for rows in [sheared, slab, wire] {
            let lattice = Lattice::new(rows).expect("lattice");
            for n in [1, 5] {
                let pos = scattered(n, 3.0);
                let got = super::pairs_in_range(&pos, 5.0, &lattice).expect("pairs");
                let expect = every_image(&pos, 5.0, rows, 7);
                assert!(!expect.is_empty());
                assert_eq!(got.len(), expect.len(), "{rows:?} with {n} atoms");
                for (a, b) in got.iter().zip(&expect) {
                    assert_eq!((a.i, a.j, a.shift), (b.0, b.1, b.2));
                    assert!((a.r - b.3).abs() < 1e-12);
                    assert!((norm(a.d) - a.r).abs() < 1e-15);
                }
            }
        }
    }

    #[test]
    fn distant_fragments_do_not_fill_the_space_between_them() {
        let mut pos = scattered(6, 2.0);
        for p in scattered(6, 2.0) {
            pos.push([p[0] + 4.0e6, p[1] - 3.0e6, p[2] + 5.0e6]);
        }
        let got = pairs_in_range(&pos, 2.5, None);
        let expect = brute(&pos, 2.5, None);
        assert!(!expect.is_empty());
        assert_eq!(got.len(), expect.len());
        for (a, b) in got.iter().zip(&expect) {
            assert_eq!((a.0, a.1), (b.0, b.1));
            assert!((a.2 - b.2).abs() < 1e-14);
        }
    }

    #[test]
    fn the_nearest_image_is_the_shortest_one() {
        let rows = [[2.6, 0.0, 0.0], [1.1, 2.9, 0.0], [0.0; 3]];
        let lattice = Lattice::new(rows).expect("lattice");
        let pos = scattered(9, 4.0);
        for a in &pos {
            for b in &pos {
                let shortest = (-6..=6)
                    .flat_map(|m| (-6..=6).map(move |n| (f64::from(m), f64::from(n))))
                    .map(|(m, n)| {
                        let image: [f64; 3] =
                            std::array::from_fn(|k| b[k] + m * rows[0][k] + n * rows[1][k]);
                        norm(sub3(image, *a))
                    })
                    .fold(f64::INFINITY, f64::min);
                assert!((norm(lattice.nearest(*a, *b)) - shortest).abs() < 1e-12);
            }
        }
        assert_eq!(lattice.extents(), [2.6 + 1.1, 2.9, 0.0]);
    }

    /// The definition of [`spacing`], with every pair up to `cutoff`.
    fn spacing_of(pos: &[[f64; 3]], rows: [[f64; 3]; 3], cutoff: f64, most: i32) -> Option<f64> {
        let pairs = every_image(pos, cutoff, rows, most);
        let mut lengths: Vec<f64> = pairs.iter().map(|pair| pair.3).collect();
        lengths.sort_by(f64::total_cmp);
        let crowded = lengths.get(8 * pos.len()).copied();
        let nearest = (0..pos.len()).filter_map(|atom| {
            let own = pairs.iter().filter(|pair| pair.0 == atom || pair.1 == atom);
            own.map(|pair| pair.3).reduce(f64::min)
        });
        let counted = nearest.filter(|r| crowded.is_none_or(|limit| *r <= limit));
        counted.reduce(f64::max)
    }

    #[test]
    fn the_spacing_is_the_largest_nearest_distance() {
        let sheared = [[4.6, 0.0, 0.0], [1.1, 4.9, 0.0], [-0.7, 0.8, 5.1]];
        let slab = [[4.6, 0.0, 0.0], [1.1, 4.9, 0.0], [0.0; 3]];
        for rows in [sheared, slab, [[0.0; 3]; 3]] {
            let lattice = Lattice::new(rows).expect("lattice");
            for n in [1, 2, 7, 30] {
                let pos = scattered(n, 5.0);
                let got = spacing(&pos, &lattice).expect("spacing");
                let want = spacing_of(&pos, rows, 14.0, 5);
                assert_eq!(got.is_some(), want.is_some());
                if let (Some(got), Some(want)) = (got, want) {
                    assert!((got - want).abs() < 1e-12, "{n} atoms: {got} {want}");
                }
            }
        }
    }

    #[test]
    fn the_spacing_of_a_crystal_is_its_nearest_neighbour_distance() {
        let of = |rows: [[f64; 3]; 3], pos: &[[f64; 3]]| {
            let lattice = Lattice::new(rows).expect("lattice");
            spacing(pos, &lattice).expect("spacing").expect("distance")
        };
        let half = 1.8;
        let close_packed = [[0.0, half, half], [half, 0.0, half], [half, half, 0.0]];
        let nearest = half * 2.0_f64.sqrt();
        assert!((of(close_packed, &[[0.3, 0.1, -7.0]]) - nearest).abs() < 1e-12);
        // Rows that are longer than the shortest lattice vector.
        let long = [
            [0.0, half, half],
            [half, 2.0 * half, 3.0 * half],
            [half, half, 0.0],
        ];
        assert!((of(long, &[[0.0; 3]]) - nearest).abs() < 1e-12);
        let body = [[2.9, 0.0, 0.0], [0.0, 2.9, 0.0], [0.0, 0.0, 2.9]];
        let centred = of(body, &[[0.0; 3], [1.45; 3]]);
        assert!((centred - 1.45 * 3.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn a_molecule_and_a_far_atom_leave_the_spacing_of_a_metal() {
        let step = 2.6;
        let rows = [[5.0 * step, 0.0, 0.0], [0.0, 5.0 * step, 0.0], [0.0; 3]];
        let lattice = Lattice::new(rows).expect("lattice");
        let site = |n: usize| [n % 5, n / 5 % 5, n / 25].map(|n| n as f64 * step);
        let mut pos: Vec<[f64; 3]> = (0..75).map(site).collect();
        let near = |pos: &[[f64; 3]]| {
            let got = spacing(pos, &lattice).expect("spacing").expect("distance");
            (got - step).abs() < 1e-12
        };
        assert!(near(&pos));
        pos.extend([[2.0, 2.0, 7.5], [2.0, 2.9, 7.8]]);
        assert!(near(&pos));
        pos.push([4.0, 4.0, 40.0]);
        assert!(near(&pos));
    }

    #[test]
    fn atoms_on_one_site_have_no_spacing() {
        let open = Lattice::orthorhombic(None).expect("open");
        let of = |pos: &[[f64; 3]]| spacing(pos, &open).expect("spacing");
        assert_eq!(of(&[]), None);
        assert_eq!(of(&[[1.0; 3]]), None);
        assert_eq!(of(&[[1.0; 3], [1.0; 3]]), None);
        assert_eq!(of(&[[0.0; 3], [0.0; 3], [0.0, 3.0, 4.0]]), Some(5.0));
        // The middle one lies on both of the others.
        let line = [0.0, 0.7e-8, 1.4e-8].map(|x| [x, 0.0, 0.0]);
        assert_eq!(of(&line), Some(1.4e-8));
        assert!(spacing(&[[f64::NAN; 3], [0.0; 3], [1.0; 3]], &open).is_err());
    }

    #[test]
    fn a_lattice_takes_vectors_or_lengths() {
        assert!(Lattice::of(Some([[0.0; 3]; 3]), Some([1.0; 3])).is_err());
        assert!(Lattice::new([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 3.0]]).is_err());
        assert!(Lattice::new([[f64::NAN, 0.0, 0.0], [0.0; 3], [0.0; 3]]).is_err());
        let open = Lattice::orthorhombic(Some([-1.0, f64::INFINITY, 0.0])).expect("open");
        assert_eq!(open.extents(), [0.0; 3]);
        assert_eq!(open.nearest([0.0; 3], [9.0, 8.0, 7.0]), [9.0, 8.0, 7.0]);
    }

    fn unit(a: [f64; 3]) -> [f64; 3] {
        scale3(a, 1.0 / norm(a))
    }

    #[test]
    fn a_bend_is_the_derivative_of_the_angle() {
        let vertex = [0.1, -0.2, 0.3];
        let ends = [
            ([1.3, 0.4, 0.2], [-0.6, 0.9, 1.1]),
            ([1.3, 0.4, 0.2], [1.2, 0.9, -0.4]),
        ];
        for (a, b) in ends {
            let (u, v) = (sub3(a, vertex), sub3(b, vertex));
            let [plane, across] = bend(unit(u), norm(u), unit(v), norm(v));
            let (ga, _, gb) = angle_grad(a, vertex, b, None).expect("angle");
            for k in 0..3 {
                assert!((plane.a[k] - ga[k]).abs() < 1e-14);
                assert!((plane.b[k] - gb[k]).abs() < 1e-14);
            }
            assert_eq!((plane.weight, across.weight), (1.0, 0.0));
        }
    }

    /// Block of the two leg ends in the reduced Hessian of a bend.
    fn end_to_end(u: [f64; 3], v: [f64; 3]) -> [[f64; 3]; 3] {
        let planes = bend(u, 1.0, v, 1.0);
        std::array::from_fn(|k| {
            std::array::from_fn(|l| planes.iter().map(|p| p.weight * p.a[k] * p.b[l]).sum())
        })
    }

    #[test]
    fn a_straight_angle_bends_in_both_planes() {
        let u = unit([0.3, -0.5, 0.8]);
        for sign in [-1.0, 1.0] {
            let straight = end_to_end(u, scale3(u, sign));
            for k in 0..3 {
                for l in 0..3 {
                    let normal = f64::from(k == l) - u[k] * u[l];
                    assert!((straight[k][l] + sign * normal).abs() < 1e-14);
                }
            }
            // A bend by 1e-6 in any plane changes the block by as little.
            for turn in 0..8 {
                let angle = f64::from(turn) * 0.7;
                let side = normal_to(u);
                let other = cross(u, side);
                let v = unit(std::array::from_fn(|k| {
                    sign * u[k] + 1e-6 * (angle.cos() * side[k] + angle.sin() * other[k])
                }));
                let near = end_to_end(u, v);
                for k in 0..3 {
                    for l in 0..3 {
                        assert!((near[k][l] - straight[k][l]).abs() < 3e-6);
                    }
                }
            }
        }
    }

    #[test]
    fn two_torsion_ends_make_the_derivative_of_the_torsion() {
        let sites = [
            [1.1, 0.9, -0.2],
            [0.0, 0.1, 0.0],
            [0.2, -0.1, 1.5],
            [-0.7, 0.8, 2.1],
        ];
        let [i, j, k, l] = sites;
        let axis = sub3(k, j);
        let d = norm(axis);
        let one = torsion_end(unit(sub3(i, j)), norm(sub3(i, j)), unit(axis), d).expect("end");
        let back = scale3(unit(axis), -1.0);
        let two = torsion_end(unit(sub3(l, k)), norm(sub3(l, k)), back, d).expect("end");
        assert_eq!((one.weight, two.weight), (1.0, 1.0));
        let expect = dihedral_grad(i, j, k, l, None).expect("torsion");
        for x in 0..3 {
            let rows = [
                one.row[x],
                one.near * one.row[x] + two.far * two.row[x],
                two.near * two.row[x] + one.far * one.row[x],
                two.row[x],
            ];
            for (row, want) in rows.iter().zip(&expect) {
                assert!((row - want[x]).abs() < 1e-14, "{row} against {}", want[x]);
            }
        }
    }

    #[test]
    fn a_torsion_fades_where_a_leg_lies_on_the_axis() {
        let axis = [0.0, 0.0, 1.0];
        let at = |degrees: f64| {
            let angle = degrees.to_radians();
            torsion_end([angle.sin(), 0.0, angle.cos()], 1.0, axis, 1.0)
        };
        assert!(at(0.0).is_none() && at(9.99).is_none() && at(175.0).is_none());
        assert!(at(10.1).expect("end").weight < 1e-3);
        let middle = at(15.0).expect("end").weight;
        assert!(middle > 0.4 && middle < 0.6, "{middle}");
        assert_eq!(at(20.1).expect("end").weight, 1.0);
        assert_eq!(at(90.0).expect("end").weight, 1.0);
    }
}
