//! Superposition of two clouds of points.
//!
//! The rotation that brings one centred cloud closest to another is the unit
//! quaternion `q` with the largest `q^T K q`, where `K` is the symmetric 4 by 4
//! matrix of Horn, J. Opt. Soc. Am. A 4, 629 (1987),
//! <https://doi.org/10.1364/JOSAA.4.000629>. It is the proper rotation of
//! Kabsch, Acta Cryst. A 32, 922 (1976),
//! <https://doi.org/10.1107/S0567739476001873>; a reflection has no quaternion.
//!
//! The largest eigenvalue of `K` is not simple when the clouds leave a rotation
//! free, as points on a line do. An eigensolver then returns any vector of the
//! eigenspace, and a cloud that was only shifted would be turned. The selection
//! here takes the vector closest to the identity. Next to such a cloud, in a
//! chain with a small bend, the rounding of `K` would decide the turn about the
//! chain. There the selection fits the points once more, without squares of
//! their coordinates.

use thiserror::Error;

use crate::vecops::Acc;

/// Distance from the largest eigenvalue, relative to the largest magnitude,
/// below which a column takes part in the second fit.
///
/// The angle of a rotation out of `K` is off by about the unit roundoff over
/// this distance, so a column that is alone is good to 1e-13.
const NEAR_TIE: f64 = 1e-3;

pub(super) const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// A rigid fit that could not be formed.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum SuperpositionError {
    /// The clouds do not hold the same number of Cartesian triples.
    #[error("the two clouds do not have the same number of Cartesian triples")]
    Shape,
    /// A mass is missing, negative, or not finite.
    #[error("mass {index} is missing, negative, or not finite")]
    Mass {
        /// Index of the rejected mass, or the atom count when the table length differs.
        index: usize,
    },
    /// A coordinate or the quaternion spectrum is not finite.
    #[error("a coordinate or the quaternion spectrum is not finite")]
    NotFinite,
}

/// A rotation and the unit quaternion it is formed from.
#[derive(Clone, Copy)]
pub(super) struct Placement {
    quaternion: [f64; 4],
    pub(super) rotation: [[f64; 3]; 3],
}

impl Placement {
    fn of(quaternion: [f64; 4]) -> Self {
        Self {
            quaternion,
            rotation: rotation_of(quaternion),
        }
    }
}

/// Proper rotation taking `source` onto `target`.
///
/// Both slices hold Cartesian triples. `masses` weights the centre, the
/// covariance and the residual; `None` gives every atom weight one. The
/// result is `R[row][col]`, and `R` times a centred source point is the
/// least-squares placement on the centred target. An empty pair, or a
/// spectrum that is all zero, returns the identity.
///
/// The rotation is the unit quaternion of Horn, J. Opt. Soc. Am. A 4, 629
/// (1987), <https://doi.org/10.1364/JOSAA.4.000629>, which is the proper
/// rotation of Kabsch, Acta Cryst. A 32, 922 (1976),
/// <https://doi.org/10.1107/S0567739476001873>. A reflection is never
/// returned. When several rotations have the least residual, the fit keeps
/// the one closest to the identity, so a translated linear, planar, or
/// single-atom cloud is not given an arbitrary twist.
///
/// # Errors
///
/// [`SuperpositionError::Shape`] when the lengths differ or are not a
/// multiple of three, [`SuperpositionError::Mass`] when a mass table is
/// unusable, [`SuperpositionError::NotFinite`] when a coordinate or the
/// spectrum is not finite.
pub fn rigid_rotation(
    source: &[f64],
    target: &[f64],
    masses: Option<&[f64]>,
) -> Result<[[f64; 3]; 3], SuperpositionError> {
    Ok(fit(source, target, masses)?.rotation)
}

/// Rotation about the origin taking `source` onto `target`.
///
/// This is [`rigid_rotation`] for clouds that stay where they are: no centre
/// is subtracted. Mass-weighted coordinates `sqrt(m) (x - c)` about the centre
/// of mass `c` need it, because they do not add up to zero, and
/// `rotation_about_origin` of two such clouds without masses is
/// `rigid_rotation` of the plain clouds with them.
///
/// # Errors
///
/// The errors of [`rigid_rotation`].
pub fn rotation_about_origin(
    source: &[f64],
    target: &[f64],
    masses: Option<&[f64]>,
) -> Result<[[f64; 3]; 3], SuperpositionError> {
    check(source, target, masses)?;
    Ok(fit_about_origin(source, target, masses)?.rotation)
}

/// Unit quaternion of [`rigid_rotation`].
///
/// The scalar component is non-negative. An empty pair, or a spectrum
/// that is all zero, returns the identity quaternion.
///
/// # Errors
///
/// The errors of [`rigid_rotation`].
pub fn rigid_quaternion(
    source: &[f64],
    target: &[f64],
    masses: Option<&[f64]>,
) -> Result<[f64; 4], SuperpositionError> {
    Ok(fit(source, target, masses)?.quaternion)
}

/// Unit quaternion of the largest eigenvalue of a Horn matrix.
///
/// Column `j` of `vectors` is the eigenvector of `values[j]`. An eigenvalue
/// that is at most `tie` times the largest magnitude below the largest one
/// counts as equal to it, and the result is the vector of their eigenspace
/// closest to the identity. A `tie` that is negative or NaN counts as zero. The
/// scalar component is non-negative. A spectrum that is all zero returns the
/// identity quaternion.
///
/// The derivative of the quaternion divides by the gaps between the
/// eigenvalues, and it has to leave out the columns that count as equal here.
/// The caller therefore names the tolerance and uses it in both places.
/// [`rigid_quaternion`] has no such caller. It decides a tie from the points,
/// and turns a chain about its axis for any bend above their rounding.
///
/// # Errors
///
/// [`SuperpositionError::NotFinite`] when an entry of the spectrum is not
/// finite.
pub fn quaternion_from_spectrum(
    values: &[f64; 4],
    vectors: &[[f64; 4]; 4],
    tie: f64,
) -> Result<[f64; 4], SuperpositionError> {
    let (columns, count) = largest_columns(values, vectors, tie.max(0.0))?;
    nearest_identity(&columns[..count])
}

fn fit(
    source: &[f64],
    target: &[f64],
    masses: Option<&[f64]>,
) -> Result<Placement, SuperpositionError> {
    check(source, target, masses)?;
    let total = total_mass(masses, source.len() / 3);
    let (source, _) = centred(source, masses, total);
    let (target, _) = centred(target, masses, total);
    fit_about_origin(&source, &target, masses)
}

fn check(source: &[f64], target: &[f64], masses: Option<&[f64]>) -> Result<(), SuperpositionError> {
    if source.len() != target.len() || !source.len().is_multiple_of(3) {
        return Err(SuperpositionError::Shape);
    }
    if let Some(masses) = masses {
        let atoms = source.len() / 3;
        if masses.len() != atoms {
            return Err(SuperpositionError::Mass { index: atoms });
        }
        let refused = |mass: &f64| !(mass.is_finite() && *mass >= 0.0);
        if let Some(index) = masses.iter().position(refused) {
            return Err(SuperpositionError::Mass { index });
        }
    }
    if source.iter().chain(target).all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(SuperpositionError::NotFinite)
    }
}

/// The Cartesian triples of a cloud.
fn triples(cloud: &[f64]) -> &[[f64; 3]] {
    cloud.as_chunks().0
}

/// Weight of one atom, one without a table.
pub(super) fn mass_of(masses: Option<&[f64]>, atom: usize) -> f64 {
    masses.map_or(1.0, |table| table[atom])
}

pub(super) fn total_mass(masses: Option<&[f64]>, atoms: usize) -> f64 {
    masses.map_or(atoms as f64, |table| {
        crate::vecops::sum_iter(table.iter().copied())
    })
}

/// `cloud` about its weighted mean, and that mean.
pub(super) fn centred(cloud: &[f64], masses: Option<&[f64]>, total: f64) -> (Vec<f64>, [f64; 3]) {
    let mut sum = [Acc::new(); 3];
    for (atom, point) in triples(cloud).iter().enumerate() {
        let mass = mass_of(masses, atom);
        for axis in 0..3 {
            sum[axis].add_prod(mass, point[axis]);
        }
    }
    let mut centre = sum.map(|entry| entry.value());
    if total > 0.0 {
        centre = centre.map(|entry| entry / total);
    }
    let mut about = cloud.to_vec();
    for point in about.as_chunks_mut::<3>().0 {
        for axis in 0..3 {
            point[axis] -= centre[axis];
        }
    }
    (about, centre)
}

/// The fit of a rotation about the origin.
pub(super) fn fit_about_origin(
    source: &[f64],
    target: &[f64],
    masses: Option<&[f64]>,
) -> Result<Placement, SuperpositionError> {
    let horn = horn_matrix(source, target, masses);
    let (values, vectors) = crate::small_eigen::jacobi_symmetric_fixed(&horn, 4)
        .map_err(|_| SuperpositionError::NotFinite)?;
    select(&values, &vectors, source, target, masses)
}

fn horn_matrix(source: &[f64], target: &[f64], masses: Option<&[f64]>) -> [[f64; 4]; 4] {
    let mut covariance = [[Acc::new(); 3]; 3];
    let points = triples(source).iter().zip(triples(target));
    for (atom, (from, to)) in points.enumerate() {
        let mass = mass_of(masses, atom);
        for row in 0..3 {
            for col in 0..3 {
                covariance[row][col].add_prod(mass * from[row], to[col]);
            }
        }
    }
    let c = covariance.map(|row| row.map(|entry| entry.value()));
    let (xx, xy, xz) = (c[0][0], c[0][1], c[0][2]);
    let (yx, yy, yz) = (c[1][0], c[1][1], c[1][2]);
    let (zx, zy, zz) = (c[2][0], c[2][1], c[2][2]);
    [
        [xx + yy + zz, yz - zy, zx - xz, xy - yx],
        [yz - zy, xx - yy - zz, xy + yx, zx + xz],
        [zx - xz, xy + yx, -xx + yy - zz, yz + zy],
        [xy - yx, zx + xz, yz + zy, -xx - yy + zz],
    ]
}

/// The least-residual quaternion closest to the identity.
///
/// The residual of a unit quaternion is a constant minus `2 q^T K q`. Columns
/// with one residual therefore span quaternions of that residual, and the
/// projection of the identity on their span is the closest of them.
fn select(
    values: &[f64; 4],
    vectors: &[[f64; 4]; 4],
    source: &[f64],
    target: &[f64],
    masses: Option<&[f64]>,
) -> Result<Placement, SuperpositionError> {
    let (mut columns, mut count) = largest_columns(values, vectors, NEAR_TIE)?;
    if count > 1 {
        count = keep_least_residuals(&mut columns, count, source, target, masses)?;
    }
    nearest_identity(&columns[..count]).map(Placement::of)
}

/// The columns whose eigenvalue is at most `tie` times the largest magnitude
/// below the largest one, and their number. They come first. A spectrum that is
/// all zero has none.
fn largest_columns(
    values: &[f64; 4],
    vectors: &[[f64; 4]; 4],
    tie: f64,
) -> Result<([[f64; 4]; 4], usize), SuperpositionError> {
    if !values
        .iter()
        .chain(vectors.iter().flatten())
        .all(|value| value.is_finite())
    {
        return Err(SuperpositionError::NotFinite);
    }
    let scale = values
        .iter()
        .fold(0.0_f64, |top, value| top.max(value.abs()));
    let mut columns = [[0.0; 4]; 4];
    let mut count = 0;
    if scale > 0.0 {
        let top = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for column in (0..4).filter(|&column| top - values[column] <= tie * scale) {
            columns[count] = vectors.map(|row| row[column]);
            count += 1;
        }
    }
    Ok((columns, count))
}

/// The unit vector closest to the identity in the span of orthonormal
/// `columns`. Without a column every rotation is as good as the identity.
fn nearest_identity(columns: &[[f64; 4]]) -> Result<[f64; 4], SuperpositionError> {
    let Some(mut largest) = columns.first().copied() else {
        return Ok([1.0, 0.0, 0.0, 0.0]);
    };
    // One column goes through the same product with its scalar component as
    // several do, so a tie that comes or goes does not change the rounding.
    let mut projection = [0.0; 4];
    for column in columns {
        for (entry, component) in projection.iter_mut().zip(column) {
            *entry += column[0] * component;
        }
        if column[0].abs() > largest[0].abs() {
            largest = *column;
        }
    }
    // Below this length the kept rotations are half turns to within rounding,
    // and none of them is closer to the identity.
    let shortest = 1.0e-12;
    unit(projection, shortest)
        .or_else(|| unit(largest, 0.0))
        .ok_or(SuperpositionError::NotFinite)
}

/// Turn the first `count` columns to the stationary residuals of their span and
/// keep the ones that have the least residual to within rounding. They come
/// first, and their number is returned.
///
/// `K` is rounded at the square of the coordinates. With a bend `b` in a chain
/// of length `l` two of its eigenvalues are only `b^2` apart, and the turn about
/// the chain is off by `u (l / b)^2` for the unit roundoff `u`. For a unit
/// quaternion `q = (w, v)` the residual of one atom is `|q s - t q|^2` with
///
/// ```text
/// q s - t q = (v . (t - s), w (s - t) + v x (s + t)),
/// ```
///
/// which is linear in `q`. The Gram matrix of these vectors over the columns has
/// the residual of every quaternion of the span, is rounded at the size of the
/// residuals, and leaves an error of `u l / b`.
fn keep_least_residuals(
    columns: &mut [[f64; 4]; 4],
    count: usize,
    source: &[f64],
    target: &[f64],
    masses: Option<&[f64]>,
) -> Result<usize, SuperpositionError> {
    let mut sums = [[Acc::new(); 4]; 4];
    let mut squares = 0.0;
    let points = triples(source).iter().zip(triples(target));
    for (atom, (s, t)) in points.enumerate() {
        let mass = mass_of(masses, atom);
        let gap = [s[0] - t[0], s[1] - t[1], s[2] - t[2]];
        let sum = [s[0] + t[0], s[1] + t[1], s[2] + t[2]];
        let images = columns.map(|[w, x, y, z]| {
            [
                -(x * gap[0] + y * gap[1] + z * gap[2]),
                w * gap[0] + y * sum[2] - z * sum[1],
                w * gap[1] + z * sum[0] - x * sum[2],
                w * gap[2] + x * sum[1] - y * sum[0],
            ]
        });
        for row in 0..count {
            for col in row..count {
                for part in 0..4 {
                    sums[row][col].add_prod(mass * images[row][part], images[col][part]);
                }
            }
        }
        let square = |p: &[f64; 3]| p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        squares += mass * (square(s) + square(t));
    }
    let gram: [[f64; 4]; 4] = std::array::from_fn(|row| {
        std::array::from_fn(|col| sums[row.min(col)][row.max(col)].value())
    });
    let (residuals, turn) = crate::small_eigen::jacobi_symmetric_fixed(&gram, count)
        .map_err(|_| SuperpositionError::NotFinite)?;

    // A component of an image has three products of a rounded sum. With
    // `h = |s| + |t|` for each axis it is off by `γ_4 |h|`, and the images of
    // four columns together by `4 γ_4 |h|`, at most `γ_16 |h|`. By the
    // inequality of Cauchy and Schwarz over the atoms, with
    // `|h|^2 <= 2 (|s|^2 + |t|^2)`, the matrix is off by `2 r e + e^2` for the
    // root `r` of its trace and the root `e` of the sum of these squares. Its
    // eigenvalues are off by no more (Weyl), plus the 30 rotations of six
    // roundings that find them and the roundings of the compensated sums.
    let trace: f64 = (0..count).map(|k| gram[k][k]).sum();
    let images = rgsafemath_core::gamma(16) * (2.0 * squares).sqrt();
    let roundoff =
        images * (2.0 * trace.max(0.0).sqrt() + images) + rgsafemath_core::gamma(192) * trace;
    let tied = |residual: &&f64| **residual - residuals[0] <= 2.0 * roundoff;
    let left = residuals[..count].iter().take_while(tied).count();
    let old = *columns;
    for (col, column) in columns[..left].iter_mut().enumerate() {
        *column = std::array::from_fn(|row| (0..count).map(|k| old[k][row] * turn[k][col]).sum());
    }
    Ok(left)
}

/// `vector` at length one with a scalar component that is not negative, or
/// `None` when it is not longer than `shortest`.
fn unit(vector: [f64; 4], shortest: f64) -> Option<[f64; 4]> {
    let square: f64 = vector.iter().map(|component| component * component).sum();
    let length = square.sqrt();
    let signed = if vector[0] < 0.0 { -length } else { length };
    (length.is_finite() && length > shortest).then(|| vector.map(|component| component / signed))
}

fn rotation_of(quaternion: [f64; 4]) -> [[f64; 3]; 3] {
    let [q0, q1, q2, q3] = quaternion;
    [
        [
            q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3,
            2.0 * (q1 * q2 - q0 * q3),
            2.0 * (q1 * q3 + q0 * q2),
        ],
        [
            2.0 * (q1 * q2 + q0 * q3),
            q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3,
            2.0 * (q2 * q3 - q0 * q1),
        ],
        [
            2.0 * (q1 * q3 - q0 * q2),
            2.0 * (q2 * q3 + q0 * q1),
            q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3,
        ],
    ]
}

#[cfg(test)]
#[path = "tests_superpose.rs"]
mod tests;
