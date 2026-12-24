use rand::{Rng, SeedableRng, rngs::StdRng};
use rgsafemath_core::gamma;

use super::*;
use crate::align_rigid;

/// Roundings between the clouds and a placed point: thirty Jacobi rotations of
/// six roundings, and twelve in an entry of the rotation.
const FIT_ROUNDINGS: usize = 192;

fn random_cloud(rng: &mut StdRng, atoms: usize) -> Vec<f64> {
    (0..3 * atoms)
        .map(|_| rng.random_range(-2.0..2.0))
        .collect()
}

fn random_masses(rng: &mut StdRng, atoms: usize) -> Vec<f64> {
    (0..atoms).map(|_| rng.random_range(1.0..200.0)).collect()
}

fn placed(rotation: &[[f64; 3]; 3], cloud: &[f64]) -> Vec<f64> {
    let place = |point: &[f64; 3]| {
        rotation.map(|row| row[0] * point[0] + row[1] * point[1] + row[2] * point[2])
    };
    triples(cloud).iter().flat_map(place).collect()
}

/// Rotation by `angle` about `axis`, by the formula of Rodrigues.
fn turned(cloud: &[f64], axis: [f64; 3], angle: f64) -> Vec<f64> {
    let length = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let k = axis.map(|component| component / length);
    let (sine, cosine) = angle.sin_cos();
    let turn = |p: &[f64; 3]| {
        let along = (k[0] * p[0] + k[1] * p[1] + k[2] * p[2]) * (1.0 - cosine);
        [
            p[0] * cosine + (k[1] * p[2] - k[2] * p[1]) * sine + k[0] * along,
            p[1] * cosine + (k[2] * p[0] - k[0] * p[2]) * sine + k[1] * along,
            p[2] * cosine + (k[0] * p[1] - k[1] * p[0]) * sine + k[2] * along,
        ]
    };
    triples(cloud).iter().flat_map(turn).collect()
}

fn shifted(cloud: &[f64], shift: [f64; 3]) -> Vec<f64> {
    let mut moved = cloud.to_vec();
    for point in moved.as_chunks_mut::<3>().0 {
        for axis in 0..3 {
            point[axis] += shift[axis];
        }
    }
    moved
}

fn widest(left: &[f64], right: &[f64]) -> f64 {
    assert_eq!(left.len(), right.len());
    let gaps = left.iter().zip(right).map(|(a, b)| (a - b).abs());
    gaps.fold(0.0, f64::max)
}

/// The conditions of a global minimum of the residual over proper rotations.
///
/// With `y = R s`, a turn by `w` changes the residual by
/// `-2 w . sum m y x t` in first order and by
/// `w^T (tr(M) I - sym M) w` in second order, `M = sum m y t^T`. The other
/// stationary rotations differ from the best one by half turns about the axes
/// of `M`, and each of them has a direction of negative curvature.
fn assert_best(name: &str, source: &[f64], target: &[f64], masses: Option<&[f64]>) {
    let rotation = rigid_rotation(source, target, masses).expect(name);
    let total = total_mass(masses, source.len() / 3);
    let (from, _) = centred(source, masses, total);
    let (to, _) = centred(target, masses, total);
    let y = placed(&rotation, &from);
    let mut m = [[0.0; 3]; 3];
    let mut size = 0.0;
    for (atom, (point, goal)) in triples(&y).iter().zip(triples(&to)).enumerate() {
        let mass = mass_of(masses, atom);
        for row in 0..3 {
            for col in 0..3 {
                m[row][col] += mass * point[row] * goal[col];
                size += (mass * point[row] * goal[col]).abs();
            }
        }
    }
    let bound = gamma(FIT_ROUNDINGS + source.len()) * size;
    let torque = [m[1][2] - m[2][1], m[2][0] - m[0][2], m[0][1] - m[1][0]];
    let torque = torque
        .iter()
        .fold(0.0_f64, |top, value| top.max(value.abs()));
    assert!(torque <= bound, "{name}: torque {torque:e} above {bound:e}");
    let trace = m[0][0] + m[1][1] + m[2][2];
    let mut curvature = m.map(|row| row.map(|entry| -entry));
    for (axis, row) in curvature.iter_mut().enumerate() {
        row[axis] += trace;
    }
    let (values, _) = crate::small_eigen::jacobi_symmetric_fixed(&curvature, 3).expect(name);
    assert!(
        values[0] >= -bound,
        "{name}: curvature {values:?} below -{bound:e}"
    );

    let [a, b, c] = rotation;
    let determinant = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0]);
    assert!(
        (determinant - 1.0).abs() <= gamma(64),
        "{name}: determinant {determinant}"
    );
}

#[test]
fn no_turn_lowers_the_residual_of_a_random_fit() {
    let mut rng = StdRng::seed_from_u64(17);
    for atoms in 2..40 {
        let source = random_cloud(&mut rng, atoms);
        let target = random_cloud(&mut rng, atoms);
        let masses = random_masses(&mut rng, atoms);
        assert_best(&format!("{atoms} atoms"), &source, &target, None);
        assert_best(&format!("{atoms} masses"), &source, &target, Some(&masses));
        let mirror: Vec<f64> = source.iter().map(|value| -value).collect();
        assert_best(&format!("{atoms} mirrored"), &mirror, &source, None);
    }
}

#[test]
fn alignment_places_a_cloud_as_its_rotation_says() {
    let mut rng = StdRng::seed_from_u64(18);
    for atoms in 1..40 {
        let source = random_cloud(&mut rng, atoms);
        let target = random_cloud(&mut rng, atoms);
        let masses = random_masses(&mut rng, atoms);
        for table in [None, Some(&masses[..])] {
            let total = total_mass(table, atoms);
            let (about, _) = centred(&source, table, total);
            let (_, centre) = centred(&target, table, total);
            let rotation = rigid_rotation(&source, &target, table).unwrap();
            let goal = shifted(&placed(&rotation, &about), centre);
            let mut aligned = source.clone();
            let distance = align_rigid(&mut aligned, &target, table, [false; 3]);
            let gap = widest(&aligned, &goal);
            assert!(gap <= gamma(8) * 4.0, "{atoms} atoms: {gap:e}");
            let squares: f64 = (0..3 * atoms)
                .map(|i| mass_of(table, i / 3) * (aligned[i] - target[i]).powi(2))
                .sum();
            let expected = (squares / total).sqrt();
            assert!((distance - expected).abs() <= gamma(3 * atoms + 16) * 4.0);
        }
    }
}

#[test]
fn a_shift_does_not_turn_a_cloud_that_leaves_a_rotation_free() {
    let line = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.5, 0.0, 0.0, 4.0, 0.0, 0.0];
    let square = [
        1.0, 1.0, 0.0, 1.0, -1.0, 0.0, -1.0, -1.0, 0.0, -1.0, 1.0, 0.0,
    ];
    let atom = [0.3, -0.4, 0.8];
    for (name, cloud) in [("line", &line[..]), ("square", &square), ("atom", &atom)] {
        let reference = turned(cloud, [2.0, -1.0, 0.5], 4.0);
        let moved = shifted(&reference, [0.4, -0.7, 0.2]);
        let rotation = rigid_rotation(&moved, &reference, None).unwrap();
        // A product of quaternions that is the identity rounds within gamma_8.
        let gap = widest(rotation.as_flattened(), IDENTITY.as_flattened());
        assert!(gap <= gamma(8), "{name}: {rotation:?}");
        let mut aligned = moved;
        align_rigid(&mut aligned, &reference, None, [false; 3]);
        let gap = widest(&aligned, &reference);
        assert!(gap <= gamma(16) * 4.0, "{name} moved by {gap:e}");
    }
}

/// Bends of a chain that leave two rotations a half turn about the chain apart.
/// The two largest eigenvalues of the matrix are within `NEAR_TIE` for each.
const SMALL_BENDS: [f64; 9] = [
    1.0e-2, 1.0e-4, 1.0e-6, 1.0e-8, 1.0e-10, 1.0e-12, 1.0e-14, 1.0e-16, 0.0,
];

/// The least residual is zero and the one a half turn away is
/// `r^2 = 8 b^2 / 3`. The Gram matrix is off by `e (2 r + e)` with
/// `e = γ_16 sqrt(18)`, so the angle about the chain is off by
/// `2 e (2 r + e) / r^2`, and that takes the middle atom, `2 b / 3` from the
/// axis, `7 γ_16` away. With `b` below `12 γ_16` the two residuals are within
/// rounding, and a turn moves no atom by more than `4 b / 3 = 16 γ_16`. The axis
/// comes out of the matrix, whose other eigenvalues are twice its size away:
/// at 1.5 from the centre that is `1.5 γ_192`. No part grows as the bend falls.
#[test]
fn a_chain_with_a_small_bend_is_turned_about_its_axis() {
    let bound = 3.0 * gamma(FIT_ROUNDINGS);
    for bend in SMALL_BENDS {
        let chain = [-1.5, 0.0, 0.0, 0.0, bend, 0.0, 1.5, 0.0, 0.0];
        let target = turned(&chain, [1.0, 0.0, 0.0], 2.5);
        let rotation = rigid_rotation(&chain, &target, None).unwrap();
        let (source, _) = centred(&chain, None, 3.0);
        let (goal, _) = centred(&target, None, 3.0);
        let off = widest(&placed(&rotation, &source), &goal);
        assert!(off <= bound, "off by {off:e} with a bend of {bend:e}");
    }
}

/// The clouds differ by a shift, so the identity fits to within its rounding.
/// The bound is the one of the turned chain, for a chain of the same length.
#[test]
fn a_shifted_chain_with_a_small_bend_keeps_its_atoms() {
    let mut rng = StdRng::seed_from_u64(21);
    let bound = 3.0 * gamma(FIT_ROUNDINGS);
    for bend in SMALL_BENDS {
        for _ in 0..200 {
            let chain = [
                -1.5, 0.0, 0.0, -0.5, bend, 0.0, 0.5, 0.0, bend, 1.5, 0.0, 0.0,
            ];
            let axis = std::array::from_fn(|_| rng.random_range(-1.0..1.0));
            let reference = turned(&chain, axis, rng.random_range(0.0..6.0));
            let shift = std::array::from_fn(|_| rng.random_range(-1.0..1.0));
            let mut aligned = shifted(&reference, shift);
            let distance = align_rigid(&mut aligned, &reference, None, [false; 3]);
            let gap = widest(&aligned, &reference);
            assert!(gap <= bound, "off by {gap:e} with a bend of {bend:e}");
            assert!(distance <= bound, "distance {distance:e} at {bend:e}");
        }
    }
}

/// Mass-weighted coordinates about the centre of mass do not add up to zero.
#[test]
fn a_fit_about_the_origin_leaves_the_clouds_where_they_are() {
    let mut rng = StdRng::seed_from_u64(22);
    for atoms in 3..20 {
        let masses = random_masses(&mut rng, atoms);
        let total = total_mass(Some(&masses), atoms);
        let weighted = |cloud: &[f64]| -> Vec<f64> {
            let (about, _) = centred(cloud, Some(&masses), total);
            let entries = about.iter().enumerate();
            entries.map(|(i, x)| masses[i / 3].sqrt() * x).collect()
        };
        let source = random_cloud(&mut rng, atoms);
        let target = random_cloud(&mut rng, atoms);
        let (from, to) = (weighted(&source), weighted(&target));
        let about_origin = rotation_about_origin(&from, &to, None).unwrap();
        let with_masses = rigid_rotation(&source, &target, Some(&masses)).unwrap();
        // A quaternion is off by the error of its matrix over the distance of
        // the two largest eigenvalues, and an entry of the rotation by
        // `2 sqrt(2)` times that. There are two rotations.
        let horn = horn_matrix(&from, &to, None);
        let (values, _) = crate::small_eigen::jacobi_symmetric_fixed(&horn, 4).unwrap();
        let size = |cloud: &[f64]| cloud.iter().map(|x| x * x).sum::<f64>().sqrt();
        let relative = (values[3] - values[2]) / (size(&from) * size(&to));
        let bound = 6.0 * gamma(FIT_ROUNDINGS) / relative;
        let gap = widest(about_origin.as_flattened(), with_masses.as_flattened());
        assert!(gap <= bound, "{atoms} atoms: {gap:e} above {bound:e}");
        let centred_again = rigid_rotation(&from, &to, None).unwrap();
        let other = widest(centred_again.as_flattened(), with_masses.as_flattened());
        assert!(other > 1.0e-6, "{atoms} atoms: {other:e}");
    }
    let point = [1.0, 0.0, 0.0];
    let quarter = rotation_about_origin(&point, &[0.0, 1.0, 0.0], None).unwrap();
    let gap = widest(&placed(&quarter, &point), &[0.0, 1.0, 0.0]);
    assert!(gap <= gamma(FIT_ROUNDINGS), "one point is off by {gap:e}");
    assert_eq!(
        rotation_about_origin(&point, &[0.0; 6], None),
        Err(SuperpositionError::Shape)
    );
}

#[test]
fn a_half_turn_is_found_from_either_end() {
    let mut rng = StdRng::seed_from_u64(19);
    for atoms in 3..20 {
        let source = random_cloud(&mut rng, atoms);
        let axis = [0.3, -0.8, 0.5];
        let target = turned(&source, axis, std::f64::consts::PI);
        for (from, to) in [(&source, &target), (&target, &source)] {
            let quaternion = rigid_quaternion(from, to, None).unwrap();
            assert!(quaternion[0] >= 0.0);
            let rotation = rigid_rotation(from, to, None).unwrap();
            let (from, _) = centred(from, None, atoms as f64);
            let (to, _) = centred(to, None, atoms as f64);
            // A fit without a residual has an angle that is off by the
            // roundoff over the second moments, which are not small here.
            let gap = widest(&placed(&rotation, &from), &to);
            assert!(gap <= gamma(FIT_ROUNDINGS) * 64.0, "{atoms} atoms: {gap:e}");
        }
    }
}

#[test]
fn masses_weight_the_fit() {
    let source = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let target = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0];
    let weighted = rigid_rotation(&source, &target, Some(&[1.0, 1.0, 0.0])).unwrap();
    let pair = rigid_rotation(&source[..6], &target[..6], None).unwrap();
    let plain = rigid_rotation(&source, &target, None).unwrap();
    let bound = gamma(16);
    let gap = widest(weighted.as_flattened(), pair.as_flattened());
    assert!(gap <= bound, "a massless atom moved the fit by {gap:e}");
    assert!(widest(plain.as_flattened(), pair.as_flattened()) > 0.1);
}

#[test]
fn unusable_input_is_refused_by_name() {
    let source = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let refusal = |masses: &[f64]| rigid_rotation(&source, &source, Some(masses)).unwrap_err();
    assert_eq!(
        refusal(&[1.0, -1.0, 1.0]),
        SuperpositionError::Mass { index: 1 }
    );
    assert_eq!(
        refusal(&[1.0, 1.0, f64::NAN]),
        SuperpositionError::Mass { index: 2 }
    );
    assert_eq!(refusal(&[1.0, 1.0]), SuperpositionError::Mass { index: 3 });
    assert_eq!(
        rigid_rotation(&[0.0; 3], &[0.0; 6], None),
        Err(SuperpositionError::Shape)
    );
    assert_eq!(
        rigid_rotation(&[f64::NAN, 0.0, 0.0], &[0.0; 3], None),
        Err(SuperpositionError::NotFinite)
    );
    assert_eq!(rigid_rotation(&[], &[], None), Ok(IDENTITY));
}

/// Three points on a line and a bent neighbour: every turn about the line has
/// the same residual, and two evaluations of it differ by one unit in the last
/// place.
#[test]
fn rounding_of_the_residual_does_not_split_a_tie() {
    let source = [
        -0.8980165111456698,
        0.25499511404106096,
        -0.06299199228762993,
        0.10116490312698719,
        0.21743659675634533,
        -0.05824367023320346,
        0.7968516080186826,
        -0.4724317107974062,
        0.12123566252083338,
    ];
    let target = [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let quaternion = rigid_quaternion(&source, &target, None).unwrap();
    assert!(quaternion[1].abs() <= gamma(8), "twist {:e}", quaternion[1]);
    let scale = 1.0e-10;
    let rounded =
        |cloud: &[f64]| -> Vec<f64> { cloud.iter().map(|value| (value * scale) / scale).collect() };
    let again = rigid_quaternion(&rounded(&source), &rounded(&target), None).unwrap();
    let gap = widest(&quaternion, &again);
    assert!(
        gap <= gamma(8),
        "one rounding of the input moved it by {gap:e}"
    );
}

fn horn_spectrum(source: &[f64], target: &[f64]) -> ([f64; 4], [[f64; 4]; 4]) {
    let horn = horn_matrix(source, target, None);
    crate::small_eigen::jacobi_symmetric_fixed(&horn, 4).unwrap()
}

#[test]
fn a_spectrum_of_the_caller_gives_the_quaternion_of_the_fit() {
    let mut rng = StdRng::seed_from_u64(20);
    for atoms in 1..12 {
        let (source, _) = centred(&random_cloud(&mut rng, atoms), None, atoms as f64);
        let (target, _) = centred(&random_cloud(&mut rng, atoms), None, atoms as f64);
        let (values, vectors) = horn_spectrum(&source, &target);
        let own = quaternion_from_spectrum(&values, &vectors, 1.0e-10).unwrap();
        let fitted = fit_about_origin(&source, &target, None).unwrap().quaternion;
        // Two atoms leave the turn about their line free. The fit takes another
        // basis of the same span there.
        let bound = if atoms == 2 {
            gamma(FIT_ROUNDINGS)
        } else {
            0.0
        };
        let gap = widest(&own, &fitted);
        assert!(gap <= bound, "{atoms} atoms: {gap:e}");
    }
    let nothing = [[0.0; 4]; 4];
    assert_eq!(
        quaternion_from_spectrum(&[0.0; 4], &nothing, 0.0),
        Ok([1.0, 0.0, 0.0, 0.0])
    );
    let mut vectors = nothing;
    vectors[2][3] = f64::NAN;
    assert_eq!(
        quaternion_from_spectrum(&[1.0; 4], &vectors, 0.0),
        Err(SuperpositionError::NotFinite)
    );
}

/// A path through a straight chain changes the side of the bend. Below the tie
/// of the caller the chain keeps its turn about the axis there, and the
/// quaternion moves with the bend. Its best fit turns by half a turn.
#[test]
fn a_bend_below_the_tie_of_the_caller_does_not_turn_the_chain() {
    let chain = |bend: f64, unit: f64| {
        let cloud = [-0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8, bend, 0.0];
        centred(&cloud.map(|value| value * unit), None, 3.0).0
    };
    let bend = 1.0e-11;
    for unit in [1.0e-6, 1.0, 1.0e6] {
        let target = chain(0.6, unit);
        let quaternion = |bend: f64, tie: f64| {
            let (values, vectors) = horn_spectrum(&chain(bend, unit), &target);
            quaternion_from_spectrum(&values, &vectors, tie).unwrap()
        };
        let straight = quaternion(0.0, 1.0e-10);
        // The bend changes the Horn matrix by 0.9 of itself, and the other two
        // eigenvalues are 2.7 away. The two columns turn by 0.33 of the bend,
        // and so does the projection of the identity on them, of length 0.98.
        for side in [bend, -bend] {
            let gap = widest(&quaternion(side, 1.0e-10), &straight);
            assert!(
                gap <= 0.34 * bend + gamma(FIT_ROUNDINGS),
                "{side:e}: {gap:e}"
            );
        }
        let fitted = rigid_quaternion(&chain(-bend, unit), &target, None).unwrap();
        assert!(fitted[0] < 1.0e-3 && fitted[1].abs() > 0.9, "{fitted:?}");
        for tie in [0.0, -1.0, f64::NAN] {
            let turned = quaternion(-bend, tie);
            assert!(turned[0] < 1.0e-3 && turned[1].abs() > 0.9, "{turned:?}");
        }
    }
}
