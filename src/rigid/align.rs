use super::superpose::{IDENTITY, centred, fit_about_origin, mass_of, total_mass};

/// Rotate `mobile` onto `reference` and return the mass-weighted RMSD.
///
/// Any periodic axis skips the rotation and shifts `mobile` by the mean
/// displacement. The host unwraps coordinates before the call. With no
/// periodic axis the rotation is [`rigid_rotation`](crate::rigid_rotation),
/// so clouds that leave a rotation free are not turned about it. A length
/// mismatch returns NaN.
pub fn align_rigid(
    mobile: &mut [f64],
    reference: &[f64],
    masses: Option<&[f64]>,
    pbc: [bool; 3],
) -> f64 {
    let n = mobile.len();
    if n != reference.len() || n < 3 || !n.is_multiple_of(3) {
        return f64::NAN;
    }
    let atoms = n / 3;
    // A table of another length counts as none. A mass that is negative or
    // NaN counts as zero.
    let clamped: Option<Vec<f64>> = masses
        .filter(|table| table.len() == atoms)
        .map(|table| table.iter().map(|mass| mass.max(0.0)).collect());
    let masses = clamped.as_deref();
    let total = total_mass(masses, atoms);
    let (source, _) = centred(mobile, masses, total);
    let (target, centre) = centred(reference, masses, total);
    let rotation = if pbc.contains(&true) {
        IDENTITY
    } else {
        // A fit that fails has no rotation, and the placement is NaN as well.
        fit_about_origin(&source, &target, masses)
            .map_or([[f64::NAN; 3]; 3], |placement| placement.rotation)
    };
    let mut err = crate::vecops::Acc::new();
    for atom in 0..atoms {
        let mass = mass_of(masses, atom);
        let point = [source[3 * atom], source[3 * atom + 1], source[3 * atom + 2]];
        for axis in 0..3 {
            let placed = crate::vecops::dot3(&rotation[axis], &point);
            mobile[3 * atom + axis] = placed + centre[axis];
            let delta = placed - target[3 * atom + axis];
            err.add_prod(mass * delta, delta);
        }
    }
    if total > 0.0 {
        (err.value() / total).max(0.0).sqrt()
    } else {
        0.0
    }
}
