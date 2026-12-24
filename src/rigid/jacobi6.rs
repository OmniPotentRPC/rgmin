/// Eigenpairs of the leading `n` by `n` block of a symmetric matrix, the
/// vectors as columns.
///
/// A block with an entry that is not finite has no spectrum. Every value and
/// every vector is NaN then, so the columns that `freeze_nullspace` builds
/// from them carry NaN into the projection of the free coordinates, as a
/// coordinate that is not finite does when no atom is pinned.
fn jacobi6(matrix: [[f64; 6]; 6], n: usize) -> ([f64; 6], [[f64; 6]; 6]) {
    crate::small_eigen::jacobi_symmetric_fixed(&matrix, n)
        .unwrap_or(([f64::NAN; 6], [[f64::NAN; 6]; 6]))
}
