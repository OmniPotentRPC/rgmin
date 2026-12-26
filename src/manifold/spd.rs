//! Symmetric positive definite matrices, affine-invariant metric.
//!
//! manopt `sympositivedefinitefactory`: an `n x n` point packed
//! row-major as length `n^2`. Tangent vectors are symmetric. Projection
//! is symmetrization. The second-order retraction is
//! `Y = symm(X + U + (1/2) U X^{-1} U)` (Boumal second-order). Transport
//! is projection at the arrival point; on a tangent that is the
//! identity used by the MATLAB factory.
//!
//! The Riemannian gradient is `X * symm(egrad) * X`, the inner product
//! `tr(X^{-1} U X^{-1} V)` and the Hessian the factory's
//! `X symm(ehess) X + symm(U symm(egrad) X)`.
//! A 3N cluster is not this packing. Length must be a square.

use ndarray::{Array1, ArrayView1};
use rgsafemath_core::{SpdFactor, StorageOrder};

use crate::vecops;

use super::Manifold;

/// Affine-invariant SPD cone. Packed row-major, length `n^2`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Spd;

/// Side length if `len` is a positive perfect square.
pub fn side(len: usize) -> Option<usize> {
    matrix_order(len)
}

fn matrix_order(len: usize) -> Option<usize> {
    if len == 0 {
        return None;
    }
    let n = (len as f64).sqrt().round() as usize;
    if n.checked_mul(n) == Some(len) {
        Some(n)
    } else {
        None
    }
}

/// Split a length-n² ambient vector into (n, row-major entries).
pub fn unpack(x: &Array1<f64>) -> Option<(usize, Vec<f64>)> {
    let n = matrix_order(x.len())?;
    Some((n, x.iter().copied().collect()))
}

/// Flatten a row-major n-by-n matrix into the ambient vector.
pub fn pack(n: usize, a: Vec<f64>) -> Array1<f64> {
    assert_eq!(a.len(), n * n, "packed matrix length mismatch");
    Array1::from_vec(a)
}

fn symm(n: usize, a: &[f64]) -> Vec<f64> {
    let mut s = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            s[i * n + j] = 0.5 * (a[i * n + j] + a[j * n + i]);
        }
    }
    s
}

/// Factor of a row-major matrix. A pivot is accepted when it is finite and
/// positive, including when the entries themselves are small.
fn factor_matrix(n: usize, a: &[f64]) -> Option<SpdFactor> {
    SpdFactor::factor(a.to_vec(), n, StorageOrder::RowMajor).ok()
}

/// Shifts for a retraction factor: `0`, then `1e-14`, then that value times
/// four, for 40 attempts.
fn retraction_shifts() -> Vec<f64> {
    let mut shifts = Vec::with_capacity(40);
    let mut ridge = 0.0;
    for _ in 0..40 {
        shifts.push(ridge);
        ridge = if ridge == 0.0 { 1e-14 } else { ridge * 4.0 };
    }
    shifts
}

fn factor_spd(n: usize, x: &[f64]) -> Option<SpdFactor> {
    let xs = symm(n, x);
    let shifts = retraction_shifts();
    SpdFactor::factor_with_shifts(&xs, n, StorageOrder::RowMajor, &shifts).ok()
}

/// Solves `A X = rhs` for `n` row-major right-hand sides.
fn solve_spd(n: usize, factor: &SpdFactor, rhs: &[f64]) -> Option<Vec<f64>> {
    let mut out = rhs.to_vec();
    factor.solve(&mut out, n, StorageOrder::RowMajor).ok()?;
    Some(out)
}

fn matmul(n: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; n * n];
    for j in 0..n {
        let col: Vec<f64> = (0..n).map(|k| b[k * n + j]).collect();
        let col_view = ArrayView1::from(col.as_slice());
        for i in 0..n {
            c[i * n + j] = vecops::dot(ArrayView1::from(&a[i * n..(i + 1) * n]), col_view);
        }
    }
    c
}

/// `true` when the packed matrix is symmetric and Cholesky succeeds.
pub fn is_spd(x: &Array1<f64>) -> bool {
    match unpack(x) {
        Some((n, a)) => is_spd_matrix(n, &a),
        None => false,
    }
}

fn is_spd_matrix(n: usize, a: &[f64]) -> bool {
    for i in 0..n {
        for j in 0..n {
            if (a[i * n + j] - a[j * n + i]).abs() > 1e-10 {
                return false;
            }
        }
    }
    factor_matrix(n, a).is_some()
}

impl Manifold for Spd {
    fn required_dim(&self, n: usize) -> Result<(), usize> {
        if side(n).is_some() { Ok(()) } else { Err(n) }
    }

    fn project(&self, x: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
        let Some((n, eta)) = unpack(v) else {
            return v.clone();
        };
        if x.len() != v.len() {
            return v.clone();
        }
        pack(n, symm(n, &eta))
    }

    fn retract(&self, x: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
        let Some((n, xm)) = unpack(x) else {
            return x + v;
        };
        if v.len() != x.len() {
            return x + v;
        }
        let eta = v.iter().copied().collect::<Vec<_>>();
        let Some(l) = factor_spd(n, &xm) else {
            let fallback: Vec<f64> = x.iter().zip(v.iter()).map(|(a, b)| a + b).collect();
            return pack(n, symm(n, &fallback));
        };
        let Some(z) = solve_spd(n, &l, &eta) else {
            let fallback: Vec<f64> = x.iter().zip(v.iter()).map(|(a, b)| a + b).collect();
            return pack(n, symm(n, &fallback));
        };
        let mid = matmul(n, &eta, &z);
        let mut y_arr = pack(n, xm);
        vecops::axpy(1.0, v.view(), &mut y_arr);
        vecops::axpy(0.5, ArrayView1::from(mid.as_slice()), &mut y_arr);
        let y_flat: Vec<f64> = y_arr.iter().copied().collect();
        pack(n, symm(n, &y_flat))
    }

    fn transport(&self, _x_from: &Array1<f64>, x_to: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
        self.project(x_to, v)
    }

    fn egrad2rgrad(&self, x: &Array1<f64>, egrad: &Array1<f64>) -> Array1<f64> {
        let Some((n, xm)) = unpack(x) else {
            return egrad.clone();
        };
        if egrad.len() != x.len() {
            return egrad.clone();
        }
        let eta: Vec<f64> = egrad.iter().copied().collect();
        let s = symm(n, &eta);
        let xs = matmul(n, &xm, &s);
        let r = matmul(n, &xs, &xm);
        pack(n, symm(n, &r))
    }

    /// `tr(X^{-1} U X^{-1} V)`, the metric of the gradient `X symm(G) X`.
    /// The dot product off the set.
    fn inner(&self, x: &Array1<f64>, u: &Array1<f64>, v: &Array1<f64>) -> f64 {
        let Some((n, xm)) = unpack(x) else {
            return vecops::dot(u.view(), v.view());
        };
        if u.len() != x.len() || v.len() != x.len() {
            return vecops::dot(u.view(), v.view());
        }
        let Some(l) = factor_matrix(n, &xm) else {
            return vecops::dot(u.view(), v.view());
        };
        let uv: Vec<f64> = u.iter().copied().collect();
        let vv: Vec<f64> = v.iter().copied().collect();
        let Some(a) = solve_spd(n, &l, &uv) else {
            return vecops::dot(u.view(), v.view());
        };
        let Some(b) = solve_spd(n, &l, &vv) else {
            return vecops::dot(u.view(), v.view());
        };
        let mut trace = crate::vecops::Acc::new();
        for i in 0..n {
            for j in 0..n {
                trace.add_prod(a[i * n + j], b[j * n + i]);
            }
        }
        trace.value()
    }

    /// manopt's `X symm(ehess) X + symm(U symm(egrad) X)`.
    fn ehess2rhess(
        &self,
        x: &Array1<f64>,
        egrad: &Array1<f64>,
        ehess: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Option<Array1<f64>> {
        let (n, xm) = unpack(x)?;
        if egrad.len() != x.len() || ehess.len() != x.len() || v.len() != x.len() {
            return None;
        }
        let h: Vec<f64> = ehess.iter().copied().collect();
        let g: Vec<f64> = egrad.iter().copied().collect();
        let eta = symm(n, &v.iter().copied().collect::<Vec<_>>());
        let xhx = matmul(n, &matmul(n, &xm, &symm(n, &h)), &xm);
        let ugx = matmul(n, &matmul(n, &eta, &symm(n, &g)), &xm);
        let sum: Vec<f64> = xhx.iter().zip(symm(n, &ugx)).map(|(a, b)| a + b).collect();
        Some(pack(n, symm(n, &sum)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn well_conditioned_matrix_scaled_by_1e_minus_20_keeps_the_solution() {
        // A = 1e-20 * [[2, 0.2], [0.2, 3]], b = A [1, -2]. The solution does
        // not depend on the scale, although the first pivot is 2e-20.
        let scale = 1.0e-20;
        let a_unit = [2.0, 0.2, 0.2, 3.0];
        let x_true = [1.0, -2.0];
        let mut b_unit = [0.0; 2];
        for i in 0..2 {
            for j in 0..2 {
                b_unit[i] += a_unit[i * 2 + j] * x_true[j];
            }
        }
        let a: Vec<f64> = a_unit.iter().map(|v| v * scale).collect();
        let b: Vec<f64> = b_unit.iter().map(|v| v * scale).collect();
        let factor = factor_matrix(2, &a).expect("scaled matrix is positive definite");
        let mut x = b;
        factor
            .solve(&mut x, 1, StorageOrder::RowMajor)
            .expect("solve");
        for i in 0..2 {
            let rel = (x[i] - x_true[i]).abs() / x_true[i].abs();
            assert!(rel <= 1.0e-12, "x={x:?} rel={rel}");
        }
    }

    #[test]
    fn retract_stays_on_the_spd_set() {
        let x = array![2.0, 0.2, 0.2, 3.0];
        let v = array![0.0, 0.15, 0.15, -0.1];
        let y = Spd.retract(&x, &v);
        assert_eq!(y.len(), 4);
        assert!((y[1] - y[2]).abs() < 1e-12, "not symmetric {y:?}");
        assert!(is_spd(&y), "left the SPD set {y:?}");
        assert_eq!(side(y.len()), Some(2));
    }

    #[test]
    fn identity_plus_symmetric_step_matches_closed_form() {
        let x = array![1.0, 0.0, 0.0, 1.0];
        let v = array![0.0, 0.2, 0.2, 0.0];
        let y = Spd.retract(&x, &v);
        // Y = I + U + (1/2) U^2, U = [[0, 0.2], [0.2, 0]]
        assert!((y[0] - 1.02).abs() < 1e-12, "{y:?}");
        assert!((y[1] - 0.2).abs() < 1e-12, "{y:?}");
        assert!((y[2] - 0.2).abs() < 1e-12, "{y:?}");
        assert!((y[3] - 1.02).abs() < 1e-12, "{y:?}");
        let (n, ym) = unpack(&y).unwrap();
        assert!(is_spd_matrix(n, &ym));
    }

    #[test]
    fn scalar_spd_stays_positive() {
        let x = array![2.0];
        let v = array![0.4];
        let y = Spd.retract(&x, &v);
        // 2 + 0.4 + 0.5 * 0.4 * (0.4 / 2) = 2.44
        assert!((y[0] - 2.44).abs() < 1e-12, "{y:?}");
        assert!(y[0] > 0.0);
    }

    #[test]
    fn project_is_symmetric() {
        let x = array![1.0, 0.0, 0.0, 2.0];
        let v = array![0.3, 1.0, -0.4, 0.5];
        let t = Spd.project(&x, &v);
        assert!((t[1] - t[2]).abs() < 1e-15);
        assert!((t[1] - 0.3).abs() < 1e-15);
        assert!((t[0] - 0.3).abs() < 1e-15);
        assert!((t[3] - 0.5).abs() < 1e-15);
    }

    #[test]
    fn transport_of_a_tangent_is_itself() {
        let x = array![1.0, 0.1, 0.1, 2.0];
        let y = array![2.0, 0.0, 0.0, 2.0];
        let v = array![0.0, 0.25, 0.25, -0.1];
        let t = Spd.transport(&x, &y, &v);
        for i in 0..4 {
            assert!((t[i] - v[i]).abs() < 1e-15);
        }
    }

    #[test]
    fn three_by_three_stays_spd_not_so3() {
        let x = array![2.0, 0.1, 0.0, 0.1, 3.0, 0.2, 0.0, 0.2, 4.0];
        let v = array![0.0, 0.05, 0.0, 0.05, 0.0, 0.1, 0.0, 0.1, 0.0];
        let y = Spd.retract(&x, &v);
        assert_eq!(y.len(), 9);
        assert!(is_spd(&y), "left the SPD set {y:?}");
        // Not a rotation: Frobenius ||Y||^2 is far from 3.
        let fro2: f64 = y.iter().map(|a| a * a).sum();
        assert!((fro2 - 3.0).abs() > 1.0, "must not be SO(3) {y:?}");
    }

    #[test]
    fn pack_unpack_roundtrip() {
        let x = array![4.0, 1.0, 2.0, 1.0, 5.0, 0.0, 2.0, 0.0, 6.0];
        let (n, m) = unpack(&x).unwrap();
        assert_eq!(n, 3);
        let y = pack(n, m);
        for i in 0..9 {
            assert!((x[i] - y[i]).abs() < 1e-15);
        }
    }

    #[test]
    fn wrong_dim_does_not_shrink() {
        let x = Array1::from_elem(114, 0.1);
        let v = Array1::from_elem(114, 0.01);
        let y = Spd.retract(&x, &v);
        assert_eq!(y.len(), 114);
        assert_eq!(Spd.project(&x, &v).len(), 114);
        assert!(Spd.required_dim(114).is_err());
        assert!(Spd.required_dim(6).is_err());
        assert!(Spd.required_dim(4).is_ok());
        assert!(Spd.required_dim(9).is_ok());
        assert!(Spd.required_dim(1).is_ok());
    }
    #[test]
    fn gradient_and_hessian_match_the_affine_invariant_metric() {
        // f(X) = (1/2) tr(X A X A): egrad = A X A, ehess[U] = A U A.
        let x = array![2.0, 0.3, 0.3, 1.5];
        let a = array![1.0, 0.4, 0.4, 3.0];
        let (n, xm) = unpack(&x).unwrap();
        let am: Vec<f64> = a.to_vec();
        let egrad = pack(n, matmul(n, &matmul(n, &am, &xm), &am));
        let ehess = |u: &Array1<f64>| pack(n, matmul(n, &matmul(n, &am, &u.to_vec()), &am));
        let u = array![0.5, -0.25, -0.25, 0.8];
        let w = array![-0.3, 0.6, 0.6, 0.2];
        let r = Spd.egrad2rgrad(&x, &egrad);
        assert!((Spd.inner(&x, &r, &u) - egrad.dot(&u)).abs() < 1e-12);
        let hu = Spd.ehess2rhess(&x, &egrad, &ehess(&u), &u).unwrap();
        let hw = Spd.ehess2rhess(&x, &egrad, &ehess(&w), &w).unwrap();
        let (left, right) = (Spd.inner(&x, &hu, &w), Spd.inner(&x, &u, &hw));
        assert!((left - right).abs() < 1e-12, "{left} {right}");
    }

    #[test]
    fn egrad2rgrad_is_x_symm_x_not_project() {
        let x = array![2.0, 0.2, 0.2, 3.0];
        let egrad = array![1.0, 2.0, 0.0, 1.0];
        let r = Spd.egrad2rgrad(&x, &egrad);
        // S = [[1, 1], [1, 1]], X S X = [[4.84, 7.04], [7.04, 10.24]]
        assert!((r[0] - 4.84).abs() < 1e-12, "{r:?}");
        assert!((r[1] - 7.04).abs() < 1e-12, "{r:?}");
        assert!((r[2] - 7.04).abs() < 1e-12, "{r:?}");
        assert!((r[3] - 10.24).abs() < 1e-12, "{r:?}");
        let p = Spd.project(&x, &egrad);
        assert!(
            (p[0] - r[0]).abs() > 1.0,
            "rgrad must not be project {p:?} {r:?}"
        );
    }
}
