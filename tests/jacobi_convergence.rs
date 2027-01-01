//! Cyclic Jacobi on matrices whose repeated eigenvalues sit in scattered rows.

use ndarray::{Array1, Array2, ArrayView1};
use rgmin::{Control, HessianOracle, Method, NewtonKind, Solver};

/// Rows of the first size are `0` in the pattern, rows of the second are `1`.
const GRADED: &str = "101011110101010101110101010111111";
const GRADED_SIZES: [f64; 2] = [0.0041107280448004655, 0.017576833004021943];
const SADDLE: &str = "111110111001111100001000110001111001100000001111010111001010";
const SADDLE_SIZES: [f64; 2] = [0.028568361644003767, 1.0];

fn row_sizes(pattern: &str, sizes: [f64; 2]) -> Vec<f64> {
    pattern
        .bytes()
        .map(|b| sizes[usize::from(b == b'1')])
        .collect()
}

/// `D H D` for the diagonal `D` of `sizes` and an `H` with a unit diagonal and
/// `coupling` everywhere else.
fn equally_coupled(sizes: &[f64], coupling: f64) -> Vec<f64> {
    let n = sizes.len();
    (0..n * n)
        .map(|k| {
            let (i, j) = (k / n, k % n);
            sizes[i] * sizes[j] * if i == j { 1.0 } else { coupling }
        })
        .collect()
}

/// Ascending eigenvalues of [`equally_coupled`] for two sizes. A vector within
/// one group whose entries sum to zero belongs to `(1 - c) d^2`. The two sums
/// over the groups leave a 2 by 2 matrix.
fn two_group_spectrum(pattern: &str, sizes: [f64; 2], c: f64) -> Vec<f64> {
    let ones = pattern.bytes().filter(|&b| b == b'1').count();
    let counts = [pattern.len() - ones, ones];
    let mut values = Vec::new();
    let mut diagonal = [0.0; 2];
    for g in 0..2 {
        let square = sizes[g] * sizes[g];
        values.extend(std::iter::repeat_n((1.0 - c) * square, counts[g] - 1));
        diagonal[g] = square * (1.0 + (counts[g] - 1) as f64 * c);
    }
    let coupling = c * sizes[0] * sizes[1] * ((counts[0] * counts[1]) as f64).sqrt();
    let half = 0.5 * (diagonal[0] + diagonal[1]);
    let top = half + (0.5 * (diagonal[0] - diagonal[1])).hypot(coupling);
    values.push(top);
    values.push((diagonal[0] * diagonal[1] - coupling * coupling) / top);
    values.sort_by(f64::total_cmp);
    values
}

#[test]
fn repeated_eigenvalues_of_a_graded_matrix_keep_their_digits() {
    let a = equally_coupled(&row_sizes(GRADED, GRADED_SIZES), 0.5);
    let found = rgmin::symmetric_eigh(&a, GRADED.len()).expect("every eigenvalue");
    let exact = two_group_spectrum(GRADED, GRADED_SIZES, 0.5);
    for (value, exact) in found.values.iter().zip(&exact) {
        let error = (value - exact).abs() / exact;
        assert!(error < 2e-14, "{value:e} for {exact:e}, off by {error:e}");
    }
    let largest = exact[exact.len() - 1];
    assert!(found.residual_bound < 1e-12 * largest);
    assert!(found.orthogonality_bound < 1e-11);
}

#[test]
fn a_fixed_block_converges_with_the_same_bits() {
    let n = GRADED.len();
    let a = equally_coupled(&row_sizes(GRADED, GRADED_SIZES), 0.5);
    let block: [[f64; 33]; 33] = std::array::from_fn(|i| std::array::from_fn(|j| a[i * n + j]));
    let (values, vectors) = rgmin::jacobi_symmetric_fixed(&block, n).expect("fixed block");
    let general = rgmin::jacobi_symmetric(&a, n).expect("general order");
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&values), bits(&general.values));
    assert_eq!(bits(vectors.as_flattened()), bits(&general.vectors));
}

#[test]
fn rows_of_two_and_three_sizes_converge() {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut draw = |below: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 33) as usize % below
    };
    for trial in 0..40 {
        let n = 50 + draw(11);
        let groups = 2 + trial % 2;
        let levels: Vec<f64> = (0..groups)
            .map(|_| 10f64.powf(-(draw(3000) as f64) / 2000.0))
            .collect();
        let sizes: Vec<f64> = (0..n).map(|_| levels[draw(groups)]).collect();
        let a = equally_coupled(&sizes, 0.5);
        let found = rgmin::symmetric_eigh(&a, n);
        assert!(found.is_ok(), "trial {trial} of order {n}: {found:?}");
        let least = found.unwrap().values[0];
        let square = sizes.iter().map(|d| d * d).fold(f64::INFINITY, f64::min);
        assert!(least >= 0.5 * square * (1.0 - 1e-13), "trial {trial}");
    }
}

#[test]
fn second_order_methods_leave_a_saddle_with_repeated_curvatures() {
    let n = SADDLE.len();
    let hessian = equally_coupled(&row_sizes(SADDLE, SADDLE_SIZES), -0.5);
    let hessian = Array2::from_shape_vec((n, n), hessian).unwrap();
    let product = hessian.clone();
    let quadratic = move |x: ArrayView1<f64>| {
        let g = product.dot(&x);
        (0.5 * x.dot(&g), g)
    };
    let obj = HessianOracle::unbounded(n, quadratic, move |_: ArrayView1<f64>| hessian.clone());
    let control = Control::default().with_gtol(1e-8).with_istep(0.2);
    for (name, method) in [
        ("dogleg", Method::Dogleg),
        ("newton", Method::newton(NewtonKind::Shifted)),
    ] {
        let mut solver = Solver::new(method, control.clone(), n);
        let mut x = Array1::zeros(n);
        let report = solver.step_hess(&obj, &mut x).expect("step");
        assert!(
            report.value < 0.0,
            "{name} stayed on the saddle: {report:?}"
        );
    }
}
