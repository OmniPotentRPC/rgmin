// Copyright (c) rgmin developers

//! Smallest eigenvalue and runtime of Jacobi and tridiagonalization
//! on one family of graded symmetric matrices.
//!
//! Entry `(i, j)` is `d_i H_ij d_j` with `d_i = 2^(-8 i)`, `H_ii = 1`
//! and `H_ij = 1/2` otherwise. Orders are 3, 6, 12, 30 and 60.
//! One untimed call warms each solver. The printed time is the mean
//! of the repeats that follow.

use std::hint::black_box;
use std::time::Instant;

use rgmin::{jacobi_symmetric, symmetric_tridiagonalized};

fn power_of_two(exp: i32) -> f64 {
    let field = exp + (f64::MAX_EXP - 1);
    f64::from_bits((field as u64) << 52)
}

fn graded(n: usize) -> Vec<f64> {
    const STRIDE: i32 = 8;
    let scale: Vec<f64> = (0..n).map(|i| power_of_two(-STRIDE * i as i32)).collect();
    let mut matrix = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let weight = if i == j { 1.0 } else { 0.5 };
            matrix[i * n + j] = scale[i] * weight * scale[j];
        }
    }
    matrix
}

fn repeats_for(n: usize) -> u32 {
    if n <= 12 {
        200
    } else if n <= 30 {
        20
    } else {
        3
    }
}

fn time_smallest(n: usize, matrix: &[f64], jacobi: bool) -> (f64, u128, u32) {
    let repeats = repeats_for(n);
    let once = |matrix: &[f64]| {
        if jacobi {
            jacobi_symmetric(matrix, n).expect("jacobi").values[0]
        } else {
            symmetric_tridiagonalized(matrix, n)
                .expect("tridiagonalization")
                .values[0]
        }
    };
    let _ = black_box(once(matrix));
    let start = Instant::now();
    let mut smallest = 0.0;
    for _ in 0..repeats {
        smallest = black_box(once(matrix));
    }
    let nanos = start.elapsed().as_nanos() / u128::from(repeats);
    (smallest, nanos, repeats)
}

fn main() {
    for n in [3usize, 6, 12, 30, 60] {
        let matrix = graded(n);
        for jacobi in [true, false] {
            let (smallest, nanos, repeats) = time_smallest(n, &matrix, jacobi);
            let name = if jacobi { "jacobi" } else { "tridiag" };
            println!("{n} {name} {smallest:?} {nanos} {repeats}");
        }
    }
}
