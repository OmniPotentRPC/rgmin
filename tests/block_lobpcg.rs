//! `try_block_lobpcg`: absolute residual, carried direction, reused images.

use std::cell::Cell;
use std::error::Error as StdError;
use std::fmt;

use ndarray::{Array1, Array2, ArrayView1};

use rgmin::{
    BlockLobpcg, BlockLobpcgOptions, BlockResidualStop, BlockRitzProducts, Error, TryApplyHessian,
    try_block_lobpcg, try_lowest_eigenpairs,
};

#[derive(Debug)]
struct Boom;

impl fmt::Display for Boom {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("boom")
    }
}

impl StdError for Boom {}

struct Op {
    n: usize,
    diag: Vec<f64>,
    off: f64,
    scale: f64,
    calls: Cell<usize>,
    fail_at: Option<usize>,
}

impl Op {
    fn diagonal(diag: Vec<f64>) -> Self {
        let n = diag.len();
        Self {
            n,
            diag,
            off: 0.0,
            scale: 1.0,
            calls: Cell::new(0),
            fail_at: None,
        }
    }

    fn tridiag(n: usize, scale: f64, off: f64) -> Self {
        let diag = (0..n).map(|i| -1.7 + 0.37 * i as f64).collect();
        Self {
            n,
            diag,
            off,
            scale,
            calls: Cell::new(0),
            fail_at: None,
        }
    }

    fn reset(&self) {
        self.calls.set(0);
    }
}

impl TryApplyHessian for Op {
    type Error = Boom;

    fn try_apply_hessian(
        &self,
        _x: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> Result<Array1<f64>, Boom> {
        let call = self.calls.get() + 1;
        self.calls.set(call);
        if self.fail_at == Some(call) {
            return Err(Boom);
        }
        let mut out = Array1::zeros(self.n);
        for i in 0..self.n {
            out[i] = self.scale * self.diag[i] * v[i];
            if i > 0 {
                let couple = self.scale * self.off;
                out[i] += couple * v[i - 1];
                out[i - 1] += couple * v[i];
            }
        }
        Ok(out)
    }
}

fn mixed_seed(n: usize, k: usize) -> Array2<f64> {
    Array2::from_shape_fn((n, k), |(i, j)| {
        let raw = ((i * 17 + j * 29 + 3) % 23) as f64 - 11.0;
        if i == j { raw + 2.5 } else { raw * 0.15 }
    })
}

fn geometry(n: usize) -> Array1<f64> {
    Array1::zeros(n)
}

fn bits_match(found: &BlockLobpcg, plain_pairs: &rgmin::Eigenpairs) {
    assert_eq!(found.eigenpairs.actions, plain_pairs.actions);
    assert_eq!(found.eigenpairs.iterations, plain_pairs.iterations);
    for (left, right) in found.eigenpairs.pairs.iter().zip(&plain_pairs.pairs) {
        assert_eq!(left.value.to_bits(), right.value.to_bits());
        assert_eq!(left.residual.to_bits(), right.residual.to_bits());
        assert_eq!(left.converged, right.converged);
        assert!(
            left.vector
                .iter()
                .zip(right.vector.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}

#[test]
fn defaults_match_try_lowest_eigenpairs_bit_for_bit() {
    let op = Op::tridiag(12, 1.0, 0.2);
    let x = geometry(12);
    let seed = mixed_seed(12, 3);
    let plain = try_lowest_eigenpairs(&op, x.view(), seed.view(), 1e-8, 6).unwrap();
    let calls = op.calls.get();
    op.reset();
    let found = try_block_lobpcg(
        &op,
        x.view(),
        seed.view(),
        &BlockLobpcgOptions::new(1e-8, 6),
    )
    .unwrap();
    bits_match(&found, &plain);
    assert_eq!(op.calls.get(), found.eigenpairs.actions);
    assert_eq!(found.eigenpairs.actions, calls);
}

#[test]
fn absolute_zero_is_accepted_and_relative_zero_is_refused() {
    let op = Op::diagonal(vec![1.0, 2.0, 4.0]);
    let x = geometry(3);
    let seed = Array2::eye(3);
    let seed = seed.slice(ndarray::s![.., ..2]).to_owned();
    let err =
        try_block_lobpcg(&op, x.view(), seed.view(), &BlockLobpcgOptions::new(0.0, 4)).unwrap_err();
    assert!(matches!(err, Error::EigenInput { .. }), "{err}");
    assert_eq!(op.calls.get(), 0);
    op.reset();
    let found = try_block_lobpcg(
        &op,
        x.view(),
        seed.view(),
        &BlockLobpcgOptions::new(0.0, 4).with_stop(BlockResidualStop::Absolute),
    )
    .unwrap();
    assert!(found.eigenpairs.pairs.iter().all(|pair| pair.converged));
    assert!(found.direction.is_none());
    assert_eq!(found.eigenpairs.actions, 2);
    assert_eq!(op.calls.get(), 2);
}

#[test]
fn bad_direction_is_refused_before_a_product() {
    let op = Op::diagonal(vec![1.0, 2.0, 3.0]);
    let x = geometry(3);
    let seed = mixed_seed(3, 2);
    let short = Array2::zeros((2, 1));
    let err = try_block_lobpcg(
        &op,
        x.view(),
        seed.view(),
        &BlockLobpcgOptions::new(1e-8, 4).with_direction(short),
    )
    .unwrap_err();
    assert!(err.to_string().contains("conjugate"), "{err}");
    assert_eq!(op.calls.get(), 0);

    let mut nan = Array2::ones((3, 1));
    nan[(0, 0)] = f64::NAN;
    let err = try_block_lobpcg(
        &op,
        x.view(),
        seed.view(),
        &BlockLobpcgOptions::new(1e-8, 4).with_direction(nan),
    )
    .unwrap_err();
    assert!(matches!(err, Error::EigenInput { .. }), "{err}");
    assert_eq!(op.calls.get(), 0);

    let wide = Array2::ones((3, 3));
    let err = try_block_lobpcg(
        &op,
        x.view(),
        seed.view(),
        &BlockLobpcgOptions::new(1e-8, 4).with_direction(wide),
    )
    .unwrap_err();
    assert!(err.to_string().contains("wider"), "{err}");
    assert_eq!(op.calls.get(), 0);
}

#[test]
fn a_converged_seed_does_not_touch_the_incoming_direction() {
    let op = Op::diagonal(vec![1.0, 2.0, 4.0]);
    let x = geometry(3);
    let mut seed = Array2::zeros((3, 2));
    seed[(0, 0)] = 1.0;
    seed[(1, 1)] = 1.0;
    let direction = Array2::ones((3, 2));
    let found = try_block_lobpcg(
        &op,
        x.view(),
        seed.view(),
        &BlockLobpcgOptions::new(1e-8, 8)
            .with_stop(BlockResidualStop::Absolute)
            .with_direction(direction),
    )
    .unwrap();
    assert!(found.eigenpairs.pairs.iter().all(|pair| pair.converged));
    assert!(found.direction.is_none());
    assert_eq!(found.eigenpairs.actions, 2);
    assert_eq!(op.calls.get(), 2);
}

#[test]
fn a_capped_solve_returns_a_direction_and_a_converged_solve_does_not() {
    let op = Op::tridiag(9, 1.0, 0.25);
    let x = geometry(9);
    let seed = mixed_seed(9, 2);
    let capped = try_block_lobpcg(
        &op,
        x.view(),
        seed.view(),
        &BlockLobpcgOptions::new(1e-14, 1).with_stop(BlockResidualStop::Absolute),
    )
    .unwrap();
    assert!(
        capped.eigenpairs.pairs.iter().any(|pair| !pair.converged),
        "cap residual {:?}",
        capped
            .eigenpairs
            .pairs
            .iter()
            .map(|pair| pair.residual)
            .collect::<Vec<_>>()
    );
    let direction = capped.direction.expect("a capped solve keeps a direction");
    assert_eq!(direction.nrows(), 9);
    assert!(direction.ncols() >= 1 && direction.ncols() <= 2);
    assert!(direction.iter().all(|value| value.is_finite()));
    assert_eq!(op.calls.get(), capped.eigenpairs.actions);

    op.reset();
    let done = try_block_lobpcg(
        &op,
        x.view(),
        seed.view(),
        &BlockLobpcgOptions::new(1e-8, 40).with_stop(BlockResidualStop::Absolute),
    )
    .unwrap();
    assert!(done.eigenpairs.pairs.iter().all(|pair| pair.converged));
    assert!(done.direction.is_none());
}

#[test]
fn reused_images_skip_the_repeated_ritz_product() {
    let op = Op::tridiag(6, 1.0, 0.2);
    let x = geometry(6);
    let seed = mixed_seed(6, 2);
    let refresh = try_block_lobpcg(
        &op,
        x.view(),
        seed.view(),
        &BlockLobpcgOptions::new(1e-14, 1).with_stop(BlockResidualStop::Absolute),
    )
    .unwrap();
    let refresh_calls = op.calls.get();
    op.reset();
    let reuse = try_block_lobpcg(
        &op,
        x.view(),
        seed.view(),
        &BlockLobpcgOptions::new(1e-14, 1)
            .with_stop(BlockResidualStop::Absolute)
            .with_ritz_products(BlockRitzProducts::Reuse),
    )
    .unwrap();
    assert_eq!(refresh.eigenpairs.iterations, 1);
    assert_eq!(reuse.eigenpairs.iterations, 1);
    assert_eq!(refresh_calls, refresh.eigenpairs.actions);
    assert_eq!(op.calls.get(), reuse.eigenpairs.actions);
    assert!(
        reuse.eigenpairs.actions < refresh.eigenpairs.actions,
        "reuse {} refresh {}",
        reuse.eigenpairs.actions,
        refresh.eigenpairs.actions
    );
    assert_eq!(
        refresh.eigenpairs.actions - reuse.eigenpairs.actions,
        2,
        "the saved products are the second pass over the Ritz block"
    );
}

#[test]
fn reuse_on_a_symmetric_product_reaches_the_same_pairs() {
    let op = Op::tridiag(10, 1.0, 0.15);
    let x = geometry(10);
    let seed = mixed_seed(10, 3);
    let refresh = try_block_lobpcg(
        &op,
        x.view(),
        seed.view(),
        &BlockLobpcgOptions::new(1e-8, 30).with_stop(BlockResidualStop::Absolute),
    )
    .unwrap();
    op.reset();
    let reuse = try_block_lobpcg(
        &op,
        x.view(),
        seed.view(),
        &BlockLobpcgOptions::new(1e-8, 30)
            .with_stop(BlockResidualStop::Absolute)
            .with_ritz_products(BlockRitzProducts::Reuse),
    )
    .unwrap();
    assert!(refresh.eigenpairs.pairs.iter().all(|pair| pair.converged));
    assert!(reuse.eigenpairs.pairs.iter().all(|pair| pair.converged));
    assert!(reuse.eigenpairs.actions < refresh.eigenpairs.actions);
    for (left, right) in refresh.eigenpairs.pairs.iter().zip(&reuse.eigenpairs.pairs) {
        assert!(
            (left.value - right.value).abs() < 1e-6,
            "{} vs {}",
            left.value,
            right.value
        );
        let overlap = left
            .vector
            .iter()
            .zip(right.vector.iter())
            .map(|(a, b)| a * b)
            .sum::<f64>()
            .abs();
        assert!(overlap > 1.0 - 1e-6, "overlap {overlap}");
    }
}

#[test]
fn a_large_spectrum_keeps_the_absolute_residual() {
    // One contaminated basis vector. Its Rayleigh residual sits above `tol`
    // and under `tol (1 + |theta|)` for an eigenvalue near 1e6.
    let op = Op::diagonal(vec![1.0e6, 2.0e6, 3.0e6, 4.0e6]);
    let x = geometry(4);
    let mut seed = Array2::zeros((4, 1));
    seed[(0, 0)] = 1.0;
    seed[(1, 0)] = 1.0e-3;
    let tol = 1.0e-2;
    let relative =
        try_block_lobpcg(&op, x.view(), seed.view(), &BlockLobpcgOptions::new(tol, 8)).unwrap();
    op.reset();
    let absolute = try_block_lobpcg(
        &op,
        x.view(),
        seed.view(),
        &BlockLobpcgOptions::new(tol, 8).with_stop(BlockResidualStop::Absolute),
    )
    .unwrap();
    assert_eq!(relative.eigenpairs.iterations, 0);
    assert!(relative.eigenpairs.pairs.iter().all(|pair| pair.converged));
    let relative_residual = relative.eigenpairs.pairs[0].residual;
    assert!(
        relative_residual > tol,
        "relative residual {relative_residual} should miss the absolute stop"
    );
    assert!(absolute.eigenpairs.pairs.iter().all(|pair| pair.converged));
    assert!(absolute.eigenpairs.pairs[0].residual <= tol);
    assert!(absolute.eigenpairs.actions > relative.eigenpairs.actions);
}

#[test]
fn the_first_failed_product_ends_the_solve() {
    let mut op = Op::tridiag(5, 1.0, 0.1);
    op.fail_at = Some(3);
    let x = geometry(5);
    let seed = mixed_seed(5, 2);
    let err = try_block_lobpcg(
        &op,
        x.view(),
        seed.view(),
        &BlockLobpcgOptions::new(1e-10, 6).with_stop(BlockResidualStop::Absolute),
    )
    .unwrap_err();
    assert!(matches!(err, Error::Host(_)), "{err}");
    assert_eq!(op.calls.get(), 3);
}

struct Chain {
    products: usize,
    residual: f64,
}

fn run_chain(op: &Op, k: usize, cap: usize, tol: f64, carry: bool, reuse: bool) -> Chain {
    let n = op.n;
    let mut seed = mixed_seed(n, k);
    let mut direction: Option<Array2<f64>> = None;
    let mut products = 0usize;
    let mut residual = f64::MAX;
    for _ in 0..24 {
        let mut options = BlockLobpcgOptions::new(tol, cap).with_stop(BlockResidualStop::Absolute);
        if reuse {
            options = options.with_ritz_products(BlockRitzProducts::Reuse);
        }
        if carry && let Some(incoming) = direction.clone() {
            options = options.with_direction(incoming);
        }
        op.reset();
        let found = try_block_lobpcg(op, geometry(n).view(), seed.view(), &options).unwrap();
        products += found.eigenpairs.actions;
        assert_eq!(op.calls.get(), found.eigenpairs.actions);
        residual = found
            .eigenpairs
            .pairs
            .iter()
            .map(|pair| pair.residual)
            .fold(0.0, f64::max);
        let mut next = Array2::zeros((n, k));
        for (column, pair) in found.eigenpairs.pairs.iter().enumerate() {
            next.column_mut(column).assign(&pair.vector);
        }
        seed = next;
        direction = found.direction;
        if residual <= tol {
            break;
        }
    }
    Chain { products, residual }
}

#[test]
fn carrying_the_direction_and_reusing_images_cut_a_capped_chain() {
    let op = Op::tridiag(36, 1.0, 0.2);
    let tol = 1e-8;
    let cap = 4;
    let today = run_chain(&op, 3, cap, tol, false, false);
    let carried = run_chain(&op, 3, cap, tol, true, false);
    let reused = run_chain(&op, 3, cap, tol, false, true);
    let both = run_chain(&op, 3, cap, tol, true, true);
    for arm in [&today, &carried, &reused, &both] {
        assert!(
            arm.residual <= tol,
            "residual {} after {} products",
            arm.residual,
            arm.products
        );
    }
    assert!(
        carried.products < today.products,
        "carry {} today {}",
        carried.products,
        today.products
    );
    assert!(
        reused.products < today.products,
        "reuse {} today {}",
        reused.products,
        today.products
    );
    assert!(
        both.products <= carried.products.min(reused.products),
        "both {} carry {} reuse {}",
        both.products,
        carried.products,
        reused.products
    );
}

#[test]
fn reused_images_match_a_fresh_linear_product() {
    struct Skew {
        n: usize,
        diag: Vec<f64>,
        off: f64,
        skew: f64,
    }
    impl TryApplyHessian for Skew {
        type Error = Boom;
        fn try_apply_hessian(
            &self,
            _x: ArrayView1<f64>,
            v: ArrayView1<f64>,
        ) -> Result<Array1<f64>, Boom> {
            let mut out = Array1::zeros(self.n);
            for i in 0..self.n {
                out[i] = self.diag[i] * v[i];
                if i > 0 {
                    out[i] += self.off * v[i - 1];
                    out[i - 1] += self.off * v[i];
                }
            }
            for i in 0..self.n - 1 {
                out[i] += self.skew * v[i + 1];
                out[i + 1] -= self.skew * v[i];
            }
            Ok(out)
        }
    }
    let n = 16;
    let op = Skew {
        n,
        diag: (0..n).map(|i| -1.2 + 0.31 * i as f64).collect(),
        off: 0.2,
        skew: 1.0e-3,
    };
    let seed = mixed_seed(n, 3);
    let mut options = BlockLobpcgOptions::new(1e-8, 40)
        .with_stop(BlockResidualStop::Absolute)
        .with_ritz_products(BlockRitzProducts::Reuse);
    let reuse = try_block_lobpcg(&op, geometry(n).view(), seed.view(), &options).unwrap();
    options = BlockLobpcgOptions::new(1e-8, 40).with_stop(BlockResidualStop::Absolute);
    let refresh = try_block_lobpcg(&op, geometry(n).view(), seed.view(), &options).unwrap();
    assert!(reuse.eigenpairs.actions < refresh.eigenpairs.actions);
    for pair in &reuse.eigenpairs.pairs {
        let image = op
            .try_apply_hessian(geometry(n).view(), pair.vector.view())
            .unwrap();
        let mut sum = 0.0_f64;
        for i in 0..n {
            let diff = image[i] - pair.value * pair.vector[i];
            sum += diff * diff;
        }
        let fresh = sum.sqrt();
        assert!(
            (fresh - pair.residual).abs() < 1e-8,
            "fresh {fresh} reported {}",
            pair.residual
        );
    }
}

#[test]
fn one_expansion_of_two_pairs_costs_five_products_or_three() {
    // n = 3, k = 2, one expansion. Refresh pays for the Ritz block twice.
    let op = Op::diagonal(vec![1.0, -2.0, 4.0]);
    let x = geometry(3);
    let mut seed = Array2::zeros((3, 2));
    seed[(0, 0)] = 1.0;
    seed[(1, 0)] = 0.2;
    seed[(1, 1)] = 0.2;
    seed[(2, 1)] = 1.0;
    let refresh = try_block_lobpcg(
        &op,
        x.view(),
        seed.view(),
        &BlockLobpcgOptions::new(1e-14, 1).with_stop(BlockResidualStop::Absolute),
    )
    .unwrap();
    op.reset();
    let reuse = try_block_lobpcg(
        &op,
        x.view(),
        seed.view(),
        &BlockLobpcgOptions::new(1e-14, 1)
            .with_stop(BlockResidualStop::Absolute)
            .with_ritz_products(BlockRitzProducts::Reuse),
    )
    .unwrap();
    assert_eq!(
        refresh.eigenpairs.iterations, 1,
        "refresh {:?}",
        refresh.eigenpairs.actions
    );
    assert_eq!(reuse.eigenpairs.iterations, 1);
    assert_eq!(refresh.eigenpairs.actions, 5, "refresh actions");
    assert_eq!(reuse.eigenpairs.actions, 3, "reuse actions");
}
