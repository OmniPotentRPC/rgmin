//! Bounds on the blocks of an inverse and on the change of a log-determinant,
//! against closed forms and against dense matrices.

use rgmin::slq::sym_eigh;
use rgmin::{
    BunchKaufman, CertificateError, block_inverse_bounds, feedback_logdet_direct,
    feedback_logdet_gate, feedback_logdet_majorant, feedback_logdet_scaled, inverse_residual_bound,
    log_det_change, partitioned_inverse_bounds, signed_block_profile,
};

const U: f64 = 0.5 * f64::EPSILON;

/// Deterministic entries in `[-1, 1)`.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    fn symmetric(&mut self, order: usize, size: f64) -> Vec<f64> {
        let mut a = vec![0.0; order * order];
        for i in 0..order {
            for j in 0..=i {
                let value = size * self.next();
                a[i * order + j] = value;
                a[j * order + i] = value;
            }
        }
        a
    }
}

/// Block `(i, j)` of a row-major matrix of `blocks x blocks` blocks of size `d`.
fn block(a: &[f64], blocks: usize, d: usize, i: usize, j: usize) -> Vec<f64> {
    let order = blocks * d;
    (0..d)
        .flat_map(|r| {
            let start = (i * d + r) * order + j * d;
            a[start..start + d].to_vec()
        })
        .collect()
}

fn singular_values(b: &[f64], d: usize) -> Vec<f64> {
    let mut gram = vec![0.0; d * d];
    for r in 0..d {
        for c in 0..d {
            gram[r * d + c] = (0..d).map(|k| b[k * d + r] * b[k * d + c]).sum();
        }
    }
    let eigen = sym_eigh(&gram, d).expect("a Gram matrix");
    eigen.values.iter().map(|v| v.max(0.0).sqrt()).collect()
}

fn spectral(b: &[f64], d: usize) -> f64 {
    singular_values(b, d).into_iter().fold(0.0, f64::max)
}

fn nuclear(b: &[f64], d: usize) -> f64 {
    singular_values(b, d).iter().sum()
}

fn frobenius(b: &[f64], _d: usize) -> f64 {
    b.iter().map(|v| v * v).sum::<f64>().sqrt()
}

/// One norm per block.
fn table(a: &[f64], blocks: usize, d: usize, norm: impl Fn(&[f64], usize) -> f64) -> Vec<f64> {
    (0..blocks * blocks)
        .map(|k| norm(&block(a, blocks, d, k / blocks, k % blocks), d))
        .collect()
}

/// Smallest eigenvalue of each diagonal block.
fn smallest(a: &[f64], blocks: usize, d: usize) -> Vec<f64> {
    (0..blocks)
        .map(|i| {
            let eigen = sym_eigh(&block(a, blocks, d, i, i), d).expect("symmetric");
            eigen.values.into_iter().fold(f64::MAX, f64::min)
        })
        .collect()
}

/// Inverse of the chain with diagonal `2 cosh(theta)` and couplings `-1`.
fn chain_inverse(n: usize, theta: f64, i: usize, j: usize) -> f64 {
    let (i, j) = (i.min(j) + 1, i.max(j) + 1);
    let s = |k: usize| (k as f64 * theta).sinh();
    s(i) * s(n + 1 - j) / (s(1) * s(n + 1))
}

/// Norm tables of that chain, one block per site.
fn chain(n: usize, theta: f64) -> (Vec<f64>, Vec<f64>) {
    let mut coupling = vec![0.0; n * n];
    for i in 1..n {
        coupling[i * n + i - 1] = 1.0;
        coupling[(i - 1) * n + i] = 1.0;
    }
    (vec![2.0 * theta.cosh(); n], coupling)
}

/// Relative rounding of an entry of the chain inverse. A pivot error shrinks
/// by `exp(-2 theta)` from one row to the next, so each pivot is known to
/// `18 u / (1 - exp(-2 theta))`. An entry collects terms of one sign, each a
/// product of at most `n` pivot ratios, and the closed form takes four `sinh`.
fn chain_rounding(n: usize, theta: f64) -> f64 {
    3.0 * n as f64 * 24.0 * U / -(-2.0 * theta).exp_m1()
}

#[test]
fn the_bounds_are_the_inverse_for_a_chain() {
    for theta in [0.05, 0.4, 2.0] {
        for n in [1_usize, 2, 9, 40] {
            let (diagonal, coupling) = chain(n, theta);
            let bounds = block_inverse_bounds(&diagonal, &coupling).expect("a gap");
            for i in 0..n {
                for j in 0..n {
                    let exact = chain_inverse(n, theta, i, j);
                    let error = (bounds[i * n + j] - exact).abs();
                    assert!(
                        error <= chain_rounding(n, theta) * exact,
                        "theta {theta} n {n} ({i}, {j}): {} vs {exact}",
                        bounds[i * n + j]
                    );
                }
            }
        }
    }
}

#[test]
fn a_partitioned_chain_has_the_bounds_of_the_whole_one() {
    let (total, theta) = (17_usize, 0.3);
    let (diagonal, coupling) = chain(total, theta);
    for m in [1_usize, 4, 16] {
        let n = total - m;
        let part = |rows: std::ops::Range<usize>, columns: std::ops::Range<usize>| -> Vec<f64> {
            rows.flat_map(|i| coupling[i * total..][columns.clone()].to_vec())
                .collect()
        };
        let leading = block_inverse_bounds(&diagonal[..n], &part(0..n, 0..n)).expect("H");
        // The inverse of the Schur complement is a block of the inverse.
        let schur: Vec<f64> = (0..m * m)
            .map(|k| chain_inverse(total, theta, n + k / m, n + k % m))
            .collect();
        let bounds = partitioned_inverse_bounds(&leading, &part(0..n, n..total), &schur, n, m)
            .expect("bounds");
        for i in 0..total {
            for j in 0..total {
                let exact = chain_inverse(total, theta, i, j);
                assert!(
                    (bounds[i * total + j] - exact).abs()
                        <= 2.0 * chain_rounding(total, theta) * exact,
                    "m {m} ({i}, {j}): {} vs {exact}",
                    bounds[i * total + j]
                );
            }
        }
    }
}

/// A random matrix in `blocks` blocks of size `d` whose leading `n` blocks
/// outweigh their couplings and whose other blocks are indefinite.
fn random_matrix(rng: &mut Lcg, blocks: usize, n: usize, d: usize) -> Vec<f64> {
    let order = blocks * d;
    let mut a = rng.symmetric(order, 1.0);
    for i in 0..order {
        let (site, distance) = (i / d, |j: usize| (i / d).abs_diff(j / d));
        for j in 0..order {
            a[i * order + j] *= (-(distance(j) as f64)).exp();
        }
        a[i * order + i] += if site < n {
            3.0 * d as f64
        } else if i % 2 == 0 {
            4.0
        } else {
            -4.0
        };
    }
    a
}

#[test]
fn the_bounds_cover_the_blocks_of_a_random_inverse() {
    let mut rng = Lcg(5);
    let (blocks, n) = (7, 5);
    let m = blocks - n;
    for d in [1, 2, 4] {
        for _ in 0..10 {
            let a = random_matrix(&mut rng, blocks, n, d);
            let order = blocks * d;
            let inverse = BunchKaufman::factor(&a, order)
                .and_then(|f| f.inverse())
                .expect("regular");
            let actual = table(&inverse, blocks, d, spectral);

            let head: Vec<f64> = (0..n * d)
                .flat_map(|i| a[i * order..i * order + n * d].to_vec())
                .collect();
            let floors = smallest(&head, n, d);
            let coupling = table(&head, n, d, spectral);
            let leading = block_inverse_bounds(&floors, &coupling).expect("dominant");
            let head_inverse = BunchKaufman::factor(&head, n * d)
                .and_then(|f| f.inverse())
                .expect("positive definite");
            for (found, bound) in table(&head_inverse, n, d, spectral).iter().zip(&leading) {
                assert!(found <= bound, "d {d}: {found} above {bound}");
            }
            // The smallest eigenvalue of H is not below that of the
            // comparison matrix.
            let mut comparison: Vec<f64> = coupling.iter().map(|c| -c).collect();
            for (i, &floor) in floors.iter().enumerate() {
                comparison[i * n + i] = floor;
            }
            let lowest = |a: &[f64], order: usize| {
                let eigen = sym_eigh(a, order).expect("symmetric");
                eigen.values.into_iter().fold(f64::MAX, f64::min)
            };
            assert!(lowest(&head, n * d) >= lowest(&comparison, n) - 100.0 * U * order as f64);

            let all = table(&a, blocks, d, spectral);
            let mixed: Vec<f64> = (0..n * m)
                .map(|k| all[(k / m) * blocks + n + k % m])
                .collect();
            // The function takes upper bounds. The computed norms are off by
            // about `order * U` times the condition of `a`, below 1e-10 here.
            let schur: Vec<f64> = (0..m * m)
                .map(|k| actual[(n + k / m) * blocks + n + k % m] * (1.0 + 1e-10))
                .collect();
            let bounds =
                partitioned_inverse_bounds(&leading, &mixed, &schur, n, m).expect("bounds");
            for (k, (found, bound)) in actual.iter().zip(&bounds).enumerate() {
                assert!(found <= bound, "d {d} block {k}: {found} above {bound}");
            }
        }
    }
}

#[test]
fn the_bound_covers_the_change_of_a_random_log_determinant() {
    let mut rng = Lcg(8);
    let blocks = 6;
    for d in [1, 3] {
        for size in [1e-6, 1e-3, 3e-2] {
            for _ in 0..10 {
                let order = blocks * d;
                let a = random_matrix(&mut rng, blocks, 4, d);
                let e = rng.symmetric(order, size);
                let moved: Vec<f64> = a.iter().zip(&e).map(|(a, e)| a + e).collect();
                let before = BunchKaufman::factor(&a, order).expect("A");
                let after = BunchKaufman::factor(&moved, order).expect("A + E");
                let inverse = before.inverse().expect("regular");
                let bound = log_det_change(
                    &table(&inverse, blocks, d, spectral),
                    &table(&e, blocks, d, nuclear),
                    &table(&e, blocks, d, frobenius),
                    blocks,
                )
                .expect("a small perturbation");
                let first: f64 = inverse.iter().zip(&e).map(|(g, e)| g * e).sum();
                let change = after.log_abs_det() - before.log_abs_det();
                // Both determinants carry the rounding of a factorization.
                let inertia = before.inertia_with_backward_bound().expect("inertia");
                let trace: f64 = inverse.iter().map(|v| v.abs()).sum();
                let rounding = 3.0 * trace * inertia.backward_error;
                assert!(change.abs() <= bound.total + rounding);
                assert!(first.abs() <= bound.first_order);
                assert!((change - first).abs() <= bound.remainder + rounding);
                assert_eq!(bound.total, bound.first_order + bound.remainder);
                assert!(bound.relative < 1.0);
                let moved = after.inertia_with_backward_bound().expect("inertia");
                assert_eq!(moved.negative, inertia.negative);
            }
        }
    }
}

#[test]
fn the_first_order_term_is_attained_by_a_chain_with_stronger_couplings() {
    // Every entry of the inverse and of -E is nonnegative, so nothing cancels
    // in the trace.
    let (n, theta) = (12_usize, 0.5);
    let inverse: Vec<f64> = (0..n * n)
        .map(|k| chain_inverse(n, theta, k / n, k % n))
        .collect();
    let (_, mut perturbation) = chain(n, theta);
    perturbation.iter_mut().for_each(|e| *e *= 1e-3);
    let bound = log_det_change(&inverse, &perturbation, &perturbation, n).expect("small");
    // E shifts the couplings to -(1 + 1e-3).
    let log_det = |c: f64| {
        let t = (theta.cosh() / c).acosh();
        n as f64 * c.ln() + (((n + 1) as f64 * t).sinh() / t.sinh()).ln()
    };
    let change = log_det(1.001) - log_det(1.0);
    assert!(change < 0.0);
    assert!((change + bound.first_order).abs() <= bound.remainder);
    assert!(change.abs() <= bound.total);
}

#[test]
fn the_remainder_weighs_a_coupling_by_the_blocks_it_joins() {
    // [1, e; e, s]: the change is log(1 - e^2 / s), of second order, and the
    // bound is above it by the factor 1 / (1 - y) with y = e sqrt(2 / s).
    for stiffness in [1.0_f64, 1e4, 1e10] {
        let e = 0.1;
        let inverse = [1.0, 0.0, 0.0, stiffness.recip()];
        let coupling = [0.0, e, e, 0.0];
        let bound = log_det_change(&inverse, &coupling, &coupling, 2).expect("small");
        let y = e * (2.0 / stiffness).sqrt();
        let change = -(-e * e / stiffness).ln_1p();
        assert_eq!(bound.first_order, 0.0);
        assert!((bound.relative - y).abs() <= 8.0 * U * y);
        assert!(bound.total >= change, "{} below {change}", bound.total);
        assert!(bound.total * (1.0 - y) <= change * (1.0 + 16.0 * U));
    }
}

#[test]
fn the_weights_of_a_graded_matrix_stay_in_the_exponent_range() {
    // [1e200, e; e, 1e-200] has the determinant 1 - e^2, as [1, e; e, 1] has,
    // although the ratio of its two scales overflows.
    let e = 0.1;
    let coupling = [0.0, e, e, 0.0];
    let bound = log_det_change(&[1e-200, 0.0, 0.0, 1e200], &coupling, &coupling, 2);
    let bound = bound.expect("a small coupling");
    let y = e * 2.0_f64.sqrt();
    // Six roundings of an entry, two of the norm, two of y and one each of
    // the two entries of the inverse.
    assert!((bound.relative - y).abs() <= 12.0 * U * y);
    assert!(bound.total >= -(-e * e).ln_1p());
}

#[test]
fn a_bound_outside_the_exponent_range_is_not_returned() {
    // 1 / 1e-310 and 1e200 * 1e200 overflow.
    assert!(matches!(
        block_inverse_bounds(&[1e-310], &[0.0]),
        Err(CertificateError::InvalidMajorant {
            input: "block_inverse_bounds",
            ..
        })
    ));
    assert!(matches!(
        partitioned_inverse_bounds(&[1e200], &[1e200], &[1.0], 1, 1),
        Err(CertificateError::InvalidMajorant {
            input: "partitioned_inverse_bounds",
            ..
        })
    ));
}

#[test]
fn an_order_whose_square_wraps_does_not_fit_an_empty_table() {
    let n = 1_usize << (usize::BITS / 2);
    let refusal = |input| CertificateError::Dimension {
        input,
        len: 0,
        expected: usize::MAX,
    };
    assert_eq!(log_det_change(&[], &[], &[], n), Err(refusal("inverse")));
    assert_eq!(
        partitioned_inverse_bounds(&[], &[], &[], n, n),
        Err(refusal("leading"))
    );
}

#[test]
fn unusable_tables_are_refused() {
    let short = block_inverse_bounds(&[1.0, 1.0], &[0.0; 3]).expect_err("three entries");
    assert_eq!(
        short,
        CertificateError::Dimension {
            input: "coupling",
            len: 3,
            expected: 4
        }
    );
    assert_eq!(
        short.to_string(),
        "certificate table coupling has 3 entries, expected 4"
    );
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            block_inverse_bounds(&[1.0, 1.0], &[0.0, bad, 0.1, 0.0]),
            Err(CertificateError::InvalidMajorant {
                input: "coupling",
                ..
            })
        ));
        assert!(matches!(
            block_inverse_bounds(&[1.0, bad], &[0.0; 4]),
            Err(CertificateError::InvalidMajorant {
                input: "smallest",
                ..
            })
        ));
        assert!(matches!(
            log_det_change(&[1.0], &[bad], &[0.0], 1),
            Err(CertificateError::InvalidMajorant {
                input: "nuclear",
                ..
            })
        ));
    }
    // [1, -1; -1, 1] is singular.
    let singular = block_inverse_bounds(&[1.0, 1.0], &[0.0, 1.0, 1.0, 0.0]);
    assert_eq!(
        singular,
        Err(CertificateError::CouplingDominates {
            block: 1,
            pivot: 0.0
        })
    );
    assert_eq!(
        singular.expect_err("singular").to_string(),
        "comparison matrix not positive definite: pivot 0.0000000000000000e0 of block 1"
    );
    // A + E = 0 for A = 1 and E = -1.
    let crossing = log_det_change(&[1.0], &[1.0], &[1.0], 1).expect_err("singular");
    assert_eq!(
        crossing,
        CertificateError::LargePerturbation { relative: 1.0 }
    );
    assert_eq!(
        crossing.to_string(),
        "relative perturbation 1.0000000000000000e0 is not below one"
    );
    assert!(matches!(
        log_det_change(&[0.0], &[0.0], &[0.0], 1),
        Err(CertificateError::InvalidMajorant {
            input: "inverse",
            ..
        })
    ));
    assert!(matches!(
        partitioned_inverse_bounds(&[1.0], &[1.0, 2.0], &[1.0], 1, 1),
        Err(CertificateError::Dimension {
            input: "coupling",
            len: 2,
            expected: 1
        })
    ));
    assert_eq!(block_inverse_bounds(&[], &[]), Ok(Vec::new()));
}

#[test]
fn feedback_logdet_gate_certifies_acyclic_feedforward_with_exact_zero_remainder() {
    // Strictly upper-triangular perturbation with huge entry: no closed walks,
    // so det(I + A^-1 E) == 1 identically, while Frobenius-based log_det_change refuses.
    let inverse = [1.0, 0.0, 0.0, 1.0];
    let frobenius = [0.0, 1e100, 0.0, 0.0];
    let nuclear = [0.0, 1e100, 0.0, 0.0];
    assert!(matches!(
        log_det_change(&inverse, &nuclear, &frobenius, 2),
        Err(CertificateError::LargePerturbation { .. })
    ));
    let cert = feedback_logdet_gate(&inverse, &nuclear, &frobenius, 2).expect("DAG exact zero");
    assert_eq!(cert.first_order, 0.0);
    assert_eq!(cert.remainder, 0.0);
    assert_eq!(cert.total, 0.0);
    assert_eq!(cert.components, 2);
    assert_eq!(cert.largest_component, 1);
}

#[test]
fn feedback_logdet_gate_certifies_unbalanced_feedback_cycles() {
    // B = I, F = [[0, s], [0.0625 / s, 0]] has spectral radius sqrt(0.0625) = 0.25
    // and exact remainder -ln(1 - 0.0625) = 0.06453852113757118, independent of s.
    let exact = -(-0.0625_f64).ln_1p();
    for exp in [20_i32, 60, 120, 200] {
        let s = (2.0_f64).powi(exp);
        let inverse = [1.0, 0.0, 0.0, 1.0];
        let coupling = [0.0, s, 0.0625 / s, 0.0];
        assert!(matches!(
            log_det_change(&inverse, &coupling, &coupling, 2),
            Err(CertificateError::LargePerturbation { .. })
        ));
        let cert = feedback_logdet_gate(&inverse, &coupling, &coupling, 2).expect("cycle rho=0.25");
        assert!(cert.remainder >= exact);
        assert!((cert.remainder - exact) <= 1e-12);
        assert_eq!(cert.components, 1);
        assert_eq!(cert.largest_component, 2);
    }
}

#[test]
fn signed_profile_and_inverse_residual_enclose_ray_of_block_diagonal_perturbations() {
    let mut rng = Lcg(42);
    let blocks = 5;
    let d = 3;
    let order = blocks * d;
    let a = random_matrix(&mut rng, blocks, 3, d);
    let before = BunchKaufman::factor(&a, order).expect("A");
    let z = before.inverse().expect("regular");
    let inv_cert = inverse_residual_bound(&a, &z, order).expect("residual < 1");
    assert!(inv_cert.residual_inf < 1e-10);
    assert!(inv_cert.error_bound > 0.0 && inv_cert.error_bound < 1e-8);

    // Block-diagonal symmetric perturbation E0.
    let mut e_blocks = vec![0.0; blocks * d * d];
    let mut e_full = vec![0.0; order * order];
    for b in 0..blocks {
        let blk = rng.symmetric(d, 0.04);
        for r in 0..d {
            for c in 0..d {
                e_blocks[b * d * d + r * d + c] = blk[r * d + c];
                e_full[(b * d + r) * order + (b * d + c)] = blk[r * d + c];
            }
        }
    }

    let profile =
        signed_block_profile(&z, &e_blocks, blocks, d, inv_cert.error_bound).expect("profile");
    let direct =
        feedback_logdet_direct(&z, &e_blocks, blocks, d, inv_cert.error_bound).expect("direct");
    let scaled_one = feedback_logdet_scaled(&profile, 1.0).expect("alpha=1");
    assert_eq!(direct, scaled_one);

    let base_inertia = before.inertia_with_backward_bound().expect("inertia");
    for alpha in [0.0, 0.125, 0.5, 1.0, 2.0] {
        let cert = feedback_logdet_scaled(&profile, alpha).expect("ray scale");
        let moved: Vec<f64> = a
            .iter()
            .zip(&e_full)
            .map(|(&ai, &ei)| ai + alpha * ei)
            .collect();
        let after = BunchKaufman::factor(&moved, order).expect("A + alpha E");
        let change = after.log_abs_det() - before.log_abs_det();
        let moved_inertia = after.inertia_with_backward_bound().expect("inertia");
        assert_eq!(moved_inertia.negative, base_inertia.negative);
        assert!(
            (change - cert.center).abs() <= cert.total_radius + 1e-11,
            "alpha={alpha}: change={change}, center={}, radius={}",
            cert.center,
            cert.total_radius
        );
    }
}

#[test]
fn feedback_logdet_and_inverse_residual_refuse_invalid_and_singular_inputs() {
    // Singular cycle M = [[0, 1], [1, 0]] has rho = 1.
    assert!(matches!(
        feedback_logdet_majorant(&[0.0, 1.0, 1.0, 0.0], 2),
        Err(CertificateError::LargePerturbation { .. })
    ));
    // Negative entry refused.
    assert!(matches!(
        feedback_logdet_majorant(&[-0.1], 1),
        Err(CertificateError::InvalidMajorant { .. })
    ));
    // Bad inverse residual (Z = 0 gives ||I - A Z||_inf = 1).
    assert!(matches!(
        inverse_residual_bound(&[2.0, 0.0, 0.0, 2.0], &[0.0; 4], 2),
        Err(CertificateError::LargePerturbation { .. })
    ));
}
