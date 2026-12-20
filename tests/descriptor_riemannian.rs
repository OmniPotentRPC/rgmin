//! Integration tests for exact second-order isometric-graph Levi-Civita
//! Riemannian geometry on [`rgmin::DescriptorManifold`] powered by
//! `rgdesc-core` 0.2.0 [`rgdesc_core::PullbackMetric`].
//!
//! Covers:
//! 1. Exact pullback-metric self-adjointness of [`Manifold::ehess2rhess`] on
//!    stiff Morse and SOAP molecular PESs (both OAS unit-trace and fixed-weight
//!    metrics), plus verification that the Weingarten / Christoffel term is
//!    nontrivial.
//! 2. Exact covariant-derivative finite-difference agreement of
//!    [`Manifold::ehess2rhess`] against `D_v (grad_G f) + Gamma[v, grad_G f]`
//!    both directly on constant-horizontal spaces (periodic cell and
//!    `with_remove_rigid(false)`) and via O'Neill's horizontal lift on the
//!    SE(3) quotient manifold (`CellSpec::Free`).
//! 3. Exact `O(||v||^3)` geodesic accuracy of
//!    [`DescriptorManifold::geodesic_step`] and [`Manifold::retract`] (versus
//!    `O(||v||^2)` linear retraction via `with_geodesic_retraction(false)`) and
//!    parameter-free curvature-adaptive trust-region step bounding on large
//!    velocities. [`Manifold::exp`] stays `None`: it is not this polynomial.
//! 4. Exact first-order Levi-Civita metric compatibility of
//!    [`DescriptorManifold::connection_transport`]: zero first derivative at
//!    `t = 0` and `O(t^2)` inner-product defect decay along geodesics.
//!    [`Manifold::parallel_transport_along`] stays `None`.
//! 5. End-to-end convergence of [`rgmin::rtr::minimize_rtr`] and
//!    [`rgmin::minimize_rlbfgs`] on stiff 3-atom Morse trimer and 4-atom
//!    Lennard-Jones clusters using `DescriptorManifold::oas` with `MorsePair`
//!    and `SOAP` descriptors to `||grad E|| < 1e-8`, plus E(3)-invariance and
//!    finiteness of `scalar_curvature`, `ricci_curvature`, `sectional_curvature`,
//!    and `normal_curvature` under arbitrary 3D rotations and translations.
//! 6. Frozen-atom / frozen-coordinate slab+adsorbate geometry via
//!    [`DescriptorManifold::with_frozen_atoms`] and
//!    [`DescriptorManifold::with_frozen_coordinates`]: zero motion on frozen
//!    coordinates across all manifold operations, finite-difference agreement
//!    for Riemannian gradients, covariant Hessians, and `O(||v||^3)` geodesic
//!    retractions on the free subspace, and end-to-end RTR/RLBFGS convergence.

#![cfg(feature = "descriptor")]

use std::sync::Arc;

use ndarray::{Array1, ArrayView1, array};
use rgdesc_core::{
    Aggregation, CellSpec, CutoffSmoothing, Descriptor, MorsePairConfig, MorsePairDescriptor,
    Normalization, RadialBasisKind, SoapConfig, SoapDescriptor, SystemView,
};
use rgmin::rtr::{RtrOptions, minimize_rtr};
use rgmin::{Control, DescriptorManifold, Manifold, Oracle, Rlbfgs, minimize_rlbfgs};
use rgsafemath_core::{dot2, unit_roundoff};

#[inline]
fn mach_eps() -> f64 {
    2.0 * unit_roundoff()
}

fn l2(v: &Array1<f64>) -> f64 {
    let s = v.as_slice().expect("contiguous array");
    dot2(s, s).max(0.0).sqrt()
}

fn unpack_coords(x: &Array1<f64>) -> Vec<[f64; 3]> {
    x.as_slice()
        .expect("contiguous coordinates")
        .as_chunks::<3>()
        .0
        .to_vec()
}

fn axis_angle_rotation(axis: [f64; 3], angle_rad: f64) -> [[f64; 3]; 3] {
    let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let (kx, ky, kz) = (axis[0] / n, axis[1] / n, axis[2] / n);
    let (s, c) = angle_rad.sin_cos();
    let omc = 1.0 - c;
    [
        [
            c + kx * kx * omc,
            kx * ky * omc - kz * s,
            kx * kz * omc + ky * s,
        ],
        [
            ky * kx * omc + kz * s,
            c + ky * ky * omc,
            ky * kz * omc - kx * s,
        ],
        [
            kz * kx * omc - ky * s,
            kz * ky * omc + kx * s,
            c + kz * kz * omc,
        ],
    ]
}

fn rotate_and_shift(r: &[[f64; 3]; 3], shift: [f64; 3], x: &Array1<f64>) -> Array1<f64> {
    let s = x.as_slice().expect("contiguous vector");
    let mut out = Vec::with_capacity(s.len());
    for c in s.as_chunks::<3>().0 {
        out.push(r[0][0] * c[0] + r[0][1] * c[1] + r[0][2] * c[2] + shift[0]);
        out.push(r[1][0] * c[0] + r[1][1] * c[1] + r[1][2] * c[2] + shift[1]);
        out.push(r[2][0] * c[0] + r[2][1] * c[1] + r[2][2] * c[2] + shift[2]);
    }
    Array1::from_vec(out)
}

fn rotate_tangent(r: &[[f64; 3]; 3], v: &Array1<f64>) -> Array1<f64> {
    rotate_and_shift(r, [0.0, 0.0, 0.0], v)
}

/// Pairwise stiff Morse parameters `(i, j, d_e, alpha, r_e)` for an anisotropic
/// bent 3-atom molecular trimer (stiffness ratio > 22, equilibrium energy = 0).
const MORSE_TRIMER_PAIRS: [(usize, usize, f64, f64, f64); 3] = [
    (0, 1, 12.0, 2.0, 1.16),
    (0, 2, 8.0, 1.8, 1.08),
    (1, 2, 1.5, 1.2, 1.90),
];

fn morse_trimer_init() -> Array1<f64> {
    array![0.0, 0.0, 0.0, 1.34, 0.08, -0.05, -0.58, 0.86, 0.14]
}

fn morse_trimer_value_grad(x: ArrayView1<'_, f64>) -> (f64, Array1<f64>) {
    let mut e = 0.0;
    let mut g = Array1::<f64>::zeros(x.len());
    let r2_floor = mach_eps() * mach_eps();
    for (i, j, d_e, alpha, r_e) in MORSE_TRIMER_PAIRS {
        let d = [
            x[3 * j] - x[3 * i],
            x[3 * j + 1] - x[3 * i + 1],
            x[3 * j + 2] - x[3 * i + 2],
        ];
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if r2 <= r2_floor {
            return (f64::INFINITY, Array1::from_elem(x.len(), f64::NAN));
        }
        let r = r2.sqrt();
        let ex = (-alpha * (r - r_e)).exp();
        let one_minus_ex = 1.0 - ex;
        e += d_e * one_minus_ex * one_minus_ex;
        let dv_dr = 2.0 * d_e * alpha * ex * one_minus_ex;
        let coeff = dv_dr / r;
        for ax in 0..3 {
            let f = coeff * d[ax];
            g[3 * j + ax] += f;
            g[3 * i + ax] -= f;
        }
    }
    (e, g)
}

fn morse_trimer_hvp(x: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
    let mut out = Array1::<f64>::zeros(x.len());
    for (i, j, d_e, alpha, r_e) in MORSE_TRIMER_PAIRS {
        let d = [
            x[3 * j] - x[3 * i],
            x[3 * j + 1] - x[3 * i + 1],
            x[3 * j + 2] - x[3 * i + 2],
        ];
        let dv = [
            v[3 * j] - v[3 * i],
            v[3 * j + 1] - v[3 * i + 1],
            v[3 * j + 2] - v[3 * i + 2],
        ];
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        let r = r2.sqrt();
        let ex = (-alpha * (r - r_e)).exp();
        let dv_dr = 2.0 * d_e * alpha * ex * (1.0 - ex);
        let d2v_dr2 = 2.0 * d_e * alpha * alpha * ex * (2.0 * ex - 1.0);
        let c1 = dv_dr / r;
        let c2 = (d2v_dr2 - c1) / r2;
        let d_dot_dv = d[0] * dv[0] + d[1] * dv[1] + d[2] * dv[2];
        for ax in 0..3 {
            let hv = c1 * dv[ax] + c2 * d_dot_dv * d[ax];
            out[3 * j + ax] += hv;
            out[3 * i + ax] -= hv;
        }
    }
    out
}

/// Perturbed 4-atom Lennard-Jones tetrahedron (pair distances in `[1.00, 1.26]`,
/// unique regular-tetrahedron minimum at `r_0 = 2^(1/6)`).
fn lj4_init() -> Array1<f64> {
    let r0 = 2.0_f64.powf(1.0 / 6.0);
    let a = r0 / 8.0_f64.sqrt();
    array![
        a + 0.08,
        a - 0.04,
        a + 0.03,
        a - 0.03,
        -a - 0.06,
        -a + 0.05,
        -a - 0.05,
        a + 0.07,
        -a - 0.02,
        -a + 0.04,
        -a + 0.03,
        a - 0.06,
    ]
}

/// Shifted pair Lennard-Jones potential `sum_{i<j} (2 r_ij^-6 - 1)^2 = E_LJ + 6`
/// (exact LJ gradient and Hessian, zero minimum energy for full Armijo precision).
fn lj4_value_grad(x: ArrayView1<'_, f64>) -> (f64, Array1<f64>) {
    let n_atoms = x.len() / 3;
    let mut e = 0.0;
    let mut g = Array1::<f64>::zeros(x.len());
    let r2_floor = mach_eps() * mach_eps();
    for i in 0..n_atoms {
        for j in (i + 1)..n_atoms {
            let d = [
                x[3 * j] - x[3 * i],
                x[3 * j + 1] - x[3 * i + 1],
                x[3 * j + 2] - x[3 * i + 2],
            ];
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if r2 <= r2_floor {
                return (f64::INFINITY, Array1::from_elem(x.len(), f64::NAN));
            }
            let s = 1.0 / r2;
            let s3 = s * s * s;
            let s6 = s3 * s3;
            let well = 2.0 * s3 - 1.0;
            e += well * well;
            let c1 = 24.0 * s * (s3 - 2.0 * s6);
            for ax in 0..3 {
                let f = c1 * d[ax];
                g[3 * j + ax] += f;
                g[3 * i + ax] -= f;
            }
        }
    }
    (e, g)
}

fn lj4_hvp(x: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
    let n_atoms = x.len() / 3;
    let mut out = Array1::<f64>::zeros(x.len());
    for i in 0..n_atoms {
        for j in (i + 1)..n_atoms {
            let d = [
                x[3 * j] - x[3 * i],
                x[3 * j + 1] - x[3 * i + 1],
                x[3 * j + 2] - x[3 * i + 2],
            ];
            let dv = [
                v[3 * j] - v[3 * i],
                v[3 * j + 1] - v[3 * i + 1],
                v[3 * j + 2] - v[3 * i + 2],
            ];
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            let s = 1.0 / r2;
            let s3 = s * s * s;
            let s6 = s3 * s3;
            let c1 = 24.0 * s * (s3 - 2.0 * s6);
            let c2 = 96.0 * s * s * (7.0 * s6 - 2.0 * s3);
            let d_dot_dv = d[0] * dv[0] + d[1] * dv[1] + d[2] * dv[2];
            for ax in 0..3 {
                let hv = c1 * dv[ax] + c2 * d_dot_dv * d[ax];
                out[3 * j + ax] += hv;
                out[3 * i + ax] -= hv;
            }
        }
    }
    out
}

fn make_morse_desc() -> Arc<dyn Descriptor> {
    Arc::new(MorsePairDescriptor::new(MorsePairConfig::default()).expect("morse descriptor"))
}

fn make_soap_trimer_desc() -> Arc<dyn Descriptor> {
    Arc::new(
        SoapDescriptor::new(SoapConfig {
            cutoff: 4.5,
            smoothing: CutoffSmoothing::PolynomialC2 { width: 0.6 },
            gaussian_width: 0.35,
            max_radial: 3,
            max_angular: 2,
            radial_basis: RadialBasisKind::Gto,
            species_vocab: vec![1, 6, 7],
            aggregation: Aggregation::PerAtom,
            normalization: Normalization::ContractiveL2,
            ..Default::default()
        })
        .expect("soap trimer descriptor"),
    )
}

fn make_soap_lj4_desc() -> Arc<dyn Descriptor> {
    Arc::new(
        SoapDescriptor::new(SoapConfig {
            cutoff: 3.5,
            smoothing: CutoffSmoothing::PolynomialC2 { width: 0.6 },
            gaussian_width: 0.35,
            max_radial: 3,
            max_angular: 3,
            radial_basis: RadialBasisKind::Gto,
            species_vocab: vec![18],
            aggregation: Aggregation::PerAtom,
            normalization: Normalization::None,
            ..Default::default()
        })
        .expect("soap lj4 descriptor"),
    )
}

#[test]
fn ehess2rhess_is_exact_self_adjoint_on_morse_and_soap_pes() {
    let x = morse_trimer_init();
    let species = vec![6u32, 7, 1];
    let (_, egrad) = morse_trimer_value_grad(x.view());
    let u_raw = array![0.31, -0.22, 0.17, -0.19, 0.27, -0.11, -0.12, -0.05, -0.06];
    let v_raw = array![-0.14, 0.29, -0.23, 0.25, -0.16, 0.19, -0.11, -0.13, 0.04];

    let manifolds = [
        (
            "morse-damped",
            DescriptorManifold::new(
                make_morse_desc(),
                Some(species.clone()),
                CellSpec::Free,
                0.1,
            ),
            true,
        ),
        (
            "morse-oas",
            DescriptorManifold::oas(make_morse_desc(), Some(species.clone()), CellSpec::Free),
            false,
        ),
        (
            "soap-oas",
            DescriptorManifold::oas(
                make_soap_trimer_desc(),
                Some(species.clone()),
                CellSpec::Free,
            ),
            // P = k = 3, so OAS clamps to the identity. The Weingarten term is 0.
            false,
        ),
        (
            "soap-fixed",
            DescriptorManifold::new(make_soap_trimer_desc(), Some(species), CellSpec::Free, 0.2)
                .with_unit_trace(false),
            true,
        ),
    ];

    let sym_tol = (x.len() as f64) * unit_roundoff().powf(0.75);
    for (label, m, expect_curved) in &manifolds {
        let u = m.project(&x, &u_raw);
        let v = m.project(&x, &v_raw);
        let hu = morse_trimer_hvp(&x, &u);
        let hv = morse_trimer_hvp(&x, &v);

        let rhu = m
            .ehess2rhess(&x, &egrad, &hu, &u)
            .expect("second-order descriptor must provide ehess2rhess");
        let rhv = m
            .ehess2rhess(&x, &egrad, &hv, &v)
            .expect("second-order descriptor must provide ehess2rhess");

        let lhs = m.inner(&x, &u, &rhv);
        let rhs = m.inner(&x, &v, &rhu);
        let err = (lhs - rhs).abs();
        let bound = sym_tol * (1.0 + lhs.abs() + rhs.abs());
        assert!(
            err < bound,
            "{label}: ehess2rhess symmetry violated: lhs={lhs}, rhs={rhs}, err={err:e}, bound={bound:e}"
        );

        // A curved metric has a nonzero Weingarten term. A free trimer has
        // P = N(N-1)/2 = 3 distances and k = 3 horizontal directions, so the
        // unclamped OAS coefficient exceeds 1, rho clamps to 1 and W_eff is 0.
        // That immersion is linear in x and its Weingarten term is identically 0.
        let gn_u = m.egrad2rgrad(&x, &hu);
        let corr_norm = l2(&(&rhu - &gn_u));
        let saturated = m
            .shrinkage_at(&x)
            .is_some_and(|rho| rho.to_bits() == 1.0_f64.to_bits());
        if *expect_curved {
            assert!(!saturated, "{label}: a curved chart saturated OAS");
            assert!(
                corr_norm > mach_eps().sqrt(),
                "{label}: Weingarten / Christoffel term vanished unexpectedly: corr_norm={corr_norm:e}"
            );
        } else if saturated {
            assert_eq!(
                corr_norm.to_bits(),
                0.0_f64.to_bits(),
                "{label}: saturated OAS Weingarten {corr_norm:e}"
            );
        }
    }
}

#[test]
fn ehess2rhess_matches_covariant_derivative_finite_difference() {
    let x = morse_trimer_init();
    let species = vec![6u32, 7, 1];
    let (_, egrad) = morse_trimer_value_grad(x.view());
    let v_raw = array![-0.14, 0.29, -0.23, 0.25, -0.16, 0.19, -0.11, -0.13, 0.04];

    let h = unit_roundoff().powf(0.375);
    let fd_tol = mach_eps().powf(0.4);

    let periodic_cell = CellSpec::Orthorhombic {
        lengths: [12.0, 12.0, 12.0],
        periodic: [true, true, true],
    };

    let cases = [
        (
            "morse-unconstrained",
            DescriptorManifold::new(
                make_morse_desc(),
                Some(species.clone()),
                CellSpec::Free,
                0.25,
            )
            .with_unit_trace(false)
            .with_remove_rigid(false),
            false,
        ),
        (
            "soap-periodic",
            DescriptorManifold::new(
                make_soap_trimer_desc(),
                Some(species.clone()),
                periodic_cell,
                0.25,
            )
            .with_unit_trace(false),
            false,
        ),
        (
            "morse-quotient-se3",
            DescriptorManifold::new(
                make_morse_desc(),
                Some(species.clone()),
                CellSpec::Free,
                0.25,
            )
            .with_unit_trace(false),
            true,
        ),
        (
            "soap-quotient-se3",
            DescriptorManifold::new(make_soap_trimer_desc(), Some(species), CellSpec::Free, 0.25)
                .with_unit_trace(false),
            true,
        ),
    ];

    for (label, m, needs_horizontal_lift) in &cases {
        let v = m.project(&x, &v_raw);
        let hv = morse_trimer_hvp(&x, &v);
        let rhess = m
            .ehess2rhess(&x, &egrad, &hv, &v)
            .expect("second-order ehess2rhess");
        let rgrad = m.egrad2rgrad(&x, &egrad);
        let gamma = m
            .christoffel(x.view(), v.view(), rgrad.view())
            .expect("exact Levi-Civita christoffel");

        let xp = &x + &(&v * h);
        let xm = &x - &(&v * h);
        let (_, gp) = morse_trimer_value_grad(xp.view());
        let (_, gm) = morse_trimer_value_grad(xm.view());
        let rgrad_p = m.egrad2rgrad(&xp, &gp);
        let rgrad_m = m.egrad2rgrad(&xm, &gm);
        let d_v_rgrad = (&rgrad_p - &rgrad_m) / (2.0 * h);

        // On constant-horizontal spaces (periodic / remove_rigid=false), D_v g_R is
        // already horizontal. On the SE(3) quotient, O'Neill's horizontal lift is
        // P_H(x)(D_v g_R) + Gamma[v, g_R].
        let cov_fd = if *needs_horizontal_lift {
            m.project(&x, &d_v_rgrad) + &gamma
        } else {
            d_v_rgrad + &gamma
        };

        for (idx, (&got, &expected)) in rhess.iter().zip(cov_fd.iter()).enumerate() {
            let err = (got - expected).abs();
            let bound = fd_tol * (1.0 + expected.abs());
            assert!(
                err < bound,
                "{label}[{idx}]: ehess2rhess vs covariant FD mismatch: got={got}, fd={expected}, err={err:e}, bound={bound:e}"
            );
        }
    }
}

#[test]
fn exp_and_retract_third_order_geodesic_accuracy_and_curvature_safety() {
    let x = morse_trimer_init();
    let coords = unpack_coords(&x);
    let species = vec![6u32, 7, 1];
    let sys = SystemView::new(&coords, Some(&species), CellSpec::Free, None).expect("system view");
    let v_raw = array![0.20, -0.15, 0.30, -0.10, 0.25, -0.05, -0.10, -0.10, -0.25];

    let t2 = 0.5 * unit_roundoff().powf(0.125);
    let t1 = 2.0 * t2;
    let eq_tol = (x.len() as f64) * unit_roundoff().powf(0.75);

    let cases: [(&str, Arc<dyn Descriptor>, Option<f64>); 2] = [
        ("morse-damped", make_morse_desc(), Some(0.1)),
        ("soap-oas", make_soap_trimer_desc(), None),
    ];

    for (label, desc, explicit_damping) in &cases {
        let m = match explicit_damping {
            Some(lam) => DescriptorManifold::new(
                Arc::clone(desc),
                Some(species.clone()),
                CellSpec::Free,
                *lam,
            ),
            None => {
                DescriptorManifold::oas(Arc::clone(desc), Some(species.clone()), CellSpec::Free)
            }
        };
        let m_linear = m.clone().with_geodesic_retraction(false);

        let metric = m.pullback_metric(x.view()).expect("pullback metric");
        let w_eff = metric.weights();
        let lam = metric.eff_damping();
        let j0 = metric.jacobian();
        let p0 = Array1::from_vec(metric.values().expect("cached values").to_vec());

        let v_proj = m.project(&x, &v_raw);
        let v_unit = &v_proj / l2(&v_proj);
        let jv = j0.dot(&v_unit);

        let tangential_residual = |y: &Array1<f64>, t: f64| -> f64 {
            let y_coords = unpack_coords(y);
            let y_sys =
                SystemView::new(&y_coords, Some(&species), CellSpec::Free, None).expect("y sys");
            let py = Array1::from_vec(desc.compute(&y_sys).expect("desc compute"));
            let dp = &py - &p0 - &(&jv * t);
            let w_dp: Array1<f64> = dp
                .iter()
                .zip(w_eff.iter())
                .map(|(&dpi, &wi)| wi * dpi)
                .collect();
            let dx_err = y - &x - &(&v_unit * t);
            let raw_res = j0.t().dot(&w_dp) + &(&dx_err * lam);
            l2(&m.project(&x, &raw_res))
        };

        let v1 = &v_unit * t1;
        let v2 = &v_unit * t2;

        // First-order retraction (geodesic_retraction = false) has O(t^2) tangential drift.
        let y_lin_1 = m_linear.retract(&x, &v1);
        let y_lin_2 = m_linear.retract(&x, &v2);
        let e_lin_1 = tangential_residual(&y_lin_1, t1);
        let e_lin_2 = tangential_residual(&y_lin_2, t2);

        // geodesic_step is the O(||v||^3) polynomial. Manifold::exp stays None.
        let y_exp_1 = m.geodesic_step(&x, &v1).expect("geodesic step at t1");
        let y_exp_2 = m.geodesic_step(&x, &v2).expect("geodesic step at t2");
        let y_ret_2 = m.retract(&x, &v2);
        assert!(Manifold::exp(&m, &x, &v1).is_none());

        let ret_exp_diff = l2(&(&y_ret_2 - &y_exp_2));
        assert!(
            ret_exp_diff < eq_tol,
            "{label}: small-step retract diverged from geodesic step: diff={ret_exp_diff:e}"
        );

        let v_metric_unit = &v_unit / m.norm(&x, &v_unit);
        let rho = m.shrinkage_at(&x).expect("shrinkage");
        if rho.to_bits() == 1.0_f64.to_bits() {
            // Three free atoms: k = 3 and P = N(N-1)/2 = 3. The unclamped OAS
            // coefficient exceeds 1, so rho clamps to 1 and W_eff is 0. The
            // immersion is linear in x: the geodesic step is the linear
            // retraction, normal curvature is 0, and a large step is not clipped.
            assert!(
                l2(&(&y_exp_1 - &y_lin_1)) < eq_tol && l2(&(&y_exp_2 - &y_lin_2)) < eq_tol,
                "{label}: saturated OAS geodesic left the linear retraction"
            );
            let nc = m
                .normal_curvature(x.view(), v_metric_unit.view())
                .expect("normal curvature");
            assert_eq!(
                nc.kappa_normal.to_bits(),
                0.0_f64.to_bits(),
                "{label}: saturated OAS kappa {}",
                nc.kappa_normal
            );
            let v_large = &v_metric_unit * 20.0;
            let adap = metric
                .curvature_adaptive_geodesic_retraction(
                    desc.as_ref(),
                    &sys,
                    v_large.as_slice().expect("contiguous v_large"),
                )
                .expect("curvature-adaptive retraction");
            assert_eq!(
                adap.step_scale.to_bits(),
                1.0_f64.to_bits(),
                "{label}: saturated OAS scale {}",
                adap.step_scale
            );
            assert!(
                !adap.clipped_by_curvature,
                "{label}: saturated OAS must not clip"
            );
            let y_step = m
                .geodesic_step(&x, &v_large)
                .expect("saturated geodesic step");
            let y_ret_large = m.retract(&x, &v_large);
            assert!(
                l2(&(&y_step - &y_ret_large)) < eq_tol,
                "{label}: saturated retract left the geodesic step"
            );
            continue;
        }

        let e_geo_1 = tangential_residual(&y_exp_1, t1);
        let e_geo_2 = tangential_residual(&y_exp_2, t2);

        let ratio_lin = e_lin_1 / e_lin_2;
        let ratio_geo = e_geo_1 / e_geo_2;
        assert!(
            ratio_lin > 3.5 && ratio_lin < 4.5,
            "{label}: expected O(t^2) linear ratio ~4, got {ratio_lin} (e1={e_lin_1:e}, e2={e_lin_2:e})"
        );
        assert!(
            ratio_geo > 7.0 && ratio_geo < 9.0,
            "{label}: expected O(t^3) geodesic ratio ~8, got {ratio_geo} (e1={e_geo_1:e}, e2={e_geo_2:e})"
        );
        assert!(
            e_geo_2 * 10.0 < e_lin_2,
            "{label}: geodesic retraction must reduce tangential drift >10x at t={t2:e}: geo={e_geo_2:e}, lin={e_lin_2:e}"
        );

        // Curvature-adaptive step safety on a large tangent step (20 * R_N in G-metric).
        let nc = m
            .normal_curvature(x.view(), v_metric_unit.view())
            .expect("normal curvature");
        assert!(
            nc.kappa_normal.is_finite() && nc.kappa_normal > 0.0 && nc.curvature_radius.is_finite(),
            "{label}: expected finite positive normal curvature, got {nc:?}"
        );
        let large_step_factor = 20.0;
        let v_large = &v_metric_unit * (large_step_factor * nc.curvature_radius);
        let adap = metric
            .curvature_adaptive_geodesic_retraction(
                desc.as_ref(),
                &sys,
                v_large.as_slice().expect("contiguous v_large"),
            )
            .expect("curvature-adaptive retraction");
        assert!(
            adap.clipped_by_curvature
                && adap.step_scale > 0.0
                && adap.step_scale <= (1.0 / large_step_factor) + mach_eps().sqrt(),
            "{label}: large step must be clipped by curvature: {adap:?}"
        );
        assert!(
            adap.retraction.velocity_metric_norm <= nc.curvature_radius * (1.0 + mach_eps().sqrt()),
            "{label}: scaled velocity exceeded curvature radius: {} vs {}",
            adap.retraction.velocity_metric_norm,
            nc.curvature_radius
        );
        assert!(
            adap.retraction.acceleration_ratio <= 2.0 * (1.0 + mach_eps().sqrt()),
            "{label}: effective acceleration ratio exceeded 2: {}",
            adap.retraction.acceleration_ratio
        );

        let y_exp_large = m
            .geodesic_step(&x, &v_large)
            .expect("unclipped geodesic step");
        let y_ret_large = m.retract(&x, &v_large);
        assert!(y_ret_large.iter().all(|c| c.is_finite()));

        let mut adap_flat = Vec::with_capacity(x.len());
        for p in &adap.retraction.retracted_positions {
            adap_flat.extend_from_slice(p);
        }
        assert!(
            l2(&(&y_ret_large - &Array1::from_vec(adap_flat))) < eq_tol,
            "{label}: retract did not match PullbackMetric curvature_adaptive_geodesic_retraction"
        );
        assert!(
            l2(&(&y_exp_large - &y_ret_large)) > mach_eps().sqrt(),
            "{label}: adaptive retract should differ from unclipped exp on 20*R_N step"
        );

        // Triangle inequality guarantees ||dx||_G <= 2 * curvature_radius < 20 * curvature_radius.
        let disp_ret = &y_ret_large - &x;
        let metric_disp = m.norm(&x, &disp_ret);
        assert!(
            metric_disp <= 2.0 * nc.curvature_radius * (1.0 + mach_eps().sqrt()),
            "{label}: adaptive retraction exceeded 2*R_N bound: ||dx||_G={metric_disp}, 2*R_N={}",
            2.0 * nc.curvature_radius
        );
        assert!(
            metric_disp < m.norm(&x, &v_large),
            "{label}: adaptive retraction did not restrain step norm: {metric_disp} vs {}",
            m.norm(&x, &v_large)
        );
    }
}

#[test]
fn parallel_transport_along_is_metric_compatible_to_second_order() {
    let x = morse_trimer_init();
    let species = vec![6u32, 7, 1];
    let d_raw = array![0.18, -0.11, 0.22, -0.15, 0.19, -0.09, -0.03, -0.08, -0.13];
    let u_raw = array![0.31, -0.22, 0.17, -0.19, 0.27, -0.11, -0.12, -0.05, -0.06];
    let w_raw = array![-0.14, 0.29, -0.23, 0.25, -0.16, 0.19, -0.11, -0.13, 0.04];

    let h = unit_roundoff().powf(0.375);
    let deriv_tol = mach_eps().powf(0.4);
    let t2 = 0.5 * unit_roundoff().powf(0.125);
    let t1 = 2.0 * t2;

    let manifolds = [
        (
            "morse-fixed-se3",
            DescriptorManifold::new(
                make_morse_desc(),
                Some(species.clone()),
                CellSpec::Free,
                0.2,
            )
            .with_unit_trace(false),
        ),
        (
            "soap-fixed-se3",
            DescriptorManifold::new(
                make_soap_trimer_desc(),
                Some(species.clone()),
                CellSpec::Free,
                0.2,
            )
            .with_unit_trace(false),
        ),
        (
            "soap-fixed-unconstrained",
            DescriptorManifold::new(make_soap_trimer_desc(), Some(species), CellSpec::Free, 0.2)
                .with_unit_trace(false)
                .with_remove_rigid(false),
        ),
    ];

    for (label, m) in &manifolds {
        let d_proj = m.project(&x, &d_raw);
        let d = &d_proj / l2(&d_proj);
        let u = m.project(&x, &u_raw);
        let w = m.project(&x, &w_raw);
        let g0 = m.inner(&x, &u, &w);

        let ip_at = |t: f64| -> f64 {
            let td = &d * t;
            let y = m.geodesic_step(&x, &td).expect("geodesic step");
            let ut = m
                .connection_transport(&x, &td, &u)
                .expect("connection_transport u");
            let wt = m
                .connection_transport(&x, &td, &w)
                .expect("connection_transport w");
            m.inner(&y, &ut, &wt)
        };

        // 1. Exact first-order metric compatibility: d/dt|_{t=0} <P_{0->t} u, P_{0->t} w> = 0.
        let deriv = (ip_at(h) - ip_at(-h)) / (2.0 * h);
        let bound = deriv_tol * (1.0 + g0.abs());
        assert!(
            deriv.abs() < bound,
            "{label}: parallel_transport_along violated d/dt <P u, P w>|_{{t=0}} = 0: deriv={deriv:e}, bound={bound:e}"
        );

        // 2. Explicit O(t^2) inner-product defect decay (halving t shrinks defect by ~4x).
        let err_1 = (ip_at(t1) - g0).abs();
        let err_2 = (ip_at(t2) - g0).abs();
        if err_2 > mach_eps().sqrt() {
            let ratio = err_1 / err_2;
            assert!(
                ratio > 3.2 && ratio < 4.8,
                "{label}: expected O(t^2) metric-compatibility ratio ~4, got {ratio} (e1={err_1:e}, e2={err_2:e})"
            );
        }

        // Compare against naive non-Levi-Civita projection (O(t) defect).
        let y2 = m
            .geodesic_step(&x, &(&d * t2))
            .expect("geodesic step at t2");
        let naive_err_2 = (m.inner(&y2, &u, &w) - g0).abs();
        if naive_err_2 > mach_eps().sqrt() {
            assert!(
                err_2 * 4.0 < naive_err_2,
                "{label}: Levi-Civita transport did not improve over naive projection: lc={err_2:e}, naive={naive_err_2:e}"
            );
        }
    }
}

#[test]
fn rtr_and_rlbfgs_converge_stiff_clusters_and_curvatures_are_e3_invariant() {
    let opt_tol = unit_roundoff().powf(0.6);
    let stop_bound = unit_roundoff().powf(0.52);
    let energy_bound = mach_eps().powf(0.65);
    let inv_tol = mach_eps().powf(0.55);

    // 1. Stiff 3-atom Morse trimer with MorsePair and SOAP OAS manifolds.
    let x0_trimer = morse_trimer_init();
    let sp_trimer = vec![6u32, 7, 1];
    let trimer_manifolds = [
        (
            "trimer-morse-oas",
            DescriptorManifold::oas(make_morse_desc(), Some(sp_trimer.clone()), CellSpec::Free),
        ),
        (
            "trimer-soap-oas",
            DescriptorManifold::oas(make_soap_trimer_desc(), Some(sp_trimer), CellSpec::Free),
        ),
    ];

    for (label, m) in &trimer_manifolds {
        let rtr_out = minimize_rtr(
            m,
            x0_trimer.clone(),
            |z| morse_trimer_value_grad(z.view()).0,
            |z| morse_trimer_value_grad(z.view()).1,
            morse_trimer_hvp,
            RtrOptions::default()
                .with_grad_tol(opt_tol)
                .with_max_iter(120),
        );
        let rtr_egrad = l2(&morse_trimer_value_grad(rtr_out.x.view()).1);
        assert!(
            rtr_out.grad_norm < stop_bound && rtr_egrad < stop_bound,
            "{label} RTR failed to reach stationary point: rgrad={}, egrad={rtr_egrad:e}, out={rtr_out:?}",
            rtr_out.grad_norm
        );
        assert!(
            rtr_out.value.abs() < energy_bound,
            "{label} RTR energy mismatch: {}",
            rtr_out.value
        );

        let oracle = Oracle::unbounded(x0_trimer.len(), morse_trimer_value_grad);
        let rlbfgs_out = minimize_rlbfgs(
            m,
            &oracle,
            x0_trimer.clone(),
            &Control::default()
                .with_gtol(opt_tol)
                .with_maxiter(300)
                .with_max_evals(1500),
            &Rlbfgs::default().with_grad_ratio(0.0),
        )
        .expect("trimer rlbfgs run");
        let rlbfgs_egrad = l2(&morse_trimer_value_grad(rlbfgs_out.coords.view()).1);
        assert!(
            rlbfgs_out.converged && rlbfgs_out.grad_norm < stop_bound && rlbfgs_egrad < stop_bound,
            "{label} RLBFGS failed to reach stationary point: egrad={rlbfgs_egrad:e}, report={rlbfgs_out:?}"
        );
        assert!(
            rlbfgs_out.value.abs() < energy_bound,
            "{label} RLBFGS energy mismatch: {}",
            rlbfgs_out.value
        );
    }

    // 2. Stiff 4-atom Lennard-Jones cluster with MorsePair and SOAP OAS manifolds.
    let x0_lj4 = lj4_init();
    let sp_lj4 = vec![18u32; 4];
    let lj4_manifolds = [
        (
            "lj4-morse-oas",
            DescriptorManifold::oas(make_morse_desc(), Some(sp_lj4.clone()), CellSpec::Free),
        ),
        (
            "lj4-soap-oas",
            DescriptorManifold::oas(make_soap_lj4_desc(), Some(sp_lj4), CellSpec::Free),
        ),
    ];

    for (label, m) in &lj4_manifolds {
        let rtr_out = minimize_rtr(
            m,
            x0_lj4.clone(),
            |z| lj4_value_grad(z.view()).0,
            |z| lj4_value_grad(z.view()).1,
            lj4_hvp,
            RtrOptions::default()
                .with_grad_tol(opt_tol)
                .with_max_iter(150),
        );
        let rtr_egrad = l2(&lj4_value_grad(rtr_out.x.view()).1);
        assert!(
            rtr_out.grad_norm < stop_bound && rtr_egrad < stop_bound,
            "{label} RTR failed to reach stationary point: rgrad={}, egrad={rtr_egrad:e}, out={rtr_out:?}",
            rtr_out.grad_norm
        );
        assert!(
            rtr_out.value.abs() < energy_bound,
            "{label} RTR shifted LJ4 energy mismatch: {}",
            rtr_out.value
        );

        let oracle = Oracle::unbounded(x0_lj4.len(), lj4_value_grad);
        let rlbfgs_out = minimize_rlbfgs(
            m,
            &oracle,
            x0_lj4.clone(),
            &Control::default()
                .with_gtol(opt_tol)
                .with_maxiter(300)
                .with_max_evals(2000),
            &Rlbfgs::default().with_grad_ratio(0.0),
        )
        .expect("lj4 rlbfgs run");
        let rlbfgs_egrad = l2(&lj4_value_grad(rlbfgs_out.coords.view()).1);
        assert!(
            rlbfgs_out.converged && rlbfgs_out.grad_norm < stop_bound && rlbfgs_egrad < stop_bound,
            "{label} RLBFGS failed to reach stationary point: egrad={rlbfgs_egrad:e}, report={rlbfgs_out:?}"
        );
        assert!(
            rlbfgs_out.value.abs() < energy_bound,
            "{label} RLBFGS shifted LJ4 energy mismatch: {}",
            rlbfgs_out.value
        );
    }

    // 3. Curvature diagnostics (scalar, Ricci, sectional, normal) are finite,
    //    satisfy the Gauss identity, and are strictly E(3)-invariant under 3D
    //    rotations and translations.
    let u_trimer = array![0.31, -0.22, 0.17, -0.19, 0.27, -0.11, -0.12, -0.05, -0.06];
    let v_trimer = array![-0.14, 0.29, -0.23, 0.25, -0.16, 0.19, -0.11, -0.13, 0.04];
    let u_lj4 = array![
        0.21, -0.14, 0.09, -0.18, 0.23, -0.11, 0.07, -0.19, 0.16, -0.10, 0.10, -0.14
    ];
    let v_lj4 = array![
        -0.12, 0.17, -0.21, 0.19, -0.08, 0.15, -0.16, 0.11, 0.08, 0.09, -0.20, -0.02
    ];

    let trimer_morse_damped = (
        "trimer-morse-damped",
        DescriptorManifold::new(
            make_morse_desc(),
            Some(vec![6u32, 7, 1]),
            CellSpec::Free,
            0.1,
        ),
    );
    let curvature_checks = [
        (
            &trimer_manifolds[0],
            &x0_trimer,
            &u_trimer,
            &v_trimer,
            false,
        ),
        (&trimer_morse_damped, &x0_trimer, &u_trimer, &v_trimer, true),
        // Free trimer SOAP: P = k = 3, OAS clamps to the identity, kappa = 0.
        (
            &trimer_manifolds[1],
            &x0_trimer,
            &u_trimer,
            &v_trimer,
            false,
        ),
        (&lj4_manifolds[0], &x0_lj4, &u_lj4, &v_lj4, false),
        (&lj4_manifolds[1], &x0_lj4, &u_lj4, &v_lj4, true),
    ];

    for ((label, m), x, u_raw, v_raw, expect_nontrivial) in curvature_checks {
        let u = m.project(x, u_raw);
        let v = m.project(x, v_raw);

        let scal0 = m.scalar_curvature(x.view()).expect("scalar curvature");
        let ric0 = m
            .ricci_curvature(x.view(), u.view())
            .expect("ricci curvature");
        let sec0 = m
            .sectional_curvature(x.view(), u.view(), v.view())
            .expect("sectional curvature");
        let nc0 = m
            .normal_curvature(x.view(), u.view())
            .expect("normal curvature");

        assert!(
            scal0.scalar_curvature.is_finite()
                && scal0.mean_curvature_norm.is_finite()
                && scal0.frobenius_ii_sq.is_finite()
                && ric0.ricci_uu.is_finite()
                && ric0.normalized_ricci.is_finite()
                && sec0.sectional_curvature.is_finite()
                && nc0.kappa_normal.is_finite(),
            "{label}: non-finite curvature diagnostic"
        );
        let saturated = m
            .shrinkage_at(x)
            .is_some_and(|rho| rho.to_bits() == 1.0_f64.to_bits());
        if expect_nontrivial {
            assert!(
                !saturated && scal0.frobenius_ii_sq > 0.0 && nc0.kappa_normal > 0.0,
                "{label}: expected strictly curved geometry, got frob={}, kappa_N={}, saturated={saturated}",
                scal0.frobenius_ii_sq,
                nc0.kappa_normal
            );
        } else if saturated {
            // P = k on this free chart, so the unclamped OAS coefficient exceeds 1.
            // rho = 1, W_eff = 0 and the second fundamental form is identically 0.
            assert_eq!(
                scal0.frobenius_ii_sq.to_bits(),
                0.0_f64.to_bits(),
                "{label}: saturated OAS Frobenius {}",
                scal0.frobenius_ii_sq
            );
            assert_eq!(
                nc0.kappa_normal.to_bits(),
                0.0_f64.to_bits(),
                "{label}: saturated OAS kappa {}",
                nc0.kappa_normal
            );
        }
        // Exact Gauss identity: S = ||H||^2 - ||II||_F^2.
        let gauss_err =
            (scal0.mean_curvature_norm.powi(2) - scal0.frobenius_ii_sq - scal0.scalar_curvature)
                .abs();
        assert!(
            gauss_err < inv_tol * (1.0 + scal0.frobenius_ii_sq),
            "{label}: Gauss scalar identity mismatch: err={gauss_err:e}"
        );

        for deg in [25.0_f64, 73.0] {
            let rot = axis_angle_rotation([0.37, -0.81, 0.45], deg.to_radians());
            let shift = [1.7, -2.3, 0.9];
            let x_rot = rotate_and_shift(&rot, shift, x);
            let u_rot = rotate_tangent(&rot, &u);
            let v_rot = rotate_tangent(&rot, &v);

            let scal_r = m
                .scalar_curvature(x_rot.view())
                .expect("rotated scalar curvature");
            let ric_r = m
                .ricci_curvature(x_rot.view(), u_rot.view())
                .expect("rotated ricci curvature");
            let sec_r = m
                .sectional_curvature(x_rot.view(), u_rot.view(), v_rot.view())
                .expect("rotated sectional curvature");
            let nc_r = m
                .normal_curvature(x_rot.view(), u_rot.view())
                .expect("rotated normal curvature");

            let scal_rel = (scal_r.scalar_curvature - scal0.scalar_curvature).abs()
                / (1.0 + scal0.scalar_curvature.abs());
            let ric_rel = (ric_r.normalized_ricci - ric0.normalized_ricci).abs()
                / (1.0 + ric0.normalized_ricci.abs());
            let sec_rel = (sec_r.sectional_curvature - sec0.sectional_curvature).abs()
                / (1.0 + sec0.sectional_curvature.abs());
            let nc_rel =
                (nc_r.kappa_normal - nc0.kappa_normal).abs() / (1.0 + nc0.kappa_normal.abs());

            assert!(
                scal_rel < inv_tol,
                "{label} scalar curvature not E(3)-invariant at {deg} deg: {} vs {} (rel={scal_rel:e})",
                scal_r.scalar_curvature,
                scal0.scalar_curvature
            );
            assert!(
                ric_rel < inv_tol,
                "{label} Ricci curvature not E(3)-invariant at {deg} deg: {} vs {} (rel={ric_rel:e})",
                ric_r.normalized_ricci,
                ric0.normalized_ricci
            );
            assert!(
                sec_rel < inv_tol,
                "{label} sectional curvature not E(3)-invariant at {deg} deg: {} vs {} (rel={sec_rel:e})",
                sec_r.sectional_curvature,
                sec0.sectional_curvature
            );
            assert!(
                nc_rel < inv_tol,
                "{label} normal curvature not E(3)-invariant at {deg} deg: {} vs {} (rel={nc_rel:e})",
                nc_r.kappa_normal,
                nc0.kappa_normal
            );
        }
    }
}

/// Pairwise Morse parameters `(i, j, d_e, alpha, r_e)` for a 6-atom system:
/// a fixed 2x2 Cu(100)-like bottom substrate layer (atoms `0..4`, strained
/// relative to `r_e` so substrate reaction forces are strongly nonzero) plus a
/// moving adsorbate dimer (atoms `4..6`) relaxing over the 4-fold hollow site.
const SLAB_MORSE_PAIRS: [(usize, usize, f64, f64, f64); 15] = [
    // Substrate-substrate nearest neighbors and diagonals (atoms 0..4, frozen)
    (0, 1, 4.0, 1.6, 2.50),
    (0, 2, 4.0, 1.6, 2.50),
    (1, 3, 4.0, 1.6, 2.50),
    (2, 3, 4.0, 1.6, 2.50),
    (0, 3, 1.0, 1.4, 3.50),
    (1, 2, 1.0, 1.4, 3.50),
    // Substrate -> lower adsorbate atom 4
    (0, 4, 2.5, 1.5, 2.45),
    (1, 4, 2.5, 1.5, 2.45),
    (2, 4, 2.5, 1.5, 2.45),
    (3, 4, 2.5, 1.5, 2.45),
    // Substrate -> upper adsorbate atom 5
    (0, 5, 0.8, 1.3, 3.35),
    (1, 5, 0.8, 1.3, 3.35),
    (2, 5, 0.8, 1.3, 3.35),
    (3, 5, 0.8, 1.3, 3.35),
    // Adsorbate-adsorbate bond
    (4, 5, 10.0, 1.8, 1.18),
];

fn slab_adsorbate_init() -> Array1<f64> {
    array![
        // Frozen 2x2 substrate layer (atoms 0..4)
        0.00, 0.00, 0.00, 2.56, 0.00, 0.00, 0.00, 2.56, 0.00, 2.56, 2.56, 0.00,
        // Moving adsorbate dimer above the hollow site (atoms 4..6)
        1.12, 1.38, 1.85, 1.54, 1.09, 2.98,
    ]
}

/// Constant energy of the frozen substrate-substrate pairs at the fixed slab
/// geometry, subtracted from `slab_value_grad` so the constant substrate offset
/// does not dominate the adsorbate energy while leaving gradients and Hessians
/// exact.
fn slab_substrate_energy_ref() -> f64 {
    let x0 = slab_adsorbate_init();
    let mut e_sub = 0.0;
    for (i, j, d_e, alpha, r_e) in SLAB_MORSE_PAIRS.into_iter().take(6) {
        let d = [
            x0[3 * j] - x0[3 * i],
            x0[3 * j + 1] - x0[3 * i + 1],
            x0[3 * j + 2] - x0[3 * i + 2],
        ];
        let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let one_minus_ex = 1.0 - (-alpha * (r - r_e)).exp();
        e_sub += d_e * one_minus_ex * one_minus_ex;
    }
    e_sub
}

fn slab_value_grad(x: ArrayView1<'_, f64>) -> (f64, Array1<f64>) {
    let mut e = -slab_substrate_energy_ref();
    let mut g = Array1::<f64>::zeros(x.len());
    let r2_floor = mach_eps() * mach_eps();
    for (i, j, d_e, alpha, r_e) in SLAB_MORSE_PAIRS {
        let d = [
            x[3 * j] - x[3 * i],
            x[3 * j + 1] - x[3 * i + 1],
            x[3 * j + 2] - x[3 * i + 2],
        ];
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if r2 <= r2_floor {
            return (f64::INFINITY, Array1::from_elem(x.len(), f64::NAN));
        }
        let r = r2.sqrt();
        let ex = (-alpha * (r - r_e)).exp();
        let one_minus_ex = 1.0 - ex;
        e += d_e * one_minus_ex * one_minus_ex;
        let dv_dr = 2.0 * d_e * alpha * ex * one_minus_ex;
        let coeff = dv_dr / r;
        for ax in 0..3 {
            let f = coeff * d[ax];
            g[3 * j + ax] += f;
            g[3 * i + ax] -= f;
        }
    }
    (e, g)
}

fn slab_hvp(x: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
    let mut out = Array1::<f64>::zeros(x.len());
    for (i, j, d_e, alpha, r_e) in SLAB_MORSE_PAIRS {
        let d = [
            x[3 * j] - x[3 * i],
            x[3 * j + 1] - x[3 * i + 1],
            x[3 * j + 2] - x[3 * i + 2],
        ];
        let dv = [
            v[3 * j] - v[3 * i],
            v[3 * j + 1] - v[3 * i + 1],
            v[3 * j + 2] - v[3 * i + 2],
        ];
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        let r = r2.sqrt();
        let ex = (-alpha * (r - r_e)).exp();
        let dv_dr = 2.0 * d_e * alpha * ex * (1.0 - ex);
        let d2v_dr2 = 2.0 * d_e * alpha * alpha * ex * (2.0 * ex - 1.0);
        let c1 = dv_dr / r;
        let c2 = (d2v_dr2 - c1) / r2;
        let d_dot_dv = d[0] * dv[0] + d[1] * dv[1] + d[2] * dv[2];
        for ax in 0..3 {
            let hv = c1 * dv[ax] + c2 * d_dot_dv * d[ax];
            out[3 * j + ax] += hv;
            out[3 * i + ax] -= hv;
        }
    }
    out
}

fn make_soap_slab_desc() -> Arc<dyn Descriptor> {
    Arc::new(
        SoapDescriptor::new(SoapConfig {
            cutoff: 4.5,
            smoothing: CutoffSmoothing::PolynomialC2 { width: 0.6 },
            gaussian_width: 0.35,
            max_radial: 3,
            max_angular: 2,
            radial_basis: RadialBasisKind::Gto,
            species_vocab: vec![6, 29],
            aggregation: Aggregation::PerAtom,
            normalization: Normalization::None,
            ..Default::default()
        })
        .expect("soap slab descriptor"),
    )
}

fn slice_l2(s: &[f64]) -> f64 {
    dot2(s, s).max(0.0).sqrt()
}

fn assert_frozen_zero(v: &Array1<f64>, n_frozen: usize, label: &str, op: &str) {
    for (i, &val) in v.iter().take(n_frozen).enumerate() {
        assert_eq!(
            val, 0.0,
            "{label} {op}: expected exact 0.0 on frozen coord {i}, got {val:e}"
        );
    }
}

fn assert_frozen_pinned(x: &Array1<f64>, y: &Array1<f64>, n_frozen: usize, label: &str, op: &str) {
    for (i, (&xi, &yi)) in x.iter().zip(y.iter()).take(n_frozen).enumerate() {
        assert_eq!(
            yi.to_bits(),
            xi.to_bits(),
            "{label} {op}: frozen coord {i} moved from {xi} to {yi}"
        );
    }
}

#[test]
fn frozen_substrate_slab_preserves_constraints_and_matches_free_subspace_fd() {
    let x = slab_adsorbate_init();
    let species = vec![29u32, 29, 29, 29, 6, 6];
    let frozen_atoms = [true, true, true, true, false, false];
    let n_frozen = 12usize;
    let expected_frozen_coords: Vec<bool> = (0..x.len()).map(|i| i < n_frozen).collect();
    let slab_cell = CellSpec::Orthorhombic {
        lengths: [7.68, 7.68, 16.0],
        periodic: [true, true, false],
    };

    let (_, egrad) = slab_value_grad(x.view());
    let egrad_slice = egrad.as_slice().expect("contiguous egrad");
    assert!(
        slice_l2(&egrad_slice[..n_frozen]) > 0.5,
        "frozen substrate must carry a strong nonzero Euclidean reaction force"
    );

    // Raw probe vectors carry large nonzero entries on frozen substrate coords (0..12)
    // and small displacements on moving adsorbate coords (12..18).
    let v_raw = array![
        1.30, -0.95, 0.72, -1.10, 0.84, -0.63, 0.91, -1.25, 0.48, -0.77, 0.66, -1.04, 0.06, -0.05,
        0.04, -0.04, 0.07, -0.05,
    ];
    let u_raw = array![
        -0.88, 1.42, -0.55, 0.79, -1.18, 0.93, -0.64, 0.51, -1.09, 1.22, -0.83, 0.47, -0.05, 0.08,
        -0.04, 0.06, -0.05, 0.07,
    ];
    let d_raw = array![
        0.67, -1.15, 0.89, -0.54, 1.08, -0.76, 1.19, -0.62, 0.81, -0.95, 0.73, -0.58, 0.05, -0.03,
        0.04, -0.04, 0.06, -0.04,
    ];

    let eq_tol = ((x.len() - n_frozen) as f64) * mach_eps().powf(0.75);
    let h = unit_roundoff().powf(0.375);
    let fd_tol = mach_eps().powf(0.4);
    let t2 = 0.5 * unit_roundoff().powf(0.125);
    let t1 = 2.0 * t2;

    let cases = [
        (
            "morse-slab-free-fixed",
            DescriptorManifold::new(
                make_morse_desc(),
                Some(species.clone()),
                CellSpec::Free,
                0.2,
            )
            .with_unit_trace(false)
            .with_frozen_atoms(frozen_atoms),
            make_morse_desc(),
            CellSpec::Free,
            true,
        ),
        (
            "soap-slab-pbc-fixed",
            DescriptorManifold::new(make_soap_slab_desc(), Some(species.clone()), slab_cell, 0.2)
                .with_unit_trace(false)
                .with_frozen_atoms(frozen_atoms),
            make_soap_slab_desc(),
            slab_cell,
            true,
        ),
        (
            "soap-slab-pbc-oas",
            DescriptorManifold::oas(make_soap_slab_desc(), Some(species.clone()), slab_cell)
                .with_frozen_atoms(frozen_atoms),
            make_soap_slab_desc(),
            slab_cell,
            false,
        ),
    ];

    for (label, m, desc, cell, is_fixed_weight) in &cases {
        assert_eq!(
            m.frozen_coordinates(),
            Some(expected_frozen_coords.as_slice()),
            "{label}: frozen_coordinates accessor mismatch"
        );
        assert_eq!(m.required_dim(x.len()), Ok(()));
        assert_eq!(m.required_dim(x.len() - 3), Err(x.len()));

        // 1. Horizontal basis Z has k = 6 free DOFs (no rigid modes subtracted),
        //    vanishes strictly on frozen coordinates, and satisfies Z^T Z = I_6.
        let metric = m.pullback_metric(x.view()).expect("slab pullback metric");
        assert_eq!(
            metric.free_dim(),
            6,
            "{label}: expected 6 free DOFs on 2 moving atoms"
        );
        let z_cols = metric.z_basis();
        for (a, col_a) in z_cols.iter().enumerate() {
            for (i, &val) in col_a.iter().take(n_frozen).enumerate() {
                assert_eq!(
                    val, 0.0,
                    "{label}: Z[{i}, {a}] nonzero on frozen coordinate"
                );
            }
            for (b, col_b) in z_cols.iter().enumerate() {
                let ip = dot2(col_a, col_b);
                let expected = if a == b { 1.0 } else { 0.0 };
                assert!(
                    (ip - expected).abs() < (z_cols.len() as f64) * mach_eps(),
                    "{label}: Z^T Z[{a}, {b}] = {ip}, expected {expected}"
                );
            }
        }

        // 2. Strict zero motion on frozen coordinates across all manifold operations.
        let v_proj = m.project(&x, &v_raw);
        let u_proj = m.project(&x, &u_raw);
        let d_proj = m.project(&x, &d_raw);
        assert_frozen_zero(&v_proj, n_frozen, label, "project(v)");
        assert_frozen_zero(&u_proj, n_frozen, label, "project(u)");
        assert_frozen_zero(&d_proj, n_frozen, label, "project(d)");
        for (i, (&vp, &vr)) in v_proj.iter().zip(v_raw.iter()).enumerate().skip(n_frozen) {
            assert!(
                (vp - vr).abs() < eq_tol,
                "{label}: free coord {i} altered by project: got={vp}, raw={vr}"
            );
        }

        // Inner product and norm must be strictly insensitive to frozen components.
        let ip_raw = m.inner(&x, &u_raw, &v_raw);
        let ip_proj = m.inner(&x, &u_proj, &v_proj);
        assert!(
            (ip_raw - ip_proj).abs() < eq_tol * (1.0 + ip_proj.abs()),
            "{label}: inner product leaked frozen components: raw={ip_raw}, proj={ip_proj}"
        );
        assert!(
            (m.norm(&x, &v_raw) - m.norm(&x, &v_proj)).abs() < eq_tol * (1.0 + m.norm(&x, &v_proj)),
            "{label}: norm leaked frozen components"
        );

        let rgrad = m.egrad2rgrad(&x, &egrad);
        assert_frozen_zero(&rgrad, n_frozen, label, "egrad2rgrad");
        assert!(
            l2(&rgrad) > mach_eps().sqrt(),
            "{label}: expected nonzero free Riemannian gradient"
        );

        let y_exp = m.geodesic_step(&x, &v_raw).expect("frozen geodesic step");
        assert!(Manifold::exp(m, &x, &v_raw).is_none());
        assert_frozen_pinned(&x, &y_exp, n_frozen, label, "geodesic_step");
        assert!(
            l2(&(&y_exp - &x)) > mach_eps().sqrt(),
            "{label}: exp produced zero displacement on free atoms"
        );

        let y_ret = m.retract(&x, &v_raw);
        assert_frozen_pinned(&x, &y_ret, n_frozen, label, "retract(geodesic)");

        let m_linear = m.clone().with_geodesic_retraction(false);
        let y_lin = m_linear.retract(&x, &v_raw);
        assert_frozen_pinned(&x, &y_lin, n_frozen, label, "retract(linear)");

        let pt = m
            .connection_transport(&x, &d_raw, &u_raw)
            .expect("frozen connection_transport");
        assert!(Manifold::parallel_transport_along(m, &x, &d_raw, &u_raw).is_none());
        assert_frozen_zero(&pt, n_frozen, label, "connection_transport");

        let tu = m.transport(&x, &y_exp, &u_raw);
        let tv = m.transport(&x, &y_exp, &v_raw);
        assert_frozen_zero(&tu, n_frozen, label, "transport(u)");
        assert_frozen_zero(&tv, n_frozen, label, "transport(v)");
        let ip_y = m.inner(&y_exp, &tu, &tv);
        assert!(
            (ip_proj - ip_y).abs() < eq_tol * (1.0 + ip_proj.abs()),
            "{label}: Cholesky-polar transport not isometric on free subspace: g_x={ip_proj}, g_y={ip_y}"
        );

        let hv = slab_hvp(&x, &v_proj);
        let hu = slab_hvp(&x, &u_proj);
        let rhv = m
            .ehess2rhess(&x, &egrad, &hv, &v_proj)
            .expect("frozen ehess2rhess(v)");
        let rhu = m
            .ehess2rhess(&x, &egrad, &hu, &u_proj)
            .expect("frozen ehess2rhess(u)");
        assert_frozen_zero(&rhv, n_frozen, label, "ehess2rhess(v)");
        assert_frozen_zero(&rhu, n_frozen, label, "ehess2rhess(u)");
        let sym_lhs = m.inner(&x, &u_proj, &rhv);
        let sym_rhs = m.inner(&x, &v_proj, &rhu);
        assert!(
            (sym_lhs - sym_rhs).abs() < eq_tol * (1.0 + sym_lhs.abs() + sym_rhs.abs()),
            "{label}: frozen ehess2rhess not self-adjoint: lhs={sym_lhs}, rhs={sym_rhs}"
        );

        let gamma = m
            .christoffel(x.view(), u_raw.view(), v_raw.view())
            .expect("frozen christoffel");
        assert_frozen_zero(&gamma, n_frozen, label, "christoffel");

        // 3. Finite-difference verification of Riemannian gradient on the free subspace.
        for c in n_frozen..x.len() {
            let mut e_c = Array1::<f64>::zeros(x.len());
            e_c[c] = 1.0;
            let lhs = m.inner(&x, &rgrad, &e_c);
            let ep = slab_value_grad((&x + &(&e_c * h)).view()).0;
            let em = slab_value_grad((&x - &(&e_c * h)).view()).0;
            let fd = (ep - em) / (2.0 * h);
            let bound = fd_tol * (1.0 + fd.abs());
            assert!(
                (lhs - fd).abs() < bound,
                "{label} coord {c}: rgrad FD mismatch: g(rgrad, e_c)={lhs}, fd={fd}"
            );
        }

        let v_unit = &v_proj / l2(&v_proj);
        let xp_geo = m
            .geodesic_step(&x, &(&v_unit * h))
            .expect("geodesic step +h v");
        let xm_geo = m
            .geodesic_step(&x, &(&v_unit * (-h)))
            .expect("geodesic step -h v");
        let fd_geo =
            (slab_value_grad(xp_geo.view()).0 - slab_value_grad(xm_geo.view()).0) / (2.0 * h);
        let lhs_geo = m.inner(&x, &rgrad, &v_unit);
        assert!(
            (lhs_geo - fd_geo).abs() < fd_tol * (1.0 + fd_geo.abs()),
            "{label}: geodesic directional derivative FD mismatch: g(rgrad, v)={lhs_geo}, fd={fd_geo}"
        );

        // 4. Exact O(||v||^3) geodesic retraction vs O(||v||^2) linear retraction
        //    on the free subspace.
        let w_eff = metric.weights();
        let lam = metric.eff_damping();
        let j0 = metric.jacobian();
        let p0 = Array1::from_vec(metric.values().expect("cached values").to_vec());
        let jv = j0.dot(&v_unit);

        let tangential_residual = |y: &Array1<f64>, t: f64| -> f64 {
            let y_coords = unpack_coords(y);
            let y_sys = SystemView::new(&y_coords, Some(&species), *cell, None).expect("y sys");
            let py = Array1::from_vec(desc.compute(&y_sys).expect("desc compute"));
            let dp = &py - &p0 - &(&jv * t);
            let w_dp: Array1<f64> = dp
                .iter()
                .zip(w_eff.iter())
                .map(|(&dpi, &wi)| wi * dpi)
                .collect();
            let dx_err = y - &x - &(&v_unit * t);
            let raw_res = j0.t().dot(&w_dp) + &(&dx_err * lam);
            l2(&m.project(&x, &raw_res))
        };

        let v1 = &v_unit * t1;
        let v2 = &v_unit * t2;
        let y_lin_1 = m_linear.retract(&x, &v1);
        let y_lin_2 = m_linear.retract(&x, &v2);
        let y_exp_1 = m
            .geodesic_step(&x, &v1)
            .expect("frozen geodesic step at t1");
        let y_exp_2 = m
            .geodesic_step(&x, &v2)
            .expect("frozen geodesic step at t2");
        let y_ret_2 = m.retract(&x, &v2);

        assert_frozen_pinned(&x, &y_exp_2, n_frozen, label, "exp(t2)");
        assert_frozen_pinned(&x, &y_ret_2, n_frozen, label, "retract(t2)");
        assert!(
            l2(&(&y_ret_2 - &y_exp_2)) < eq_tol,
            "{label}: small-step frozen retract diverged from exp"
        );

        let e_lin_1 = tangential_residual(&y_lin_1, t1);
        let e_lin_2 = tangential_residual(&y_lin_2, t2);
        let e_geo_1 = tangential_residual(&y_exp_1, t1);
        let e_geo_2 = tangential_residual(&y_exp_2, t2);
        let ratio_lin = e_lin_1 / e_lin_2;
        let ratio_geo = e_geo_1 / e_geo_2;
        assert!(
            ratio_lin > 3.5 && ratio_lin < 4.5,
            "{label}: expected O(t^2) linear ratio ~4, got {ratio_lin} (e1={e_lin_1:e}, e2={e_lin_2:e})"
        );
        assert!(
            ratio_geo > 7.0 && ratio_geo < 9.0,
            "{label}: expected O(t^3) geodesic ratio ~8, got {ratio_geo} (e1={e_geo_1:e}, e2={e_geo_2:e})"
        );
        assert!(
            e_geo_2 * 10.0 < e_lin_2,
            "{label}: geodesic retraction must reduce tangential drift >10x on free subspace: geo={e_geo_2:e}, lin={e_lin_2:e}"
        );

        // 5. On globally fixed-weight frozen manifolds, covariant Hessian and
        //    first-order Levi-Civita parallel transport match central FD directly
        //    without any moving-basis horizontal lift.
        if *is_fixed_weight {
            let xp = &x + &(&v_proj * h);
            let xm = &x - &(&v_proj * h);
            let (_, gp) = slab_value_grad(xp.view());
            let (_, gm) = slab_value_grad(xm.view());
            let d_v_rgrad = (&m.egrad2rgrad(&xp, &gp) - &m.egrad2rgrad(&xm, &gm)) / (2.0 * h);
            let gamma_vr = m
                .christoffel(x.view(), v_proj.view(), rgrad.view())
                .expect("frozen christoffel[v, rgrad]");
            let cov_fd = d_v_rgrad + &gamma_vr;
            for (idx, (&got, &expected)) in rhv.iter().zip(cov_fd.iter()).enumerate() {
                let err = (got - expected).abs();
                let bound = fd_tol * (1.0 + expected.abs());
                assert!(
                    err < bound,
                    "{label}[{idx}]: frozen ehess2rhess vs covariant FD mismatch: got={got}, fd={expected}"
                );
            }

            let d_unit = &d_proj / l2(&d_proj);
            let g0 = m.inner(&x, &u_proj, &v_proj);
            let ip_at = |t: f64| -> f64 {
                let td = &d_unit * t;
                let y = m
                    .geodesic_step(&x, &td)
                    .expect("geodesic step along frozen chart");
                let ut = m
                    .connection_transport(&x, &td, &u_proj)
                    .expect("frozen connection u");
                let vt = m
                    .connection_transport(&x, &td, &v_proj)
                    .expect("frozen connection v");
                m.inner(&y, &ut, &vt)
            };
            let deriv = (ip_at(h) - ip_at(-h)) / (2.0 * h);
            assert!(
                deriv.abs() < fd_tol * (1.0 + g0.abs()),
                "{label}: frozen parallel_transport_along violated metric compatibility: deriv={deriv:e}"
            );
        }
    }

    // 6. End-to-end RTR and RLBFGS convergence on the periodic frozen-substrate
    //    SOAP OAS slab manifold: adsorbate relaxes to stationarity while the
    //    4 frozen substrate atoms remain bit-for-bit fixed despite large forces.
    //
    //    Unlike the unfrustrated trimer and LJ4 clusters (where every bond
    //    attains r_ij = r_e and E(x*) = 0), the 9 adsorbate Morse bonds on the
    //    4-fold hollow site are geometrically frustrated (E(x*) ≈ 3.77e-4 > 0
    //    with nonzero individual bond tensions |dV_b/dr| ∈ [0.018, 0.062]).
    //    Evaluating pair distances r_b in binary64 introduces an irreducible
    //    energy roundoff floor ε_f ~ O(u * Σ |V'_b| r_b) ≈ 1.1e-17 (peak ~5e-17).
    //
    //    - RTR combines the exact second-order Riemannian HVP with manopt's
    //      `rho_regularization` shift (max(|f|, 1) * ε_mach * 1e3 >> ε_f),
    //      accepting Newton steps inside the energy roundoff band and driving
    //      the analytic gradient below `rtr_tol = u^0.55`.
    //    - RLBFGS (Huang-Absil-Gallivan Algorithm 2) relies strictly on Armijo
    //      function-value decrease without a differentiated retraction. Near x*,
    //      quadratic excess ΔE = 1/2 egrad^T H^{-1} egrad cannot be resolved
    //      below ε_f, giving the sharp Rayleigh-quotient floor
    //        ||rgrad||_G ≳ sqrt(2 ε_f λ_max(G^{-1} H)).
    //      At the C_4v-symmetric hollow site, lateral dimer bending has a soft
    //      SOAP eigenvalue λ_min(G_hat) ≈ 0.02 while λ_xy(H) ≈ 12.3, yielding
    //      λ_max(G^{-1} H) ≈ 360..600 and an Armijo floor ~ 1.0e-7 (requesting
    //      u^0.55 ≈ 1.7e-9 demands ΔE ≈ 3e-21 << ε_f). Setting
    //      `rlbfgs_tol = u^0.40` (≈ 4.15e-7) keeps ΔE ≳ 1.4e-16 (> 13 σ_f)
    //      above the binary64 energy jitter while verifying strong Riemannian
    //      stationarity, the exact unit-trace Euclidean bound
    //      ||egrad_free||_2 <= sqrt(k) ||rgrad||_G, and agreement with RTR's
    //      stationary configuration.
    let m_slab_oas = &cases[2].1;
    let free_dim = x.len() - n_frozen;
    let rtr_tol = unit_roundoff().powf(0.55);
    let rtr_stop_bound = unit_roundoff().powf(0.45);
    let rlbfgs_tol = unit_roundoff().powf(0.40);
    let rlbfgs_egrad_bound = (free_dim as f64).sqrt() * rlbfgs_tol;
    let agree_tol = unit_roundoff().powf(0.35);

    let rtr_out = minimize_rtr(
        m_slab_oas,
        x.clone(),
        |z| slab_value_grad(z.view()).0,
        |z| slab_value_grad(z.view()).1,
        slab_hvp,
        RtrOptions::default()
            .with_grad_tol(rtr_tol)
            .with_max_iter(150),
    );
    assert_frozen_pinned(&x, &rtr_out.x, n_frozen, "soap-slab-pbc-oas", "RTR");
    let rtr_eg = slab_value_grad(rtr_out.x.view()).1;
    let rtr_eg_slice = rtr_eg.as_slice().expect("contiguous rtr egrad");
    assert!(
        rtr_out.grad_norm < rtr_stop_bound && slice_l2(&rtr_eg_slice[n_frozen..]) < rtr_stop_bound,
        "slab RTR did not converge free subspace: rgrad={}, free_egrad={:e}, out={rtr_out:?}",
        rtr_out.grad_norm,
        slice_l2(&rtr_eg_slice[n_frozen..])
    );
    assert!(
        slice_l2(&rtr_eg_slice[..n_frozen]) > 0.5,
        "slab RTR should retain nonzero reaction forces on frozen substrate"
    );

    let oracle = Oracle::unbounded(x.len(), slab_value_grad);
    let rlbfgs_out = minimize_rlbfgs(
        m_slab_oas,
        &oracle,
        x.clone(),
        &Control::default()
            .with_gtol(rlbfgs_tol)
            .with_maxiter(300)
            .with_max_evals(2000),
        &Rlbfgs::default().with_grad_ratio(0.0),
    )
    .expect("slab rlbfgs run");
    assert_frozen_pinned(
        &x,
        &rlbfgs_out.coords,
        n_frozen,
        "soap-slab-pbc-oas",
        "RLBFGS",
    );
    let rlbfgs_eg = slab_value_grad(rlbfgs_out.coords.view()).1;
    let rlbfgs_eg_slice = rlbfgs_eg.as_slice().expect("contiguous rlbfgs egrad");
    assert!(
        rlbfgs_out.converged
            && rlbfgs_out.grad_norm < rlbfgs_tol
            && slice_l2(&rlbfgs_eg_slice[n_frozen..]) < rlbfgs_egrad_bound,
        "slab RLBFGS did not converge free subspace: free_egrad={:e}, report={rlbfgs_out:?}",
        slice_l2(&rlbfgs_eg_slice[n_frozen..])
    );
    assert!(
        l2(&(&rlbfgs_out.coords - &rtr_out.x)) < agree_tol,
        "slab RLBFGS and RTR converged to different minima: ||dx||={:e}, tol={agree_tol:e}",
        l2(&(&rlbfgs_out.coords - &rtr_out.x))
    );
    assert!(
        slice_l2(&rlbfgs_eg_slice[..n_frozen]) > 0.5,
        "slab RLBFGS should retain nonzero reaction forces on frozen substrate"
    );
}
