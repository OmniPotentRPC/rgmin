//! Compile the canonical compatibility header as C using the public include tree.

#![cfg(feature = "capi")]

mod consumer;

use std::mem::{offset_of, size_of, size_of_val};
use std::ptr::null;

use rgmin::ffi::{
    RGMIN_ABI_VERSION_MINOR, RGMIN_PRECON_EXP, rgmin_conjugacy_t, rgmin_control_t,
    rgmin_eigen_options_t, rgmin_eigen_params_t, rgmin_exp_t, rgmin_precon_t, rgmin_rcg_options_t,
    rgmin_rlbfgs_t, rgmin_rtr_tcg_result_t, rgmin_scg_options_t, rgmin_scg_params_t,
    rgmin_scg_step_tolerance_t,
};
use rgmin::{
    Control, EigenParams, ExpParams, NoiseFloor, RcgOptions, Rlbfgs, ScgOptions, ScgParams,
    ScgStepTolerance,
};

/// The public header exposes the current compatibility stamp.
#[test]
fn public_c_header_compiles_and_checks_the_abi() {
    consumer::compile_and_run("tests/ffi_smoke.c", "rgmin_public_c_header", &[]);
}

#[test]
fn c_header_reads_the_noise_floor_stop() {
    consumer::compile_and_run("tests/c_noise_floor.c", "rgmin_c_noise_floor", &[]);
}

/// librgmin re-exports the eindir-core C ABI, so a C caller of
/// `rgmin_minimize_eindir` links it alone.
#[test]
fn c_caller_builds_eindir_objectives_through_librgmin_alone() {
    let ran = consumer::compile_and_run("tests/c_eindir.c", "rgmin_c_eindir", &[]);
    let stdout = String::from_utf8_lossy(&ran.stdout);
    assert!(
        stdout.contains("eindir re-export ok"),
        "the eindir consumer did not finish: {stdout}"
    );
}

#[test]
fn c_header_reads_the_new_stops_through_the_xts_aliases() {
    consumer::compile_and_run("tests/c_xts_stops.c", "rgmin_c_xts_stops", &[]);
}

/// ABI minor 56. The C record matches the Rust record, and the new entries
/// answer the same quadratics, radius rule, and deflated mode as the Rust API.
#[test]
fn c_header_checks_rigid_quotient_tcg_and_projected_modes() {
    let size = size_of::<rgmin_rtr_tcg_result_t>().to_string();
    consumer::compile_and_run("tests/c_manifold_rtr.c", "rgmin_c_manifold_rtr", &[size]);
}

/// ABI minor 73. The C consumer checks the secant equation, symmetry,
/// the curvature skip, and null or negative `n`.
#[test]
fn c_header_updates_a_dense_bfgs_hessian() {
    consumer::compile_and_run("tests/c_bfgs_hessian.c", "rgmin_c_bfgs_hessian", &[]);
}

/// ABI minor 75. The C consumer checks the hand rank-one update, both
/// skips, and a null pointer or `n == 0`.
#[test]
fn c_header_updates_a_dense_sr1_hessian() {
    consumer::compile_and_run("tests/c_sr1_hessian.c", "rgmin_c_sr1_hessian", &[]);
}

/// The exported symbol is a real function, so this pointer probe exits 0.
#[test]
fn c_header_links_the_sr1_hessian_probe() {
    consumer::compile_and_run("tests/c_sr1_probe.c", "rgmin_c_sr1_probe", &[]);
}

/// ABI minor 82. LAMMPS `alpha0` 0 starts a FIRE and a FIRE 2.0 session.
#[test]
fn c_header_steps_a_fire_session_with_lammps_alpha0_zero() {
    consumer::compile_and_run("tests/c_fire_alpha0.c", "rgmin_c_fire_alpha0", &[]);
}

#[test]
fn c_header_reads_riemannian_cg_through_the_xts_aliases() {
    assert_eq!(RGMIN_ABI_VERSION_MINOR, 87);
    consumer::compile_and_run("tests/c_xts_rcg.c", "rgmin_c_xts_rcg", &[]);
}

#[test]
fn c_header_streams_central_composite_points_in_mask_order() {
    consumer::compile_and_run("tests/c_ccd.c", "rgmin_c_ccd", &[]);
}

/// ABI minor 76. The C consumer checks the BB2 scale, the curvature
/// span, null and huge lengths, and the xts aliases.
#[test]
fn c_header_scales_and_gates_an_lbfgs_pair() {
    consumer::compile_and_run("tests/c_lbfgs_helpers.c", "rgmin_c_lbfgs_helpers", &[]);
}

#[test]
fn c_header_steps_the_overlay_free_methods_through_the_fused_callback() {
    consumer::compile_and_run("tests/c_step_fg_methods.c", "rgmin_c_step_fg_methods", &[]);
}

#[cfg(feature = "highs")]
#[test]
fn c_header_routes_and_clears_the_highs_callback() {
    consumer::compile_and_run("tests/c_highs_callback.c", "rgmin_c_highs_callback", &[]);
}

/// Bit patterns of a field's elements, as the C side reads them.
trait Words {
    fn words(&self) -> Vec<u64>;
}

impl Words for f64 {
    fn words(&self) -> Vec<u64> {
        vec![self.to_bits()]
    }
}

impl Words for usize {
    fn words(&self) -> Vec<u64> {
        vec![*self as u64]
    }
}

impl Words for u32 {
    fn words(&self) -> Vec<u64> {
        vec![u64::from(*self)]
    }
}

impl Words for i32 {
    fn words(&self) -> Vec<u64> {
        vec![u64::from(*self as u32)]
    }
}

impl<T> Words for *const T {
    fn words(&self) -> Vec<u64> {
        vec![*self as usize as u64]
    }
}

impl<T> Words for *mut T {
    fn words(&self) -> Vec<u64> {
        vec![*self as usize as u64]
    }
}

impl Words for Option<rgmin::ffi::rgmin_observer_fn> {
    fn words(&self) -> Vec<u64> {
        vec![self.map(|callback| callback as usize).unwrap_or(0) as u64]
    }
}

impl<const N: usize> Words for [f64; N] {
    fn words(&self) -> Vec<u64> {
        self.iter().map(|v| v.to_bits()).collect()
    }
}

/// `NAME:SIZE` for the record, then `NAME:OFFSET:SIZE:BITS` for each field
/// element. The struct literal names every field, so a field added to a
/// record does not compile until it has a default here.
macro_rules! record {
    ($ty:ident { $($field:ident: $value:expr),* $(,)? }) => {{
        let want = $ty { $($field: $value),* };
        let mut args = vec![format!("{}:{}", stringify!($ty), size_of::<$ty>())];
        $(
            let words = Words::words(&want.$field);
            let size = size_of_val(&want.$field) / words.len();
            for (i, bits) in words.iter().enumerate() {
                let mut name = format!("{}.{}", stringify!($ty), stringify!($field));
                if words.len() > 1 {
                    name.push_str(&format!("[{i}]"));
                }
                let offset = offset_of!($ty, $field) + i * size;
                args.push(format!("{name}:{offset}:{size}:{bits:016x}"));
            }
        )*
        args
    }};
}

/// Each initializer, called over 0x40 stack bytes, gives the Rust default
/// in every field, as C reads it through the header.
#[test]
fn c_initializers_hold_the_rust_defaults() {
    let control = Control::default();
    let exp = ExpParams::default();
    let lengths = exp.lengths.unwrap_or([0.0; 3]);
    let rlbfgs = Rlbfgs::default();
    let rcg = RcgOptions::default();
    let scg = ScgParams::default();
    let eigen = EigenParams::default();
    let mut args = record!(rgmin_control_t {
        maxiter: control.maxiter,
        gtol: control.gtol,
        istep: control.istep,
        memory: 0,
        maxmove: control.maxmove.unwrap_or(0.0),
        noise_eps: control.noise_floor.map_or(0.0, |floor| floor.eps_g),
        noise_c: NoiseFloor::new(0.0).c,
        require_convergence: 0,
        noise_eps_f: control
            .noise_floor
            .and_then(|floor| floor.eps_f)
            .unwrap_or(0.0),
        observer: None,
        observer_user: std::ptr::null_mut(),
    });
    args.extend(record!(rgmin_exp_t {
        a: exp.a,
        c_stab: exp.c_stab,
        mu: exp.mu.unwrap_or(f64::NAN),
        r_nn: exp.r_nn.unwrap_or(f64::NAN),
        r_cut: exp.r_cut.unwrap_or(f64::NAN),
        length_x: lengths[0],
        length_y: lengths[1],
        length_z: lengths[2],
        recalc_mu: i32::from(exp.recalc_mu),
    }));
    args.extend(record!(rgmin_rlbfgs_t {
        memory: rlbfgs.memory,
        cautious_slope: rlbfgs.cautious_slope,
        armijo: rlbfgs.armijo,
        backtrack: rlbfgs.backtrack,
        linesearch_max: rlbfgs.linesearch_max,
        grad_ratio: rlbfgs.grad_ratio,
    }));
    args.extend(record!(rgmin_rcg_options_t {
        beta: 1,
        transport: 0,
        linesearch: 0,
        grad_tol: rcg.grad_tol,
        max_iter: rcg.max_iter,
        initial_step: rcg.initial_step,
    }));
    args.extend(record!(rgmin_scg_params_t {
        sigma0: scg.sigma0,
        lambda: scg.lambda,
        lambda_limit: scg.lambda_limit,
        tol_sol: scg.tol_sol,
        tol_func: scg.tol_func,
        conjugacy: rgmin_conjugacy_t::RGMIN_CONJUGACY_POLAK_RIBIERE as i32,
    }));
    let step_tolerance = match ScgOptions::default().step_tolerance {
        ScgStepTolerance::AbsoluteInfinity => {
            rgmin_scg_step_tolerance_t::RGMIN_SCG_ABSOLUTE_INFINITY
        }
        ScgStepTolerance::RelativeEuclidean => {
            rgmin_scg_step_tolerance_t::RGMIN_SCG_RELATIVE_EUCLIDEAN
        }
    };
    args.extend(record!(rgmin_scg_options_t {
        step_tolerance: step_tolerance as i32,
    }));
    args.extend(record!(rgmin_eigen_params_t {
        kind: eigen.kind as i32,
        nev: eigen.nev as u32,
        krylov: eigen.krylov as u32,
        max_iter: eigen.max_iter as u32,
        tol: eigen.tol,
    }));
    args.extend(record!(rgmin_eigen_options_t {
        degree: eigen.degree as u32,
        extra: eigen.extra as u32,
    }));
    args.extend(record!(rgmin_precon_t {
        struct_size: size_of::<rgmin_precon_t>() as u32,
        kind: RGMIN_PRECON_EXP,
        c_stab: f64::NAN,
        mu: f64::NAN,
        r_cut: f64::NAN,
        cell: [0.0; 3],
        numbers: null(),
        natoms: 0,
        ghost_z: null(),
        ghost_pos: null(),
        nghost: 0,
        nbr_i: null(),
        nbr_j: null(),
        nbr_r: null(),
        npairs: 0,
        anchor_i: null(),
        anchor_r: null(),
        nanchor: 0,
        exp_a: f64::NAN,
        bonds: null(),
        nbonds: 0,
        angles: null(),
        nangles: 0,
        dihedrals: i32::from(rgmin::LindhParams::default().dihedrals),
        geometry_kind: 0,
    }));
    consumer::compile_and_run("tests/c_defaults.c", "rgmin_c_defaults", &args);
}
