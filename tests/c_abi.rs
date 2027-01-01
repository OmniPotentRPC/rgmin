//! Drive the DLPack C waist from Rust (Rosenbrock 2D).

#![cfg(feature = "capi")]

use std::os::raw::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

use dlpk::sys::{DLDeviceType, DLManagedTensorVersioned};
use eindir_core::ffi::{
    EINDIR_ABI_FEATURE_BATCH, EINDIR_ABI_FEATURE_GRADIENT, eindir_abi_stamp_t,
    eindir_core_abi_stamp, eindir_objective_t, eindir_status_t,
};
use ndarray::{Array1, Array2};
use rgmin::bfgs_hessian_update_checked;
use rgmin::ffi::{
    rgmin_abi_compatible, rgmin_abi_stamp, rgmin_accept_t, rgmin_backward_error_floor,
    rgmin_bfgs_hessian_update, rgmin_conjugacy_t, rgmin_control_default, rgmin_control_t,
    rgmin_eigen_kind_t, rgmin_eigen_options_t, rgmin_eigen_params_t, rgmin_eigenpair_ex_t,
    rgmin_eigenpair_t, rgmin_exp_t, rgmin_gromacs_steep_max_constraint_shrinks, rgmin_last_error,
    rgmin_lowest_eigenpair, rgmin_lowest_eigenpairs, rgmin_lowest_eigenpairs_ex,
    rgmin_lowest_mode_t, rgmin_method_from_name, rgmin_method_t, rgmin_minimize,
    rgmin_minimize_eindir, rgmin_minimize_eindir_opts, rgmin_minimize_eindir_opts_sized,
    rgmin_minimize_opts, rgmin_minimize_opts_sized, rgmin_minimize_rcg, rgmin_minimize_scg,
    rgmin_observer_action_t, rgmin_observer_fn, rgmin_precond_fn, rgmin_rcg_options_default,
    rgmin_report_t, rgmin_scg_params_t, rgmin_solver_clear_exp, rgmin_solver_create,
    rgmin_solver_exp_mu, rgmin_solver_free, rgmin_solver_gradient_calls, rgmin_solver_hvp_calls,
    rgmin_solver_set_accept, rgmin_solver_set_ase_linesearch, rgmin_solver_set_cell_block,
    rgmin_solver_set_exp, rgmin_solver_set_exp_mu_floor, rgmin_solver_set_fixed_h0,
    rgmin_solver_set_gromacs_cg, rgmin_solver_set_gromacs_lbfgs, rgmin_solver_set_gromacs_steep,
    rgmin_solver_set_quickmin_cell, rgmin_solver_set_quickmin_variant, rgmin_solver_step,
    rgmin_solver_step_fg, rgmin_solver_step_hvp, rgmin_sr1_hessian_update, rgmin_status_t,
    rgmin_stop_t, rgmin_tensor_borrow_cpu_f64, rgmin_tensor_free,
};
unsafe extern "C" fn quadratic_eval(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> eindir_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 2);
    unsafe { *value_out = *p * *p + *p.add(1) * *p.add(1) };
    eindir_status_t::EINDIR_SUCCESS
}

unsafe extern "C" fn quadratic_grad(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> eindir_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 2);
    let (gp, gn) = unsafe { cpu_f64(g) };
    assert_eq!(gn, 2);
    unsafe {
        *(gp as *mut f64) = 2.0 * *p;
        *(gp as *mut f64).add(1) = 2.0 * *p.add(1);
    }
    eindir_status_t::EINDIR_SUCCESS
}

fn quadratic_objective() -> Box<eindir_objective_t> {
    Box::new(eindir_objective_t {
        dim: 2,
        low: std::ptr::null_mut(),
        high: std::ptr::null_mut(),
        eval_fn: quadratic_eval,
        grad_fn: Some(quadratic_grad),
        user_data: std::ptr::null_mut(),
        free_fn: None,
        descriptor: std::ptr::null(),
    })
}

unsafe fn cpu_f64(t: *const DLManagedTensorVersioned) -> (*const f64, usize) {
    let dl = unsafe { &(*t).dl_tensor };
    let n = unsafe { *dl.shape as usize };
    let p = unsafe { (dl.data as *const u8).add(dl.byte_offset as usize) as *const f64 };
    (p, n)
}

unsafe extern "C" fn rosen_eval(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 2);
    let x0 = unsafe { *p };
    let x1 = unsafe { *p.add(1) };
    unsafe {
        *value_out = 100.0 * (x1 - x0 * x0).powi(2) + (1.0 - x0).powi(2);
    }
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn rosen_evalgrad(
    user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let n = unsafe { &mut *(user as *mut usize) };
    *n += 1;
    let ev = unsafe { rosen_eval(std::ptr::null_mut(), x, value_out) };
    if ev != rgmin_status_t::RGMIN_SUCCESS {
        return ev;
    }
    unsafe { rosen_grad(std::ptr::null_mut(), x, g) }
}

unsafe extern "C" fn rosen_grad(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 2);
    let x0 = unsafe { *p };
    let x1 = unsafe { *p.add(1) };
    let t = x1 - x0 * x0;
    let (gp, gn) = unsafe { cpu_f64(g as *const _) };
    assert_eq!(gn, 2);
    unsafe {
        *(gp as *mut f64) = -400.0 * x0 * t + 2.0 * (x0 - 1.0);
        *(gp as *mut f64).add(1) = 200.0 * t;
    }
    rgmin_status_t::RGMIN_SUCCESS
}

#[test]
fn c_abi_lbfgs_rosenbrock() {
    let mut x = [-1.2, 1.0];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
    assert!(!xt.is_null());
    let ctrl = rgmin_control_t {
        maxiter: 200,
        gtol: 1e-10,
        istep: 0.1,
        memory: 10,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let st = unsafe {
        rgmin_minimize(
            Some(rosen_eval),
            Some(rosen_grad),
            std::ptr::null_mut(),
            xt,
            &ctrl,
            rgmin_method_t::RGMIN_LBFGS,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert!(out.value < 1e-6, "C ABI L-BFGS value {}", out.value);
    assert!((x[0] - 1.0).abs() < 1e-3);
    assert!((x[1] - 1.0).abs() < 1e-3);
}

unsafe extern "C" fn quad_eval(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    let mut acc = 0.0;
    for i in 0..n {
        let xi = unsafe { *p.add(i) };
        acc += xi * xi;
    }
    unsafe { *value_out = acc };
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn quad_grad(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    let (gp, gn) = unsafe { cpu_f64(g as *const _) };
    assert_eq!(n, gn);
    for i in 0..n {
        unsafe { *(gp as *mut f64).add(i) = 2.0 * *p.add(i) };
    }
    rgmin_status_t::RGMIN_SUCCESS
}

#[test]
fn c_abi_gromacs_lbfgs_reaches_the_max_force_tolerance() {
    let mut x = [3.0, -4.0, 1.0];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), x.len()) };
    assert!(!xt.is_null());
    let ctrl = rgmin_control_t {
        maxiter: 100,
        gtol: 1e-3,
        istep: 1.0,
        memory: 0,
        maxmove: -1.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_BUDGET,
        converged: 0,
    };
    let status = unsafe {
        rgmin_minimize(
            Some(quad_eval),
            Some(quad_grad),
            std::ptr::null_mut(),
            xt,
            &ctrl,
            rgmin_method_t::RGMIN_GROMACS_LBFGS,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS);
    assert_eq!(
        out.stop,
        rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        "steps={}, value={}, force={}",
        out.steps,
        out.value,
        out.grad_norm
    );
    assert!(out.grad_norm < ctrl.gtol);
    assert!(out.steps > 0);
}

unsafe extern "C" fn quadratic_curv(
    _user: *mut c_void,
    _x: *const DLManagedTensorVersioned,
    d: *const DLManagedTensorVersioned,
    curv_out: *mut f64,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(d) };
    let mut acc = 0.0;
    for i in 0..n {
        let di = unsafe { *p.add(i) };
        acc += 2.0 * di * di;
    }
    unsafe { *curv_out = acc };
    rgmin_status_t::RGMIN_SUCCESS
}

#[test]
fn c_abi_scg_quadratic_bowl_with_exact_curvature() {
    let mut x = [3.0, -4.0];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
    assert!(!xt.is_null());
    let ctrl = rgmin_control_t {
        maxiter: 50,
        gtol: 1e-10,
        istep: 1.0,
        memory: 0,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let params = rgmin_scg_params_t {
        sigma0: 1e-4,
        lambda: 1.0,
        lambda_limit: 1e60,
        tol_sol: 1e-10,
        tol_func: 1e-12,
        conjugacy: rgmin_conjugacy_t::RGMIN_CONJUGACY_LIU_STOREY as i32,
    };
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let st = unsafe {
        rgmin_minimize_scg(
            Some(quad_eval),
            Some(quad_grad),
            Some(quadratic_curv),
            std::ptr::null_mut(),
            xt,
            &ctrl,
            &params,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert!(out.value < 1e-8, "C ABI SCG value {}", out.value);
    assert!(x[0].abs() < 1e-4);
    assert!(x[1].abs() < 1e-4);
}

fn scg_bowl_ctrl() -> rgmin_control_t {
    rgmin_control_t {
        maxiter: 50,
        gtol: 1e-10,
        istep: 1.0,
        memory: 0,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    }
}

fn scg_bowl_params(conjugacy: i32) -> rgmin_scg_params_t {
    rgmin_scg_params_t {
        sigma0: 1e-4,
        lambda: 1.0,
        lambda_limit: 1e60,
        tol_sol: 1e-10,
        tol_func: 1e-12,
        conjugacy,
    }
}

fn last_error_text() -> String {
    unsafe { std::ffi::CStr::from_ptr(rgmin_last_error()) }
        .to_string_lossy()
        .into_owned()
}

#[test]
fn c_abi_scg_null_params_uses_netlab_polak_ribiere() {
    let mut x = [3.0, -4.0];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
    let ctrl = scg_bowl_ctrl();
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let st = unsafe {
        rgmin_minimize_scg(
            Some(quad_eval),
            Some(quad_grad),
            Some(quadratic_curv),
            std::ptr::null_mut(),
            xt,
            &ctrl,
            std::ptr::null(),
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert!(out.value < 1e-8, "null-params SCG value {}", out.value);
    assert!(x[0].abs() < 1e-4);
    assert!(x[1].abs() < 1e-4);
}

/// `2^60 + x0`, flat to the last bit under SCG's damped steps. `user` is
/// an `AtomicUsize` evaluation count; from 10000 on the value is NaN.
unsafe extern "C" fn flat_eval(
    user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    let calls = unsafe { &*(user as *const AtomicUsize) };
    let (p, _) = unsafe { cpu_f64(x) };
    let value = if calls.fetch_add(1, Ordering::Relaxed) >= 10_000 {
        f64::NAN
    } else {
        1_152_921_504_606_846_976.0 + unsafe { *p }
    };
    unsafe { *value_out = value };
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn flat_grad(
    _user: *mut c_void,
    _x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let (gp, gn) = unsafe { cpu_f64(g as *const _) };
    for i in 0..gn {
        unsafe { *(gp as *mut f64).add(i) = if i == 0 { 1.0 } else { 0.0 } };
    }
    rgmin_status_t::RGMIN_SUCCESS
}

#[test]
fn c_abi_scg_unlimited_fit_stops_on_a_flat_plateau() {
    let calls = AtomicUsize::new(0);
    let mut x = [0.0, 0.0];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
    let ctrl = rgmin_control_t {
        maxiter: 0,
        gtol: 0.0,
        ..scg_bowl_ctrl()
    };
    let params = rgmin_scg_params_t {
        lambda_limit: f64::INFINITY,
        tol_sol: 0.0,
        tol_func: 1e-8,
        ..scg_bowl_params(rgmin_conjugacy_t::RGMIN_CONJUGACY_POLAK_RIBIERE as i32)
    };
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let st = unsafe {
        rgmin_minimize_scg(
            Some(flat_eval),
            Some(flat_grad),
            None,
            &calls as *const AtomicUsize as *mut c_void,
            xt,
            &ctrl,
            &params,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS, "{}", last_error_text());
    assert_eq!(out.stop, rgmin_stop_t::RGMIN_STOP_STEP_TOLERANCE);
    assert_eq!(out.steps, 2);
    assert_eq!(out.grad_norm, 1.0);
}

fn scg_one_step_length(maxmove: f64) -> f64 {
    let start = [3.0, -4.0];
    let mut x = start;
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
    let ctrl = rgmin_control_t {
        maxiter: 1,
        maxmove,
        noise_eps: 0.0,
        noise_c: 0.0,
        ..scg_bowl_ctrl()
    };
    let params = scg_bowl_params(rgmin_conjugacy_t::RGMIN_CONJUGACY_POLAK_RIBIERE as i32);
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let st = unsafe {
        rgmin_minimize_scg(
            Some(quad_eval),
            Some(quad_grad),
            Some(quadratic_curv),
            std::ptr::null_mut(),
            xt,
            &ctrl,
            &params,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    ((x[0] - start[0]).powi(2) + (x[1] - start[1]).powi(2)).sqrt()
}

#[test]
fn c_abi_scg_positive_maxmove_bounds_the_step() {
    // Exact curvature 200 and damping 1 x 100 give alpha = 1/3 along
    // (-6, 8), a step of length 10/3.
    let free = scg_one_step_length(0.0);
    assert!((free - 10.0 / 3.0).abs() < 1e-12, "free step {free}");
    let bounded = scg_one_step_length(0.5);
    assert!((bounded - 0.5).abs() < 1e-12, "bounded step {bounded}");
}

#[test]
fn c_abi_scg_zero_conjugacy_is_fletcher_reeves() {
    let mut x = [3.0, -4.0];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
    let ctrl = scg_bowl_ctrl();
    let params = scg_bowl_params(rgmin_conjugacy_t::RGMIN_CONJUGACY_FLETCHER_REEVES as i32);
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let st = unsafe {
        rgmin_minimize_scg(
            Some(quad_eval),
            Some(quad_grad),
            Some(quadratic_curv),
            std::ptr::null_mut(),
            xt,
            &ctrl,
            &params,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert!(out.value < 1e-8, "FR SCG value {}", out.value);
    assert!(x[0].abs() < 1e-4);
    assert!(x[1].abs() < 1e-4);
}

#[test]
fn c_abi_scg_unknown_conjugacy_is_invalid() {
    let mut x = [3.0, -4.0];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
    let ctrl = scg_bowl_ctrl();
    let params = scg_bowl_params(99);
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let st = unsafe {
        rgmin_minimize_scg(
            Some(quad_eval),
            Some(quad_grad),
            Some(quadratic_curv),
            std::ptr::null_mut(),
            xt,
            &ctrl,
            &params,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(st, rgmin_status_t::RGMIN_INVALID_PARAMETER);
    assert!(
        last_error_text().contains("conjugacy"),
        "last_error={}",
        last_error_text()
    );
}

#[test]
fn c_abi_scg_method_t_codes_are_not_conjugacy() {
    let ctrl = scg_bowl_ctrl();
    for raw in [
        rgmin_method_t::RGMIN_FIRE as i32,
        rgmin_method_t::RGMIN_LIU_STOREY as i32,
    ] {
        let mut x = [3.0, -4.0];
        let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
        let params = scg_bowl_params(raw);
        let mut out = rgmin_report_t {
            value: 0.0,
            steps: 0,
            grad_norm: 0.0,
            stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
            converged: 0,
        };
        let st = unsafe {
            rgmin_minimize_scg(
                Some(quad_eval),
                Some(quad_grad),
                Some(quadratic_curv),
                std::ptr::null_mut(),
                xt,
                &ctrl,
                &params,
                &mut out,
            )
        };
        unsafe { rgmin_tensor_free(xt) };
        assert_eq!(
            st,
            rgmin_status_t::RGMIN_INVALID_PARAMETER,
            "method_t {raw} accepted as conjugacy"
        );
        assert!(
            last_error_text().contains("conjugacy"),
            "last_error for {raw}: {}",
            last_error_text()
        );
    }
}

#[test]
fn c_abi_eindir_objective_minimizes_without_taking_ownership() {
    let mut x = [3.0, -4.0];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
    assert!(!xt.is_null());
    let objective = quadratic_objective();
    let ctrl = rgmin_control_t {
        maxiter: 100,
        gtol: 1e-10,
        istep: 0.1,
        memory: 10,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let st = unsafe {
        rgmin_minimize_eindir(
            &*objective,
            &eindir_core_abi_stamp(),
            xt,
            &ctrl,
            rgmin_method_t::RGMIN_LBFGS,
            &mut out,
        )
    };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert!(out.value < 1e-12, "eindir objective value {}", out.value);
    assert!(x.iter().all(|value| value.abs() < 1e-5));
    assert_eq!(objective.dim, 2);
    unsafe { rgmin_tensor_free(xt) };
}

#[test]
fn c_abi_eindir_rejects_incompatible_stamp_before_evaluation() {
    let mut x = [3.0, -4.0];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
    let objective = quadratic_objective();
    let mut stamp = eindir_core_abi_stamp();
    stamp.objective_layout += 1;
    let ctrl = rgmin_control_t {
        maxiter: 1,
        gtol: 1e-10,
        istep: 0.1,
        memory: 10,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let st = unsafe {
        rgmin_minimize_eindir(
            &*objective,
            &stamp,
            xt,
            &ctrl,
            rgmin_method_t::RGMIN_LBFGS,
            &mut out,
        )
    };
    assert_eq!(st, rgmin_status_t::RGMIN_INVALID_PARAMETER);
    assert_eq!(x, [3.0, -4.0]);
    unsafe { rgmin_tensor_free(xt) };
}

fn eindir_run(
    x: &mut [f64; 2],
    maxiter: usize,
    error_on_unmet: Option<i32>,
) -> (rgmin_status_t, rgmin_report_t) {
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
    let objective = quadratic_objective();
    let ctrl = rgmin_control_t {
        maxiter,
        gtol: 1e-12,
        istep: 0.1,
        memory: 10,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let stamp = eindir_core_abi_stamp();
    let st = unsafe {
        match error_on_unmet {
            None => rgmin_minimize_eindir(
                &*objective,
                &stamp,
                xt,
                &ctrl,
                rgmin_method_t::RGMIN_LBFGS,
                &mut out,
            ),
            Some(flag) => rgmin_minimize_eindir_opts(
                &*objective,
                &stamp,
                xt,
                &ctrl,
                rgmin_method_t::RGMIN_LBFGS,
                flag,
                0,
                &mut out,
            ),
        }
    };
    unsafe { rgmin_tensor_free(xt) };
    (st, out)
}

/// The plain eindir entry keeps a spent budget `Ok`. The opts entry
/// with the flag set writes the same point and report, then returns the
/// typed status, as `rgmin_minimize_opts` does.
#[test]
fn c_abi_eindir_error_on_unmet_returns_the_typed_status_and_the_report() {
    let mut plain_x = [3.0, -4.0];
    let (plain, plain_out) = eindir_run(&mut plain_x, 1, None);
    assert_eq!(plain, rgmin_status_t::RGMIN_SUCCESS);
    assert_eq!(plain_out.stop, rgmin_stop_t::RGMIN_STOP_BUDGET);

    let mut off_x = [3.0, -4.0];
    let (off, off_out) = eindir_run(&mut off_x, 1, Some(0));
    assert_eq!(off, rgmin_status_t::RGMIN_SUCCESS);
    assert_eq!(off_x, plain_x);
    assert_eq!(off_out.stop, plain_out.stop);

    let mut unmet_x = [3.0, -4.0];
    let (unmet, out) = eindir_run(&mut unmet_x, 1, Some(1));
    assert_eq!(unmet, rgmin_status_t::RGMIN_UNMET_STOP);
    assert_eq!(out.stop, rgmin_stop_t::RGMIN_STOP_BUDGET);
    assert_eq!(out.steps, 1);
    assert_eq!(out.value, plain_out.value);
    assert_eq!(out.grad_norm, plain_out.grad_norm);
    assert_eq!(unmet_x, plain_x);
    assert_ne!(unmet_x, [3.0, -4.0]);
}

/// A run that meets `gtol` stays `Ok` with the flag set.
#[test]
fn c_abi_eindir_error_on_unmet_leaves_a_converged_run_ok() {
    let mut x = [3.0, -4.0];
    let (st, out) = eindir_run(&mut x, 100, Some(1));
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert_eq!(out.stop, rgmin_stop_t::RGMIN_STOP_TOLERANCE);
}

/// eindir-core 0.6 reports objective layout 1 and an objective one pointer
/// shorter than 0.8.1 (no descriptor). `rgmin_minimize_eindir` refuses that
/// stamp before it reads the objective. rgpot-core 3.8.0 still builds the
/// 0.6 stamp and exports the same `eindir_*` names, so a test binary cannot
/// link that crate beside eindir-core 0.8.1.
#[test]
fn c_abi_eindir_layout_1_stamp_is_refused() {
    let objective = quadratic_objective();
    let mut x = [2.0, -1.5];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), x.len()) };
    let ctrl = rgmin_control_t {
        maxiter: 100,
        gtol: 1e-8,
        istep: 0.1,
        memory: 10,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let native = eindir_core_abi_stamp();
    assert_eq!(native.objective_layout, 3);
    // The stamp eindir-core 0.6.0 returns: seven pointer-sized fields.
    let stamp = eindir_abi_stamp_t {
        abi_major: 1,
        abi_minor: 0,
        objective_layout: 1,
        objective_size: 7 * std::mem::size_of::<*const ()>(),
        objective_align: std::mem::align_of::<*const ()>(),
        dlpack_major: 1,
        dlpack_minor: 0,
        features: EINDIR_ABI_FEATURE_GRADIENT | EINDIR_ABI_FEATURE_BATCH,
    };
    assert_eq!(
        stamp.objective_size + std::mem::size_of::<*const ()>(),
        native.objective_size
    );
    let start = x;
    let status = unsafe {
        rgmin_minimize_eindir(
            &*objective,
            &stamp,
            xt,
            &ctrl,
            rgmin_method_t::RGMIN_LBFGS,
            &mut out,
        )
    };

    assert_eq!(status, rgmin_status_t::RGMIN_INVALID_PARAMETER);
    let err = last_error_text();
    assert!(
        err.contains("rgmin_minimize_eindir: incompatible eindir ABI stamp"),
        "{err}"
    );
    assert_eq!(x, start);
    assert_eq!(out.steps, 0);
    unsafe { rgmin_tensor_free(xt) };
}

#[test]
fn cuda_tagged_tensor_is_unsupported() {
    let mut x = [-1.2, 1.0];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
    assert!(!xt.is_null());
    unsafe {
        (*xt).dl_tensor.device.device_type = DLDeviceType::kDLCUDA;
    }
    let ctrl = rgmin_control_t {
        maxiter: 1,
        gtol: 1e-10,
        istep: 0.1,
        memory: 10,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let st = unsafe {
        rgmin_minimize(
            Some(rosen_eval),
            Some(rosen_grad),
            std::ptr::null_mut(),
            xt,
            &ctrl,
            rgmin_method_t::RGMIN_LBFGS,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(st, rgmin_status_t::RGMIN_UNSUPPORTED_DEVICE);
}

#[test]
fn c_abi_solver_step_keeps_lbfgs_history() {
    let mut warm = [-1.2, 1.0];
    let mut cold = [-1.2, 1.0];
    let ctrl = rgmin_control_t {
        maxiter: 80,
        gtol: 1e-10,
        istep: 0.1,
        memory: 10,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 2) };
    assert!(!session.is_null());
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    for _ in 0..80 {
        let xt = unsafe { rgmin_tensor_borrow_cpu_f64(warm.as_mut_ptr(), 2) };
        let st = unsafe {
            rgmin_solver_step(
                session,
                Some(rosen_eval),
                Some(rosen_grad),
                std::ptr::null_mut(),
                xt,
                &mut out,
            )
        };
        unsafe { rgmin_tensor_free(xt) };
        assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
        if out.grad_norm < 1e-8 {
            break;
        }
    }
    unsafe { rgmin_solver_free(session) };
    assert!(out.value < 1e-6, "session value {}", out.value);

    for _ in 0..80 {
        let one = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 2) };
        let xt = unsafe { rgmin_tensor_borrow_cpu_f64(cold.as_mut_ptr(), 2) };
        let st = unsafe {
            rgmin_solver_step(
                one,
                Some(rosen_eval),
                Some(rosen_grad),
                std::ptr::null_mut(),
                xt,
                &mut out,
            )
        };
        unsafe {
            rgmin_tensor_free(xt);
            rgmin_solver_free(one);
        }
        assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
        if out.grad_norm < 1e-8 {
            break;
        }
    }
    // A live session is L-BFGS. Recreating every step is steepest-plus-Wolfe.
    assert!(
        (warm[0] - 1.0).abs() < 1e-3,
        "warm end {} {}",
        warm[0],
        warm[1]
    );
}

/// `istep = 0` used to mean a raw `-g` first step. From `(-1.2, 1.0)`
/// every energy halving of it rises, so these sessions stayed at
/// `f = 24.2`. A unit first step accepts on its third trial, the
/// second halving, at `f = 6.321495`, under backtracking for BFGS and
/// the energy test for BB. A negative `maxmove` leaves the default
/// per-atom cap off. SR1 and SR2 open their trust region at the unit
/// length, refuse that trial and shrink, so their first call stays put.
#[test]
fn c_abi_default_istep_leaves_the_rosenbrock_start() {
    use rgmin::ffi::{rgmin_linesearch_t, rgmin_solver_set_linesearch};
    let ctrl = rgmin_control_t {
        maxiter: 80,
        gtol: 1e-10,
        istep: 0.0,
        memory: 0,
        maxmove: -1.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    for method in [
        rgmin_method_t::RGMIN_BFGS,
        rgmin_method_t::RGMIN_SR1,
        rgmin_method_t::RGMIN_SR2,
        rgmin_method_t::RGMIN_BB,
    ] {
        let mut x = [-1.2, 1.0];
        let session = unsafe { rgmin_solver_create(method, &ctrl, 2) };
        assert!(!session.is_null());
        let st = unsafe {
            rgmin_solver_set_linesearch(
                session,
                rgmin_linesearch_t::RGMIN_LINESEARCH_BACKTRACKING,
                1e-4,
                0.5,
                10,
            )
        };
        assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
        let mut out = rgmin_report_t {
            value: 0.0,
            steps: 0,
            grad_norm: 0.0,
            stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
            converged: 0,
        };
        let mut first = f64::NAN;
        for k in 0..80 {
            let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
            let st = unsafe {
                rgmin_solver_step(
                    session,
                    Some(rosen_eval),
                    Some(rosen_grad),
                    std::ptr::null_mut(),
                    xt,
                    &mut out,
                )
            };
            unsafe { rgmin_tensor_free(xt) };
            assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
            if k == 0 {
                first = out.value;
            }
            if out.grad_norm < 1e-8 {
                break;
            }
        }
        unsafe { rgmin_solver_free(session) };
        let trust = matches!(
            method,
            rgmin_method_t::RGMIN_SR1 | rgmin_method_t::RGMIN_SR2
        );
        let want = if trust { 24.2 } else { 6.321495 };
        assert!(
            (first - want).abs() < 1e-6,
            "{method:?} first step f = {first}"
        );
        assert!(out.value < 1e-6, "{method:?} ended at f = {}", out.value);
        if method != rgmin_method_t::RGMIN_BB {
            assert!(out.grad_norm < 1e-6, "{method:?} |g| = {}", out.grad_norm);
            assert!(
                (x[0] - 1.0).abs() < 1e-6 && (x[1] - 1.0).abs() < 1e-6,
                "{method:?} ended at {x:?}"
            );
        }
    }
}

/// One BB step on `x^2` from `x = 1` with `istep = 3` asks for `x = -5`.
/// A session from `rgmin_solver_create` opens with `RGMIN_ACCEPT_ENERGY`
/// and halves to `x = -0.5`. `RGMIN_ACCEPT_NONE`, the 0.5 default, takes
/// the step uphill.
#[test]
fn c_session_opens_with_energy_acceptance() {
    let ctrl = rgmin_control_t {
        maxiter: 10,
        gtol: 1e-10,
        istep: 3.0,
        memory: 0,
        maxmove: -1.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    for (accept, want) in [
        (None, -0.5),
        (Some(rgmin_accept_t::RGMIN_ACCEPT_ENERGY), -0.5),
        (Some(rgmin_accept_t::RGMIN_ACCEPT_NONE), -5.0),
    ] {
        let mut x = [1.0];
        let mut out = rgmin_report_t {
            value: 0.0,
            steps: 0,
            grad_norm: 0.0,
            stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
            converged: 0,
        };
        let st = unsafe {
            let session = rgmin_solver_create(rgmin_method_t::RGMIN_BB, &ctrl, 1);
            assert!(!session.is_null());
            if let Some(accept) = accept {
                rgmin_solver_set_accept(session, accept);
            }
            let xt = rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 1);
            let st = rgmin_solver_step(
                session,
                Some(quad_eval),
                Some(quad_grad),
                std::ptr::null_mut(),
                xt,
                &mut out,
            );
            rgmin_tensor_free(xt);
            rgmin_solver_free(session);
            st
        };
        assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS, "{accept:?}");
        assert_eq!(x, [want], "{accept:?}");
        assert_eq!(out.value, want * want, "{accept:?}");
    }
}

#[test]
fn version_is_nul_terminated() {
    let p = rgmin::ffi::rgmin_version();
    assert!(!p.is_null());
}

#[test]
fn fused_evalgrad_is_one_callback_per_oracle() {
    let mut x = [-1.2, 1.0];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
    let ctrl = rgmin_control_t {
        maxiter: 1,
        gtol: 1e-12,
        istep: 0.1,
        memory: 10,
        maxmove: 0.2,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 2) };
    assert!(!session.is_null());
    unsafe { rgmin_solver_set_accept(session, rgmin_accept_t::RGMIN_ACCEPT_NONE) };
    let mut calls = 0usize;
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let st = unsafe {
        rgmin_solver_step_fg(
            session,
            Some(rosen_evalgrad),
            (&mut calls as *mut usize).cast(),
            xt,
            &mut out,
        )
    };
    unsafe {
        rgmin_solver_free(session);
        rgmin_tensor_free(xt);
    }
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert!(calls >= 1, "fused oracle never ran");
}

unsafe extern "C" fn gapped_hvp(
    _user: *mut c_void,
    _x: *const DLManagedTensorVersioned,
    v: *const DLManagedTensorVersioned,
    hv_out: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let (vp, n) = unsafe { cpu_f64(v) };
    let (hp, hn) = unsafe { cpu_f64(hv_out as *const DLManagedTensorVersioned) };
    assert_eq!(n, hn);
    let hp = hp as *mut f64;
    unsafe {
        *hp = -8.0 * *vp;
        for i in 1..n {
            *hp.add(i) = 4.0 * *vp.add(i);
        }
    }
    rgmin_status_t::RGMIN_SUCCESS
}

#[test]
fn lowest_eigenpair_lanczos_recovers_gapped_mode() {
    let mut x = [0.0_f64; 6];
    let mut seed = [0.2, 0.7, 0.1, 0.0, 0.0, 0.0];
    let mut mode = [0.0_f64; 6];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 6) };
    let st = unsafe { rgmin_tensor_borrow_cpu_f64(seed.as_mut_ptr(), 6) };
    let mt = unsafe { rgmin_tensor_borrow_cpu_f64(mode.as_mut_ptr(), 6) };
    let params = rgmin_eigen_params_t {
        kind: rgmin_eigen_kind_t::RGMIN_EIGEN_LANCZOS as i32,
        nev: 1,
        krylov: 6,
        max_iter: 0,
        tol: 0.0,
    };
    let mut out = rgmin_lowest_mode_t {
        value: 0.0,
        actions: 0,
    };
    let status = unsafe {
        rgmin_lowest_eigenpair(
            Some(gapped_hvp),
            std::ptr::null_mut(),
            xt,
            st,
            mt,
            &params,
            &mut out,
        )
    };
    unsafe {
        rgmin_tensor_free(xt);
        rgmin_tensor_free(st);
        rgmin_tensor_free(mt);
    }
    assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS);
    assert!(out.value < 0.0, "curvature {}", out.value);
    assert!(mode[0].abs() > 0.9, "mode {mode:?}");
    assert!(out.actions <= 6);
}

#[test]
fn lowest_eigenpair_refuses_a_zero_start_vector() {
    let mut x = [0.0_f64; 6];
    let mut seed = [0.0_f64; 6];
    let mut mode = [42.0_f64; 6];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 6) };
    let st = unsafe { rgmin_tensor_borrow_cpu_f64(seed.as_mut_ptr(), 6) };
    let mt = unsafe { rgmin_tensor_borrow_cpu_f64(mode.as_mut_ptr(), 6) };
    let mut out = rgmin_lowest_mode_t {
        value: 17.0,
        actions: 19,
    };
    let status = unsafe {
        rgmin_lowest_eigenpair(
            Some(gapped_hvp),
            std::ptr::null_mut(),
            xt,
            st,
            mt,
            std::ptr::null(),
            &mut out,
        )
    };
    unsafe {
        rgmin_tensor_free(xt);
        rgmin_tensor_free(st);
        rgmin_tensor_free(mt);
    }
    assert_eq!(status, rgmin_status_t::RGMIN_INVALID_PARAMETER);
    assert!(
        last_error_text().contains("start vector"),
        "{}",
        last_error_text()
    );
    assert_eq!(mode, [42.0; 6]);
    assert_eq!((out.value, out.actions), (17.0, 19));
}

#[test]
fn lowest_eigenpair_elpa_is_unavailable() {
    let mut x = [0.0_f64; 4];
    let mut seed = [1.0, 0.0, 0.0, 0.0];
    let mut mode = [0.0_f64; 4];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 4) };
    let st = unsafe { rgmin_tensor_borrow_cpu_f64(seed.as_mut_ptr(), 4) };
    let mt = unsafe { rgmin_tensor_borrow_cpu_f64(mode.as_mut_ptr(), 4) };
    let params = rgmin_eigen_params_t {
        kind: rgmin_eigen_kind_t::RGMIN_EIGEN_ELPA as i32,
        nev: 1,
        krylov: 0,
        max_iter: 0,
        tol: 0.0,
    };
    let mut out = rgmin_lowest_mode_t {
        value: 0.0,
        actions: 0,
    };
    let status = unsafe {
        rgmin_lowest_eigenpair(
            Some(gapped_hvp),
            std::ptr::null_mut(),
            xt,
            st,
            mt,
            &params,
            &mut out,
        )
    };
    unsafe {
        rgmin_tensor_free(xt);
        rgmin_tensor_free(st);
        rgmin_tensor_free(mt);
    }
    assert_eq!(status, rgmin_status_t::RGMIN_UNAVAILABLE);
}

/// ABI minor 87 adds `rgmin_precon_hessian` and
/// `rgmin_solver_set_precon_lattice`.
/// ABI minor 80 adds `rgmin_solver_set_cell_block`.
/// ABI minor 79 lets `rgmin_solver_set_masses` refuse a table.
/// ABI minor 78 adds `rgmin_solver_set_exp_mu_floor`.
/// ABI minor 77 splits a Hessian curvature-floor refusal from the
/// same-bits skip. `RGMIN_HESSIAN_UPDATE_SKIPPED` stays 8.
/// ABI minor 76 adds `rgmin_lbfgs_bb2_inverse_scale` and
/// `rgmin_lbfgs_exclude_nonpositive_block`.
/// ABI minor 75 adds `rgmin_sr1_hessian_update`.
/// ABI minor 74 adds `rgmin_solver_set_cg_probe`.
/// ABI minor 73 adds `rgmin_bfgs_hessian_update`.
/// ABI minor 72 adds `rgmin_solver_set_highs_time_limit` and
/// `rgmin_solver_highs_timeouts`.
/// ABI minor 68 and layout revision 7 add `noise_eps_f` to
/// `rgmin_control_t` and `RGMIN_CONTROL_REVISION6_SIZE`.
/// ABI minor 65 adds `rgmin_rcg_options_default` and `rgmin_minimize_rcg`.
/// ABI minor 67 adds `RGMIN_GROMACS_LBFGS` and `rgmin_solver_set_gromacs_lbfgs`.
/// ABI minor 69 adds `rgmin_solver_set_fixed_h0` and
/// `rgmin_solver_set_ase_linesearch`.
/// ABI minor 57 adds `RGMIN_STOP_LINE_SEARCH_ROUNDING`.
/// ABI minor 54 adds `RGMIN_GROMACS_CG` and `rgmin_solver_set_gromacs_cg`.
/// ABI minor 56 adds `rgmin_manifold_rigid_quotient`, `rgmin_rtr_tcg_solve`,
/// `rgmin_rtr_radius_update`, `rgmin_lowest_eigenpair_on_manifold` and
/// `rgmin_lowest_eigenpairs_projected`.
/// ABI minor 52 adds `RGMIN_GROMACS_STEEP`, `RGMIN_STOP_MACHINE_PRECISION`,
/// `rgmin_solver_set_gromacs_steep`, and
/// `rgmin_gromacs_steep_max_constraint_shrinks`.
/// ABI minor 55 adds `require_convergence`, the report `converged` flag,
/// `RGMIN_NOT_CONVERGED`, `rgmin_solver_set_require_convergence`,
/// `rgmin_control_init`, and the `_sized` entries.
/// ABI minor 51 adds `rgmin_minimize_rlbfgs` and `rgmin_rlbfgs_default`.
/// ABI minor 64 makes the eindir one-shots name the entry that was called
/// in their errors. Minor 53 adds `rgmin_minimize_eindir_opts`. Minor 50 adds
/// `rgmin_solver_set_etol`, `rgmin_solver_set_max_evals`, their clear
/// functions, `rgmin_solver_evals` and the two stop codes. Minor 49 adds
/// the stop-status setters, the floor, and the `*_opts` one-shots. Minor 48
/// adds
/// `rgmin_solver_set_fire_cap_two_step_overshoot`. Minor 47 adds
/// `rgmin_solver_set_level_set` and
/// `rgmin_solver_clear_level_set`. Minor 46 adds `rgmin_control_default`
/// and the other struct initializers. Minor 45 is
/// `rgmin_solver_set_lbfgs_trust` and minor 44 is
/// `rgmin_solver_set_power`. Minor 43 is `rgmin_lbfgs_pairs_push_rho`,
/// minor 42 is `rgmin_lowest_eigenpairs_ex` and minor 39 is
/// `rgmin_lowest_eigenpairs`. Minors 40 and 41 are the 0.6.0 release and
/// the manifold API. ABI minor 80 adds `rgmin_solver_set_cell_block`.
/// ABI minor 81 adds the per-iteration observer, `RGMIN_STOP_OBSERVER`,
/// and layout revision 8. ABI minor 82 adds `rgmin_solver_set_fire_config`.
/// ABI minor 83 adds `RGMIN_MDMIN`. Minor 84 adds central composite designs.
/// Minor 85 adds `rgmin_solver_unresolved_curvature`.
/// Minor 86 adds `rgmin_legendre_rule`.
/// Minor 87 adds `rgmin_solver_set_precon_lattice` and `rgmin_precon_hessian`.
#[test]
fn abi_stamp_identifies_this_optimizer_layout() {
    let stamp = rgmin_abi_stamp();
    assert_eq!(stamp.abi_major, 1);
    assert_eq!(stamp.abi_minor, 87);
    assert_eq!(stamp.layout_revision, 8);
    assert_eq!(rgmin_stop_t::RGMIN_STOP_LINE_SEARCH_ROUNDING as i32, 9);
    assert_eq!(rgmin_stop_t::RGMIN_STOP_OBSERVER as i32, 10);
    assert_eq!(unsafe { rgmin_abi_compatible(&stamp) }, 1);
}

#[test]
fn legendre_outputs_match_the_library_and_integrate_monomials() {
    use rgmin::ffi::rgmin_legendre_rule;
    use rgmin::quadrature::{gauss_legendre, gauss_lobatto_legendre};
    for endpoints in 0..=1 {
        for n in (1 + endpoints as usize)..=16 {
            let reference = if endpoints == 0 {
                gauss_legendre(n)
            } else {
                gauss_lobatto_legendre(n)
            }
            .unwrap();
            let mut x = vec![f64::NAN; n + 1];
            let mut w = vec![f64::NAN; n + 1];
            // SAFETY: Both buffers are distinct and each holds n + 1 doubles.
            let status =
                unsafe { rgmin_legendre_rule(n, endpoints, x.as_mut_ptr(), w.as_mut_ptr(), n + 1) };
            assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS);
            assert!(x[n].is_nan() && w[n].is_nan());
            for i in 0..n {
                assert_eq!(x[i].to_bits(), reference.nodes[i].to_bits());
                assert_eq!(w[i].to_bits(), reference.weights[i].to_bits());
                assert!(w[i] > 0.0);
            }
            assert!(x[..n].windows(2).all(|pair| pair[0] < pair[1]));
            if endpoints == 1 {
                assert_eq!((x[0], x[n - 1]), (-1.0, 1.0));
            } else {
                assert!(x[0] > -1.0 && x[n - 1] < 1.0);
            }
            for k in 0..(2 * n - 2 * endpoints as usize) {
                let moment: f64 = (0..n).map(|i| w[i] * x[i].powi(k as i32)).sum();
                let exact = if k % 2 == 0 {
                    2.0 / (k + 1) as f64
                } else {
                    0.0
                };
                assert!((moment - exact).abs() <= 8.0 * f64::EPSILON, "n={n} k={k}");
            }
        }
    }
}

#[test]
fn c_abi_cell_block_takes_whole_atoms_inside_the_vector() {
    let ctrl = rgmin_control_t {
        maxiter: 1,
        gtol: 0.0,
        istep: 0.05,
        memory: 0,
        maxmove: 0.1,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 5) };
    assert!(!session.is_null());
    let cases = [
        (
            std::ptr::null_mut(),
            3,
            rgmin_status_t::RGMIN_INVALID_PARAMETER,
        ),
        (session, 2, rgmin_status_t::RGMIN_INVALID_PARAMETER),
        (session, 6, rgmin_status_t::RGMIN_INVALID_PARAMETER),
        (session, 3, rgmin_status_t::RGMIN_SUCCESS),
        (session, 5, rgmin_status_t::RGMIN_SUCCESS),
    ];
    for (handle, at, want) in cases {
        assert_eq!(
            unsafe { rgmin_solver_set_cell_block(handle, at, 0.01) },
            want,
            "at {at}"
        );
    }
    unsafe { rgmin_solver_free(session) };
}

unsafe extern "C" fn well_eval(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    WELL_CALLS.fetch_add(1, Ordering::Relaxed);
    let (p, n) = unsafe { cpu_f64(x) };
    let mut r2 = 0.0;
    for i in 0..n {
        let v = unsafe { *p.add(i) };
        r2 += v * v;
    }
    unsafe {
        *value_out = -0.5 * r2 + 0.25 * r2 * r2;
    }
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn well_grad(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    WELL_CALLS.fetch_add(1, Ordering::Relaxed);
    let (p, n) = unsafe { cpu_f64(x) };
    let (gp, gn) = unsafe { cpu_f64(g as *const _) };
    assert_eq!(n, gn);
    let mut r2 = 0.0;
    for i in 0..n {
        let v = unsafe { *p.add(i) };
        r2 += v * v;
    }
    for i in 0..n {
        let v = unsafe { *p.add(i) };
        unsafe { *(gp as *mut f64).add(i) = v * (r2 - 1.0) };
    }
    rgmin_status_t::RGMIN_SUCCESS
}

static WELL_CALLS: AtomicUsize = AtomicUsize::new(0);

/// ABI minor 74. A null session and a bad length are refused, and the
/// last-error text names the function. Zero clears the probe. On
/// negative curvature the probe takes the per-atom cap, which the line
/// search does not match in evaluation count.
#[test]
fn c_abi_cg_probe_takes_the_atom_cap() {
    use rgmin::ffi::{rgmin_solver_set_atom_maxmove, rgmin_solver_set_cg_probe};
    assert_eq!(
        unsafe { rgmin_solver_set_cg_probe(std::ptr::null_mut(), 0.01) },
        rgmin_status_t::RGMIN_INVALID_PARAMETER
    );
    let null_error = last_error_text();
    assert!(
        null_error.contains("rgmin_solver_set_cg_probe") && null_error.contains("null"),
        "{null_error}"
    );
    let ctrl = rgmin_control_t {
        maxiter: 4,
        gtol: 1e-12,
        istep: 0.2,
        memory: 0,
        maxmove: -1.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let one_step = |arm: &dyn Fn(*mut rgmin::ffi::rgmin_solver_t)| -> ([f64; 3], usize) {
        let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_POLAK_RIBIERE, &ctrl, 3) };
        assert!(!session.is_null());
        unsafe { rgmin_solver_set_atom_maxmove(session, 0.2) };
        arm(session);
        WELL_CALLS.store(0, Ordering::Relaxed);
        let mut x = [0.1_f64, 0.0, 0.0];
        let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 3) };
        let mut out = rgmin_report_t {
            value: 0.0,
            steps: 0,
            grad_norm: 0.0,
            stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
            converged: 0,
        };
        let st = unsafe {
            rgmin_solver_step(
                session,
                Some(well_eval),
                Some(well_grad),
                std::ptr::null_mut(),
                xt,
                &mut out,
            )
        };
        let calls = WELL_CALLS.load(Ordering::Relaxed);
        unsafe {
            rgmin_tensor_free(xt);
            rgmin_solver_free(session);
        }
        assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
        (x, calls)
    };
    let (probed, probed_calls) = one_step(&|session| unsafe {
        assert_eq!(
            rgmin_solver_set_cg_probe(session, 0.01),
            rgmin_status_t::RGMIN_SUCCESS
        );
        assert!(
            last_error_text().is_empty(),
            "a successful probe left {}",
            last_error_text()
        );
    });
    let (plain, plain_calls) = one_step(&|_| {});
    assert!((probed[0] - 0.3).abs() < 1e-12, "x={probed:?}");
    assert_eq!((probed[1], probed[2]), (0.0, 0.0));
    assert_ne!(
        probed_calls, plain_calls,
        "unset probe took the same evaluations"
    );
    for length in [-0.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let (x, calls) = one_step(&|session| unsafe {
            assert_eq!(
                rgmin_solver_set_cg_probe(session, 0.01),
                rgmin_status_t::RGMIN_SUCCESS
            );
            assert_eq!(
                rgmin_solver_set_cg_probe(session, length),
                rgmin_status_t::RGMIN_INVALID_PARAMETER
            );
            let message = last_error_text();
            assert!(
                message.contains("rgmin_solver_set_cg_probe")
                    && message.contains(&format!("{length}")),
                "{message}"
            );
        });
        assert_eq!(calls, probed_calls, "length {length} cleared the probe");
        assert!((x[0] - probed[0]).abs() < 1e-12, "x={x:?}");
    }
    let (cleared, cleared_calls) = one_step(&|session| unsafe {
        assert_eq!(
            rgmin_solver_set_cg_probe(session, -0.01),
            rgmin_status_t::RGMIN_INVALID_PARAMETER
        );
        assert_eq!(
            rgmin_solver_set_cg_probe(session, 0.0),
            rgmin_status_t::RGMIN_SUCCESS
        );
        let message = last_error_text();
        assert!(message.is_empty(), "clear left {message}");
    });
    assert_eq!(cleared_calls, plain_calls, "zero did not clear the probe");
    assert!((cleared[0] - plain[0]).abs() < 1e-12, "x={cleared:?}");
}

#[test]
fn an_unmet_c_stop_writes_the_report_and_returns_the_typed_status() {
    let mut x = [-1.2, 1.0];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
    let ctrl = rgmin_control_t {
        maxiter: 6,
        gtol: 1e-12,
        istep: 1.0,
        memory: 10,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let unmet = unsafe {
        rgmin_minimize_opts(
            Some(rosen_eval),
            Some(rosen_grad),
            std::ptr::null_mut(),
            xt,
            &ctrl,
            rgmin_method_t::RGMIN_LBFGS,
            1,
            0,
            &mut out,
        )
    };
    assert_eq!(unmet, rgmin_status_t::RGMIN_UNMET_STOP);
    assert_eq!(out.stop, rgmin_stop_t::RGMIN_STOP_BUDGET);
    assert_eq!(out.steps, 6);
    assert!(out.grad_norm > 0.0);
    let floor = unsafe { rgmin_backward_error_floor(out.value, x.as_ptr(), 2) };
    assert!(out.grad_norm > floor);

    let mut y = [-1.2, 1.0];
    let yt = unsafe { rgmin_tensor_borrow_cpu_f64(y.as_mut_ptr(), 2) };
    let plain = unsafe {
        rgmin_minimize(
            Some(rosen_eval),
            Some(rosen_grad),
            std::ptr::null_mut(),
            yt,
            &ctrl,
            rgmin_method_t::RGMIN_LBFGS,
            &mut out,
        )
    };
    unsafe {
        rgmin_tensor_free(xt);
        rgmin_tensor_free(yt);
    }
    assert_eq!(plain, rgmin_status_t::RGMIN_SUCCESS);
    assert_eq!(out.stop, rgmin_stop_t::RGMIN_STOP_BUDGET);
}

#[test]
fn c_abi_burdakov_radius_is_off_until_set() {
    use rgmin::ffi::{rgmin_solver_lbfgs_trust_radius, rgmin_solver_set_lbfgs_trust};
    assert_eq!(
        unsafe { rgmin_solver_set_lbfgs_trust(std::ptr::null_mut(), 0.5) },
        1
    );
    assert_eq!(
        unsafe { rgmin_solver_lbfgs_trust_radius(std::ptr::null()) },
        0.0
    );
    let ctrl = rgmin_control_t {
        maxiter: 4,
        gtol: 1e-8,
        istep: 1.0,
        memory: 8,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 2) };
    assert_eq!(unsafe { rgmin_solver_lbfgs_trust_radius(session) }, 0.0);
    assert_eq!(unsafe { rgmin_solver_set_lbfgs_trust(session, 0.4) }, 0);
    assert!((unsafe { rgmin_solver_lbfgs_trust_radius(session) } - 0.4).abs() < 1e-15);
    assert_eq!(unsafe { rgmin_solver_set_lbfgs_trust(session, 0.0) }, 0);
    assert_eq!(unsafe { rgmin_solver_lbfgs_trust_radius(session) }, 0.0);
    unsafe { rgmin_solver_free(session) };
}

/// The C adapter asks for a value and then a gradient at each point, one
/// evaluation, so only the gradient callback is counted.
unsafe extern "C" fn tallied_eval(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    unsafe { rosen_eval(std::ptr::null_mut(), x, value_out) }
}

unsafe extern "C" fn tallied_grad(
    user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    unsafe { &*(user as *const AtomicUsize) }.fetch_add(1, Ordering::SeqCst);
    unsafe { rosen_grad(std::ptr::null_mut(), x, g) }
}

fn stop_ctrl() -> rgmin_control_t {
    rgmin_control_t {
        maxiter: 5000,
        gtol: 1e-12,
        istep: 0.1,
        memory: 10,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    }
}

/// Steps a session to the first stop, with the oracle's own call count.
fn run_to_stop(
    session: *mut rgmin::ffi::rgmin_solver_t,
    calls: &AtomicUsize,
) -> (rgmin_report_t, usize) {
    let mut x = [-1.2, 1.0];
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_BUDGET,
        converged: 0,
    };
    let mut taken = 0;
    while out.stop == rgmin_stop_t::RGMIN_STOP_BUDGET && taken < 5000 {
        let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
        let st = unsafe {
            rgmin_solver_step(
                session,
                Some(tallied_eval),
                Some(tallied_grad),
                calls as *const AtomicUsize as *mut c_void,
                xt,
                &mut out,
            )
        };
        unsafe { rgmin_tensor_free(xt) };
        assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
        taken += 1;
    }
    (out, taken)
}

#[test]
fn c_abi_stop_codes_pin_energy_tolerance_and_evaluation_budget() {
    assert_eq!(
        rgmin_stop_t::RGMIN_STOP_ENERGY_TOLERANCE as i32,
        6,
        "code 6 means the energy-change tolerance was met"
    );
    assert_eq!(
        rgmin_stop_t::RGMIN_STOP_EVAL_BUDGET as i32,
        7,
        "code 7 means the evaluation budget was spent"
    );
}

#[test]
fn c_abi_etol_stops_a_session_before_the_gradient_does() {
    use rgmin::ffi::{rgmin_solver_clear_etol, rgmin_solver_evals, rgmin_solver_set_etol};
    let ctrl = stop_ctrl();
    let calls = AtomicUsize::new(0);
    let plain = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 2) };
    let (free, free_steps) = run_to_stop(plain, &calls);
    assert_eq!(free.stop, rgmin_stop_t::RGMIN_STOP_TOLERANCE);
    unsafe { rgmin_solver_free(plain) };

    calls.store(0, Ordering::SeqCst);
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 2) };
    assert_eq!(
        unsafe { rgmin_solver_set_etol(session, 1e-6) },
        rgmin_status_t::RGMIN_SUCCESS
    );
    let (cut, cut_steps) = run_to_stop(session, &calls);
    assert_eq!(cut.stop, rgmin_stop_t::RGMIN_STOP_ENERGY_TOLERANCE);
    assert!(cut_steps < free_steps, "{cut_steps} vs {free_steps}");
    assert_eq!(
        unsafe { rgmin_solver_evals(session) },
        calls.load(Ordering::SeqCst)
    );
    unsafe { rgmin_solver_free(session) };

    calls.store(0, Ordering::SeqCst);
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 2) };
    unsafe {
        rgmin_solver_set_etol(session, 1e-6);
        rgmin_solver_clear_etol(session);
    }
    let (back, back_steps) = run_to_stop(session, &calls);
    assert_eq!(back.stop, rgmin_stop_t::RGMIN_STOP_TOLERANCE);
    assert_eq!(back_steps, free_steps);
    assert_eq!(back.value.to_bits(), free.value.to_bits());
    unsafe { rgmin_solver_free(session) };
}

#[test]
fn c_abi_max_evals_stops_a_session_with_the_exact_count() {
    use rgmin::ffi::{
        rgmin_solver_clear_max_evals, rgmin_solver_evals, rgmin_solver_set_max_evals,
    };
    let ctrl = stop_ctrl();
    let calls = AtomicUsize::new(0);
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_POLAK_RIBIERE, &ctrl, 2) };
    assert_eq!(
        unsafe { rgmin_solver_set_max_evals(session, 30) },
        rgmin_status_t::RGMIN_SUCCESS
    );
    let (out, _) = run_to_stop(session, &calls);
    assert_eq!(out.stop, rgmin_stop_t::RGMIN_STOP_EVAL_BUDGET);
    let spent = unsafe { rgmin_solver_evals(session) };
    assert_eq!(spent, calls.load(Ordering::SeqCst));
    assert!(spent >= 30);
    unsafe { rgmin_solver_free(session) };

    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_POLAK_RIBIERE, &ctrl, 2) };
    unsafe {
        rgmin_solver_set_max_evals(session, 30);
        rgmin_solver_clear_max_evals(session);
    }
    let (out, _) = run_to_stop(session, &AtomicUsize::new(0));
    assert_eq!(out.stop, rgmin_stop_t::RGMIN_STOP_TOLERANCE);
    unsafe { rgmin_solver_free(session) };
}

#[test]
fn c_abi_refuses_invalid_stops_and_keeps_the_session() {
    use rgmin::ffi::{rgmin_solver_set_etol, rgmin_solver_set_max_evals};
    let refused = rgmin_status_t::RGMIN_INVALID_PARAMETER;
    assert_eq!(
        unsafe { rgmin_solver_set_etol(std::ptr::null_mut(), 1e-3) },
        refused
    );
    assert_eq!(
        unsafe { rgmin_solver_set_max_evals(std::ptr::null_mut(), 3) },
        refused
    );
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &stop_ctrl(), 2) };
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(unsafe { rgmin_solver_set_etol(session, bad) }, refused);
        let message = unsafe { std::ffi::CStr::from_ptr(rgmin_last_error()) }
            .to_string_lossy()
            .into_owned();
        assert!(message.contains("etol"), "{message}");
    }
    assert_eq!(unsafe { rgmin_solver_set_max_evals(session, 0) }, refused);
    let (out, _) = run_to_stop(session, &AtomicUsize::new(0));
    assert_eq!(out.stop, rgmin_stop_t::RGMIN_STOP_TOLERANCE);
    unsafe { rgmin_solver_free(session) };

    let swarm = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_PSO, &stop_ctrl(), 2) };
    assert_eq!(unsafe { rgmin_solver_set_etol(swarm, 1e-3) }, refused);
    assert_eq!(
        unsafe { rgmin_solver_set_max_evals(swarm, 3) },
        rgmin_status_t::RGMIN_SUCCESS
    );
    unsafe { rgmin_solver_free(swarm) };
}

/// On `f = x . x` from rest the first FIRE 2.0 move is `-2 dt^2 x`.
/// ABC divides it by `1 - (1 - 0.25)^1`, so `dt = 0.1` moves `-0.08 x`.
#[test]
fn c_abi_fire_preset_and_abc() {
    use rgmin::ffi::{
        rgmin_fire_preset_t, rgmin_solver_set_fire_abc,
        rgmin_solver_set_fire_cap_two_step_overshoot, rgmin_solver_set_fire_preset,
    };
    let ctrl = rgmin_control_t {
        maxiter: 10,
        gtol: 1e-12,
        istep: 0.1,
        memory: 0,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let guenole = rgmin_fire_preset_t::RGMIN_FIRE_PRESET_GUENOLE2020 as i32;
    let null = std::ptr::null_mut();
    assert_eq!(unsafe { rgmin_solver_set_fire_preset(null, guenole) }, 1);
    assert_eq!(unsafe { rgmin_solver_set_fire_abc(null, 1) }, 1);
    assert_eq!(
        unsafe { rgmin_solver_set_fire_cap_two_step_overshoot(null, 1) },
        1
    );
    let v1 = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_FIRE, &ctrl, 2) };
    assert_eq!(unsafe { rgmin_solver_set_fire_preset(v1, guenole) }, 1);
    assert_eq!(unsafe { rgmin_solver_set_fire_abc(v1, 1) }, 1);
    assert_eq!(
        unsafe { rgmin_solver_set_fire_cap_two_step_overshoot(v1, 1) },
        1
    );
    unsafe { rgmin_solver_free(v1) };
    for (abc, shrink) in [(0, 0.98), (1, 0.92)] {
        let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_FIRE2, &ctrl, 2) };
        assert_eq!(unsafe { rgmin_solver_set_fire_preset(session, 2) }, 1);
        assert_eq!(unsafe { rgmin_solver_set_fire_preset(session, guenole) }, 0);
        assert_eq!(unsafe { rgmin_solver_set_fire_abc(session, abc) }, 0);
        assert_eq!(
            unsafe { rgmin_solver_set_fire_cap_two_step_overshoot(session, 1) },
            0
        );
        let mut x = [0.5, -0.25];
        let mut out = rgmin_report_t {
            value: 0.0,
            steps: 0,
            grad_norm: 0.0,
            stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
            converged: 0,
        };
        let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
        let st = unsafe {
            rgmin_solver_step(
                session,
                Some(quad_eval),
                Some(quad_grad),
                std::ptr::null_mut(),
                xt,
                &mut out,
            )
        };
        unsafe {
            rgmin_tensor_free(xt);
            rgmin_solver_free(session);
        }
        // Higham (2002) Lemma 3.1, gamma_m = m u / (1 - m u), on |x0| = 0.5:
        // 14 roundings reach the mixed velocity, two make dt v and x + dx,
        // and two the expected value.
        let m = 18.0 * f64::EPSILON / 2.0;
        let tol = m / (1.0 - m) * 0.5;
        assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
        assert!((x[0] - 0.5 * shrink).abs() <= tol, "abc={abc} x={x:?}");
        assert!((x[1] + 0.25 * shrink).abs() <= tol, "abc={abc} x={x:?}");
    }
}

/// Two atoms at force 0.9 each: max-atom 0.9, RMS 0.52, two-norm 1.27.
/// At gtol 1 the max-atom and RMS sessions stop at the start and the
/// default session moves. Both hand back the gradient their report measured.
#[test]
fn c_abi_stop_norm_and_report_gradient() {
    use rgmin::ffi::{rgmin_solver_report_gradient, rgmin_solver_set_stop_norm, rgmin_stop_norm_t};
    let ctrl = rgmin_control_t {
        maxiter: 10,
        gtol: 1.0,
        istep: 0.1,
        memory: 0,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let max_atom = rgmin_stop_norm_t::RGMIN_STOP_NORM_MAX_ATOM as i32;
    assert_eq!(
        unsafe { rgmin_solver_set_stop_norm(std::ptr::null_mut(), max_atom) },
        1
    );
    let mut probe = [0.0; 6];
    let st = unsafe { rgmin_solver_report_gradient(std::ptr::null(), probe.as_mut_ptr(), 6) };
    assert_eq!(st, rgmin_status_t::RGMIN_INVALID_PARAMETER);
    let rms = rgmin_stop_norm_t::RGMIN_STOP_NORM_RMS as i32;
    let rms_norm = (2.0 * 0.9_f64 * 0.9).sqrt() / 6.0_f64.sqrt();
    for (norm, stop) in [(Some(max_atom), 0.9), (Some(rms), rms_norm), (None, 0.0)] {
        let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 6) };
        assert!(!session.is_null());
        let mut g = [f64::NAN; 6];
        let st = unsafe { rgmin_solver_report_gradient(session, g.as_mut_ptr(), 6) };
        assert_eq!(st, rgmin_status_t::RGMIN_INVALID_PARAMETER);
        assert_eq!(unsafe { rgmin_solver_set_stop_norm(session, 4) }, 1);
        if let Some(norm) = norm {
            assert_eq!(unsafe { rgmin_solver_set_stop_norm(session, norm) }, 0);
        }
        let start = [0.45, 0.0, 0.0, 0.45, 0.0, 0.0];
        let mut x = start;
        let mut out = rgmin_report_t {
            value: 0.0,
            steps: 0,
            grad_norm: 0.0,
            stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
            converged: 0,
        };
        let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 6) };
        let st = unsafe {
            rgmin_solver_step(
                session,
                Some(quad_eval),
                Some(quad_grad),
                std::ptr::null_mut(),
                xt,
                &mut out,
            )
        };
        unsafe { rgmin_tensor_free(xt) };
        assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
        let st = unsafe { rgmin_solver_report_gradient(session, g.as_mut_ptr(), 5) };
        assert_eq!(st, rgmin_status_t::RGMIN_INVALID_PARAMETER);
        let st = unsafe { rgmin_solver_report_gradient(session, g.as_mut_ptr(), 6) };
        assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
        for i in 0..6 {
            assert_eq!(g[i], 2.0 * x[i]);
        }
        if norm.is_some() {
            assert_eq!(x, start);
            assert_eq!(out.steps, 0);
            assert_eq!(out.grad_norm, stop);
        } else {
            assert_ne!(x, start);
            assert_eq!(out.steps, 1);
            assert_eq!(out.grad_norm, g.iter().map(|v| v * v).sum::<f64>().sqrt());
        }
        unsafe { rgmin_solver_free(session) };
    }
}

#[test]
fn c_abi_fire_config() {
    use rgmin::ffi::rgmin_solver_set_fire_config;
    let ctrl = rgmin_control_t {
        maxiter: 10,
        gtol: 1e-12,
        istep: 0.1,
        memory: 4,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let null = std::ptr::null_mut();
    assert_eq!(
        unsafe { rgmin_solver_set_fire_config(null, 0.1, 1.0, 5, 1.1, 0.5, 0.1, 0.99) },
        1
    );

    let lbfgs = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 2) };
    assert_eq!(
        unsafe { rgmin_solver_set_fire_config(lbfgs, 0.1, 1.0, 5, 1.1, 0.5, 0.1, 0.99) },
        1
    );
    unsafe { rgmin_solver_free(lbfgs) };

    for method in [rgmin_method_t::RGMIN_FIRE, rgmin_method_t::RGMIN_FIRE2] {
        let session = unsafe { rgmin_solver_create(method, &ctrl, 2) };
        assert_eq!(
            unsafe { rgmin_solver_set_fire_config(session, 0.1, 1.0, 5, 1.1, 0.5, 0.1, 0.99) },
            0
        );
        let nan = f64::NAN;
        let refused = [
            (nan, 1.0, 1.1, 0.5, 0.1, 0.99, "dt and dt_max"),
            (0.0, 1.0, 1.1, 0.5, 0.1, 0.99, "dt and dt_max"),
            (0.1, -1.0, 1.1, 0.5, 0.1, 0.99, "dt and dt_max"),
            (0.1, 1.0, 1.0, 0.5, 0.1, 0.99, "f_inc"),
            (0.1, 1.0, 1.1, 1.0, 0.1, 0.99, "f_dec"),
            (0.1, 1.0, 1.1, 0.0, 0.1, 0.99, "f_dec"),
            (2.0, 1.0, 1.1, 0.5, 0.1, 0.99, "dt must not exceed dt_max"),
            (0.1, 1.0, 1.1, 0.5, -0.1, 0.99, "alpha"),
            (0.1, 1.0, 1.1, 0.5, 1.0, 0.99, "alpha"),
            (0.1, 1.0, 1.1, 0.5, nan, 0.99, "alpha"),
            (0.1, 1.0, 1.1, 0.5, 0.1, 1.0, "f_alpha"),
            (0.1, 1.0, 1.1, 0.5, 0.1, 0.0, "f_alpha"),
        ];
        for (dt, dt_max, f_inc, f_dec, alpha, f_alpha, name) in refused {
            let status = unsafe {
                rgmin_solver_set_fire_config(session, dt, dt_max, 5, f_inc, f_dec, alpha, f_alpha)
            };
            assert_eq!(
                status, 1,
                "{name}: {dt} {dt_max} {f_inc} {f_dec} {alpha} {f_alpha}"
            );
            let message = last_error_text();
            assert!(message.contains(name), "{name}: {message}");
        }
        assert_eq!(
            unsafe { rgmin_solver_set_fire_config(session, 0.1, 1.0, 5, 1.1, 0.5, 0.0, 0.99) },
            0,
            "alpha 0"
        );
        assert_eq!(
            unsafe {
                rgmin_solver_set_fire_config(
                    session,
                    0.1,
                    1.0,
                    isize::MAX as usize,
                    1.1,
                    0.5,
                    0.1,
                    0.99,
                )
            },
            0
        );
        for bad_n in [(-1_i64) as usize, isize::MAX as usize + 1] {
            let status = unsafe {
                rgmin_solver_set_fire_config(session, 0.1, 1.0, bad_n, 1.1, 0.5, 0.1, 0.99)
            };
            assert_eq!(status, 1, "n_min={bad_n}");
            let message = last_error_text();
            assert!(message.contains("n_min"), "n_min={bad_n}: {message}");
        }
        unsafe { rgmin_solver_free(session) };
    }
}

#[test]
fn c_abi_guenole_config_rescales_the_time_step_floor() {
    use rgmin::ffi::{
        rgmin_fire_preset_t, rgmin_fire_variant_t, rgmin_solver_forget,
        rgmin_solver_set_fire_config, rgmin_solver_set_fire_preset, rgmin_solver_set_fire_variant,
    };
    let ctrl = rgmin_control_t {
        maxiter: 32,
        gtol: 0.0,
        istep: 1.0,
        memory: 0,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_FIRE2, &ctrl, 1) };
    assert!(!session.is_null());
    let guenole = rgmin_fire_preset_t::RGMIN_FIRE_PRESET_GUENOLE2020 as i32;
    assert_eq!(unsafe { rgmin_solver_set_fire_preset(session, guenole) }, 0);
    let dt = 0.03125;
    assert_eq!(
        unsafe { rgmin_solver_set_fire_config(session, dt, 1.0, 0, 1.1, 0.5, 0.25, 0.99) },
        0
    );
    let mut x = [1.0];
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 1) };
    let st = unsafe {
        rgmin_solver_step(
            session,
            Some(quad_eval),
            Some(quad_grad),
            std::ptr::null_mut(),
            xt,
            &mut out,
        )
    };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    let scaled = 1.0 - 0.5 * dt * dt;
    let stale = 1.0 - 2.0 * dt * dt;
    assert!(
        (x[0] - scaled).abs() < 1e-12,
        "x={} want {scaled} (stale floor would land at {stale})",
        x[0]
    );
    assert!((x[0] - stale).abs() > 1e-6, "x={}", x[0]);

    unsafe { rgmin_solver_forget(session) };
    x[0] = 0.0;
    for _ in 0..4 {
        let st = unsafe {
            rgmin_solver_step(
                session,
                Some(quad_eval),
                Some(quad_grad),
                std::ptr::null_mut(),
                xt,
                &mut out,
            )
        };
        assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    }
    x[0] = 1.0;
    let st = unsafe {
        rgmin_solver_step(
            session,
            Some(quad_eval),
            Some(quad_grad),
            std::ptr::null_mut(),
            xt,
            &mut out,
        )
    };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    let dt_at_floor = dt / 32.0;
    let at_floor = 1.0 - 2.0 * dt_at_floor * dt_at_floor;
    let past_floor = 1.0 - 0.5 * dt_at_floor * dt_at_floor;
    assert!(
        (x[0] - at_floor).abs() < 1e-12,
        "x={} want {at_floor} (shrinking past floor would land at {past_floor})",
        x[0]
    );

    let published = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_FIRE2, &ctrl, 1) };
    assert!(!published.is_null());
    unsafe {
        rgmin_solver_set_fire_variant(published, rgmin_fire_variant_t::RGMIN_FIRE_GUENOLE2020);
    }
    assert_eq!(
        unsafe { rgmin_solver_set_fire_config(published, dt, 1.0, 0, 1.1, 0.5, 0.25, 0.99) },
        0
    );
    x[0] = 0.0;
    for _ in 0..20 {
        let st = unsafe {
            rgmin_solver_step(
                published,
                Some(quad_eval),
                Some(quad_grad),
                std::ptr::null_mut(),
                xt,
                &mut out,
            )
        };
        assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    }
    x[0] = 1.0;
    let st = unsafe {
        rgmin_solver_step(
            published,
            Some(quad_eval),
            Some(quad_grad),
            std::ptr::null_mut(),
            xt,
            &mut out,
        )
    };
    unsafe {
        rgmin_tensor_free(xt);
        rgmin_solver_free(session);
        rgmin_solver_free(published);
    }
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert!(
        (x[0] - scaled).abs() < 1e-12,
        "published x={} want {scaled} (stale floor would land at {stale})",
        x[0]
    );
}

#[test]
fn abi_stamp_rejects_an_incompatible_layout() {
    let mut stamp = rgmin_abi_stamp();
    stamp.layout_revision += 1;
    assert_eq!(unsafe { rgmin_abi_compatible(&stamp) }, 0);
}

#[test]
fn abi_stamp_ignores_minor() {
    let mut stamp = rgmin_abi_stamp();
    stamp.abi_minor = stamp.abi_minor.saturating_add(1);
    assert_eq!(unsafe { rgmin_abi_compatible(&stamp) }, 1);
}

#[test]
fn c_abi_default_lbfgs_step_respects_the_eon_cap() {
    let mut x = [1.0, 0.0];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
    let ctrl = rgmin_control_t {
        maxiter: 1,
        gtol: 1e-12,
        istep: 10.0,
        memory: 10,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let st = unsafe {
        rgmin_minimize(
            Some(rosen_eval),
            Some(rosen_grad),
            std::ptr::null_mut(),
            xt,
            &ctrl,
            rgmin_method_t::RGMIN_LBFGS,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    let motion = ((x[0] - 1.0).powi(2) + x[1].powi(2)).sqrt();
    assert!(
        motion <= rgmin::EON_MAX_MOVE + 1e-12,
        "motion {motion} x={x:?}"
    );
    assert!(motion > 0.0, "the default step did not move");
}

/// Every C setter the header exports has to survive being called: on a
/// live session, and on a null one, where the contract is a silent
/// no-op rather than a crash. These were the thirteen exported symbols
/// with no test at the C surface -- the ABI cannot be called stable
/// while most of it has never been dialled from C.
#[test]
fn c_abi_every_setter_survives_live_and_null_sessions() {
    use rgmin::ffi::{
        rgmin_fire_variant_t, rgmin_linesearch_t, rgmin_manifold_t, rgmin_qn_step_t,
        rgmin_solver_add_equality, rgmin_solver_clear_equalities, rgmin_solver_forget,
        rgmin_solver_set_atom_maxmove, rgmin_solver_set_backward_polish, rgmin_solver_set_box,
        rgmin_solver_set_cautious, rgmin_solver_set_centered_matrix, rgmin_solver_set_constant,
        rgmin_solver_set_error_on_unmet, rgmin_solver_set_euclidean_complex,
        rgmin_solver_set_extra_updates, rgmin_solver_set_fire_variant, rgmin_solver_set_highs,
        rgmin_solver_set_linesearch, rgmin_solver_set_manifold, rgmin_solver_set_masses,
        rgmin_solver_set_maxmove, rgmin_solver_set_multinomial_ds,
        rgmin_solver_set_multinomial_sym, rgmin_solver_set_oblique, rgmin_solver_set_periodic,
        rgmin_solver_set_positive, rgmin_solver_set_power, rgmin_solver_set_project_rigid,
        rgmin_solver_set_qn_step, rgmin_solver_set_require_convergence,
        rgmin_solver_set_sphere_complex, rgmin_solver_set_stiefel, rgmin_solver_set_trust,
    };
    let ctrl = rgmin_control_t {
        maxiter: 20,
        gtol: 1e-8,
        istep: 0.1,
        memory: 8,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 2) };
    assert!(!session.is_null());
    let masses = [1.0_f64, 12.0, 16.0];
    unsafe {
        rgmin_solver_set_maxmove(session, 0.5);
        rgmin_solver_set_error_on_unmet(session, 0);
        rgmin_solver_set_backward_polish(session, 0);
        rgmin_solver_set_require_convergence(session, 0);
        rgmin_solver_set_atom_maxmove(session, 0.2);
        rgmin_solver_set_qn_step(session, rgmin_qn_step_t::RGMIN_QN_LBFGS);
        rgmin_solver_set_extra_updates(session, 2);
        rgmin_solver_set_cautious(session, 1e-6, 0.01);
        rgmin_solver_set_project_rigid(session, 1);
        rgmin_solver_set_periodic(session, 1);
        rgmin_solver_set_manifold(session, rgmin_manifold_t::RGMIN_MANIFOLD_MW_RIGID);
        rgmin_solver_set_masses(session, masses.as_ptr(), masses.len());
        rgmin_solver_set_masses(session, std::ptr::null(), 0);
        rgmin_solver_set_manifold(session, rgmin_manifold_t::RGMIN_MANIFOLD_SYMMETRIC);
        rgmin_solver_set_manifold(session, rgmin_manifold_t::RGMIN_MANIFOLD_SKEWSYMMETRIC);
        rgmin_solver_set_manifold(session, rgmin_manifold_t::RGMIN_MANIFOLD_EUCLIDEAN_COMPLEX);
        rgmin_solver_set_euclidean_complex(session, 2);
        rgmin_solver_set_manifold(session, rgmin_manifold_t::RGMIN_MANIFOLD_CONSTANT);
        rgmin_solver_set_constant(session, 2);
        rgmin_solver_set_manifold(session, rgmin_manifold_t::RGMIN_MANIFOLD_MULTINOMIAL_DS);
        rgmin_solver_set_multinomial_ds(session, 2);
        rgmin_solver_set_manifold(session, rgmin_manifold_t::RGMIN_MANIFOLD_MULTINOMIAL_SYM);
        rgmin_solver_set_multinomial_sym(session, 2);
        rgmin_solver_set_manifold(session, rgmin_manifold_t::RGMIN_MANIFOLD_SPHERE_COMPLEX);
        rgmin_solver_set_sphere_complex(session, 1);
        rgmin_solver_set_manifold(session, rgmin_manifold_t::RGMIN_MANIFOLD_POSITIVE);
        rgmin_solver_set_positive(session, 2);
        rgmin_solver_set_manifold(session, rgmin_manifold_t::RGMIN_MANIFOLD_CENTERED_MATRIX);
        rgmin_solver_set_centered_matrix(session, 2, 2, 0);
        rgmin_solver_set_manifold(session, rgmin_manifold_t::RGMIN_MANIFOLD_MULTINOMIAL);
        rgmin_solver_set_oblique(session, 3, 2);
        rgmin_solver_set_stiefel(session, 4, 2);
        rgmin_solver_set_manifold(session, rgmin_manifold_t::RGMIN_MANIFOLD_SYMMETRIC);
        let euclidean = rgmin_manifold_t::RGMIN_MANIFOLD_EUCLIDEAN as i32;
        assert_eq!(rgmin_solver_set_power(session, euclidean, 1, 2), 0);
        rgmin_solver_set_manifold(session, rgmin_manifold_t::RGMIN_MANIFOLD_EUCLIDEAN);
        let lo = [-1.0_f64, -2.0];
        let hi = [1.0_f64, 2.0];
        let idx = [0usize, 1];
        let coef = [1.0_f64, -1.0];
        let _ = rgmin_solver_set_highs(session, 1);
        let _ = rgmin_solver_set_box(session, lo.as_ptr(), hi.as_ptr(), 2);
        let _ = rgmin_solver_set_box(session, std::ptr::null(), hi.as_ptr(), 2);
        let _ = rgmin_solver_set_trust(session, 0.25);
        let _ = rgmin_solver_add_equality(session, idx.as_ptr(), coef.as_ptr(), 2, 0.0);
        let _ = rgmin_solver_clear_equalities(session);
        rgmin_solver_forget(session);
    }
    // The configured session still relaxes: setters must leave a
    // working solver behind, not only avoid crashing.
    let mut x = [-1.2_f64, 1.0];
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
    let st = unsafe {
        rgmin_solver_step(
            session,
            Some(rosen_eval),
            Some(rosen_grad),
            std::ptr::null_mut(),
            xt,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert!(out.value.is_finite());
    unsafe { rgmin_solver_free(session) };

    // The null contract: every setter is a no-op, never a crash.
    let null = std::ptr::null_mut();
    unsafe {
        rgmin_solver_set_maxmove(null, 0.5);
        rgmin_solver_set_error_on_unmet(null, 1);
        rgmin_solver_set_backward_polish(null, 1);
        rgmin_solver_set_require_convergence(null, 1);
        rgmin_solver_set_atom_maxmove(null, 0.2);
        rgmin_solver_set_qn_step(null, rgmin_qn_step_t::RGMIN_QN_NEWTON);
        rgmin_solver_set_extra_updates(null, 2);
        rgmin_solver_set_cautious(null, 1e-6, 0.01);
        rgmin_solver_set_project_rigid(null, 1);
        rgmin_solver_set_periodic(null, 0);
        rgmin_solver_set_manifold(null, rgmin_manifold_t::RGMIN_MANIFOLD_SPHERE);
        rgmin_solver_set_manifold(null, rgmin_manifold_t::RGMIN_MANIFOLD_MULTINOMIAL);
        rgmin_solver_set_manifold(null, rgmin_manifold_t::RGMIN_MANIFOLD_EUCLIDEAN_COMPLEX);
        rgmin_solver_set_euclidean_complex(null, 2);
        rgmin_solver_set_manifold(null, rgmin_manifold_t::RGMIN_MANIFOLD_CONSTANT);
        rgmin_solver_set_constant(null, 2);
        rgmin_solver_set_manifold(null, rgmin_manifold_t::RGMIN_MANIFOLD_MULTINOMIAL_DS);
        rgmin_solver_set_multinomial_ds(null, 2);
        rgmin_solver_set_manifold(null, rgmin_manifold_t::RGMIN_MANIFOLD_MULTINOMIAL_SYM);
        rgmin_solver_set_multinomial_sym(null, 2);
        rgmin_solver_set_manifold(null, rgmin_manifold_t::RGMIN_MANIFOLD_SPHERE_COMPLEX);
        rgmin_solver_set_sphere_complex(null, 2);
        rgmin_solver_set_manifold(null, rgmin_manifold_t::RGMIN_MANIFOLD_POSITIVE);
        rgmin_solver_set_positive(null, 2);
        rgmin_solver_set_manifold(null, rgmin_manifold_t::RGMIN_MANIFOLD_CENTERED_MATRIX);
        rgmin_solver_set_centered_matrix(null, 2, 2, 0);
        let sphere = rgmin_manifold_t::RGMIN_MANIFOLD_SPHERE as i32;
        assert_eq!(rgmin_solver_set_power(null, sphere, 3, 2), 1);
        rgmin_solver_set_oblique(null, 3, 2);
        rgmin_solver_set_stiefel(null, 4, 2);
        rgmin_solver_set_masses(null, masses.as_ptr(), masses.len());
        let lo = [-1.0_f64, -2.0];
        let hi = [1.0_f64, 2.0];
        let idx = [0usize, 1];
        let coef = [1.0_f64, -1.0];
        let _ = rgmin_solver_set_highs(null, 1);
        let _ = rgmin_solver_set_box(null, lo.as_ptr(), hi.as_ptr(), 2);
        let _ = rgmin_solver_set_trust(null, 0.25);
        let _ = rgmin_solver_add_equality(null, idx.as_ptr(), coef.as_ptr(), 2, 0.0);
        let _ = rgmin_solver_clear_equalities(null);
        rgmin_solver_forget(null);
        rgmin_solver_set_fire_variant(null, rgmin_fire_variant_t::RGMIN_FIRE_GUENOLE2020);
        let _ = rgmin_solver_set_linesearch(
            null,
            rgmin_linesearch_t::RGMIN_LINESEARCH_WOLFE,
            1e-4,
            0.9,
            20,
        );
    }
}

unsafe extern "C" fn cplx_bowl_eval(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 4);
    let mut s = 0.0;
    for i in 0..4 {
        let v = unsafe { *p.add(i) };
        s += v * v;
    }
    unsafe { *value_out = 0.5 * s };
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn cplx_bowl_grad(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 4);
    let (gp, gn) = unsafe { cpu_f64(g as *const _) };
    assert_eq!(gn, 4);
    for i in 0..4 {
        unsafe { *(gp as *mut f64).add(i) = *p.add(i) };
    }
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn const_bowl_eval(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 3);
    let mut s = 0.0;
    for i in 0..3 {
        let v = unsafe { *p.add(i) };
        s += v * v;
    }
    unsafe { *value_out = 0.5 * s };
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn const_bowl_grad(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 3);
    let (gp, gn) = unsafe { cpu_f64(g as *const _) };
    assert_eq!(gn, 3);
    for i in 0..3 {
        unsafe { *(gp as *mut f64).add(i) = *p.add(i) };
    }
    rgmin_status_t::RGMIN_SUCCESS
}

/// Token 16 / set_euclidean_complex keeps the interleaved C^n packing.
/// Retraction is translation: the point stays in C^n and is not
/// sphere-normalized.
#[test]
fn c_abi_euclidean_complex_stays_on_the_set() {
    use rgmin::ffi::{rgmin_manifold_t, rgmin_solver_set_euclidean_complex};
    let ctrl = rgmin_control_t {
        maxiter: 20,
        gtol: 1e-8,
        istep: 0.1,
        memory: 0,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_STEEPEST, &ctrl, 4) };
    assert!(!session.is_null());
    unsafe { rgmin_solver_set_euclidean_complex(session, 2) };
    let mut x = [2.0_f64, 1.0, -1.0, 3.0];
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 4) };
    let st = unsafe {
        rgmin_solver_step(
            session,
            Some(cplx_bowl_eval),
            Some(cplx_bowl_grad),
            std::ptr::null_mut(),
            xt,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert_eq!(x.len(), 4);
    assert!(x.iter().all(|a| a.is_finite()));
    let fro = x.iter().map(|a| a * a).sum::<f64>().sqrt();
    assert!((fro - 1.0).abs() > 0.5, "must not be the sphere {x:?}");
    let n0 = (x[0] * x[0] + x[1] * x[1]).sqrt();
    let n1 = (x[2] * x[2] + x[3] * x[3]).sqrt();
    assert!((n0 - 1.0).abs() > 0.05, "must not force S^1 {x:?}");
    assert!((n1 - 1.0).abs() > 0.05, "must not force S^1 {x:?}");
    assert_eq!(
        rgmin_manifold_t::RGMIN_MANIFOLD_EUCLIDEAN_COMPLEX as i32,
        16
    );
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_MW_RIGID as i32, 6);
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_OBLIQUE as i32, 11);
    unsafe { rgmin_solver_free(session) };
}

/// Token 17 / set_constant keeps the singleton packing. Retraction
/// is the fixed point: the iterate does not move and is not
/// sphere-normalized. Tokens 7-10 stay unused.
#[test]
fn c_abi_constant_stays_on_the_set() {
    use rgmin::ffi::{rgmin_manifold_t, rgmin_solver_set_constant};
    let ctrl = rgmin_control_t {
        maxiter: 20,
        gtol: 1e-8,
        istep: 0.1,
        memory: 0,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_STEEPEST, &ctrl, 3) };
    assert!(!session.is_null());
    unsafe { rgmin_solver_set_constant(session, 3) };
    let start = [1.25_f64, -0.5, 2.0];
    let mut x = start;
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 3) };
    let st = unsafe {
        rgmin_solver_step(
            session,
            Some(const_bowl_eval),
            Some(const_bowl_grad),
            std::ptr::null_mut(),
            xt,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert_eq!(x.len(), 3);
    for i in 0..3 {
        assert!((x[i] - start[i]).abs() < 1e-15, "left the singleton {x:?}");
    }
    let fro = x.iter().map(|a| a * a).sum::<f64>().sqrt();
    assert!((fro - 1.0).abs() > 0.5, "must not be the sphere {x:?}");
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_CONSTANT as i32, 17);
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_MULTINOMIAL_DS as i32, 18);
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_MULTINOMIAL_SYM as i32, 19);
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_SPHERE_COMPLEX as i32, 20);
    assert_eq!(
        rgmin_manifold_t::RGMIN_MANIFOLD_EUCLIDEAN_COMPLEX as i32,
        16
    );
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_MW_RIGID as i32, 6);
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_OBLIQUE as i32, 11);
    unsafe { rgmin_solver_free(session) };
}

unsafe extern "C" fn ds_linear_eval(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 4);
    unsafe { *value_out = *p };
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn ds_linear_grad(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let (_p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 4);
    let (gp, gn) = unsafe { cpu_f64(g as *const _) };
    assert_eq!(gn, 4);
    unsafe {
        *(gp as *mut f64) = 1.0;
        *(gp as *mut f64).add(1) = 0.0;
        *(gp as *mut f64).add(2) = 0.0;
        *(gp as *mut f64).add(3) = 0.0;
    }
    rgmin_status_t::RGMIN_SUCCESS
}

/// Token 18 / set_multinomial_ds stays on the Birkhoff polytope.
/// Retraction is Sinkhorn, not sphere-normalization. Tokens 7-10 unused.
#[test]
fn c_abi_multinomial_ds_stays_on_the_set() {
    use rgmin::ffi::{rgmin_manifold_t, rgmin_solver_set_multinomial_ds};
    let ctrl = rgmin_control_t {
        maxiter: 20,
        gtol: 1e-8,
        istep: 0.1,
        memory: 0,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_STEEPEST, &ctrl, 4) };
    assert!(!session.is_null());
    unsafe { rgmin_solver_set_multinomial_ds(session, 2) };
    let mut x = [0.5_f64, 0.5, 0.5, 0.5];
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 4) };
    let st = unsafe {
        rgmin_solver_step(
            session,
            Some(ds_linear_eval),
            Some(ds_linear_grad),
            std::ptr::null_mut(),
            xt,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert!(x.iter().all(|&xi| xi > 0.0), "left the interior {x:?}");
    let r0 = x[0] + x[1];
    let r1 = x[2] + x[3];
    let c0 = x[0] + x[2];
    let c1 = x[1] + x[3];
    assert!((r0 - 1.0).abs() < 1e-10, "row0 {r0}");
    assert!((r1 - 1.0).abs() < 1e-10, "row1 {r1}");
    assert!((c0 - 1.0).abs() < 1e-10, "col0 {c0}");
    assert!((c1 - 1.0).abs() < 1e-10, "col1 {c1}");
    assert!(
        (x[0] - 0.5).abs() > 1e-8,
        "expected a retraction step {x:?}"
    );
    let fro = x.iter().map(|a| a * a).sum::<f64>().sqrt();
    assert!((fro - 1.0).abs() > 1e-8, "must not be the sphere {x:?}");
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_MULTINOMIAL_DS as i32, 18);
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_MW_RIGID as i32, 6);
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_OBLIQUE as i32, 11);
    unsafe { rgmin_solver_free(session) };
}

/// Token 19 / set_multinomial_sym stays on the symmetric Birkhoff set.
/// Retraction is Sinkhorn+symm, not sphere-normalization. Tokens 7-10 unused.
#[test]
fn c_abi_multinomial_sym_stays_on_the_set() {
    use rgmin::ffi::{rgmin_manifold_t, rgmin_solver_set_multinomial_sym};
    let ctrl = rgmin_control_t {
        maxiter: 20,
        gtol: 1e-8,
        istep: 0.1,
        memory: 0,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_STEEPEST, &ctrl, 4) };
    assert!(!session.is_null());
    unsafe { rgmin_solver_set_multinomial_sym(session, 2) };
    let mut x = [0.5_f64, 0.5, 0.5, 0.5];
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 4) };
    let st = unsafe {
        rgmin_solver_step(
            session,
            Some(ds_linear_eval),
            Some(ds_linear_grad),
            std::ptr::null_mut(),
            xt,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert!(x.iter().all(|&xi| xi > 0.0), "left the interior {x:?}");
    assert!((x[1] - x[2]).abs() < 1e-10, "not symmetric {x:?}");
    let r0 = x[0] + x[1];
    let r1 = x[2] + x[3];
    let c0 = x[0] + x[2];
    let c1 = x[1] + x[3];
    assert!((r0 - 1.0).abs() < 1e-10, "row0 {r0}");
    assert!((r1 - 1.0).abs() < 1e-10, "row1 {r1}");
    assert!((c0 - 1.0).abs() < 1e-10, "col0 {c0}");
    assert!((c1 - 1.0).abs() < 1e-10, "col1 {c1}");
    assert!(
        (x[0] - 0.5).abs() > 1e-8,
        "expected a retraction step {x:?}"
    );
    let fro = x.iter().map(|a| a * a).sum::<f64>().sqrt();
    assert!((fro - 1.0).abs() > 1e-8, "must not be the sphere {x:?}");
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_MULTINOMIAL_SYM as i32, 19);
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_MULTINOMIAL_DS as i32, 18);
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_MW_RIGID as i32, 6);
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_OBLIQUE as i32, 11);
    unsafe { rgmin_solver_free(session) };
}

unsafe extern "C" fn scplx_linear_eval(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 4);
    unsafe { *value_out = *p.add(2) };
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn scplx_linear_grad(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let (_p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 4);
    let (gp, gn) = unsafe { cpu_f64(g as *const _) };
    assert_eq!(gn, 4);
    unsafe {
        *(gp as *mut f64) = 0.0;
        *(gp as *mut f64).add(1) = 0.0;
        *(gp as *mut f64).add(2) = 1.0;
        *(gp as *mut f64).add(3) = 0.0;
    }
    rgmin_status_t::RGMIN_SUCCESS
}

/// Token 20 / set_sphere_complex stays on the complex unit sphere.
/// Reserved tokens 7-10 unused.
#[test]
fn c_abi_sphere_complex_stays_on_the_set() {
    use rgmin::ffi::{rgmin_manifold_t, rgmin_solver_set_sphere_complex};
    let ctrl = rgmin_control_t {
        maxiter: 20,
        gtol: 1e-8,
        istep: 0.1,
        memory: 0,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_STEEPEST, &ctrl, 4) };
    assert!(!session.is_null());
    unsafe { rgmin_solver_set_sphere_complex(session, 2) };
    let mut x = [1.0_f64, 0.0, 0.0, 0.0];
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 4) };
    let st = unsafe {
        rgmin_solver_step(
            session,
            Some(scplx_linear_eval),
            Some(scplx_linear_grad),
            std::ptr::null_mut(),
            xt,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    let fro = x.iter().map(|a| a * a).sum::<f64>().sqrt();
    assert!((fro - 1.0).abs() < 1e-12, "left the complex sphere {x:?}");
    assert!(
        (x[0] - 1.0).abs() > 1e-8,
        "expected a retraction step {x:?}"
    );
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_SPHERE_COMPLEX as i32, 20);
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_SPHERE as i32, 1);
    unsafe { rgmin_solver_free(session) };
}

unsafe extern "C" fn sphere_pair_eval(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 6);
    unsafe { *value_out = *p.add(2) + *p.add(3) };
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn sphere_pair_grad(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let (_p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 6);
    let (gp, gn) = unsafe { cpu_f64(g as *const _) };
    assert_eq!(gn, 6);
    for i in 0..6 {
        let gi = if i == 2 || i == 3 { 1.0 } else { 0.0 };
        unsafe { *(gp as *mut f64).add(i) = gi };
    }
    rgmin_status_t::RGMIN_SUCCESS
}

/// `rgmin_solver_set_power` keeps each copy on its own unit sphere. A
/// shaped token, a block the factor cannot hold, an unknown integer and
/// a null session are refused, and the refusals keep the power.
#[test]
fn c_abi_power_keeps_each_copy_on_its_sphere() {
    use rgmin::ffi::{rgmin_manifold_t, rgmin_solver_set_power};
    let ctrl = rgmin_control_t {
        maxiter: 20,
        gtol: 1e-8,
        istep: 0.1,
        memory: 0,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_STEEPEST, &ctrl, 6) };
    assert!(!session.is_null());
    let sphere = rgmin_manifold_t::RGMIN_MANIFOLD_SPHERE as i32;
    let oblique = rgmin_manifold_t::RGMIN_MANIFOLD_OBLIQUE as i32;
    let so3 = rgmin_manifold_t::RGMIN_MANIFOLD_SO3 as i32;
    unsafe {
        assert_eq!(rgmin_solver_set_power(session, sphere, 3, 2), 0);
        assert_eq!(rgmin_solver_set_power(session, oblique, 3, 2), 1);
        assert!(last_error_text().contains("needs a shape"));
        assert_eq!(rgmin_solver_set_power(session, so3, 8, 2), 1);
        assert!(last_error_text().contains("does not fit"));
        assert_eq!(rgmin_solver_set_power(session, 99, 3, 2), 1);
        assert_eq!(
            rgmin_solver_set_power(std::ptr::null_mut(), sphere, 3, 2),
            1
        );
    }
    let mut x = [1.0_f64, 0.0, 0.0, 0.0, 1.0, 0.0];
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 6) };
    let st = unsafe {
        rgmin_solver_step(
            session,
            Some(sphere_pair_eval),
            Some(sphere_pair_grad),
            std::ptr::null_mut(),
            xt,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    for copy in x.chunks(3) {
        let norm = copy.iter().map(|a| a * a).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-12, "a copy left its sphere {x:?}");
    }
    assert!(
        x[2] < -1e-8 && x[3] < -1e-8,
        "expected both copies to move {x:?}"
    );
    unsafe { rgmin_solver_free(session) };
}

unsafe extern "C" fn pos_linear_eval(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 3);
    let mut s = 0.0;
    for i in 0..3 {
        s += unsafe { *p.add(i) };
    }
    unsafe { *value_out = s };
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn pos_linear_grad(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let (_p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 3);
    let (gp, gn) = unsafe { cpu_f64(g as *const _) };
    assert_eq!(gn, 3);
    unsafe {
        *(gp as *mut f64) = 1.0;
        *(gp as *mut f64).add(1) = 1.0;
        *(gp as *mut f64).add(2) = 1.0;
    }
    rgmin_status_t::RGMIN_SUCCESS
}

/// Token 21 / set_positive stays in the open positive orthant.
/// Reserved tokens 7-10 unused.
#[test]
fn c_abi_positive_stays_on_the_set() {
    use rgmin::ffi::{rgmin_manifold_t, rgmin_solver_set_positive};
    let ctrl = rgmin_control_t {
        maxiter: 20,
        gtol: 1e-8,
        istep: 0.1,
        memory: 0,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_STEEPEST, &ctrl, 3) };
    assert!(!session.is_null());
    unsafe { rgmin_solver_set_positive(session, 3) };
    let start = [2.0_f64, 0.5, 4.0];
    let mut x = start;
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 3) };
    let st = unsafe {
        rgmin_solver_step(
            session,
            Some(pos_linear_eval),
            Some(pos_linear_grad),
            std::ptr::null_mut(),
            xt,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert!(x.iter().all(|xi| *xi > 0.0), "left the positive set {x:?}");
    assert!(
        (x[0] - start[0]).abs() > 1e-12,
        "expected a retraction step {x:?}"
    );
    let fro = x.iter().map(|a| a * a).sum::<f64>().sqrt();
    assert!((fro - 1.0).abs() > 0.5, "must not be the sphere {x:?}");
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_POSITIVE as i32, 21);
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_SPHERE as i32, 1);
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_MW_RIGID as i32, 6);
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_OBLIQUE as i32, 11);
    unsafe { rgmin_solver_free(session) };
}

unsafe extern "C" fn centered_linear_eval(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 4);
    let mut s = 0.0;
    for i in 0..4 {
        s += unsafe { *p.add(i) } * (i as f64 + 1.0);
    }
    unsafe { *value_out = s };
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn centered_linear_grad(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let (_p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 4);
    let (gp, gn) = unsafe { cpu_f64(g as *const _) };
    assert_eq!(gn, 4);
    unsafe {
        *(gp as *mut f64) = 1.0;
        *(gp as *mut f64).add(1) = 2.0;
        *(gp as *mut f64).add(2) = 3.0;
        *(gp as *mut f64).add(3) = 4.0;
    }
    rgmin_status_t::RGMIN_SUCCESS
}

/// Token 22 / set_centered_matrix stays on the centered-column set.
/// Reserved tokens 7-10 unused.
#[test]
fn c_abi_centered_matrix_stays_on_the_set() {
    use rgmin::ffi::{rgmin_manifold_t, rgmin_solver_set_centered_matrix};
    let ctrl = rgmin_control_t {
        maxiter: 20,
        gtol: 1e-8,
        istep: 0.1,
        memory: 0,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_STEEPEST, &ctrl, 4) };
    assert!(!session.is_null());
    unsafe { rgmin_solver_set_centered_matrix(session, 2, 2, 0) };
    let start = [1.0_f64, -1.0, 2.0, -2.0];
    let mut x = start;
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 4) };
    let st = unsafe {
        rgmin_solver_step(
            session,
            Some(centered_linear_eval),
            Some(centered_linear_grad),
            std::ptr::null_mut(),
            xt,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert!((x[0] + x[1]).abs() < 1e-12, "left the centered set {x:?}");
    assert!((x[2] + x[3]).abs() < 1e-12, "left the centered set {x:?}");
    assert!(
        (x[0] - start[0]).abs() > 1e-12,
        "expected a retraction step {x:?}"
    );
    let fro = x.iter().map(|a| a * a).sum::<f64>().sqrt();
    assert!((fro - 1.0).abs() > 0.5, "must not be the sphere {x:?}");
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_CENTERED_MATRIX as i32, 22);
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_POSITIVE as i32, 21);
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_SPHERE as i32, 1);
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_MW_RIGID as i32, 6);
    assert_eq!(rgmin_manifold_t::RGMIN_MANIFOLD_OBLIQUE as i32, 11);
    unsafe { rgmin_solver_free(session) };
}

/// HiGHS box / trust / equality setters share the set_highs status
/// convention: 0 with the feature, 1 without, 1 on a null solver.
#[test]
fn c_abi_set_box_status_matches_highs_feature() {
    use rgmin::ffi::{
        rgmin_solver_add_equality, rgmin_solver_clear_equalities, rgmin_solver_set_box,
        rgmin_solver_set_highs, rgmin_solver_set_trust,
    };
    let ctrl = rgmin_control_t {
        maxiter: 4,
        gtol: 1e-8,
        istep: 0.1,
        memory: 4,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 2) };
    assert!(!session.is_null());
    let lo = [-1.0_f64, -2.0];
    let hi = [1.0_f64, 2.0];
    let idx = [0usize, 1];
    let coef = [1.0_f64, -1.0];
    let st_highs = unsafe { rgmin_solver_set_highs(session, 1) };
    let st_box = unsafe { rgmin_solver_set_box(session, lo.as_ptr(), hi.as_ptr(), 2) };
    let st_null_side = unsafe { rgmin_solver_set_box(session, std::ptr::null(), hi.as_ptr(), 2) };
    let st_clear = unsafe { rgmin_solver_set_box(session, std::ptr::null(), std::ptr::null(), 0) };
    let st_bad_n = unsafe { rgmin_solver_set_box(session, lo.as_ptr(), hi.as_ptr(), 3) };
    let st_trust = unsafe { rgmin_solver_set_trust(session, 0.25) };
    let st_eq = unsafe { rgmin_solver_add_equality(session, idx.as_ptr(), coef.as_ptr(), 2, 0.0) };
    let st_eq_clear = unsafe { rgmin_solver_clear_equalities(session) };
    unsafe { rgmin_solver_free(session) };
    let null = std::ptr::null_mut();
    let st_null = unsafe { rgmin_solver_set_box(null, lo.as_ptr(), hi.as_ptr(), 2) };
    assert_eq!(st_null, 1);
    #[cfg(feature = "highs")]
    {
        assert_eq!(st_highs, 0);
        assert_eq!(st_box, 0);
        assert_eq!(st_null_side, 0);
        assert_eq!(st_clear, 0);
        assert_eq!(st_bad_n, 1);
        assert_eq!(st_trust, 0);
        assert_eq!(st_eq, 0);
        assert_eq!(st_eq_clear, 0);
    }
    #[cfg(not(feature = "highs"))]
    {
        assert_eq!(st_highs, 1);
        assert_eq!(st_box, 1);
        assert_eq!(st_null_side, 1);
        assert_eq!(st_clear, 1);
        assert_eq!(st_bad_n, 1);
        assert_eq!(st_trust, 1);
        assert_eq!(st_eq, 1);
        assert_eq!(st_eq_clear, 1);
    }
}

#[test]
fn c_abi_one_eval_search_direction_is_steepest_when_empty() {
    use rgmin::ffi::{
        rgmin_solver_create, rgmin_solver_free, rgmin_solver_push_pair,
        rgmin_solver_search_direction, rgmin_status_t,
    };
    let ctrl = rgmin_control_t {
        maxiter: 1,
        gtol: 0.0,
        istep: 1.0,
        memory: 4,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 2) };
    assert!(!session.is_null());
    let g = [2.0_f64, 0.0];
    let mut dir = [0.0_f64, 0.0];
    let st = unsafe { rgmin_solver_search_direction(session, g.as_ptr(), dir.as_mut_ptr(), 2) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert!(
        (dir[0] + 2.0).abs() < 1e-12,
        "empty two-loop is -g, got {dir:?}"
    );
    assert!(dir[1].abs() < 1e-12);
    let s = [-0.02_f64, 0.0];
    let y = [-0.04_f64, 0.0];
    assert_eq!(
        unsafe { rgmin_solver_push_pair(session, s.as_ptr(), y.as_ptr(), 2) },
        0
    );
    unsafe { rgmin_solver_free(session) };
}

#[test]
fn c_abi_pair_count_tracks_accepted_curvature_and_forget() {
    use rgmin::ffi::{
        rgmin_solver_create, rgmin_solver_forget, rgmin_solver_free, rgmin_solver_pair_count,
        rgmin_solver_push_pair,
    };
    let ctrl = rgmin_control_t {
        maxiter: 1,
        gtol: 0.0,
        istep: 1.0,
        memory: 2,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 2) };
    assert!(!session.is_null());
    assert_eq!(unsafe { rgmin_solver_pair_count(session) }, 0);
    let s = [1.0_f64, 0.0];
    for y in [[0.0_f64, 0.0], [-1.0, 0.0]] {
        assert_eq!(
            unsafe { rgmin_solver_push_pair(session, s.as_ptr(), y.as_ptr(), 2) },
            0
        );
        assert_eq!(unsafe { rgmin_solver_pair_count(session) }, 0);
    }
    let positive = [2.0_f64, 0.0];
    for expected in [1, 2, 2] {
        assert_eq!(
            unsafe { rgmin_solver_push_pair(session, s.as_ptr(), positive.as_ptr(), 2) },
            0
        );
        assert_eq!(unsafe { rgmin_solver_pair_count(session) }, expected);
    }
    unsafe { rgmin_solver_forget(session) };
    assert_eq!(unsafe { rgmin_solver_pair_count(session) }, 0);
    unsafe { rgmin_solver_free(session) };
    assert_eq!(unsafe { rgmin_solver_pair_count(std::ptr::null()) }, 0);
}

#[test]
fn c_abi_rebase_keeps_pairs_and_forget_drops_them() {
    use rgmin::ffi::{
        rgmin_solver_create, rgmin_solver_forget, rgmin_solver_free, rgmin_solver_pair_count,
        rgmin_solver_push_pair, rgmin_solver_rebase,
    };
    let ctrl = rgmin_control_t {
        maxiter: 1,
        gtol: 0.0,
        istep: 1.0,
        memory: 2,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 2) };
    assert!(!session.is_null());
    let s = [1.0_f64, 0.0];
    let y = [2.0_f64, 0.0];
    for _ in 0..2 {
        assert_eq!(
            unsafe { rgmin_solver_push_pair(session, s.as_ptr(), y.as_ptr(), 2) },
            0
        );
    }
    assert_eq!(unsafe { rgmin_solver_pair_count(session) }, 2);
    unsafe { rgmin_solver_rebase(session) };
    assert_eq!(unsafe { rgmin_solver_pair_count(session) }, 2);
    unsafe { rgmin_solver_forget(session) };
    assert_eq!(unsafe { rgmin_solver_pair_count(session) }, 0);
    unsafe { rgmin_solver_free(session) };
    unsafe { rgmin_solver_rebase(std::ptr::null_mut()) };
}

struct BowlCount {
    grads: AtomicUsize,
    hvps: AtomicUsize,
}

unsafe extern "C" fn bowl_eval(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 2);
    let x0 = unsafe { *p };
    let x1 = unsafe { *p.add(1) };
    unsafe {
        *value_out = 0.5 * (x0 * x0 + x1 * x1);
    }
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn bowl_grad(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 2);
    let (gp, gn) = unsafe { cpu_f64(g as *const _) };
    assert_eq!(gn, 2);
    unsafe {
        *(gp as *mut f64) = *p;
        *(gp as *mut f64).add(1) = *p.add(1);
    }
    rgmin_status_t::RGMIN_SUCCESS
}

#[test]
fn newton_cg_method_string_and_counters_cross_the_c_abi() {
    let mut tag = rgmin_method_t::RGMIN_STEEPEST;
    let steep = std::ffi::CString::new("gromacs-steep").unwrap();
    assert_eq!(
        unsafe { rgmin_method_from_name(steep.as_ptr(), &mut tag) },
        rgmin_status_t::RGMIN_SUCCESS
    );
    assert_eq!(tag, rgmin_method_t::RGMIN_GROMACS_STEEP);
    let gromacs_cg = std::ffi::CString::new("gromacs-cg").unwrap();
    assert_eq!(
        unsafe { rgmin_method_from_name(gromacs_cg.as_ptr(), &mut tag) },
        rgmin_status_t::RGMIN_SUCCESS
    );
    assert_eq!(tag, rgmin_method_t::RGMIN_GROMACS_CG);
    let gromacs_lbfgs = std::ffi::CString::new("gromacs-lbfgs").unwrap();
    assert_eq!(
        unsafe { rgmin_method_from_name(gromacs_lbfgs.as_ptr(), &mut tag) },
        rgmin_status_t::RGMIN_SUCCESS
    );
    assert_eq!(tag, rgmin_method_t::RGMIN_GROMACS_LBFGS);
    let cg = std::ffi::CString::new("newton-cg").unwrap();
    assert_eq!(
        unsafe { rgmin_method_from_name(cg.as_ptr(), &mut tag) },
        rgmin_status_t::RGMIN_SUCCESS
    );
    assert_eq!(tag, rgmin_method_t::RGMIN_NEWTON_CG);
    let pcg = std::ffi::CString::new("Newton-PCG").unwrap();
    assert_eq!(
        unsafe { rgmin_method_from_name(pcg.as_ptr(), &mut tag) },
        rgmin_status_t::RGMIN_SUCCESS
    );
    assert_eq!(tag, rgmin_method_t::RGMIN_NEWTON_PCG);
    let bad = std::ffi::CString::new("not-a-solver").unwrap();
    assert_eq!(
        unsafe { rgmin_method_from_name(bad.as_ptr(), &mut tag) },
        rgmin_status_t::RGMIN_INVALID_PARAMETER
    );
    assert_eq!(
        unsafe { rgmin_method_from_name(std::ptr::null(), &mut tag) },
        rgmin_status_t::RGMIN_INVALID_PARAMETER
    );
    assert_eq!(unsafe { rgmin_solver_gradient_calls(std::ptr::null()) }, 0);
    assert_eq!(unsafe { rgmin_solver_hvp_calls(std::ptr::null()) }, 0);

    let count = BowlCount {
        grads: AtomicUsize::new(0),
        hvps: AtomicUsize::new(0),
    };
    let ctrl = rgmin_control_t {
        maxiter: 20,
        gtol: 1e-10,
        istep: 0.1,
        memory: 0,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let user = &count as *const BowlCount as *mut c_void;
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_NEWTON_CG, &ctrl, 4) };
    assert!(!session.is_null());
    let mut x = [1.0_f64, -0.5, 0.25, 0.1];
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    for _ in 0..20 {
        let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 4) };
        let st = unsafe {
            rgmin_solver_step(
                session,
                Some(ncg_bowl_eval),
                Some(ncg_bowl_grad),
                user,
                xt,
                &mut out,
            )
        };
        unsafe { rgmin_tensor_free(xt) };
        assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
        if out.grad_norm < 1e-8 {
            break;
        }
    }
    assert!(out.grad_norm < 1e-8, "|g| {}", out.grad_norm);
    let grads = unsafe { rgmin_solver_gradient_calls(session) };
    let hvps = unsafe { rgmin_solver_hvp_calls(session) };
    assert!(grads > 0 && hvps > 0, "grads {grads} hvps {hvps}");
    assert_eq!(count.grads.load(Ordering::Relaxed), grads + hvps);
    unsafe { rgmin_solver_free(session) };

    count.grads.store(0, Ordering::Relaxed);
    count.hvps.store(0, Ordering::Relaxed);
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_NEWTON_CG, &ctrl, 4) };
    let mut x = [1.0_f64, -0.5, 0.25, 0.1];
    for _ in 0..20 {
        let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 4) };
        let st = unsafe {
            rgmin_solver_step_hvp(
                session,
                Some(ncg_bowl_eval),
                Some(ncg_bowl_grad),
                Some(ncg_bowl_hvp),
                user,
                xt,
                &mut out,
            )
        };
        unsafe { rgmin_tensor_free(xt) };
        assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
        if out.grad_norm < 1e-8 {
            break;
        }
    }
    assert!(out.grad_norm < 1e-8, "|g| {}", out.grad_norm);
    let grads = unsafe { rgmin_solver_gradient_calls(session) };
    let hvps = unsafe { rgmin_solver_hvp_calls(session) };
    assert_eq!(count.grads.load(Ordering::Relaxed), grads);
    assert_eq!(count.hvps.load(Ordering::Relaxed), hvps);
    assert!(hvps > 0, "analytic products were not counted");
    unsafe { rgmin_solver_free(session) };
}

unsafe extern "C" fn exp_chain_eval(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    let mut v = 0.0;
    for i in 0..n {
        let c = unsafe { *p.add(i) };
        v += c * c;
    }
    unsafe { *value_out = 0.5 * v };
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn exp_chain_grad(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    let (gp, gn) = unsafe { cpu_f64(g as *const _) };
    assert_eq!(gn, n);
    for i in 0..n {
        unsafe { *(gp as *mut f64).add(i) = *p.add(i) };
    }
    rgmin_status_t::RGMIN_SUCCESS
}

#[test]
fn c_abi_exp_installs_and_steps() {
    let ctrl = rgmin_control_t {
        maxiter: 1,
        gtol: 1e-12,
        istep: 1.0,
        memory: 4,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let bad = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 2) };
    let params = rgmin_exp_t {
        a: f64::NAN,
        c_stab: f64::NAN,
        mu: 2.0,
        r_nn: 1.0,
        r_cut: 0.0,
        length_x: 0.0,
        length_y: 0.0,
        length_z: 0.0,
        recalc_mu: 0,
    };
    let pair_i = [0u32];
    let pair_j = [1u32];
    let dist = [1.0f64];
    let st = unsafe {
        rgmin_solver_set_exp(
            bad,
            &params,
            pair_i.as_ptr(),
            pair_j.as_ptr(),
            dist.as_ptr(),
            1,
            std::ptr::null(),
            std::ptr::null(),
            0,
        )
    };
    assert_eq!(st, rgmin_status_t::RGMIN_INVALID_PARAMETER);
    unsafe { rgmin_solver_free(bad) };

    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 6) };
    assert!(!session.is_null());
    let st = unsafe {
        rgmin_solver_set_exp(
            session,
            &params,
            pair_i.as_ptr(),
            pair_j.as_ptr(),
            dist.as_ptr(),
            1,
            std::ptr::null(),
            std::ptr::null(),
            0,
        )
    };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    let mu = unsafe { rgmin_solver_exp_mu(session) };
    assert!((mu - 2.0).abs() < 1e-12, "mu {mu}");

    let mut x = [0.4, 0.1, -0.2, -0.3, 0.2, 0.05];
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 6) };
    let st = unsafe {
        rgmin_solver_step(
            session,
            Some(exp_chain_eval),
            Some(exp_chain_grad),
            std::ptr::null_mut(),
            xt,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert!(out.grad_norm < 1.0, "grad {}", out.grad_norm);
    unsafe {
        rgmin_solver_clear_exp(session);
        assert!(rgmin_solver_exp_mu(session).is_nan());
        rgmin_solver_free(session);
    }
}

#[test]
fn c_abi_exp_mu_floor_rejects_a_missing_preconditioner() {
    let missing = unsafe { rgmin_solver_set_exp_mu_floor(std::ptr::null_mut(), 1) };
    assert_eq!(missing, rgmin_status_t::RGMIN_INVALID_PARAMETER);
    let err = last_error_text();
    assert!(err.contains("rgmin_solver_set_exp_mu_floor"), "{err}");
    assert!(err.contains("null"), "{err}");

    let ctrl = rgmin_control_t {
        maxiter: 1,
        gtol: 1e-12,
        istep: 1.0,
        memory: 4,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 6) };
    assert!(!session.is_null());
    let bare = unsafe { rgmin_solver_set_exp_mu_floor(session, 1) };
    assert_eq!(bare, rgmin_status_t::RGMIN_INVALID_PARAMETER);
    let err = last_error_text();
    assert!(err.contains("no exponential preconditioner"), "{err}");

    let params = rgmin_exp_t {
        a: f64::NAN,
        c_stab: f64::NAN,
        mu: 2.0,
        r_nn: 1.0,
        r_cut: 0.0,
        length_x: 0.0,
        length_y: 0.0,
        length_z: 0.0,
        recalc_mu: 0,
    };
    let pair_i = [0u32];
    let pair_j = [1u32];
    let dist = [1.0f64];
    let st = unsafe {
        rgmin_solver_set_exp(
            session,
            &params,
            pair_i.as_ptr(),
            pair_j.as_ptr(),
            dist.as_ptr(),
            1,
            std::ptr::null(),
            std::ptr::null(),
            0,
        )
    };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    let on = unsafe { rgmin_solver_set_exp_mu_floor(session, 1) };
    assert_eq!(on, rgmin_status_t::RGMIN_SUCCESS);
    assert_eq!(last_error_text(), "");
    let off = unsafe { rgmin_solver_set_exp_mu_floor(session, 0) };
    assert_eq!(off, rgmin_status_t::RGMIN_SUCCESS);
    assert_eq!(last_error_text(), "");
    unsafe { rgmin_solver_free(session) };
}

unsafe extern "C" fn soft_chain_eval(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    let mut v = 0.0;
    for i in 0..n {
        let c = unsafe { *p.add(i) };
        v += c * c;
    }
    unsafe { *value_out = 0.025 * v };
    rgmin_status_t::RGMIN_SUCCESS
}

/// `0.05 x`. The Rayleigh quotient against the two-atom metric at
/// `mu = 1` is at most `0.05 / 0.1`, so the estimate is below 1.
unsafe extern "C" fn soft_chain_grad(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    let (gp, gn) = unsafe { cpu_f64(g as *const _) };
    assert_eq!(gn, n);
    for i in 0..n {
        unsafe { *(gp as *mut f64).add(i) = 0.05 * *p.add(i) };
    }
    rgmin_status_t::RGMIN_SUCCESS
}

/// Energy scale after one step with the floor calls in `floors`.
fn c_exp_mu_after_floors(floors: &[i32]) -> f64 {
    let ctrl = rgmin_control_t {
        maxiter: 1,
        gtol: 1e-12,
        istep: 1.0,
        memory: 4,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 6) };
    assert!(!session.is_null());
    let params = rgmin_exp_t {
        a: f64::NAN,
        c_stab: f64::NAN,
        mu: f64::NAN,
        r_nn: 1.0,
        r_cut: 0.0,
        length_x: 0.0,
        length_y: 0.0,
        length_z: 0.0,
        recalc_mu: 0,
    };
    let pair_i = [0u32];
    let pair_j = [1u32];
    let dist = [1.0f64];
    let st = unsafe {
        rgmin_solver_set_exp(
            session,
            &params,
            pair_i.as_ptr(),
            pair_j.as_ptr(),
            dist.as_ptr(),
            1,
            std::ptr::null(),
            std::ptr::null(),
            0,
        )
    };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    for &on in floors {
        let st = unsafe { rgmin_solver_set_exp_mu_floor(session, on) };
        assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    }
    let mut x = [0.4, 0.1, -0.2, -0.3, 0.2, 0.05];
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 6) };
    let st = unsafe {
        rgmin_solver_step(
            session,
            Some(soft_chain_eval),
            Some(soft_chain_grad),
            std::ptr::null_mut(),
            xt,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    let mu = unsafe { rgmin_solver_exp_mu(session) };
    unsafe { rgmin_solver_free(session) };
    mu
}

#[test]
fn c_abi_exp_mu_floor_caps_the_estimate_and_clears() {
    let raw = c_exp_mu_after_floors(&[]);
    assert!(
        raw > 0.0 && raw < 1.0,
        "estimate without the floor is {raw}"
    );
    assert_eq!(c_exp_mu_after_floors(&[1]).to_bits(), 1.0_f64.to_bits());
    assert_eq!(c_exp_mu_after_floors(&[7]).to_bits(), 1.0_f64.to_bits());
    assert_eq!(c_exp_mu_after_floors(&[1, 0]).to_bits(), raw.to_bits());
}

/// Counts calls in `user`, a `(calls, saw a non-finite coordinate)` pair.
unsafe extern "C" fn sent_eval(
    user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    let sent = unsafe { &mut *(user as *mut (usize, bool)) };
    let (p, n) = unsafe { cpu_f64(x) };
    sent.0 += 1;
    sent.1 |= (0..n).any(|i| !unsafe { *p.add(i) }.is_finite());
    unsafe { *value_out = 1.0 };
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn refused_grad(
    _user: *mut c_void,
    _x: *const DLManagedTensorVersioned,
    _g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    rgmin_status_t::RGMIN_INTERNAL_ERROR
}

/// A refused gradient reaches the solver as `(+inf, NaN)`. At the start no
/// direction exists, so every method refuses after one evaluation instead
/// of sending the callback a NaN or clipped-to-the-bound coordinate.
#[test]
fn c_abi_a_refused_start_gradient_sends_no_nan_coordinate() {
    use rgmin_method_t::*;
    let ctrl = scg_bowl_ctrl();
    for method in [
        RGMIN_STEEPEST,
        RGMIN_POLAK_RIBIERE,
        RGMIN_BB,
        RGMIN_BFGS,
        RGMIN_LBFGS,
        RGMIN_SR1,
        RGMIN_SR2,
        RGMIN_FIRE,
        RGMIN_FIRE2,
    ] {
        let mut x = [1.0, 1.0];
        let mut sent = (0usize, false);
        let user = &mut sent as *mut (usize, bool) as *mut c_void;
        let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
        let mut out = rgmin_report_t {
            value: 0.0,
            steps: 0,
            grad_norm: 0.0,
            stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
            converged: 0,
        };
        let st = unsafe {
            let session = rgmin_solver_create(method, &ctrl, 2);
            let st = [
                rgmin_minimize(
                    Some(sent_eval),
                    Some(refused_grad),
                    user,
                    xt,
                    &ctrl,
                    method,
                    &mut out,
                ),
                rgmin_solver_step(
                    session,
                    Some(sent_eval),
                    Some(refused_grad),
                    user,
                    xt,
                    &mut out,
                ),
            ];
            rgmin_solver_free(session);
            rgmin_tensor_free(xt);
            st
        };
        assert_eq!(st, [rgmin_status_t::RGMIN_INTERNAL_ERROR; 2], "{method:?}");
        assert_eq!((sent, x), ((2, false), [1.0, 1.0]), "{method:?}");
    }
}

/// `f = |x_0 - a|^2 + |x_1 - b|^2` over two atoms, tethers in `user`.
unsafe extern "C" fn tether_eval(
    user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    let t = unsafe { &*(user as *const [f64; 6]) };
    let (p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 6);
    let mut acc = 0.0;
    for (i, ti) in t.iter().enumerate() {
        let d = unsafe { *p.add(i) } - ti;
        acc += d * d;
    }
    unsafe { *value_out = acc };
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn tether_grad(
    user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let t = unsafe { &*(user as *const [f64; 6]) };
    let (p, n) = unsafe { cpu_f64(x) };
    let (gp, gn) = unsafe { cpu_f64(g as *const _) };
    assert_eq!((n, gn), (6, 6));
    for (i, ti) in t.iter().enumerate() {
        unsafe { *(gp as *mut f64).add(i) = 2.0 * (*p.add(i) - ti) };
    }
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn tether_hess(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    h: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let (_, n) = unsafe { cpu_f64(x) };
    let (hp, hn) = unsafe { cpu_f64(h as *const _) };
    assert_eq!(hn, n * n);
    for i in 0..n {
        for j in 0..n {
            unsafe { *(hp as *mut f64).add(i * n + j) = if i == j { 2.0 } else { 0.0 } };
        }
    }
    rgmin_status_t::RGMIN_SUCCESS
}

/// `f = -force . x` with the force in `user`.
unsafe extern "C" fn pull_eval(
    user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    let force = unsafe { &*(user as *const [f64; 6]) };
    let (p, _) = unsafe { cpu_f64(x) };
    let dot: f64 = force
        .iter()
        .enumerate()
        .map(|(i, f)| f * unsafe { *p.add(i) })
        .sum();
    unsafe { *value_out = -dot };
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn pull_grad(
    user: *mut c_void,
    _x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let force = unsafe { &*(user as *const [f64; 6]) };
    let (gp, _) = unsafe { cpu_f64(g as *const _) };
    for (i, f) in force.iter().enumerate() {
        unsafe { *(gp as *mut f64).add(i) = -f };
    }
    rgmin_status_t::RGMIN_SUCCESS
}

fn constrained_report() -> rgmin_report_t {
    rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_BUDGET,
        converged: 0,
    }
}

/// Every C method on a bond of length 1.2 between two atoms tethered to
/// `a` and `b`, masses 1 and 7. The minimum is `c + L u / 2` and
/// `c - L u / 2` with `u` along `a - b` and `c` their midpoint, and each
/// step ends on the set.
#[test]
fn c_abi_every_method_reaches_the_constrained_minimum() {
    use rgmin::ffi::{
        rgmin_constraints_create_at, rgmin_constraints_excess, rgmin_constraints_free,
        rgmin_constraints_set_masses, rgmin_solver_set_distance_constraints,
        rgmin_solver_step_hess,
    };
    let mut tethers = [0.3, -0.1, 0.2, -0.1, 0.2, -0.05];
    let user = tethers.as_mut_ptr() as *mut c_void;
    let tilt = 30_f64.to_radians();
    let start = [
        0.5 + 0.6 * tilt.cos(),
        0.4 + 0.6 * tilt.sin(),
        0.1,
        0.5 - 0.6 * tilt.cos(),
        0.4 - 0.6 * tilt.sin(),
        0.1,
    ];
    let (pi, pj) = ([0_u32], [1_u32]);
    let set =
        unsafe { rgmin_constraints_create_at(pi.as_ptr(), pj.as_ptr(), 1, start.as_ptr(), 6) };
    assert!(!set.is_null());
    let masses = [1.0, 7.0];
    assert_eq!(
        unsafe { rgmin_constraints_set_masses(set, masses.as_ptr(), 2) },
        rgmin_status_t::RGMIN_SUCCESS
    );
    let ab: Vec<f64> = (0..3).map(|c| tethers[c] - tethers[3 + c]).collect();
    let dist = ab.iter().map(|v| v * v).sum::<f64>().sqrt();
    let want: Vec<f64> = (0..6)
        .map(|k| {
            let c = k % 3;
            let mid = (tethers[c] + tethers[3 + c]) / 2.0;
            let sign = if k < 3 { 1.0 } else { -1.0 };
            mid + sign * 0.6 * ab[c] / dist
        })
        .collect();
    let gtol = f64::EPSILON.powf(1.0 / 3.0);
    let ctrl = rgmin_control_t {
        maxiter: 2000,
        gtol,
        istep: 0.1,
        memory: 8,
        maxmove: 0.2,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    use rgmin_method_t::*;
    let methods = [
        (RGMIN_LBFGS, false),
        (RGMIN_BFGS, false),
        (RGMIN_SR1, false),
        (RGMIN_SR2, false),
        (RGMIN_BB, false),
        (RGMIN_STEEPEST, false),
        (RGMIN_POLAK_RIBIERE, false),
        (RGMIN_FLETCHER_REEVES, false),
        (RGMIN_HAGER_ZHANG, false),
        (RGMIN_FIRE, false),
        (RGMIN_FIRE2, false),
        (RGMIN_NEWTON_CG, false),
        (RGMIN_NEWTON_PCG, false),
        (RGMIN_NEWTON, true),
        (RGMIN_RFO, true),
        (RGMIN_DOGLEG, true),
    ];
    for accept in [
        rgmin_accept_t::RGMIN_ACCEPT_NONE,
        rgmin_accept_t::RGMIN_ACCEPT_ENERGY,
        rgmin_accept_t::RGMIN_ACCEPT_NONMONOTONE,
    ] {
        for (method, hess) in methods {
            let session = unsafe { rgmin_solver_create(method, &ctrl, 6) };
            assert!(!session.is_null());
            unsafe { rgmin_solver_set_accept(session, accept) };
            assert_eq!(
                unsafe { rgmin_solver_set_distance_constraints(session, set) },
                rgmin_status_t::RGMIN_SUCCESS
            );
            let mut x = start;
            let mut out = constrained_report();
            let mut stopped = false;
            for _ in 0..ctrl.maxiter {
                let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 6) };
                let st = unsafe {
                    if hess {
                        rgmin_solver_step_hess(
                            session,
                            Some(tether_eval),
                            Some(tether_grad),
                            Some(tether_hess),
                            user,
                            xt,
                            &mut out,
                        )
                    } else {
                        rgmin_solver_step(
                            session,
                            Some(tether_eval),
                            Some(tether_grad),
                            user,
                            xt,
                            &mut out,
                        )
                    }
                };
                unsafe { rgmin_tensor_free(xt) };
                assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS, "{method:?} {accept:?}");
                let excess = unsafe { rgmin_constraints_excess(set, x.as_ptr(), 6) };
                assert!(excess <= 1.0, "{method:?} {accept:?}: excess {excess}");
                if out.grad_norm < gtol {
                    stopped = true;
                    break;
                }
            }
            unsafe { rgmin_solver_free(session) };
            assert!(stopped, "{method:?} {accept:?}: no stop");
            // k = 2, k_min = min(k, k D / L); forming x and x - x* rounds
            // each coordinate at most 9.5 times at the largest |x|.
            let k_min = 2.0_f64.min(2.0 * dist / 1.2);
            let scale = x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let m = 10.0 * f64::EPSILON / 2.0;
            let tol = 2_f64.sqrt() * out.grad_norm / k_min + 6_f64.sqrt() * m / (1.0 - m) * scale;
            let off = x
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(off <= tol, "{method:?} {accept:?}: |x - x*| {off} > {tol}");
        }
    }
    unsafe { rgmin_constraints_free(set) };
}

/// A set that does not describe one, a refused setting and a step the
/// set cannot be met at each give `RGMIN_CONSTRAINT_ERROR` with the kind,
/// and leave `x` where it was.
#[test]
fn c_abi_constraint_failures_are_typed_and_leave_x() {
    use rgmin::ffi::{
        rgmin_constraint_error_t, rgmin_constraints_constrain, rgmin_constraints_create,
        rgmin_constraints_create_at, rgmin_constraints_excess, rgmin_constraints_free,
        rgmin_constraints_set_lincs_order, rgmin_constraints_set_masses,
        rgmin_constraints_set_settle, rgmin_constraints_set_solver,
        rgmin_constraints_set_tolerance, rgmin_last_constraint_error,
        rgmin_solver_clear_distance_constraints, rgmin_solver_set_distance_constraints,
        rgmin_solver_set_periodic,
    };
    use rgmin_constraint_error_t::*;
    let kind = rgmin_last_constraint_error;
    let null = std::ptr::null::<u32>();
    let same = [0_u32];
    let one = [1.0_f64];
    let made = unsafe { rgmin_constraints_create(null, null, one.as_ptr(), 1) };
    assert!(made.is_null());
    assert_eq!(kind(), RGMIN_CONSTRAINT_NONE);
    assert!(!last_error_text().is_empty());
    let made = unsafe { rgmin_constraints_create(same.as_ptr(), same.as_ptr(), one.as_ptr(), 1) };
    assert!(made.is_null());
    assert_eq!(kind(), RGMIN_CONSTRAINT_MALFORMED);
    let x = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let (pi, pj, far) = ([0_u32], [1_u32], [2_u32]);
    let made = unsafe { rgmin_constraints_create_at(pi.as_ptr(), far.as_ptr(), 1, x.as_ptr(), 6) };
    assert!(made.is_null());
    assert_eq!(kind(), RGMIN_CONSTRAINT_OUT_OF_RANGE);

    let set = unsafe { rgmin_constraints_create_at(pi.as_ptr(), pj.as_ptr(), 1, x.as_ptr(), 6) };
    assert!(!set.is_null());
    let bad = [1.0, -2.0];
    let st = unsafe { rgmin_constraints_set_masses(set, bad.as_ptr(), 2) };
    assert_eq!(st, rgmin_status_t::RGMIN_CONSTRAINT_ERROR);
    assert_eq!(kind(), RGMIN_CONSTRAINT_MASS);
    let st = unsafe { rgmin_constraints_set_tolerance(set, -1.0) };
    assert_eq!(st, rgmin_status_t::RGMIN_CONSTRAINT_ERROR);
    assert_eq!(kind(), RGMIN_CONSTRAINT_MALFORMED);
    let st = unsafe { rgmin_constraints_set_solver(set, 7) };
    assert_eq!(st, rgmin_status_t::RGMIN_INVALID_PARAMETER);
    assert_eq!(kind(), RGMIN_CONSTRAINT_NONE);
    for (st, name) in [
        (unsafe { rgmin_constraints_set_solver(set, 1) }, "solver"),
        (unsafe { rgmin_constraints_set_settle(set, 0) }, "settle"),
        (
            unsafe { rgmin_constraints_set_lincs_order(set, 4) },
            "order",
        ),
        (
            unsafe { rgmin_constraints_set_lincs_order(set, 0) },
            "derived order",
        ),
        (
            unsafe { rgmin_constraints_set_tolerance(set, 0.0) },
            "tolerance",
        ),
    ] {
        assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS, "{name}");
    }
    assert!(unsafe { rgmin_constraints_excess(set, std::ptr::null(), 6) }.is_nan());
    assert!(unsafe { rgmin_constraints_excess(set, x.as_ptr(), 5) }.is_nan());
    assert!(unsafe { rgmin_constraints_excess(set, x.as_ptr(), 6) } <= 1.0);

    // Sideways ends 1.2 apart: no correction along the old bond closes it.
    let mut wide = [0.0, 0.6, 0.0, 1.0, -0.6, 0.0];
    let before = wide;
    let st = unsafe { rgmin_constraints_constrain(set, x.as_ptr(), wide.as_mut_ptr(), 6) };
    assert_eq!(st, rgmin_status_t::RGMIN_CONSTRAINT_ERROR);
    assert!(matches!(
        kind(),
        RGMIN_CONSTRAINT_REVERSED | RGMIN_CONSTRAINT_NOT_CONVERGED
    ));
    assert_eq!(wide, before);
    let mut near = [0.0, 0.01, 0.0, 1.02, -0.01, 0.0];
    let st = unsafe { rgmin_constraints_constrain(set, x.as_ptr(), near.as_mut_ptr(), 6) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert!(unsafe { rgmin_constraints_excess(set, near.as_ptr(), 6) } <= 1.0);

    let ctrl = rgmin_control_t {
        maxiter: 10,
        gtol: 1e-12,
        istep: 1.0,
        memory: 4,
        maxmove: -1.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_STEEPEST, &ctrl, 6) };
    unsafe {
        rgmin_solver_set_accept(session, rgmin_accept_t::RGMIN_ACCEPT_NONE);
        rgmin_solver_set_periodic(session, 1);
    }
    let st = unsafe { rgmin_solver_set_distance_constraints(session, set) };
    assert_eq!(st, rgmin_status_t::RGMIN_CONSTRAINT_ERROR);
    assert_eq!(kind(), RGMIN_CONSTRAINT_UNSUPPORTED);
    unsafe { rgmin_solver_set_periodic(session, 0) };
    let st = unsafe { rgmin_solver_set_distance_constraints(session, set) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    let mut force = [0.0, 3.0, 0.0, 0.0, -3.0, 0.0];
    // Under an accept rule the first step is scaled to unit length, which
    // the old bond can close; `RGMIN_ACCEPT_NONE` takes `istep * g`.
    let user = force.as_mut_ptr() as *mut c_void;
    let mut y = x;
    let mut out = constrained_report();
    let step = |session, y: &mut [f64; 6], out: &mut rgmin_report_t| {
        let yt = unsafe { rgmin_tensor_borrow_cpu_f64(y.as_mut_ptr(), 6) };
        let st =
            unsafe { rgmin_solver_step(session, Some(pull_eval), Some(pull_grad), user, yt, out) };
        unsafe { rgmin_tensor_free(yt) };
        st
    };
    assert_eq!(
        step(session, &mut y, &mut out),
        rgmin_status_t::RGMIN_CONSTRAINT_ERROR
    );
    assert!(matches!(
        kind(),
        RGMIN_CONSTRAINT_REVERSED | RGMIN_CONSTRAINT_NOT_CONVERGED
    ));
    assert_eq!(y, x);
    unsafe { rgmin_solver_set_periodic(session, 1) };
    assert_eq!(
        step(session, &mut y, &mut out),
        rgmin_status_t::RGMIN_CONSTRAINT_ERROR
    );
    assert_eq!(kind(), RGMIN_CONSTRAINT_UNSUPPORTED);
    assert_eq!(y, x);
    unsafe { rgmin_solver_clear_distance_constraints(session) };
    assert_eq!(
        step(session, &mut y, &mut out),
        rgmin_status_t::RGMIN_SUCCESS
    );
    unsafe {
        rgmin_solver_free(session);
        rgmin_constraints_free(set);
    }

    // A heavy cone on a light apex: the LINCS expansion diverges.
    let cone = 30_f64.to_radians();
    let mut z = [0.0; 12];
    for k in 0..3 {
        let phi = 2.0 * std::f64::consts::PI * k as f64 / 3.0;
        z[3 + 3 * k] = cone.sin() * phi.cos();
        z[4 + 3 * k] = cone.sin() * phi.sin();
        z[5 + 3 * k] = cone.cos();
    }
    let (ci, cj) = ([0_u32, 0, 0], [1_u32, 2, 3]);
    let set = unsafe { rgmin_constraints_create_at(ci.as_ptr(), cj.as_ptr(), 3, z.as_ptr(), 12) };
    let heavy = [1.0, 100.0, 100.0, 100.0];
    unsafe {
        assert_eq!(
            rgmin_constraints_set_masses(set, heavy.as_ptr(), 4),
            rgmin_status_t::RGMIN_SUCCESS
        );
        assert_eq!(
            rgmin_constraints_set_solver(set, 2),
            rgmin_status_t::RGMIN_SUCCESS
        );
    }
    let mut moved = z.map(|v| v + 0.01);
    let before = moved;
    let st = unsafe { rgmin_constraints_constrain(set, z.as_ptr(), moved.as_mut_ptr(), 12) };
    assert_eq!(st, rgmin_status_t::RGMIN_CONSTRAINT_ERROR);
    assert_eq!(kind(), RGMIN_CONSTRAINT_LINCS_UNSAFE);
    assert_eq!(moved, before);
    unsafe { rgmin_constraints_free(set) };

    // The null contract.
    unsafe {
        rgmin_constraints_free(std::ptr::null_mut());
        rgmin_solver_clear_distance_constraints(std::ptr::null_mut());
        assert_eq!(
            rgmin_solver_set_distance_constraints(std::ptr::null_mut(), std::ptr::null()),
            rgmin_status_t::RGMIN_INVALID_PARAMETER
        );
        assert_eq!(
            rgmin_constraints_set_settle(std::ptr::null_mut(), 1),
            rgmin_status_t::RGMIN_INVALID_PARAMETER
        );
        assert!(rgmin_constraints_excess(std::ptr::null(), x.as_ptr(), 6).is_nan());
    }
}

/// The first capped step on `f = 1/2 ||x||^2` from `(1, 0, 0)` is
/// `(-0.2, 0, 0)`. A null session and a FIRE session refuse the setter.
#[test]
fn c_abi_capped_lbfgs_moves_one_atom_by_the_cap() {
    use rgmin::ffi::rgmin_solver_set_lbfgs_capped;
    assert_eq!(
        unsafe { rgmin_solver_set_lbfgs_capped(std::ptr::null_mut(), 0.2) },
        1
    );
    let ctrl = rgmin_control_t {
        maxiter: 10,
        gtol: 1e-12,
        istep: 0.1,
        memory: 8,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let fire = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_FIRE, &ctrl, 3) };
    assert_eq!(unsafe { rgmin_solver_set_lbfgs_capped(fire, 0.2) }, 1);
    unsafe { rgmin_solver_free(fire) };

    let mut x = [1.0, 0.0, 0.0];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 3) };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 3) };
    assert_eq!(unsafe { rgmin_solver_set_lbfgs_capped(session, 0.2) }, 0);
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let st = unsafe {
        rgmin_solver_step_fg(
            session,
            Some(quad3_evalgrad),
            std::ptr::null_mut(),
            xt,
            &mut out,
        )
    };
    unsafe {
        rgmin_solver_free(session);
        rgmin_tensor_free(xt);
    }
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    // The eOn cap probes curvature, then moves one atom by 0.2.
    assert!((x[0] - (1.0 - rgmin::EON_MAX_MOVE)).abs() <= 1e-12, "{x:?}");
    assert!(x[1].abs() <= 1e-12 && x[2].abs() <= 1e-12, "{x:?}");
}

unsafe extern "C" fn quad3_evalgrad(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    let (gp, gn) = unsafe { cpu_f64(g) };
    assert_eq!((n, gn), (3, 3));
    let mut f = 0.0;
    let gp = gp as *mut f64;
    for i in 0..3 {
        let xi = unsafe { *p.add(i) };
        f += 0.5 * xi * xi;
        unsafe { *gp.add(i) = xi };
    }
    unsafe { *value_out = f };
    rgmin_status_t::RGMIN_SUCCESS
}

#[test]
fn c_abi_quickmin_steps_and_splits_the_cell() {
    let ctrl = rgmin_control_t {
        maxiter: 1,
        gtol: 0.0,
        istep: 0.05,
        memory: 0,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_QUICKMIN, &ctrl, 2) };
    assert!(!session.is_null());
    let lbfgs = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 2) };
    assert_eq!(
        unsafe { rgmin_solver_set_quickmin_cell(lbfgs, 1) },
        rgmin_status_t::RGMIN_INVALID_PARAMETER
    );
    assert_eq!(
        unsafe { rgmin_solver_set_quickmin_cell(session, 1) },
        rgmin_status_t::RGMIN_SUCCESS
    );
    assert_eq!(
        unsafe { rgmin_solver_set_quickmin_cell(session, 0) },
        rgmin_status_t::RGMIN_INVALID_PARAMETER
    );
    let mut x = [-1.2, 1.0];
    let start = x;
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
    let st = unsafe {
        rgmin_solver_step(
            session,
            Some(rosen_eval),
            Some(rosen_grad),
            std::ptr::null_mut(),
            xt,
            &mut out,
        )
    };
    unsafe {
        rgmin_tensor_free(xt);
        rgmin_solver_free(session);
        rgmin_solver_free(lbfgs);
    }
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert!(x != start, "quick-min left the start {x:?}");
}

#[test]
fn c_abi_diis_reduces_a_quadratic() {
    let mut x = [1.0, -0.5];
    let ctrl = rgmin_control_t {
        maxiter: 1,
        gtol: 1e-12,
        istep: 0.4,
        memory: 6,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_DIIS, &ctrl, 2) };
    assert!(!session.is_null());
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let mut last = f64::INFINITY;
    // The default per-atom cap of 0.2 shortens the early DIIS steps.
    for _ in 0..80 {
        let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
        let st = unsafe {
            rgmin_solver_step(
                session,
                Some(bowl_eval),
                Some(bowl_grad),
                std::ptr::null_mut(),
                xt,
                &mut out,
            )
        };
        unsafe { rgmin_tensor_free(xt) };
        assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
        last = out.grad_norm;
        if last < 1e-6 {
            break;
        }
    }
    unsafe { rgmin_solver_free(session) };
    assert!(last < 1e-6, "grad norm {last} at {x:?}");
}

#[test]
fn c_abi_respects_maxmove_when_initial_step_is_larger() {
    let mut x = [1.0, 0.0];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
    let ctrl = rgmin_control_t {
        maxiter: 1,
        gtol: 1e-12,
        istep: 10.0,
        memory: 10,
        maxmove: 0.1,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let st = unsafe {
        rgmin_minimize(
            Some(rosen_eval),
            Some(rosen_grad),
            std::ptr::null_mut(),
            xt,
            &ctrl,
            rgmin_method_t::RGMIN_LBFGS,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert!((1.0 - x[0]).abs() <= 0.1 + 1e-12);
}

/// Every C setter the header exports has to survive being called: on a
/// live session, and on a null one, where the contract is a silent
/// no-op rather than a crash. These were the thirteen exported symbols
/// with no test at the C surface -- the ABI cannot be called stable
/// while most of it has never been dialled from C.
#[test]
fn lowest_eigenpair_rejects_unknown_integer_without_wrapping() {
    let mut x = [0.0_f64; 2];
    let mut seed = [1.0, 0.0];
    let mut mode = [42.0_f64; 2];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
    let st = unsafe { rgmin_tensor_borrow_cpu_f64(seed.as_mut_ptr(), 2) };
    let mt = unsafe { rgmin_tensor_borrow_cpu_f64(mode.as_mut_ptr(), 2) };
    for kind in [-1, 256, 270, i32::MAX] {
        let params = rgmin_eigen_params_t {
            kind,
            nev: 1,
            krylov: 2,
            max_iter: 0,
            tol: 0.0,
        };
        let mut out = rgmin_lowest_mode_t {
            value: 17.0,
            actions: 19,
        };
        let status = unsafe {
            rgmin_lowest_eigenpair(
                Some(gapped_hvp),
                std::ptr::null_mut(),
                xt,
                st,
                mt,
                &params,
                &mut out,
            )
        };
        assert_eq!(
            status,
            rgmin_status_t::RGMIN_INVALID_PARAMETER,
            "kind {kind}"
        );
        assert_eq!(mode, [42.0, 42.0]);
        assert_eq!(out.value, 17.0);
        assert_eq!(out.actions, 19);
    }
    unsafe {
        rgmin_tensor_free(xt);
        rgmin_tensor_free(st);
        rgmin_tensor_free(mt);
    }
}

#[test]
fn lowest_eigenpair_accepts_in_place_seed_and_point_storage() {
    for output_is_seed in [true, false] {
        let mut point = [0.0_f64; 6];
        let mut seed = [0.2, 0.7, 0.1, 0.0, 0.0, 0.0];
        let xt = unsafe { rgmin_tensor_borrow_cpu_f64(point.as_mut_ptr(), 6) };
        let st = unsafe { rgmin_tensor_borrow_cpu_f64(seed.as_mut_ptr(), 6) };
        let mt = if output_is_seed { st } else { xt };
        let params = rgmin_eigen_params_t {
            kind: rgmin_eigen_kind_t::RGMIN_EIGEN_LANCZOS as i32,
            nev: 1,
            krylov: 6,
            max_iter: 0,
            tol: 0.0,
        };
        let mut out = rgmin_lowest_mode_t {
            value: 0.0,
            actions: 0,
        };
        let status = unsafe {
            rgmin_lowest_eigenpair(
                Some(gapped_hvp),
                std::ptr::null_mut(),
                xt,
                st,
                mt,
                &params,
                &mut out,
            )
        };
        unsafe {
            rgmin_tensor_free(xt);
            rgmin_tensor_free(st);
        }
        assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS);
        assert!((out.value + 8.0).abs() < 1e-12);
        let mode = if output_is_seed { &seed } else { &point };
        assert!(mode[0].abs() > 0.99, "mode {mode:?}");
        assert!((mode.iter().map(|v| v * v).sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(out.actions <= 6);
    }
}

/// rgmin_solver_forget_evaluation drops only the cached point: the step
/// after it evaluates its start once more and otherwise matches a session
/// that kept the point, pairs and iterate included.
#[test]
fn c_abi_forget_evaluation_costs_one_call_and_keeps_memory() {
    use rgmin::ffi::{rgmin_solver_forget_evaluation, rgmin_solver_pair_count};
    let ctrl = rgmin_control_t {
        maxiter: 1,
        gtol: 1e-12,
        istep: 0.1,
        memory: 10,
        maxmove: 0.2,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let run = |forget: bool| {
        let mut x = [-1.2_f64, 1.0];
        let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 2) };
        assert!(!session.is_null());
        unsafe { rgmin_solver_set_accept(session, rgmin_accept_t::RGMIN_ACCEPT_NONE) };
        let mut out = rgmin_report_t {
            value: 0.0,
            steps: 0,
            grad_norm: 0.0,
            stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
            converged: 0,
        };
        let mut calls = Vec::new();
        for step in 0..3 {
            if forget && step == 2 {
                unsafe { rgmin_solver_forget_evaluation(session) };
            }
            let mut n = 0usize;
            let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
            let st = unsafe {
                rgmin_solver_step_fg(
                    session,
                    Some(rosen_evalgrad),
                    (&mut n as *mut usize).cast(),
                    xt,
                    &mut out,
                )
            };
            unsafe { rgmin_tensor_free(xt) };
            assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
            calls.push(n);
        }
        let pairs = unsafe { rgmin_solver_pair_count(session) };
        unsafe { rgmin_solver_free(session) };
        (x, calls, pairs)
    };
    let (kept_x, kept_calls, kept_pairs) = run(false);
    let (forgot_x, forgot_calls, forgot_pairs) = run(true);
    assert_eq!(forgot_calls[..2], kept_calls[..2]);
    assert_eq!(
        forgot_calls[2],
        kept_calls[2] + 1,
        "{kept_calls:?} {forgot_calls:?}"
    );
    assert_eq!(forgot_pairs, kept_pairs);
    assert_eq!(forgot_x, kept_x);
    unsafe { rgmin_solver_forget_evaluation(std::ptr::null_mut()) };
}

/// rgmin_solver_set_lbfgs_neb_guards survives live and null sessions and
/// clears the pair memory when it toggles the guards.
#[test]
fn c_abi_lbfgs_neb_guards_toggle_resets_pairs() {
    use rgmin::ffi::{
        rgmin_solver_pair_count, rgmin_solver_push_pair, rgmin_solver_set_lbfgs_neb_guards,
    };
    let ctrl = rgmin_control_t {
        maxiter: 1,
        gtol: 0.0,
        istep: 1.0,
        memory: 2,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 2) };
    assert!(!session.is_null());
    let s = [1.0_f64, 0.0];
    let y = [2.0_f64, 0.0];
    assert_eq!(
        unsafe { rgmin_solver_push_pair(session, s.as_ptr(), y.as_ptr(), 2) },
        0
    );
    assert_eq!(unsafe { rgmin_solver_pair_count(session) }, 1);
    unsafe { rgmin_solver_set_lbfgs_neb_guards(session, 1) };
    assert_eq!(unsafe { rgmin_solver_pair_count(session) }, 0);
    assert_eq!(
        unsafe { rgmin_solver_push_pair(session, s.as_ptr(), y.as_ptr(), 2) },
        0
    );
    unsafe { rgmin_solver_set_lbfgs_neb_guards(session, 1) };
    assert_eq!(
        unsafe { rgmin_solver_pair_count(session) },
        1,
        "no toggle, no reset"
    );
    unsafe {
        rgmin_solver_free(session);
        rgmin_solver_set_lbfgs_neb_guards(std::ptr::null_mut(), 1);
    }
}

unsafe extern "C" fn chain_eval(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    let mut v = 0.0;
    for i in 0..n {
        let c = unsafe { *p.add(i) };
        v += c * c;
    }
    unsafe { *value_out = 0.5 * v };
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn chain_grad(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    let (gp, gn) = unsafe { cpu_f64(g as *const _) };
    assert_eq!(gn, n);
    for i in 0..n {
        unsafe { *(gp as *mut f64).add(i) = *p.add(i) };
    }
    rgmin_status_t::RGMIN_SUCCESS
}

fn precon_blank(kind: u32) -> rgmin::ffi::rgmin_precon_t {
    let mut p = unsafe { std::mem::zeroed() };
    unsafe { rgmin::ffi::rgmin_precon_init(&mut p, kind) };
    p
}

#[test]
fn c_abi_lindh_ff_and_auto_install_and_step() {
    use rgmin::ffi::{
        RGMIN_GEOM_CLUSTER, RGMIN_GEOM_MOLECULE, RGMIN_PRECON_AUTO, RGMIN_PRECON_FF,
        RGMIN_PRECON_LINDH, rgmin_bond_t, rgmin_solver_clear_precon, rgmin_solver_precon_scale,
        rgmin_solver_set_precon,
    };

    let ctrl = rgmin_control_t {
        maxiter: 1,
        gtol: 1e-12,
        istep: 1.0,
        memory: 4,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let numbers = [1i32, 1];
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 6) };
    assert!(!session.is_null());
    let mut bad_p = precon_blank(RGMIN_PRECON_LINDH);
    let bad_z = [0i32, 1];
    bad_p.numbers = bad_z.as_ptr();
    bad_p.natoms = 2;
    bad_p.mu = 1.0;
    let bad = unsafe { rgmin_solver_set_precon(session, &bad_p) };
    assert_eq!(bad, rgmin_status_t::RGMIN_INVALID_PARAMETER);
    let mut lindh = precon_blank(RGMIN_PRECON_LINDH);
    lindh.numbers = numbers.as_ptr();
    lindh.natoms = 2;
    lindh.mu = 1.0;
    let st = unsafe { rgmin_solver_set_precon(session, &lindh) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    let mut x = [0.74, 0.1, -0.05, 0.0, 0.02, 0.0];
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 6) };
    let st = unsafe {
        rgmin_solver_step(
            session,
            Some(chain_eval),
            Some(chain_grad),
            std::ptr::null_mut(),
            xt,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    let scale = unsafe { rgmin_solver_precon_scale(session) };
    assert!((scale - 1.0).abs() < 1e-12, "lindh scale {scale}");
    unsafe {
        rgmin_solver_clear_precon(session);
        assert!(rgmin_solver_precon_scale(session).is_nan());
    }

    let bonds = [rgmin_bond_t { i: 0, j: 1, k: 2.0 }];
    let mut ff = precon_blank(RGMIN_PRECON_FF);
    ff.bonds = bonds.as_ptr();
    ff.nbonds = 1;
    ff.mu = 2.0;
    let st = unsafe { rgmin_solver_set_precon(session, &ff) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    let mut x = [1.1, 0.0, 0.0, 0.0, 0.2, -0.1];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 6) };
    let st = unsafe {
        rgmin_solver_step(
            session,
            Some(chain_eval),
            Some(chain_grad),
            std::ptr::null_mut(),
            xt,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    let scale = unsafe { rgmin_solver_precon_scale(session) };
    assert!((scale - 2.0).abs() < 1e-12, "ff scale {scale}");
    let rejected_bond = [rgmin_bond_t { i: 0, j: 9, k: 1.0 }];
    ff.bonds = rejected_bond.as_ptr();
    let rejected = unsafe { rgmin_solver_set_precon(session, &ff) };
    assert_eq!(rejected, rgmin_status_t::RGMIN_INVALID_PARAMETER);
    unsafe {
        rgmin_solver_clear_precon(std::ptr::null_mut());
        rgmin_solver_free(session);
    }
    let null_call = unsafe { rgmin_solver_set_precon(std::ptr::null_mut(), &ff) };
    assert_eq!(null_call, rgmin_status_t::RGMIN_INVALID_PARAMETER);

    let water = [8i32, 1, 1];
    let mol = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 9) };
    let mut auto_p = precon_blank(RGMIN_PRECON_AUTO);
    auto_p.numbers = water.as_ptr();
    auto_p.natoms = 3;
    auto_p.geometry_kind = RGMIN_GEOM_MOLECULE;
    auto_p.mu = 1.0;
    let st = unsafe { rgmin_solver_set_precon(mol, &auto_p) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    let argon = [18i32; 3];
    auto_p.numbers = argon.as_ptr();
    auto_p.geometry_kind = RGMIN_GEOM_CLUSTER;
    let st = unsafe { rgmin_solver_set_precon(mol, &auto_p) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert!(unsafe { rgmin_solver_precon_scale(mol) }.is_nan());
    unsafe { rgmin_solver_free(mol) };

    let fire = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_FIRE, &ctrl, 9) };
    auto_p.numbers = water.as_ptr();
    auto_p.geometry_kind = RGMIN_GEOM_MOLECULE;
    let st = unsafe { rgmin_solver_set_precon(fire, &auto_p) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert!(unsafe { rgmin_solver_precon_scale(fire) }.is_nan());
    let mut short = auto_p;
    short.struct_size = (std::mem::size_of::<rgmin::ffi::rgmin_precon_t>() - 1) as u32;
    let st = unsafe { rgmin_solver_set_precon(fire, &short) };
    assert_eq!(st, rgmin_status_t::RGMIN_INVALID_PARAMETER);
    short.struct_size = 8;
    let st = unsafe { rgmin_solver_set_precon(fire, &short) };
    assert_eq!(st, rgmin_status_t::RGMIN_INVALID_PARAMETER);
    unsafe { rgmin_solver_free(fire) };
}

static WATER_Z: [i32; 3] = [8, 1, 1];
static WATER_X: [f64; 9] = [0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0];
/// A cell without right angles, open along its third axis.
static SLAB: [[f64; 3]; 3] = [[3.0, 0.2, 0.0], [0.7, 3.1, 0.1], [0.0; 3]];

#[test]
fn c_abi_model_hessian_is_the_matrix_of_the_rust_metric() {
    use rgmin::ffi::{
        RGMIN_PRECON_FF, RGMIN_PRECON_LINDH, rgmin_angle_t, rgmin_bond_t, rgmin_precon_hessian,
        rgmin_precon_t,
    };
    use rgmin::{AngleTerm, BondTerm, Ff, FfParams, FfTerms, Ghost, Lindh, LindhParams};

    let hessian = |p: &rgmin_precon_t, lattice: Option<&[[f64; 3]; 3]>| {
        let mut h = Array2::from_elem((9, 9), f64::NAN);
        let rows = lattice.map_or(std::ptr::null(), |rows| rows.as_ptr().cast::<f64>());
        let st = unsafe { rgmin_precon_hessian(p, rows, WATER_X.as_ptr(), 9, h.as_mut_ptr()) };
        assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS, "{}", last_error_text());
        h
    };
    let x = Array1::from_iter(WATER_X);

    let mut p = precon_blank(RGMIN_PRECON_LINDH);
    p.numbers = WATER_Z.as_ptr();
    p.natoms = 3;
    let params = LindhParams::default();
    let of = |ghosts: &[Ghost], params: &LindhParams| {
        Lindh::hessian(x.view(), &WATER_Z, ghosts, params).unwrap()
    };
    assert_eq!(hessian(&p, None), of(&[], &params));
    // The stabilizer and the scale are not part of the model.
    p.c_stab = 7.0;
    p.mu = 3.0;
    assert_eq!(hessian(&p, None), of(&[], &params));
    let in_cell = params.clone().with_cell(SLAB);
    assert_eq!(hessian(&p, Some(&SLAB)), of(&[], &in_cell));
    let ghosts = [
        Ghost {
            z: 78,
            position: [0.1, 0.2, -2.1],
        },
        Ghost {
            z: 78,
            position: [2.4, 0.3, -2.0],
        },
    ];
    let ghost_z = ghosts.map(|g| g.z);
    let ghost_pos = ghosts.map(|g| g.position);
    p.ghost_z = ghost_z.as_ptr();
    p.ghost_pos = ghost_pos.as_ptr().cast();
    p.nghost = 2;
    assert_eq!(hessian(&p, Some(&SLAB)), of(&ghosts, &in_cell));
    p.cell = [6.0, 0.0, 0.0];
    let boxed = params.with_lengths([6.0, 0.0, 0.0]);
    let whole = hessian(&p, None);
    assert_eq!(whole, of(&ghosts, &boxed));
    p.dihedrals = 0;
    let plain = hessian(&p, None);
    assert_eq!(plain, of(&ghosts, &boxed.with_dihedrals(false)));
    assert_ne!(plain, whole);

    let mut p = precon_blank(RGMIN_PRECON_FF);
    let bonds = [(0u32, 1u32, 5.0), (0, 2, 4.0)].map(|(i, j, k)| rgmin_bond_t { i, j, k });
    let angles = [rgmin_angle_t {
        i: 1,
        vertex: 0,
        k: 2,
        k_theta: 1.5,
    }];
    p.bonds = bonds.as_ptr();
    p.nbonds = 2;
    p.angles = angles.as_ptr();
    p.nangles = 1;
    let bonds = [(0, 1, 5.0), (0, 2, 4.0)].map(|(i, j, k)| BondTerm { i, j, k });
    let angles = [AngleTerm {
        i: 1,
        vertex: 0,
        k: 2,
        k_theta: 1.5,
    }];
    let terms = FfTerms {
        bonds: &bonds,
        angles: &angles,
        ..FfTerms::default()
    };
    for lattice in [None, Some(&SLAB)] {
        let params = lattice.map_or_else(FfParams::default, |rows| {
            FfParams::default().with_cell(*rows)
        });
        let expect = Ff::hessian(x.view(), terms, &params).unwrap();
        assert_eq!(hessian(&p, lattice), expect);
    }
}

#[test]
fn c_abi_model_hessian_refuses_what_has_no_matrix() {
    use rgmin::ffi::{
        RGMIN_PRECON_AUTO, RGMIN_PRECON_EXP, RGMIN_PRECON_LINDH, RGMIN_PRECON_NONE,
        rgmin_precon_hessian, rgmin_precon_t,
    };

    let mut p = precon_blank(RGMIN_PRECON_LINDH);
    p.numbers = WATER_Z.as_ptr();
    p.natoms = 3;
    let rows = SLAB.as_ptr().cast::<f64>();
    let mut h = [-1.0; 81];
    let mut refusal = |p: *const rgmin_precon_t, rows: *const f64, x: &[f64], n: usize| {
        let st = unsafe { rgmin_precon_hessian(p, rows, x.as_ptr(), n, h.as_mut_ptr()) };
        assert_eq!(st, rgmin_status_t::RGMIN_INVALID_PARAMETER);
        assert!(h.iter().all(|v| *v == -1.0), "the matrix was written");
        let text = last_error_text();
        let (entry, reason) = text.split_once(": ").expect("entry and reason");
        assert_eq!(entry, "rgmin_precon_hessian");
        reason.to_string()
    };
    let none = std::ptr::null();
    assert_eq!(refusal(std::ptr::null(), none, &WATER_X, 9), "null params");
    for n in [0, 8] {
        let reason = refusal(&p, none, &WATER_X, n);
        assert!(reason.contains("multiple of 3"), "{reason}");
    }
    let reason = refusal(&p, none, &WATER_X, 6);
    assert!(reason.contains("3 * natoms"), "{reason}");
    for kind in [RGMIN_PRECON_NONE, RGMIN_PRECON_AUTO, RGMIN_PRECON_EXP, 99] {
        let mut other = p;
        other.kind = kind;
        let reason = refusal(&other, none, &WATER_X, 9);
        assert!(reason.contains("RGMIN_PRECON_LINDH or RGMIN_PRECON_FF"));
    }
    let mut broken = WATER_X;
    broken[5] = f64::NAN;
    let reason = refusal(&p, none, &broken, 9);
    assert!(reason.contains("not finite"), "{reason}");
    let mut both = p;
    both.cell = [6.0; 3];
    let reason = refusal(&both, rows, &WATER_X, 9);
    assert!(reason.contains("not both"), "{reason}");
    let mut absent = p;
    absent.numbers = std::ptr::null();
    let reason = refusal(&absent, none, &WATER_X, 9);
    assert!(reason.contains("null atomic numbers"), "{reason}");
    for (x, h) in [
        (std::ptr::null(), h.as_mut_ptr()),
        (WATER_X.as_ptr(), std::ptr::null_mut()),
    ] {
        let st = unsafe { rgmin_precon_hessian(&p, none, x, 9, h) };
        assert_eq!(st, rgmin_status_t::RGMIN_INVALID_PARAMETER);
        assert!(last_error_text().contains("null x or hessian"));
    }
}

fn water_session() -> *mut rgmin::ffi::rgmin_solver_t {
    let ctrl = rgmin_control_t {
        maxiter: 1,
        gtol: 1e-12,
        istep: 1.0,
        memory: 4,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 9) }
}

/// Energy scale of the metric after a step from `x`. It is a quotient with the
/// matrix, so it tells two matrices apart.
fn scale_after_a_step(
    mut x: [f64; 9],
    install: &dyn Fn(*mut rgmin::ffi::rgmin_solver_t) -> rgmin_status_t,
) -> f64 {
    let session = water_session();
    let st = install(session);
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS, "{}", last_error_text());
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let st = unsafe {
        let xt = rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 9);
        let st = rgmin_solver_step(
            session,
            Some(chain_eval),
            Some(chain_grad),
            std::ptr::null_mut(),
            xt,
            &mut out,
        );
        rgmin_tensor_free(xt);
        st
    };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    let scale = unsafe { rgmin::ffi::rgmin_solver_precon_scale(session) };
    unsafe { rgmin_solver_free(session) };
    assert!(scale > 0.0 && scale.is_finite(), "{scale}");
    scale
}

#[test]
fn c_abi_the_exponential_metric_measures_the_nearest_images() {
    use rgmin::ffi::{
        RGMIN_PRECON_EXP, rgmin_exp_default, rgmin_precon_t, rgmin_solver_set_precon,
        rgmin_solver_set_precon_lattice,
    };

    let (first, second) = ([0usize, 0, 1], [1usize, 2, 2]);
    let mut p = precon_blank(RGMIN_PRECON_EXP);
    p.nbr_i = first.as_ptr();
    p.nbr_j = second.as_ptr();
    p.npairs = 3;
    let distances = [(0, 1), (0, 2), (1, 2)].map(|(i, j)| {
        let square = |k: usize| (WATER_X[3 * i + k] - WATER_X[3 * j + k]).powi(2);
        (0..3).map(square).sum::<f64>().sqrt()
    });
    let mut measured = p;
    measured.nbr_r = distances.as_ptr();
    let alike = |a: f64, b: f64| (a - b).abs() < 1e-12 * b;
    let null = std::ptr::null();
    let square = [[3.0, 0.0, 0.0], [0.0, 3.1, 0.0], [0.0; 3]];
    for rows in [SLAB, square] {
        // The last atom is an image away from the two others.
        let mut x = WATER_X;
        for k in 0..3 {
            x[6 + k] += rows[0][k] - rows[1][k];
        }
        let within = |p: &rgmin_precon_t, rows: *const f64| {
            scale_after_a_step(x, &|s| unsafe {
                rgmin_solver_set_precon_lattice(s, p, rows)
            })
        };
        let lattice = rows.as_ptr().cast::<f64>();
        let scale = within(&p, lattice);
        assert!(alike(scale, within(&measured, lattice)), "{scale}");
        assert!(!alike(scale, within(&p, null)), "{scale}");
        if rows != square {
            continue;
        }
        let mut boxed = p;
        boxed.cell = [3.0, 3.1, 0.0];
        let by_lengths = |s| unsafe { rgmin_solver_set_precon(s, &boxed) };
        assert_eq!(scale_after_a_step(x, &by_lengths), scale);
        let mut params = rgmin_exp_default();
        (params.length_x, params.length_y) = (3.0, 3.1);
        let (i, j) = (first.map(|i| i as u32), second.map(|j| j as u32));
        let list = |s| unsafe {
            let (i, j) = (i.as_ptr(), j.as_ptr());
            rgmin_solver_set_exp(s, &params, i, j, null, 3, std::ptr::null(), null, 0)
        };
        assert_eq!(scale_after_a_step(x, &list), scale);
    }
}

#[test]
fn c_abi_a_session_takes_the_vectors_of_its_cell() {
    use rgmin::ffi::{
        RGMIN_PRECON_LINDH, rgmin_solver_set_precon, rgmin_solver_set_precon_lattice,
    };

    let mut p = precon_blank(RGMIN_PRECON_LINDH);
    p.numbers = WATER_Z.as_ptr();
    p.natoms = 3;
    let scale = |install: &dyn Fn(*mut rgmin::ffi::rgmin_solver_t) -> rgmin_status_t| {
        scale_after_a_step(WATER_X, install)
    };
    let mut by_lengths = p;
    by_lengths.cell = [2.5, 2.7, 0.0];
    let square = [2.5, 0.0, 0.0, 0.0, 2.7, 0.0, 0.0, 0.0, 0.0];
    let open = scale(&|s| unsafe { rgmin_solver_set_precon(s, &p) });
    let boxed = scale(&|s| unsafe { rgmin_solver_set_precon(s, &by_lengths) });
    let none = std::ptr::null();
    let through = scale(&|s| unsafe { rgmin_solver_set_precon_lattice(s, &by_lengths, none) });
    let vectors = scale(&|s| unsafe { rgmin_solver_set_precon_lattice(s, &p, square.as_ptr()) });
    assert_ne!(open, boxed);
    assert_eq!(boxed, through);
    assert_eq!(boxed, vectors);

    let session = water_session();
    let st = unsafe { rgmin_solver_set_precon_lattice(session, &by_lengths, square.as_ptr()) };
    assert_eq!(st, rgmin_status_t::RGMIN_INVALID_PARAMETER);
    let text = last_error_text();
    assert!(
        text.starts_with("rgmin_solver_set_precon_lattice: "),
        "{text}"
    );
    unsafe { rgmin_solver_free(session) };
    let nobody = std::ptr::null_mut();
    let st = unsafe { rgmin_solver_set_precon_lattice(nobody, &p, none) };
    assert_eq!(st, rgmin_status_t::RGMIN_INVALID_PARAMETER);
}

#[test]
fn precon_struct_offsets_match_the_header() {
    use rgmin::ffi::{rgmin_angle_t, rgmin_bond_t, rgmin_precon_t};
    assert_eq!(std::mem::size_of::<rgmin_bond_t>(), 16);
    assert_eq!(std::mem::offset_of!(rgmin_bond_t, i), 0);
    assert_eq!(std::mem::offset_of!(rgmin_bond_t, j), 4);
    assert_eq!(std::mem::offset_of!(rgmin_bond_t, k), 8);
    assert_eq!(std::mem::size_of::<rgmin_angle_t>(), 24);
    assert_eq!(std::mem::offset_of!(rgmin_angle_t, i), 0);
    assert_eq!(std::mem::offset_of!(rgmin_angle_t, vertex), 4);
    assert_eq!(std::mem::offset_of!(rgmin_angle_t, k), 8);
    assert_eq!(std::mem::offset_of!(rgmin_angle_t, k_theta), 16);
    assert_eq!(std::mem::size_of::<rgmin_precon_t>(), 200);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, struct_size), 0);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, kind), 4);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, c_stab), 8);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, mu), 16);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, r_cut), 24);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, cell), 32);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, numbers), 56);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, natoms), 64);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, ghost_z), 72);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, ghost_pos), 80);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, nghost), 88);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, nbr_i), 96);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, nbr_j), 104);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, nbr_r), 112);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, npairs), 120);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, anchor_i), 128);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, anchor_r), 136);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, nanchor), 144);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, exp_a), 152);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, bonds), 160);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, nbonds), 168);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, angles), 176);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, nangles), 184);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, dihedrals), 192);
    assert_eq!(std::mem::offset_of!(rgmin_precon_t, geometry_kind), 196);
}

#[test]
fn c_abi_quickmin_variants_relax_the_bowl() {
    use rgmin::ffi::rgmin_quickmin_variant_t::*;
    let ctrl = rgmin_control_t {
        maxiter: 1,
        gtol: 0.0,
        istep: 0.2,
        memory: 0,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    for variant in [
        RGMIN_QUICKMIN_RGMIN,
        RGMIN_QUICKMIN_EON,
        RGMIN_QUICKMIN_PER_ATOM,
    ] {
        let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_QUICKMIN, &ctrl, 2) };
        assert!(!session.is_null());
        unsafe { rgmin_solver_set_quickmin_variant(session, variant) };
        let mut x = [1.0_f64, -0.5];
        let mut out = rgmin_report_t {
            value: 0.0,
            steps: 0,
            grad_norm: 0.0,
            stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
            converged: 0,
        };
        for _ in 0..2000 {
            let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
            let st = unsafe {
                rgmin_solver_step(
                    session,
                    Some(bowl_eval),
                    Some(bowl_grad),
                    std::ptr::null_mut(),
                    xt,
                    &mut out,
                )
            };
            unsafe { rgmin_tensor_free(xt) };
            assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
            if out.grad_norm < 1e-8 {
                break;
            }
        }
        unsafe { rgmin_solver_free(session) };
        assert!(out.grad_norm < 1e-8, "{variant:?}: gnorm {}", out.grad_norm);
    }
    // A null session and a session of another method are no-ops.
    unsafe { rgmin_solver_set_quickmin_variant(std::ptr::null_mut(), RGMIN_QUICKMIN_EON) };
    let lbfgs = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 2) };
    unsafe {
        rgmin_solver_set_quickmin_variant(lbfgs, RGMIN_QUICKMIN_PER_ATOM);
        rgmin_solver_free(lbfgs);
    }
}

#[test]
fn c_abi_rigid_project_drops_a_translation_and_reports_rank() {
    use rgmin::ffi::{
        rgmin_rigid_align, rgmin_rigid_project, rgmin_rigid_workspace_free,
        rgmin_rigid_workspace_new, rgmin_rigid_workspace_rank,
    };
    let pos = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.2, 1.1, 0.3];
    let mut v = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let ws = unsafe { rgmin_rigid_workspace_new() };
    assert!(!ws.is_null());
    let st = unsafe {
        rgmin_rigid_project(
            ws,
            v.as_mut_ptr(),
            v.len(),
            pos.as_ptr(),
            std::ptr::null(),
            0,
            1,
            0,
            0,
            0,
            0,
            0,
            std::ptr::null(),
            0,
            0,
            0,
            0,
            0,
            0,
        )
    };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert_eq!(unsafe { rgmin_rigid_workspace_rank(ws) }, 6);
    assert!(v.iter().map(|x| x * x).sum::<f64>().sqrt() < 1e-8);
    let mut mobile = pos;
    for i in 0..3 {
        mobile[3 * i] += 0.4;
        mobile[3 * i + 2] += 0.5;
    }
    let mut rmsd = -1.0;
    let st = unsafe {
        rgmin_rigid_align(
            mobile.as_mut_ptr(),
            pos.as_ptr(),
            pos.len(),
            std::ptr::null(),
            0,
            1,
            1,
            0,
            &mut rmsd,
        )
    };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert!(rmsd < 1e-8, "rmsd {rmsd}");
    assert!((mobile[3] - mobile[0] - 1.0).abs() < 1e-12, "slab rotated");
    unsafe { rgmin_rigid_workspace_free(ws) };
}

unsafe extern "C" fn ncg_bowl_eval(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    let mut f = 0.0;
    for i in 0..n {
        let v = unsafe { *p.add(i) };
        f += 0.5 * v * v;
    }
    unsafe { *value_out = f };
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn ncg_bowl_grad(
    user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let count = unsafe { &*(user as *const BowlCount) };
    count.grads.fetch_add(1, Ordering::Relaxed);
    let (p, n) = unsafe { cpu_f64(x) };
    let (gp, gn) = unsafe { cpu_f64(g) };
    assert_eq!(n, gn);
    for i in 0..n {
        unsafe { *(gp as *mut f64).add(i) = *p.add(i) };
    }
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn ncg_bowl_hvp(
    user: *mut c_void,
    _x: *const DLManagedTensorVersioned,
    v: *const DLManagedTensorVersioned,
    hv: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let count = unsafe { &*(user as *const BowlCount) };
    count.hvps.fetch_add(1, Ordering::Relaxed);
    let (vp, n) = unsafe { cpu_f64(v) };
    let (hp, hn) = unsafe { cpu_f64(hv) };
    assert_eq!(n, hn);
    for i in 0..n {
        unsafe { *(hp as *mut f64).add(i) = *vp.add(i) };
    }
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn diag_lam_hvp(
    user: *mut c_void,
    _x: *const DLManagedTensorVersioned,
    v: *const DLManagedTensorVersioned,
    hv_out: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let lam = user.cast::<f64>();
    let (vp, n) = unsafe { cpu_f64(v) };
    let (hp, hn) = unsafe { cpu_f64(hv_out.cast()) };
    assert_eq!(n, hn);
    let hp = hp as *mut f64;
    unsafe {
        for i in 0..n {
            *hp.add(i) = *lam.add(i) * *vp.add(i);
        }
    }
    rgmin_status_t::RGMIN_SUCCESS
}

#[test]
fn lowest_eigenpairs_recovers_a_diagonal_and_rejects_bad_blocks() {
    use dlpk::sys::{DLDataType, DLDataTypeCode, DLDevice, DLPackVersion, DLTensor};
    let lam = [-4.0_f64, -1.0, 2.0, 5.0];
    let n = lam.len();
    let k = 2usize;
    let mut x = [0.0_f64; 4];
    let mut seed = [0.0_f64; 8];
    seed[0] = 1.0;
    seed[3] = 1.0;
    seed[1] = 0.2;
    seed[4] = 0.2;
    let mut modes = [0.0_f64; 8];
    let mut values = [0.0_f64; 2];
    let mut pairs = [
        rgmin_eigenpair_t {
            value: 0.0,
            actions: 0,
        },
        rgmin_eigenpair_t {
            value: 0.0,
            actions: 0,
        },
    ];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), n) };
    let st = unsafe { rgmin_tensor_borrow_cpu_f64(seed.as_mut_ptr(), n * k) };
    let mt = unsafe { rgmin_tensor_borrow_cpu_f64(modes.as_mut_ptr(), n * k) };
    let vt = unsafe { rgmin_tensor_borrow_cpu_f64(values.as_mut_ptr(), k) };
    let params = rgmin_eigen_params_t {
        kind: rgmin_eigen_kind_t::RGMIN_EIGEN_LOBPCG as i32,
        nev: k as u32,
        krylov: 0,
        max_iter: 30,
        tol: 1e-10,
    };
    let options = rgmin_eigen_options_t {
        degree: 0,
        extra: 0,
    };
    let status = unsafe {
        rgmin_lowest_eigenpairs(
            Some(diag_lam_hvp),
            lam.as_ptr().cast_mut().cast(),
            xt,
            st,
            mt,
            vt,
            &params,
            &options,
            pairs.as_mut_ptr(),
            k,
        )
    };
    unsafe {
        rgmin_tensor_free(xt);
        rgmin_tensor_free(st);
        rgmin_tensor_free(mt);
        rgmin_tensor_free(vt);
    }
    assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS);
    assert!((values[0] + 4.0).abs() < 1e-6, "values {values:?}");
    assert!((values[1] + 1.0).abs() < 1e-6, "values {values:?}");
    assert!((pairs[0].value - values[0]).abs() < 1e-12);
    assert_eq!(pairs[0].actions, pairs[1].actions);
    assert!(pairs[0].actions > 0);
    assert!(modes[0].abs() > 0.9, "lowest mode {modes:?}");

    let mut shape = [n as i64, k as i64];
    let mut strides = [k as i64, 1];
    let mut rank2_seed = seed;
    let mut rank2_modes = [0.0_f64; 8];
    let rank2 = DLManagedTensorVersioned {
        version: DLPackVersion { major: 1, minor: 0 },
        manager_ctx: std::ptr::null_mut(),
        deleter: None,
        flags: 0,
        dl_tensor: DLTensor {
            data: rank2_seed.as_mut_ptr().cast(),
            device: DLDevice {
                device_type: DLDeviceType::kDLCPU,
                device_id: 0,
            },
            ndim: 2,
            dtype: DLDataType {
                code: DLDataTypeCode::kDLFloat,
                bits: 64,
                lanes: 1,
            },
            shape: shape.as_mut_ptr(),
            strides: strides.as_mut_ptr(),
            byte_offset: 0,
        },
    };
    let mut mode_tensor = DLManagedTensorVersioned {
        dl_tensor: DLTensor {
            data: rank2_modes.as_mut_ptr().cast(),
            ..rank2.dl_tensor
        },
        ..rank2
    };
    mode_tensor.dl_tensor.shape = shape.as_mut_ptr();
    mode_tensor.dl_tensor.strides = strides.as_mut_ptr();
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), n) };
    let vt = unsafe { rgmin_tensor_borrow_cpu_f64(values.as_mut_ptr(), k) };
    let status = unsafe {
        rgmin_lowest_eigenpairs(
            Some(diag_lam_hvp),
            lam.as_ptr().cast_mut().cast(),
            xt,
            &rank2,
            &mut mode_tensor,
            vt,
            std::ptr::null(),
            std::ptr::null(),
            pairs.as_mut_ptr(),
            k,
        )
    };
    unsafe {
        rgmin_tensor_free(xt);
        rgmin_tensor_free(vt);
    }
    assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS);
    assert!((values[0] + 4.0).abs() < 1e-6 && (values[1] + 1.0).abs() < 1e-6);

    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), n) };
    let st = unsafe { rgmin_tensor_borrow_cpu_f64(seed.as_mut_ptr(), n * k) };
    let mt = unsafe { rgmin_tensor_borrow_cpu_f64(modes.as_mut_ptr(), n * k) };
    let vt = unsafe { rgmin_tensor_borrow_cpu_f64(values.as_mut_ptr(), k) };
    let status = unsafe {
        rgmin_lowest_eigenpairs(
            Some(diag_lam_hvp),
            lam.as_ptr().cast_mut().cast(),
            xt,
            st,
            mt,
            vt,
            std::ptr::null(),
            std::ptr::null(),
            pairs.as_mut_ptr(),
            0,
        )
    };
    assert_eq!(status, rgmin_status_t::RGMIN_INVALID_PARAMETER);
    let status = unsafe {
        rgmin_lowest_eigenpairs(
            Some(diag_lam_hvp),
            lam.as_ptr().cast_mut().cast(),
            xt,
            st,
            mt,
            vt,
            std::ptr::null(),
            std::ptr::null(),
            pairs.as_mut_ptr(),
            5,
        )
    };
    assert_eq!(status, rgmin_status_t::RGMIN_INVALID_PARAMETER);
    seed[0] = f64::NAN;
    let status = unsafe {
        rgmin_lowest_eigenpairs(
            Some(diag_lam_hvp),
            lam.as_ptr().cast_mut().cast(),
            xt,
            st,
            mt,
            vt,
            std::ptr::null(),
            std::ptr::null(),
            pairs.as_mut_ptr(),
            k,
        )
    };
    assert_eq!(status, rgmin_status_t::RGMIN_INVALID_PARAMETER);
    let mut bad = params;
    bad.kind = rgmin_eigen_kind_t::RGMIN_EIGEN_ELPA as i32;
    // `st` borrows `seed`: a finite seed leaves the kind as the only refusal.
    unsafe { seed.as_mut_ptr().write(1.0) };
    let status = unsafe {
        rgmin_lowest_eigenpairs(
            Some(diag_lam_hvp),
            lam.as_ptr().cast_mut().cast(),
            xt,
            st,
            mt,
            vt,
            &bad,
            std::ptr::null(),
            pairs.as_mut_ptr(),
            k,
        )
    };
    unsafe {
        rgmin_tensor_free(xt);
        rgmin_tensor_free(st);
        rgmin_tensor_free(mt);
        rgmin_tensor_free(vt);
    }
    assert_eq!(status, rgmin_status_t::RGMIN_UNAVAILABLE);
}

unsafe extern "C" fn spread_hvp(
    user: *mut c_void,
    _x: *const DLManagedTensorVersioned,
    v: *const DLManagedTensorVersioned,
    hv_out: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let packed = unsafe { &*user.cast::<(*const f64, *const f64, usize)>() };
    let (vp, n) = unsafe { cpu_f64(v) };
    let (hp, hn) = unsafe { cpu_f64(hv_out.cast()) };
    assert_eq!(n, hn);
    assert_eq!(n, packed.2);
    let hp = hp as *mut f64;
    let mut coeff = 0.0;
    unsafe {
        for i in 0..n {
            coeff += *packed.1.add(i) * *vp.add(i);
        }
        for i in 0..n {
            *hp.add(i) = *packed.0.add(i) * *vp.add(i) + coeff * *packed.1.add(i);
        }
    }
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn jacobi_block(
    user: *mut c_void,
    block: *const DLManagedTensorVersioned,
    out: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let scale = user.cast::<f64>();
    let src = unsafe { &*block };
    let dst = unsafe { &mut *out };
    assert_eq!(src.dl_tensor.ndim, 2);
    let n = unsafe { *src.dl_tensor.shape } as usize;
    let m = unsafe { *src.dl_tensor.shape.add(1) } as usize;
    let in_row = unsafe { *src.dl_tensor.strides } as isize;
    let in_col = unsafe { *src.dl_tensor.strides.add(1) } as isize;
    let out_row = unsafe { *dst.dl_tensor.strides } as isize;
    let out_col = unsafe { *dst.dl_tensor.strides.add(1) } as isize;
    let inn = src.dl_tensor.data.cast::<f64>();
    let written = dst.dl_tensor.data.cast::<f64>();
    unsafe {
        for i in 0..n {
            for j in 0..m {
                let value = *inn.offset(i as isize * in_row + j as isize * in_col);
                *written.offset(i as isize * out_row + j as isize * out_col) =
                    value * *scale.add(i);
            }
        }
    }
    rgmin_status_t::RGMIN_SUCCESS
}

#[test]
fn lowest_eigenpairs_ex_reports_residuals_and_null_matches_bits() {
    let lam = [-4.0_f64, -1.0, 2.0, 5.0];
    let n = lam.len();
    let k = 2usize;
    let mut x = [0.0_f64; 4];
    let mut seed = [0.0_f64; 8];
    seed[0] = 1.0;
    seed[3] = 1.0;
    seed[1] = 0.2;
    seed[4] = 0.2;
    let mut modes = [0.0_f64; 8];
    let mut values = [0.0_f64; 2];
    let mut pairs = [rgmin_eigenpair_t {
        value: 0.0,
        actions: 0,
    }; 2];
    let mut modes_ex = [0.0_f64; 8];
    let mut values_ex = [0.0_f64; 2];
    let mut extended = [rgmin_eigenpair_ex_t {
        value: 0.0,
        actions: 0,
        residual: 0.0,
        converged: 0,
    }; 2];
    let params = rgmin_eigen_params_t {
        kind: rgmin_eigen_kind_t::RGMIN_EIGEN_LOBPCG as i32,
        nev: k as u32,
        krylov: 0,
        max_iter: 30,
        tol: 1e-10,
    };
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), n) };
    let st = unsafe { rgmin_tensor_borrow_cpu_f64(seed.as_mut_ptr(), n * k) };
    let mt = unsafe { rgmin_tensor_borrow_cpu_f64(modes.as_mut_ptr(), n * k) };
    let vt = unsafe { rgmin_tensor_borrow_cpu_f64(values.as_mut_ptr(), k) };
    let status = unsafe {
        rgmin_lowest_eigenpairs(
            Some(diag_lam_hvp),
            lam.as_ptr().cast_mut().cast(),
            xt,
            st,
            mt,
            vt,
            &params,
            std::ptr::null(),
            pairs.as_mut_ptr(),
            k,
        )
    };
    unsafe {
        rgmin_tensor_free(xt);
        rgmin_tensor_free(st);
        rgmin_tensor_free(mt);
        rgmin_tensor_free(vt);
    }
    assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS);
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), n) };
    let st = unsafe { rgmin_tensor_borrow_cpu_f64(seed.as_mut_ptr(), n * k) };
    let mt = unsafe { rgmin_tensor_borrow_cpu_f64(modes_ex.as_mut_ptr(), n * k) };
    let vt = unsafe { rgmin_tensor_borrow_cpu_f64(values_ex.as_mut_ptr(), k) };
    let status = unsafe {
        rgmin_lowest_eigenpairs_ex(
            Some(diag_lam_hvp),
            lam.as_ptr().cast_mut().cast(),
            None,
            std::ptr::null_mut(),
            xt,
            st,
            mt,
            vt,
            &params,
            std::ptr::null(),
            extended.as_mut_ptr(),
            k,
        )
    };
    unsafe {
        rgmin_tensor_free(xt);
        rgmin_tensor_free(st);
        rgmin_tensor_free(mt);
        rgmin_tensor_free(vt);
    }
    assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS);
    for j in 0..k {
        assert_eq!(values[j].to_bits(), values_ex[j].to_bits());
        assert_eq!(pairs[j].value.to_bits(), extended[j].value.to_bits());
        assert_eq!(pairs[j].actions, extended[j].actions);
        assert_eq!(extended[j].converged, 1);
        assert!(extended[j].residual < 1e-8);
    }
    for (left, right) in modes.iter().zip(modes_ex.iter()) {
        assert_eq!(left.to_bits(), right.to_bits());
    }

    let n = 10usize;
    let k = 2usize;
    let diag: Vec<f64> = (0..n).map(|i| 4.0_f64.powi(i as i32)).collect();
    let u = vec![0.25_f64; n];
    let scale: Vec<f64> = (0..n).map(|i| 1.0 / (diag[i] + u[i] * u[i])).collect();
    let packed = (diag.as_ptr(), u.as_ptr(), n);
    let mut seed = vec![0.0_f64; n * k];
    for i in 0..n {
        seed[i * k] = ((i * 3 + 1) as f64) * 0.17;
        seed[i * k + 1] = ((i * 5 + 2) as f64) * -0.11;
    }
    let mut x = vec![0.0_f64; n];
    let params = rgmin_eigen_params_t {
        kind: rgmin_eigen_kind_t::RGMIN_EIGEN_LOBPCG as i32,
        nev: k as u32,
        krylov: 0,
        max_iter: 40,
        tol: 1e-8,
    };
    let mut solve = |precond: Option<rgmin_precond_fn>, user: *mut c_void| {
        let mut modes = vec![0.0_f64; n * k];
        let mut values = vec![0.0_f64; k];
        let mut pairs = [rgmin_eigenpair_ex_t {
            value: 0.0,
            actions: 0,
            residual: 1.0,
            converged: 0,
        }; 2];
        let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), n) };
        let st = unsafe { rgmin_tensor_borrow_cpu_f64(seed.as_mut_ptr(), n * k) };
        let mt = unsafe { rgmin_tensor_borrow_cpu_f64(modes.as_mut_ptr(), n * k) };
        let vt = unsafe { rgmin_tensor_borrow_cpu_f64(values.as_mut_ptr(), k) };
        let status = unsafe {
            rgmin_lowest_eigenpairs_ex(
                Some(spread_hvp),
                (&packed as *const (*const f64, *const f64, usize))
                    .cast_mut()
                    .cast(),
                precond,
                user,
                xt,
                st,
                mt,
                vt,
                &params,
                std::ptr::null(),
                pairs.as_mut_ptr(),
                k,
            )
        };
        unsafe {
            rgmin_tensor_free(xt);
            rgmin_tensor_free(st);
            rgmin_tensor_free(mt);
            rgmin_tensor_free(vt);
        }
        assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS);
        pairs
    };
    let plain = solve(None, std::ptr::null_mut());
    let fast = solve(Some(jacobi_block), scale.as_ptr().cast_mut().cast());
    assert_eq!(fast[0].converged, 1, "residual {}", fast[0].residual);
    assert_eq!(fast[1].converged, 1, "residual {}", fast[1].residual);
    assert!(
        fast[0].actions < plain[0].actions,
        "preconditioned {} products, identity {} (converged {})",
        fast[0].actions,
        plain[0].actions,
        plain[0].converged
    );
}

mod manifold_handles {
    use std::ffi::CStr;

    use rgmin::ffi::{
        rgmin_last_error, rgmin_manifold_egrad_to_rgrad, rgmin_manifold_exp, rgmin_manifold_free,
        rgmin_manifold_gradient_step, rgmin_manifold_handle, rgmin_manifold_inner,
        rgmin_manifold_len, rgmin_manifold_log, rgmin_manifold_product, rgmin_manifold_project,
        rgmin_manifold_retract, rgmin_manifold_spd, rgmin_manifold_stiefel,
        rgmin_manifold_transport, rgmin_spd_metric_t, rgmin_status_t, rgmin_stiefel_retraction_t,
    };
    use rgmin::{RiemannianManifold, SpdMetric, StiefelRetraction};

    const QR: i32 = rgmin_stiefel_retraction_t::RGMIN_STIEFEL_QR as i32;
    const POLAR: i32 = rgmin_stiefel_retraction_t::RGMIN_STIEFEL_POLAR as i32;
    const AI: i32 = rgmin_spd_metric_t::RGMIN_SPD_AFFINE_INVARIANT as i32;
    const LE: i32 = rgmin_spd_metric_t::RGMIN_SPD_LOG_EUCLIDEAN as i32;

    fn wave(len: usize, phase: f64) -> Vec<f64> {
        (0..len).map(|i| (1.3 * i as f64 + phase).sin()).collect()
    }

    /// A point of `m`: the retraction of a fixed matrix at itself with a
    /// zero step for Stiefel, `A A^T + I` for SPD.
    fn point(m: &RiemannianManifold, phase: f64) -> Vec<f64> {
        let mut x = Vec::new();
        for f in m.factors() {
            let (rows, cols) = f.shape();
            let a = wave(rows * cols, phase + x.len() as f64);
            match f {
                rgmin::ManifoldFactor::Stiefel { n, p, .. } => {
                    let st = RiemannianManifold::stiefel(*n, *p, StiefelRetraction::Qr).unwrap();
                    let mut q = vec![0.0; a.len()];
                    st.retract(&a, &vec![0.0; a.len()], &mut q).unwrap();
                    x.extend(q);
                }
                rgmin::ManifoldFactor::Spd { p, .. } => {
                    for j in 0..*p {
                        for i in 0..*p {
                            let s: f64 = (0..*p).map(|k| a[i + p * k] * a[j + p * k]).sum();
                            x.push(s + if i == j { 1.0 } else { 0.0 });
                        }
                    }
                }
                rgmin::ManifoldFactor::RigidQuotient { .. } => x.extend(a),
                _ => unreachable!("unknown manifold factor"),
            }
        }
        x
    }

    fn last_error() -> String {
        unsafe { CStr::from_ptr(rgmin_last_error()) }
            .to_string_lossy()
            .into_owned()
    }

    struct Handle(*mut rgmin_manifold_handle);

    impl Drop for Handle {
        fn drop(&mut self) {
            unsafe { rgmin_manifold_free(self.0) };
        }
    }

    fn check_matches_rust(c: &Handle, rust: &RiemannianManifold) {
        let len = rust.packed_len();
        assert_eq!(unsafe { rgmin_manifold_len(c.0) }, len);
        let x = point(rust, 0.1);
        let y = point(rust, 0.7);
        let g = wave(len, 2.0);
        let mut v = vec![0.0; len];
        rust.project(&x, &wave(len, 3.0), &mut v).unwrap();
        let (mut want, mut got) = (vec![0.0; len], vec![0.0; len]);
        let ok = rgmin_status_t::RGMIN_SUCCESS;

        rust.project(&x, &g, &mut want).unwrap();
        let st =
            unsafe { rgmin_manifold_project(c.0, x.as_ptr(), g.as_ptr(), got.as_mut_ptr(), len) };
        assert_eq!((st, &got), (ok, &want), "project");

        rust.egrad_to_rgrad(&x, &g, &mut want).unwrap();
        let st = unsafe {
            rgmin_manifold_egrad_to_rgrad(c.0, x.as_ptr(), g.as_ptr(), got.as_mut_ptr(), len)
        };
        assert_eq!((st, &got), (ok, &want), "egrad_to_rgrad");

        rust.retract(&x, &v, &mut want).unwrap();
        let st =
            unsafe { rgmin_manifold_retract(c.0, x.as_ptr(), v.as_ptr(), got.as_mut_ptr(), len) };
        assert_eq!((st, &got), (ok, &want), "retract");
        let mut aliased = x.clone();
        let st = unsafe {
            rgmin_manifold_retract(c.0, aliased.as_ptr(), v.as_ptr(), aliased.as_mut_ptr(), len)
        };
        assert_eq!((st, &aliased), (ok, &want), "retract into x");

        rust.exp(&x, &v, &mut want).unwrap();
        let st = unsafe { rgmin_manifold_exp(c.0, x.as_ptr(), v.as_ptr(), got.as_mut_ptr(), len) };
        assert_eq!((st, &got), (ok, &want), "exp");

        rust.transport(&x, &y, &v, &mut want).unwrap();
        let st = unsafe {
            rgmin_manifold_transport(
                c.0,
                x.as_ptr(),
                y.as_ptr(),
                v.as_ptr(),
                got.as_mut_ptr(),
                len,
            )
        };
        assert_eq!((st, &got), (ok, &want), "transport");

        let mut inner = 0.0;
        let st = unsafe {
            rgmin_manifold_inner(c.0, x.as_ptr(), v.as_ptr(), g.as_ptr(), &mut inner, len)
        };
        assert_eq!((st, inner), (ok, rust.inner(&x, &v, &g).unwrap()), "inner");

        let (mut want_x, mut got_x) = (vec![0.0; len], vec![0.0; len]);
        rust.gradient_step(&x, &g, 0.05, &mut want, &mut want_x)
            .unwrap();
        let st = unsafe {
            rgmin_manifold_gradient_step(
                c.0,
                x.as_ptr(),
                g.as_ptr(),
                0.05,
                got.as_mut_ptr(),
                got_x.as_mut_ptr(),
                len,
            )
        };
        assert_eq!((st, &got, &got_x), (ok, &want, &want_x), "gradient_step");

        let st = unsafe { rgmin_manifold_log(c.0, x.as_ptr(), y.as_ptr(), got.as_mut_ptr(), len) };
        match rust.log(&x, &y, &mut want) {
            Ok(()) => assert_eq!((st, &got), (ok, &want), "log"),
            Err(_) => {
                assert_eq!(st, rgmin_status_t::RGMIN_INVALID_PARAMETER);
                assert!(last_error().contains("Stiefel"), "{}", last_error());
            }
        }
    }

    #[test]
    fn c_abi_manifold_handles_match_the_rust_results() {
        let st_qr = Handle(rgmin_manifold_stiefel(5, 2, QR));
        let st_polar = Handle(rgmin_manifold_stiefel(5, 2, POLAR));
        let ai = Handle(rgmin_manifold_spd(3, AI));
        let le = Handle(rgmin_manifold_spd(3, LE));
        let factors = [st_qr.0 as *const _, ai.0 as *const _, le.0 as *const _];
        let product = Handle(unsafe { rgmin_manifold_product(factors.as_ptr(), 3) });
        assert!(!product.0.is_null(), "{}", last_error());

        let r_qr = RiemannianManifold::stiefel(5, 2, StiefelRetraction::Qr).unwrap();
        let r_polar = RiemannianManifold::stiefel(5, 2, StiefelRetraction::Polar).unwrap();
        let r_ai = RiemannianManifold::spd(3, SpdMetric::AffineInvariant).unwrap();
        let r_le = RiemannianManifold::spd(3, SpdMetric::LogEuclidean).unwrap();
        let r_product =
            RiemannianManifold::product([r_qr.clone(), r_ai.clone(), r_le.clone()]).unwrap();

        check_matches_rust(&st_qr, &r_qr);
        check_matches_rust(&st_polar, &r_polar);
        check_matches_rust(&ai, &r_ai);
        check_matches_rust(&le, &r_le);
        drop((st_qr, ai, le));
        check_matches_rust(&product, &r_product);
        let spd_only = RiemannianManifold::product([r_ai, r_le]).unwrap();
        let (a2, l2) = (
            Handle(rgmin_manifold_spd(3, AI)),
            Handle(rgmin_manifold_spd(3, LE)),
        );
        let pair = [a2.0 as *const _, l2.0 as *const _];
        let spd_product = Handle(unsafe { rgmin_manifold_product(pair.as_ptr(), 2) });
        check_matches_rust(&spd_product, &spd_only);
    }

    #[test]
    fn c_abi_manifold_refuses_bad_arguments_and_leaves_outputs() {
        assert!(rgmin_manifold_stiefel(2, 3, QR).is_null());
        assert!(last_error().contains("p <= n"), "{}", last_error());
        assert!(rgmin_manifold_stiefel(4, 2, 7).is_null());
        assert!(last_error().contains("retraction"), "{}", last_error());
        assert!(rgmin_manifold_spd(0, AI).is_null());
        assert!(rgmin_manifold_spd(2, 9).is_null());
        assert!(last_error().contains("metric"), "{}", last_error());
        assert!(unsafe { rgmin_manifold_product(std::ptr::null(), 0) }.is_null());
        let nulls = [std::ptr::null::<rgmin_manifold_handle>()];
        assert!(unsafe { rgmin_manifold_product(nulls.as_ptr(), 1) }.is_null());
        assert_eq!(unsafe { rgmin_manifold_len(std::ptr::null()) }, 0);
        unsafe { rgmin_manifold_free(std::ptr::null_mut()) };

        let invalid = rgmin_status_t::RGMIN_INVALID_PARAMETER;
        let spd = Handle(rgmin_manifold_spd(2, AI));
        let x = [2.0, 0.0, 0.0, 1.0];
        let v = [0.1, 0.0, 0.0, 0.1];
        let mut out = [7.0; 4];
        let st =
            unsafe { rgmin_manifold_retract(spd.0, x.as_ptr(), v.as_ptr(), out.as_mut_ptr(), 3) };
        assert_eq!(st, invalid);
        assert!(last_error().contains("packed length"), "{}", last_error());
        let st = unsafe {
            rgmin_manifold_retract(spd.0, std::ptr::null(), v.as_ptr(), out.as_mut_ptr(), 4)
        };
        assert_eq!(st, invalid);
        let indefinite = [1.0, 0.0, 0.0, -1.0];
        let st = unsafe {
            rgmin_manifold_retract(spd.0, indefinite.as_ptr(), v.as_ptr(), out.as_mut_ptr(), 4)
        };
        assert_eq!(st, invalid);
        assert!(
            last_error().contains("positive definite"),
            "{}",
            last_error()
        );
        let st = unsafe {
            rgmin_manifold_gradient_step(
                spd.0,
                x.as_ptr(),
                v.as_ptr(),
                f64::NAN,
                out.as_mut_ptr(),
                out.as_mut_ptr(),
                4,
            )
        };
        assert_eq!(st, invalid);
        assert_eq!(out, [7.0; 4], "a refused call wrote its output");
        let mut inner = 3.0;
        let st = unsafe {
            rgmin_manifold_inner(
                spd.0,
                indefinite.as_ptr(),
                v.as_ptr(),
                v.as_ptr(),
                &mut inner,
                4,
            )
        };
        assert_eq!((st, inner), (invalid, 3.0));
    }
}

const CAP_W: [f64; 6] = [1.0, 2.0, 1.0, 2.0, 1.0, 2.0];

unsafe fn cap_in<'a>(t: *const DLManagedTensorVersioned) -> &'a [f64] {
    let (p, n) = unsafe { cpu_f64(t) };
    unsafe { std::slice::from_raw_parts(p, n) }
}

unsafe fn cap_out<'a>(t: *mut DLManagedTensorVersioned) -> &'a mut [f64] {
    let (p, n) = unsafe { cpu_f64(t) };
    unsafe { std::slice::from_raw_parts_mut(p as *mut f64, n) }
}

unsafe extern "C" fn cap_eval(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    let x = unsafe { cap_in(x) };
    let f = x.iter().zip(CAP_W).map(|(xi, w)| 0.5 * w * xi * xi).sum();
    unsafe { *value_out = f };
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn cap_grad(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let x = unsafe { cap_in(x) };
    for ((gi, xi), w) in unsafe { cap_out(g) }.iter_mut().zip(x).zip(CAP_W) {
        *gi = w * xi;
    }
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn cap_hess(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    h: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let n = unsafe { cap_in(x) }.len();
    let h = unsafe { cap_out(h) };
    h.fill(0.0);
    for (i, w) in CAP_W.iter().enumerate().take(n) {
        h[i * n + i] = *w;
    }
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn cap_hvp(
    _user: *mut c_void,
    _x: *const DLManagedTensorVersioned,
    v: *const DLManagedTensorVersioned,
    hv: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let v = unsafe { cap_in(v) };
    for ((out, vi), w) in unsafe { cap_out(hv) }.iter_mut().zip(v).zip(CAP_W) {
        *out = w * vi;
    }
    rgmin_status_t::RGMIN_SUCCESS
}

#[derive(Clone, Copy)]
enum CapOracle {
    Gradient,
    Hessian,
    Product,
}

/// Six steps of `method` on the weighted bowl: each value, or the status
/// that ended the run.
fn cap_session(
    method: rgmin_method_t,
    oracle: CapOracle,
    ctrl_maxmove: f64,
    set_maxmove: Option<f64>,
    set_atom_maxmove: Option<f64>,
) -> String {
    use rgmin::ffi::{
        rgmin_solver_set_atom_maxmove, rgmin_solver_set_maxmove, rgmin_solver_step_hess,
    };
    let ctrl = rgmin_control_t {
        maxiter: 6,
        gtol: 1e-14,
        istep: 1.0,
        memory: 0,
        maxmove: ctrl_maxmove,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let mut x = [3.0, -4.0, 1.5, 2.5, -2.0, 0.5];
    let mut seen = Vec::new();
    unsafe {
        let session = rgmin_solver_create(method, &ctrl, 6);
        assert!(!session.is_null(), "{method:?}");
        if let Some(cap) = set_maxmove {
            rgmin_solver_set_maxmove(session, cap);
        }
        if let Some(cap) = set_atom_maxmove {
            rgmin_solver_set_atom_maxmove(session, cap);
        }
        let mut out = rgmin_report_t {
            value: 0.0,
            steps: 0,
            grad_norm: 0.0,
            stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
            converged: 0,
        };
        for _ in 0..6 {
            let xt = rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 6);
            let (eval, grad, user) = (
                Some(cap_eval as _),
                Some(cap_grad as _),
                std::ptr::null_mut(),
            );
            let st = match oracle {
                CapOracle::Gradient => rgmin_solver_step(session, eval, grad, user, xt, &mut out),
                CapOracle::Hessian => {
                    rgmin_solver_step_hess(session, eval, grad, Some(cap_hess), user, xt, &mut out)
                }
                CapOracle::Product => {
                    rgmin_solver_step_hvp(session, eval, grad, Some(cap_hvp), user, xt, &mut out)
                }
            };
            rgmin_tensor_free(xt);
            if st != rgmin_status_t::RGMIN_SUCCESS {
                seen.push(format!("{st:?}"));
                break;
            }
            seen.push(format!("{:?} {:?}", x, out.value));
        }
        rgmin_solver_free(session);
    }
    seen.join("; ")
}

/// `rgmin_control_t::maxmove` and both setters agree on what is no cap:
/// zero, -0 and NaN keep the defaults; a negative or infinite value
/// turns every cap off, the default per-atom cap included. A
/// non-positive or non-finite per-atom cap is no per-atom cap.
#[test]
fn c_abi_a_non_binding_maxmove_is_no_cap() {
    use rgmin_method_t::*;
    let methods = [
        (RGMIN_STEEPEST, CapOracle::Gradient),
        (RGMIN_FIRE, CapOracle::Gradient),
        (RGMIN_FIRE2, CapOracle::Gradient),
        (RGMIN_QUICKMIN, CapOracle::Gradient),
        (RGMIN_ODE12R, CapOracle::Gradient),
        (RGMIN_LBFGS, CapOracle::Gradient),
        (RGMIN_BFGS, CapOracle::Gradient),
        (RGMIN_POLAK_RIBIERE_PLUS, CapOracle::Gradient),
        (RGMIN_BB, CapOracle::Gradient),
        (RGMIN_SR1, CapOracle::Gradient),
        (RGMIN_NEWTON, CapOracle::Hessian),
        (RGMIN_RFO, CapOracle::Hessian),
        (RGMIN_DOGLEG, CapOracle::Hessian),
        (RGMIN_NEWTON_CG, CapOracle::Product),
        (RGMIN_NEWTON_PCG, CapOracle::Product),
    ];
    for (method, oracle) in methods {
        let keep = cap_session(method, oracle, 0.0, None, None);
        let off = cap_session(method, oracle, -1.0, None, None);
        assert!(!keep.contains("RGMIN_"), "{method:?} defaults: {keep}");
        assert!(!off.contains("RGMIN_"), "{method:?} caps off: {off}");
        for cap in [-0.0, f64::NAN] {
            assert_eq!(
                cap_session(method, oracle, cap, None, None),
                keep,
                "{method:?} ctrl {cap}"
            );
            assert_eq!(
                cap_session(method, oracle, 0.0, Some(cap), None),
                keep,
                "{method:?} set_maxmove({cap})"
            );
        }
        for cap in [-1.0, f64::NEG_INFINITY, f64::INFINITY] {
            assert_eq!(
                cap_session(method, oracle, cap, None, None),
                off,
                "{method:?} ctrl {cap}"
            );
            assert_eq!(
                cap_session(method, oracle, 0.0, Some(cap), None),
                off,
                "{method:?} set_maxmove({cap})"
            );
        }
        let no_atom = cap_session(method, oracle, 0.0, None, Some(0.0));
        for cap in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                cap_session(method, oracle, 0.0, None, Some(cap)),
                no_atom,
                "{method:?} set_atom_maxmove({cap})"
            );
        }
    }
    let one_shot = |method, maxmove: f64| {
        let ctrl = rgmin_control_t {
            maxiter: 6,
            gtol: 1e-14,
            istep: 1.0,
            memory: 0,
            maxmove,
            noise_eps: 0.0,
            noise_c: 0.0,
            require_convergence: 0,
            noise_eps_f: 0.0,
            observer: None,
            observer_user: std::ptr::null_mut(),
        };
        let mut x = [3.0, -4.0, 1.5, 2.5, -2.0, 0.5];
        let mut out = rgmin_report_t {
            value: 0.0,
            steps: 0,
            grad_norm: 0.0,
            stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
            converged: 0,
        };
        let st = unsafe {
            let xt = rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 6);
            let st = rgmin_minimize(
                Some(cap_eval),
                Some(cap_grad),
                std::ptr::null_mut(),
                xt,
                &ctrl,
                method,
                &mut out,
            );
            rgmin_tensor_free(xt);
            st
        };
        format!("{st:?} {x:?} {:?} {}", out.value, out.steps)
    };
    for method in [
        RGMIN_STEEPEST,
        RGMIN_FIRE,
        RGMIN_FIRE2,
        RGMIN_QUICKMIN,
        RGMIN_LBFGS,
        RGMIN_BB,
    ] {
        let keep = one_shot(method, 0.0);
        let off = one_shot(method, -1.0);
        assert!(keep.starts_with("RGMIN_SUCCESS"), "{method:?}: {keep}");
        assert!(off.starts_with("RGMIN_SUCCESS"), "{method:?}: {off}");
        for cap in [-0.0, f64::NAN] {
            assert_eq!(one_shot(method, cap), keep, "{method:?} one-shot {cap}");
        }
        for cap in [f64::NEG_INFINITY, f64::INFINITY] {
            assert_eq!(one_shot(method, cap), off, "{method:?} one-shot {cap}");
        }
    }
}

unsafe extern "C" fn slope_eval(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    let p = unsafe { cap_in(x) };
    assert_eq!(p.len(), 3);
    unsafe { *value_out = p[0] };
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn slope_grad(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let p = unsafe { cap_in(x) };
    let gp = unsafe { cap_out(g) };
    assert_eq!(p.len(), 3);
    assert_eq!(gp.len(), 3);
    gp[0] = 1.0;
    gp[1] = 0.0;
    gp[2] = 0.0;
    rgmin_status_t::RGMIN_SUCCESS
}

#[test]
fn gromacs_steep_runs_and_reports_machine_precision_across_c_abi() {
    let mut ctrl = rgmin_control_t {
        maxiter: 10,
        gtol: 1e-12,
        istep: 0.25,
        ..rgmin_control_t::default()
    };
    let mut x = [3.0_f64, -4.0, 1.5, 2.5, -2.0, 0.5];
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_BUDGET,
        converged: 0,
    };
    let st = unsafe {
        let xt = rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 6);
        let st = rgmin_minimize(
            Some(cap_eval),
            Some(cap_grad),
            std::ptr::null_mut(),
            xt,
            &ctrl,
            rgmin_method_t::RGMIN_GROMACS_STEEP,
            &mut out,
        );
        rgmin_tensor_free(xt);
        st
    };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert!(out.value < 50.0);
    assert!(out.steps > 0);
    let near_one = f64::from_bits(1.0f64.to_bits() - 1);
    let budget = rgmin_gromacs_steep_max_constraint_shrinks(0.1, near_one);
    assert_eq!(budget, 1_000_000);
    unsafe {
        let steep_solver = rgmin_solver_create(rgmin_method_t::RGMIN_GROMACS_STEEP, &ctrl, 3);
        assert!(!steep_solver.is_null());
        assert_eq!(rgmin_solver_set_gromacs_steep(steep_solver, 0.5, 12), 0);
        assert_eq!(
            rgmin_solver_set_gromacs_steep(steep_solver, near_one, budget),
            0
        );
        assert_eq!(rgmin_solver_set_gromacs_steep(steep_solver, 1.0, 12), 1);
        rgmin_solver_free(steep_solver);
        let lbfgs_solver = rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 3);
        assert!(!lbfgs_solver.is_null());
        assert_eq!(rgmin_solver_set_gromacs_steep(lbfgs_solver, 0.5, 12), 1);
        rgmin_solver_free(lbfgs_solver);
    }

    ctrl.gtol = 0.0;
    ctrl.istep = f64::MIN_POSITIVE;
    ctrl.maxiter = 5;
    let mut rounded = [1.0_f64, 0.0, 0.0];
    let st_mp = unsafe {
        let xt = rgmin_tensor_borrow_cpu_f64(rounded.as_mut_ptr(), 3);
        let st = rgmin_minimize(
            Some(slope_eval),
            Some(slope_grad),
            std::ptr::null_mut(),
            xt,
            &ctrl,
            rgmin_method_t::RGMIN_GROMACS_STEEP,
            &mut out,
        );
        rgmin_tensor_free(xt);
        st
    };
    assert_eq!(st_mp, rgmin_status_t::RGMIN_SUCCESS);
    assert_eq!(out.stop, rgmin_stop_t::RGMIN_STOP_MACHINE_PRECISION);
    assert_eq!(rounded[0], 1.0);

    unsafe {
        let cg_solver = rgmin_solver_create(rgmin_method_t::RGMIN_GROMACS_CG, &ctrl, 3);
        assert!(!cg_solver.is_null());
        assert_eq!(rgmin_solver_set_gromacs_cg(cg_solver, 100), 0);
        assert_eq!(rgmin_solver_set_gromacs_cg(cg_solver, 0), 0);
        assert_eq!(rgmin_solver_set_gromacs_cg(std::ptr::null_mut(), 10), 1);
        assert_eq!(rgmin_solver_set_gromacs_steep(cg_solver, 0.5, 12), 1);
        rgmin_solver_free(cg_solver);
        let gmx_lbfgs = rgmin_solver_create(rgmin_method_t::RGMIN_GROMACS_LBFGS, &ctrl, 3);
        assert!(!gmx_lbfgs.is_null());
        assert_eq!(rgmin_solver_set_gromacs_lbfgs(gmx_lbfgs, 3), 0);
        assert_eq!(rgmin_solver_set_gromacs_lbfgs(gmx_lbfgs, 0), 1);
        assert_eq!(rgmin_solver_set_gromacs_lbfgs(std::ptr::null_mut(), 10), 1);
        assert_eq!(rgmin_solver_set_gromacs_cg(gmx_lbfgs, 100), 1);
        rgmin_solver_free(gmx_lbfgs);
        let lbfgs_solver = rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 3);
        assert!(!lbfgs_solver.is_null());
        assert_eq!(rgmin_solver_set_gromacs_cg(lbfgs_solver, 100), 1);
        rgmin_solver_free(lbfgs_solver);
    }

    let mut cg_rounded = [1.0_f64, 0.0, 0.0];
    let st_cg_mp = unsafe {
        let xt = rgmin_tensor_borrow_cpu_f64(cg_rounded.as_mut_ptr(), 3);
        let st = rgmin_minimize(
            Some(slope_eval),
            Some(slope_grad),
            std::ptr::null_mut(),
            xt,
            &ctrl,
            rgmin_method_t::RGMIN_GROMACS_CG,
            &mut out,
        );
        rgmin_tensor_free(xt);
        st
    };
    assert_eq!(st_cg_mp, rgmin_status_t::RGMIN_SUCCESS);
    assert_eq!(out.stop, rgmin_stop_t::RGMIN_STOP_MACHINE_PRECISION);
    assert_eq!(cg_rounded[0], 1.0);
}

unsafe extern "C" fn ellipse_eval(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    let p = unsafe { cap_in(x) };
    unsafe { *value_out = p[0] * p[0] + 5.0 * p[1] * p[1] };
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn ellipse_grad(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let p = unsafe { cap_in(x) };
    let gp = unsafe { cap_out(g) };
    gp[0] = 2.0 * p[0];
    gp[1] = 10.0 * p[1];
    gp[2] = 0.0;
    rgmin_status_t::RGMIN_SUCCESS
}

/// Two `RGMIN_GROMACS_CG` steps on `x^2 + 5 y^2` from `(1, 1, 0)`.
fn gromacs_cg_two_steps_across_c_abi(nstcgsteep: Option<u32>) -> [f64; 3] {
    let mut ctrl = rgmin_control_default();
    ctrl.maxiter = 10;
    ctrl.gtol = 1e-12;
    ctrl.istep = 0.1;
    let mut x = [1.0_f64, 1.0, 0.0];
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_BUDGET,
        converged: 0,
    };
    unsafe {
        let solver = rgmin_solver_create(
            rgmin_method_t::RGMIN_GROMACS_CG,
            (&raw const ctrl).cast(),
            3,
        );
        assert!(!solver.is_null());
        if let Some(period) = nstcgsteep {
            assert_eq!(rgmin_solver_set_gromacs_cg(solver, period), 0);
        }
        for _ in 0..2 {
            let xt = rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 3);
            let st = rgmin_solver_step(
                solver,
                Some(ellipse_eval),
                Some(ellipse_grad),
                std::ptr::null_mut(),
                xt,
                &mut out,
            );
            rgmin_tensor_free(xt);
            assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
        }
        rgmin_solver_free(solver);
    }
    x
}

#[test]
fn gromacs_cg_zero_nstcgsteep_keeps_the_second_conjugate_step_across_c_abi() {
    // Any positive nstcgsteep restarts after GROMACS step 0, so the second
    // step is steepest descent; zero keeps the Polak-Ribiere factor.
    let default = gromacs_cg_two_steps_across_c_abi(None);
    let one = gromacs_cg_two_steps_across_c_abi(Some(1));
    let zero = gromacs_cg_two_steps_across_c_abi(Some(0));
    assert_eq!(default, one);
    assert_ne!(default, zero);
    let energy = |p: [f64; 3]| p[0] * p[0] + 5.0 * p[1] * p[1];
    assert!(energy(zero) < energy(default), "{zero:?} vs {default:?}");
}

unsafe extern "C" fn rcg_quad_eval(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 2);
    unsafe {
        let x0 = *p;
        let x1 = *p.add(1);
        *value_out = x0 * x0 + x1 * x1;
    }
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn rcg_quad_grad(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 2);
    let (gp, gn) = unsafe { cpu_f64(g as *const _) };
    assert_eq!(gn, 2);
    unsafe {
        *(gp as *mut f64) = 2.0 * *p;
        *(gp as *mut f64).add(1) = 2.0 * *p.add(1);
    }
    rgmin_status_t::RGMIN_SUCCESS
}

#[test]
fn c_abi_rcg_matches_the_rust_quadratic() {
    let defaults = rgmin_rcg_options_default();
    assert_eq!(defaults.beta, 1);
    assert_eq!(defaults.transport, 0);
    assert_eq!(defaults.linesearch, 0);
    let mut x = [1.5, -0.75];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
    assert!(!xt.is_null());
    let mut options = defaults;
    options.grad_tol = 1e-8;
    options.max_iter = 40;
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_BUDGET,
        converged: 0,
    };
    let st = unsafe {
        rgmin_minimize_rcg(
            Some(rcg_quad_eval),
            Some(rcg_quad_grad),
            std::ptr::null_mut(),
            xt,
            &options,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert!(out.value < 1e-12, "C value {}", out.value);
    assert!(out.grad_norm <= 1e-8, "C grad {}", out.grad_norm);
    let rust = rgmin::minimize_rcg(
        &rgmin::manifold::Euclidean,
        ndarray::array![1.5, -0.75],
        |p: ndarray::ArrayView1<f64>| {
            let f = p[0] * p[0] + p[1] * p[1];
            let g = ndarray::array![2.0 * p[0], 2.0 * p[1]];
            (f, g)
        },
        &rgmin::RcgOptions::default()
            .with_grad_tol(1e-8)
            .with_max_iter(40),
    )
    .unwrap();
    assert!((x[0] - rust.x[0]).abs() < 1e-8, "x {x:?} rust {}", rust.x);
    assert!((x[1] - rust.x[1]).abs() < 1e-8, "x {x:?} rust {}", rust.x);
    assert_eq!(out.steps, rust.iterations);
    let mut bad = options;
    bad.beta = 9;
    let mut y = [1.0, 1.0];
    let yt = unsafe { rgmin_tensor_borrow_cpu_f64(y.as_mut_ptr(), 2) };
    let bad_st = unsafe {
        rgmin_minimize_rcg(
            Some(rcg_quad_eval),
            Some(rcg_quad_grad),
            std::ptr::null_mut(),
            yt,
            &bad,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(yt) };
    assert_eq!(bad_st, rgmin_status_t::RGMIN_INVALID_PARAMETER);
}

fn rcg_report() -> rgmin_report_t {
    rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_BUDGET,
        converged: 0,
    }
}

type RcgEval = Option<
    unsafe extern "C" fn(*mut c_void, *const DLManagedTensorVersioned, *mut f64) -> rgmin_status_t,
>;
type RcgGrad = Option<
    unsafe extern "C" fn(
        *mut c_void,
        *const DLManagedTensorVersioned,
        *mut DLManagedTensorVersioned,
    ) -> rgmin_status_t,
>;

/// One call of the C entry point on a borrowed two-vector. A null
/// `x_ptr` passes a null tensor.
fn rcg_call(
    eval: RcgEval,
    grad: RcgGrad,
    start: Option<[f64; 2]>,
    options: Option<&rgmin::ffi::rgmin_rcg_options_t>,
    out: Option<&mut rgmin_report_t>,
) -> (rgmin_status_t, [f64; 2]) {
    let mut x = start.unwrap_or([0.0; 2]);
    let xt = match start {
        Some(_) => unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) },
        None => std::ptr::null_mut(),
    };
    let status = unsafe {
        rgmin_minimize_rcg(
            eval,
            grad,
            std::ptr::null_mut(),
            xt,
            options.map_or(std::ptr::null(), |o| o as *const _),
            out.map_or(std::ptr::null_mut(), |o| o as *mut _),
        )
    };
    if !xt.is_null() {
        unsafe { rgmin_tensor_free(xt) };
    }
    (status, x)
}

#[test]
fn c_abi_rcg_refuses_null_pointers() {
    let mut out = rcg_report();
    let (st, _) = rcg_call(
        None,
        Some(rcg_quad_grad),
        Some([1.0, 1.0]),
        None,
        Some(&mut out),
    );
    assert_eq!(st, rgmin_status_t::RGMIN_INVALID_PARAMETER);
    assert!(
        last_error_text().contains("eval is NULL"),
        "{}",
        last_error_text()
    );

    let (st, _) = rcg_call(
        Some(rcg_quad_eval),
        None,
        Some([1.0, 1.0]),
        None,
        Some(&mut out),
    );
    assert_eq!(st, rgmin_status_t::RGMIN_INVALID_PARAMETER);
    assert!(
        last_error_text().contains("grad is NULL"),
        "{}",
        last_error_text()
    );

    let (st, x) = rcg_call(
        Some(rcg_quad_eval),
        Some(rcg_quad_grad),
        Some([1.0, 1.0]),
        None,
        None,
    );
    assert_eq!(st, rgmin_status_t::RGMIN_INVALID_PARAMETER);
    assert!(
        last_error_text().contains("out is NULL"),
        "{}",
        last_error_text()
    );
    assert_eq!(x, [1.0, 1.0]);

    let (st, _) = rcg_call(
        Some(rcg_quad_eval),
        Some(rcg_quad_grad),
        None,
        None,
        Some(&mut out),
    );
    assert_eq!(st, rgmin_status_t::RGMIN_INVALID_PARAMETER);
}

#[test]
fn c_abi_rcg_takes_null_options_as_the_defaults() {
    let mut out = rcg_report();
    let (st, x) = rcg_call(
        Some(rcg_quad_eval),
        Some(rcg_quad_grad),
        Some([1.5, -0.75]),
        None,
        Some(&mut out),
    );
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert!(x[0].abs() < 1e-6 && x[1].abs() < 1e-6, "{x:?}");
}

#[test]
fn c_abi_rcg_refuses_options_and_starts_it_cannot_read() {
    let base = rgmin_rcg_options_default();
    let mut tags = [base; 3];
    tags[0].beta = 3;
    tags[1].transport = 2;
    tags[2].linesearch = 2;
    let mut numbers = [base; 7];
    numbers[0].grad_tol = f64::NAN;
    numbers[1].grad_tol = f64::INFINITY;
    numbers[2].grad_tol = -1e-8;
    numbers[3].initial_step = f64::NAN;
    numbers[4].initial_step = f64::INFINITY;
    numbers[5].initial_step = 0.0;
    numbers[6].initial_step = -1.0;
    for options in tags.iter().chain(numbers.iter()) {
        let mut out = rcg_report();
        let (st, x) = rcg_call(
            Some(rcg_quad_eval),
            Some(rcg_quad_grad),
            Some([1.0, 1.0]),
            Some(options),
            Some(&mut out),
        );
        assert_eq!(st, rgmin_status_t::RGMIN_INVALID_PARAMETER, "{options:?}");
        assert_eq!(x, [1.0, 1.0], "a refused call leaves x alone: {options:?}");
    }
    for start in [[f64::NAN, 1.0], [1.0, f64::INFINITY]] {
        let mut out = rcg_report();
        let (st, _) = rcg_call(
            Some(rcg_quad_eval),
            Some(rcg_quad_grad),
            Some(start),
            None,
            Some(&mut out),
        );
        assert_eq!(st, rgmin_status_t::RGMIN_INVALID_PARAMETER, "{start:?}");
        assert!(
            last_error_text().contains("non-finite"),
            "{}",
            last_error_text()
        );
    }
}

#[test]
fn fixed_h0_and_ase_linesearch_are_opt_in() {
    let ctrl = rgmin_control_t {
        maxiter: 10,
        gtol: 1e-8,
        istep: 1.0,
        memory: 5,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let bfgs = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_BFGS, &ctrl, 2) };
    assert!(!bfgs.is_null());
    assert_eq!(unsafe { rgmin_solver_set_fixed_h0(bfgs, 0.1) }, 0);
    assert_eq!(unsafe { rgmin_solver_set_ase_linesearch(bfgs, 50.0) }, 0);
    assert_eq!(unsafe { rgmin_solver_set_ase_linesearch(bfgs, 0.5) }, 0);
    assert_eq!(unsafe { rgmin_solver_set_fixed_h0(bfgs, 0.0) }, 1);
    assert_eq!(
        unsafe { rgmin_solver_set_ase_linesearch(bfgs, f64::NAN) },
        1
    );
    unsafe { rgmin_solver_free(bfgs) };

    let fire = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_FIRE, &ctrl, 2) };
    assert!(!fire.is_null());
    assert_eq!(unsafe { rgmin_solver_set_fixed_h0(fire, 0.1) }, 1);
    assert_eq!(unsafe { rgmin_solver_set_ase_linesearch(fire, 50.0) }, 1);
    unsafe { rgmin_solver_free(fire) };
    assert_eq!(
        unsafe { rgmin_solver_set_fixed_h0(std::ptr::null_mut(), 0.1) },
        1
    );
}

/// A default L-BFGS session does not search a line. The ASE setter
/// opts into the plain Wolfe step, so the following step runs.
#[test]
fn ase_linesearch_on_default_lbfgs_steps() {
    let ctrl = rgmin_control_t {
        maxiter: 10,
        gtol: 1e-8,
        istep: 1.0,
        memory: 5,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let mut x = [1.0_f64];
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let st = unsafe {
        let session = rgmin_solver_create(rgmin_method_t::RGMIN_LBFGS, &ctrl, 1);
        assert!(!session.is_null());
        assert_eq!(rgmin_solver_set_ase_linesearch(session, 50.0), 0);
        let xt = rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 1);
        let st = rgmin_solver_step(
            session,
            Some(quad_eval),
            Some(quad_grad),
            std::ptr::null_mut(),
            xt,
            &mut out,
        );
        rgmin_tensor_free(xt);
        rgmin_solver_free(session);
        st
    };
    assert_eq!(st, rgmin_status_t::RGMIN_SUCCESS);
    assert!(x[0] < 1.0, "default L-BFGS ASE step left x at {}", x[0]);
}

fn c_bfgs(h: &mut [f64], s: &[f64], y: &[f64]) -> rgmin_status_t {
    let n = i64::try_from(s.len()).unwrap();
    assert_eq!(y.len(), s.len());
    assert_eq!(h.len(), s.len() * s.len());
    unsafe { rgmin_bfgs_hessian_update(n, h.as_mut_ptr(), s.as_ptr(), y.as_ptr()) }
}

fn rust_bfgs(h: &[f64], s: &[f64], y: &[f64]) -> Vec<f64> {
    let n = s.len();
    let mut matrix = Array2::from_shape_vec((n, n), h.to_vec()).unwrap();
    bfgs_hessian_update_checked(
        &mut matrix,
        &Array1::from_vec(s.to_vec()),
        &Array1::from_vec(y.to_vec()),
    );
    matrix.as_slice().unwrap().to_vec()
}

fn bits_eq(left: &[f64], right: &[f64]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(a, b)| a.to_bits() == b.to_bits())
}

fn secant(h: &[f64], s: &[f64], y: &[f64]) -> bool {
    let n = s.len();
    (0..n).all(|i| {
        let mut acc = 0.0;
        for j in 0..n {
            acc += h[i * n + j] * s[j];
        }
        let scale = y[i].abs().max(acc.abs()).max(1e-30);
        (acc - y[i]).abs() <= 1e-8 * scale
    })
}

fn symmetric(h: &[f64]) -> bool {
    let n = (h.len() as f64).sqrt() as usize;
    (0..n).all(|i| (0..n).all(|j| h[i * n + j].to_bits() == h[j * n + i].to_bits()))
}

/// The C update matches `bfgs_hessian_update_checked` bit for bit, keeps a
/// symmetric matrix symmetric, and meets the secant equation `H s = y`.
#[test]
fn bfgs_hessian_update_matches_the_rust_update_and_the_secant() {
    let cases = [
        (vec![2.0, 0.5, 0.5, 3.0], vec![1.0, 0.25], vec![1.2, 0.4]),
        (vec![-4.0, 0.0, 0.0, -1.0], vec![1.0, 0.0], vec![0.5, 0.0]),
        (vec![3.0], vec![2.0], vec![4.0]),
    ];
    for (start, s, y) in cases {
        let want = rust_bfgs(&start, &s, &y);
        let mut got = start;
        assert_eq!(c_bfgs(&mut got, &s, &y), rgmin_status_t::RGMIN_SUCCESS);
        assert!(bits_eq(&got, &want), "c {got:?} rust {want:?}");
        assert!(secant(&got, &s, &y));
        assert!(symmetric(&got));
    }
}

/// `y . s` at most the curvature floor, a negative product, and
/// `|s^T H s|` at most that floor leave the buffer unchanged and
/// return the floor status. The last error names the product.
/// One ulp above the floor is written.
#[test]
fn bfgs_hessian_update_refuses_curvature_at_most_the_floor() {
    let floor = rgmin::HESSIAN_CURVATURE_FLOOR;
    let eye = vec![1.0, 0.0, 0.0, 1.0];
    let axis = vec![1.0, 0.0];
    let refused = rgmin_status_t::RGMIN_HESSIAN_CURVATURE_REFUSED;

    let mut h = eye.clone();
    assert_eq!(c_bfgs(&mut h, &axis, &[floor, 0.0]), refused);
    assert_eq!(
        last_error_text(),
        "rgmin_bfgs_hessian_update: y.s <= curvature floor"
    );
    assert!(bits_eq(&h, &eye));
    assert!(bits_eq(&rust_bfgs(&eye, &axis, &[floor, 0.0]), &eye));

    let mut h = eye.clone();
    assert_eq!(c_bfgs(&mut h, &axis, &[-1.0, 0.2]), refused);
    assert_eq!(
        last_error_text(),
        "rgmin_bfgs_hessian_update: y.s <= curvature floor"
    );
    assert!(bits_eq(&h, &eye));

    let zero = vec![0.0; 4];
    let mut h = zero.clone();
    assert_eq!(c_bfgs(&mut h, &axis, &[1.0, 0.0]), refused);
    assert_eq!(
        last_error_text(),
        "rgmin_bfgs_hessian_update: |s^T B s| <= curvature floor"
    );
    assert!(bits_eq(&h, &zero));
    assert!(bits_eq(&rust_bfgs(&zero, &axis, &[1.0, 0.0]), &zero));

    let above = f64::from_bits(floor.to_bits() + 1);
    let mut h = eye.clone();
    let y = [above, 0.0];
    let want = rust_bfgs(&eye, &axis, &y);
    assert_eq!(c_bfgs(&mut h, &axis, &y), rgmin_status_t::RGMIN_SUCCESS);
    assert!(bits_eq(&h, &want));
    assert!(secant(&h, &axis, &y));
}

/// A NaN product is not at most 1e-12, so the header applies the
/// formula. A stored bit changes, which that header reports as success,
/// and every written entry is NaN.
#[test]
fn bfgs_hessian_update_matches_the_rust_update_on_a_nan_product() {
    let start = vec![1.0, 0.0, 0.0, 1.0];
    let s = vec![1.0, 0.0];
    let y = vec![f64::NAN, 0.0];
    let floor = 1e-12_f64;
    let product = y[0] * s[0] + y[1] * s[1];
    assert!(product.is_nan());
    assert_eq!(product.partial_cmp(&floor), None);
    let step_hess_step = start[0] * s[0] * s[0];
    assert!(step_hess_step.abs() > floor);
    let want = rust_bfgs(&start, &s, &y);
    let mut got = start.clone();
    assert_eq!(c_bfgs(&mut got, &s, &y), rgmin_status_t::RGMIN_SUCCESS);
    assert!(bits_eq(&got, &want), "c {got:?} rust {want:?}");
    assert!(!bits_eq(&got, &start));
    assert!(got.iter().all(|value| value.is_nan()));
}

/// A null pointer, a negative `n`, or `n == 0` is an invalid parameter.
/// The buffer stays as the caller passed it, and the last error names
/// the refusal.
#[test]
fn bfgs_hessian_update_rejects_null_and_negative_n() {
    let mut h = [1.0, 2.0, 3.0, 4.0];
    let s = [1.0, 0.0];
    let y = [1.0, 0.0];
    let saved = h;
    assert_eq!(
        unsafe { rgmin_bfgs_hessian_update(-1, h.as_mut_ptr(), s.as_ptr(), y.as_ptr()) },
        rgmin_status_t::RGMIN_INVALID_PARAMETER
    );
    assert_eq!(last_error_text(), "rgmin_bfgs_hessian_update: n < 1");
    assert_eq!(
        unsafe { rgmin_bfgs_hessian_update(0, h.as_mut_ptr(), s.as_ptr(), y.as_ptr()) },
        rgmin_status_t::RGMIN_INVALID_PARAMETER
    );
    assert_eq!(last_error_text(), "rgmin_bfgs_hessian_update: n < 1");
    assert_eq!(
        unsafe { rgmin_bfgs_hessian_update(2, std::ptr::null_mut(), s.as_ptr(), y.as_ptr()) },
        rgmin_status_t::RGMIN_INVALID_PARAMETER
    );
    assert_eq!(last_error_text(), "rgmin_bfgs_hessian_update: null");
    assert_eq!(
        unsafe { rgmin_bfgs_hessian_update(2, h.as_mut_ptr(), std::ptr::null(), y.as_ptr()) },
        rgmin_status_t::RGMIN_INVALID_PARAMETER
    );
    assert_eq!(last_error_text(), "rgmin_bfgs_hessian_update: null");
    assert_eq!(
        unsafe { rgmin_bfgs_hessian_update(2, h.as_mut_ptr(), s.as_ptr(), std::ptr::null()) },
        rgmin_status_t::RGMIN_INVALID_PARAMETER
    );
    assert_eq!(last_error_text(), "rgmin_bfgs_hessian_update: null");
    assert_eq!(h, saved);
}

/// `n * n` that does not fit `usize` is an internal error. The call
/// does not read the buffer, and the last error names the overflow
/// instead of keeping a stale string.
#[test]
fn bfgs_hessian_update_rejects_an_n_whose_square_does_not_fit() {
    let mut h = [1.0, 2.0, 3.0, 4.0];
    let s = [1.0, 0.0];
    let y = [1.0, 0.0];
    let saved = h;
    assert_eq!(
        unsafe { rgmin_bfgs_hessian_update(-1, h.as_mut_ptr(), s.as_ptr(), y.as_ptr()) },
        rgmin_status_t::RGMIN_INVALID_PARAMETER
    );
    assert_eq!(last_error_text(), "rgmin_bfgs_hessian_update: n < 1");
    let n = 1i64 << (usize::BITS / 2);
    assert_eq!(
        unsafe { rgmin_bfgs_hessian_update(n, h.as_mut_ptr(), s.as_ptr(), y.as_ptr()) },
        rgmin_status_t::RGMIN_INTERNAL_ERROR
    );
    assert_eq!(
        last_error_text(),
        "rgmin_bfgs_hessian_update: n*n overflows"
    );
    assert_eq!(h, saved);
}

/// `n = 2^30`. On a 64-bit `usize` the square fits and the byte length
/// does not fit in `isize`, so the entry returns before it forms a
/// slice. On a 32-bit `usize` the square itself does not fit.
#[test]
fn bfgs_hessian_update_rejects_an_n_whose_matrix_does_not_fit() {
    let mut h = [1.0, 2.0, 3.0, 4.0];
    let s = [1.0, 0.0];
    let y = [1.0, 0.0];
    let saved = h;
    assert_eq!(
        unsafe { rgmin_bfgs_hessian_update(-1, h.as_mut_ptr(), s.as_ptr(), y.as_ptr()) },
        rgmin_status_t::RGMIN_INVALID_PARAMETER
    );
    assert_eq!(last_error_text(), "rgmin_bfgs_hessian_update: n < 1");
    let n = 1i64 << 30;
    let nu = usize::try_from(n).expect("2^30 fits");
    let want = match nu.checked_mul(nu) {
        Some(len) => {
            let bytes = len.checked_mul(std::mem::size_of::<f64>());
            assert!(bytes.is_none_or(|count| count > isize::MAX as usize));
            "rgmin_bfgs_hessian_update: matrix does not fit"
        }
        None => "rgmin_bfgs_hessian_update: n*n overflows",
    };
    assert_eq!(
        unsafe { rgmin_bfgs_hessian_update(n, h.as_mut_ptr(), s.as_ptr(), y.as_ptr()) },
        rgmin_status_t::RGMIN_INTERNAL_ERROR
    );
    assert_eq!(last_error_text(), want);
    assert_eq!(h, saved);
}

/// Length-16 identity. ndarray's dot sits above the curvature floor and
/// `vecops::dot` does not, so the update must leave the matrix unchanged
/// and return [`rgmin_status_t::RGMIN_HESSIAN_CURVATURE_REFUSED`]. A pair
/// that writes the same bits returns
/// [`rgmin_status_t::RGMIN_HESSIAN_UPDATE_SKIPPED`].
#[test]
fn bfgs_hessian_update_refuses_the_length_16_identity_straddle() {
    let s = [
        0.7842453976366643,
        -0.2847391096666039,
        0.723440188558639,
        1.4209366160636785,
        0.5281885269869475,
        -0.7294638892993919,
        1.891885224524442,
        -0.31537278255153334,
        1.5120080534884122,
        1.5790300246761104,
        1.1150307907479164,
        2.8873003954508447,
        -0.24413798066991932,
        -0.6214396326378018,
        1.5165199594978662,
        -0.19416646100850699,
    ];
    let y = [
        5.322364465536008e-13,
        2.2373324730105696e-13,
        4.5099029741633064e-13,
        7.127146399903273e-15,
        2.1747641818758426e-13,
        4.5382528388339244e-13,
        -7.150692318401632e-14,
        -7.74437238583621e-14,
        1.316100566155207e-15,
        -9.479105696565224e-14,
        2.7736913071480163e-13,
        1.2954387775686673e-13,
        -6.018893232236052e-14,
        3.2302267868327684e-13,
        2.1496578803195353e-13,
        1.9892574932509747e-13,
    ];
    let floor = rgmin::HESSIAN_CURVATURE_FLOOR;
    let nd = Array1::from_vec(s.to_vec()).dot(&Array1::from_vec(y.to_vec()));
    let vo = rgmin::vecops::dot(
        Array1::from_vec(s.to_vec()).view(),
        Array1::from_vec(y.to_vec()).view(),
    );
    eprintln!("ndarray {nd:.20e}");
    eprintln!("vecops {vo:.20e}");
    assert!(nd > floor, "ndarray {nd:.20e}");
    assert!(vo <= floor, "vecops {vo:.20e}");
    let mut h = vec![0.0; 256];
    for i in 0..16 {
        h[i * 16 + i] = 1.0;
    }
    let saved = h.clone();
    let skip = rgmin_status_t::RGMIN_HESSIAN_UPDATE_SKIPPED;
    let refused = rgmin_status_t::RGMIN_HESSIAN_CURVATURE_REFUSED;
    let others = [
        rgmin_status_t::RGMIN_SUCCESS,
        rgmin_status_t::RGMIN_INVALID_PARAMETER,
        rgmin_status_t::RGMIN_INTERNAL_ERROR,
        rgmin_status_t::RGMIN_UNSUPPORTED_DEVICE,
        rgmin_status_t::RGMIN_UNAVAILABLE,
        rgmin_status_t::RGMIN_CONSTRAINT_ERROR,
        rgmin_status_t::RGMIN_UNMET_STOP,
        rgmin_status_t::RGMIN_NOT_CONVERGED,
        refused,
    ];
    for other in others {
        assert_ne!(skip, other, "skip {} collides", skip as i32);
    }
    assert_eq!(skip as i32, 8);
    assert_eq!(refused as i32, 9);
    eprintln!("RGMIN_HESSIAN_UPDATE_SKIPPED={}", skip as i32);
    eprintln!("RGMIN_HESSIAN_CURVATURE_REFUSED={}", refused as i32);
    assert_eq!(c_bfgs(&mut h, &s, &y), refused);
    assert_eq!(
        last_error_text(),
        "rgmin_bfgs_hessian_update: y.s <= curvature floor"
    );
    assert!(bits_eq(&h, &saved));
    assert_eq!(c_bfgs(&mut h, &s, &s), skip);
    assert!(bits_eq(&h, &saved));
}

/// `s = 1`, `y = 1e-13`, `B = 1e-13` is a floor refusal. `s = 1`,
/// `y = 2`, `B = 2` stores the same bits. `s = 1`, `y = 4`, `B = 1`
/// stores 4.
#[test]
fn bfgs_hessian_update_splits_the_floor_from_the_same_bits() {
    let mut floor = [1e-13];
    assert_eq!(
        c_bfgs(&mut floor, &[1.0], &[1e-13]),
        rgmin_status_t::RGMIN_HESSIAN_CURVATURE_REFUSED
    );
    assert_eq!(
        last_error_text(),
        "rgmin_bfgs_hessian_update: y.s <= curvature floor"
    );
    assert_eq!(floor[0].to_bits(), 1e-13f64.to_bits());

    let mut h = [1.0, 2.0, 3.0, 4.0];
    assert_eq!(
        unsafe { rgmin_bfgs_hessian_update(-1, h.as_mut_ptr(), floor.as_ptr(), floor.as_ptr()) },
        rgmin_status_t::RGMIN_INVALID_PARAMETER
    );
    let stale = last_error_text();
    let mut same = [2.0];
    assert_eq!(
        c_bfgs(&mut same, &[1.0], &[2.0]),
        rgmin_status_t::RGMIN_HESSIAN_UPDATE_SKIPPED
    );
    assert_eq!(same[0].to_bits(), 2.0f64.to_bits());
    assert_eq!(last_error_text(), stale);

    let mut wrote = [1.0];
    assert_eq!(
        c_bfgs(&mut wrote, &[1.0], &[4.0]),
        rgmin_status_t::RGMIN_SUCCESS
    );
    assert_eq!(wrote[0].to_bits(), 4.0f64.to_bits());
    assert!(secant(&wrote, &[1.0], &[4.0]));
}

fn c_sr1(h: &mut [f64], s: &[f64], y: &[f64]) -> rgmin_status_t {
    let n = i64::try_from(s.len()).unwrap();
    assert_eq!(y.len(), s.len());
    assert_eq!(h.len(), s.len() * s.len());
    unsafe { rgmin_sr1_hessian_update(n, h.as_mut_ptr(), s.as_ptr(), y.as_ptr()) }
}

/// `B + d d^T / (d . s)` on the 3 by 3 identity, with `d = y - B s`.
/// The C update matches that hand product bit for bit.
#[test]
fn sr1_hessian_update_matches_the_hand_rank_one() {
    let mut h: Vec<f64> = vec![0.0; 9];
    for i in 0..3 {
        h[i * 3 + i] = 1.0;
    }
    let s = [1.0, 0.0, 0.0];
    let y = [2.0, 1.0, 0.5];
    let d = [1.0, 1.0, 0.5];
    let ds = 1.0;
    let mut want = h.clone();
    for i in 0..3 {
        for j in 0..3 {
            want[i * 3 + j] += d[i] * d[j] / ds;
        }
    }
    assert_eq!(want[0].to_bits(), 2.0f64.to_bits());
    assert_eq!(want[1].to_bits(), 1.0f64.to_bits());
    assert_eq!(want[2].to_bits(), 0.5f64.to_bits());
    assert_eq!(want[4].to_bits(), 2.0f64.to_bits());
    assert_eq!(want[5].to_bits(), 0.5f64.to_bits());
    assert_eq!(want[8].to_bits(), 1.25f64.to_bits());
    assert_eq!(c_sr1(&mut h, &s, &y), rgmin_status_t::RGMIN_SUCCESS);
    assert!(bits_eq(&h, &want), "c {h:?} hand {want:?}");
    assert!(symmetric(&h));
}

/// `|d . s|` at most the curvature floor, and `|d . s|` below the
/// relative denominator factor, each leave the buffer bit-identical
/// and name that product. One ulp above the absolute floor is written.
#[test]
fn sr1_hessian_update_refuses_both_curvature_floors() {
    let axis = [1.0, 0.0];
    let mut h = [0.0, 0.0, 0.0, 7.5];
    let saved = h;
    let refused = rgmin_status_t::RGMIN_HESSIAN_CURVATURE_REFUSED;
    assert_eq!(c_sr1(&mut h, &axis, &[1e-12, 0.0]), refused);
    assert_eq!(
        last_error_text(),
        "rgmin_sr1_hessian_update: |d.s| <= curvature floor"
    );
    assert!(bits_eq(&h, &saved));

    assert_eq!(c_sr1(&mut h, &axis, &[1e-10, 1.0]), refused);
    assert_eq!(
        last_error_text(),
        "rgmin_sr1_hessian_update: |d.s| < relative denominator floor"
    );
    assert!(bits_eq(&h, &saved));

    let above = f64::from_bits(1e-12_f64.to_bits() + 1);
    let mut want = h;
    want[0] += above * above / above;
    assert_eq!(
        c_sr1(&mut h, &axis, &[above, 0.0]),
        rgmin_status_t::RGMIN_SUCCESS
    );
    assert!(bits_eq(&h, &want), "c {h:?} hand {want:?}");
}

/// A correction that underflows stores the same bits and returns the
/// skip. The rank-one pair in the hand test returns success. The two
/// floor refusals are the other outcomes.
#[test]
fn sr1_hessian_update_splits_the_floor_from_the_same_bits() {
    let mut same = [0.0, 0.0, 0.0, 5.0];
    let saved = same;
    assert_eq!(
        unsafe { rgmin_sr1_hessian_update(-1, same.as_mut_ptr(), same.as_ptr(), same.as_ptr()) },
        rgmin_status_t::RGMIN_INVALID_PARAMETER
    );
    let stale = last_error_text();
    assert_eq!(
        c_sr1(&mut same, &[1e154, 0.0], &[1e-165, 0.0]),
        rgmin_status_t::RGMIN_HESSIAN_UPDATE_SKIPPED
    );
    assert!(bits_eq(&same, &saved));
    assert_eq!(last_error_text(), stale);

    let mut floor = [0.0, 0.0, 0.0, 7.5];
    let kept = floor;
    assert_eq!(
        c_sr1(&mut floor, &[1.0, 0.0], &[1e-12, 0.0]),
        rgmin_status_t::RGMIN_HESSIAN_CURVATURE_REFUSED
    );
    assert_eq!(
        last_error_text(),
        "rgmin_sr1_hessian_update: |d.s| <= curvature floor"
    );
    assert!(bits_eq(&floor, &kept));

    let mut wrote = [1.0, 0.0, 0.0, 1.0];
    assert_eq!(
        c_sr1(&mut wrote, &[1.0, 0.0], &[4.0, 0.0]),
        rgmin_status_t::RGMIN_SUCCESS
    );
    assert_eq!(wrote[0].to_bits(), 4.0f64.to_bits());
}

/// A step or gradient change that is not finite is the same skip.
/// `sr1_hessian_update` returns before it writes.
#[test]
fn sr1_hessian_update_skips_a_non_finite_pair() {
    let mut h = [1.0, 2.0, 3.0, 4.0];
    let saved = h;
    assert_eq!(
        c_sr1(&mut h, &[f64::NAN, 0.0], &[1.0, 0.0]),
        rgmin_status_t::RGMIN_HESSIAN_UPDATE_SKIPPED
    );
    assert!(bits_eq(&h, &saved));
    assert_eq!(
        c_sr1(&mut h, &[1.0, 0.0], &[f64::INFINITY, 0.0]),
        rgmin_status_t::RGMIN_HESSIAN_UPDATE_SKIPPED
    );
    assert!(bits_eq(&h, &saved));
}

/// A null pointer, a negative `n`, or `n == 0` is an invalid parameter.
/// The buffer stays as the caller passed it, and the last error names
/// the refusal.
#[test]
fn sr1_hessian_update_rejects_null_and_zero_n() {
    let mut h = [1.0, 2.0, 3.0, 4.0];
    let s = [1.0, 0.0];
    let y = [1.0, 0.0];
    let saved = h;
    assert_eq!(
        unsafe { rgmin_sr1_hessian_update(-1, h.as_mut_ptr(), s.as_ptr(), y.as_ptr()) },
        rgmin_status_t::RGMIN_INVALID_PARAMETER
    );
    assert_eq!(last_error_text(), "rgmin_sr1_hessian_update: n < 1");
    assert_eq!(
        unsafe { rgmin_sr1_hessian_update(0, h.as_mut_ptr(), s.as_ptr(), y.as_ptr()) },
        rgmin_status_t::RGMIN_INVALID_PARAMETER
    );
    assert_eq!(last_error_text(), "rgmin_sr1_hessian_update: n < 1");
    assert_eq!(
        unsafe { rgmin_sr1_hessian_update(2, std::ptr::null_mut(), s.as_ptr(), y.as_ptr()) },
        rgmin_status_t::RGMIN_INVALID_PARAMETER
    );
    assert_eq!(last_error_text(), "rgmin_sr1_hessian_update: null");
    assert_eq!(
        unsafe { rgmin_sr1_hessian_update(2, h.as_mut_ptr(), std::ptr::null(), y.as_ptr()) },
        rgmin_status_t::RGMIN_INVALID_PARAMETER
    );
    assert_eq!(last_error_text(), "rgmin_sr1_hessian_update: null");
    assert_eq!(
        unsafe { rgmin_sr1_hessian_update(2, h.as_mut_ptr(), s.as_ptr(), std::ptr::null()) },
        rgmin_status_t::RGMIN_INVALID_PARAMETER
    );
    assert_eq!(last_error_text(), "rgmin_sr1_hessian_update: null");
    assert_eq!(h, saved);
}

/// `n * n` that does not fit `usize` is an internal error. The call
/// does not read the buffer, and the last error names the overflow
/// instead of keeping a stale string.
#[test]
fn sr1_hessian_update_rejects_an_n_whose_square_does_not_fit() {
    let mut h = [1.0, 2.0, 3.0, 4.0];
    let s = [1.0, 0.0];
    let y = [1.0, 0.0];
    let saved = h;
    assert_eq!(
        unsafe { rgmin_sr1_hessian_update(-1, h.as_mut_ptr(), s.as_ptr(), y.as_ptr()) },
        rgmin_status_t::RGMIN_INVALID_PARAMETER
    );
    assert_eq!(last_error_text(), "rgmin_sr1_hessian_update: n < 1");
    let n = 1i64 << (usize::BITS / 2);
    assert_eq!(
        unsafe { rgmin_sr1_hessian_update(n, h.as_mut_ptr(), s.as_ptr(), y.as_ptr()) },
        rgmin_status_t::RGMIN_INTERNAL_ERROR
    );
    assert_eq!(last_error_text(), "rgmin_sr1_hessian_update: n*n overflows");
    assert_eq!(h, saved);
}

/// `n = 2^30`. On a 64-bit `usize` the square fits and the byte length
/// does not fit in `isize`, so the entry returns before it forms a
/// slice. On a 32-bit `usize` the square itself does not fit.
#[test]
fn sr1_hessian_update_rejects_an_n_whose_matrix_does_not_fit() {
    let mut h = [1.0, 2.0, 3.0, 4.0];
    let s = [1.0, 0.0];
    let y = [1.0, 0.0];
    let saved = h;
    assert_eq!(
        unsafe { rgmin_sr1_hessian_update(-1, h.as_mut_ptr(), s.as_ptr(), y.as_ptr()) },
        rgmin_status_t::RGMIN_INVALID_PARAMETER
    );
    assert_eq!(last_error_text(), "rgmin_sr1_hessian_update: n < 1");
    let n = 1i64 << 30;
    let nu = usize::try_from(n).expect("2^30 fits");
    let want = match nu.checked_mul(nu) {
        Some(len) => {
            let bytes = len.checked_mul(std::mem::size_of::<f64>());
            assert!(bytes.is_none_or(|count| count > isize::MAX as usize));
            "rgmin_sr1_hessian_update: matrix does not fit"
        }
        None => "rgmin_sr1_hessian_update: n*n overflows",
    };
    assert_eq!(
        unsafe { rgmin_sr1_hessian_update(n, h.as_mut_ptr(), s.as_ptr(), y.as_ptr()) },
        rgmin_status_t::RGMIN_INTERNAL_ERROR
    );
    assert_eq!(last_error_text(), want);
    assert_eq!(h, saved);
}

#[test]
fn c_set_masses_rejects_a_short_table() {
    use rgmin::ffi::{rgmin_manifold_t, rgmin_solver_set_manifold, rgmin_solver_set_masses};
    let ctrl = stop_ctrl();
    let session = unsafe { rgmin_solver_create(rgmin_method_t::RGMIN_STEEPEST, &ctrl, 9) };
    assert!(!session.is_null());
    let good = [12.0_f64, 1.0, 1.0];
    let bad = [12.0_f64, 1.0];
    unsafe {
        rgmin_solver_set_manifold(session, rgmin_manifold_t::RGMIN_MANIFOLD_MW_RIGID);
        assert_eq!(
            rgmin_solver_set_masses(session, good.as_ptr(), good.len()),
            rgmin_status_t::RGMIN_SUCCESS
        );
        assert_eq!(
            rgmin_solver_set_masses(session, bad.as_ptr(), bad.len()),
            rgmin_status_t::RGMIN_INVALID_PARAMETER
        );
        assert!(last_error_text().contains("mass table"));
        assert_eq!(
            rgmin_solver_set_masses(session, std::ptr::null(), 0),
            rgmin_status_t::RGMIN_SUCCESS
        );
        assert_eq!(
            rgmin_solver_set_masses(std::ptr::null_mut(), bad.as_ptr(), bad.len()),
            rgmin_status_t::RGMIN_INVALID_PARAMETER
        );
        rgmin_solver_free(session);
    }
}

unsafe extern "C" fn quadratic_eval_rgmin(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value_out: *mut f64,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 2);
    unsafe { *value_out = *p * *p + *p.add(1) * *p.add(1) };
    rgmin_status_t::RGMIN_SUCCESS
}

unsafe extern "C" fn quadratic_grad_rgmin(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let (p, n) = unsafe { cpu_f64(x) };
    assert_eq!(n, 2);
    let (gp, gn) = unsafe { cpu_f64(g) };
    assert_eq!(gn, 2);
    unsafe {
        *(gp as *mut f64) = 2.0 * *p;
        *(gp as *mut f64).add(1) = 2.0 * *p.add(1);
    }
    rgmin_status_t::RGMIN_SUCCESS
}

#[repr(C)]
struct ObserverProbe {
    calls: usize,
    projection: [[f64; 2]; 8],
}

unsafe extern "C" fn stop_after_three_observer(
    user: *mut c_void,
    _iteration: usize,
    x: *const f64,
    n: usize,
    _value: f64,
    _grad_norm: f64,
    _step_length: f64,
) -> rgmin_observer_action_t {
    let probe = unsafe { &mut *(user as *mut ObserverProbe) };
    if probe.calls < probe.projection.len() {
        let xs = unsafe { std::slice::from_raw_parts(x, n) };
        probe.projection[probe.calls] = [xs[0], xs[1] - xs[0]];
    }
    probe.calls += 1;
    if probe.calls >= 3 {
        rgmin_observer_action_t::RGMIN_OBSERVER_STOP
    } else {
        rgmin_observer_action_t::RGMIN_OBSERVER_CONTINUE
    }
}

#[test]
fn c_observer_can_stop_and_record_a_two_coordinate_projection() {
    let mut probe = ObserverProbe {
        calls: 0,
        projection: [[0.0; 2]; 8],
    };
    let mut x = [-1.2, 1.0];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
    let ctrl = rgmin_control_t {
        maxiter: 64,
        gtol: 1e-12,
        istep: 1.0,
        memory: 10,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: Some(stop_after_three_observer as rgmin_observer_fn),
        observer_user: (&mut probe as *mut ObserverProbe).cast(),
    };
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let status = unsafe {
        rgmin_minimize_opts_sized(
            Some(quadratic_eval_rgmin),
            Some(quadratic_grad_rgmin),
            std::ptr::null_mut(),
            xt,
            &ctrl,
            std::mem::size_of::<rgmin_control_t>(),
            rgmin_method_t::RGMIN_LBFGS,
            0,
            0,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS);
    assert_eq!(out.stop, rgmin_stop_t::RGMIN_STOP_OBSERVER);
    assert_eq!(probe.calls, 3);
    assert_ne!(probe.projection[0][0], probe.projection[2][0]);
}

fn observed_ctrl(
    maxiter: usize,
    gtol: f64,
    observer: rgmin_observer_fn,
    user: *mut c_void,
) -> rgmin_control_t {
    rgmin_control_t {
        maxiter,
        gtol,
        istep: 0.25,
        memory: 10,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: Some(observer),
        observer_user: user,
    }
}

fn run_observed(
    x: &mut [f64; 2],
    ctrl: &rgmin_control_t,
    method: rgmin_method_t,
) -> (rgmin_status_t, rgmin_report_t) {
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let status = unsafe {
        rgmin_minimize_opts_sized(
            Some(quadratic_eval_rgmin),
            Some(quadratic_grad_rgmin),
            std::ptr::null_mut(),
            xt,
            ctrl,
            std::mem::size_of::<rgmin_control_t>(),
            method,
            0,
            0,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    (status, out)
}

#[test]
fn c_observer_runs_and_stops_under_adam_and_pso() {
    for method in [rgmin_method_t::RGMIN_ADAM, rgmin_method_t::RGMIN_PSO] {
        let mut probe = ObserverProbe {
            calls: 0,
            projection: [[0.0; 2]; 8],
        };
        let ctrl = observed_ctrl(
            64,
            1e-16,
            stop_after_three_observer,
            (&mut probe as *mut ObserverProbe).cast(),
        );
        let mut x = [1.0, -0.5];
        let (status, out) = run_observed(&mut x, &ctrl, method);
        assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS, "{method:?}");
        assert_eq!(out.stop, rgmin_stop_t::RGMIN_STOP_OBSERVER, "{method:?}");
        assert_eq!(probe.calls, 3, "{method:?}");
        assert_eq!(out.steps, 3, "{method:?}");
    }
}

#[repr(C)]
struct LastIterateProbe {
    calls: usize,
    iteration: usize,
    x: [f64; 2],
    grad_norm: f64,
}

unsafe extern "C" fn record_last_observer(
    user: *mut c_void,
    iteration: usize,
    x: *const f64,
    n: usize,
    _value: f64,
    grad_norm: f64,
    _step_length: f64,
) -> rgmin_observer_action_t {
    let probe = unsafe { &mut *(user as *mut LastIterateProbe) };
    let xs = unsafe { std::slice::from_raw_parts(x, n) };
    probe.calls += 1;
    probe.iteration = iteration;
    probe.x = [xs[0], xs[1]];
    probe.grad_norm = grad_norm;
    rgmin_observer_action_t::RGMIN_OBSERVER_CONTINUE
}

#[test]
fn c_one_shot_and_session_observers_see_the_converged_iterate() {
    for method in [
        rgmin_method_t::RGMIN_LBFGS,
        rgmin_method_t::RGMIN_BFGS,
        rgmin_method_t::RGMIN_BB,
        rgmin_method_t::RGMIN_FIRE,
        rgmin_method_t::RGMIN_FIRE2,
        rgmin_method_t::RGMIN_QUICKMIN,
        rgmin_method_t::RGMIN_DIIS,
        rgmin_method_t::RGMIN_ODE12R,
        rgmin_method_t::RGMIN_NEWTON_CG,
        rgmin_method_t::RGMIN_NEWTON_PCG,
        rgmin_method_t::RGMIN_GROMACS_STEEP,
        rgmin_method_t::RGMIN_GROMACS_CG,
    ] {
        let mut probe = LastIterateProbe {
            calls: 0,
            iteration: 0,
            x: [f64::NAN; 2],
            grad_norm: f64::NAN,
        };
        let ctrl = observed_ctrl(
            500,
            1e-6,
            record_last_observer,
            (&mut probe as *mut LastIterateProbe).cast(),
        );
        let mut x = [1.0, -0.5];
        let (status, out) = run_observed(&mut x, &ctrl, method);
        assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS, "{method:?}");
        assert_eq!(out.stop, rgmin_stop_t::RGMIN_STOP_TOLERANCE, "{method:?}");
        assert!(probe.calls > 0, "{method:?}");
        assert_eq!(probe.x, x, "{method:?}");
        assert_eq!(probe.grad_norm, out.grad_norm, "{method:?}");
        assert!(probe.grad_norm < 1e-6, "{method:?}");
    }
}

#[repr(C)]
struct StepLengthProbe {
    calls: usize,
    previous: [f64; 2],
    worst: f64,
}

unsafe extern "C" fn check_step_length_observer(
    user: *mut c_void,
    _iteration: usize,
    x: *const f64,
    n: usize,
    _value: f64,
    _grad_norm: f64,
    step_length: f64,
) -> rgmin_observer_action_t {
    let probe = unsafe { &mut *(user as *mut StepLengthProbe) };
    let xs = unsafe { std::slice::from_raw_parts(x, n) };
    let moved = ((xs[0] - probe.previous[0]).powi(2) + (xs[1] - probe.previous[1]).powi(2)).sqrt();
    let error = if step_length > 0.0 {
        (step_length - moved).abs() / moved.max(1.0)
    } else {
        f64::INFINITY
    };
    probe.worst = probe.worst.max(error);
    probe.calls += 1;
    probe.previous = [xs[0], xs[1]];
    rgmin_observer_action_t::RGMIN_OBSERVER_CONTINUE
}

#[test]
fn c_lbfgs_observer_receives_the_accepted_step_length() {
    let mut x = [1.0, -0.5];
    let mut probe = StepLengthProbe {
        calls: 0,
        previous: x,
        worst: 0.0,
    };
    let ctrl = observed_ctrl(
        64,
        1e-10,
        check_step_length_observer,
        (&mut probe as *mut StepLengthProbe).cast(),
    );
    let (status, out) = run_observed(&mut x, &ctrl, rgmin_method_t::RGMIN_LBFGS);
    assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS);
    assert_eq!(out.stop, rgmin_stop_t::RGMIN_STOP_TOLERANCE);
    assert!(probe.calls > 0);
    assert!(
        probe.worst <= 1e-12,
        "worst step length error {}",
        probe.worst
    );
}

#[test]
fn c_observer_stop_under_require_convergence_keeps_the_observer_stop() {
    let mut probe = ObserverProbe {
        calls: 0,
        projection: [[0.0; 2]; 8],
    };
    let mut ctrl = observed_ctrl(
        64,
        1e-16,
        stop_after_three_observer,
        (&mut probe as *mut ObserverProbe).cast(),
    );
    ctrl.require_convergence = 1;
    let mut x = [1.0, -0.5];
    let (status, out) = run_observed(&mut x, &ctrl, rgmin_method_t::RGMIN_LBFGS);
    assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS);
    assert_eq!(out.stop, rgmin_stop_t::RGMIN_STOP_OBSERVER);
    assert_eq!(out.converged, 0);
    assert_eq!(probe.calls, 3);
}

#[test]
fn c_eindir_entry_honours_the_observer() {
    let mut probe = ObserverProbe {
        calls: 0,
        projection: [[0.0; 2]; 8],
    };
    let ctrl = observed_ctrl(
        64,
        1e-16,
        stop_after_three_observer,
        (&mut probe as *mut ObserverProbe).cast(),
    );
    let objective = quadratic_objective();
    let stamp = eindir_core_abi_stamp();
    let mut x = [1.0, -0.5];
    let xt = unsafe { rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2) };
    let mut out = rgmin_report_t {
        value: 0.0,
        steps: 0,
        grad_norm: 0.0,
        stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
        converged: 0,
    };
    let status = unsafe {
        rgmin_minimize_eindir_opts_sized(
            &*objective,
            &stamp,
            xt,
            &ctrl,
            std::mem::size_of::<rgmin_control_t>(),
            rgmin_method_t::RGMIN_STEEPEST,
            0,
            0,
            &mut out,
        )
    };
    unsafe { rgmin_tensor_free(xt) };
    assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS);
    assert_eq!(out.stop, rgmin_stop_t::RGMIN_STOP_OBSERVER);
    assert_eq!(probe.calls, 3);
}

unsafe extern "C" fn nan_hess(
    _user: *mut c_void,
    _x: *const DLManagedTensorVersioned,
    h: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    unsafe { cap_out(h) }.fill(f64::NAN);
    rgmin_status_t::RGMIN_SUCCESS
}

/// A stationary point that the session cannot check for an unstable
/// direction is a failed call with a reason, not a met tolerance.
#[test]
fn step_hess_reports_a_failed_check_for_an_unstable_direction() {
    use rgmin::ffi::rgmin_solver_step_hess;
    let ctrl = rgmin_control_t {
        maxiter: 6,
        gtol: 1e-8,
        istep: 1.0,
        memory: 0,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    for method in [rgmin_method_t::RGMIN_NEWTON, rgmin_method_t::RGMIN_DOGLEG] {
        let mut x = [0.0; 6];
        let mut out = rgmin_report_t {
            value: 7.0,
            steps: 0,
            grad_norm: 0.0,
            stop: rgmin_stop_t::RGMIN_STOP_TOLERANCE,
            converged: 0,
        };
        let status = unsafe {
            let session = rgmin_solver_create(method, &ctrl, 6);
            assert!(!session.is_null(), "{method:?}");
            let xt = rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 6);
            let status = rgmin_solver_step_hess(
                session,
                Some(cap_eval),
                Some(cap_grad),
                Some(nan_hess),
                std::ptr::null_mut(),
                xt,
                &mut out,
            );
            rgmin_tensor_free(xt);
            rgmin_solver_free(session);
            status
        };
        assert_eq!(status, rgmin_status_t::RGMIN_INTERNAL_ERROR, "{method:?}");
        let message = unsafe { std::ffi::CStr::from_ptr(rgmin_last_error()) }
            .to_str()
            .expect("UTF-8");
        assert!(message.contains("not shown to be a minimum"), "{message}");
        assert_eq!((x, out.value, out.converged), ([0.0; 6], 7.0, 0));
    }
}

unsafe extern "C" fn claimed_hess(
    _user: *mut c_void,
    _x: *const DLManagedTensorVersioned,
    h: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let h = unsafe { cap_out(h) };
    h.fill(0.0);
    h[0] = -1e-2;
    h[3] = 1.0;
    rgmin_status_t::RGMIN_SUCCESS
}

/// `y^2 / 2` and a fixed force on `x` away from zero, below `gtol`, that
/// points back on one side only.
unsafe extern "C" fn uneven_fg(
    _user: *mut c_void,
    x: *const DLManagedTensorVersioned,
    value: *mut f64,
    g: *mut DLManagedTensorVersioned,
) -> rgmin_status_t {
    let (x, n) = unsafe { cpu_f64(x) };
    let x = unsafe { std::slice::from_raw_parts(x, n) };
    unsafe { *value = 0.5 * x[1] * x[1] };
    let g = unsafe { cap_out(g) };
    g[0] = if x[0] > 0.0 { -5e-4 } else { 0.0 };
    g[1] = x[1];
    rgmin_status_t::RGMIN_SUCCESS
}

/// A curvature that the force cannot settle is a met tolerance, and the
/// session gives the doubt.
#[test]
fn an_unresolved_curvature_is_readable() {
    use rgmin::ffi::{rgmin_solver_step_hess_fg, rgmin_solver_unresolved_curvature};
    let ctrl = rgmin_control_t {
        maxiter: 6,
        gtol: 1e-3,
        istep: 0.2,
        memory: 0,
        maxmove: 0.0,
        noise_eps: 0.0,
        noise_c: 0.0,
        require_convergence: 0,
        noise_eps_f: 0.0,
        observer: None,
        observer_user: std::ptr::null_mut(),
    };
    let (mut hessian, mut measured, mut error) = (7.0, 7.0, 7.0);
    let mut read = |session| unsafe {
        let found =
            rgmin_solver_unresolved_curvature(session, &mut hessian, &mut measured, &mut error);
        (found, hessian, measured, error)
    };
    assert_eq!(read(std::ptr::null_mut()), (0, 7.0, 7.0, 7.0));
    for method in [rgmin_method_t::RGMIN_NEWTON, rgmin_method_t::RGMIN_DOGLEG] {
        let session = unsafe { rgmin_solver_create(method, &ctrl, 2) };
        assert!(!session.is_null(), "{method:?}");
        let mut x = [0.0; 2];
        let mut out = rgmin_report_t {
            value: 0.0,
            steps: 0,
            grad_norm: 0.0,
            stop: rgmin_stop_t::RGMIN_STOP_BUDGET,
            converged: 0,
        };
        let status = unsafe {
            let xt = rgmin_tensor_borrow_cpu_f64(x.as_mut_ptr(), 2);
            let status = rgmin_solver_step_hess_fg(
                session,
                Some(uneven_fg),
                Some(claimed_hess),
                std::ptr::null_mut(),
                xt,
                &mut out,
            );
            rgmin_tensor_free(xt);
            status
        };
        assert_eq!(status, rgmin_status_t::RGMIN_SUCCESS, "{method:?}");
        assert_eq!(out.stop, rgmin_stop_t::RGMIN_STOP_TOLERANCE, "{method:?}");
        let (found, hessian, measured, error) = read(session);
        assert_eq!((found, hessian), (1, -1e-2), "{method:?}");
        assert!(measured.abs() <= error, "{method:?}: {measured} {error}");
        unsafe { rgmin_solver_free(session) };
    }
}
