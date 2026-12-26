//! The Fortran module's ABI minor is the minor in include/rgmin.h.

use std::fs;
use std::mem::{align_of, offset_of, size_of};
use std::path::PathBuf;

fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn header_minor() -> u32 {
    let header = fs::read_to_string(manifest_dir().join("include/rgmin.h")).expect("header");
    header
        .lines()
        .find_map(|line| {
            let rest = line
                .trim()
                .strip_prefix("#define RGMIN_ABI_VERSION_MINOR ")?;
            rest.parse().ok()
        })
        .expect("RGMIN_ABI_VERSION_MINOR")
}

fn module_minor() -> u32 {
    let source =
        fs::read_to_string(manifest_dir().join("fortran/rgmin_ffi.f90")).expect("fortran module");
    source
        .lines()
        .find_map(|line| {
            let rest = line.trim().strip_prefix(
                "integer(c_int32_t), parameter, public :: RGMIN_ABI_VERSION_MINOR = ",
            )?;
            let digits = rest.split('_').next()?;
            digits.parse().ok()
        })
        .expect("fortran RGMIN_ABI_VERSION_MINOR")
}

fn fortran_sources() -> String {
    let mut text = String::new();
    for entry in fs::read_dir(manifest_dir().join("fortran")).expect("fortran directory") {
        let path = entry.expect("fortran entry").path();
        if path.extension().and_then(|ext| ext.to_str()) == Some("f90") {
            text.push_str(&fs::read_to_string(&path).expect("fortran source"));
            text.push('\n');
        }
    }
    text
}

const INLINES: &[&str] = &[
    "rgmin_control_default",
    "rgmin_minimize",
    "rgmin_minimize_opts",
    "rgmin_minimize_hess",
    "rgmin_minimize_hess_opts",
    "rgmin_minimize_eindir",
    "rgmin_minimize_eindir_opts",
    "rgmin_solver_create",
    "rgmin_minimize_scg",
    "rgmin_minimize_scg_with_options",
    "rgmin_minimize_rlbfgs",
    "rgmin_minimize_hvp",
    "rgmin_minimize_hvp_opts",
    "rgmin_minimize_hvp_precond",
];

#[test]
fn fortran_module_minor_matches_the_header() {
    assert_eq!(
        module_minor(),
        header_minor(),
        "fortran/rgmin_ffi.f90 hardcodes a minor that is not the header"
    );
}

#[test]
fn fortran_smoke_reads_the_header_minor() {
    let minor = header_minor();
    let script =
        fs::read_to_string(manifest_dir().join("ci/fortran_abi.sh")).expect("fortran abi script");
    assert!(
        script.contains("#define RGMIN_ABI_VERSION_MINOR"),
        "ci/fortran_abi.sh does not read include/rgmin.h (minor {minor})"
    );
    let smoke: Vec<_> = script
        .lines()
        .filter(|line| line.contains("stamp%abi_minor") && line.contains("${abi_minor}"))
        .collect();
    assert_eq!(smoke.len(), 1, "{smoke:?}");
}

#[test]
fn every_baseline_name_has_a_fortran_binding() {
    let source = fortran_sources();
    let baseline =
        fs::read_to_string(manifest_dir().join("scripts/abi_baseline.txt")).expect("abi baseline");
    let mut missing = Vec::new();
    for line in baseline.lines() {
        let name = line.trim();
        if name.is_empty() || name.starts_with('#') {
            continue;
        }
        if INLINES.contains(&name) {
            let procedure = format!("function {name}(");
            let subroutine = format!("subroutine {name}(");
            let bound = format!("bind(C, name=\"{name}\")");
            if (!source.contains(&procedure) && !source.contains(&subroutine))
                || source.contains(&bound)
            {
                missing.push(name.to_string());
            }
        } else if !source.contains(&format!("bind(C, name=\"{name}\")")) {
            missing.push(name.to_string());
        }
    }
    assert!(
        missing.is_empty(),
        "baseline names without a Fortran binding: {missing:?}"
    );
}

#[test]
fn eindir_stamp_layout_matches_the_fortran_record() {
    use eindir_core::ffi::eindir_abi_stamp_t;
    assert!(offset_of!(eindir_abi_stamp_t, abi_major) < offset_of!(eindir_abi_stamp_t, abi_minor));
    assert!(
        offset_of!(eindir_abi_stamp_t, abi_minor)
            < offset_of!(eindir_abi_stamp_t, objective_layout)
    );
    assert!(
        offset_of!(eindir_abi_stamp_t, objective_layout)
            < offset_of!(eindir_abi_stamp_t, objective_size)
    );
    assert!(
        offset_of!(eindir_abi_stamp_t, objective_size)
            < offset_of!(eindir_abi_stamp_t, objective_align)
    );
    assert!(
        offset_of!(eindir_abi_stamp_t, objective_align)
            < offset_of!(eindir_abi_stamp_t, dlpack_major)
    );
    assert!(
        offset_of!(eindir_abi_stamp_t, dlpack_major) < offset_of!(eindir_abi_stamp_t, dlpack_minor)
    );
    assert!(
        offset_of!(eindir_abi_stamp_t, dlpack_minor) < offset_of!(eindir_abi_stamp_t, features)
    );
    if cfg!(target_pointer_width = "64") {
        assert_eq!(offset_of!(eindir_abi_stamp_t, abi_major), 0);
        assert_eq!(offset_of!(eindir_abi_stamp_t, abi_minor), 4);
        assert_eq!(offset_of!(eindir_abi_stamp_t, objective_layout), 8);
        assert_eq!(offset_of!(eindir_abi_stamp_t, objective_size), 16);
        assert_eq!(offset_of!(eindir_abi_stamp_t, objective_align), 24);
        assert_eq!(offset_of!(eindir_abi_stamp_t, dlpack_major), 32);
        assert_eq!(offset_of!(eindir_abi_stamp_t, dlpack_minor), 36);
        assert_eq!(offset_of!(eindir_abi_stamp_t, features), 40);
        assert_eq!(size_of::<eindir_abi_stamp_t>(), 48);
        assert_eq!(align_of::<eindir_abi_stamp_t>(), 8);
    }
}
