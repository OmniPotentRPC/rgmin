//! Presence-aware overlay of an `rgconf` `OptimizerPatch`.
//!
//! Scalar schema defaults (`maxIterations = 1000`, force tolerance
//! `0.01`, `LbfgsConfig.memory = 20`, `maxAtomMoveAngstrom = 0.2`) are
//! not copied. A field is written only when its `Opt*` union is
//! `value`. `unset`, and a pointer that was never set, leave the
//! caller's [`Control`] and [`Method`] alone.
//!
//! `lbfgs` and `lbfgsLineSearch` select [`Method::Lbfgs`] and keep the
//! pair count already stored there (otherwise 10). `fire` / `fire2`
//! select [`FireKind::V1`] / [`FireKind::V2`]. `cg` selects
//! Polak-Ribiere. `quickMin`, `steepestDescent`, and `ode12r` select
//! those methods. `rtr`, `samm`, `spectralCg`, `boxLbfgsB`,
//! `projectedGradient`, `highsLpQp`, and `prfo` have no [`Method`]
//! variant.
//!
//! `maxAtomMoveAngstrom` is [`Control::maxmove`]. Convergence writes
//! `gtol`, [`StopNorm`], `etol`, the noise floor, `maxiter`, and
//! `max_evals`. `lbfgs.memory` writes the pair count when the method
//! is L-BFGS. `fire.timeStepFs`, `quickMin.timeStepFs`, `sd.alpha`,
//! and `ode12r.initialStep` share [`Control::istep`], and a later
//! group wins. `stepToleranceAngstrom`, `requirePositiveCurvature`,
//! and the other L-BFGS, FIRE, CG, and ODE scalars have no slot on
//! [`Control`] or [`Method`] and are not written.
//!
//! `rmsAtom` is not [`StopNorm::Rms`]. That stop divides by `sqrt(n)`
//! of the gradient, which is `rmsComponent`.

use capnp::message::ReaderOptions;
use capnp::serialize;

use crate::{Conjugacy, Control, FireKind, Method, NoiseFloor, Restart, StopNorm};

/// Generated readers for `common.capnp`.
pub use rgconf::common_capnp;
/// Generated readers for `convergence.capnp`.
pub use rgconf::convergence_capnp;
/// Generated readers for `optimizer.capnp`.
pub use rgconf::optimizer_capnp;

use thiserror::Error;

/// Failure while reading or applying an `rgconf` patch.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ConfError {
    /// The framed message could not be decoded.
    #[error("capnp decode error: {0}")]
    Capnp(#[from] capnp::Error),
    /// An enum or union discriminant is outside the compiled schema.
    #[error("capnp value not in schema: {0}")]
    NotInSchema(#[from] capnp::NotInSchema),
    /// `OptimizerMethod` has no [`Method`] variant.
    ///
    /// The names are `rtr`, `samm`, `spectralCg`, `boxLbfgsB`,
    /// `projectedGradient`, `highsLpQp`, and `prfo`. `variableMetric`
    /// uses the same error: FIRE has no third integrator here.
    #[error("unsupported optimizer method `{0}`")]
    UnsupportedMethod(&'static str),
    /// `ForceNorm` has no [`StopNorm`] variant.
    #[error("unsupported convergence norm `{0}`")]
    UnsupportedNorm(&'static str),
}

/// Overlay `patch` onto `control`.
///
/// An `unset` arm is left untouched.
///
/// # Errors
///
/// Returns [`ConfError::Capnp`] or [`ConfError::NotInSchema`] when a
/// pointer or enumerant cannot be read, and [`ConfError::UnsupportedNorm`]
/// for `rmsAtom`.
pub fn apply_convergence_patch(
    control: &mut Control,
    patch: convergence_capnp::convergence_patch::Reader<'_>,
) -> Result<(), ConfError> {
    if let Some(value) = opt_f64(patch.get_force_tolerance_ev_per_angstrom()?)? {
        control.gtol = value;
    }
    if let Some(norm) = opt_force_norm(patch.get_norm()?)? {
        control.stop_norm = map_stop_norm(norm)?;
    }
    if let Some(value) = opt_f64(patch.get_energy_tolerance_ev()?)? {
        control.etol = Some(value);
    }
    if let Some(value) = opt_f64(patch.get_gradient_noise_floor_ev_per_angstrom()?)? {
        control.noise_floor = if value.is_finite() && value > 0.0 {
            Some(match control.noise_floor {
                Some(floor) => floor.with_eps_g(value),
                None => NoiseFloor::new(value),
            })
        } else {
            None
        };
    }
    if let Some(value) = opt_u32(patch.get_max_iterations()?)? {
        control.maxiter = as_usize(value);
    }
    if let Some(value) = opt_u32(patch.get_max_force_calls()?)? {
        control.max_evals = if value == 0 {
            None
        } else {
            Some(as_usize(value))
        };
    }
    Ok(())
}

/// Overlay `patch` onto the caller's `control` and `method`.
///
/// `method` is replaced only when that arm is `value`. An unsupported
/// method returns before either value changes.
///
/// # Errors
///
/// Returns [`ConfError::UnsupportedMethod`] for the methods named on
/// [`ConfError`], [`ConfError::UnsupportedNorm`] for `rmsAtom`, and the
/// decode errors of [`apply_convergence_patch`].
pub fn apply_optimizer_patch(
    control: &mut Control,
    method: &mut Method,
    patch: optimizer_capnp::optimizer_patch::Reader<'_>,
) -> Result<(), ConfError> {
    let method_locked = if let Some(kind) = opt_method(patch.get_method()?)? {
        install_method(method, kind)?;
        true
    } else {
        false
    };
    if let Some(value) = opt_f64(patch.get_max_atom_move_angstrom()?)? {
        control.maxmove = Some(value);
    }
    apply_convergence_patch(control, patch.get_convergence()?)?;
    apply_lbfgs_patch(method, patch.get_lbfgs()?)?;
    apply_fire_patch(control, method, patch.get_fire()?, method_locked)?;
    apply_cg_patch(method, patch.get_cg()?, method_locked)?;
    apply_quick_min_patch(control, patch.get_quick_min()?)?;
    apply_sd_patch(control, method, patch.get_sd()?, method_locked)?;
    apply_ode12r_patch(control, patch.get_ode12r()?)?;
    Ok(())
}

/// Read one framed `OptimizerPatch` and overlay it.
///
/// `bytes` is the buffer from `capnp::serialize::write_message`.
/// `ReaderOptions::new` is the capnp default: 8 Mi words and nesting 64.
///
/// # Errors
///
/// Same as [`apply_optimizer_patch`]. An empty or truncated frame is
/// [`ConfError::Capnp`].
pub fn apply_optimizer_patch_bytes(
    control: &mut Control,
    method: &mut Method,
    bytes: &[u8],
) -> Result<(), ConfError> {
    let mut bytes = bytes;
    let message = serialize::read_message(&mut bytes, ReaderOptions::new())?;
    let patch = message.get_root::<optimizer_capnp::optimizer_patch::Reader<'_>>()?;
    apply_optimizer_patch(control, method, patch)
}

fn install_method(
    method: &mut Method,
    kind: optimizer_capnp::OptimizerMethod,
) -> Result<(), ConfError> {
    let memory = match &*method {
        Method::Lbfgs { memory } => *memory,
        _ => 10,
    };
    *method = match kind {
        optimizer_capnp::OptimizerMethod::Lbfgs
        | optimizer_capnp::OptimizerMethod::LbfgsLineSearch => Method::Lbfgs { memory },
        optimizer_capnp::OptimizerMethod::Fire => Method::fire(FireKind::V1),
        optimizer_capnp::OptimizerMethod::Fire2 => Method::fire(FireKind::V2),
        optimizer_capnp::OptimizerMethod::Cg => Method::polak_ribiere(),
        optimizer_capnp::OptimizerMethod::QuickMin => Method::QuickMin,
        optimizer_capnp::OptimizerMethod::SteepestDescent => Method::Steepest,
        optimizer_capnp::OptimizerMethod::Ode12r => Method::Ode12r,
        optimizer_capnp::OptimizerMethod::Rtr => {
            return Err(ConfError::UnsupportedMethod("rtr"));
        }
        optimizer_capnp::OptimizerMethod::Samm => {
            return Err(ConfError::UnsupportedMethod("samm"));
        }
        optimizer_capnp::OptimizerMethod::SpectralCg => {
            return Err(ConfError::UnsupportedMethod("spectralCg"));
        }
        optimizer_capnp::OptimizerMethod::BoxLbfgsB => {
            return Err(ConfError::UnsupportedMethod("boxLbfgsB"));
        }
        optimizer_capnp::OptimizerMethod::ProjectedGradient => {
            return Err(ConfError::UnsupportedMethod("projectedGradient"));
        }
        optimizer_capnp::OptimizerMethod::HighsLpQp => {
            return Err(ConfError::UnsupportedMethod("highsLpQp"));
        }
        optimizer_capnp::OptimizerMethod::Prfo => {
            return Err(ConfError::UnsupportedMethod("prfo"));
        }
    };
    Ok(())
}

fn map_stop_norm(norm: convergence_capnp::ForceNorm) -> Result<StopNorm, ConfError> {
    match norm {
        convergence_capnp::ForceNorm::MaxAtomL2 => Ok(StopNorm::MaxAtom),
        convergence_capnp::ForceNorm::L2Euclidean => Ok(StopNorm::Two),
        convergence_capnp::ForceNorm::RmsComponent => Ok(StopNorm::Rms),
        convergence_capnp::ForceNorm::MaxComponentLinf => Ok(StopNorm::Inf),
        convergence_capnp::ForceNorm::RmsAtom => Err(ConfError::UnsupportedNorm("rmsAtom")),
    }
}

fn apply_lbfgs_patch(
    method: &mut Method,
    patch: optimizer_capnp::lbfgs_patch::Reader<'_>,
) -> Result<(), ConfError> {
    if let Some(memory) = opt_u32(patch.get_memory()?)?
        && let Method::Lbfgs { memory: slot } = method
    {
        *slot = as_usize(memory);
    }
    Ok(())
}

fn apply_fire_patch(
    control: &mut Control,
    method: &mut Method,
    patch: optimizer_capnp::fire_patch::Reader<'_>,
    method_locked: bool,
) -> Result<(), ConfError> {
    if let Some(dt) = opt_f64(patch.get_time_step_fs()?)? {
        control.istep = dt;
    }
    if let Some(variant) = opt_fire_variant(patch.get_variant()?)? {
        let kind = match variant {
            optimizer_capnp::FireVariant::BitzekStandard => FireKind::V1,
            optimizer_capnp::FireVariant::GuenoleFire2 => FireKind::V2,
            optimizer_capnp::FireVariant::VariableMetric => {
                return Err(ConfError::UnsupportedMethod("variableMetric"));
            }
        };
        let update = matches!(method, Method::Fire { .. }) || !method_locked;
        if update {
            if let Method::Fire { kind: slot } = method {
                *slot = kind;
            } else {
                *method = Method::fire(kind);
            }
        }
    }
    Ok(())
}

fn apply_cg_patch(
    method: &mut Method,
    patch: optimizer_capnp::cg_patch::Reader<'_>,
    method_locked: bool,
) -> Result<(), ConfError> {
    if let Some(formula) = opt_cg_formula(patch.get_formula()?)? {
        let conjugacy = map_conjugacy(formula);
        if matches!(method, Method::Nlcg { .. }) {
            if let Method::Nlcg {
                conjugacy: slot, ..
            } = method
            {
                *slot = conjugacy;
            }
        } else if !method_locked {
            *method = Method::nlcg(conjugacy);
        }
    }
    if let Some(threshold) = opt_f64(patch.get_restart_threshold()?)? {
        let restart = Restart::njws_at(threshold);
        if matches!(method, Method::Nlcg { .. }) {
            if let Method::Nlcg { restart: slot, .. } = method {
                *slot = restart;
            }
        } else if !method_locked {
            *method = Method::nlcg_with_restart(Conjugacy::PolakRibiere, restart);
        }
    }
    Ok(())
}

fn apply_quick_min_patch(
    control: &mut Control,
    patch: optimizer_capnp::quick_min_patch::Reader<'_>,
) -> Result<(), ConfError> {
    if let Some(dt) = opt_f64(patch.get_time_step_fs()?)? {
        control.istep = dt;
    }
    Ok(())
}

fn apply_sd_patch(
    control: &mut Control,
    method: &mut Method,
    patch: optimizer_capnp::sd_patch::Reader<'_>,
    method_locked: bool,
) -> Result<(), ConfError> {
    if let Some(alpha) = opt_f64(patch.get_alpha()?)? {
        control.istep = alpha;
    }
    if let Some(two_point) = opt_bool(patch.get_two_point_barzilai_borwein()?)? {
        if two_point {
            let switch = matches!(method, Method::Steepest | Method::Bb) || !method_locked;
            if switch {
                *method = Method::Bb;
            }
        } else if matches!(method, Method::Bb) {
            *method = Method::Steepest;
        }
    }
    Ok(())
}

fn apply_ode12r_patch(
    control: &mut Control,
    patch: optimizer_capnp::ode12r_patch::Reader<'_>,
) -> Result<(), ConfError> {
    if let Some(step) = opt_f64(patch.get_initial_step()?)? {
        control.istep = step;
    }
    Ok(())
}

fn map_conjugacy(formula: optimizer_capnp::CgUpdateFormula) -> Conjugacy {
    match formula {
        optimizer_capnp::CgUpdateFormula::PolakRibierePolyak => Conjugacy::PolakRibiere,
        optimizer_capnp::CgUpdateFormula::FletcherReeves => Conjugacy::FletcherReeves,
        optimizer_capnp::CgUpdateFormula::HestenesStiefel => Conjugacy::HestenesStiefel,
        optimizer_capnp::CgUpdateFormula::HagerZhang => Conjugacy::HagerZhang,
        optimizer_capnp::CgUpdateFormula::LiuStorey => Conjugacy::LiuStorey,
        optimizer_capnp::CgUpdateFormula::DaiYuan => Conjugacy::DaiYuan,
    }
}

fn as_usize(value: u32) -> usize {
    usize::try_from(value).unwrap_or(usize::MAX)
}

fn opt_f64(reader: common_capnp::opt_float64::Reader<'_>) -> Result<Option<f64>, ConfError> {
    Ok(match reader.which()? {
        common_capnp::opt_float64::Which::Unset(()) => None,
        common_capnp::opt_float64::Which::Value(value) => Some(value),
    })
}

fn opt_u32(reader: common_capnp::opt_u_int32::Reader<'_>) -> Result<Option<u32>, ConfError> {
    Ok(match reader.which()? {
        common_capnp::opt_u_int32::Which::Unset(()) => None,
        common_capnp::opt_u_int32::Which::Value(value) => Some(value),
    })
}

fn opt_bool(reader: common_capnp::opt_bool::Reader<'_>) -> Result<Option<bool>, ConfError> {
    Ok(match reader.which()? {
        common_capnp::opt_bool::Which::Unset(()) => None,
        common_capnp::opt_bool::Which::Value(value) => Some(value),
    })
}

fn opt_method(
    reader: optimizer_capnp::opt_optimizer_method::Reader<'_>,
) -> Result<Option<optimizer_capnp::OptimizerMethod>, ConfError> {
    match reader.which()? {
        optimizer_capnp::opt_optimizer_method::Which::Unset(()) => Ok(None),
        optimizer_capnp::opt_optimizer_method::Which::Value(value) => Ok(Some(value?)),
    }
}

fn opt_force_norm(
    reader: convergence_capnp::opt_force_norm::Reader<'_>,
) -> Result<Option<convergence_capnp::ForceNorm>, ConfError> {
    match reader.which()? {
        convergence_capnp::opt_force_norm::Which::Unset(()) => Ok(None),
        convergence_capnp::opt_force_norm::Which::Value(value) => Ok(Some(value?)),
    }
}

fn opt_fire_variant(
    reader: optimizer_capnp::opt_fire_variant::Reader<'_>,
) -> Result<Option<optimizer_capnp::FireVariant>, ConfError> {
    match reader.which()? {
        optimizer_capnp::opt_fire_variant::Which::Unset(()) => Ok(None),
        optimizer_capnp::opt_fire_variant::Which::Value(value) => Ok(Some(value?)),
    }
}

fn opt_cg_formula(
    reader: optimizer_capnp::opt_cg_update_formula::Reader<'_>,
) -> Result<Option<optimizer_capnp::CgUpdateFormula>, ConfError> {
    match reader.which()? {
        optimizer_capnp::opt_cg_update_formula::Which::Unset(()) => Ok(None),
        optimizer_capnp::opt_cg_update_formula::Which::Value(value) => Ok(Some(value?)),
    }
}

#[cfg(test)]
mod tests {
    use super::{ConfError, apply_optimizer_patch_bytes};
    use crate::{Control, FireKind, Method, StopNorm};

    use capnp::message::Builder;
    use capnp::serialize;

    fn framed(fill: impl FnOnce(super::optimizer_capnp::optimizer_patch::Builder<'_>)) -> Vec<u8> {
        let mut message = Builder::new_default();
        let patch = message.init_root::<super::optimizer_capnp::optimizer_patch::Builder<'_>>();
        fill(patch);
        let mut bytes = Vec::new();
        serialize::write_message(&mut bytes, &message).expect("encode OptimizerPatch");
        bytes
    }

    fn apply(bytes: &[u8]) -> (Control, Method) {
        let mut control = Control::default();
        let mut method = Method::lbfgs();
        apply_optimizer_patch_bytes(&mut control, &mut method, bytes).expect("apply patch");
        (control, method)
    }

    #[test]
    fn empty_optimizer_patch_keeps_rgmin_defaults() {
        let (control, method) = apply(&framed(|_| {}));
        assert_eq!(control.gtol, 1e-5);
        assert_eq!(control.istep, 1.0);
        assert_eq!(control.maxiter, 100);
        assert_eq!(control.stop_norm, StopNorm::Two);
        assert_eq!(control.maxmove, None);
        assert_eq!(method, Method::lbfgs());

        let (control, method) = apply(&framed(|mut patch| {
            let mut conv = patch.reborrow().init_convergence();
            conv.reborrow()
                .init_force_tolerance_ev_per_angstrom()
                .set_unset(());
            conv.reborrow().init_max_iterations().set_unset(());
            conv.reborrow().init_norm().set_unset(());
            patch.reborrow().init_max_atom_move_angstrom().set_unset(());
            patch.reborrow().init_method().set_unset(());
            patch.reborrow().init_lbfgs().init_memory().set_unset(());
        }));
        assert_eq!(control.gtol, 1e-5);
        assert_eq!(control.istep, 1.0);
        assert_eq!(control.maxiter, 100);
        assert_eq!(control.stop_norm, StopNorm::Two);
        assert_eq!(method, Method::lbfgs());
    }

    #[test]
    fn populated_optimizer_patch_overrides_set_fields() {
        let (control, method) = apply(&framed(|mut patch| {
            let mut conv = patch.reborrow().init_convergence();
            conv.reborrow().init_max_iterations().set_value(40);
            conv.reborrow()
                .init_force_tolerance_ev_per_angstrom()
                .set_value(1.0e-3);
            conv.reborrow()
                .init_norm()
                .set_value(super::convergence_capnp::ForceNorm::MaxAtomL2);
            patch
                .reborrow()
                .init_max_atom_move_angstrom()
                .set_value(0.05);
            patch.reborrow().init_lbfgs().init_memory().set_value(7);
            patch
                .reborrow()
                .init_method()
                .set_value(super::optimizer_capnp::OptimizerMethod::Fire2);
        }));
        assert_eq!(control.maxiter, 40);
        assert_eq!(control.gtol, 1.0e-3);
        assert_eq!(control.stop_norm, StopNorm::MaxAtom);
        assert_eq!(control.maxmove, Some(0.05));
        assert_eq!(control.istep, 1.0);
        // Fire has no pair count, so `lbfgs.memory` in this message does not stick.
        assert_eq!(method, Method::fire(FireKind::V2));

        let (control, method) = apply(&framed(|mut patch| {
            patch.reborrow().init_lbfgs().init_memory().set_value(7);
        }));
        assert_eq!(method, Method::lbfgs_with_memory(7));
        assert_eq!(control.gtol, 1e-5);
        assert_eq!(control.istep, 1.0);
        assert_eq!(control.maxiter, 100);
        assert_eq!(control.stop_norm, StopNorm::Two);

        let (_, method) = apply(&framed(|mut patch| {
            patch
                .reborrow()
                .init_method()
                .set_value(super::optimizer_capnp::OptimizerMethod::LbfgsLineSearch);
            patch.reborrow().init_lbfgs().init_memory().set_value(4);
        }));
        assert_eq!(method, Method::lbfgs_with_memory(4));
    }

    #[test]
    fn unsupported_methods_are_rejected() {
        let cases = [
            (super::optimizer_capnp::OptimizerMethod::Rtr, "rtr"),
            (super::optimizer_capnp::OptimizerMethod::Samm, "samm"),
            (
                super::optimizer_capnp::OptimizerMethod::SpectralCg,
                "spectralCg",
            ),
            (
                super::optimizer_capnp::OptimizerMethod::BoxLbfgsB,
                "boxLbfgsB",
            ),
            (
                super::optimizer_capnp::OptimizerMethod::ProjectedGradient,
                "projectedGradient",
            ),
            (
                super::optimizer_capnp::OptimizerMethod::HighsLpQp,
                "highsLpQp",
            ),
            (super::optimizer_capnp::OptimizerMethod::Prfo, "prfo"),
        ];
        for (kind, name) in cases {
            let bytes = framed(|mut patch| {
                patch.reborrow().init_method().set_value(kind);
                patch
                    .reborrow()
                    .init_convergence()
                    .init_max_iterations()
                    .set_value(3);
            });
            let mut control = Control::default();
            let mut method = Method::lbfgs();
            let err =
                apply_optimizer_patch_bytes(&mut control, &mut method, &bytes).expect_err(name);
            assert!(
                matches!(err, ConfError::UnsupportedMethod(got) if got == name),
                "{name}: {err:?}"
            );
            assert_eq!(control.maxiter, 100);
            assert_eq!(control.gtol, 1e-5);
            assert_eq!(method, Method::lbfgs());
        }
    }
}
