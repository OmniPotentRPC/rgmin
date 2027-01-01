//! Matrix-free lowest eigenpair of a symmetric Hessian action.
//!
//! IRC kick and the `lambda_min` sign check need one extremal pair,
//! not a full ELPA / SLATE spectrum. Dispatch is a closed
//! [`EigensolverKind`]: Lanczos, Rayleigh-Ritz, Jacobi-Davidson,
//! LOBPCG, and the Jónsson dimer with Heyden plane rotations run
//! here; PRIMME `dprimme` runs when the `primme` feature links
//! libprimme; SLEPc EPS runs when the `slepc` feature links PETSc/SLEPc;
//! every other named backend fail-closes with
//! [`Error::EigenUnavailable`]. Integers match `schema/eigen.capnp`.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::dlaf_kind::DlaFutureParams;
use crate::eigenexa_kind::EigenExaParams;
use crate::error::{Error, Result};
use crate::hvp::HessianVector;
use crate::slepc_kind::SlepcParams;
use crate::vecops::{Dot2, axpy, dot, nrm2};

/// Cutoff used by gpr_optim `kMinDistributedSymmetricEigenOrder`.
/// Dense distributed backends (ELPA, SLATE) sit at or above this.
pub const DENSE_EIGEN_CUTOFF: usize = 512;

/// Closed eigensolver tag. Ordinals match `schema/eigen.capnp`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EigensolverKind {
    /// Lanczos + tiny Jacobi on the tridiagonal. Default IRC kick.
    Lanczos = 0,
    /// Residual-expanded Rayleigh-Ritz (gpr_optim `lowestEigenpairRayleighRitz`).
    RayleighRitz = 1,
    /// Jacobi-Davidson correction, matrix-free inner CG
    /// (Davidson 1975, Sleijpen-Van der Vorst 1996).
    JacobiDavidson = 2,
    /// LOBPCG, nev = 1 (Knyazev 2001).
    Lobpcg = 3,
    /// PRIMME `dprimme`. Linked with the `primme` feature when libprimme is present.
    Primme = 4,
    /// SLEPc EPS. Linked with the `slepc` feature when PETSc/SLEPc are present.
    Slepc = 5,
    /// ChASE Chebyshev filter on assembled dense H. Linked with the `chase` feature when libchase is present.
    Chase = 6,
    /// ELPA dense distributed. Not linked.
    Elpa = 7,
    /// ELPA2 GPU. Not linked.
    Elpa2 = 8,
    /// SLATE heev. Not linked.
    Slate = 9,
    /// MAGMA syev. Not linked.
    Magma = 10,
    /// cuSOLVER dense / batched. Not linked.
    Cusolver = 11,
    /// DLA-Future partial spectrum. `begin` fixed at 0. Not linked.
    DlaFuture = 12,
    /// EigenExa. Full spectrum only. Not linked.
    EigenExa = 13,
    /// Jónsson dimer with Heyden plane rotations. Linked. Matrix-free.
    Dimer = 14,
    /// libkrylov Davidson / JD. Linked with the `libkrylov` feature when
    /// libkrylov is present. Matrix-free Hessian-vector only.
    Libkrylov = 15,
}

impl EigensolverKind {
    /// Schema / C ABI name. Never a free-form string key.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Lanczos => "lanczos",
            Self::RayleighRitz => "rayleighRitz",
            Self::JacobiDavidson => "jacobiDavidson",
            Self::Lobpcg => "lobpcg",
            Self::Primme => "primme",
            Self::Slepc => "slepc",
            Self::Chase => "chase",
            Self::Elpa => "elpa",
            Self::Elpa2 => "elpa2",
            Self::Slate => "slate",
            Self::Magma => "magma",
            Self::Cusolver => "cusolver",
            Self::DlaFuture => "dlaFuture",
            Self::EigenExa => "eigenExa",
            Self::Dimer => "dimer",
            Self::Libkrylov => "libkrylov",
        }
    }

    /// Built into this crate. Unlinked kinds return [`Error::EigenUnavailable`].
    pub const fn is_linked(self) -> bool {
        matches!(
            self,
            Self::Lanczos | Self::RayleighRitz | Self::JacobiDavidson | Self::Lobpcg | Self::Dimer
        ) || (cfg!(rgmin_has_primme) && matches!(self, Self::Primme))
            || (cfg!(rgmin_has_slepc) && matches!(self, Self::Slepc))
            || (cfg!(rgmin_has_chase) && matches!(self, Self::Chase))
            || (cfg!(rgmin_has_libkrylov) && matches!(self, Self::Libkrylov))
    }

    /// Works from Hessian actions, no assembled matrix.
    pub const fn is_matrix_free(self) -> bool {
        matches!(
            self,
            Self::Lanczos
                | Self::RayleighRitz
                | Self::JacobiDavidson
                | Self::Lobpcg
                | Self::Primme
                | Self::Slepc
                | Self::Dimer
                | Self::Libkrylov
        )
    }

    /// Decode a schema / C ordinal. Unknown integers are `None`.
    pub const fn from_ordinal(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Lanczos),
            1 => Some(Self::RayleighRitz),
            2 => Some(Self::JacobiDavidson),
            3 => Some(Self::Lobpcg),
            4 => Some(Self::Primme),
            5 => Some(Self::Slepc),
            6 => Some(Self::Chase),
            7 => Some(Self::Elpa),
            8 => Some(Self::Elpa2),
            9 => Some(Self::Slate),
            10 => Some(Self::Magma),
            11 => Some(Self::Cusolver),
            12 => Some(Self::DlaFuture),
            13 => Some(Self::EigenExa),
            14 => Some(Self::Dimer),
            15 => Some(Self::Libkrylov),
            _ => None,
        }
    }
}

/// Typed parameters for [`lowest_mode`]. No string fields.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EigenParams {
    /// Which backend.
    pub kind: EigensolverKind,
    /// Extremal pairs requested. The IRC kick uses 1.
    pub nev: usize,
    /// Krylov / subspace cap. 0 selects `min(n, 12)`.
    pub krylov: usize,
    /// Outer iterations. 0 selects `n`.
    pub max_iter: usize,
    /// Residual tolerance. Non-positive selects `1e-8`. Lanczos builds its
    /// whole Krylov space and applies it only to [`LowestMode::converged`].
    pub tol: f64,
    /// ChASE filter degree. 0 selects 20 with per-vector optimization.
    pub degree: usize,
    /// ChASE search-space extra (`nex`). 0 selects `max(8, ceil(0.2 * nev))`.
    pub extra: usize,
}

with_setters!(EigenParams {
    with_kind => kind: val EigensolverKind,
    with_nev => nev: val usize,
    with_krylov => krylov: val usize,
    with_max_iter => max_iter: val usize,
    with_tol => tol: val f64,
    with_degree => degree: val usize,
    with_extra => extra: val usize,
});

impl Default for EigenParams {
    fn default() -> Self {
        Self {
            kind: EigensolverKind::Lanczos,
            nev: 1,
            krylov: 0,
            max_iter: 0,
            tol: 0.0,
            degree: 0,
            extra: 0,
        }
    }
}

impl EigenParams {
    fn krylov_dim(self, n: usize) -> usize {
        let k = if self.krylov == 0 {
            12.min(n)
        } else {
            self.krylov
        };
        k.clamp(1, n.max(1))
    }

    fn tolerance(self) -> f64 {
        if self.tol > 0.0 { self.tol } else { 1e-8 }
    }

    fn iterations(self, n: usize) -> usize {
        if self.max_iter == 0 {
            n.max(8)
        } else {
            self.max_iter
        }
    }

    /// ChASE initial degree. 0 selects 20.
    pub fn chase_degree(self) -> usize {
        if self.degree == 0 { 20 } else { self.degree }
    }

    /// ChASE `nex`. 0 selects `max(8, ceil(0.2 * nev))`, never 0.2 at `nev = 1`.
    pub fn chase_extra(self) -> usize {
        if self.extra == 0 {
            let frac = (0.2 * self.nev.max(1) as f64).ceil() as usize;
            frac.max(8)
        } else {
            self.extra
        }
    }

    /// ChASE outer iterations. 0 selects 25, not `n`.
    pub fn chase_iterations(self) -> usize {
        if self.max_iter == 0 {
            25
        } else {
            self.max_iter
        }
    }
}

/// Closed left-preconditioner on the lowest-mode waist.
///
/// Ordinals are dest tokens, not PETSc strings. [`crate::hvp::Preconditioner`]
/// implements this as `T r = P^{-1} r`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PreconditionerKind {
    /// `T = I`.
    None = 0,
    /// Inverse diagonal (Jacobi).
    Diagonal = 1,
    /// Inverse 3-by-3 blocks on a 3N packing.
    Block3 = 2,
    /// Host-supplied [`ApplyPreconditioner`].
    User = 3,
}

impl PreconditionerKind {
    /// Token name.
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Diagonal => "diagonal",
            Self::Block3 => "block3",
            Self::User => "user",
        }
    }

    /// Closed ordinal, or `None`.
    pub fn from_ordinal(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::None),
            1 => Some(Self::Diagonal),
            2 => Some(Self::Block3),
            3 => Some(Self::User),
            _ => None,
        }
    }
}

/// `T r` at the current point. LOBPCG, Jacobi-Davidson, and PRIMME
/// apply this to the residual. Lanczos, dimer, and Rayleigh-Ritz
/// ignore it.
pub trait ApplyPreconditioner {
    /// Left preconditioner `T r`.
    fn apply_preconditioner(&self, x: ArrayView1<f64>, r: ArrayView1<f64>) -> Array1<f64>;
    /// Closed kind for the C waist.
    fn kind(&self) -> PreconditionerKind {
        PreconditionerKind::User
    }
}

impl ApplyPreconditioner for crate::hvp::IdentityPrecond {
    fn apply_preconditioner(&self, _x: ArrayView1<f64>, r: ArrayView1<f64>) -> Array1<f64> {
        r.to_owned()
    }
    fn kind(&self) -> PreconditionerKind {
        PreconditionerKind::None
    }
}

/// Inverse-diagonal Jacobi. `T r_i = r_i / max(|d_i|, floor)`.
#[derive(Clone, Debug)]
pub struct DiagonalJacobi {
    /// Inverse diagonal entries.
    pub inv: Array1<f64>,
}

impl DiagonalJacobi {
    /// Build `T` from a stored diagonal.
    pub fn from_diag(diag: ArrayView1<f64>) -> Self {
        Self {
            inv: Array1::from_iter(diag.iter().map(|d| 1.0 / d.abs().max(1e-8))),
        }
    }
}

impl ApplyPreconditioner for DiagonalJacobi {
    fn apply_preconditioner(&self, _x: ArrayView1<f64>, r: ArrayView1<f64>) -> Array1<f64> {
        Array1::from_iter(r.iter().zip(self.inv.iter()).map(|(ri, ti)| ri * ti))
    }
    fn kind(&self) -> PreconditionerKind {
        PreconditionerKind::Diagonal
    }
}

/// Inverse 3-by-3 Jacobi on a 3N packing. Remainder entries pass through.
#[derive(Clone, Debug)]
pub struct Block3Jacobi {
    /// Inverse 3-by-3 blocks, row-major.
    pub inv_blocks: Vec<[f64; 9]>,
}

impl ApplyPreconditioner for Block3Jacobi {
    fn apply_preconditioner(&self, _x: ArrayView1<f64>, r: ArrayView1<f64>) -> Array1<f64> {
        let n = r.len();
        let mut z = r.to_owned();
        let atoms = self.inv_blocks.len().min(n / 3);
        for a in 0..atoms {
            let b = &self.inv_blocks[a];
            let i0 = 3 * a;
            let r0 = r[i0];
            let r1 = r[i0 + 1];
            let r2 = r[i0 + 2];
            z[i0] = b[0] * r0 + b[1] * r1 + b[2] * r2;
            z[i0 + 1] = b[3] * r0 + b[4] * r1 + b[5] * r2;
            z[i0 + 2] = b[6] * r0 + b[7] * r1 + b[8] * r2;
        }
        z
    }
    fn kind(&self) -> PreconditionerKind {
        PreconditionerKind::Block3
    }
}

/// Hessian action used by the lowest-mode waist.
///
/// [`HessianVector`] implements this. Closures `Fn(x, v) -> H v` do too,
/// so the C ABI does not have to fake a full objective.
pub trait ApplyHessian {
    /// `H(x) v` without forming `H`.
    fn apply_hessian(&self, x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64>;
}

impl<T: HessianVector + ?Sized> ApplyHessian for T {
    fn apply_hessian(&self, x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
        self.hessian_vector(x, v)
    }
}

/// Hessian action that can fail.
///
/// [`try_lowest_eigenpairs`] stops at the first error and returns it as
/// [`Error::Host`]. Nothing is evaluated after the failing product.
pub trait TryApplyHessian {
    /// The host's error.
    type Error: std::error::Error + Send + Sync + 'static;
    /// `H(x) v` without forming `H`, or the host's error.
    fn try_apply_hessian(
        &self,
        x: ArrayView1<f64>,
        v: ArrayView1<f64>,
    ) -> std::result::Result<Array1<f64>, Self::Error>;
}

/// One block product, from an infallible or a fallible action.
trait BlockAction {
    fn act(&self, x: ArrayView1<f64>, v: ArrayView1<f64>) -> Result<Array1<f64>>;
}

struct Plain<'a, H: ?Sized>(&'a H);

impl<H: ApplyHessian + ?Sized> BlockAction for Plain<'_, H> {
    fn act(&self, x: ArrayView1<f64>, v: ArrayView1<f64>) -> Result<Array1<f64>> {
        Ok(self.0.apply_hessian(x, v))
    }
}

struct Fallible<'a, H: ?Sized>(&'a H);

impl<H: TryApplyHessian + ?Sized> BlockAction for Fallible<'_, H> {
    fn act(&self, x: ArrayView1<f64>, v: ArrayView1<f64>) -> Result<Array1<f64>> {
        self.0
            .try_apply_hessian(x, v)
            .map_err(|err| Error::Host(Box::new(err)))
    }
}

/// Result of [`lowest_eigenpair`] / [`lowest_mode`].
///
/// A search that ends at its limit still returns its best pair. Read
/// [`Self::converged`] before you use the pair as an eigenpair. A converged
/// pair is an eigenpair, but it can be a higher one when the start vector
/// has no part along the lowest mode.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct LowestMode {
    /// Approximate eigenvector, Euclidean-normalized.
    pub vector: Array1<f64>,
    /// Approximate eigenvalue (Rayleigh quotient).
    pub value: f64,
    /// Number of Hessian actions.
    pub actions: usize,
    /// `||Hv − θv||₂` from the products of the search, without another one.
    /// `None` for PRIMME, libkrylov and SLEPc, which do not hand it over.
    pub residual: Option<f64>,
    /// Whether the search has converged: `residual ≤ tol (1 + |θ|)` with the
    /// `tol` of [`EigenParams`]. PRIMME, libkrylov and SLEPc apply their own
    /// test and return an error when it fails, so here it is `true`.
    pub converged: bool,
}

impl LowestMode {
    fn tested(vector: Array1<f64>, value: f64, actions: usize, residual: f64, tol: f64) -> Self {
        Self {
            vector,
            value,
            actions,
            residual: Some(residual),
            converged: residual.is_finite() && residual <= tol * (1.0 + value.abs()),
        }
    }
}

/// Lanczos for the lowest eigenpair of `H(x)`.
///
/// Convenience wrapper around [`lowest_mode`] with
/// [`EigensolverKind::Lanczos`]. An empty seed is [`Error::Dim`],
/// the same answer [`lowest_mode`] gives. It does not panic.
pub fn lowest_eigenpair<H: ApplyHessian + ?Sized>(
    h: &H,
    x: ArrayView1<f64>,
    seed: ArrayView1<f64>,
    krylov: usize,
) -> Result<LowestMode> {
    let params = EigenParams {
        kind: EigensolverKind::Lanczos,
        krylov,
        ..EigenParams::default()
    };
    lowest_mode(h, x, seed, &params)
}

/// Dispatch on [`EigenParams::kind`]. Unlinked backends return
/// [`Error::EigenUnavailable`].
///
/// A search that ends at its limit returns its best pair with
/// [`LowestMode::converged`] false. A start vector that is not finite, or is
/// zero for Lanczos, LOBPCG and the dimer, is [`Error::EigenInput`].
pub fn lowest_mode<H: ApplyHessian + ?Sized>(
    h: &H,
    x: ArrayView1<f64>,
    seed: ArrayView1<f64>,
    params: &EigenParams,
) -> Result<LowestMode> {
    lowest_mode_precond_dispatch(
        h,
        x,
        seed,
        params,
        &crate::hvp::IdentityPrecond,
        &mut |_| {},
        ProjectorProperty::Identity,
    )
}

/// [`lowest_mode`], solving in the subspace selected by `project`.
///
/// The callback is `P` from one shared [`crate::rigid::RigidWorkspace`]:
/// project `v`, apply `H`, project `H v`, then reorthogonalise. Lanczos,
/// Rayleigh-Ritz, Jacobi-Davidson, LOBPCG and the dimer honor `project`.
///
/// PRIMME, libkrylov and SLEPc cannot. They solve the operator they are
/// handed, and wrapping it as `P H P` would turn every vertical direction
/// into an eigenvalue 0 that wins whenever the horizontal spectrum is
/// positive. Supplying `project` declares a projected solve, so these kinds
/// are refused with
/// [`Error::ProjectorUnsupported`] before any backend is called, whether or
/// not the backend is linked. Calls through [`lowest_mode`] explicitly
/// declare the identity projector and can use those backends.
///
/// A projector that leaves no direction at all, or a solve whose vector
/// does not survive the projection, returns [`Error::ProjectedSolve`] and
/// never a zero vector with a stale value.
pub fn lowest_mode_with<H, F>(
    h: &H,
    x: ArrayView1<f64>,
    seed: ArrayView1<f64>,
    params: &EigenParams,
    project: &mut F,
) -> Result<LowestMode>
where
    H: ApplyHessian + ?Sized,
    F: FnMut(&mut Array1<f64>),
{
    if seed.is_empty() {
        return Err(Error::Dim { got: 0, dim: 0 });
    }
    lowest_mode_precond_dispatch(
        h,
        x,
        seed,
        params,
        &crate::hvp::IdentityPrecond,
        project,
        ProjectorProperty::Supplied,
    )
}

/// SLEPc EPS arm of [`lowest_mode`]. `params.kind` is ignored.
///
/// Unbuilt `slepc` (or the feature on without PETSc/SLEPc) returns
/// [`Error::EigenUnavailable`]. A host that already lives in PETSc
/// passes a Pmat through [`SlepcParams`].
pub fn lowest_mode_slepc<H: ApplyHessian + ?Sized>(
    h: &H,
    x: ArrayView1<f64>,
    seed: ArrayView1<f64>,
    params: &EigenParams,
    slepc: &SlepcParams,
) -> Result<LowestMode> {
    if seed.is_empty() {
        return Err(Error::Dim { got: 0, dim: 0 });
    }
    #[cfg(feature = "slepc")]
    {
        let n = seed.len();
        let seed_vec: Vec<f64> = seed.iter().copied().collect();
        let (vector, value, actions) = crate::slepc_eps::solve(
            &seed_vec,
            params.nev.max(1),
            params.krylov_dim(n),
            params.iterations(n),
            params.tolerance(),
            slepc,
            |v| h.apply_hessian(x, ArrayView1::from(v)),
        )?;
        Ok(LowestMode {
            vector,
            value,
            actions,
            residual: None,
            converged: true,
        })
    }
    #[cfg(not(feature = "slepc"))]
    {
        let _ = (h, x, params, slepc);
        Err(Error::EigenUnavailable {
            kind: EigensolverKind::Slepc.name(),
        })
    }
}

/// PRIMME `dprimme` arm of [`lowest_mode`]. `params.kind` is ignored.
///
/// Unbuilt `primme` (or the feature on without libprimme) returns
/// [`Error::EigenUnavailable`]. `T` is `primme.applyPreconditioner`
/// when `t.kind()` is not [`PreconditionerKind::None`].
pub fn lowest_mode_primme<H, P>(
    h: &H,
    x: ArrayView1<f64>,
    seed: ArrayView1<f64>,
    params: &EigenParams,
    t: &P,
) -> Result<LowestMode>
where
    H: ApplyHessian + ?Sized,
    P: ApplyPreconditioner + ?Sized,
{
    if seed.is_empty() {
        return Err(Error::Dim { got: 0, dim: 0 });
    }
    #[cfg(feature = "primme")]
    {
        let n = seed.len();
        let seed_vec: Vec<f64> = seed.iter().copied().collect();
        let apply = |v: &[f64]| h.apply_hessian(x, ArrayView1::from(v));
        let (vector, value, actions) = if t.kind() != PreconditionerKind::None {
            let pre = |v: &[f64]| t.apply_preconditioner(x, ArrayView1::from(v));
            crate::primme_eps::solve(
                &seed_vec,
                params.nev.max(1),
                params.iterations(n),
                params.tolerance(),
                apply,
                Some(&pre),
            )?
        } else {
            crate::primme_eps::solve(
                &seed_vec,
                params.nev.max(1),
                params.iterations(n),
                params.tolerance(),
                apply,
                None,
            )?
        };
        Ok(LowestMode {
            vector,
            value,
            actions,
            residual: None,
            converged: true,
        })
    }
    #[cfg(not(feature = "primme"))]
    {
        let _ = (h, x, params, t);
        Err(Error::EigenUnavailable {
            kind: EigensolverKind::Primme.name(),
        })
    }
}

/// libkrylov arm of [`lowest_mode`]. `params.kind` is ignored.
///
/// Unbuilt `libkrylov` (or the feature on without the library) returns
/// [`Error::EigenUnavailable`]. ApplyHessian is `ckrylov` `real_multiply`.
/// String keys stay inside the C shim.
pub fn lowest_mode_libkrylov<H: ApplyHessian + ?Sized>(
    h: &H,
    x: ArrayView1<f64>,
    seed: ArrayView1<f64>,
    params: &EigenParams,
) -> Result<LowestMode> {
    if seed.is_empty() {
        return Err(Error::Dim { got: 0, dim: 0 });
    }
    #[cfg(feature = "libkrylov")]
    {
        let n = seed.len();
        let seed_vec: Vec<f64> = seed.iter().copied().collect();
        let (vector, value, actions) = crate::libkrylov_eps::solve(
            &seed_vec,
            params.nev.max(1),
            params.iterations(n),
            params.krylov_dim(n),
            params.tolerance(),
            |v| h.apply_hessian(x, ArrayView1::from(v)),
        )?;
        Ok(LowestMode {
            vector,
            value,
            actions,
            residual: None,
            converged: true,
        })
    }
    #[cfg(not(feature = "libkrylov"))]
    {
        let _ = (h, x, params);
        Err(Error::EigenUnavailable {
            kind: EigensolverKind::Libkrylov.name(),
        })
    }
}

/// EigenExa arm of [`lowest_mode`]. `params.kind` is ignored.
///
/// EigenExa has no supported partial `nvec`. `nev < n` is
/// [`Error::EigenFullSpectrum`]. This ApplyHessian entry never
/// assembles `H` with `n` actions; a linked dense wrap is a
/// separate entry. Unlinked full-spectrum stays
/// [`Error::EigenUnavailable`].
pub fn lowest_mode_eigenexa<H: ApplyHessian + ?Sized>(
    h: &H,
    x: ArrayView1<f64>,
    seed: ArrayView1<f64>,
    params: &EigenParams,
    eigenexa: &EigenExaParams,
) -> Result<LowestMode> {
    if seed.is_empty() {
        return Err(Error::Dim { got: 0, dim: 0 });
    }
    let n = seed.len();
    let nev = params.nev;
    if nev < n {
        let _ = (h, x, eigenexa);
        return Err(Error::EigenFullSpectrum {
            kind: EigensolverKind::EigenExa.name(),
            nev,
            n,
        });
    }
    let _ = (h, x, eigenexa);
    Err(Error::EigenUnavailable {
        kind: EigensolverKind::EigenExa.name(),
    })
}

/// DLA-Future partial-spectrum arm. This is the assembled-H entry.
///
/// `dlaf.begin` must be 0 (`hermitian_eigensolver(..., 0, nev)` /
/// `il = 1`). `n` must be at least [`DENSE_EIGEN_CUTOFF`]. The
/// ApplyHessian [`lowest_mode`] path never calls this and stays
/// [`Error::EigenUnavailable`] so the waist cannot form `H` with
/// `n` actions. Unlinked full-window stays unavailable.
pub fn lowest_mode_dlaf(
    n: usize,
    params: &EigenParams,
    dlaf: &DlaFutureParams,
) -> Result<LowestMode> {
    if n == 0 {
        return Err(Error::Dim { got: 0, dim: 0 });
    }
    if dlaf.begin != 0 {
        return Err(Error::EigenBegin {
            kind: EigensolverKind::DlaFuture.name(),
            begin: dlaf.begin,
        });
    }
    if n < DENSE_EIGEN_CUTOFF {
        return Err(Error::EigenDenseCutoff {
            kind: EigensolverKind::DlaFuture.name(),
            n,
            cutoff: DENSE_EIGEN_CUTOFF,
        });
    }
    let _ = params;
    Err(Error::EigenUnavailable {
        kind: EigensolverKind::DlaFuture.name(),
    })
}

/// ChASE arm on an assembled symmetric `H`. `params.kind` is ignored.
///
/// [`lowest_mode`] on `ApplyHessian` never calls this and stays
/// [`Error::EigenUnavailable`], so the waist cannot form `H` with
/// `n` actions and does not run a matrix-free Chebyshev recurrence
/// under [`EigensolverKind::Chase`]. `extra == 0` maps through
/// [`EigenParams::chase_extra`]. A previous [`LowestMode`] seed is
/// the only approximation; there is no `char` mode flag.
/// Unbuilt `chase` stays [`Error::EigenUnavailable`].
pub fn lowest_mode_chase(
    h: ArrayView2<f64>,
    seed: ArrayView1<f64>,
    params: &EigenParams,
) -> Result<LowestMode> {
    if h.nrows() != h.ncols() {
        return Err(Error::Dim {
            got: h.nrows(),
            dim: h.ncols(),
        });
    }
    let n = h.nrows();
    if n == 0 {
        return Err(Error::Dim { got: 0, dim: 0 });
    }
    if seed.len() != n {
        return Err(Error::Dim {
            got: seed.len(),
            dim: n,
        });
    }
    let Some(seed_sl) = seed.as_slice() else {
        return Err(Error::Dim {
            got: seed.len(),
            dim: n,
        });
    };
    let (vector, value, actions) = crate::chase_eps::solve(
        h,
        seed_sl,
        params.nev.max(1),
        params.chase_extra(),
        params.chase_degree(),
        params.tolerance(),
    )?;
    let _ = params.chase_iterations();
    let mut defect = h.dot2(&vector);
    axpy(-value, vector.view(), &mut defect);
    let residual = nrm2(defect.view());
    let tol = params.tolerance();
    Ok(LowestMode::tested(vector, value, actions, residual, tol))
}

/// Assembled symmetric `H` entry for ELPA / ELPA2 / SLATE.
///
/// [`lowest_mode`] on `ApplyHessian` never calls this: those kinds
/// stay [`Error::EigenUnavailable`] so the waist cannot form `H`
/// with `n` actions. `n` must be at least [`DENSE_EIGEN_CUTOFF`].
/// Unlinked builds stay unavailable. The C `rgmin_lowest_eigenpair`
/// waist is Hessian-vector only.
pub fn lowest_mode_dense(h: ArrayView2<f64>, params: &EigenParams) -> Result<LowestMode> {
    if h.nrows() != h.ncols() {
        return Err(Error::Dim {
            got: h.nrows(),
            dim: h.ncols(),
        });
    }
    let n = h.nrows();
    if n == 0 {
        return Err(Error::Dim { got: 0, dim: 0 });
    }
    match params.kind {
        EigensolverKind::Elpa | EigensolverKind::Elpa2 | EigensolverKind::Slate => {
            if n < DENSE_EIGEN_CUTOFF {
                return Err(Error::EigenDenseCutoff {
                    kind: params.kind.name(),
                    n,
                    cutoff: DENSE_EIGEN_CUTOFF,
                });
            }
            let _ = h;
            Err(Error::EigenUnavailable {
                kind: params.kind.name(),
            })
        }
        other => Err(Error::EigenUnavailable { kind: other.name() }),
    }
}

/// [`lowest_mode`] with a typed left preconditioner on LOBPCG, JD, and PRIMME.
pub fn lowest_mode_precond<H, P>(
    h: &H,
    x: ArrayView1<f64>,
    seed: ArrayView1<f64>,
    params: &EigenParams,
    t: &P,
) -> Result<LowestMode>
where
    H: ApplyHessian + ?Sized,
    P: ApplyPreconditioner + ?Sized,
{
    lowest_mode_precond_dispatch(
        h,
        x,
        seed,
        params,
        t,
        &mut |_| {},
        ProjectorProperty::Identity,
    )
}

/// [`lowest_mode_precond`] with the projector of [`lowest_mode_with`].
pub fn lowest_mode_precond_with<H, P, F>(
    h: &H,
    x: ArrayView1<f64>,
    seed: ArrayView1<f64>,
    params: &EigenParams,
    t: &P,
    project: &mut F,
) -> Result<LowestMode>
where
    H: ApplyHessian + ?Sized,
    P: ApplyPreconditioner + ?Sized,
    F: FnMut(&mut Array1<f64>),
{
    lowest_mode_precond_dispatch(h, x, seed, params, t, project, ProjectorProperty::Supplied)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProjectorProperty {
    Identity,
    Supplied,
}

fn lowest_mode_precond_dispatch<H, P, F>(
    h: &H,
    x: ArrayView1<f64>,
    seed: ArrayView1<f64>,
    params: &EigenParams,
    t: &P,
    project: &mut F,
    projector: ProjectorProperty,
) -> Result<LowestMode>
where
    H: ApplyHessian + ?Sized,
    P: ApplyPreconditioner + ?Sized,
    F: FnMut(&mut Array1<f64>),
{
    if seed.is_empty() {
        return Err(Error::Dim { got: 0, dim: 0 });
    }
    if is_external(params.kind) && projector == ProjectorProperty::Supplied {
        return Err(Error::ProjectorUnsupported {
            kind: params.kind.name(),
        });
    }
    let n = seed.len();
    let mode = match params.kind {
        EigensolverKind::Lanczos => {
            let start = usable_start(params.kind, seed, project)?;
            lanczos_from(
                h,
                x,
                start.view(),
                params.krylov_dim(n),
                params.tolerance(),
                project,
            )
        }
        EigensolverKind::RayleighRitz => {
            let start = usable_start(params.kind, seed, project)?;
            Ok(rayleigh_ritz(h, x, start.view(), params, project))
        }
        EigensolverKind::JacobiDavidson => {
            let start = usable_start(params.kind, seed, project)?;
            Ok(jacobi_davidson(h, x, start.view(), params, t, project))
        }
        EigensolverKind::Lobpcg => {
            let start = usable_start(params.kind, seed, project)?;
            Ok(lobpcg(h, x, start.view(), params, t, project))
        }
        EigensolverKind::Dimer => {
            let start = usable_start(params.kind, seed, project)?;
            Ok(dimer(h, x, start.view(), params, project))
        }
        EigensolverKind::Primme => lowest_mode_primme(h, x, seed, params, t),
        EigensolverKind::Libkrylov => lowest_mode_libkrylov(h, x, seed, params),
        EigensolverKind::Slepc => lowest_mode_slepc(h, x, seed, params, &SlepcParams::default()),
        other => Err(Error::EigenUnavailable { kind: other.name() }),
    }?;
    finish_projected(mode, project)
}

/// Project the solver's vector and normalize it.
///
/// A vector that is rounding residue of the projection is not a mode.
/// Dividing it by its norm would turn noise into a unit vector that carries
/// the solver's eigenvalue, so it is an error instead. A zero or non-finite
/// vector from the solver is passed through unscaled, as it always was.
fn finish_projected<F>(mut mode: LowestMode, project: &mut F) -> Result<LowestMode>
where
    F: FnMut(&mut Array1<f64>),
{
    let before = nrm2(mode.vector.view());
    project(&mut mode.vector);
    let norm = nrm2(mode.vector.view());
    if before.is_finite() && before > 0.0 {
        if !norm.is_finite() || norm <= LANCZOS_PROJECTED_START_RTOL * before {
            return Err(Error::ProjectedSolve {
                what: "the solver's vector does not survive the projection",
            });
        }
        mode.vector.mapv_inplace(|value| value / norm);
    }
    Ok(mode)
}

/// eOn `client/Lanczos.cpp`: `beta < eps` on the start vector returns.
const LANCZOS_START_EPS: f64 = f64::EPSILON;
/// Reject a projected seed below `1e-12` times its unprojected norm.
///
/// A rejected seed is replaced by the first projected coordinate vector
/// whose norm exceeds the same relative threshold.
const LANCZOS_PROJECTED_START_RTOL: f64 = 1e-12;
/// eOn `client/Lanczos.cpp`: `beta <= 1e-10 * |alpha|` is linear dependence.
const LANCZOS_LINDEP: f64 = 1e-10;

const UNUSABLE_START: Error = Error::EigenInput {
    what: "the start vector is zero or not finite",
};

/// [`projected_start`], refused when `kind` cannot search from it.
///
/// Rayleigh-Ritz and Jacobi-Davidson replace a zero start by the first
/// coordinate vector.
fn usable_start<F>(
    kind: EigensolverKind,
    seed: ArrayView1<f64>,
    project: &mut F,
) -> Result<Array1<f64>>
where
    F: FnMut(&mut Array1<f64>),
{
    let start = projected_start(seed, project)?;
    let norm = nrm2(start.view());
    let least = match kind {
        EigensolverKind::Lanczos => LANCZOS_START_EPS,
        EigensolverKind::Lobpcg | EigensolverKind::Dimer => NORMALIZE_FLOOR,
        _ => 0.0,
    };
    if norm.is_finite() && norm >= least {
        Ok(start)
    } else {
        Err(UNUSABLE_START)
    }
}

/// A start vector inside the projected space, or [`Error::ProjectedSolve`]
/// when the projector leaves no direction to start from.
fn projected_start<F>(seed: ArrayView1<f64>, project: &mut F) -> Result<Array1<f64>>
where
    F: FnMut(&mut Array1<f64>),
{
    let mut projected = seed.to_owned();
    project(&mut projected);
    let seed_norm = nrm2(seed);
    let projected_norm = nrm2(projected.view());
    if !seed_norm.is_finite()
        || seed_norm < LANCZOS_START_EPS
        || (projected_norm.is_finite() && projected_norm > LANCZOS_PROJECTED_START_RTOL * seed_norm)
    {
        return Ok(projected);
    }
    for i in 0..seed.len() {
        let mut unit = Array1::zeros(seed.len());
        unit[i] = 1.0;
        project(&mut unit);
        let norm = nrm2(unit.view());
        if norm.is_finite() && norm > LANCZOS_PROJECTED_START_RTOL {
            return Ok(unit);
        }
    }
    Err(Error::ProjectedSolve {
        what: "the projector leaves no direction to search",
    })
}

fn is_external(kind: EigensolverKind) -> bool {
    matches!(
        kind,
        EigensolverKind::Primme | EigensolverKind::Libkrylov | EigensolverKind::Slepc
    )
}

/// [`lanczos_from`] on the projected, reseeded start of `seed`.
#[cfg(test)]
fn lanczos<H, F>(
    h: &H,
    x: ArrayView1<f64>,
    seed: ArrayView1<f64>,
    krylov: usize,
    project: &mut F,
) -> Result<LowestMode>
where
    H: ApplyHessian + ?Sized,
    F: FnMut(&mut Array1<f64>),
{
    let start = projected_start(seed, project)?;
    lanczos_from(h, x, start.view(), krylov, 1e-8, project)
}

/// Lanczos from a start vector already inside the projected space.
fn lanczos_from<H, F>(
    h: &H,
    x: ArrayView1<f64>,
    start: ArrayView1<f64>,
    krylov: usize,
    tol: f64,
    project: &mut F,
) -> Result<LowestMode>
where
    H: ApplyHessian + ?Sized,
    F: FnMut(&mut Array1<f64>),
{
    let basis = lanczos_basis_from(h, x, start, krylov, project);
    let LanczosBasis {
        q,
        alpha,
        beta,
        next_beta,
        actions,
    } = basis;
    let n = start.len();
    if q.is_empty() || alpha.is_empty() {
        return Err(UNUSABLE_START);
    }
    let k = alpha.len();
    let mut t = vec![vec![0.0; k]; k];
    for i in 0..k {
        t[i][i] = alpha[i];
        if i + 1 < k && i < beta.len() {
            t[i][i + 1] = beta[i];
            t[i + 1][i] = beta[i];
        }
    }
    let (evals, evecs) = jacobi_eigen(&mut t);
    let lowest = argmin(&evals);
    let mut mode = Array1::zeros(n);
    for (i, qi) in q.iter().enumerate().take(k) {
        axpy(evecs[i][lowest], qi.view(), &mut mode);
    }
    // The recurrence leaves `H Q - Q T` as `next_beta` times the next
    // direction in its last column alone.
    let residual = (next_beta * evecs[k - 1][lowest]).abs();
    Ok(LowestMode::tested(
        normalize(mode),
        evals[lowest],
        actions,
        residual,
        tol,
    ))
}

/// What one Lanczos run leaves behind.
struct LanczosBasis {
    q: Vec<Array1<f64>>,
    alpha: Vec<f64>,
    beta: Vec<f64>,
    /// Norm of the direction after the last column, which the run dropped.
    next_beta: f64,
    actions: usize,
}

/// Real-symmetric Lanczos. Two-pass full reorthogonalization
/// (SLEPc `EPS_ORTH_FULL`). Start-vector and residual tests follow
/// eOn `client/Lanczos.cpp`: refuse `||q0|| < eps`, and stop with
/// linear dependence when `beta <= 1e-10 |alpha|` without emitting
/// another column. SLEPc likewise tests breakdown before the
/// residual divide and shortens the factorization.
#[cfg(test)]
fn lanczos_basis<H, F>(
    h: &H,
    x: ArrayView1<f64>,
    seed: ArrayView1<f64>,
    krylov: usize,
    project: &mut F,
) -> (Vec<Array1<f64>>, Vec<f64>, Vec<f64>, usize)
where
    H: ApplyHessian + ?Sized,
    F: FnMut(&mut Array1<f64>),
{
    match projected_start(seed, project) {
        Ok(start) => {
            let basis = lanczos_basis_from(h, x, start.view(), krylov, project);
            (basis.q, basis.alpha, basis.beta, basis.actions)
        }
        Err(_) => (Vec::new(), Vec::new(), Vec::new(), 0),
    }
}

/// [`lanczos_basis`] from a start vector already inside the projected space.
/// The projector acts on every `H v` and on each new direction, so the basis
/// stays in the projected subspace.
fn lanczos_basis_from<H, F>(
    h: &H,
    x: ArrayView1<f64>,
    q0: ArrayView1<f64>,
    krylov: usize,
    project: &mut F,
) -> LanczosBasis
where
    H: ApplyHessian + ?Sized,
    F: FnMut(&mut Array1<f64>),
{
    let n = q0.len();
    let start = nrm2(q0);
    if !start.is_finite() || start < LANCZOS_START_EPS {
        return LanczosBasis {
            q: Vec::new(),
            alpha: Vec::new(),
            beta: Vec::new(),
            next_beta: f64::NAN,
            actions: 0,
        };
    }
    let q0 = q0.to_owned();
    let m = krylov.min(n).max(1);
    let mut q: Vec<Array1<f64>> = Vec::with_capacity(m);
    let mut alpha = Vec::with_capacity(m);
    let mut beta: Vec<f64> = Vec::with_capacity(m);
    q.push(q0 / start);

    let mut actions = 0;
    let mut next_beta = f64::NAN;
    for j in 0..m {
        let mut hv = h.apply_hessian(x, q[j].view());
        project(&mut hv);
        actions += 1;
        let a = dot(hv.view(), q[j].view());
        alpha.push(a);
        let mut w = hv;
        axpy(-a, q[j].view(), &mut w);
        if j > 0 {
            axpy(-beta[j - 1], q[j - 1].view(), &mut w);
        }
        reorthogonalize(&mut w, &q);
        // `H v` was projected, but the two subtractions and the
        // reorthogonalization leave rounding in the vertical directions. The
        // division by `b` below would amplify it near an invariant subspace.
        project(&mut w);
        let b = nrm2(w.view());
        next_beta = b;
        if j + 1 == m || !b.is_finite() || b <= LANCZOS_LINDEP * a.abs() {
            break;
        }
        beta.push(b);
        q.push(w / b);
    }
    LanczosBasis {
        q,
        alpha,
        beta,
        next_beta,
        actions,
    }
}

fn reorthogonalize(w: &mut Array1<f64>, q: &[Array1<f64>]) {
    for _ in 0..2 {
        for qi in q {
            let overlap = dot(w.view(), qi.view());
            axpy(-overlap, qi.view(), w);
        }
    }
}

/// One Ritz pair from a block solve.
///
/// Vectors from one solve are orthonormal. `converged` is the residual
/// test of that solve. [`lowest_eigenpairs`] uses
/// `||Hv − θv|| ≤ tol (1 + |θ|)`. [`try_block_lobpcg`] uses that test
/// or `||Hv − θv|| ≤ tol`, whichever [`BlockLobpcgOptions`] selected.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct Eigenpair {
    /// Euclidean-normalized Ritz vector.
    pub vector: Array1<f64>,
    /// Ritz value, the Rayleigh quotient.
    pub value: f64,
    /// `||Hv − θv||₂`. Under [`BlockRitzProducts::Reuse`], `Hv` is the
    /// mixed image of the last expansion, not a fresh product.
    pub residual: f64,
    /// Whether `residual` met the stop of the solve that produced this pair.
    pub converged: bool,
}

/// The k lowest pairs of a symmetric product, lowest value first.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct Eigenpairs {
    /// Length `k`, values ascending.
    pub pairs: Vec<Eigenpair>,
    /// Hessian-vector products used by the solve.
    pub actions: usize,
    /// Block expansions performed. The seed Rayleigh–Ritz is not one.
    pub iterations: usize,
}

const BLOCK_DROP: f64 = 1e-12;

fn eigen_input(what: &'static str) -> Error {
    Error::EigenInput { what }
}

/// Preconditioner `T` for [`lowest_eigenpairs_precond`].
///
/// `block` has shape `(n, m)`, one column per vector. The result is `T`
/// applied to each column and has the same shape. Knyazev's block LOBPCG
/// applies `T` to the residual block (SIAM J. Sci. Comput. 23 (2001),
/// 517–541). The identity is [`lowest_eigenpairs`].
pub trait ApplyBlockPreconditioner {
    /// `T` applied to each column of `block`.
    fn apply_block_preconditioner(&self, block: ArrayView2<f64>) -> Array2<f64>;
}

/// Placeholder type for the identity path. It is never called.
struct IdentityPreconditioner;

impl ApplyBlockPreconditioner for IdentityPreconditioner {
    fn apply_block_preconditioner(&self, block: ArrayView2<f64>) -> Array2<f64> {
        block.to_owned()
    }
}

/// k lowest eigenpairs of a symmetric product, matrix-free.
///
/// Block LOBPCG with an identity preconditioner (Knyazev, SIAM J. Sci.
/// Comput. 23 (2001), 517–541). `seed` has shape `(n, k)`, one column
/// per starting vector, and is the warm start: the previous block is a
/// valid seed. Each iteration orthonormalizes the residual block against
/// the current Ritz block and the previous conjugate direction, then
/// takes the lowest k Ritz pairs of that basis. A column that is
/// numerically in the span already is dropped. [`lowest_eigenpairs_precond`]
/// applies a caller-supplied `T` to that residual block.
///
/// `tol` is the residual tolerance `||Hv − θv|| ≤ tol (1 + |θ|)`.
/// `max_iter` caps the number of block expansions. A solve that stops
/// on the cap still returns its best pairs; `Eigenpair::converged`
/// says which residuals met `tol`. [`try_block_lobpcg`] is the same
/// iteration with a fallible product, an absolute residual, a carried
/// conjugate direction, and the choice to reuse the mixed Ritz images.
///
/// # Errors
///
/// [`Error::EigenBlock`] when `k = 0` or `k > n`. [`Error::EigenInput`]
/// when `x` or `seed` is non-finite, `tol` is non-positive or
/// non-finite, `max_iter` is zero, or a product is non-finite or the
/// wrong length. [`Error::Dim`] when `x.len()` is not `n`. The solve
/// does not panic on these inputs.
///
/// # Examples
///
/// ```
/// use ndarray::{Array1, Array2, ArrayView1};
/// use rgmin::{ApplyHessian, lowest_eigenpairs};
///
/// struct Diag;
/// impl ApplyHessian for Diag {
///     fn apply_hessian(&self, _x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
///         let lam = [1.0, -2.0, 4.0];
///         Array1::from_iter(lam.iter().zip(v.iter()).map(|(l, vi)| l * vi))
///     }
/// }
///
/// let x = Array1::zeros(3);
/// let mut seed = Array2::zeros((3, 2));
/// seed[(0, 0)] = 1.0;
/// seed[(1, 0)] = 0.2;
/// seed[(1, 1)] = 0.2;
/// seed[(2, 1)] = 1.0;
/// let found = lowest_eigenpairs(&Diag, x.view(), seed.view(), 1e-8, 20).unwrap();
/// assert!((found.pairs[0].value + 2.0).abs() < 1e-6);
/// assert!((found.pairs[1].value - 1.0).abs() < 1e-6);
/// assert!(found.pairs.iter().all(|pair| pair.converged));
/// ```
pub fn lowest_eigenpairs<H: ApplyHessian + ?Sized>(
    h: &H,
    x: ArrayView1<f64>,
    seed: ArrayView2<f64>,
    tol: f64,
    max_iter: usize,
) -> Result<Eigenpairs> {
    solve_block_lobpcg(
        &Plain(h),
        None::<&IdentityPreconditioner>,
        x,
        seed,
        tol,
        max_iter,
        &mut |_| {},
    )
}

/// [`lowest_eigenpairs`] on a fallible action.
///
/// The iterates, residuals and stop are those of [`lowest_eigenpairs`]
/// on the same products. A product that fails ends the solve with
/// [`Error::Host`] carrying the host's error, and nothing is evaluated
/// after it.
///
/// # Errors
///
/// The errors of [`lowest_eigenpairs`], and [`Error::Host`].
pub fn try_lowest_eigenpairs<H: TryApplyHessian + ?Sized>(
    h: &H,
    x: ArrayView1<f64>,
    seed: ArrayView2<f64>,
    tol: f64,
    max_iter: usize,
) -> Result<Eigenpairs> {
    solve_block_lobpcg(
        &Fallible(h),
        None::<&IdentityPreconditioner>,
        x,
        seed,
        tol,
        max_iter,
        &mut |_| {},
    )
}

/// [`lowest_eigenpairs`] with a preconditioner.
///
/// `precond` applies `T` to the residual block on each expansion.
/// `None` skips that product and matches [`lowest_eigenpairs`] bit for bit,
/// including the values, vectors, residuals, and iteration count.
///
/// # Errors
///
/// The same errors as [`lowest_eigenpairs`]. A preconditioner that returns
/// the wrong shape or a non-finite value is [`Error::EigenInput`].
pub fn lowest_eigenpairs_precond<H, P>(
    h: &H,
    precond: Option<&P>,
    x: ArrayView1<f64>,
    seed: ArrayView2<f64>,
    tol: f64,
    max_iter: usize,
) -> Result<Eigenpairs>
where
    H: ApplyHessian + ?Sized,
    P: ApplyBlockPreconditioner + ?Sized,
{
    solve_block_lobpcg(&Plain(h), precond, x, seed, tol, max_iter, &mut |_| {})
}

/// [`lowest_eigenpairs_precond`] on the subspace selected by `project`.
///
/// `project` is applied to the seed, to each product, and to each search
/// direction. The identity callback matches [`lowest_eigenpairs_precond`].
/// A rigid horizontal projector drops the translation modes, and the
/// rotation modes as well when the projector removes them.
///
/// # Errors
///
/// The same errors as [`lowest_eigenpairs_precond`].
pub fn lowest_eigenpairs_projected<H, P, F>(
    h: &H,
    precond: Option<&P>,
    x: ArrayView1<f64>,
    seed: ArrayView2<f64>,
    tol: f64,
    max_iter: usize,
    project: &mut F,
) -> Result<Eigenpairs>
where
    H: ApplyHessian + ?Sized,
    P: ApplyBlockPreconditioner + ?Sized,
    F: FnMut(&mut Array1<f64>) + ?Sized,
{
    solve_block_lobpcg(&Plain(h), precond, x, seed, tol, max_iter, project)
}

/// [`lowest_eigenpairs_precond`] on a fallible action.
///
/// The iterates match [`lowest_eigenpairs_precond`] on the same products.
/// The first product error ends the solve with [`Error::Host`], and
/// nothing is evaluated after it.
///
/// # Errors
///
/// The errors of [`lowest_eigenpairs_precond`], and [`Error::Host`].
pub fn try_lowest_eigenpairs_precond<H, P>(
    h: &H,
    precond: Option<&P>,
    x: ArrayView1<f64>,
    seed: ArrayView2<f64>,
    tol: f64,
    max_iter: usize,
) -> Result<Eigenpairs>
where
    H: TryApplyHessian + ?Sized,
    P: ApplyBlockPreconditioner + ?Sized,
{
    solve_block_lobpcg(&Fallible(h), precond, x, seed, tol, max_iter, &mut |_| {})
}

/// Residual test of [`try_block_lobpcg`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum BlockResidualStop {
    /// `||r|| ≤ tol (1 + |θ|)`, the stop of [`lowest_eigenpairs`].
    /// `tol` must be positive.
    #[default]
    Relative,
    /// `||r|| ≤ tol`. `tol` may be zero.
    Absolute,
}

/// Images of the Ritz block after an expansion of [`try_block_lobpcg`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum BlockRitzProducts {
    /// Apply `H` to the Ritz block after every expansion. This is the
    /// product count of [`lowest_eigenpairs`].
    #[default]
    Refresh,
    /// Keep the mixed images from the Rayleigh–Ritz step instead of
    /// applying `H` again.
    ///
    /// The seed still costs one product per column. A linear product,
    /// including a mildly nonsymmetric one, keeps those images consistent
    /// with a fresh product. Additive noise on the scale of the tolerance
    /// can make the mixed residual, and so [`Eigenpair::residual`],
    /// smaller than a fresh residual.
    Reuse,
}

/// Knobs for [`try_block_lobpcg`].
///
/// Start with [`BlockLobpcgOptions::new`] and chain the `with_*` setters.
/// The defaults are the relative residual of [`lowest_eigenpairs`], a fresh
/// product on the Ritz block after every expansion, and no conjugate
/// direction. The solve checks the values.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct BlockLobpcgOptions {
    /// Residual tolerance, read by [`Self::stop`].
    pub tol: f64,
    /// Cap on block expansions. Must be positive.
    pub max_iter: usize,
    /// Residual test. [`BlockResidualStop::Relative`] in [`Self::new`].
    pub stop: BlockResidualStop,
    /// Ritz images. [`BlockRitzProducts::Refresh`] in [`Self::new`].
    pub ritz_products: BlockRitzProducts,
    /// Conjugate direction from a solve that stopped short of the
    /// residual. `None` in [`Self::new`].
    ///
    /// The shape is `(n, m)`. The solve requires `m ≤ k`, one row per
    /// unknown, and a finite entry in every column. The solve treats
    /// `m = 0` as no direction. Columns already in the trial space are
    /// dropped before a product is spent on them. A seed that already
    /// meets the residual spends none.
    pub direction: Option<Array2<f64>>,
}

impl BlockLobpcgOptions {
    /// Relative stop, a fresh Ritz product, and no conjugate direction.
    ///
    /// `tol` and `max_iter` are checked when the solve runs.
    #[must_use]
    pub fn new(tol: f64, max_iter: usize) -> Self {
        Self {
            tol,
            max_iter,
            stop: BlockResidualStop::Relative,
            ritz_products: BlockRitzProducts::Refresh,
            direction: None,
        }
    }
}

with_setters!(BlockLobpcgOptions {
    with_tol => tol: val f64,
    with_max_iter => max_iter: val usize,
    with_stop => stop: val BlockResidualStop,
    with_ritz_products => ritz_products: val BlockRitzProducts,
    with_direction => direction: opt Array2<f64>,
});

/// Pairs from [`try_block_lobpcg`], plus the conjugate direction to carry.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct BlockLobpcg {
    /// The k lowest pairs, lowest value first, and the product count.
    pub eigenpairs: Eigenpairs,
    /// Conjugate direction when the solve stopped short of the residual.
    ///
    /// `None` when the residual test passed, and `None` when every column
    /// was dropped. Otherwise the shape is `(n, m)` with `1 ≤ m ≤ k`.
    /// The next solve deflates these columns against its seed.
    pub direction: Option<Array2<f64>>,
}

/// Block LOBPCG on a fallible product, with [`BlockLobpcgOptions`].
///
/// The defaults take the iterates, residuals and product counts of
/// [`try_lowest_eigenpairs`]. [`BlockResidualStop::Absolute`] stops at
/// `||r|| ≤ tol` and accepts `tol = 0`. [`BlockRitzProducts::Reuse`] keeps
/// the mixed images of each expansion. [`BlockLobpcgOptions::with_direction`] supplies the
/// conjugate direction, and [`BlockLobpcg::direction`] returns the one to
/// carry when the solve stops on the cap. Passing that direction is
/// optional: a later product can be a different operator, and the old
/// direction can raise the next residual.
///
/// The preconditioner is the identity and there is no tangent projector.
/// [`lowest_eigenpairs_precond`] and [`lowest_eigenpairs_projected`] keep
/// those controls.
///
/// # Errors
///
/// The errors of [`try_lowest_eigenpairs`]. An absolute tolerance that is
/// negative or non-finite is [`Error::EigenInput`], and so is a conjugate
/// direction with the wrong shape, more than `k` columns, or a non-finite
/// entry. The solve does not panic on these inputs. The first product
/// error is [`Error::Host`], and nothing is evaluated after it.
///
/// # Examples
///
/// ```
/// use ndarray::{Array1, Array2, ArrayView1};
/// use rgmin::{BlockLobpcgOptions, BlockResidualStop, TryApplyHessian, try_block_lobpcg};
///
/// struct Diag;
/// impl TryApplyHessian for Diag {
///     type Error = std::io::Error;
///     fn try_apply_hessian(
///         &self,
///         _x: ArrayView1<f64>,
///         v: ArrayView1<f64>,
///     ) -> Result<Array1<f64>, Self::Error> {
///         let lam = [1.0, -2.0, 4.0];
///         Ok(Array1::from_iter(
///             lam.iter().zip(v.iter()).map(|(l, vi)| l * vi),
///         ))
///     }
/// }
///
/// let x = Array1::zeros(3);
/// let mut seed = Array2::zeros((3, 2));
/// seed[(0, 0)] = 1.0;
/// seed[(1, 0)] = 0.2;
/// seed[(1, 1)] = 0.2;
/// seed[(2, 1)] = 1.0;
/// let options = BlockLobpcgOptions::new(1e-8, 20).with_stop(BlockResidualStop::Absolute);
/// let found = try_block_lobpcg(&Diag, x.view(), seed.view(), &options).unwrap();
/// assert!((found.eigenpairs.pairs[0].value + 2.0).abs() < 1e-6);
/// assert!(found.eigenpairs.pairs.iter().all(|pair| pair.converged));
/// assert!(found.direction.is_none());
/// ```
pub fn try_block_lobpcg<H: TryApplyHessian + ?Sized>(
    h: &H,
    x: ArrayView1<f64>,
    seed: ArrayView2<f64>,
    options: &BlockLobpcgOptions,
) -> Result<BlockLobpcg> {
    let (eigenpairs, direction) = solve_block_lobpcg_with(
        &Fallible(h),
        None::<&IdentityPreconditioner>,
        x,
        seed,
        options.tol,
        options.max_iter,
        &mut |_| {},
        BlockKnobs {
            absolute: options.stop == BlockResidualStop::Absolute,
            reuse: options.ritz_products == BlockRitzProducts::Reuse,
            direction: options.direction.clone(),
        },
    )?;
    Ok(BlockLobpcg {
        eigenpairs,
        direction,
    })
}

#[derive(Default)]
struct BlockKnobs {
    absolute: bool,
    reuse: bool,
    direction: Option<Array2<f64>>,
}

fn residuals_met(residuals: &[Array1<f64>], evals: &[f64], tol: f64, absolute: bool) -> bool {
    residuals.iter().zip(evals).all(|(residual, theta)| {
        let norm = nrm2(residual.view());
        if absolute {
            norm.is_finite() && norm <= tol
        } else {
            norm.is_finite() && norm <= tol * (1.0 + theta.abs())
        }
    })
}

fn solve_block_lobpcg<H, P, F>(
    h: &H,
    precond: Option<&P>,
    x: ArrayView1<f64>,
    seed: ArrayView2<f64>,
    tol: f64,
    max_iter: usize,
    project: &mut F,
) -> Result<Eigenpairs>
where
    H: BlockAction + ?Sized,
    P: ApplyBlockPreconditioner + ?Sized,
    F: FnMut(&mut Array1<f64>) + ?Sized,
{
    solve_block_lobpcg_with(
        h,
        precond,
        x,
        seed,
        tol,
        max_iter,
        project,
        BlockKnobs::default(),
    )
    .map(|(pairs, _direction)| pairs)
}

fn solve_block_lobpcg_with<H, P, F>(
    h: &H,
    precond: Option<&P>,
    x: ArrayView1<f64>,
    seed: ArrayView2<f64>,
    tol: f64,
    max_iter: usize,
    project: &mut F,
    knobs: BlockKnobs,
) -> Result<(Eigenpairs, Option<Array2<f64>>)>
where
    H: BlockAction + ?Sized,
    P: ApplyBlockPreconditioner + ?Sized,
    F: FnMut(&mut Array1<f64>) + ?Sized,
{
    let BlockKnobs {
        absolute,
        reuse,
        direction,
    } = knobs;
    let (n, k) = seed.dim();
    if k == 0 || k > n {
        return Err(Error::EigenBlock { k, dim: n });
    }
    if x.len() != n {
        return Err(Error::Dim {
            got: x.len(),
            dim: n,
        });
    }
    if absolute {
        if !(tol.is_finite() && tol >= 0.0) {
            return Err(eigen_input("tolerance must be non-negative and finite"));
        }
    } else if !(tol.is_finite() && tol > 0.0) {
        return Err(eigen_input("tolerance must be positive and finite"));
    }
    if max_iter == 0 {
        return Err(eigen_input("iteration cap must be positive"));
    }
    if x.iter().any(|v| !v.is_finite()) || seed.iter().any(|v| !v.is_finite()) {
        return Err(eigen_input("non-finite value"));
    }
    let mut pending = match direction {
        Some(block) if block.ncols() == 0 => None,
        Some(block) => {
            if block.nrows() != n {
                return Err(eigen_input(
                    "conjugate direction length does not match the dimension",
                ));
            }
            if block.ncols() > k {
                return Err(eigen_input("conjugate direction is wider than the block"));
            }
            if block.iter().any(|value| !value.is_finite()) {
                return Err(eigen_input("non-finite value"));
            }
            let mut cols: Vec<Array1<f64>> = (0..block.ncols())
                .map(|column| block.column(column).to_owned())
                .collect();
            for column in &mut cols {
                project(column);
            }
            Some(cols)
        }
        None => None,
    };
    let mut cols: Vec<Array1<f64>> = (0..k).map(|j| seed.column(j).to_owned()).collect();
    for column in &mut cols {
        project(column);
    }
    let mut block = orthonormal_block(cols, n, k, project)?;
    let mut search: Vec<Array1<f64>> = Vec::new();
    let mut search_h: Vec<Array1<f64>> = Vec::new();
    let mut carried: Option<Vec<Array1<f64>>> = None;
    let mut actions = 0usize;
    let mut iterations = 0usize;
    let (evals, residuals, all_converged) = loop {
        let mut ax = if let Some(cached) = carried.take() {
            cached
        } else {
            let mut ax = apply_columns(h, x, &block, &mut actions)?;
            for column in &mut ax {
                project(column);
            }
            ax
        };
        let evals = align_block(&mut block, &mut ax)?;
        let residuals = column_residuals(&ax, &block, &evals)?;
        let all_converged = residuals_met(&residuals, &evals, tol, absolute);
        if all_converged || iterations == max_iter {
            break (evals, residuals, all_converged);
        }
        iterations += 1;
        let mut width = Vec::new();
        let mut directions = precondition_residuals(precond, residuals)?;
        for direction in &mut directions {
            project(direction);
        }
        absorb(&block, &mut width, directions);
        let mut width_h = apply_columns(h, x, &width, &mut actions)?;
        for column in &mut width_h {
            project(column);
        }
        let mut locked = block.clone();
        locked.extend(width.iter().cloned());
        let mut locked_h = ax.clone();
        locked_h.extend(width_h.iter().cloned());
        // A carried direction is orthogonalized against the trial block
        // before its product, and only after the seed has missed the stop.
        let (search_use, search_h_use) = if let Some(dirs) = pending.take() {
            let mut kept = Vec::new();
            absorb(&locked, &mut kept, dirs);
            if kept.is_empty() {
                (Vec::new(), Vec::new())
            } else {
                let mut images = apply_columns(h, x, &kept, &mut actions)?;
                for image in &mut images {
                    project(image);
                }
                deflate_directions(&locked, &locked_h, kept, images)?
            }
        } else {
            deflate_directions(
                &locked,
                &locked_h,
                std::mem::take(&mut search),
                std::mem::take(&mut search_h),
            )?
        };
        if width.is_empty() && search_use.is_empty() {
            let residuals = column_residuals(&ax, &block, &evals)?;
            let all_converged = residuals_met(&residuals, &evals, tol, absolute);
            break (evals, residuals, all_converged);
        }
        let mut basis = block.clone();
        basis.extend(width);
        basis.extend(search_use);
        let mut images = ax.clone();
        images.extend(width_h);
        images.extend(search_h_use);
        let (ritz, vecs) = ritz_sorted(&basis, &images)?;
        if ritz.len() < k {
            return Err(eigen_input("Ritz block is short"));
        }
        block = mix(&basis, &vecs, k)?;
        let mut mixed_h = mix(&images, &vecs, k)?;
        rescale_pair(&mut block, &mut mixed_h)?;
        if reuse {
            carried = Some(mixed_h);
        }
        let tail: Vec<Array1<f64>> = basis.into_iter().skip(k).collect();
        let tail_h: Vec<Array1<f64>> = images.into_iter().skip(k).collect();
        let raw_p = mix_rows(&tail, &vecs, k, k)?;
        let raw_ap = mix_rows(&tail_h, &vecs, k, k)?;
        search = Vec::new();
        search_h = Vec::new();
        for (mut dir, mut image) in raw_p.into_iter().zip(raw_ap) {
            project(&mut dir);
            project(&mut image);
            let norm = nrm2(dir.view());
            if norm > BLOCK_DROP && norm.is_finite() {
                search.push(dir);
                search_h.push(image);
            }
        }
    };
    let mut pairs = Vec::with_capacity(k);
    for (vector, (theta, residual_vec)) in block.into_iter().zip(evals.iter().zip(&residuals)) {
        let residual = nrm2(residual_vec.view());
        if !residual.is_finite() || !theta.is_finite() {
            return Err(eigen_input("non-finite residual"));
        }
        let converged = if absolute {
            residual <= tol
        } else {
            residual <= tol * (1.0 + theta.abs())
        };
        pairs.push(Eigenpair {
            vector,
            value: *theta,
            residual,
            converged,
        });
    }
    let direction = if all_converged || search.is_empty() {
        None
    } else {
        let mut outgoing = Array2::zeros((n, search.len()));
        for (column, vector) in search.into_iter().enumerate() {
            outgoing.column_mut(column).assign(&vector);
        }
        Some(outgoing)
    };
    Ok((
        Eigenpairs {
            pairs,
            actions,
            iterations,
        },
        direction,
    ))
}

fn precondition_residuals<P: ApplyBlockPreconditioner + ?Sized>(
    precond: Option<&P>,
    residuals: Vec<Array1<f64>>,
) -> Result<Vec<Array1<f64>>> {
    let Some(precond) = precond else {
        return Ok(residuals);
    };
    if residuals.is_empty() {
        return Ok(residuals);
    }
    let n = residuals[0].len();
    let m = residuals.len();
    if residuals.iter().any(|col| col.len() != n) {
        return Err(eigen_input("preconditioner block is ragged"));
    }
    let mut block = Array2::zeros((n, m));
    for (j, col) in residuals.iter().enumerate() {
        block.column_mut(j).assign(col);
    }
    let image = precond.apply_block_preconditioner(block.view());
    if image.dim() != (n, m) {
        return Err(eigen_input("preconditioner block has the wrong shape"));
    }
    if image.iter().any(|value| !value.is_finite()) {
        return Err(eigen_input("preconditioner was non-finite"));
    }
    Ok((0..m).map(|j| image.column(j).to_owned()).collect())
}

fn orthonormal_block<F>(
    cols: Vec<Array1<f64>>,
    n: usize,
    k: usize,
    project: &mut F,
) -> Result<Vec<Array1<f64>>>
where
    F: FnMut(&mut Array1<f64>) + ?Sized,
{
    let mut basis = Vec::with_capacity(k);
    absorb(&[], &mut basis, cols);
    let mut axis = 0;
    while basis.len() < k && axis < n {
        let mut unit = Array1::zeros(n);
        unit[axis] = 1.0;
        project(&mut unit);
        axis += 1;
        absorb(&[], &mut basis, vec![unit]);
    }
    if basis.len() != k {
        return Err(Error::EigenBlock { k, dim: n });
    }
    Ok(basis)
}

fn absorb(locked: &[Array1<f64>], into: &mut Vec<Array1<f64>>, incoming: Vec<Array1<f64>>) {
    for mut v in incoming {
        for _ in 0..2 {
            for q in locked.iter().chain(into.iter()) {
                let overlap = dot(v.view(), q.view());
                axpy(-overlap, q.view(), &mut v);
            }
        }
        let norm = nrm2(v.view());
        if norm > BLOCK_DROP && norm.is_finite() {
            v.mapv_inplace(|c| c / norm);
            into.push(v);
        }
    }
}

fn apply_columns<H: BlockAction + ?Sized>(
    h: &H,
    x: ArrayView1<f64>,
    cols: &[Array1<f64>],
    actions: &mut usize,
) -> Result<Vec<Array1<f64>>> {
    let n = x.len();
    let mut out = Vec::with_capacity(cols.len());
    for col in cols {
        if col.len() != n {
            return Err(eigen_input(
                "block column length does not match the dimension",
            ));
        }
        let image = h.act(x, col.view())?;
        *actions += 1;
        if image.len() != n {
            return Err(eigen_input(
                "hessian product length does not match the dimension",
            ));
        }
        if image.iter().any(|v| !v.is_finite()) {
            return Err(eigen_input("hessian product was non-finite"));
        }
        out.push(image);
    }
    Ok(out)
}

fn ritz_sorted(q: &[Array1<f64>], aq: &[Array1<f64>]) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    let m = q.len();
    if m == 0 || aq.len() != m {
        return Err(eigen_input("empty trial subspace"));
    }
    let mut gram = vec![vec![0.0; m]; m];
    for i in 0..m {
        for j in 0..=i {
            let value = dot(q[i].view(), aq[j].view());
            if !value.is_finite() {
                return Err(eigen_input("non-finite Rayleigh entry"));
            }
            gram[i][j] = value;
            gram[j][i] = value;
        }
    }
    let (evals, evecs) = jacobi_eigen(&mut gram);
    if evals.iter().any(|v| !v.is_finite()) {
        return Err(eigen_input("non-finite Ritz value"));
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| evals[a].total_cmp(&evals[b]));
    let evals: Vec<f64> = order.iter().map(|&i| evals[i]).collect();
    let mut sorted = vec![vec![0.0; m]; m];
    for (new_col, &old_col) in order.iter().enumerate() {
        for row in 0..m {
            let coeff = evecs[row][old_col];
            if !coeff.is_finite() {
                return Err(eigen_input("non-finite Ritz vector"));
            }
            sorted[row][new_col] = coeff;
        }
    }
    Ok((evals, sorted))
}

fn align_block(cols: &mut Vec<Array1<f64>>, images: &mut Vec<Array1<f64>>) -> Result<Vec<f64>> {
    let (evals, vecs) = ritz_sorted(cols, images)?;
    let k = cols.len();
    let new_cols = mix(cols, &vecs, k)?;
    let new_images = mix(images, &vecs, k)?;
    *cols = new_cols;
    *images = new_images;
    rescale_pair(cols, images)?;
    Ok(evals.into_iter().take(k).collect())
}

fn mix(basis: &[Array1<f64>], evecs: &[Vec<f64>], cols: usize) -> Result<Vec<Array1<f64>>> {
    mix_rows(basis, evecs, 0, cols)
}

fn mix_rows(
    basis: &[Array1<f64>],
    evecs: &[Vec<f64>],
    row0: usize,
    cols: usize,
) -> Result<Vec<Array1<f64>>> {
    let n = basis.first().map_or(0, |v| v.len());
    let mut out = Vec::with_capacity(cols);
    for col in 0..cols {
        let mut y = Array1::zeros(n);
        for (i, vector) in basis.iter().enumerate() {
            let coeff = evecs
                .get(row0 + i)
                .and_then(|row| row.get(col))
                .copied()
                .ok_or_else(|| eigen_input("Ritz coefficient is missing"))?;
            axpy(coeff, vector.view(), &mut y);
        }
        out.push(y);
    }
    Ok(out)
}

fn rescale_pair(cols: &mut [Array1<f64>], images: &mut [Array1<f64>]) -> Result<()> {
    if cols.len() != images.len() {
        return Err(eigen_input("paired block lengths differ"));
    }
    for (vector, image) in cols.iter_mut().zip(images.iter_mut()) {
        let norm = nrm2(vector.view());
        if norm <= BLOCK_DROP || !norm.is_finite() {
            return Err(eigen_input("Ritz vector vanished"));
        }
        if (norm - 1.0).abs() > 1e-12 {
            vector.mapv_inplace(|c| c / norm);
            image.mapv_inplace(|c| c / norm);
        }
    }
    Ok(())
}

fn column_residuals(
    images: &[Array1<f64>],
    cols: &[Array1<f64>],
    evals: &[f64],
) -> Result<Vec<Array1<f64>>> {
    if images.len() != cols.len() || evals.len() < cols.len() {
        return Err(eigen_input("residual block is incomplete"));
    }
    let mut out = Vec::with_capacity(cols.len());
    for i in 0..cols.len() {
        let mut residual = images[i].clone();
        axpy(-evals[i], cols[i].view(), &mut residual);
        out.push(residual);
    }
    Ok(out)
}

type PairBlock = (Vec<Array1<f64>>, Vec<Array1<f64>>);

fn deflate_directions(
    locked: &[Array1<f64>],
    locked_h: &[Array1<f64>],
    dirs: Vec<Array1<f64>>,
    images: Vec<Array1<f64>>,
) -> Result<PairBlock> {
    if locked.len() != locked_h.len() || dirs.len() != images.len() {
        return Err(eigen_input("paired block lengths differ"));
    }
    let mut kept = Vec::new();
    let mut kept_h = Vec::new();
    for (mut dir, mut image) in dirs.into_iter().zip(images) {
        if dir.len() != image.len() {
            return Err(eigen_input("paired block lengths differ"));
        }
        for _ in 0..2 {
            for (basis, basis_h) in locked
                .iter()
                .zip(locked_h.iter())
                .chain(kept.iter().zip(kept_h.iter()))
            {
                let overlap = dot(dir.view(), basis.view());
                axpy(-overlap, basis.view(), &mut dir);
                axpy(-overlap, basis_h.view(), &mut image);
            }
        }
        let norm = nrm2(dir.view());
        if norm > BLOCK_DROP && norm.is_finite() {
            dir.mapv_inplace(|c| c / norm);
            image.mapv_inplace(|c| c / norm);
            if image.iter().any(|c| !c.is_finite()) {
                return Err(eigen_input("non-finite search direction"));
            }
            kept.push(dir);
            kept_h.push(image);
        }
    }
    Ok((kept, kept_h))
}

#[cfg(test)]
fn gram_inf_error(q: &[Array1<f64>]) -> f64 {
    let k = q.len();
    let mut worst: f64 = 0.0;
    for i in 0..k {
        for j in i..k {
            let g = dot(q[i].view(), q[j].view());
            let t = if i == j { 1.0 } else { 0.0 };
            worst = worst.max((g - t).abs());
        }
    }
    worst
}

/// Jónsson dimer with Heyden plane rotations.
///
/// The dimer axis is the current mode. One Hessian action gives the
/// curvature `C = N·HN` and the rotational force `F_rot = HN − C N`.
/// A Rayleigh-Ritz solve selects the lower-curvature axis in the plane
/// `{N, Θ}`, with `Θ = F_rot/‖F_rot‖`. The Hessian is fixed at `x`, so
/// its action rotates with the axis and each plane needs one new action.
fn dimer<H, F>(
    h: &H,
    x: ArrayView1<f64>,
    seed: ArrayView1<f64>,
    params: &EigenParams,
    project: &mut F,
) -> LowestMode
where
    H: ApplyHessian + ?Sized,
    F: FnMut(&mut Array1<f64>),
{
    let mut nvec = seed.to_owned();
    project(&mut nvec);
    nvec = normalize(nvec);
    let max_rot = if params.max_iter == 0 {
        20
    } else {
        params.max_iter
    };
    let tol = params.tolerance();
    let mut hn = h.apply_hessian(x, nvec.view());
    project(&mut hn);
    let mut actions = 1;
    let mut curvature = 0.0;
    for _ in 0..max_rot {
        curvature = dot(hn.view(), nvec.view());
        let mut frot = hn.clone();
        axpy(-curvature, nvec.view(), &mut frot);
        // Near convergence the division by `frn` magnifies rounding in the
        // removed directions, where the curvature may be lower.
        project(&mut frot);
        let frn = nrm2(frot.view());
        if frn <= tol {
            break;
        }
        let theta = &frot / frn;
        let mut ht = h.apply_hessian(x, theta.view());
        project(&mut ht);
        actions += 1;
        let b = dot(nvec.view(), ht.view());
        let c_th = dot(theta.view(), ht.view());
        let phi = 0.5 * rgsafemath_core::atan2_certified(2.0 * b, curvature - c_th);
        let (si, co) = rgsafemath_core::sincos_certified(phi);
        let c1 = co * co * curvature + 2.0 * co * si * b + si * si * c_th;
        let c2 = si * si * curvature - 2.0 * co * si * b + co * co * c_th;
        let (cuse, suse, cval) = if c1 <= c2 {
            (co, si, c1)
        } else {
            (-si, co, c2)
        };
        let mut next = nvec.mapv(|v| v * cuse);
        axpy(suse, theta.view(), &mut next);
        project(&mut next);
        let mut hnext = hn.mapv(|v| v * cuse);
        axpy(suse, ht.view(), &mut hnext);
        hn = hnext / nrm2(next.view());
        nvec = normalize(next);
        curvature = cval;
    }
    let mut frot = hn;
    axpy(-curvature, nvec.view(), &mut frot);
    project(&mut frot);
    let residual = nrm2(frot.view());
    LowestMode::tested(nvec, curvature, actions, residual, tol)
}

type Ritz = (f64, Array1<f64>, Array1<f64>, Array1<f64>);

struct Subspace {
    q: Vec<Array1<f64>>,
    aq: Vec<Array1<f64>>,
    actions: usize,
}

impl Subspace {
    fn with_capacity(m: usize) -> Self {
        Self {
            q: Vec::with_capacity(m),
            aq: Vec::with_capacity(m),
            actions: 0,
        }
    }

    fn try_append_projected<H, F>(
        &mut self,
        h: &H,
        x: ArrayView1<f64>,
        mut v: Array1<f64>,
        project: &mut F,
    ) -> bool
    where
        H: ApplyHessian + ?Sized,
        F: FnMut(&mut Array1<f64>),
    {
        project(&mut v);
        for qi in &self.q {
            let overlap = dot(v.view(), qi.view());
            axpy(-overlap, qi.view(), &mut v);
        }
        let b = nrm2(v.view());
        if b <= 1e-12 {
            return false;
        }
        v.mapv_inplace(|c| c / b);
        let mut av = h.apply_hessian(x, v.view());
        project(&mut av);
        self.actions += 1;
        self.q.push(v);
        self.aq.push(av);
        true
    }

    fn ritz(&self, n: usize) -> Option<Ritz> {
        let k = self.q.len();
        if k == 0 {
            return None;
        }
        let mut t = vec![vec![0.0; k]; k];
        for i in 0..k {
            for j in 0..=i {
                let value = dot(self.q[i].view(), self.aq[j].view());
                t[i][j] = value;
                t[j][i] = value;
            }
        }
        let (evals, evecs) = jacobi_eigen(&mut t);
        let lowest = argmin(&evals);
        let mut mode = Array1::zeros(n);
        let mut amode = Array1::zeros(n);
        for i in 0..k {
            axpy(evecs[i][lowest], self.q[i].view(), &mut mode);
            axpy(evecs[i][lowest], self.aq[i].view(), &mut amode);
        }
        let nrm = nrm2(mode.view());
        if nrm <= 1e-14 {
            return None;
        }
        mode.mapv_inplace(|c| c / nrm);
        amode.mapv_inplace(|c| c / nrm);
        let theta = evals[lowest];
        let mut residual = amode.clone();
        axpy(-theta, mode.view(), &mut residual);
        for qi in &self.q {
            let overlap = dot(residual.view(), qi.view());
            axpy(-overlap, qi.view(), &mut residual);
        }
        Some((theta, mode, residual, amode))
    }
}

fn rayleigh_ritz<H, F>(
    h: &H,
    x: ArrayView1<f64>,
    seed: ArrayView1<f64>,
    params: &EigenParams,
    project: &mut F,
) -> LowestMode
where
    H: ApplyHessian + ?Sized,
    F: FnMut(&mut Array1<f64>),
{
    let n = seed.len();
    let m = params.krylov_dim(n);
    let tol = params.tolerance();
    let mut space = Subspace::with_capacity(m);
    if !space.try_append_projected(h, x, seed.to_owned(), project) {
        let mut unit = Array1::zeros(n);
        unit[0] = 1.0;
        space.try_append_projected(h, x, unit, project);
    }
    let mut last = LowestMode::tested(
        normalize(seed.to_owned()),
        0.0,
        space.actions,
        f64::NAN,
        tol,
    );
    while space.q.len() <= m {
        let Some((theta, mode, residual, _)) = space.ritz(n) else {
            break;
        };
        let rnorm = nrm2(residual.view());
        last = LowestMode::tested(mode, theta, space.actions, rnorm, tol);
        if last.converged {
            break;
        }
        if space.q.len() >= m {
            break;
        }
        if !space.try_append_projected(h, x, residual, project) {
            break;
        }
    }
    last
}

fn project_against(u: ArrayView1<f64>, v: &mut Array1<f64>) {
    let overlap = dot(v.view(), u);
    axpy(-overlap, u, v);
}

fn apply_jd<H, F>(
    h: &H,
    x: ArrayView1<f64>,
    u: ArrayView1<f64>,
    theta: f64,
    p: ArrayView1<f64>,
    project: &mut F,
) -> Array1<f64>
where
    H: ApplyHessian + ?Sized,
    F: FnMut(&mut Array1<f64>),
{
    let mut w = p.to_owned();
    project_against(u, &mut w);
    project(&mut w);
    let mut hw = h.apply_hessian(x, w.view());
    project(&mut hw);
    axpy(-theta, w.view(), &mut hw);
    project_against(u, &mut hw);
    project(&mut hw);
    hw
}

/// Matrix-free Jacobi-Davidson correction: CG on
/// `(I-uu^T)(H-θI)(I-uu^T) t = -r`, `t ⊥ u`.
fn jd_correction<H, P, F>(
    h: &H,
    x: ArrayView1<f64>,
    u: ArrayView1<f64>,
    theta: f64,
    residual: ArrayView1<f64>,
    max_inner: usize,
    actions: &mut usize,
    t: &P,
    project: &mut F,
) -> Option<Array1<f64>>
where
    H: ApplyHessian + ?Sized,
    P: ApplyPreconditioner + ?Sized,
    F: FnMut(&mut Array1<f64>),
{
    let n = residual.len();
    let mut b = residual.to_owned();
    b.mapv_inplace(|c| -c);
    project_against(u, &mut b);
    project(&mut b);
    let mut sol = Array1::zeros(n);
    let mut r = b;
    let mut z = t.apply_preconditioner(x, r.view());
    project(&mut z);
    project_against(u, &mut z);
    project(&mut z);
    let mut p = z.clone();
    let mut rsold = dot(r.view(), z.view());
    if rsold.abs() <= 1e-30 {
        return None;
    }
    for _ in 0..max_inner {
        let ap = apply_jd(h, x, u, theta, p.view(), project);
        *actions += 1;
        let pap = dot(p.view(), ap.view());
        if pap.abs() <= 1e-30 {
            break;
        }
        let alpha = rsold / pap;
        axpy(alpha, p.view(), &mut sol);
        axpy(-alpha, ap.view(), &mut r);
        if nrm2(r.view()) <= 1e-10 {
            break;
        }
        z = t.apply_preconditioner(x, r.view());
        project(&mut z);
        project_against(u, &mut z);
        project(&mut z);
        let rsnew = dot(r.view(), z.view());
        let beta = rsnew / rsold;
        let mut p_new = z;
        axpy(beta, p.view(), &mut p_new);
        p = p_new;
        rsold = rsnew;
    }
    project_against(u, &mut sol);
    project(&mut sol);
    if nrm2(sol.view()) <= 1e-14 {
        None
    } else {
        Some(sol)
    }
}

fn jacobi_davidson<H, P, F>(
    h: &H,
    x: ArrayView1<f64>,
    seed: ArrayView1<f64>,
    params: &EigenParams,
    t: &P,
    project: &mut F,
) -> LowestMode
where
    H: ApplyHessian + ?Sized,
    P: ApplyPreconditioner + ?Sized,
    F: FnMut(&mut Array1<f64>),
{
    let n = seed.len();
    let m = params.krylov_dim(n);
    let tol = params.tolerance();
    let inner = (n / 4).clamp(4, 16);
    let mut space = Subspace::with_capacity(m);
    if !space.try_append_projected(h, x, seed.to_owned(), project) {
        let mut unit = Array1::zeros(n);
        unit[0] = 1.0;
        space.try_append_projected(h, x, unit, project);
    }
    let mut last = LowestMode::tested(
        normalize(seed.to_owned()),
        0.0,
        space.actions,
        f64::NAN,
        tol,
    );
    let mut extra_actions = 0;
    while space.q.len() <= m {
        let Some((theta, mode, residual, _)) = space.ritz(n) else {
            break;
        };
        let rnorm = nrm2(residual.view());
        last = LowestMode::tested(
            mode.clone(),
            theta,
            space.actions + extra_actions,
            rnorm,
            tol,
        );
        if last.converged {
            break;
        }
        if space.q.len() >= m {
            break;
        }
        let next = jd_correction(
            h,
            x,
            mode.view(),
            theta,
            residual.view(),
            inner,
            &mut extra_actions,
            t,
            project,
        )
        .unwrap_or(residual);
        if !space.try_append_projected(h, x, next, project) {
            break;
        }
    }
    last.actions = space.actions + extra_actions;
    last
}

fn lobpcg<H, P, F>(
    h: &H,
    x: ArrayView1<f64>,
    seed: ArrayView1<f64>,
    params: &EigenParams,
    t: &P,
    project: &mut F,
) -> LowestMode
where
    H: ApplyHessian + ?Sized,
    P: ApplyPreconditioner + ?Sized,
    F: FnMut(&mut Array1<f64>),
{
    let n = seed.len();
    let tol = params.tolerance();
    let max_iter = params.iterations(n);
    let mut q0 = seed.to_owned();
    project(&mut q0);
    let mut vec = normalize(q0);
    let mut avec = h.apply_hessian(x, vec.view());
    project(&mut avec);
    let mut actions = 1;
    let mut p: Option<Array1<f64>> = None;
    let mut theta = dot(vec.view(), avec.view());
    for _ in 0..max_iter {
        let mut residual = avec.clone();
        axpy(-theta, vec.view(), &mut residual);
        project(&mut residual);
        if nrm2(residual.view()) <= tol * (1.0 + theta.abs()) {
            break;
        }
        residual = t.apply_preconditioner(x, residual.view());
        project(&mut residual);
        let mut space = Subspace::with_capacity(3);
        space.q.push(vec.clone());
        space.aq.push(avec.clone());
        if !space.try_append_projected(h, x, residual, project) {
            break;
        }
        if let Some(dir) = p.take() {
            space.try_append_projected(h, x, dir, project);
        }
        actions += space.actions;
        let Some((new_theta, new_vec, _, new_avec)) = space.ritz(n) else {
            break;
        };
        let mut dir = new_vec.clone();
        axpy(-1.0, vec.view(), &mut dir);
        project(&mut dir);
        vec = new_vec;
        avec = new_avec;
        theta = new_theta;
        if nrm2(dir.view()) > 1e-14 {
            p = Some(dir);
        }
    }
    let mut defect = avec;
    axpy(-theta, vec.view(), &mut defect);
    project(&mut defect);
    let residual = nrm2(defect.view());
    LowestMode::tested(vec, theta, actions, residual, tol)
}

fn argmin(vals: &[f64]) -> usize {
    let mut best = 0;
    for i in 1..vals.len() {
        if vals[i] < vals[best] {
            best = i;
        }
    }
    best
}

/// [`normalize`] leaves a vector of this norm or less as it is.
const NORMALIZE_FLOOR: f64 = 1e-14;

fn normalize(mut v: Array1<f64>) -> Array1<f64> {
    let n = nrm2(v.view());
    if n > NORMALIZE_FLOOR {
        v.mapv_inplace(|c| c / n);
    }
    v
}

/// Ascending eigenvalues and column eigenvectors of a small symmetric matrix,
/// or NaN in every place when it has no finite spectrum. `a` becomes the
/// diagonal matrix of the values.
fn jacobi_eigen(a: &mut [Vec<f64>]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a.len();
    let flat: Vec<f64> = a.iter().flatten().copied().collect();
    let (values, vectors) = crate::small_eigen::jacobi_spectrum(&flat, n);
    for (i, row) in a.iter_mut().enumerate() {
        row.fill(0.0);
        row[i] = values[i];
    }
    let vectors = (0..n).map(|row| vectors[row * n..(row + 1) * n].to_vec());
    (values, vectors.collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;
    use crate::hvp::HvpOracle;
    use ndarray::{Array2, array};

    #[cfg(rgmin_has_slepc)]
    struct SlepcTestHost;

    #[cfg(rgmin_has_slepc)]
    #[link(name = "slepc")]
    unsafe extern "C" {
        fn SlepcInitializeNoArguments() -> std::ffi::c_int;
        fn SlepcFinalize() -> std::ffi::c_int;
    }

    #[cfg(rgmin_has_slepc)]
    impl Drop for SlepcTestHost {
        fn drop(&mut self) {
            assert_eq!(unsafe { SlepcFinalize() }, 0);
        }
    }

    // Each host owns one initialization/finalization pair. Child processes
    // keep MPI state independent of concurrently executing Rust tests.
    #[cfg(rgmin_has_slepc)]
    fn slepc_test_host(test: &str) -> Option<SlepcTestHost> {
        const CASE: &str = "RGMIN_SLEPC_TEST_HOST";
        if std::env::var(CASE).ok().as_deref() == Some(test) {
            assert_eq!(unsafe { SlepcInitializeNoArguments() }, 0);
            return Some(SlepcTestHost);
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--test-threads=1", "--nocapture"])
            .env(CASE, test)
            .output()
            .expect("run SLEPc host test");
        assert!(
            output.status.success(),
            "SLEPc host failed: {}\n{}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        None
    }

    #[allow(clippy::type_complexity)]
    fn gapped_diag(
        n: usize,
    ) -> HvpOracle<
        impl Fn(ArrayView1<f64>) -> (f64, Array1<f64>) + Send + Sync,
        impl Fn(ArrayView1<f64>, ArrayView1<f64>) -> Array1<f64> + Send + Sync,
    > {
        HvpOracle::unbounded(
            n,
            move |x| {
                let t = x[0];
                let mut g = Array1::zeros(n);
                g[0] = 4.0 * t * (t * t - 1.0);
                for i in 1..n {
                    g[i] = 4.0 * x[i];
                }
                let e = (t * t - 1.0) * (t * t - 1.0)
                    + 2.0 * x.iter().skip(1).map(|c| c * c).sum::<f64>();
                (e, g)
            },
            move |_x, v| {
                let mut hv = Array1::zeros(n);
                hv[0] = -8.0 * v[0];
                for i in 1..n {
                    hv[i] = 4.0 * v[i];
                }
                hv
            },
        )
    }

    fn dense_column_actions<H: ApplyHessian>(h: &H, x: ArrayView1<f64>, n: usize) -> LowestMode {
        let mut mat = vec![vec![0.0; n]; n];
        let mut actions = 0;
        for i in 0..n {
            let mut e = Array1::zeros(n);
            e[i] = 1.0;
            let he = h.apply_hessian(x, e.view());
            actions += 1;
            for j in 0..n {
                mat[j][i] = he[j];
            }
        }
        let (evals, evecs) = jacobi_eigen(&mut mat);
        let lowest = argmin(&evals);
        let mut mode = Array1::zeros(n);
        for i in 0..n {
            mode[i] = evecs[i][lowest];
        }
        LowestMode::tested(normalize(mode), evals[lowest], actions, 0.0, 1e-8)
    }

    #[test]
    fn recovers_the_downhill_axis_of_a_double_well_hessian() {
        let h = gapped_diag(6);
        let x = Array1::zeros(6);
        let seed = array![0.2, 0.7, 0.1, 0.0, 0.0, 0.0];
        let mode = lowest_eigenpair(&h, x.view(), seed.view(), 6).unwrap();
        assert!(mode.value < 0.0, "saddle curvature {}", mode.value);
        assert!(
            mode.vector[0].abs() > 0.9,
            "mode should lie on x, got {:?}",
            mode.vector
        );
        assert!(mode.actions <= 6);
    }

    #[test]
    fn an_empty_seed_is_a_dimension_error() {
        let h = gapped_diag(4);
        let x = Array1::zeros(4);
        let err = lowest_eigenpair(&h, x.view(), Array1::zeros(0).view(), 4).unwrap_err();
        assert!(matches!(err, Error::Dim { got: 0, .. }));
    }

    #[test]
    fn schema_ordinals_are_the_closed_enum() {
        for raw in 0u8..=15 {
            let kind = EigensolverKind::from_ordinal(raw).expect("ordinal in range");
            assert_eq!(kind as u8, raw);
        }
        assert!(EigensolverKind::from_ordinal(16).is_none());
        assert_eq!(EigensolverKind::Lanczos.name(), "lanczos");
        assert_eq!(EigensolverKind::Dimer.name(), "dimer");
        assert_eq!(EigensolverKind::EigenExa.name(), "eigenExa");
        assert_eq!(DENSE_EIGEN_CUTOFF, 512);
    }

    #[test]
    fn chase_degree_and_extra_zero_select_library_defaults() {
        let kick = EigenParams {
            kind: EigensolverKind::Chase,
            nev: 1,
            ..EigenParams::default()
        };
        assert_eq!(kick.chase_degree(), 20);
        assert_eq!(kick.chase_extra(), 8);
        assert_eq!(kick.chase_iterations(), 25);
        assert_ne!(kick.chase_extra(), kick.krylov_dim(32));
        let wide = EigenParams {
            kind: EigensolverKind::Chase,
            nev: 100,
            ..EigenParams::default()
        };
        assert_eq!(wide.chase_extra(), 20);
        let set = EigenParams {
            kind: EigensolverKind::Chase,
            nev: 1,
            degree: 12,
            extra: 4,
            max_iter: 7,
            ..EigenParams::default()
        };
        assert_eq!(set.chase_degree(), 12);
        assert_eq!(set.chase_extra(), 4);
        assert_eq!(set.chase_iterations(), 7);
        let schema = include_str!("../schema/eigen.capnp");
        assert!(schema.contains("degree @5"));
        assert!(schema.contains("extra @6"));
        assert!(!schema.contains("chase_set"));
        #[cfg(not(rgmin_has_chase))]
        assert!(!EigensolverKind::Chase.is_linked());
        #[cfg(rgmin_has_chase)]
        assert!(EigensolverKind::Chase.is_linked());
        assert!(!EigensolverKind::Chase.is_matrix_free());
    }

    #[test]
    fn chase_applyhessian_stays_unavailable_and_does_not_assemble() {
        use std::cell::Cell;
        struct CountH<'a>(&'a Cell<usize>);
        impl ApplyHessian for CountH<'_> {
            fn apply_hessian(&self, _x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
                self.0.set(self.0.get() + 1);
                v.to_owned()
            }
        }
        let actions = Cell::new(0);
        let h = CountH(&actions);
        let x = Array1::zeros(4);
        let seed = array![1.0, 0.0, 0.0, 0.0];
        let err = lowest_mode(
            &h,
            x.view(),
            seed.view(),
            &EigenParams {
                kind: EigensolverKind::Chase,
                ..EigenParams::default()
            },
        )
        .unwrap_err();
        match err {
            Error::EigenUnavailable { kind } => assert_eq!(kind, "chase"),
            other => panic!("expected unavailable, got {other}"),
        }
        assert_eq!(actions.get(), 0, "Chase must not assemble H from actions");
        if !EigensolverKind::Chase.is_linked() {
            let dense = ndarray::Array2::<f64>::zeros((8, 8));
            let seed8 = Array1::from(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
            let err = lowest_mode_chase(
                dense.view(),
                seed8.view(),
                &EigenParams {
                    kind: EigensolverKind::Chase,
                    nev: 1,
                    ..EigenParams::default()
                },
            )
            .unwrap_err();
            match err {
                Error::EigenUnavailable { kind } => assert_eq!(kind, "chase"),
                other => panic!("expected unavailable, got {other}"),
            }
        }
        let kick = EigenParams {
            kind: EigensolverKind::Chase,
            nev: 1,
            ..EigenParams::default()
        };
        assert_eq!(kick.chase_extra(), 8);
        assert_ne!(kick.chase_extra(), 0);
    }

    struct DiagH(Array1<f64>);
    impl ApplyHessian for DiagH {
        fn apply_hessian(&self, _x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
            Array1::from_iter(self.0.iter().zip(v.iter()).map(|(l, vi)| l * vi))
        }
    }

    #[test]
    fn preconditioner_ordinals_are_closed() {
        assert_eq!(
            PreconditionerKind::from_ordinal(0),
            Some(PreconditionerKind::None)
        );
        assert_eq!(
            PreconditionerKind::from_ordinal(1),
            Some(PreconditionerKind::Diagonal)
        );
        assert_eq!(
            PreconditionerKind::from_ordinal(2),
            Some(PreconditionerKind::Block3)
        );
        assert_eq!(
            PreconditionerKind::from_ordinal(3),
            Some(PreconditionerKind::User)
        );
        assert!(PreconditionerKind::from_ordinal(4).is_none());
        assert_eq!(crate::hvp::IdentityPrecond.kind(), PreconditionerKind::None);
    }

    #[test]
    fn lobpcg_none_recovers_gapped_32() {
        let n = 32;
        let mut lam = Array1::from_elem(n, 1.0);
        lam[0] = -2.5;
        let h = DiagH(lam);
        let x = Array1::zeros(n);
        let mut seed = Array1::zeros(n);
        seed[0] = 0.3;
        seed[3] = 0.7;
        seed[11] = 0.2;
        let mode = lowest_mode(
            &h,
            x.view(),
            seed.view(),
            &EigenParams {
                kind: EigensolverKind::Lobpcg,
                max_iter: 16,
                tol: 1e-6,
                ..EigenParams::default()
            },
        )
        .unwrap();
        assert!(mode.value < 0.0);
        assert!(mode.vector[0].abs() > 0.9);
    }

    #[test]
    fn lobpcg_diagonal_uses_fewer_actions_than_none() {
        let n = 32;
        let lam = Array1::from_iter((0..n).map(|i| ((i + 1) as f64).powi(2)));
        let h = DiagH(lam.clone());
        let x = Array1::zeros(n);
        let seed = Array1::ones(n);
        let params = EigenParams {
            kind: EigensolverKind::Lobpcg,
            max_iter: 80,
            tol: 1e-8,
            ..EigenParams::default()
        };
        let none = lowest_mode(&h, x.view(), seed.view(), &params).unwrap();
        let t = DiagonalJacobi::from_diag(lam.view());
        let diag = lowest_mode_precond(&h, x.view(), seed.view(), &params, &t).unwrap();
        assert!((none.value - 1.0).abs() < 1e-4, "None Ritz {}", none.value);
        assert!(
            (diag.value - 1.0).abs() < 1e-4,
            "Diagonal Ritz {}",
            diag.value
        );
        assert!(none.vector[0].abs() > 0.9 && diag.vector[0].abs() > 0.9);
        assert!(
            diag.actions < none.actions,
            "Diagonal {} actions, None {}",
            diag.actions,
            none.actions
        );
    }

    #[test]
    fn lanczos_identity_stops_on_breakdown_without_nan() {
        let h = DiagH(Array1::ones(4));
        let x = Array1::zeros(4);
        let seed = array![1.0, 0.0, 0.0, 0.0];
        let (q, alpha, beta, actions) = lanczos_basis(&h, x.view(), seed.view(), 4, &mut |_| {});
        assert_eq!(q.len(), 1);
        assert_eq!(alpha.len(), 1);
        assert!(beta.is_empty());
        assert!((alpha[0] - 1.0).abs() < 1e-14);
        assert!(q[0].iter().all(|v| v.is_finite()));
        assert_eq!(actions, 1);
        let mode = lanczos(&h, x.view(), seed.view(), 4, &mut |_| {}).unwrap();
        assert!(mode.value.is_finite());
        assert!((mode.value - 1.0).abs() < 1e-12);
        assert!(mode.vector.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn lanczos_reseeds_a_projected_away_rigid_seed() {
        let h = DiagH(Array1::ones(3));
        let x = Array1::zeros(3);
        let seed = array![1.0, 0.0, 0.0];
        let mut remove_rigid = |v: &mut Array1<f64>| v[0] = 0.0;
        let mode = lanczos(&h, x.view(), seed.view(), 3, &mut remove_rigid).unwrap();
        assert!((mode.value - 1.0).abs() < 1e-12, "Ritz {}", mode.value);
        assert!((nrm2(mode.vector.view()) - 1.0).abs() < 1e-12);
        assert!(mode.vector[0].abs() < 1e-12, "mode {:?}", mode.vector);
    }

    #[test]
    fn rayleigh_ritz_applies_the_supplied_projector() {
        use std::cell::Cell;

        let h = DiagH(array![-100.0, 1.0, 2.0]);
        let x = Array1::zeros(3);
        let seed = array![1.0, 1.0, 0.0];
        let calls = Cell::new(0);
        let mut remove_rigid = |v: &mut Array1<f64>| {
            calls.set(calls.get() + 1);
            v[0] = 0.0;
        };
        let mode = lowest_mode_precond_with(
            &h,
            x.view(),
            seed.view(),
            &EigenParams {
                kind: EigensolverKind::RayleighRitz,
                krylov: 3,
                max_iter: 8,
                tol: 1e-10,
                ..EigenParams::default()
            },
            &crate::hvp::IdentityPrecond,
            &mut remove_rigid,
        )
        .unwrap();
        assert!(calls.get() > 0);
        assert!(mode.vector[0].abs() < 1e-12, "mode {:?}", mode.vector);
        assert!((mode.value - 1.0).abs() < 1e-10, "Ritz {}", mode.value);
    }

    fn hdr_diag(n: usize) -> DiagH {
        let mut lam = Array1::zeros(n);
        let lo = 1.0_f64.ln();
        let hi = 1.0e12_f64.ln();
        for i in 0..n {
            let t = i as f64 / (n as f64 - 1.0);
            lam[i] = (lo + t * (hi - lo)).exp();
        }
        DiagH(lam)
    }

    #[test]
    fn lanczos_two_pass_reortho_holds_the_hdr_basis() {
        let n = 80;
        let h = hdr_diag(n);
        let x = Array1::zeros(n);
        let seed = Array1::from_iter((0..n).map(|i| 1.0 + i as f64 / (n as f64 - 1.0)));
        let (q, _alpha, _beta, _actions) =
            lanczos_basis(&h, x.view(), seed.view(), 55, &mut |_| {});
        let err = gram_inf_error(&q);
        assert!(err < 1e-10, "two-pass full reortho Gram inf-error {err}");
    }

    #[test]
    fn lanczos_recovers_the_hdr_lowest_pair() {
        let n = 80;
        let h = hdr_diag(n);
        let x = Array1::zeros(n);
        let mut seed = Array1::from_elem(n, 1e-6);
        seed[0] = 1.0;
        let mode = lanczos(&h, x.view(), seed.view(), 16, &mut |_| {}).unwrap();
        assert!(mode.vector.iter().all(|v| v.is_finite()));
        assert!(
            (mode.value - 1.0).abs() < 2e-3,
            "lowest Ritz {}",
            mode.value
        );
        assert!(mode.vector[0].abs() > 0.99);
    }

    #[test]
    fn lanczos_zero_start_matches_eon_eps_return() {
        let h = DiagH(Array1::ones(4));
        let x = Array1::zeros(4);
        let seed = Array1::zeros(4);
        let (q, alpha, beta, actions) = lanczos_basis(&h, x.view(), seed.view(), 4, &mut |_| {});
        assert!(q.is_empty());
        assert!(alpha.is_empty());
        assert!(beta.is_empty());
        assert_eq!(actions, 0);
        let refused = lanczos(&h, x.view(), seed.view(), 4, &mut |_| {});
        assert!(matches!(refused, Err(Error::EigenInput { .. })));
    }

    #[test]
    fn lanczos_lindep_uses_eon_beta_over_alpha() {
        let h = DiagH(Array1::ones(3));
        let x = Array1::zeros(3);
        let seed = array![1.0, 0.0, 0.0];
        let (q, alpha, beta, _) = lanczos_basis(&h, x.view(), seed.view(), 3, &mut |_| {});
        assert_eq!(q.len(), 1);
        assert!((alpha[0] - 1.0).abs() < 1e-14);
        assert!(beta.is_empty());
    }

    #[test]
    fn dimer_linear_diag_six_is_a_handful_of_actions() {
        let mut lam = Array1::from_elem(6, 0.5);
        lam[0] = -2.5;
        lam[1] = 0.4;
        let h = DiagH(lam);
        let x = Array1::zeros(6);
        let seed = array![0.3, 0.37, 0.44, 0.51, 0.58, 0.65];
        let mode = lowest_mode(
            &h,
            x.view(),
            seed.view(),
            &EigenParams {
                kind: EigensolverKind::Dimer,
                max_iter: 20,
                tol: 1e-8,
                ..EigenParams::default()
            },
        )
        .unwrap();
        assert!((mode.value + 2.5).abs() < 1e-10, "C {}", mode.value);
        assert!(mode.vector[0].abs() > 0.999);
        assert!(
            mode.actions <= 12,
            "Jacobi planes on a 6-D diag should be cheap, got {}",
            mode.actions
        );
    }

    #[test]
    fn dimer_linear_diag_matches_cpp_bench_spectrum() {
        let lam = array![-2.5, 0.4, 0.55, 0.7, 0.85, 1.0];
        let h = DiagH(lam);
        let x = Array1::zeros(6);
        let seed = array![0.3, 0.37, 0.44, 0.51, 0.58, 0.65];
        let mode = lowest_mode(
            &h,
            x.view(),
            seed.view(),
            &EigenParams {
                kind: EigensolverKind::Dimer,
                max_iter: 20,
                tol: 1e-8,
                ..EigenParams::default()
            },
        )
        .unwrap();
        assert!((mode.value + 2.5).abs() < 1e-10, "C {}", mode.value);
        eprintln!("cpp-spectrum actions={}", mode.actions);
        assert!(
            mode.actions <= 16,
            "C++ bench spectrum should not need 29 actions, got {}",
            mode.actions
        );
    }

    #[test]
    fn dimer_in_plane_rr_finishes_in_two_actions_on_a_2d_well() {
        let h = gapped_diag(2);
        let x = Array1::zeros(2);
        let seed = array![0.2, 0.7];
        let mode = lowest_mode(
            &h,
            x.view(),
            seed.view(),
            &EigenParams {
                kind: EigensolverKind::Dimer,
                max_iter: 20,
                tol: 1e-8,
                ..EigenParams::default()
            },
        )
        .unwrap();
        assert!(mode.value < 0.0, "C {}", mode.value);
        assert!(mode.vector[0].abs() > 0.999);
        assert!(
            mode.actions <= 4,
            "one plane, two Hessian actions, got {}",
            mode.actions
        );
    }

    #[test]
    fn jonsson_heyden_dimer_recovers_the_gapped_mode() {
        let h = gapped_diag(6);
        let x = Array1::zeros(6);
        let seed = array![0.2, 0.7, 0.1, 0.0, 0.0, 0.0];
        let params = EigenParams {
            kind: EigensolverKind::Dimer,
            max_iter: 20,
            tol: 1e-8,
            ..EigenParams::default()
        };
        let mode = lowest_mode(&h, x.view(), seed.view(), &params).unwrap();
        assert!(mode.value < 0.0, "dimer curvature {}", mode.value);
        assert!(
            mode.vector[0].abs() > 0.9,
            "dimer mode should lie on x, got {:?}",
            mode.vector
        );
        assert!(
            mode.actions <= 4,
            "in-plane RR should finish in two actions per plane, got {}",
            mode.actions
        );
        assert!(EigensolverKind::Dimer.is_linked());
        assert_ne!(
            EigensolverKind::Dimer as u8,
            EigensolverKind::JacobiDavidson as u8
        );
    }

    #[test]
    fn matrix_free_kinds_recover_the_gapped_mode_with_fewer_actions_than_dense() {
        let n = 32;
        let h = gapped_diag(n);
        let x = Array1::zeros(n);
        let mut seed = Array1::zeros(n);
        seed[0] = 0.3;
        seed[3] = 0.7;
        seed[11] = 0.2;
        let dense = dense_column_actions(&h, x.view(), n);
        assert_eq!(dense.actions, n);
        assert!(dense.value < 0.0);
        assert!(dense.vector[0].abs() > 0.9);

        for kind in [
            EigensolverKind::Lanczos,
            EigensolverKind::RayleighRitz,
            EigensolverKind::JacobiDavidson,
            EigensolverKind::Lobpcg,
            EigensolverKind::Dimer,
        ] {
            let params = EigenParams {
                kind,
                krylov: 8,
                max_iter: 16,
                tol: 1e-6,
                nev: 1,
                ..EigenParams::default()
            };
            let mode = lowest_mode(&h, x.view(), seed.view(), &params).unwrap();
            assert!(mode.value < 0.0, "{:?} curvature {}", kind, mode.value);
            assert!(
                mode.vector[0].abs() > 0.9,
                "{:?} mode {:?}",
                kind,
                mode.vector
            );
            assert!(
                mode.actions < n,
                "{:?} used {} actions, dense uses {}",
                kind,
                mode.actions,
                n
            );
            let cos = mode
                .vector
                .iter()
                .zip(dense.vector.iter())
                .map(|(a, b)| a * b)
                .sum::<f64>()
                .abs();
            assert!(cos > 0.9, "{kind:?} |cos| = {cos}");
        }
    }

    #[test]
    fn unlinked_kinds_fail_closed() {
        #[cfg(rgmin_has_slepc)]
        let _host = match slepc_test_host("lowest_mode::tests::unlinked_kinds_fail_closed") {
            Some(host) => host,
            None => return,
        };
        let h = gapped_diag(4);
        let x = Array1::zeros(4);
        let seed = array![1.0, 0.0, 0.0, 0.0];
        for raw in 4u8..=13 {
            let kind = EigensolverKind::from_ordinal(raw).unwrap();
            let result = lowest_mode(
                &h,
                x.view(),
                seed.view(),
                &EigenParams {
                    kind,
                    ..EigenParams::default()
                },
            );
            if kind.is_linked() && kind.is_matrix_free() {
                let mode = result.unwrap();
                let residual =
                    h.apply_hessian(x.view(), mode.vector.view()) - &mode.vector * mode.value;
                assert!(nrm2(residual.view()) < 1e-6, "{} residual", kind.name());
                assert!(mode.value < 0.0, "{} lowest mode", kind.name());
                continue;
            }
            assert!(!kind.is_linked() || kind == EigensolverKind::Chase);
            let err = result.unwrap_err();
            match err {
                Error::EigenUnavailable { kind: name } => assert_eq!(name, kind.name()),
                other => panic!("expected unavailable, got {other}"),
            }
        }
    }

    #[test]
    fn slepc_unbuilt_is_unavailable() {
        if EigensolverKind::Slepc.is_linked() {
            return;
        }
        let h = gapped_diag(4);
        let x = Array1::zeros(4);
        let seed = array![1.0, 0.0, 0.0, 0.0];
        let err = lowest_mode_slepc(
            &h,
            x.view(),
            seed.view(),
            &EigenParams {
                kind: EigensolverKind::Slepc,
                ..EigenParams::default()
            },
            &SlepcParams::default(),
        )
        .unwrap_err();
        match err {
            Error::EigenUnavailable { kind } => assert_eq!(kind, "slepc"),
            other => panic!("expected unavailable, got {other}"),
        }
        assert_eq!(EigensolverKind::Slepc as u8, 5);
        assert_eq!(EigensolverKind::Slepc.name(), "slepc");
    }

    #[test]
    fn slepc_shim_typed_setters_only() {
        let shim = include_str!("slepc_shim.c");
        assert!(shim.contains("MatCreateShell"));
        assert!(shim.contains("EPSSetOperators"));
        assert!(shim.contains("EPSSetProblemType"));
        assert!(shim.contains("EPSSetType"));
        assert!(shim.contains("EPSSetWhichEigenpairs"));
        assert!(shim.contains("EPSSetDimensions"));
        assert!(shim.contains("EPSSetTolerances"));
        assert!(shim.contains("STSetType"));
        assert!(shim.contains("STSetPreconditionerMat"));
        assert!(!shim.contains("SlepcInitializeNoArguments"));
        assert!(!shim.contains("EPSSetFromOptions"));
        assert!(!shim.contains("STSetFromOptions"));
        assert!(!shim.contains("PetscOptions"));
        assert!(!shim.contains("PetscInitialize("));
        assert!(shim.contains("SlepcInitialized"));
    }

    #[test]
    fn slepc_st_ordinals_are_closed() {
        for raw in 0u8..=4 {
            let kind = crate::SlepcStKind::from_ordinal(raw).expect("ordinal in range");
            assert_eq!(kind as u8, raw);
        }
        assert!(crate::SlepcStKind::from_ordinal(5).is_none());
        assert!(crate::SlepcStKind::Sinvert.needs_pmat());
        assert!(crate::SlepcStKind::Cayley.needs_pmat());
        assert!(!crate::SlepcStKind::Default.needs_pmat());
    }

    #[cfg(rgmin_has_slepc)]
    #[test]
    fn slepc_recovers_the_gapped_mode() {
        #[cfg(rgmin_has_slepc)]
        let _host = match slepc_test_host("lowest_mode::tests::slepc_recovers_the_gapped_mode") {
            Some(host) => host,
            None => return,
        };
        let n = 32;
        let h = gapped_diag(n);
        let x = Array1::zeros(n);
        let mut seed = Array1::zeros(n);
        seed[0] = 0.3;
        seed[3] = 0.7;
        seed[11] = 0.2;
        let mode = lowest_mode(
            &h,
            x.view(),
            seed.view(),
            &EigenParams {
                kind: EigensolverKind::Slepc,
                krylov: 8,
                max_iter: 32,
                tol: 1e-6,
                nev: 1,
                ..EigenParams::default()
            },
        );
        let mode = match mode {
            Ok(m) => m,
            Err(Error::EigenUnavailable { kind }) => {
                assert_eq!(kind, "slepc");
                return;
            }
            Err(other) => panic!("expected pair or unavailable, got {other}"),
        };
        assert!(mode.value < 0.0, "SLEPc curvature {}", mode.value);
        assert!(mode.vector[0].abs() > 0.9, "SLEPc mode {:?}", mode.vector);
        assert!(EigensolverKind::Slepc.is_linked());
    }

    #[test]
    fn primme_unbuilt_is_unavailable() {
        if EigensolverKind::Primme.is_linked() {
            return;
        }
        let h = gapped_diag(4);
        let x = Array1::zeros(4);
        let seed = array![1.0, 0.0, 0.0, 0.0];
        let err = lowest_mode_primme(
            &h,
            x.view(),
            seed.view(),
            &EigenParams {
                kind: EigensolverKind::Primme,
                ..EigenParams::default()
            },
            &crate::hvp::IdentityPrecond,
        )
        .unwrap_err();
        match err {
            Error::EigenUnavailable { kind } => assert_eq!(kind, "primme"),
            other => panic!("expected unavailable, got {other}"),
        }
        assert_eq!(EigensolverKind::Primme as u8, 4);
        assert_eq!(EigensolverKind::Primme.name(), "primme");
    }

    #[test]
    fn libkrylov_unbuilt_is_unavailable() {
        if EigensolverKind::Libkrylov.is_linked() {
            return;
        }
        let h = gapped_diag(4);
        let x = Array1::zeros(4);
        let seed = array![1.0, 0.0, 0.0, 0.0];
        let err = lowest_mode_libkrylov(
            &h,
            x.view(),
            seed.view(),
            &EigenParams {
                kind: EigensolverKind::Libkrylov,
                ..EigenParams::default()
            },
        )
        .unwrap_err();
        match err {
            Error::EigenUnavailable { kind } => assert_eq!(kind, "libkrylov"),
            other => panic!("expected unavailable, got {other}"),
        }
        assert_eq!(EigensolverKind::Libkrylov as u8, 15);
        assert_eq!(EigensolverKind::Libkrylov.name(), "libkrylov");
        assert!(EigensolverKind::Libkrylov.is_matrix_free());
    }

    #[test]
    fn libkrylov_shim_keeps_string_keys_private() {
        let shim = include_str!("libkrylov_shim.c");
        assert!(shim.contains("ckrylov_solve_real_equation"));
        assert!(shim.contains("real_multiply") || shim.contains("rgmin_ckrylov_multiply"));
        assert!(shim.contains("CKRYLOV_REAL_KIND"));
        let public = include_str!("ffi.rs");
        assert!(!public.contains("CKRYLOV_"));
        assert!(!public.contains("ckrylov_set_enum_option"));
        let schema = include_str!("../schema/eigen.capnp");
        assert!(schema.contains("libkrylov @15"));
        assert!(!schema.contains("ckrylov"));
    }

    #[cfg(rgmin_has_libkrylov)]
    #[test]
    fn libkrylov_recovers_the_double_well_vs_jacobi_davidson() {
        let h = gapped_diag(6);
        let x = Array1::zeros(6);
        let seed = array![0.2, 0.7, 0.1, 0.0, 0.0, 0.0];
        let jd = lowest_mode(
            &h,
            x.view(),
            seed.view(),
            &EigenParams {
                kind: EigensolverKind::JacobiDavidson,
                krylov: 8,
                max_iter: 32,
                tol: 1e-10,
                nev: 1,
                ..EigenParams::default()
            },
        )
        .unwrap();
        let mode = lowest_mode(
            &h,
            x.view(),
            seed.view(),
            &EigenParams {
                kind: EigensolverKind::Libkrylov,
                krylov: 8,
                max_iter: 64,
                tol: 1e-10,
                nev: 1,
                ..EigenParams::default()
            },
        );
        let mode = match mode {
            Ok(m) => m,
            Err(Error::EigenUnavailable { kind }) => {
                assert_eq!(kind, "libkrylov");
                return;
            }
            Err(other) => panic!("expected pair or unavailable, got {other}"),
        };
        assert!(
            (mode.value - jd.value).abs() < 1e-8,
            "libkrylov {} vs JD {}",
            mode.value,
            jd.value
        );
        let cos = mode
            .vector
            .iter()
            .zip(jd.vector.iter())
            .map(|(a, b)| a * b)
            .sum::<f64>()
            .abs();
        assert!(cos > 1.0 - 1e-6, "libkrylov |cos| = {cos}");
        assert!(EigensolverKind::Libkrylov.is_linked());
    }

    #[test]
    fn primme_shim_typed_fields_only() {
        let shim = include_str!("primme_shim.c");
        assert!(shim.contains("dprimme"));
        assert!(shim.contains("primme_initialize"));
        assert!(shim.contains("primme_smallest"));
        assert!(shim.contains("matrixMatvec"));
        assert!(shim.contains("applyPreconditioner"));
        assert!(shim.contains("initSize"));
        assert!(shim.contains("numEvals"));
        assert!(shim.contains("correctionParams.precondition"));
        assert!(!shim.contains("primme_params_set"));
        assert!(!shim.contains("primme_set_member"));
        assert!(!shim.contains("primme_get_member"));
        assert!(!shim.contains("primme_set_method"));
        assert!(shim.contains("PRIMME_MAIN_ITER_FAILURE"));
        assert!(!shim.contains("PRIMME_MAX_ITERATIONS_REACHED"));
    }

    #[cfg(rgmin_has_primme)]
    #[test]
    fn primme_recovers_the_gapped_mode() {
        let n = 32;
        let h = gapped_diag(n);
        let x = Array1::zeros(n);
        let mut seed = Array1::zeros(n);
        seed[0] = 0.3;
        seed[3] = 0.7;
        seed[11] = 0.2;
        let mode = lowest_mode(
            &h,
            x.view(),
            seed.view(),
            &EigenParams {
                kind: EigensolverKind::Primme,
                krylov: 8,
                max_iter: 64,
                tol: 1e-6,
                nev: 1,
                ..EigenParams::default()
            },
        );
        let mode = match mode {
            Ok(m) => m,
            Err(Error::EigenUnavailable { kind }) => {
                assert_eq!(kind, "primme");
                return;
            }
            Err(other) => panic!("expected pair or unavailable, got {other}"),
        };
        assert!(mode.value < 0.0, "PRIMME curvature {}", mode.value);
        assert!(mode.vector[0].abs() > 0.9, "PRIMME mode {:?}", mode.vector);
        assert!(EigensolverKind::Primme.is_linked());
    }

    #[cfg(rgmin_has_primme)]
    #[test]
    fn primme_diagonal_t_recovers_the_gapped_mode() {
        let n = 32;
        let h = gapped_diag(n);
        let x = Array1::zeros(n);
        let mut seed = Array1::zeros(n);
        seed[0] = 0.3;
        seed[3] = 0.7;
        seed[11] = 0.2;
        let diag = Array1::from_iter((0..n).map(|i| if i == 0 { -8.0 } else { 4.0 }));
        let t = DiagonalJacobi::from_diag(diag.view());
        let mode = lowest_mode_primme(
            &h,
            x.view(),
            seed.view(),
            &EigenParams {
                kind: EigensolverKind::Primme,
                krylov: 8,
                max_iter: 64,
                tol: 1e-6,
                nev: 1,
                ..EigenParams::default()
            },
            &t,
        );
        let mode = match mode {
            Ok(m) => m,
            Err(Error::EigenUnavailable { kind }) => {
                assert_eq!(kind, "primme");
                return;
            }
            Err(other) => panic!("expected pair or unavailable, got {other}"),
        };
        assert!(mode.value < 0.0, "PRIMME+T curvature {}", mode.value);
        assert!(
            mode.vector[0].abs() > 0.9,
            "PRIMME+T mode {:?}",
            mode.vector
        );
    }

    #[test]
    fn eigenexa_nev_less_than_n_refuses() {
        let h = gapped_diag(4);
        let x = Array1::zeros(4);
        let seed = array![1.0, 0.0, 0.0, 0.0];
        let err = lowest_mode_eigenexa(
            &h,
            x.view(),
            seed.view(),
            &EigenParams {
                kind: EigensolverKind::EigenExa,
                nev: 1,
                ..EigenParams::default()
            },
            &EigenExaParams::default(),
        )
        .unwrap_err();
        match err {
            Error::EigenFullSpectrum { kind, nev, n } => {
                assert_eq!(kind, "eigenExa");
                assert_eq!(nev, 1);
                assert_eq!(n, 4);
            }
            other => panic!("expected full-spectrum refuse, got {other}"),
        }
    }

    #[test]
    fn eigenexa_full_n_stays_unavailable_and_does_not_assemble() {
        use std::cell::Cell;
        struct CountH<'a>(&'a Cell<usize>);
        impl ApplyHessian for CountH<'_> {
            fn apply_hessian(&self, _x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
                self.0.set(self.0.get() + 1);
                v.to_owned()
            }
        }
        let actions = Cell::new(0);
        let h = CountH(&actions);
        let x = Array1::zeros(4);
        let seed = array![1.0, 0.0, 0.0, 0.0];
        let err = lowest_mode_eigenexa(
            &h,
            x.view(),
            seed.view(),
            &EigenParams {
                kind: EigensolverKind::EigenExa,
                nev: 4,
                ..EigenParams::default()
            },
            &EigenExaParams::default(),
        )
        .unwrap_err();
        match err {
            Error::EigenUnavailable { kind } => assert_eq!(kind, "eigenExa"),
            other => panic!("expected unavailable, got {other}"),
        }
        assert_eq!(
            actions.get(),
            0,
            "EigenExa must not assemble H from actions"
        );
        assert!(!EigensolverKind::EigenExa.is_linked());
        assert_eq!(EigensolverKind::EigenExa as u8, 13);
    }

    #[test]
    fn eigenexa_algo_ordinals_are_closed() {
        assert_eq!(crate::EigenExaAlgo::S as u8, 0);
        assert_eq!(crate::EigenExaAlgo::Sx as u8, 1);
        assert_eq!(crate::EigenExaAlgo::S.name(), "eigen_s");
        assert_eq!(crate::EigenExaAlgo::Sx.name(), "eigen_sx");
        assert!(crate::EigenExaAlgo::from_ordinal(2).is_none());
        assert_eq!(
            crate::EigenExaParams::default().algo,
            crate::EigenExaAlgo::Sx
        );
    }

    #[test]
    fn dlaf_begin_nonzero_is_rejected() {
        let err = lowest_mode_dlaf(
            DENSE_EIGEN_CUTOFF,
            &EigenParams {
                kind: EigensolverKind::DlaFuture,
                nev: 1,
                ..EigenParams::default()
            },
            &DlaFutureParams { begin: 3 },
        )
        .unwrap_err();
        match err {
            Error::EigenBegin { kind, begin } => {
                assert_eq!(kind, "dlaFuture");
                assert_eq!(begin, 3);
            }
            other => panic!("expected begin refuse, got {other}"),
        }
    }

    #[test]
    fn dlaf_below_cutoff_is_rejected() {
        let err = lowest_mode_dlaf(
            32,
            &EigenParams {
                kind: EigensolverKind::DlaFuture,
                nev: 1,
                ..EigenParams::default()
            },
            &DlaFutureParams::default(),
        )
        .unwrap_err();
        match err {
            Error::EigenDenseCutoff { kind, n, cutoff } => {
                assert_eq!(kind, "dlaFuture");
                assert_eq!(n, 32);
                assert_eq!(cutoff, DENSE_EIGEN_CUTOFF);
            }
            other => panic!("expected cutoff refuse, got {other}"),
        }
    }

    #[test]
    fn dlaf_applyhessian_stays_unavailable_and_does_not_assemble() {
        use std::cell::Cell;
        struct CountH<'a>(&'a Cell<usize>);
        impl ApplyHessian for CountH<'_> {
            fn apply_hessian(&self, _x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
                self.0.set(self.0.get() + 1);
                v.to_owned()
            }
        }
        let actions = Cell::new(0);
        let h = CountH(&actions);
        let x = Array1::zeros(4);
        let seed = array![1.0, 0.0, 0.0, 0.0];
        let err = lowest_mode(
            &h,
            x.view(),
            seed.view(),
            &EigenParams {
                kind: EigensolverKind::DlaFuture,
                ..EigenParams::default()
            },
        )
        .unwrap_err();
        match err {
            Error::EigenUnavailable { kind } => assert_eq!(kind, "dlaFuture"),
            other => panic!("expected unavailable, got {other}"),
        }
        assert_eq!(
            actions.get(),
            0,
            "DLA-Future must not assemble H from actions"
        );
        let err = lowest_mode_dlaf(
            DENSE_EIGEN_CUTOFF,
            &EigenParams {
                kind: EigensolverKind::DlaFuture,
                nev: 1,
                ..EigenParams::default()
            },
            &DlaFutureParams::default(),
        )
        .unwrap_err();
        match err {
            Error::EigenUnavailable { kind } => assert_eq!(kind, "dlaFuture"),
            other => panic!("expected unavailable, got {other}"),
        }
        assert!(!EigensolverKind::DlaFuture.is_linked());
        assert_eq!(EigensolverKind::DlaFuture as u8, 12);
        assert_eq!(DlaFutureParams::default().begin, 0);
    }

    #[test]
    fn dense_applyhessian_elpa_slate_stay_unavailable_and_do_not_assemble() {
        use std::cell::Cell;
        struct CountH<'a>(&'a Cell<usize>);
        impl ApplyHessian for CountH<'_> {
            fn apply_hessian(&self, _x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
                self.0.set(self.0.get() + 1);
                v.to_owned()
            }
        }
        let x = Array1::zeros(4);
        let seed = array![1.0, 0.0, 0.0, 0.0];
        for kind in [
            EigensolverKind::Elpa,
            EigensolverKind::Elpa2,
            EigensolverKind::Slate,
        ] {
            let actions = Cell::new(0);
            let h = CountH(&actions);
            let err = lowest_mode(
                &h,
                x.view(),
                seed.view(),
                &EigenParams {
                    kind,
                    ..EigenParams::default()
                },
            )
            .unwrap_err();
            match err {
                Error::EigenUnavailable { kind: name } => assert_eq!(name, kind.name()),
                other => panic!("expected unavailable, got {other}"),
            }
            assert_eq!(actions.get(), 0, "{kind:?} must not assemble H");
            assert!(!kind.is_linked());
        }
        assert_eq!(EigenParams::default().kind, EigensolverKind::Lanczos);
    }

    #[test]
    fn dense_entry_below_cutoff_is_rejected() {
        let h = ndarray::Array2::<f64>::zeros((32, 32));
        let err = lowest_mode_dense(
            h.view(),
            &EigenParams {
                kind: EigensolverKind::Elpa,
                nev: 1,
                ..EigenParams::default()
            },
        )
        .unwrap_err();
        match err {
            Error::EigenDenseCutoff { kind, n, cutoff } => {
                assert_eq!(kind, "elpa");
                assert_eq!(n, 32);
                assert_eq!(cutoff, DENSE_EIGEN_CUTOFF);
            }
            other => panic!("expected cutoff, got {other}"),
        }
    }

    #[test]
    fn dense_entry_at_cutoff_stays_unavailable() {
        let h = ndarray::Array2::<f64>::zeros((DENSE_EIGEN_CUTOFF, DENSE_EIGEN_CUTOFF));
        for kind in [
            EigensolverKind::Elpa,
            EigensolverKind::Elpa2,
            EigensolverKind::Slate,
        ] {
            let err = lowest_mode_dense(
                h.view(),
                &EigenParams {
                    kind,
                    nev: 1,
                    ..EigenParams::default()
                },
            )
            .unwrap_err();
            match err {
                Error::EigenUnavailable { kind: name } => assert_eq!(name, kind.name()),
                other => panic!("expected unavailable, got {other}"),
            }
        }
    }

    struct Mat(Vec<Vec<f64>>);
    impl ApplyHessian for Mat {
        fn apply_hessian(&self, _x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
            let mut image = Array1::zeros(v.len());
            for (out, row) in image.iter_mut().zip(&self.0) {
                *out = row.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
            }
            image
        }
    }

    fn dense_lowest(mut mat: Vec<Vec<f64>>, k: usize) -> (Vec<f64>, Vec<Array1<f64>>) {
        let n = mat.len();
        let (evals, evecs) = jacobi_eigen(&mut mat);
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| evals[a].total_cmp(&evals[b]));
        let values: Vec<f64> = order.iter().take(k).map(|&i| evals[i]).collect();
        let mut vectors = Vec::with_capacity(k);
        for &col in order.iter().take(k) {
            let mut mode = Array1::zeros(n);
            for row in 0..n {
                mode[row] = evecs[row][col];
            }
            vectors.push(normalize(mode));
        }
        (values, vectors)
    }

    fn assert_subspace(found: &Eigenpairs, truth: &[Array1<f64>], values: &[f64], tol: f64) {
        assert_eq!(found.pairs.len(), truth.len());
        let k = truth.len();
        let mut overlap = 0.0;
        for (pair, value) in found.pairs.iter().zip(values) {
            assert!(
                (pair.value - value).abs() <= tol,
                "value {} vs {value}",
                pair.value
            );
            assert!(pair.converged, "residual {}", pair.residual);
            assert!((nrm2(pair.vector.view()) - 1.0).abs() < tol);
        }
        for left in truth {
            for pair in &found.pairs {
                let cos = dot(left.view(), pair.vector.view());
                overlap += cos * cos;
            }
        }
        assert!(
            (overlap - k as f64).abs() < tol,
            "subspace overlap {overlap} for k={k}"
        );
        for i in 0..k {
            for j in 0..i {
                let cos = dot(found.pairs[i].vector.view(), found.pairs[j].vector.view());
                assert!(cos.abs() < tol, "pair {i},{j} overlap {cos}");
            }
        }
    }

    fn random_symmetric(n: usize, seed: u64, spd: bool) -> Vec<Vec<f64>> {
        use rand::{Rng, SeedableRng, rngs::StdRng};
        let mut rng = StdRng::seed_from_u64(seed);
        let mut raw = vec![vec![0.0; n]; n];
        for row in &mut raw {
            for value in row.iter_mut() {
                *value = rng.random_range(-1.0..1.0);
            }
        }
        if spd {
            (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| raw.iter().map(|row| row[i] * row[j]).sum())
                        .collect()
                })
                .collect()
        } else {
            (0..n)
                .map(|i| (0..n).map(|j| 0.5 * (raw[i][j] + raw[j][i])).collect())
                .collect()
        }
    }

    fn identity_seed(n: usize, k: usize) -> Array2<f64> {
        let mut seed = Array2::zeros((n, k));
        for j in 0..k {
            seed[(j, j)] = 1.0;
            if j + 1 < n {
                seed[(j + 1, j)] = 0.3;
            }
        }
        seed
    }

    #[test]
    fn block_k1_matches_lowest_eigenpair_to_tolerance() {
        let lam = array![-2.5, 0.4, 0.55, 0.7, 0.85, 1.0];
        let h = DiagH(lam);
        let x = Array1::zeros(6);
        let seed_col = array![0.3, 0.37, 0.44, 0.51, 0.58, 0.65];
        let mut seed = Array2::zeros((6, 1));
        seed.column_mut(0).assign(&seed_col);
        let tol = 1e-8;
        let single = lowest_eigenpair(&h, x.view(), seed_col.view(), 6);
        let single = single.as_ref().unwrap();
        let block = lowest_eigenpairs(&h, x.view(), seed.view(), tol, 30).unwrap();
        assert_eq!(block.pairs.len(), 1);
        assert!((block.pairs[0].value - single.value).abs() <= tol);
        let cos = dot(block.pairs[0].vector.view(), single.vector.view()).abs();
        assert!(1.0 - cos <= tol, "|cos| = {cos}");
        assert!(block.pairs[0].converged);
    }

    #[test]
    fn block_diagonal_matches_dense_eigh() {
        let lam = array![-4.0, -0.5, 0.2, 1.5, 3.0, 8.0];
        let h = DiagH(lam.clone());
        let n = lam.len();
        let k = 3;
        let x = Array1::zeros(n);
        let found = lowest_eigenpairs(&h, x.view(), identity_seed(n, k).view(), 1e-10, 40).unwrap();
        let mut truth = Vec::new();
        let mut values = Vec::new();
        for j in 0..k {
            let mut mode = Array1::zeros(n);
            mode[j] = 1.0;
            truth.push(mode);
            values.push(lam[j]);
        }
        assert_subspace(&found, &truth, &values, 1e-6);
    }

    #[test]
    fn block_random_spd_and_indefinite_match_dense_eigh() {
        let xdim = 6;
        let k = 3;
        let x = Array1::zeros(xdim);
        for (spd, seed) in [(true, 11u64), (false, 19u64)] {
            let mat = random_symmetric(xdim, seed, spd);
            let h = Mat(mat.clone());
            let (values, truth) = dense_lowest(mat, k);
            let found =
                lowest_eigenpairs(&h, x.view(), identity_seed(xdim, k).view(), 1e-10, 40).unwrap();
            assert_subspace(&found, &truth, &values, 1e-5);
        }
    }

    #[test]
    fn block_degenerate_eigenvalues_match_the_invariant_subspace() {
        let v1 = normalize(array![1.0, 1.0, 1.0]);
        let mut v2 = array![1.0, -1.0, 0.0];
        axpy(-dot(v2.view(), v1.view()), v1.view(), &mut v2);
        let v2 = normalize(v2);
        let v3 = normalize(array![
            v1[1] * v2[2] - v1[2] * v2[1],
            v1[2] * v2[0] - v1[0] * v2[2],
            v1[0] * v2[1] - v1[1] * v2[0],
        ]);
        let evals = [1.0, 1.0, 4.0];
        let modes = [v1.clone(), v2.clone(), v3];
        let apply = |v: ArrayView1<f64>| {
            let mut image = Array1::zeros(3);
            for (lam, mode) in evals.iter().zip(&modes) {
                axpy(*lam * dot(mode.view(), v), mode.view(), &mut image);
            }
            image
        };
        struct Outer<F>(F);
        impl<F> ApplyHessian for Outer<F>
        where
            F: Fn(ArrayView1<f64>) -> Array1<f64>,
        {
            fn apply_hessian(&self, _x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
                (self.0)(v)
            }
        }
        let x = Array1::zeros(3);
        let mut seed = Array2::zeros((3, 2));
        seed[(0, 0)] = 0.2;
        seed[(1, 0)] = -0.4;
        seed[(2, 0)] = 0.7;
        seed[(0, 1)] = 0.9;
        seed[(1, 1)] = 0.1;
        seed[(2, 1)] = -0.3;
        let found = lowest_eigenpairs(&Outer(apply), x.view(), seed.view(), 1e-10, 30).unwrap();
        assert_subspace(&found, &[v1, v2], &[1.0, 1.0], 1e-5);
    }

    #[test]
    fn block_rejects_empty_too_wide_and_non_finite_input() {
        let h = DiagH(array![1.0, 2.0, 3.0]);
        let x = Array1::zeros(3);
        let empty = Array2::zeros((3, 0));
        assert!(matches!(
            lowest_eigenpairs(&h, x.view(), empty.view(), 1e-8, 4),
            Err(Error::EigenBlock { k: 0, dim: 3 })
        ));
        let wide = Array2::zeros((3, 4));
        assert!(matches!(
            lowest_eigenpairs(&h, x.view(), wide.view(), 1e-8, 4),
            Err(Error::EigenBlock { k: 4, dim: 3 })
        ));
        let mut nan_seed = Array2::zeros((3, 1));
        nan_seed[(1, 0)] = f64::NAN;
        assert!(matches!(
            lowest_eigenpairs(&h, x.view(), nan_seed.view(), 1e-8, 4),
            Err(Error::EigenInput { .. })
        ));
        let mut nan_x = x.clone();
        nan_x[0] = f64::INFINITY;
        let seed = Array2::ones((3, 1));
        assert!(matches!(
            lowest_eigenpairs(&h, nan_x.view(), seed.view(), 1e-8, 4),
            Err(Error::EigenInput { .. })
        ));
        assert!(matches!(
            lowest_eigenpairs(&h, x.view(), seed.view(), f64::NAN, 4),
            Err(Error::EigenInput { .. })
        ));
        assert!(matches!(
            lowest_eigenpairs(&h, x.view(), seed.view(), 1e-8, 0),
            Err(Error::EigenInput { .. })
        ));
        let short = Array1::zeros(2);
        assert!(matches!(
            lowest_eigenpairs(&h, short.view(), seed.view(), 1e-8, 4),
            Err(Error::Dim { got: 2, dim: 3 })
        ));
    }

    #[test]
    fn block_refuses_a_non_finite_product_without_panicking() {
        struct Boom;
        impl ApplyHessian for Boom {
            fn apply_hessian(&self, _x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
                Array1::from_elem(v.len(), f64::NAN)
            }
        }
        let x = Array1::zeros(2);
        let seed = Array2::eye(2);
        let err = lowest_eigenpairs(&Boom, x.view(), seed.view(), 1e-8, 3).unwrap_err();
        assert!(matches!(err, Error::EigenInput { .. }), "{err}");
    }

    #[test]
    fn block_preconditioner_cuts_iterations_and_null_matches_bits() {
        let n = 10;
        let diag = Array1::from_iter((0..n).map(|i| 4.0_f64.powi(i as i32)));
        let u = Array1::from_elem(n, 0.25);
        let scale = Array1::from_iter((0..n).map(|i| 1.0 / (diag[i] + u[i] * u[i])));
        struct Spread {
            diag: Array1<f64>,
            u: Array1<f64>,
        }
        impl ApplyHessian for Spread {
            fn apply_hessian(&self, _x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
                let mut hv =
                    Array1::from_iter(self.diag.iter().zip(v.iter()).map(|(d, vi)| d * vi));
                axpy(dot(self.u.view(), v), self.u.view(), &mut hv);
                hv
            }
        }
        struct Jacobi(Array1<f64>);
        impl ApplyBlockPreconditioner for Jacobi {
            fn apply_block_preconditioner(&self, block: ArrayView2<f64>) -> Array2<f64> {
                let mut out = block.to_owned();
                for mut col in out.columns_mut() {
                    for (value, scale) in col.iter_mut().zip(self.0.iter()) {
                        *value *= *scale;
                    }
                }
                out
            }
        }
        struct CopyBlock;
        impl ApplyBlockPreconditioner for CopyBlock {
            fn apply_block_preconditioner(&self, block: ArrayView2<f64>) -> Array2<f64> {
                block.to_owned()
            }
        }
        let h = Spread { diag, u };
        let x = Array1::zeros(n);
        let mut seed = Array2::zeros((n, 2));
        for i in 0..n {
            seed[(i, 0)] = ((i * 3 + 1) as f64) * 0.17;
            seed[(i, 1)] = ((i * 5 + 2) as f64) * -0.11;
        }
        let tol = 1e-8;
        let plain = lowest_eigenpairs(&h, x.view(), seed.view(), tol, 40).unwrap();
        let skipped =
            lowest_eigenpairs_precond(&h, None::<&Jacobi>, x.view(), seed.view(), tol, 40).unwrap();
        let copied =
            lowest_eigenpairs_precond(&h, Some(&CopyBlock), x.view(), seed.view(), tol, 40)
                .unwrap();
        assert_eq!(plain.iterations, skipped.iterations);
        assert_eq!(plain.actions, skipped.actions);
        assert_eq!(plain.iterations, copied.iterations);
        assert_eq!(plain.actions, copied.actions);
        for (left, right) in plain.pairs.iter().zip(&skipped.pairs) {
            assert_eq!(left.value.to_bits(), right.value.to_bits());
            assert_eq!(left.residual.to_bits(), right.residual.to_bits());
            assert_eq!(left.converged, right.converged);
            for (a, b) in left.vector.iter().zip(right.vector.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        for (left, right) in plain.pairs.iter().zip(&copied.pairs) {
            assert_eq!(left.value.to_bits(), right.value.to_bits());
            assert_eq!(left.residual.to_bits(), right.residual.to_bits());
            for (a, b) in left.vector.iter().zip(right.vector.iter()) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        let jacobi = Jacobi(scale);
        let fast =
            lowest_eigenpairs_precond(&h, Some(&jacobi), x.view(), seed.view(), tol, 40).unwrap();
        assert!(
            fast.iterations < plain.iterations,
            "preconditioned {} iterations, identity {}",
            fast.iterations,
            plain.iterations
        );
        assert!(fast.pairs.iter().all(|pair| pair.converged));
        for pair in &fast.pairs {
            let hv = h.apply_hessian(x.view(), pair.vector.view());
            let mut residual = hv;
            axpy(-pair.value, pair.vector.view(), &mut residual);
            let norm = nrm2(residual.view());
            assert!((norm - pair.residual).abs() <= 1e-12 * (1.0 + pair.residual));
            assert_eq!(
                pair.converged,
                pair.residual <= tol * (1.0 + pair.value.abs())
            );
        }
        struct Short;
        impl ApplyBlockPreconditioner for Short {
            fn apply_block_preconditioner(&self, block: ArrayView2<f64>) -> Array2<f64> {
                Array2::zeros((block.nrows(), 1))
            }
        }
        assert!(matches!(
            lowest_eigenpairs_precond(&h, Some(&Short), x.view(), seed.view(), tol, 4),
            Err(Error::EigenInput { .. })
        ));
    }

    /// `H = -100 t t^T - 2 u u^T`. `t` is the direction the projector
    /// removes. A solver that ignores the projector returns -100.
    #[test]
    fn projected_builtins_reseed_a_removed_rigid_start() {
        let t = array![
            std::f64::consts::FRAC_1_SQRT_2,
            0.0,
            0.0,
            std::f64::consts::FRAC_1_SQRT_2,
            0.0,
            0.0,
        ];
        let u = array![
            -std::f64::consts::FRAC_1_SQRT_2,
            0.0,
            0.0,
            std::f64::consts::FRAC_1_SQRT_2,
            0.0,
            0.0,
        ];
        struct Op {
            t: Array1<f64>,
            u: Array1<f64>,
        }
        impl ApplyHessian for Op {
            fn apply_hessian(&self, _x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
                let along_t = dot(v, self.t.view());
                let along_u = dot(v, self.u.view());
                &self.t * (-100.0 * along_t) + &self.u * (-2.0 * along_u)
            }
        }
        let op = Op {
            t: t.clone(),
            u: u.clone(),
        };
        let x = array![0.0, 0.0, 0.0, 2.0, 0.0, 0.0];
        let seed = t.clone();
        for kind in [
            EigensolverKind::Lanczos,
            EigensolverKind::RayleighRitz,
            EigensolverKind::JacobiDavidson,
            EigensolverKind::Lobpcg,
            EigensolverKind::Dimer,
        ] {
            let params = EigenParams {
                kind,
                tol: 1e-10,
                max_iter: 30,
                krylov: 6,
                ..EigenParams::default()
            };
            let mut project = |v: &mut Array1<f64>| {
                let along = dot(v.view(), t.view());
                axpy(-along, t.view(), v);
            };
            let mode = lowest_mode_precond_with(
                &op,
                x.view(),
                seed.view(),
                &params,
                &crate::hvp::IdentityPrecond,
                &mut project,
            )
            .unwrap();
            assert!(
                (mode.value + 2.0).abs() < 1e-6,
                "projected {kind:?} returned {}, expected -2",
                mode.value
            );
            let leak = dot(mode.vector.view(), t.view()).abs();
            assert!(leak < 1e-8, "{kind:?} translation component {leak}");
        }
    }

    #[test]
    fn jd_correction_projects_hessian_and_preconditioner_actions() {
        struct InjectRigid;
        impl ApplyPreconditioner for InjectRigid {
            fn apply_preconditioner(
                &self,
                _x: ArrayView1<f64>,
                residual: ArrayView1<f64>,
            ) -> Array1<f64> {
                let mut result = residual.to_owned();
                result[0] += 100.0;
                result
            }
        }

        struct Diagonal;
        impl ApplyHessian for Diagonal {
            fn apply_hessian(&self, _x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
                array![-100.0 * v[0], -2.0 * v[1], v[2]]
            }
        }
        let x = Array1::zeros(3);
        let u = array![0.0, 1.0, 0.0];
        let residual = array![0.0, 0.0, 1.0];
        let mut actions = 0;
        let mut project = |v: &mut Array1<f64>| v[0] = 0.0;
        let correction = jd_correction(
            &Diagonal,
            x.view(),
            u.view(),
            -2.0,
            residual.view(),
            4,
            &mut actions,
            &InjectRigid,
            &mut project,
        )
        .unwrap();
        assert!(correction[0].abs() < 1e-14);
        assert!(correction[2].abs() > 0.0);
    }

    struct Vertical;
    impl ApplyHessian for Vertical {
        fn apply_hessian(&self, _x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
            array![-100.0 * v[0], -2.0 * v[1], 3.0 * v[2]]
        }
    }

    const EXTERNAL: [EigensolverKind; 3] = [
        EigensolverKind::Primme,
        EigensolverKind::Libkrylov,
        EigensolverKind::Slepc,
    ];

    fn former_identity_probes(seed: ArrayView1<f64>) -> Vec<Array1<f64>> {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut probes = vec![seed.to_owned()];
        for _ in 0..2 {
            let mut v = Array1::zeros(seed.len());
            for value in &mut v {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *value = ((state >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0;
            }
            probes.push(v);
        }
        probes
    }

    fn direction_orthogonal_to(probes: &[Array1<f64>]) -> Array1<f64> {
        let mut basis = Vec::<Array1<f64>>::new();
        for probe in probes {
            let mut q = probe.clone();
            for b in &basis {
                q = &q - &(b * q.dot(b));
            }
            let norm = nrm2(q.view());
            if norm > 1e-12 {
                basis.push(q / norm);
            }
        }
        for i in 0..probes[0].len() {
            let mut q = Array1::zeros(probes[0].len());
            q[i] = 1.0;
            for b in &basis {
                q = &q - &(b * q.dot(b));
            }
            let norm = nrm2(q.view());
            if norm > 1e-12 {
                return q / norm;
            }
        }
        panic!("the probes span the ambient space");
    }

    #[test]
    fn external_backends_refuse_a_projector_that_is_not_the_identity() {
        let x = Array1::zeros(3);
        let seed = array![1.0, 1.0, 1.0];
        for kind in EXTERNAL {
            let params = EigenParams {
                kind,
                ..EigenParams::default()
            };
            let mut project = |v: &mut Array1<f64>| v[0] = 0.0;
            let err = lowest_mode_with(&Vertical, x.view(), seed.view(), &params, &mut project)
                .expect_err("a vertical eigenvalue must not be reported");
            assert!(
                matches!(err, Error::ProjectorUnsupported { kind: name } if name == kind.name()),
                "{kind:?}: {err:?}"
            );
        }
    }

    #[test]
    fn external_backends_refuse_a_nonidentity_projector_that_passes_the_former_probes() {
        let x = Array1::zeros(4);
        let seed = array![0.0, 1.0, 1.0, -0.5];
        let probes = former_identity_probes(seed.view());
        let hidden = direction_orthogonal_to(&probes);
        for probe in &probes {
            assert!(hidden.dot(probe).abs() < 1e-12);
        }
        for kind in EXTERNAL {
            let params = EigenParams {
                kind,
                ..EigenParams::default()
            };
            let mut project = |v: &mut Array1<f64>| {
                *v = &*v - &(&hidden * hidden.dot(v));
            };
            let mut removed = hidden.clone();
            project(&mut removed);
            assert!(nrm2(removed.view()) < 1e-12);
            let err = lowest_mode_with(&Vertical, x.view(), seed.view(), &params, &mut project)
                .expect_err("an undeclared identity must not reach an external backend");
            assert!(matches!(err, Error::ProjectorUnsupported { .. }), "{err:?}");
        }
    }

    #[test]
    fn external_backends_with_the_identity_projector_reach_the_backend() {
        let x = Array1::zeros(3);
        let seed = array![1.0, 1.0, 1.0];
        for kind in EXTERNAL {
            let params = EigenParams {
                kind,
                ..EigenParams::default()
            };
            let result = lowest_mode(&Vertical, x.view(), seed.view(), &params);
            if kind.is_linked() {
                continue;
            }
            assert!(
                matches!(result, Err(Error::EigenUnavailable { .. })),
                "{kind:?}: {result:?}"
            );
        }
    }

    #[test]
    fn the_refusal_does_not_call_the_hessian() {
        struct Counting(std::cell::Cell<usize>);
        impl ApplyHessian for Counting {
            fn apply_hessian(&self, _x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
                self.0.set(self.0.get() + 1);
                v.to_owned()
            }
        }
        let h = Counting(std::cell::Cell::new(0));
        let x = Array1::zeros(3);
        let seed = array![1.0, 1.0, 1.0];
        let params = EigenParams {
            kind: EigensolverKind::Primme,
            ..EigenParams::default()
        };
        let mut project = |v: &mut Array1<f64>| v[0] = 0.0;
        assert!(lowest_mode_with(&h, x.view(), seed.view(), &params, &mut project).is_err());
        assert_eq!(h.0.get(), 0);
    }

    #[test]
    fn a_projector_with_no_direction_is_a_typed_error_on_every_built_in() {
        let x = Array1::zeros(3);
        let seed = array![1.0, 2.0, 3.0];
        for kind in [
            EigensolverKind::Lanczos,
            EigensolverKind::RayleighRitz,
            EigensolverKind::JacobiDavidson,
            EigensolverKind::Lobpcg,
            EigensolverKind::Dimer,
        ] {
            let params = EigenParams {
                kind,
                ..EigenParams::default()
            };
            let mut project = |v: &mut Array1<f64>| v.fill(0.0);
            let err = lowest_mode_with(&Vertical, x.view(), seed.view(), &params, &mut project)
                .expect_err("nothing is left to search");
            assert!(
                matches!(err, Error::ProjectedSolve { .. }),
                "{kind:?}: {err:?}"
            );
        }
    }

    #[test]
    fn the_final_normalize_does_not_amplify_projection_residue() {
        let mode = LowestMode::tested(array![1.0, 1e-15, 0.0], -5.0, 3, 0.0, 1e-8);
        let mut kill_first = |v: &mut Array1<f64>| v[0] = 0.0;
        let err = finish_projected(mode, &mut kill_first).expect_err("residue is not a mode");
        assert!(matches!(err, Error::ProjectedSolve { .. }), "{err:?}");

        let mode = LowestMode::tested(array![1.0, 3.0, 4.0], -5.0, 3, 0.0, 1e-8);
        let mut kill_first = |v: &mut Array1<f64>| v[0] = 0.0;
        let done = finish_projected(mode, &mut kill_first).unwrap();
        assert!((nrm2(done.vector.view()) - 1.0).abs() < 1e-15);
        assert_eq!(done.value, -5.0);

        let zero = LowestMode::tested(Array1::zeros(3), 0.0, 0, 0.0, 1e-8);
        let mut keep = |_: &mut Array1<f64>| {};
        assert_eq!(
            finish_projected(zero, &mut keep).unwrap().vector,
            Array1::<f64>::zeros(3)
        );
    }

    #[test]
    fn lanczos_projects_the_new_direction_before_dividing_by_beta() {
        let calls = std::cell::Cell::new(0usize);
        let mut project = |v: &mut Array1<f64>| {
            calls.set(calls.get() + 1);
            v[0] = 0.0;
        };
        let x = Array1::zeros(3);
        let seed = array![0.0, 1.0, 0.5];
        let (q, _, _, actions) = lanczos_basis(&Vertical, x.view(), seed.view(), 3, &mut project);
        // The horizontal space has two directions, so the third column breaks down.
        assert_eq!((q.len(), actions), (2, 2));
        // One for the start, one per Hessian action, one per new direction.
        assert_eq!(calls.get(), 1 + 2 + 2);
        for column in &q {
            assert_eq!(column[0], 0.0, "{column:?}");
        }
    }

    /// A dense `H` that couples the two removed directions `t1` and `t2` to
    /// the tangent space, so `H` and `P H P` have different lowest pairs.
    /// `H` alone has eigenvalues near -50 and -30 along `t1` and `t2`; on
    /// the tangent space every eigenvalue is positive. A solver that skips
    /// the projector inside its iteration drifts into the removed directions
    /// even though its start and its result are projected, and reports one
    /// of the negative eigenvalues of `H`.
    struct Coupled(Array2<f64>);

    impl ApplyHessian for Coupled {
        fn apply_hessian(&self, _x: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
            self.0.dot(&v)
        }
    }

    fn removed_directions() -> [Array1<f64>; 2] {
        let r = std::f64::consts::FRAC_1_SQRT_2;
        [
            array![r, 0.0, 0.0, r, 0.0, 0.0],
            array![0.0, r, 0.0, 0.0, r, 0.0],
        ]
    }

    fn remove_directions(v: &mut Array1<f64>) {
        for t in removed_directions() {
            let along = dot(v.view(), t.view());
            axpy(-along, t.view(), v);
        }
    }

    fn coupled_hessian() -> Coupled {
        let n = 6;
        let [t1, t2] = removed_directions();
        let mut h = Array2::zeros((n, n));
        for i in 0..n {
            for j in 0..n {
                h[(i, j)] = 0.4 * (((i + 1) * (j + 1)) % 5) as f64;
                h[(i, j)] += -50.0 * t1[i] * t1[j] - 30.0 * t2[i] * t2[j];
            }
            h[(i, i)] += 1.0 + i as f64;
        }
        Coupled(h)
    }

    /// Eigenpairs of `Q^T H Q` on an orthonormal basis `Q` of the tangent
    /// space, ascending, with each vector lifted back to `R^6`.
    fn tangent_reference(h: &Coupled) -> Vec<(f64, Array1<f64>)> {
        let r = std::f64::consts::FRAC_1_SQRT_2;
        let basis = [
            array![r, 0.0, 0.0, -r, 0.0, 0.0],
            array![0.0, r, 0.0, 0.0, -r, 0.0],
            array![0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            array![0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ];
        let mut t = vec![vec![0.0; basis.len()]; basis.len()];
        for (i, qi) in basis.iter().enumerate() {
            let hq = h.0.dot(qi);
            for (j, qj) in basis.iter().enumerate() {
                t[i][j] = dot(hq.view(), qj.view());
            }
        }
        let (values, vectors) = jacobi_eigen(&mut t);
        let mut pairs: Vec<(f64, Array1<f64>)> = (0..basis.len())
            .map(|k| {
                let mut lifted = Array1::zeros(6);
                for (i, qi) in basis.iter().enumerate() {
                    axpy(vectors[i][k], qi.view(), &mut lifted);
                }
                (values[k], lifted)
            })
            .collect();
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        pairs
    }

    #[test]
    fn the_coupled_hessian_separates_projected_and_unprojected_spectra() {
        let h = coupled_hessian();
        let reference = tangent_reference(&h);
        assert!(reference[0].0 > 0.5, "tangent lowest {}", reference[0].0);
        assert!(reference[1].0 - reference[0].0 > 0.1, "{reference:?}");
        let mut full: Vec<Vec<f64>> = (0..6)
            .map(|i| (0..6).map(|j| h.0[(i, j)]).collect())
            .collect();
        let (values, _) = jacobi_eigen(&mut full);
        let lowest = values.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(lowest < -20.0, "unprojected lowest {lowest}");
    }

    #[test]
    fn every_built_in_returns_the_tangent_pair_of_a_coupled_hessian() {
        let h = coupled_hessian();
        let (want, want_vector) = tangent_reference(&h)[0].clone();
        let x = Array1::zeros(6);
        let seed = array![0.3, -0.2, 0.5, 0.1, 0.4, -0.6];
        for kind in [
            EigensolverKind::Lanczos,
            EigensolverKind::RayleighRitz,
            EigensolverKind::JacobiDavidson,
            EigensolverKind::Lobpcg,
            EigensolverKind::Dimer,
        ] {
            let params = EigenParams {
                kind,
                tol: 1e-12,
                max_iter: 200,
                krylov: 6,
                ..EigenParams::default()
            };
            let mode = lowest_mode_with(&h, x.view(), seed.view(), &params, &mut remove_directions)
                .unwrap_or_else(|err| panic!("{kind:?}: {err:?}"));
            assert!(
                (mode.value - want).abs() <= 1e-8 * want.abs(),
                "{kind:?} returned {}, the tangent lowest is {want}",
                mode.value
            );
            let overlap = dot(mode.vector.view(), want_vector.view()).abs();
            assert!(overlap > 1.0 - 1e-8, "{kind:?} overlap {overlap}");
            for t in removed_directions() {
                let leak = dot(mode.vector.view(), t.view()).abs();
                assert!(leak < 1e-12, "{kind:?} removed component {leak}");
            }
        }
    }

    #[test]
    fn block_lobpcg_returns_the_tangent_pairs_of_a_coupled_hessian() {
        let h = coupled_hessian();
        let reference = tangent_reference(&h);
        let x = Array1::zeros(6);
        let seed = array![
            [0.3, 0.1],
            [-0.2, 0.4],
            [0.5, -0.3],
            [0.1, 0.2],
            [0.4, 0.6],
            [-0.6, 0.1]
        ];
        let found = lowest_eigenpairs_projected(
            &h,
            None::<&IdentityPreconditioner>,
            x.view(),
            seed.view(),
            1e-10,
            200,
            &mut remove_directions,
        )
        .unwrap();
        assert_eq!(found.pairs.len(), 2);
        for (pair, (want, want_vector)) in found.pairs.iter().zip(&reference) {
            assert!(pair.converged, "{pair:?}");
            assert!(
                (pair.value - want).abs() <= 1e-8 * want.abs(),
                "block pair {}, the tangent pair is {want}",
                pair.value
            );
            let overlap = dot(pair.vector.view(), want_vector.view()).abs();
            assert!(overlap > 1.0 - 1e-8, "block overlap {overlap}");
            for t in removed_directions() {
                let leak = dot(pair.vector.view(), t.view()).abs();
                assert!(leak < 1e-10, "block removed component {leak}");
            }
        }
    }
}
