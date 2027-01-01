//! Geometry preconditioners for atomistic descent.
//!
//! [`Exp`] is the universal exponential metric of Packwood et al. 2016.
//! [`Lindh`] is the model Hessian of Lindh et al. 1995. [`Ff`] is the
//! bonded reduced Hessian of Makri, Ortner, and Kermode 2019. All three
//! are sparse symmetric positive definite matrices, inverted by
//! preconditioned conjugate gradients. [`select_precon`] documents which one
//! applies, and [`crate::Solver::set_precon`] when a session assembles them and
//! how it finds their energy scale.
//!
//! [`Exp`] has the form `P = A ⊗ I_3` with one row of the symmetric
//! M-matrix `A` for each atom. `A` is stored once and acts on the three
//! Cartesian components together. Its solves are preconditioned with a
//! zero-fill incomplete Cholesky factor (Meijerink and van der Vorst 1977)
//! of the diagonal blocks of 1024 atoms. [`Lindh`] and [`Ff`] are stored in
//! 3 by 3 blocks, and the inverses of their diagonal blocks precondition
//! them. A solve stops at a residual relative to its right-hand side
//! ([`ExpParams::rtol`]) and starts from the last solution where that helps.
//!
//! The pairs of the bonded metrics come from a cell list and are sorted by
//! atom index and lattice shift. Each row of a product has its own sum, which
//! runs in a fixed order. A dot product takes one compensated sum for each
//! chunk of 1024 numbers and adds the chunk values along one binary tree. A
//! matrix and a solution therefore have the same bits on every host and for
//! every number of threads. A metric works on one thread unless its `threads`
//! asks for more or the caller runs inside of a Rayon pool.
//!
//! Packwood, Kermode, Mones, Bernstein, Woolley, Gould, Ortner, and
//! Csányi, *A universal preconditioner for simulating condensed phase
//! materials*, J. Chem. Phys. 144, 164109 (2016),
//! <https://doi.org/10.1063/1.4947024>.
//!
//! Makri, Ortner, and Kermode, *A preconditioning scheme for minimum
//! energy path finding methods*, J. Chem. Phys. 150, 094109 (2019),
//! <https://doi.org/10.1063/1.5064465>.
//!
//! Meijerink and van der Vorst, *An iterative solution method for linear
//! systems of which the coefficient matrix is a symmetric M-matrix*,
//! Math. Comp. 31, 148 (1977),
//! <https://doi.org/10.1090/S0025-5718-1977-0438681-4>.
//!
//! [`Exp`] takes positions and a neighbour list of the caller (linkcell,
//! vesin, or any other producer). A pair without a distance is as long as its
//! nearest image in the cell of [`ExpParams`]. The matrix is the stabilized
//! form of Packwood et al. equation (16): neighbour weight
//! `c_ij = exp(-A (r_ij / r_nn - 1))`, added up over the listed images of a
//! pair, off-diagonal blocks `-μ c_ij I_3` (C order, xyz per atom), and
//! diagonal `μ (C_stab + sum_j c_ij) I_3`. `r_nn` is the maximum of the
//! per-atom nearest-neighbour distances. A probe of `μ` is equation (14), the
//! Rayleigh quotient of the sine displacement (15) against this matrix at
//! `μ = 1`.
//!
//! `P` is symmetric positive definite for `μ > 0` and `C_stab > 0`.

mod blocks;
#[cfg(any(test, feature = "descriptor"))]
mod csr;
#[cfg(feature = "descriptor")]
mod descriptor;
mod exec;
mod ff;
pub(crate) mod geom;
mod held;
pub(crate) mod lindh;
mod scalar;
mod select;
mod solve;

#[cfg(feature = "descriptor")]
pub(crate) use descriptor::DescriptorState;
#[cfg(feature = "descriptor")]
pub use descriptor::{DescriptorParams, DescriptorPrecon};
pub(crate) use exec::Exec;
pub(crate) use ff::FfState;
pub use ff::{
    AngleTerm, BondTerm, DihedralTerm, Ff, FfParams, FfTerms, MorseTerm, bonded_terms,
    bonded_terms_in_cell,
};
pub(crate) use held::{Follow, Held};
pub(crate) use lindh::LindhState;
pub use lindh::{Ghost, Lindh, LindhParams};
pub use select::{GeometryKind, N_LINDH, OptimizerFamily, PreconChoice, select_precon};

/// One geometry metric for [`crate::Solver::set_precon`].
///
/// Morse bonds and harmonic torsions travel in [`PreconSpec::Ff`].
/// The C structure carries harmonic bonds, harmonic angles, and the
/// Lindh torsion flag. Morse and FF torsions stay on this enum.
pub enum PreconSpec<'a> {
    /// Packwood exponential metric.
    Exp {
        /// Coordinates, length `3 N`, C order.
        positions: ArrayView1<'a, f64>,
        /// Caller neighbour list. Indices lie in `0..N`.
        neighbours: &'a Neighbours,
        /// `μ` `None` leaves the energy scale to the session.
        params: &'a ExpParams,
    },
    /// Lindh model Hessian.
    Lindh {
        /// Coordinates, length `3 N`, C order.
        positions: ArrayView1<'a, f64>,
        /// One atomic number per free atom.
        z: &'a [i32],
        /// Frozen atoms. Their indices are not free-atom indices.
        ghosts: &'a [Ghost],
        /// `μ` `None` leaves the energy scale to the session.
        params: &'a LindhParams,
    },
    /// Bonded metric. Unit constants are a geometric metric. The
    /// Makri field is this same matrix with that paper's curvatures.
    Ff {
        /// Coordinates, length `3 N`, C order.
        positions: ArrayView1<'a, f64>,
        /// Harmonic bonds and angles, Morse bonds, harmonic torsions.
        terms: FfTerms<'a>,
        /// `μ` `None` leaves the energy scale to the session.
        params: &'a FfParams,
    },
    /// Scale-normalized Riemannian descriptor pullback metric
    /// `J^T J + lambda_eff I` (`rgdesc_core::Descriptor`, `descriptor` feature).
    #[cfg(feature = "descriptor")]
    Descriptor {
        /// Differentiable structural descriptor (SOAP, ACE, MorsePair, InvDist).
        descriptor: Arc<dyn rgdesc_core::Descriptor>,
        /// Coordinates, length `3 N`, C order.
        positions: ArrayView1<'a, f64>,
        /// Optional atomic numbers (`Some` for multi-species SOAP/ACE).
        atomic_numbers: Option<Vec<u32>>,
        /// Free or periodic cell specification.
        cell: rgdesc_core::CellSpec,
        /// Regularization, rebuild, and energy-scale parameters.
        params: &'a DescriptorParams,
    },
    /// The descriptor pullback metric of every image of a band: the
    /// block-diagonal matrix of the [`PreconSpec::Descriptor`] metric of
    /// each image. A band optimizer that stores its images one after
    /// another then steps in the same metric as a relaxation.
    #[cfg(feature = "descriptor")]
    DescriptorBand {
        /// Differentiable structural descriptor (SOAP, ACE, MorsePair, InvDist).
        descriptor: Arc<dyn rgdesc_core::Descriptor>,
        /// Coordinates of `images` geometries, each of length `3 N`, C order.
        positions: ArrayView1<'a, f64>,
        /// Number of geometries in `positions`.
        images: usize,
        /// Optional atomic numbers of one geometry.
        atomic_numbers: Option<Vec<u32>>,
        /// Free or periodic cell specification, shared by the images.
        cell: rgdesc_core::CellSpec,
        /// Regularization, rebuild, and energy-scale parameters.
        params: &'a DescriptorParams,
    },
}

use crate::vecops::{Dot2, contiguous_slice};
use std::borrow::Cow;
use std::sync::{Arc, Mutex};

use ndarray::{Array1, Array2, ArrayView1};

use crate::error::{Error, Result};
use crate::frozen::FrozenMask;
use blocks::Blocks;
#[cfg(any(test, feature = "descriptor"))]
use csr::Csr;
use exec::Crew;
use geom::Lattice;
use held::{Rebuild, Scale};
use scalar::{AnchorRow, BondRow, ScalarCsr};
use solve::{Restricted, Spd, Workspace};

/// Default residual of a linear solve with a metric, `||r||_2 / ||b||_2`.
pub const DEFAULT_PRECON_RTOL: f64 = 1.0e-8;

/// The default in a session that finds the energy scale itself.
const MODEL_RTOL: f64 = 1.0e-3;

/// Sine-probe amplitude in units of `r_nn` (Packwood et al. 2016, Eq. 15).
const SINE_PROBE_SCALE: f64 = 1.0e-2;

/// Pairs whose distances or weights are worth another thread.
const PAIR_PIECE: usize = 2_048;

/// Relative difference up to which the distances of the two directions of a pair
/// belong to one image. It leaves room for distances in single precision.
const SAME_IMAGE: f64 = 1.0e-5;

#[cfg(test)]
const TEST_HOLD_R_NN: f64 = 1_000_000_000.0;
/// 4096 * eps = 2^-40, the residual of the solves whose bits are pinned here.
#[cfg(test)]
const TEST_PCG_SOLVE_RTOL: f64 = 4096.0 * f64::EPSILON;

/// One undirected neighbour list over atoms, plus bonds to atoms that
/// are not degrees of freedom.
///
/// Pairs are atom indices into a length-`3 N` coordinate vector in C
/// order. A list that stores both `(i, j)` and `(j, i)` is stored once.
///
/// With distances in `r` every entry is one image of a pair. A pair that
/// reaches several images in a small cell has an entry for each of them, and
/// their weights add up. The order of the indices tells the two directions of a
/// bond apart, so a list of one direction names the atoms of a pair in the same
/// order for all of its images. An entry `(i, i)` is an atom and its own image.
/// They move together and have no bond, but their distance counts for `r_nn`.
///
/// With an empty `r` a pair counts once, and [`Exp`] measures it at the point of
/// each assembly: to the nearest image in the cell of [`ExpParams`], or in a
/// straight line without a cell. A cell so small that a pair has several images
/// below the cutoff needs the distances of all of them.
///
/// `anchor` is a bond from a free atom to an atom with no coordinate in the
/// vector. It contributes to that atom's diagonal only.
#[derive(Clone, Debug, Default)]
pub struct Neighbours {
    /// First atom of each pair.
    pub i: Vec<usize>,
    /// Second atom of each pair.
    pub j: Vec<usize>,
    /// Distance of each entry. Empty measures the nearest images.
    pub r: Vec<f64>,
    /// `(atom, distance)` bonds to atoms outside the coordinate vector.
    pub anchor: Vec<(usize, f64)>,
}

/// Inner preconditioner used by PCG when inverting [`Exp`].
///
/// Because the scalar graph matrix `A` of [`Exp`] (`P = A ⊗ I_3`) has
/// positive diagonal entries, nonpositive off-diagonal entries
/// `-μ c_ij`, and strict diagonal dominance `μ C_stab > 0`, `A` is a
/// symmetric M-matrix and every principal block of `A` admits a
/// breakdown-free zero-fill incomplete Cholesky factor (Meijerink and
/// van der Vorst 1977).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExpPcKind {
    /// Zero-fill incomplete Cholesky on fixed diagonal atom blocks of `A`.
    #[default]
    BlockIc0,
    /// Diagonal Jacobi scaling on `A`.
    Jacobi,
}

/// Parameters of the exponential preconditioner.
///
/// Defaults are the paper's generic choice: `A = 3`, `C_stab = 0.1`,
/// `μ` and `r_nn` computed from the geometry, no extra cutoff beyond
/// the supplied list, warm starts enabled, and [`ExpPcKind::BlockIc0`]
/// preconditioning.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ExpParams {
    /// Exponent `A` in `exp(-A (r / r_nn - 1))`.
    pub a: f64,
    /// Diagonal stabilization `C_stab`. Must be positive.
    pub c_stab: f64,
    /// Energy scale `μ`. `None` leaves it to the session, see
    /// [`crate::Solver::set_precon`].
    pub mu: Option<f64>,
    /// Nearest-neighbour distance. `None` takes it from the neighbour list, as
    /// [`nearest_neighbour_distance`] does, with the images of the cell.
    pub r_nn: Option<f64>,
    /// Drop pairs with `r >= r_cut`. `None` keeps every supplied pair.
    pub r_cut: Option<f64>,
    /// Assemble the matrix and probe `μ` at every step, with one more gradient
    /// each time. A supplied [`Self::mu`] then serves only until a probe gives a
    /// scale.
    pub recalc_mu: bool,
    /// Edges of an orthorhombic cell along x, y and z. A nonpositive length
    /// leaves its axis open.
    ///
    /// The cell gives a pair without a distance its nearest image, and it is the
    /// period of the sine probe. Along an open axis the probe takes the span of
    /// the positions.
    pub lengths: Option<[f64; 3]>,
    /// Lattice vectors in rows. A zero row leaves its axis open. Set this or
    /// [`Self::lengths`], not both.
    pub cell: Option<[[f64; 3]; 3]>,
    /// Replace a finite energy-scale estimate below 1 with 1.
    ///
    /// ASE 3.29.0 `Exp.estimate_mu` does this when `mu < 1.0`
    /// (ase/optimize/precon/precon.py, the capping branch). The default
    /// is off, so a positive estimate below 1 is kept. A caller-supplied
    /// [`Self::mu`] is not replaced.
    pub floor_mu: bool,
    /// Residual `||r||_2 / ||b||_2` at which a solve ends. `None` is 1e-3 in a
    /// session that finds the energy scale itself, where a closer solve with the
    /// model saves no step. For a session with a supplied [`Self::mu`] and for a
    /// matrix on its own it is [`DEFAULT_PRECON_RTOL`].
    pub rtol: Option<f64>,
    /// Reuse the previous PCG solution via Rayleigh projection when helpful.
    pub warm_start: bool,
    /// Inner preconditioner for the PCG solve on `P = A ⊗ I_3`.
    pub pc: ExpPcKind,
    /// Threads for the assembly and the solves, the calling one included.
    /// `None` is serial, except inside of a Rayon pool, whose threads it takes.
    /// `Some(1)` is always serial.
    pub threads: Option<usize>,
}

with_setters!(ExpParams {
    with_a => a: val f64,
    with_c_stab => c_stab: val f64,
    with_mu => mu: opt f64,
    with_r_nn => r_nn: opt f64,
    with_r_cut => r_cut: opt f64,
    with_recalc_mu => recalc_mu: val bool,
    with_lengths => lengths: opt [f64; 3],
    with_cell => cell: opt [[f64; 3]; 3],
    with_floor_mu => floor_mu: val bool,
    with_rtol => rtol: opt f64,
    with_warm_start => warm_start: val bool,
    with_pc => pc: val ExpPcKind,
    with_threads => threads: opt usize,
});

impl Default for ExpParams {
    fn default() -> Self {
        Self {
            a: 3.0,
            c_stab: 0.1,
            mu: None,
            r_nn: None,
            r_cut: None,
            recalc_mu: false,
            lengths: None,
            cell: None,
            floor_mu: false,
            rtol: None,
            warm_start: true,
            pc: ExpPcKind::BlockIc0,
            threads: None,
        }
    }
}

impl ExpParams {
    fn settings(&self) -> Result<Settings> {
        Settings::new(self.rtol, self.warm_start, self.threads)
    }

    fn lattice(&self) -> Result<Lattice> {
        Lattice::of(self.cell, self.lengths)
    }
}

/// How a metric solves, and the threads it works on.
#[derive(Clone, Debug)]
pub(crate) struct Settings {
    /// `None` is [`DEFAULT_PRECON_RTOL`].
    rtol: Option<f64>,
    warm_start: bool,
    exec: Exec,
}

impl Settings {
    fn new(rtol: Option<f64>, warm_start: bool, threads: Option<usize>) -> Result<Self> {
        if rtol.is_some_and(|rtol| !(rtol.is_finite() && rtol > 0.0)) {
            return Err(Error::Precon {
                what: "rtol is not positive",
            });
        }
        Ok(Self {
            rtol,
            warm_start,
            exec: Exec::new(threads)?,
        })
    }

    /// The default solve on the threads of `exec`.
    pub(crate) fn on(exec: Exec) -> Self {
        Self {
            rtol: None,
            warm_start: true,
            exec,
        }
    }

    /// The solve in a session that finds the energy scale itself.
    fn of_a_model(self) -> Self {
        Self {
            rtol: self.rtol.or(Some(MODEL_RTOL)),
            ..self
        }
    }
}

/// The stored form of a metric.
#[derive(Clone, Debug)]
enum Matrix {
    /// One row for each atom, which holds for its three components.
    Scalar(ScalarCsr),
    /// One row of 3 by 3 blocks for each atom.
    Blocks(Blocks),
    /// One row for each coordinate.
    #[cfg(any(test, feature = "descriptor"))]
    Rows(Csr),
}

impl Matrix {
    fn spd(&self) -> &dyn Spd {
        match self {
            Self::Scalar(matrix) => matrix,
            Self::Blocks(matrix) => matrix,
            #[cfg(any(test, feature = "descriptor"))]
            Self::Rows(matrix) => matrix,
        }
    }

    /// Atoms from which a product and a solve are worth more than one thread.
    fn gates(&self) -> (usize, usize) {
        match self {
            Self::Scalar(_) => (N_PAR_EXP_APPLY, N_PAR_EXP_SOLVE),
            _ => (N_PAR_LINDH_APPLY, N_PAR_LINDH_SOLVE),
        }
    }
}

/// Sparse SPD metric `P`, a multiple of a stored matrix. `apply` is `P v`.
/// `solve` is `P x = rhs`.
#[derive(Debug)]
pub(crate) struct Metric {
    matrix: Arc<Matrix>,
    /// `P` is this multiple of `matrix`.
    scale: f64,
    settings: Settings,
    /// Vectors of the solves with `matrix`.
    work: Arc<Mutex<Workspace>>,
    /// Coordinates that do not move. `P` has zero rows and columns there.
    still: Arc<[usize]>,
}

/// A clone shares the matrix and has vectors of its own, so its solves neither
/// wait for the ones of another clone nor start from them.
impl Clone for Metric {
    fn clone(&self) -> Self {
        Self {
            work: Arc::default(),
            ..self.shared()
        }
    }
}

impl Metric {
    fn new(matrix: Matrix, settings: Settings) -> Self {
        Self {
            matrix: Arc::new(matrix),
            scale: 1.0,
            settings,
            work: Arc::default(),
            still: Arc::default(),
        }
    }

    pub(crate) fn of_blocks(blocks: Blocks, settings: Settings) -> Self {
        Self::new(Matrix::Blocks(blocks), settings)
    }

    /// The same metric for another part of one solver. Both work with one set of
    /// vectors, so a solve of one starts from the last solution of the other.
    pub(crate) fn shared(&self) -> Self {
        Self {
            matrix: Arc::clone(&self.matrix),
            scale: self.scale,
            settings: self.settings.clone(),
            work: Arc::clone(&self.work),
            still: Arc::clone(&self.still),
        }
    }

    pub(crate) fn set_exec(&mut self, exec: &Exec) {
        self.settings.exec = exec.clone();
    }

    /// Leaves out the coordinates that `mask` marks. `P` has zero rows and
    /// columns there, so a solution is zero on them. The other coordinates are
    /// held by them as by a wall.
    fn freeze(&mut self, mask: &[u8]) {
        let mask = FrozenMask::new(Some(mask), self.dim());
        let still: Arc<[usize]> = mask.map_or_else(Arc::default, |mask| mask.slots().collect());
        if self.still != still {
            self.still = still;
            // The last solution belongs to another matrix.
            self.work = Arc::default();
        }
    }

    /// The stored matrix between the coordinates that move.
    fn spd(&self) -> Restricted<'_> {
        Restricted {
            matrix: self.matrix.spd(),
            still: &self.still,
        }
    }

    /// `v` with zeros in the coordinates that do not move.
    fn moving<'v>(&self, v: impl Into<Cow<'v, [f64]>>) -> Cow<'v, [f64]> {
        let mut v = v.into();
        if !self.still.is_empty() && v.len() == self.dim() {
            self.spd().clear(0, v.to_mut());
        }
        v
    }

    pub(crate) fn dim(&self) -> usize {
        self.matrix.spd().order()
    }

    fn stored_nonzeros(&self) -> usize {
        self.spd().stored_nonzeros()
    }

    fn csr_bytes(&self) -> usize {
        self.spd().csr_bytes()
    }

    pub(crate) fn to_dense(&self) -> Array2<f64> {
        self.spd().to_dense() * self.scale
    }

    /// Threads that a product or a solve keeps busy. One below `gate` atoms.
    fn hands(&self, gate: usize) -> usize {
        if self.dim() / 3 < gate {
            1
        } else {
            solve::hands(&self.spd())
        }
    }

    /// Runs `work` on the threads of the metric from `gate` atoms on.
    fn run<R>(&self, gate: usize, work: impl FnOnce(Crew) -> R) -> R {
        self.settings.exec.run(self.hands(gate), work)
    }

    /// `y = P x`. Both have the order of the matrix.
    pub(crate) fn product(&self, x: &[f64], y: &mut [f64]) {
        let (gate, _) = self.matrix.gates();
        let x = self.moving(x);
        self.run(gate, |crew| solve::product(&self.spd(), &x, y, crew));
        if self.scale != 1.0 {
            for v in y {
                *v *= self.scale;
            }
        }
    }

    /// `P v`. Zeros when `v` has another length.
    pub(crate) fn apply(&self, v: ArrayView1<f64>) -> Array1<f64> {
        let mut y = vec![0.0; self.dim()];
        if v.len() == y.len() {
            self.product(&contiguous_slice(v), &mut y);
        }
        Array1::from_vec(y)
    }

    pub(crate) fn solve(&self, rhs: ArrayView1<f64>) -> Option<Array1<f64>> {
        self.solve_counted(rhs).map(|(x, _)| x)
    }

    pub(crate) fn solve_counted(&self, rhs: ArrayView1<f64>) -> Option<(Array1<f64>, usize)> {
        self.solve_on(&self.settings.exec, rhs)
    }

    /// One solve on the threads of `exec` with the vectors of the metric. While
    /// another thread solves with them, it takes new ones and starts from zero.
    fn solve_on(&self, exec: &Exec, rhs: ArrayView1<f64>) -> Option<(Array1<f64>, usize)> {
        let (_, gate) = self.matrix.gates();
        exec.run(self.hands(gate), |crew| match self.work.try_lock() {
            Ok(mut work) => self.solve_in(rhs, self.settings.warm_start, &mut work, crew),
            Err(_) => self.solve_in(rhs, false, &mut Workspace::default(), crew),
        })
    }

    fn solve_in(
        &self,
        rhs: ArrayView1<f64>,
        warm: bool,
        work: &mut Workspace,
        crew: Crew,
    ) -> Option<(Array1<f64>, usize)> {
        let rhs = self.moving(contiguous_slice(rhs));
        let rtol = self.settings.rtol.unwrap_or(DEFAULT_PRECON_RTOL);
        let (x, steps) = solve::solve_pcg(&self.spd(), &rhs, rtol, warm, work, crew)?;
        Some((Array1::from_vec(self.descaled(x)?), steps))
    }

    /// Steps of a solve from zero. The last solution stays.
    pub(crate) fn solve_iterations(&self, rhs: ArrayView1<f64>) -> Option<usize> {
        let (_, gate) = self.matrix.gates();
        let solved = self.run(gate, |crew| {
            self.solve_in(rhs, false, &mut Workspace::default(), crew)
        });
        solved.map(|(_, steps)| steps)
    }

    /// An approximate `P^-1 b`, see [`solve::solve_loosely`].
    pub(crate) fn solve_loosely(&self, b: &[f64], rtol: f64, limit: usize) -> Option<Vec<f64>> {
        let (_, gate) = self.matrix.gates();
        let b = self.moving(b);
        let solved = self.run(gate, |crew| {
            solve::solve_loosely(&self.spd(), &b, rtol, limit, crew)
        });
        self.descaled(solved?)
    }

    /// The solution with this metric for the solution `x` with the stored
    /// matrix. `None` when a number overflows.
    fn descaled(&self, mut x: Vec<f64>) -> Option<Vec<f64>> {
        if self.scale != 1.0 {
            for v in &mut x {
                *v /= self.scale;
            }
        }
        x.iter().all(|v| v.is_finite()).then_some(x)
    }

    /// This metric times `mu`. The last solution of its vectors stays usable,
    /// because it belongs to the stored matrix.
    pub(crate) fn scaled(mut self, mu: f64) -> Self {
        self.scale *= mu;
        self
    }

    /// The stored matrix as a metric.
    fn unit(&self) -> Self {
        Self {
            scale: 1.0,
            ..self.shared()
        }
    }
}

fn positive(diagonal: &[f64]) -> bool {
    diagonal.iter().all(|d| d.is_finite() && *d > 0.0)
}

fn usable_mu(mu: Option<f64>) -> Result<Option<f64>> {
    if let Some(mu) = mu
        && !(mu.is_finite() && mu > 0.0)
    {
        return Err(Error::Precon {
            what: "mu is not positive",
        });
    }
    Ok(mu)
}

/// Largest finite entry of the nearest-neighbour distances of the atoms.
fn largest_finite(nearest: &[f64]) -> Option<f64> {
    let finite = nearest.iter().copied().filter(|d| d.is_finite());
    finite.reduce(f64::max)
}

/// Assembled exponential preconditioner `P`.
#[derive(Clone, Debug)]
pub struct Exp {
    mu: f64,
    r_nn: f64,
    metric: Metric,
}

/// Session copy of the neighbour list and the metric built with it.
#[derive(Clone, Debug)]
pub(crate) struct ExpState {
    neighbours: Neighbours,
    params: ExpParams,
    lattice: Lattice,
    r_nn: f64,
    /// `r_nn` is filled from the first real geometry.
    r_nn_pending: bool,
    held: Held,
    /// Positions that the list belongs to, see [`Self::hold`].
    listed_at: Option<Array1<f64>>,
}

impl Exp {
    /// Build `P` at a fixed `μ`.
    ///
    /// `positions` has length `3 N`. Pair indices lie in `0..N`.
    pub fn assemble(
        positions: ArrayView1<f64>,
        neighbours: &Neighbours,
        params: &ExpParams,
        mu: f64,
        r_nn: f64,
    ) -> Result<Self> {
        let (settings, lattice) = (params.settings()?, params.lattice()?);
        Self::assemble_on(positions, neighbours, params, &lattice, mu, r_nn, settings)
    }

    fn assemble_on(
        positions: ArrayView1<f64>,
        neighbours: &Neighbours,
        params: &ExpParams,
        lattice: &Lattice,
        mu: f64,
        r_nn: f64,
        settings: Settings,
    ) -> Result<Self> {
        let exec = &settings.exec;
        let graph = assemble_graph(positions, neighbours, params, lattice, mu, r_nn, exec)?;
        Ok(Self::of_graph(graph, mu, r_nn, settings))
    }

    fn of_graph(graph: ScalarCsr, mu: f64, r_nn: f64, settings: Settings) -> Self {
        let metric = Metric::new(Matrix::Scalar(graph), settings);
        Self { mu, r_nn, metric }
    }

    /// Assemble one [`Exp`] metric per image in deterministic slice order.
    ///
    /// Uses [`ExpParams::threads`] (or the ambient Rayon pool when unset,
    /// staying serial at one thread) to assemble independent images
    /// concurrently without nested thread-pool oversubscription.
    pub fn assemble_batch(
        images: &[(ArrayView1<f64>, &Neighbours)],
        params: &ExpParams,
        mu: f64,
        r_nn: f64,
    ) -> Result<Vec<Self>> {
        let (settings, lattice) = (params.settings()?, params.lattice()?);
        let own = settings.exec.share(images.len());
        let graph = |k: usize| {
            let (positions, neighbours) = images[k];
            assemble_graph(positions, neighbours, params, &lattice, mu, r_nn, &own)
        };
        let atoms: usize = images.iter().map(|(x, _)| x.len() / 3).sum();
        let hands = if atoms < N_PAR_ASSEMBLE {
            1
        } else {
            images.len()
        };
        let graphs = settings
            .exec
            .run(hands, |crew| crew.map(images.len(), graph));
        let metric = |graph| Self::of_graph(graph, mu, r_nn, settings.clone());
        graphs.into_iter().map(|graph| graph.map(metric)).collect()
    }

    /// Solve `P_m x_m = rhs_m` across a slice of per-image metrics in
    /// deterministic slice order.
    ///
    /// `threads` `None` stays serial unless called inside a multi-thread
    /// Rayon pool; `Some(1)` forces serial execution; `Some(0)` is an error.
    pub fn solve_batch(
        metrics: &[Self],
        rhs: &[ArrayView1<f64>],
        threads: Option<usize>,
    ) -> Result<Option<Vec<Array1<f64>>>> {
        if metrics.len() != rhs.len() {
            return Err(Error::Precon {
                what: "batch metric and rhs counts differ",
            });
        }
        let exec = Exec::new(threads)?;
        let own = exec.share(metrics.len());
        let solve = |k: usize| metrics[k].metric.solve_on(&own, rhs[k]);
        let atoms: usize = metrics.iter().map(|m| m.dim() / 3).sum();
        let hands = if atoms < N_PAR_EXP_SOLVE {
            1
        } else {
            metrics.len()
        };
        let solved = exec.run(hands, |crew| crew.map(metrics.len(), solve));
        let solutions = solved.into_iter().map(|found| found.map(|(x, _)| x));
        Ok(solutions.collect())
    }

    /// Diagonal SPD matrix. Jacobi PCG inverts it in one iteration.
    #[cfg(test)]
    pub(crate) fn diagonal(diag: &[f64]) -> Self {
        let n = diag.len();
        let rows = Csr {
            n,
            row_ptr: (0..=n).collect(),
            col_idx: (0..n).collect(),
            val: diag.to_vec(),
            diag: diag.to_vec(),
        };
        Self {
            mu: 1.0,
            r_nn: TEST_HOLD_R_NN,
            metric: Metric::new(Matrix::Rows(rows), Settings::on(Exec::default())),
        }
    }

    /// Energy scale used to build this matrix.
    #[must_use]
    pub fn mu(&self) -> f64 {
        self.mu
    }

    /// Nearest-neighbour distance used to build this matrix.
    #[must_use]
    pub fn r_nn(&self) -> f64 {
        self.r_nn
    }

    /// Matrix order, `3 N`.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.metric.dim()
    }

    /// Number of stored scalar-graph CSR entries (`2 * n_bonds + N`).
    #[must_use]
    pub fn stored_nonzeros(&self) -> usize {
        self.metric.stored_nonzeros()
    }

    /// Heap bytes occupied by the scalar-graph CSR arrays.
    #[must_use]
    pub fn csr_bytes(&self) -> usize {
        self.metric.csr_bytes()
    }

    /// `P v`.
    #[must_use]
    pub fn apply(&self, v: ArrayView1<f64>) -> Array1<f64> {
        self.metric.apply(v)
    }

    /// Solve `P x = rhs`. `None` when the iterate is not a descent-quality
    /// solution (the matrix is not SPD on the Krylov subspace, or the
    /// residual stalls).
    ///
    /// Of several threads that solve with one metric at the same time, only one
    /// can start from the last solution, so the last digits depend on the
    /// timing. A clone keeps a last solution of its own.
    #[must_use]
    pub fn solve(&self, rhs: ArrayView1<f64>) -> Option<Array1<f64>> {
        self.metric.solve(rhs)
    }

    /// Solve `P x = rhs`, returning both the solution and the number of
    /// Krylov iterations taken (reflecting any cached warm start).
    #[must_use]
    pub fn solve_counted(&self, rhs: ArrayView1<f64>) -> Option<(Array1<f64>, usize)> {
        self.metric.solve_counted(rhs)
    }

    /// Cold-start PCG iterations for one solve. Does not mutate the warm-start cache.
    #[must_use]
    pub fn solve_iterations(&self, rhs: ArrayView1<f64>) -> Option<usize> {
        self.metric.solve_iterations(rhs)
    }

    /// Dense copy, for tests and for a dense Cholesky reference.
    #[must_use]
    pub fn to_dense(&self) -> Array2<f64> {
        self.metric.to_dense()
    }
}

impl ExpState {
    pub(crate) fn new(
        positions: ArrayView1<f64>,
        neighbours: &Neighbours,
        params: &ExpParams,
    ) -> Result<Self> {
        atom_count(positions)?;
        check_lists(neighbours)?;
        let lattice = params.lattice()?;
        let r_nn = resolve_r_nn(positions, neighbours, params, &lattice)?;
        let mut state = Self::listed(neighbours.clone(), params.clone(), r_nn)?;
        if params.mu.is_some() {
            let settings = state.held.settings.clone();
            let unit =
                Exp::assemble_on(positions, neighbours, params, &lattice, 1.0, r_nn, settings)?;
            state.held.seed((unit.metric, r_nn), positions);
            state.listed_at = Some(positions.to_owned());
        }
        Ok(state)
    }

    /// Neighbour list without a geometry. The next refresh places `r_nn`
    /// and builds `P`. Used by the C ABI, whose coordinates arrive with
    /// the step.
    #[cfg(feature = "capi")]
    pub(crate) fn deferred(neighbours: Neighbours, params: ExpParams) -> Result<Self> {
        check_lists(&neighbours)?;
        if !(params.a.is_finite() && positive(&[params.c_stab])) {
            return Err(Error::Precon {
                what: "A or c_stab is not usable",
            });
        }
        let r_nn = params.r_nn.unwrap_or(1.0);
        if !positive(&[r_nn]) {
            return Err(Error::Precon {
                what: "r_nn is not positive",
            });
        }
        let r_nn_pending = params.r_nn.is_none();
        Ok(Self {
            r_nn_pending,
            ..Self::listed(neighbours, params, r_nn)?
        })
    }

    /// The list without a matrix.
    fn listed(neighbours: Neighbours, params: ExpParams, r_nn: f64) -> Result<Self> {
        let rebuild = match (params.recalc_mu, neighbours.r.is_empty()) {
            (true, _) => Rebuild::Always,
            (false, true) => Rebuild::Cheap,
            // The weights come from the distances of the caller.
            (false, false) => Rebuild::Constant,
        };
        let (settings, lattice) = (params.settings()?, params.lattice()?);
        let mut scale = Scale::new(params.mu, params.recalc_mu)?;
        scale.floor = params.floor_mu;
        Ok(Self {
            held: Held::new(settings, params.threads, rebuild, scale),
            neighbours,
            params,
            lattice,
            r_nn,
            r_nn_pending: false,
            listed_at: None,
        })
    }

    #[cfg(all(test, feature = "capi"))]
    pub(crate) fn threads(&self) -> Option<usize> {
        self.held.threads()
    }

    /// The next estimate uses the ASE cap when `on` is true.
    pub(crate) fn set_floor_mu(&mut self, on: bool) {
        self.held.scale.floor = on;
    }

    /// Brings `P` to `positions`, see [`Held::refresh`]. `grad_here` is
    /// `∇E(positions)`.
    pub(crate) fn refresh<G>(
        &mut self,
        positions: ArrayView1<f64>,
        grad_here: &Array1<f64>,
        grad: G,
    ) -> Result<bool>
    where
        G: FnMut(ArrayView1<f64>) -> Array1<f64>,
    {
        if self.r_nn_pending
            && let Some(r) = nearest_neighbour(positions, &self.neighbours, &self.lattice)
        {
            self.r_nn = r;
            self.r_nn_pending = false;
            self.held.forget_place();
        }
        if !self.hold(positions) {
            self.listed_at = Some(positions.to_owned());
        }
        let (neighbours, params, lattice) = (&self.neighbours, &self.params, &self.lattice);
        let (settings, r_nn) = (self.held.settings.clone(), self.r_nn);
        self.held.refresh(
            positions,
            grad_here,
            |unit, r_nn| probe_ratio(unit, positions, r_nn, lattice, Some(grad_here), grad),
            || {
                let unit =
                    Exp::assemble_on(positions, neighbours, params, lattice, 1.0, r_nn, settings)?;
                Ok((unit.metric, r_nn))
            },
        )
    }

    /// Whether the neighbour list still serves `positions`. It does until an
    /// atom has moved `r_nn / 2` from where the caller made it, or from where
    /// the metric went on with it after that.
    pub(crate) fn hold(&self, positions: ArrayView1<f64>) -> bool {
        let near = |at: &Array1<f64>| {
            !needs_rebuild(max_atom_displacement(at.view(), positions), self.r_nn)
        };
        !self.r_nn_pending
            && !self.params.recalc_mu
            && self.held.metric().is_some()
            && self.listed_at.as_ref().is_some_and(near)
    }

    /// A diagonal metric that refresh will not replace. For the
    /// preconditioned-CG unit test.
    #[cfg(test)]
    pub(crate) fn holding_diagonal(diag: &[f64], positions: ArrayView1<f64>) -> Self {
        let params = ExpParams::default().with_mu(1.0).with_r_nn(TEST_HOLD_R_NN);
        let listed = Self::listed(Neighbours::default(), params, TEST_HOLD_R_NN);
        let mut state = listed.expect("parameters");
        state.held.rebuild = Rebuild::Constant;
        let unit = Exp::diagonal(diag).metric;
        state.held.seed((unit, TEST_HOLD_R_NN), positions);
        state.listed_at = Some(positions.to_owned());
        state
    }
}

/// Largest per-atom displacement between two `3 N` coordinate vectors.
///
/// A length mismatch returns infinity, so [`needs_rebuild`] treats it
/// as a stale matrix.
#[must_use]
pub fn max_atom_displacement(previous: ArrayView1<f64>, current: ArrayView1<f64>) -> f64 {
    if previous.len() != current.len() || !previous.len().is_multiple_of(3) {
        return f64::INFINITY;
    }
    let mut best = 0.0_f64;
    for i in (0..previous.len()).step_by(3) {
        let mut s = crate::vecops::Acc::new();
        for k in 0..3 {
            let d = previous[i + k] - current[i + k];
            s.add_prod(d, d);
        }
        best = best.max(s.value().sqrt());
    }
    best
}

/// Whether a matrix that is kept over several steps should be reassembled.
///
/// Packwood et al. 2016 rebuild the exponential metric when the largest
/// atomic move since the last assembly exceeds half the nearest-neighbour
/// distance. Lindh and FF use the same rule. `scale` is that distance.
/// [`crate::Solver::set_precon`] tells which sessions keep a matrix.
/// A nonpositive or nonfinite scale, or a nonfinite displacement, rebuilds.
#[must_use]
pub fn needs_rebuild(max_atom_displacement: f64, scale: f64) -> bool {
    if !(scale.is_finite() && scale > 0.0 && max_atom_displacement.is_finite()) {
        return true;
    }
    max_atom_displacement > 0.5 * scale
}

/// Installed geometry metric. One slot, replaced by the next setter.
pub(crate) enum Slot {
    Exp(ExpState),
    Lindh(lindh::LindhState),
    Ff(ff::FfState),
    #[cfg(feature = "descriptor")]
    Descriptor(DescriptorState),
}

impl Slot {
    /// The metric as an error message names it.
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Self::Exp(_) => "the exponential preconditioner",
            Self::Lindh(_) => "the Lindh preconditioner",
            Self::Ff(_) => "the force-field preconditioner",
            #[cfg(feature = "descriptor")]
            Self::Descriptor(_) => "the descriptor preconditioner",
        }
    }

    pub(crate) fn held(&self) -> &Held {
        match self {
            Self::Exp(state) => &state.held,
            Self::Lindh(state) => &state.held,
            Self::Ff(state) => &state.held,
            #[cfg(feature = "descriptor")]
            Self::Descriptor(state) => &state.held,
        }
    }

    pub(crate) fn held_mut(&mut self) -> &mut Held {
        match self {
            Self::Exp(state) => &mut state.held,
            Self::Lindh(state) => &mut state.held,
            Self::Ff(state) => &mut state.held,
            #[cfg(feature = "descriptor")]
            Self::Descriptor(state) => &mut state.held,
        }
    }

    pub(crate) fn metric(&self) -> Option<&Metric> {
        self.held().metric()
    }

    /// Brings the metric to `positions`, where the gradient is `grad_here`, as
    /// closely as `follow` asks for. `Ok(true)` when the matrix was replaced.
    pub(crate) fn refresh<G>(
        &mut self,
        positions: ArrayView1<f64>,
        grad_here: &Array1<f64>,
        follow: Follow,
        grad: G,
    ) -> Result<bool>
    where
        G: FnMut(ArrayView1<f64>) -> Array1<f64>,
    {
        self.held_mut().follow = follow;
        match self {
            Self::Exp(state) => state.refresh(positions, grad_here, grad),
            Self::Lindh(state) => state.refresh(positions, grad_here, grad),
            Self::Ff(state) => state.refresh(positions, grad_here, grad),
            #[cfg(feature = "descriptor")]
            Self::Descriptor(state) => state.refresh(positions, grad_here, grad),
        }
    }

    /// Goes on with the last step of the metric that this one replaces.
    pub(crate) fn continue_from(&mut self, old: &mut Self) {
        let same_kind = std::mem::discriminant(self) == std::mem::discriminant(old);
        self.held_mut().continue_from(old.held_mut(), same_kind);
    }
}

/// Paper's `r_nn`: the maximum, over atoms that have a neighbour, of
/// that atom's nearest-neighbour distance.
///
/// Distances come from `neighbours.r` when it is populated, otherwise
/// from Cartesian positions without a cell. Anchor bonds count, and so does
/// the distance of an atom from its own image.
#[must_use]
pub fn nearest_neighbour_distance(
    positions: ArrayView1<f64>,
    neighbours: &Neighbours,
) -> Option<f64> {
    let open = Lattice::orthorhombic(None).ok()?;
    nearest_neighbour(positions, neighbours, &open)
}

/// [`nearest_neighbour_distance`] with the images of `lattice` for a list
/// without distances.
fn nearest_neighbour(
    positions: ArrayView1<f64>,
    neighbours: &Neighbours,
    lattice: &Lattice,
) -> Option<f64> {
    let natoms = positions.len() / 3;
    if natoms == 0 || positions.len() != 3 * natoms {
        return None;
    }
    let mut nearest = vec![f64::INFINITY; natoms];
    let mut found = |atom: usize, r: f64| {
        if r.is_finite() && r > 0.0 {
            nearest[atom] = nearest[atom].min(r);
        }
    };
    let measured = !neighbours.r.is_empty();
    for (k, (&i, &j)) in neighbours.i.iter().zip(&neighbours.j).enumerate() {
        if i.max(j) >= natoms || (i == j && !measured) {
            continue;
        }
        let r = match neighbours.r.get(k) {
            Some(r) => *r,
            None if measured => f64::NAN,
            None => distance(positions, lattice, i, j),
        };
        found(i, r);
        found(j, r);
    }
    for &(atom, r) in &neighbours.anchor {
        if atom < natoms {
            found(atom, r);
        }
    }
    largest_finite(&nearest)
}

/// Sine probe `v` of equation (15).
///
/// `v_i = M (sin(x_i/Lx), sin(y_i/Ly), sin(z_i/Lz))` with
/// `M = 10^{-2} r_nn I`. A vanishing length zeroes that column of `M`.
#[must_use]
pub fn sine_probe(positions: ArrayView1<f64>, r_nn: f64, lengths: Option<[f64; 3]>) -> Array1<f64> {
    let n = positions.len();
    let mut v = Array1::zeros(n);
    let usable = n.is_multiple_of(3) && r_nn.is_finite() && r_nn > 0.0;
    if !usable {
        return v;
    }
    let span = position_span(positions);
    let mut len = match lengths {
        Some(l) => l,
        None => span,
    };
    for a in 0..3 {
        if !(len[a].is_finite() && len[a] > 0.0) {
            len[a] = span[a];
        }
    }
    let scale = SINE_PROBE_SCALE * r_nn;
    let natoms = n / 3;
    for i in 0..natoms {
        for a in 0..3 {
            if !(len[a].is_finite() && len[a] > 0.0) {
                continue;
            }
            let s = crate::portable::sin(positions[3 * i + a] / len[a]);
            v[3 * i + a] = scale * s;
        }
    }
    v
}

/// Equation (14): `μ = vᵀ (∇E(x+v) - ∇E(x)) / vᵀ P_{μ=1} v`.
///
/// `grad` is `∇E`. The denominator is this preconditioner at `μ = 1`,
/// including `C_stab`. A nonpositive or nonfinite ratio is an error;
/// the session then keeps the previous scale, or `1` if it has none.
/// [`ExpParams::floor_mu`] replaces a finite ratio below 1 with 1 before
/// that test, so a nonpositive finite ratio becomes 1 instead of an error.
pub fn estimate_mu<G>(
    positions: ArrayView1<f64>,
    neighbours: &Neighbours,
    params: &ExpParams,
    grad: G,
) -> Result<f64>
where
    G: Fn(ArrayView1<f64>) -> Array1<f64>,
{
    let lattice = params.lattice()?;
    let r_nn = resolve_r_nn(positions, neighbours, params, &lattice)?;
    // The probe takes one product and no solve, so it needs no factor.
    let plain = params.clone().with_pc(ExpPcKind::Jacobi);
    let unit = Exp::assemble(positions, neighbours, &plain, 1.0, r_nn)?;
    let ratio = probe_ratio(&unit.metric, positions, r_nn, &lattice, None, grad)?;
    finish_mu(ratio, params.floor_mu)
}

/// `vᵀ (∇E(x+v) - ∇E(x)) / vᵀ P v` for the [`sine_probe`] `v` with the period of
/// `lattice` and a metric `P` at scale 1. `v` is zero in the coordinates that
/// `P` leaves out. `grad_here` is `∇E(x)` when the caller has it.
fn probe_ratio<G>(
    metric: &Metric,
    positions: ArrayView1<f64>,
    r_nn: f64,
    lattice: &Lattice,
    grad_here: Option<&Array1<f64>>,
    mut grad: G,
) -> Result<f64>
where
    G: FnMut(ArrayView1<f64>) -> Array1<f64>,
{
    let check = |gradient: &Array1<f64>| {
        if gradient.len() == positions.len() {
            return Ok(());
        }
        Err(Error::Precon {
            what: "gradient length does not match positions",
        })
    };
    let computed;
    let here = match grad_here {
        Some(here) => here,
        None => {
            computed = grad(positions);
            &computed
        }
    };
    check(here)?;
    let v = sine_probe(positions, r_nn, Some(lattice.extents()));
    let v = Array1::from_vec(metric.moving(v.to_vec()).into_owned());
    let there = grad((&positions + &v).view());
    check(&there)?;
    let mut numerator = crate::vecops::Acc::new();
    for ((there, here), v) in there.iter().zip(here).zip(&v) {
        numerator.add_prod(there - here, *v);
    }
    let numerator = numerator.value();
    let pv = metric.apply(v.view());
    let denominator = v.dot2(&pv);
    // A denominator of the size of its rounding error counts as zero.
    let size: f64 = v.iter().zip(&pv).map(|(a, b)| (a * b).abs()).sum();
    if !(numerator.is_finite()
        && denominator.is_finite()
        && size.is_finite()
        && denominator.abs() > f64::EPSILON * size)
    {
        return Err(Error::Precon {
            what: "mu estimate denominator vanished",
        });
    }
    Ok(numerator / denominator)
}

/// A finite ratio below 1 becomes 1 when `floor` is set.
///
/// The comparison is the one in ASE 3.29.0 `Exp.estimate_mu`: `mu < 1.0`.
/// A ratio that is not finite, and a nonpositive ratio with the floor
/// off, is an error.
fn finish_mu(mu: f64, floor: bool) -> Result<f64> {
    if floor && mu.is_finite() && mu < 1.0 {
        return Ok(1.0);
    }
    if !(mu.is_finite() && mu > 0.0) {
        return Err(Error::Precon {
            what: "mu estimate is not positive",
        });
    }
    Ok(mu)
}

fn resolve_r_nn(
    positions: ArrayView1<f64>,
    neighbours: &Neighbours,
    params: &ExpParams,
    lattice: &Lattice,
) -> Result<f64> {
    if let Some(r) = params.r_nn {
        if !(r.is_finite() && r > 0.0) {
            return Err(Error::Precon {
                what: "r_nn is not positive",
            });
        }
        return Ok(r);
    }
    Ok(nearest_neighbour(positions, neighbours, lattice).unwrap_or(1.0))
}

fn atom_count(positions: ArrayView1<f64>) -> Result<usize> {
    if !positions.len().is_multiple_of(3) || positions.is_empty() {
        return Err(Error::Precon {
            what: "positions length is not a positive multiple of 3",
        });
    }
    Ok(positions.len() / 3)
}

fn position_span(positions: ArrayView1<f64>) -> [f64; 3] {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let natoms = positions.len() / 3;
    for i in 0..natoms {
        for a in 0..3 {
            let c = positions[3 * i + a];
            lo[a] = lo[a].min(c);
            hi[a] = hi[a].max(c);
        }
    }
    [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]]
}

/// Distance of two atoms, the second one at its nearest image in `lattice`.
fn distance(positions: ArrayView1<f64>, lattice: &Lattice, i: usize, j: usize) -> f64 {
    let at = |atom: usize| [0, 1, 2].map(|axis| positions[3 * atom + axis]);
    let mut square = crate::vecops::Acc::new();
    for d in lattice.nearest(at(i), at(j)) {
        square.add_prod(d, d);
    }
    square.value().sqrt()
}

/// Whether the arrays of the list belong together.
fn check_lists(neighbours: &Neighbours) -> Result<()> {
    if neighbours.i.len() != neighbours.j.len() {
        return Err(Error::Precon {
            what: "neighbour index arrays differ in length",
        });
    }
    if !neighbours.r.is_empty() && neighbours.r.len() != neighbours.i.len() {
        return Err(Error::Precon {
            what: "neighbour distances do not match the pair list",
        });
    }
    Ok(())
}

/// One entry of a neighbour list with `i < j`.
#[derive(Clone, Copy)]
struct Entry {
    i: usize,
    j: usize,
    r: f64,
    /// The list names the two atoms in the other order.
    backward: bool,
}

impl Entry {
    fn pair(&self) -> (usize, usize) {
        (self.i, self.j)
    }
}

/// Keeps one entry for every image of a pair. A list may give an image in both
/// directions, with distances that differ in their last digits. The entries
/// ascend by their pair and their distance.
fn merge_directions(listed: &mut Vec<Entry>) {
    // `listed[open..kept]` waits for the other direction.
    let (mut kept, mut open) = (0, 0);
    for next in 0..listed.len() {
        let entry = listed[next];
        let same_image = |other: &Entry| {
            other.pair() == entry.pair() && entry.r - other.r <= SAME_IMAGE * entry.r
        };
        while open < kept && !same_image(&listed[open]) {
            open += 1;
        }
        if open < kept && listed[open].backward != entry.backward {
            open += 1;
        } else {
            listed[kept] = entry;
            kept += 1;
        }
    }
    listed.truncate(kept);
}

/// Calls `f` with every one of `bonds`.
fn for_each_bond<T: Send>(exec: &Exec, bonds: &mut [T], f: impl Fn(&mut T) + Sync) {
    exec.run(bonds.len().div_ceil(PAIR_PIECE), |crew| {
        crew.each(bonds.chunks_mut(PAIR_PIECE), |_, bonds| {
            bonds.iter_mut().for_each(&f);
        });
    });
}

/// The bonds between two atoms by pair and length, one for every image, and the
/// bonds to atoms outside of the vector. A bond that reaches `r_cut`, or whose
/// length is not positive and finite, is left out.
fn bonds(
    natoms: usize,
    positions: ArrayView1<f64>,
    neighbours: &Neighbours,
    lattice: &Lattice,
    r_cut: Option<f64>,
    exec: &Exec,
) -> Result<(Vec<BondRow>, Vec<AnchorRow>)> {
    check_lists(neighbours)?;
    let near = |r: f64| r.is_finite() && r > 0.0 && !r_cut.is_some_and(|cut| r >= cut);
    let measured = !neighbours.r.is_empty();
    let mut listed = Vec::with_capacity(neighbours.i.len());
    for (k, (&i, &j)) in neighbours.i.iter().zip(&neighbours.j).enumerate() {
        if i.max(j) >= natoms {
            return Err(Error::Precon {
                what: "neighbour index is out of range",
            });
        }
        let r = neighbours.r.get(k).copied();
        // An atom and its own image move together and have no bond.
        if i != j && r.is_none_or(near) {
            listed.push(Entry {
                i: i.min(j),
                j: i.max(j),
                r: r.unwrap_or(0.0),
                backward: i > j,
            });
        }
    }
    if !listed.is_sorted_by(|a, b| a.pair() < b.pair()) {
        listed.sort_unstable_by(|a, b| {
            let by_length = a.r.total_cmp(&b.r).then(a.backward.cmp(&b.backward));
            a.pair().cmp(&b.pair()).then(by_length)
        });
        if measured {
            merge_directions(&mut listed);
        } else {
            listed.dedup_by_key(|entry| entry.pair());
        }
    }
    if !measured {
        for_each_bond(exec, &mut listed, |entry| {
            entry.r = distance(positions, lattice, entry.i, entry.j);
        });
        listed.retain(|entry| near(entry.r));
    }
    let pairs = listed.iter().map(|entry| (entry.i, entry.j, entry.r));
    let pairs = pairs.collect();
    let mut anchors = Vec::new();
    for &(atom, r) in &neighbours.anchor {
        if atom >= natoms {
            return Err(Error::Precon {
                what: "anchor index is out of range",
            });
        }
        if near(r) {
            anchors.push((atom, r));
        }
    }
    Ok((pairs, anchors))
}

/// `A` of the metric `P = A ⊗ I_3` at the scale `mu`, on the threads of `exec`
/// from [`N_PAR_ASSEMBLE`] atoms on.
fn assemble_graph(
    positions: ArrayView1<f64>,
    neighbours: &Neighbours,
    params: &ExpParams,
    lattice: &Lattice,
    mu: f64,
    r_nn: f64,
    exec: &Exec,
) -> Result<ScalarCsr> {
    let refused = [
        (!positive(&[mu]), "mu is not positive"),
        (!positive(&[r_nn]), "r_nn is not positive"),
        (!positive(&[params.c_stab]), "c_stab is not positive"),
        (!params.a.is_finite(), "A is not finite"),
    ];
    if let Some((_, what)) = refused.into_iter().find(|(wrong, _)| *wrong) {
        return Err(Error::Precon { what });
    }
    let natoms = atom_count(positions)?;
    if u32::try_from(natoms).is_err() {
        return Err(Error::Precon {
            what: "atom count exceeds u32 index range",
        });
    }
    let exec = if natoms < N_PAR_ASSEMBLE {
        &Exec::Serial
    } else {
        exec
    };
    let r_cut = params.r_cut;
    let (mut pairs, mut anchors) = bonds(natoms, positions, neighbours, lattice, r_cut, exec)?;
    // The weight of a bond takes the place of its length.
    let weight = |r: f64| weight(mu, params.a, r, r_nn);
    for_each_bond(exec, &mut pairs, |(_, _, r)| *r = weight(*r));
    for (_, r) in &mut anchors {
        *r = weight(*r);
    }
    // The images of a pair add up to one entry of the matrix.
    pairs.dedup_by(|image, bond| {
        let same = (image.0, image.1) == (bond.0, bond.1);
        if same {
            bond.2 += image.2;
        }
        same
    });
    let shift = mu * params.c_stab;
    let graph = ScalarCsr::assemble(natoms, &pairs, &anchors, shift, params.pc, exec);
    Ok(graph)
}

fn weight(mu: f64, a: f64, r: f64, r_nn: f64) -> f64 {
    mu * crate::portable::exp(-a * (r / r_nn - 1.0))
}

/// Atoms from which a product with a [`Lindh`] or [`Ff`] metric is worth more
/// than one thread. This and the gates below hold for the threads of a metric
/// and for the Rayon pool of its caller. The bits are the same on both sides of
/// a gate.
pub const N_PAR_LINDH_APPLY: usize = 1_000;
/// Atoms from which a solve with a [`Lindh`] or [`Ff`] metric is worth more than
/// one thread.
pub const N_PAR_LINDH_SOLVE: usize = 400;
/// Atoms from which a product with an [`Exp`] metric is worth more than one
/// thread.
pub const N_PAR_EXP_APPLY: usize = 1_000;
/// Atoms from which a solve with an [`Exp`] metric is worth more than one
/// thread.
pub const N_PAR_EXP_SOLVE: usize = 1_000;
/// Atoms from which the assembly of an [`Exp`] metric is worth more than one
/// thread.
pub const N_PAR_ASSEMBLE: usize = 512;

/// Dot product as a solve with a metric takes it, on the calling thread. The
/// bits are the ones of that solve on any number of threads.
///
/// Every chunk of 1024 numbers is one compensated inner product. The chunk
/// values are added with `two_sum` along one binary tree that splits at whole
/// chunks. Nothing is allocated. Slices of different length give `0.0`.
#[must_use]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() {
        return 0.0;
    }
    solve::dot(a, b)
}

/// Spread of two directional curvatures, `max/min`.
///
/// A non-positive or non-finite curvature returns infinity so the gate
/// stays shut. Water's bond Rayleigh quotient sits far above the
/// intermolecular one; a condensed metal or Lennard-Jones cluster does
/// not.
#[must_use]
pub fn curvature_spread(a: f64, b: f64) -> f64 {
    if !(a.is_finite() && b.is_finite() && a > 0.0 && b > 0.0) {
        return f64::INFINITY;
    }
    a.max(b) / a.min(b)
}

/// Starting gate. A spread above this turns the exponential metric off.
/// Chosen so a stiff bond against a soft mode (ratios of tens) falls
/// back, and a ratio near one stays on. Not fit to the held-out set.
pub const EXP_GATE_MAX_SPREAD: f64 = 6.0;

/// `true` when the exponential preconditioner is allowed.
///
/// The safe answer is `false`: a failed probe, a non-positive
/// curvature, or a spread above `max_spread` leaves the scalar
/// initial Hessian in place.
#[must_use]
pub fn exp_gate_open(c_force: f64, c_bond: f64, max_spread: f64) -> bool {
    if !(max_spread.is_finite() && max_spread > 1.0) {
        return false;
    }
    curvature_spread(c_force, c_bond) <= max_spread
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn two_atoms() -> (Array1<f64>, Neighbours) {
        let pos = array![0.0, 0.0, 0.0, 1.5, 0.0, 0.0];
        let neigh = Neighbours {
            i: vec![0],
            j: vec![1],
            r: vec![1.5],
            anchor: vec![],
        };
        (pos, neigh)
    }

    #[test]
    fn the_quadratic_form_matches_the_paper() {
        let (pos, neigh) = two_atoms();
        let params = ExpParams::default();
        let p = Exp::assemble(pos.view(), &neigh, &params, 1.0, 1.5).unwrap();
        // c = exp(0) = 1. One bond: u^T P u = |u0 - u1|^2 + 0.1 |u|^2.
        let u = array![1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let pu = p.apply(u.view());
        let form = u.dot(&pu);
        assert!((form - 1.1).abs() < 1e-12, "form {form}");
        let dense = p.to_dense();
        for i in 0..6 {
            for j in 0..i {
                assert!(
                    (dense[(i, j)] - dense[(j, i)]).abs() < 1e-12,
                    "asymmetry at {i},{j}"
                );
            }
        }
        let solved = crate::qn::solve_spd(&dense, &u);
        assert!(solved.is_some(), "dense Cholesky rejected P");
    }

    #[test]
    fn r_nn_is_the_max_of_per_atom_minima() {
        // Distances 1 (0-1), 2 (1-2), 3 (0-2). Per-atom minima are 1, 1, 2.
        let pos = array![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 3.0, 0.0, 0.0];
        let neigh = Neighbours {
            i: vec![0, 1, 0],
            j: vec![1, 2, 2],
            r: vec![1.0, 2.0, 3.0],
            anchor: vec![],
        };
        let r = nearest_neighbour_distance(pos.view(), &neigh).unwrap();
        assert!((r - 2.0).abs() < 1e-12, "r_nn {r}");
    }

    #[test]
    fn both_directions_are_stored_once() {
        let (pos, _) = two_atoms();
        let neigh = Neighbours {
            i: vec![0, 1],
            j: vec![1, 0],
            r: vec![1.5, 1.5],
            anchor: vec![],
        };
        let params = ExpParams::default();
        let p = Exp::assemble(pos.view(), &neigh, &params, 1.0, 1.5).unwrap();
        let u = array![1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let form = u.dot(&p.apply(u.view()));
        assert!(
            (form - 1.1).abs() < 1e-12,
            "double-counted bond, form {form}"
        );
    }

    fn list(entries: &[(usize, usize, f64)]) -> Neighbours {
        Neighbours {
            i: entries.iter().map(|entry| entry.0).collect(),
            j: entries.iter().map(|entry| entry.1).collect(),
            r: entries.iter().map(|entry| entry.2).collect(),
            anchor: vec![],
        }
    }

    #[test]
    fn every_image_of_a_pair_is_a_bond() {
        let pos = array![0.0, 0.0, 0.0, 1.4, 0.0, 0.0];
        let coupling = |entries: &[(usize, usize, f64)]| {
            let exp = Exp::assemble(pos.view(), &list(entries), &ExpParams::default(), 1.0, 1.4);
            let dense = exp.unwrap().to_dense();
            assert_eq!(dense[(0, 0)], dense[(3, 3)]);
            assert!((dense[(0, 0)] + dense[(0, 3)] - 0.1).abs() < 1e-14);
            -dense[(0, 3)]
        };
        let bond = |r: f64| weight(1.0, 3.0, r, 1.4);
        let (near, far) = (1.4, 1.6);
        let two = bond(near) + bond(far);
        assert_eq!(coupling(&[(0, 1, near), (0, 1, far)]), two);
        // The other direction differs by its rounding, here in single precision.
        let single = f64::from(1.6_f32);
        assert!(single > far);
        let both = [(0, 1, single), (1, 0, near), (1, 0, far), (0, 1, near)];
        assert_eq!(coupling(&both), two);
        // Two images at one distance.
        let two = 2.0 * bond(near);
        assert_eq!(coupling(&[(1, 0, near), (1, 0, near)]), two);
        let above = near.next_up();
        let both = [(1, 0, above), (0, 1, near), (1, 0, above), (0, 1, near)];
        assert_eq!(coupling(&both), two);
    }

    #[test]
    fn a_small_cell_has_a_bond_to_every_image() {
        // The cubic cell of a face-centred crystal. An atom has four nearest
        // neighbours on each of the three other sites.
        let half = 1.8;
        let sites = [
            [0.0; 3],
            [0.0, half, half],
            [half, 0.0, half],
            [half, half, 0.0],
        ];
        let lattice = Lattice::orthorhombic(Some([2.0 * half; 3])).unwrap();
        let pairs = geom::pairs_in_range(&sites, 3.0, &lattice).unwrap();
        assert_eq!(pairs.len(), 24);
        let once: Vec<_> = pairs.iter().map(|pair| (pair.i, pair.j, pair.r)).collect();
        let back = once.iter().map(|&(i, j, r)| (j, i, r.next_up()));
        let twice: Vec<_> = once.iter().copied().chain(back).collect();
        let pos = Array1::from_vec(sites.concat());
        for neigh in [list(&once), list(&twice)] {
            let r_nn = nearest_neighbour_distance(pos.view(), &neigh).unwrap();
            let exp = Exp::assemble(pos.view(), &neigh, &ExpParams::default(), 1.0, r_nn);
            for ((row, col), v) in exp.unwrap().to_dense().indexed_iter() {
                let want = match (row % 3 == col % 3, row / 3 == col / 3) {
                    (false, _) => 0.0,
                    (true, false) => -4.0,
                    (true, true) => 12.1,
                };
                assert!((v - want).abs() < 1e-12, "{row} {col}: {v}");
            }
        }
    }

    #[test]
    fn an_atom_and_its_own_image_have_a_distance_and_no_bond() {
        let pos = array![0.0, 0.0, 0.0];
        let neigh = list(&[(0, 0, 2.5), (0, 0, 2.9)]);
        assert_eq!(nearest_neighbour_distance(pos.view(), &neigh), Some(2.5));
        let exp = Exp::assemble(pos.view(), &neigh, &ExpParams::default(), 1.0, 2.5);
        assert_eq!(exp.unwrap().to_dense(), Array2::<f64>::eye(3) * 0.1);
        let unmeasured = Neighbours { r: vec![], ..neigh };
        let nearest = nearest_neighbour_distance(pos.view(), &unmeasured);
        assert_eq!(nearest, None);
    }

    #[test]
    fn a_list_without_distances_takes_the_nearest_images() {
        let cell = [[6.0, 0.0, 0.0], [1.9, 5.4, 0.0], [-1.3, 0.9, 5.1]];
        let point = |share: [f64; 3]| -> [f64; 3] {
            std::array::from_fn(|k| (0..3).map(|axis| share[axis] * cell[axis][k]).sum())
        };
        // Atoms near the sites of a grid of 3 by 2 by 2.
        let atom = |a: usize| {
            let site = [a % 3, a / 3 % 2, a / 6];
            let wave = |axis: usize| 0.3 * crate::portable::sin((21 * a + 7 * axis) as f64);
            let across = [3.0, 2.0, 2.0];
            point(std::array::from_fn(|axis| {
                (site[axis] as f64 + wave(axis)) / across[axis]
            }))
        };
        let atoms: Vec<[f64; 3]> = (0..12).map(atom).collect();
        let shifts: Vec<[f64; 3]> = (0..125)
            .map(|n| point([n % 5, n / 5 % 5, n / 25].map(|n| f64::from(n) - 2.0)))
            .collect();
        let mut entries = Vec::new();
        for i in 0..12 {
            for j in i + 1..12 {
                let straight = geom::sub3(atoms[j], atoms[i]);
                let images = shifts.iter().map(|s| geom::reference::add3(straight, *s));
                let lengths = images.map(geom::norm);
                entries.push((i, j, lengths.fold(f64::INFINITY, f64::min)));
            }
        }
        let measured = list(&entries);
        let listed = Neighbours {
            r: vec![],
            ..measured.clone()
        };
        let pos = Array1::from_vec(atoms.concat());
        // Whole lattice vectors leave the crystal as it is.
        let mut moved = pos.clone();
        for a in 0..12 {
            let shift = point([a % 3, a % 4, a % 5].map(|n| n as f64 - 2.0));
            for k in 0..3 {
                moved[3 * a + k] += shift[k];
            }
        }

        let straight = ExpParams::default().with_r_cut(4.0);
        let nearest = straight.clone().with_cell(cell);
        let r_nn = nearest_neighbour_distance(pos.view(), &measured).unwrap();
        let dense = |x: &Array1<f64>, neigh: &Neighbours, params: &ExpParams| {
            let exp = Exp::assemble(x.view(), neigh, params, 1.7, r_nn);
            exp.unwrap().to_dense()
        };
        let want = dense(&pos, &measured, &straight);
        let close = |got: Array2<f64>| (got - &want).iter().all(|d| d.abs() < 1e-11);
        assert!(close(dense(&pos, &listed, &nearest)));
        assert!(close(dense(&moved, &listed, &nearest)));
        assert!(!close(dense(&pos, &listed, &straight)));

        let mut state = ExpState::new(pos.view(), &listed, &nearest.with_mu(1.7)).unwrap();
        let held = |state: &ExpState| state.held.metric().expect("metric").to_dense();
        assert!(close(held(&state)));
        let force = Array1::zeros(pos.len());
        let renewed = state.refresh(moved.view(), &force, |_| force.clone());
        assert!(renewed.unwrap());
        assert!(close(held(&state)));

        let rows = [[6.0, 0.0, 0.0], [0.0, 5.4, 0.0], [0.0, 0.0, 5.1]];
        let edges = straight.clone().with_lengths([6.0, 5.4, 5.1]);
        let box_of = |params: &ExpParams| dense(&pos, &listed, params);
        assert_eq!(box_of(&edges), box_of(&straight.with_cell(rows)));
    }

    #[test]
    fn the_lattice_vectors_and_the_box_lengths_exclude_each_other() {
        let (pos, neigh) = two_atoms();
        let rows = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]];
        let flat = [[4.0, 0.0, 0.0], [8.0, 0.0, 0.0], [0.0, 0.0, 4.0]];
        let twice = ExpParams::default().with_lengths([4.0; 3]).with_cell(rows);
        for params in [twice, ExpParams::default().with_cell(flat)] {
            let grad = |x: ArrayView1<f64>| x.to_owned();
            assert!(Exp::assemble(pos.view(), &neigh, &params, 1.0, 1.5).is_err());
            assert!(Exp::assemble_batch(&[(pos.view(), &neigh)], &params, 1.0, 1.5).is_err());
            assert!(estimate_mu(pos.view(), &neigh, &params, grad).is_err());
            assert!(ExpState::new(pos.view(), &neigh, &params).is_err());
        }
    }

    #[test]
    fn an_anchor_adds_only_to_the_diagonal() {
        let (pos, mut neigh) = two_atoms();
        neigh.anchor.push((0, 1.5));
        let params = ExpParams::default();
        let p = Exp::assemble(pos.view(), &neigh, &params, 1.0, 1.5).unwrap();
        let dense = p.to_dense();
        // Free-free block is unchanged off diagonal. Atom 0's diagonal
        // gains the anchor weight 1.
        assert!((dense[(0, 3)] + 1.0).abs() < 1e-12);
        assert!(
            (dense[(0, 0)] - 2.1).abs() < 1e-12,
            "diag {}",
            dense[(0, 0)]
        );
    }

    #[test]
    fn the_sparse_solve_matches_a_dense_factor() {
        let (pos, neigh) = two_atoms();
        let params = ExpParams::default();
        let p = Exp::assemble(pos.view(), &neigh, &params, 2.5, 1.5).unwrap();
        let dense = p.to_dense();
        let rhs = array![0.2, -0.4, 0.1, 0.3, 0.0, -0.2];
        let sparse = p.solve(rhs.view()).expect("pcg");
        let dense_sol = crate::qn::solve_spd(&dense, &rhs).expect("chol");
        let err = (&sparse - &dense_sol)
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        assert!(err < 1e-8, "sparse vs dense {err}");
    }

    #[test]
    fn mu_matches_the_paper_on_a_quadratic_metric() {
        let (pos, neigh) = two_atoms();
        let params = ExpParams {
            lengths: Some([4.0, 4.0, 4.0]),
            ..ExpParams::default()
        };
        let mu_true = 4.2;
        let p1 = Exp::assemble(pos.view(), &neigh, &params, 1.0, 1.5).unwrap();
        let grad = |x: ArrayView1<f64>| mu_true * p1.apply(x);
        let mu = estimate_mu(pos.view(), &neigh, &params, grad).unwrap();
        assert!((mu - mu_true).abs() < 1e-8, "mu {mu}");

        // Independent transcription of (14) and (15).
        let r_nn = 1.5;
        let scale = 1e-2 * r_nn;
        let mut v = Array1::zeros(pos.len());
        for i in 0..2 {
            for a in 0..3 {
                v[3 * i + a] = scale * crate::portable::sin(pos[3 * i + a] / 4.0);
            }
        }
        let g0 = grad(pos.view());
        let g1 = grad((&pos + &v).view());
        let num = (&g1 - &g0).dot(&v);
        let den = v.dot(&p1.apply(v.view()));
        assert!((mu - num / den).abs() < 1e-12, "formula drift");
    }

    fn solve_pcg(a: &Csr, b: &[f64]) -> Option<(Vec<f64>, usize)> {
        let mut work = Workspace::default();
        solve::solve_pcg(a, b, TEST_PCG_SOLVE_RTOL, false, &mut work, Crew::ALONE)
    }

    #[test]
    fn a_metric_can_be_shared_and_survives_a_panic() {
        use std::panic::{RefUnwindSafe, UnwindSafe};
        fn check<T: Send + Sync + UnwindSafe + RefUnwindSafe>() {}
        check::<Exp>();
        check::<Lindh>();
        check::<Ff>();
    }

    #[test]
    fn a_clone_does_not_start_from_the_last_solution() {
        let (pos, neigh) = two_atoms();
        let params = ExpParams::default().with_pc(ExpPcKind::Jacobi);
        let exp = Exp::assemble(pos.view(), &neigh, &params, 1.0, 1.5).unwrap();
        let rhs = array![0.2, -0.4, 0.1, 0.3, 0.0, -0.2];
        let steps = |metric: &Metric| metric.solve_counted(rhs.view()).expect("pcg").1;
        let cold = exp.solve_iterations(rhs.view()).expect("pcg");
        assert!(cold > 0);
        assert_eq!(steps(&exp.metric), cold);
        // The last solution solves the same system.
        assert_eq!(steps(&exp.metric), 0);
        assert_eq!(steps(&exp.metric.shared()), 0);
        assert_eq!(steps(&exp.clone().metric), cold);
        // It solves the one of a multiple too.
        let double = exp.metric.shared().scaled(2.0);
        assert_eq!(steps(&double), 0);
        let from_zero = |metric: &Metric| metric.clone().solve(rhs.view()).expect("pcg");
        assert_eq!(from_zero(&double), from_zero(&exp.metric) * 0.5);
        assert_eq!(double.to_dense(), exp.to_dense() * 2.0);
        assert_eq!(double.apply(rhs.view()), exp.apply(rhs.view()) * 2.0);
        assert_eq!(exp.solve_iterations(rhs.view()), Some(cold));
    }

    #[test]
    fn a_metric_leaves_out_the_coordinates_that_do_not_move() {
        // 3 by 2 by 2 atoms, about 1.5 apart, and the pairs between them.
        let (atoms, n) = (12, 36);
        let position = |k: usize| {
            let (atom, axis) = (k / 3, k % 3);
            let site = [atom % 3, atom / 3 % 2, atom / 6][axis];
            1.5 * site as f64 + 0.1 * crate::portable::sin((7 * k) as f64)
        };
        let pos: Array1<f64> = (0..n).map(position).collect();
        let pairs = (0..atoms).flat_map(|i| (i + 1..atoms).map(move |j| (i, j)));
        let (i, j) = pairs.unzip();
        let neigh = Neighbours {
            i,
            j,
            ..Neighbours::default()
        };
        let exp = |pc| {
            let params = ExpParams::default().with_r_cut(2.5).with_pc(pc);
            let exp = Exp::assemble(pos.view(), &neigh, &params, 1.7, 1.5);
            exp.unwrap().metric
        };
        let params = LindhParams::default().with_mu(1.7);
        let lindh = LindhState::new(pos.view(), &vec![14; atoms], &[], &params).unwrap();
        let blocks = lindh.held.metric().expect("metric").clone();
        let dense = blocks.to_dense();
        let rows = Csr {
            n,
            row_ptr: (0..=n).map(|row| row * n).collect(),
            col_idx: (0..n * n).map(|k| k % n).collect(),
            val: dense.iter().copied().collect(),
            diag: dense.diag().to_vec(),
        };
        let rows = Metric::new(Matrix::Rows(rows), Settings::on(Exec::default()));

        // Two atoms and one coordinate of a third one.
        let still = [3, 4, 5, 13, 30, 31, 32];
        let mut mask = vec![0; n];
        for k in still {
            mask[k] = 1;
        }
        let rhs = Array1::from_shape_fn(n, |k| ((5 * k) % 13) as f64 - 6.0);
        let close = |a: &Array1<f64>, b: &Array1<f64>, most: f64| {
            a.iter().zip(b).all(|(a, b)| (a - b).abs() < most)
        };
        for mut metric in [
            exp(ExpPcKind::BlockIc0),
            exp(ExpPcKind::Jacobi),
            blocks,
            rows,
        ] {
            let whole = metric.to_dense();
            let solved = metric.solve(rhs.view()).expect("solution");
            metric.freeze(&mask);
            let mut part = whole.clone();
            let mut force = rhs.clone();
            for k in still {
                part.row_mut(k).fill(0.0);
                part.column_mut(k).fill(0.0);
                force[k] = 0.0;
            }
            assert_eq!(metric.to_dense(), part);
            let largest = whole.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
            let rounding = 1e-12 * largest;
            assert!(close(&metric.apply(rhs.view()), &part.dot(&rhs), rounding));
            let exact = metric.solve(rhs.view()).expect("solution");
            let loose = metric.solve_loosely(&rhs.to_vec(), 1e-9, n);
            for x in [exact, Array1::from_vec(loose.expect("solution"))] {
                assert!(still.iter().all(|k| x[*k] == 0.0));
                assert!(close(&part.dot(&x), &force, 1e-6));
            }
            metric.freeze(&[]);
            assert_eq!(metric.to_dense(), whole);
            assert_eq!(metric.solve(rhs.view()), Some(solved));
        }
    }

    /// FNV-1a over the little-endian bits of the solution. The same
    /// digest is required with and without the `par` feature.
    fn fnv1a(x: &[f64]) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for v in x {
            for b in v.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x100000001b3);
            }
        }
        h
    }

    #[test]
    fn pcg_solution_hash_is_the_same_in_every_build() {
        // 512 atoms, several chunks of 1024, a banded SPD matrix.
        let n = 1536;
        let mut row_ptr = vec![0usize];
        let mut col_idx = Vec::new();
        let mut val = Vec::new();
        let mut diag = vec![0.0; n];
        for i in 0..n {
            let mut cols = Vec::new();
            if i >= 5 {
                cols.push((i - 5, -0.25));
            }
            if i > 0 {
                cols.push((i - 1, -1.0));
            }
            let d = 4.0 + (i % 7) as f64;
            cols.push((i, d));
            diag[i] = d;
            if i + 1 < n {
                cols.push((i + 1, -1.0));
            }
            if i + 5 < n {
                cols.push((i + 5, -0.25));
            }
            for (c, v) in cols {
                col_idx.push(c);
                val.push(v);
            }
            row_ptr.push(col_idx.len());
        }
        let csr = Csr {
            n,
            row_ptr,
            col_idx,
            val,
            diag,
        };
        let rhs: Vec<f64> = (0..n).map(|i| ((i * 17) % 11) as f64 - 5.0).collect();
        let (sol, iters) = solve_pcg(&csr, &rhs).expect("pcg");
        let hash = fnv1a(&sol);
        assert!(
            iters > 1 && iters <= n,
            "iters {iters} should take more than one step and at most n"
        );
        assert_eq!(
            hash, 0x9063658891db9030,
            "committed hash drifted: iters {iters} hash {hash:#x}"
        );
    }

    #[test]
    fn exp_weight_and_sine_probe_hash_the_portable_libm() {
        // Scalar libm. The digest does not depend on the thread count
        // or on AVX2 versus AVX-512, because those kernels are not used.
        let (pos, neigh) = two_atoms();
        let params = ExpParams {
            lengths: Some([4.0, 4.0, 4.0]),
            ..ExpParams::default()
        };
        let matrix = Exp::assemble(pos.view(), &neigh, &params, 1.7, 1.5).unwrap();
        let probe = sine_probe(pos.view(), 1.5, Some([4.0, 4.0, 4.0]));
        let mut bits = matrix.apply(pos.view()).to_vec();
        bits.extend(probe.iter().copied());
        bits.push(weight(1.7, 3.0, 1.2, 1.5));
        let hash = fnv1a(&bits);
        assert_eq!(hash, 0x33a0_3fc0_17cf_ffab, "hash {hash:#x}");
    }

    #[test]
    fn the_gate_shuts_on_a_stiff_bond_and_on_a_failed_probe() {
        assert!(!exp_gate_open(2.0, 80.0, EXP_GATE_MAX_SPREAD));
        assert!(exp_gate_open(4.0, 5.5, EXP_GATE_MAX_SPREAD));
        assert!(!exp_gate_open(f64::NAN, 1.0, EXP_GATE_MAX_SPREAD));
        assert!(!exp_gate_open(-1.0, 2.0, EXP_GATE_MAX_SPREAD));
        assert!((curvature_spread(2.0, 8.0) - 4.0).abs() < 1e-15);
    }

    #[test]
    fn the_mu_floor_is_the_ase_comparison() {
        assert!(!ExpParams::default().floor_mu);
        let below = 1.0_f64.next_down();
        let above = 1.0_f64.next_up();
        for mu in [below, 0.999, 0.5, 0.25, f64::MIN_POSITIVE, 0.0, -0.0, -0.5] {
            assert_eq!(finish_mu(mu, true).unwrap().to_bits(), 1.0_f64.to_bits());
        }
        for mu in [1.0, above, 1.001, 3.5] {
            assert_eq!(finish_mu(mu, true).unwrap().to_bits(), mu.to_bits());
            assert_eq!(finish_mu(mu, false).unwrap().to_bits(), mu.to_bits());
        }
        for mu in [below, 0.25, f64::MIN_POSITIVE] {
            assert_eq!(finish_mu(mu, false).unwrap().to_bits(), mu.to_bits());
        }
        for mu in [0.0, -0.0, -0.5] {
            assert!(finish_mu(mu, false).is_err());
        }
        for floor in [false, true] {
            for mu in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert!(finish_mu(mu, floor).is_err(), "{mu} floor {floor}");
            }
        }
    }
}
