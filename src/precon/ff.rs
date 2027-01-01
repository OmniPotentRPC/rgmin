//! Bonded geometric metric, and the force-field metric when the
//! curvatures come from a parameterised field.
//!
//! Makri, Ortner, and Kermode, *A preconditioning scheme for minimum
//! energy path finding methods*, J. Chem. Phys. 150, 094109 (2019),
//! <https://doi.org/10.1063/1.5064465>.
//!
//! [`bonded_terms`] builds bonds and angles from a cutoff and the
//! caller's force constants. Those constants are not the Makri field
//! parameters unless the caller supplies them. The atomistic bench
//! uses unit constants and reports this as a bonded geometric metric.
//!
//! `P` is the reduced (absolute-curvature) Hessian, the matrix of ASE
//! `FF` with `hessian='reduced'`. ASE's default is `spectral`. Each term
//! is `|∂²V/∂q²| (∂q/∂x)(∂q/∂x)^T`, plus `c_stab` on the diagonal. Two
//! terms differ from ASE near a line, where the derivative of the
//! coordinate has no limit. An angle within 10 degrees of straight also
//! bends in the second plane that holds its legs, so a straight angle has
//! a stiffness. A torsion fades between 20 and 10 degrees of a leg from
//! the axis, so `P` stays bounded. [`super::Lindh`] has the same terms.
//!
//! A harmonic bond uses `k` as the curvature. A harmonic angle uses
//! `k_θ`. A Morse bond uses the absolute second derivative
//! `|2 D α² exp(-α(r-r0)) (2 exp(-α(r-r0)) - 1)|`, which is the ASE
//! reduced Morse term, so the tail does not make `P` indefinite. A
//! harmonic torsion uses `k_φ (∂φ/∂x)(∂φ/∂x)^T`. Terms longer than
//! `r_cut` are dropped. Harmonic curvatures enter as absolute values,
//! the same convention as the Morse term, so a signed constant cannot
//! make `P` indefinite.
//!
//! [`Ff::assemble`] returns that sum at scale 1. The session multiplies
//! it by `μ`, see [`crate::Solver::set_precon`]. The matrix is symmetric
//! positive definite for `c_stab > 0` and `μ > 0`. The solve is that of
//! [`super::Lindh`].

use ndarray::{Array1, ArrayView1};

use super::blocks::{Blocks, Partners, Upper};
use super::geom::{Lattice, bend, nearest_pairs, norm, pos_of, require_atoms, scale3, torsion_end};
use super::solve::Spd;
use super::{Held, Metric, Settings, largest_finite};
use crate::error::{Error, Result};

/// Harmonic bond. `k` is the curvature, energy / Å².
#[derive(Clone, Copy, Debug)]
pub struct BondTerm {
    /// First atom.
    pub i: usize,
    /// Second atom.
    pub j: usize,
    /// Curvature.
    pub k: f64,
}

/// Harmonic angle. `k_theta` is energy / rad². The vertex is `vertex`.
#[derive(Clone, Copy, Debug)]
pub struct AngleTerm {
    /// First end.
    pub i: usize,
    /// Vertex.
    pub vertex: usize,
    /// Second end.
    pub k: usize,
    /// Curvature.
    pub k_theta: f64,
}

/// Morse bond. The reduced term uses the absolute curvature.
#[derive(Clone, Copy, Debug)]
pub struct MorseTerm {
    /// First atom.
    pub i: usize,
    /// Second atom.
    pub j: usize,
    /// Well depth.
    pub d: f64,
    /// Width `α`.
    pub alpha: f64,
    /// Equilibrium distance.
    pub r0: f64,
}

/// Harmonic torsion `(i, j, k, l)`. `k_phi` is energy / rad².
#[derive(Clone, Copy, Debug)]
pub struct DihedralTerm {
    /// First end.
    pub i: usize,
    /// Second atom, start of the central bond.
    pub j: usize,
    /// Third atom, end of the central bond.
    pub k: usize,
    /// Fourth atom.
    pub l: usize,
    /// Curvature.
    pub k_phi: f64,
}

/// Borrowed bonded terms. Empty slices contribute nothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct FfTerms<'a> {
    /// Harmonic bonds.
    pub bonds: &'a [BondTerm],
    /// Harmonic angles.
    pub angles: &'a [AngleTerm],
    /// Morse bonds.
    pub morses: &'a [MorseTerm],
    /// Harmonic torsions.
    pub dihedrals: &'a [DihedralTerm],
}

/// Parameters of the FF preconditioner.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct FfParams {
    /// Diagonal shift, in the units of the bond curvatures. Must be positive.
    /// Default `0.1`. Motions that no term resists, such as those of whole
    /// molecules against each other, have no other stiffness in the matrix.
    pub c_stab: f64,
    /// Drop a term whose leg is at least this long. `None` keeps all.
    pub r_cut: Option<f64>,
    /// Edges of an orthorhombic cell along x, y and z for the nearest image.
    /// A nonpositive component leaves that axis open.
    pub lengths: Option<[f64; 3]>,
    /// Lattice vectors in rows for the nearest image. A zero row leaves its
    /// axis open. Set this or [`Self::lengths`], not both.
    pub cell: Option<[[f64; 3]; 3]>,
    /// Energy scale `μ`. `None` leaves it to the session, see
    /// [`crate::Solver::set_precon`].
    pub mu: Option<f64>,
    /// Assemble the matrix and probe `μ` at every step, with one more gradient
    /// each time. A supplied [`Self::mu`] then serves only until a probe gives a
    /// scale.
    pub recalc_mu: bool,
    /// Residual `||r||_2 / ||b||_2` at which a solve ends. `None` is 1e-3 in a
    /// session that finds the energy scale itself, where a closer solve with the
    /// model saves no step. For a session with a supplied [`Self::mu`] and for a
    /// matrix on its own it is [`crate::DEFAULT_PRECON_RTOL`].
    pub rtol: Option<f64>,
    /// Reuse the previous PCG solution via Rayleigh projection when helpful.
    pub warm_start: bool,
    /// Threads for the products and the solves, the calling one included.
    /// `None` is serial, except inside of a Rayon pool, whose threads it takes.
    /// `Some(1)` is always serial.
    pub threads: Option<usize>,
}

with_setters!(FfParams {
    with_c_stab => c_stab: val f64,
    with_r_cut => r_cut: opt f64,
    with_lengths => lengths: opt [f64; 3],
    with_cell => cell: opt [[f64; 3]; 3],
    with_mu => mu: opt f64,
    with_recalc_mu => recalc_mu: val bool,
    with_rtol => rtol: opt f64,
    with_warm_start => warm_start: val bool,
    with_threads => threads: opt usize,
});

impl Default for FfParams {
    fn default() -> Self {
        Self {
            c_stab: 0.1,
            r_cut: None,
            lengths: None,
            cell: None,
            mu: None,
            recalc_mu: false,
            rtol: None,
            warm_start: true,
            threads: None,
        }
    }
}

impl FfParams {
    fn lattice(&self) -> Result<Lattice> {
        Lattice::of(self.cell, self.lengths)
    }

    fn settings(&self) -> Result<Settings> {
        Settings::new(self.rtol, self.warm_start, self.threads)
    }
}

/// Assembled FF preconditioner.
#[derive(Clone, Debug)]
pub struct Ff {
    r_nn: f64,
    metric: Metric,
}

/// Session copy of the bonded list.
#[derive(Clone, Debug)]
pub(crate) struct FfState {
    bonds: Vec<BondTerm>,
    angles: Vec<AngleTerm>,
    morses: Vec<MorseTerm>,
    dihedrals: Vec<DihedralTerm>,
    params: FfParams,
    lattice: Lattice,
    pub(super) held: Held,
}

impl Ff {
    /// Build `P` from explicit bonded terms.
    ///
    /// At least one term is required. Indices lie in `0..N` for a
    /// coordinate vector of length `3 N`.
    pub fn assemble(
        positions: ArrayView1<f64>,
        terms: FfTerms<'_>,
        params: &FfParams,
    ) -> Result<Self> {
        let (settings, lattice) = (params.settings()?, params.lattice()?);
        let (blocks, r_nn) = blocks_at(&lattice, positions, &terms, params, params.c_stab)?;
        Ok(Self {
            r_nn,
            metric: Metric::of_blocks(blocks, settings),
        })
    }

    /// The reduced Hessian of the terms as a dense array: the matrix of
    /// [`Self::assemble`] without `c_stab`. It is symmetric to the last bit.
    /// It is a sum of squares, so no eigenvalue is negative beyond rounding.
    pub fn hessian(
        positions: ArrayView1<f64>,
        terms: FfTerms<'_>,
        params: &FfParams,
    ) -> Result<ndarray::Array2<f64>> {
        let (blocks, _) = blocks_at(&params.lattice()?, positions, &terms, params, 0.0)?;
        Ok(blocks.to_dense())
    }

    /// Nearest-neighbour distance among the terms that entered `P`.
    #[must_use]
    pub fn r_nn(&self) -> f64 {
        self.r_nn
    }

    /// Matrix order, `3 N`.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.metric.dim()
    }

    /// `P v`.
    #[must_use]
    pub fn apply(&self, v: ArrayView1<f64>) -> Array1<f64> {
        self.metric.apply(v)
    }

    /// Solve `P x = rhs`. `None` when the iterate is not usable.
    #[must_use]
    pub fn solve(&self, rhs: ArrayView1<f64>) -> Option<Array1<f64>> {
        self.metric.solve(rhs)
    }

    /// Conjugate gradient iterations of a solve that starts from zero.
    #[must_use]
    pub fn solve_iterations(&self, rhs: ArrayView1<f64>) -> Option<usize> {
        self.metric.solve_iterations(rhs)
    }

    /// Number of stored scalar entries.
    #[must_use]
    pub fn stored_nonzeros(&self) -> usize {
        self.metric.stored_nonzeros()
    }

    /// Heap bytes of the stored matrix.
    #[must_use]
    pub fn csr_bytes(&self) -> usize {
        self.metric.csr_bytes()
    }

    /// The matrix as a dense array.
    #[must_use]
    pub fn to_dense(&self) -> ndarray::Array2<f64> {
        self.metric.to_dense()
    }
}

impl FfState {
    pub(crate) fn new(
        positions: ArrayView1<f64>,
        terms: FfTerms<'_>,
        params: &FfParams,
    ) -> Result<Self> {
        let mut state = Self::listed(terms, params.clone())?;
        let built = blocks_at(&state.lattice, positions, &terms, params, params.c_stab)?;
        state.held.seed_model(built, positions);
        Ok(state)
    }

    /// The terms without a matrix.
    fn listed(terms: FfTerms<'_>, params: FfParams) -> Result<Self> {
        let (settings, lattice) = (params.settings()?, params.lattice()?);
        Ok(Self {
            held: Held::of_model(settings, params.threads, params.mu, params.recalc_mu)?,
            bonds: terms.bonds.to_vec(),
            angles: terms.angles.to_vec(),
            morses: terms.morses.to_vec(),
            dihedrals: terms.dihedrals.to_vec(),
            params,
            lattice,
        })
    }

    #[cfg(feature = "capi")]
    pub(crate) fn deferred(
        bonds: Vec<BondTerm>,
        angles: Vec<AngleTerm>,
        params: FfParams,
    ) -> Result<Self> {
        if bonds.is_empty() && angles.is_empty() {
            return Err(Error::Precon {
                what: "ff has no bonded terms",
            });
        }
        check_c_stab(&params)?;
        let terms = FfTerms {
            bonds: &bonds,
            angles: &angles,
            ..FfTerms::default()
        };
        Self::listed(terms, params)
    }

    /// Brings the metric to `positions`, see [`Held::refresh`].
    pub(crate) fn refresh<G>(
        &mut self,
        positions: ArrayView1<f64>,
        grad_here: &Array1<f64>,
        grad: G,
    ) -> Result<bool>
    where
        G: FnMut(ArrayView1<f64>) -> Array1<f64>,
    {
        let terms = FfTerms {
            bonds: &self.bonds,
            angles: &self.angles,
            morses: &self.morses,
            dihedrals: &self.dihedrals,
        };
        let (params, lattice) = (&self.params, &self.lattice);
        self.held
            .refresh_model(positions, grad_here, lattice, grad, || {
                blocks_at(lattice, positions, &terms, params, params.c_stab)
            })
    }
}

fn check_c_stab(params: &FfParams) -> Result<()> {
    if !(params.c_stab.is_finite() && params.c_stab > 0.0) {
        return Err(Error::Precon {
            what: "c_stab is not positive",
        });
    }
    Ok(())
}

/// Every index names an atom, no term names one twice, and every parameter is
/// finite.
fn check_terms(terms: &FfTerms<'_>, natoms: usize) -> Result<()> {
    let distinct = |atoms: &[usize], usable: bool, what: &'static str| {
        if atoms.iter().any(|atom| *atom >= natoms) {
            return Err(Error::Precon {
                what: "bonded index is out of range",
            });
        }
        let repeated = (1..atoms.len()).any(|k| atoms[..k].contains(&atoms[k]));
        if repeated || !usable {
            return Err(Error::Precon { what });
        }
        Ok(())
    };
    for b in terms.bonds {
        distinct(&[b.i, b.j], b.k.is_finite(), "a bond term is not usable")?;
    }
    for a in terms.angles {
        let usable = a.k_theta.is_finite();
        distinct(&[a.i, a.vertex, a.k], usable, "an angle term is not usable")?;
    }
    for m in terms.morses {
        let usable = m.d.is_finite() && m.alpha.is_finite() && m.r0.is_finite() && m.r0 > 0.0;
        distinct(&[m.i, m.j], usable, "a morse term is not usable")?;
    }
    for d in terms.dihedrals {
        let usable = d.k_phi.is_finite();
        distinct(
            &[d.i, d.j, d.k, d.l],
            usable,
            "a dihedral term is not usable",
        )?;
    }
    Ok(())
}

/// The matrix at scale 1 with `shift` on its diagonal, and the largest
/// nearest-neighbour distance among the legs of the terms, 1 when there is
/// none.
fn blocks_at(
    lattice: &Lattice,
    positions: ArrayView1<f64>,
    terms: &FfTerms<'_>,
    params: &FfParams,
    shift: f64,
) -> Result<(Blocks, f64)> {
    let natoms = require_atoms(positions.len())?;
    check_c_stab(params)?;
    if terms.bonds.is_empty()
        && terms.angles.is_empty()
        && terms.morses.is_empty()
        && terms.dihedrals.is_empty()
    {
        return Err(Error::Precon {
            what: "ff has no bonded terms",
        });
    }
    if positions.iter().any(|v| !v.is_finite()) {
        return Err(Error::Precon {
            what: "a coordinate is not finite",
        });
    }
    check_terms(terms, natoms)?;
    let coords = positions.to_vec();
    let pos: Vec<[f64; 3]> = (0..natoms).map(|i| pos_of(&coords, i)).collect();
    let mut partners = Partners::new(pos.len());
    let mut note = |atoms: &[usize]| {
        for (n, s) in atoms.iter().enumerate() {
            for t in &atoms[n + 1..] {
                partners.note(*s, *t);
            }
        }
    };
    terms.bonds.iter().for_each(|b| note(&[b.i, b.j]));
    terms.morses.iter().for_each(|m| note(&[m.i, m.j]));
    terms
        .angles
        .iter()
        .for_each(|a| note(&[a.i, a.vertex, a.k]));
    terms
        .dihedrals
        .iter()
        .for_each(|d| note(&[d.i, d.j, d.k, d.l]));
    let mut upper = Upper::new(partners.pattern());

    // Unit vector from one atom to the nearest image of another, and its
    // length. `None` for a leg that takes no part.
    let leg = |from: usize, to: usize| {
        let d = lattice.nearest(pos[from], pos[to]);
        let r = norm(d);
        let kept = r > 1e-8 && params.r_cut.is_none_or(|cut| r < cut);
        kept.then(|| (scale3(d, 1.0 / r), r))
    };
    let mut nearest = vec![f64::INFINITY; pos.len()];
    let mut close = |i: usize, j: usize, r: f64| {
        nearest[i] = nearest[i].min(r);
        nearest[j] = nearest[j].min(r);
    };
    for b in terms.bonds {
        if let Some((e, r)) = leg(b.i, b.j) {
            upper.add_term(b.k.abs(), &[(b.i, e), (b.j, scale3(e, -1.0))]);
            close(b.i, b.j, r);
        }
    }
    for m in terms.morses {
        if let Some((e, r)) = leg(m.i, m.j) {
            let fold = crate::portable::exp(-m.alpha * (r - m.r0));
            let curvature = 2.0 * m.d * m.alpha * m.alpha * fold * (2.0 * fold - 1.0);
            upper.add_term(curvature.abs(), &[(m.i, e), (m.j, scale3(e, -1.0))]);
            close(m.i, m.j, r);
        }
    }
    for a in terms.angles {
        let (Some((u, ru)), Some((v, rv))) = (leg(a.vertex, a.i), leg(a.vertex, a.k)) else {
            continue;
        };
        for plane in bend(u, ru, v, rv) {
            if plane.weight > 0.0 {
                let vertex = std::array::from_fn(|x| -(plane.a[x] + plane.b[x]));
                let g = [(a.i, plane.a), (a.vertex, vertex), (a.k, plane.b)];
                upper.add_term(a.k_theta.abs() * plane.weight, &g);
            }
        }
        close(a.i, a.vertex, ru);
        close(a.k, a.vertex, rv);
    }
    for d in terms.dihedrals {
        let legs = (leg(d.j, d.i), leg(d.j, d.k), leg(d.k, d.l));
        let (Some((ei, ri)), Some((axis, length)), Some((el, rl))) = legs else {
            continue;
        };
        let back = scale3(axis, -1.0);
        let ends = (
            torsion_end(ei, ri, axis, length),
            torsion_end(el, rl, back, length),
        );
        let (Some(one), Some(two)) = ends else {
            continue;
        };
        let at_j = std::array::from_fn(|x| one.near * one.row[x] + two.far * two.row[x]);
        let at_k = std::array::from_fn(|x| two.near * two.row[x] + one.far * one.row[x]);
        let g = [(d.i, one.row), (d.j, at_j), (d.k, at_k), (d.l, two.row)];
        upper.add_term(d.k_phi.abs() * one.weight * two.weight, &g);
    }
    let r_nn = largest_finite(&nearest).unwrap_or(1.0);
    Ok((upper.finish(shift)?, r_nn))
}

/// Bonds for every pair inside `r_cut`, and an angle at each atom for
/// every pair of its neighbours. Force constants are the caller's.
///
/// `lengths` are the edges of an orthorhombic cell, [`bonded_terms_in_cell`]
/// takes any lattice.
pub fn bonded_terms(
    positions: ArrayView1<f64>,
    r_cut: f64,
    k_bond: f64,
    k_angle: f64,
    lengths: Option<[f64; 3]>,
) -> Result<(Vec<BondTerm>, Vec<AngleTerm>)> {
    let lattice = Lattice::orthorhombic(lengths)?;
    terms_on_lattice(positions, r_cut, k_bond, k_angle, &lattice)
}

/// [`bonded_terms`] in the cell with the lattice vectors `cell` in rows. A
/// zero row leaves its axis open.
pub fn bonded_terms_in_cell(
    positions: ArrayView1<f64>,
    r_cut: f64,
    k_bond: f64,
    k_angle: f64,
    cell: [[f64; 3]; 3],
) -> Result<(Vec<BondTerm>, Vec<AngleTerm>)> {
    terms_on_lattice(positions, r_cut, k_bond, k_angle, &Lattice::new(cell)?)
}

fn terms_on_lattice(
    positions: ArrayView1<f64>,
    r_cut: f64,
    k_bond: f64,
    k_angle: f64,
    lattice: &Lattice,
) -> Result<(Vec<BondTerm>, Vec<AngleTerm>)> {
    let natoms = require_atoms(positions.len())?;
    if !(r_cut.is_finite() && r_cut > 0.0 && k_bond.is_finite() && k_angle.is_finite()) {
        return Err(Error::Precon {
            what: "bonded cutoff or force constant is not usable",
        });
    }
    let owned = positions.to_vec();
    let coords: Vec<[f64; 3]> = (0..natoms).map(|i| pos_of(&owned, i)).collect();
    let mut bonds = Vec::new();
    let mut adj = vec![Vec::new(); natoms];
    // The pairs are sorted, so every atom receives its neighbours in order.
    for (i, j, _) in nearest_pairs(&coords, r_cut, lattice)? {
        bonds.push(BondTerm { i, j, k: k_bond });
        adj[i].push(j);
        adj[j].push(i);
    }
    let mut angles = Vec::new();
    for (vertex, ends) in adj.iter().enumerate() {
        for (n, &i) in ends.iter().enumerate() {
            for &k in &ends[n + 1..] {
                angles.push(AngleTerm {
                    i,
                    vertex,
                    k,
                    k_theta: k_angle,
                });
            }
        }
    }
    Ok((bonds, angles))
}

#[cfg(test)]
mod tests {
    use super::super::geom::reference::angle_grad;
    use super::*;
    use ndarray::array;

    #[test]
    fn a_harmonic_bond_is_the_outer_product_of_its_gradient() {
        let pos = array![1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let bonds = [BondTerm { i: 0, j: 1, k: 2.5 }];
        let terms = FfTerms {
            bonds: &bonds,
            ..FfTerms::default()
        };
        let params = FfParams::default();
        let p = Ff::assemble(pos.view(), terms, &params).unwrap();
        let u = array![1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let form = u.dot(&p.apply(u.view()));
        assert!((form - 2.6).abs() < 1e-12, "form {form}");
        let t = array![1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let trans = t.dot(&p.apply(t.view()));
        assert!((trans - 0.2).abs() < 1e-12, "translation {trans}");
        let dense = p.to_dense();
        assert!(crate::qn::solve_spd(&dense, &u).is_some());
    }

    #[test]
    fn an_angle_term_matches_the_wilson_gradient() {
        let pos = array![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let angles = [AngleTerm {
            i: 0,
            vertex: 1,
            k: 2,
            k_theta: 3.0,
        }];
        let terms = FfTerms {
            angles: &angles,
            ..FfTerms::default()
        };
        let params = FfParams {
            c_stab: 0.2,
            ..FfParams::default()
        };
        let p = Ff::assemble(pos.view(), terms, &params).unwrap();
        let (gi, gj, gk) =
            angle_grad([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], None).unwrap();
        let mut g = Array1::zeros(9);
        for d in 0..3 {
            g[d] = gi[d];
            g[3 + d] = gj[d];
            g[6 + d] = gk[d];
        }
        let u = array![0.3, -0.1, 0.2, 0.0, 0.4, -0.2, -0.3, 0.1, 0.05];
        let expect = 3.0 * g.dot(&u).powi(2) + 0.2 * u.dot(&u);
        let form = u.dot(&p.apply(u.view()));
        assert!((form - expect).abs() < 1e-8, "form {form} expect {expect}");
    }

    #[test]
    fn the_morse_tail_stays_positive() {
        let pos = array![3.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let morses = [MorseTerm {
            i: 0,
            j: 1,
            d: 1.0,
            alpha: 1.5,
            r0: 1.0,
        }];
        let terms = FfTerms {
            morses: &morses,
            ..FfTerms::default()
        };
        let p = Ff::assemble(pos.view(), terms, &FfParams::default()).unwrap();
        let u = array![1.0, 0.2, -0.1, -0.4, 0.0, 0.3];
        let form = u.dot(&p.apply(u.view()));
        assert!(form > 0.0, "form {form}");
        let e = (-1.5_f64 * (3.0 - 1.0)).exp();
        let curv = (2.0 * 1.0 * 1.5 * 1.5 * e * (2.0 * e - 1.0)).abs();
        let stretch = array![1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let along = stretch.dot(&p.apply(stretch.view()));
        assert!(
            (along - (curv + 0.1)).abs() < 1e-8,
            "along {along} curv {curv}"
        );
    }
}
