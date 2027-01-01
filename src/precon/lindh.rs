//! The Lindh model Hessian and the preconditioner made from it.
//!
//! Lindh, Bernhardsson, Karlström, and Malmqvist, *On the use of a
//! Hessian model function in molecular geometry optimizations*,
//! Chem. Phys. Lett. 241, 423 (1995),
//! <https://doi.org/10.1016/0009-2614(95)00646-L>.
//!
//! The model is a sum of reduced Hessians `k (∂q/∂x)(∂q/∂x)^T` over the
//! distances, angles and torsions `q` of the bonded atoms. A pair at the
//! distance `r` has the weight `ρ = exp(α (r_ref² - r²))` with the paper's
//! six `α` and six `r_ref`, indexed by element row (H/He, Li-Ne, Na and
//! heavier). The constants are
//!
//! - `0.45 ρ_ij` hartree/bohr² for the distance `i j`,
//! - `0.15 ρ_ij ρ_jk` hartree/rad² for the angle `i j k`,
//! - `0.005 ρ_ij ρ_jk ρ_kl` hartree/rad² for the torsion `i j k l`.
//!
//! [`assemble_model`] builds the matrix for this module and for
//! [`crate::lindh`]. It takes any number of lattice vectors. A pair is a
//! bond for every image of its second atom that is close enough. A bend or
//! a torsion is a chain of such bonds. It counts when at least one of its
//! atoms is free and the product of its weights, to which its stiffness is
//! proportional, reaches a threshold. Straight angles bend in two planes, and
//! a torsion fades where one of its legs lies on the axis, see
//! [`super::geom`].
//!
//! The torsions about one bond are added together. The blocks of its two
//! atoms come from sums over the two sides, and a torsion costs one block
//! instead of ten. The threshold therefore judges each end of a torsion once,
//! together with the bond and the strongest end on the other side.
//!
//! [`Lindh::assemble`] returns the model in eV and Å at scale 1, with
//! `c_stab` on the diagonal. The session multiplies it by `μ`, see
//! [`crate::Solver::set_precon`]. `P` is symmetric positive definite for
//! `c_stab > 0` and `μ > 0`. The solve is the conjugate gradient iteration
//! shared with [`super::Exp`], preconditioned by the inverses of the 3 by 3
//! diagonal blocks. The terms are added in the order of the atom numbers, so
//! the matrix does not depend on the thread count.

use ndarray::{Array1, ArrayView1};

use super::blocks::{
    Block, Blocks, Partners, Pattern, Upper, add_scaled, add_to, negative, outer, transposed,
};
use super::geom::{
    Lattice, TorsionEnd, bend, pairs_in_range, pos_of, require_atoms, scale3, torsion_end,
};
use super::solve::Spd;
use super::{Held, Metric, Settings, largest_finite};
use crate::error::{Error, Result};

/// Å.
pub(crate) const BOHR: f64 = 0.529177210903;
/// eV.
pub(crate) const HARTREE: f64 = 27.211386245988;
const BOHR2: f64 = BOHR * BOHR;
/// Least weight of a bond without a cutoff.
const RHO_MIN: f64 = 1e-3;
/// Least product of the weights in an angle and in a torsion without a cutoff. A
/// bend of that product has 0.012 eV/rad². For an atom 1 Å from the vertex that
/// is an eighth of the default `c_stab`.
const CHAIN_MIN: f64 = 3e-3;

/// `α`, bohr⁻², by element row.
pub(crate) const ALPHA: [[f64; 3]; 3] = [
    [1.0000, 0.3949, 0.3949],
    [0.3949, 0.2800, 0.2800],
    [0.3949, 0.2800, 0.2800],
];
/// `r_ref`, bohr, by element row.
pub(crate) const RREF: [[f64; 3]; 3] = [[1.35, 2.10, 2.53], [2.10, 2.87, 3.40], [2.53, 3.40, 3.40]];

/// hartree/bohr².
const K_STRETCH: f64 = 0.45;
/// hartree/rad².
const K_BEND: f64 = 0.15;
/// hartree/rad².
const K_TORSION: f64 = 0.005;

/// Element row of an atomic number.
pub(crate) fn row_of(z: i32) -> usize {
    match z {
        ..=2 => 0,
        3..=10 => 1,
        _ => 2,
    }
}

/// `ρ` of two element rows at the distance `r`, Å.
fn weight(a: usize, b: usize, r: f64) -> f64 {
    let reference = RREF[a][b] * BOHR;
    crate::portable::exp(ALPHA[a][b] / BOHR2 * (reference * reference - r * r))
}

/// Distance that no pair of `sites` with a weight of `least` exceeds, Å.
pub(crate) fn reach(sites: &[Site], least: f64) -> f64 {
    let mut present = [false; 3];
    for site in sites {
        present[site.row] = true;
    }
    let mut far = 0.0_f64;
    for a in (0..3).filter(|a| present[*a]) {
        for b in (0..3).filter(|b| present[*b]) {
            let reference = RREF[a][b] * BOHR;
            let beyond = -crate::portable::ln(least) * BOHR2 / ALPHA[a][b];
            far = far.max(reference * reference + beyond);
        }
    }
    far.sqrt() * 1.001 + 1.0e-8
}

/// One atom of the model.
pub(crate) struct Site {
    /// Element row.
    pub row: usize,
    /// Position, Å.
    pub pos: [f64; 3],
}

/// What a user of the model asks for.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Model {
    /// One hartree in the energy unit of the matrix.
    pub energy: f64,
    /// Least weight of a bond.
    pub bond: f64,
    /// Least weight of each bond in an angle and in a torsion. Not below
    /// `bond`.
    pub leg: f64,
    /// Least product of the weights of the bonds in an angle and in a torsion.
    pub chain: f64,
    /// Every pair below this distance, Å, is a bond, and every chain of such
    /// pairs has its angle and its torsion, whatever the weights.
    pub r_cut: Option<f64>,
    pub bends: bool,
    pub torsions: bool,
    /// Added to the diagonal, energy/Å².
    pub c_stab: f64,
}

impl Model {
    /// [`Self::chain`] with the exception that a cutoff makes.
    fn least(&self) -> f64 {
        if self.r_cut.is_some() {
            0.0
        } else {
            self.chain
        }
    }
}

/// A pair of atoms that attract each other.
pub(crate) struct Bond {
    pub i: usize,
    /// Not below `i`. Equal to it for a bond to an image of the same atom.
    pub j: usize,
    pub rho: f64,
    /// Length, Å.
    pub r: f64,
    /// Unit vector from `i` to the image of `j`.
    pub e: [f64; 3],
    /// Whether the bond may take part in an angle or a torsion.
    strong: bool,
}

/// The bonds of the model, sorted by their atoms and the image.
pub(crate) fn bonds(sites: &[Site], lattice: &Lattice, model: &Model) -> Result<Vec<Bond>> {
    let pos: Vec<[f64; 3]> = sites.iter().map(|site| site.pos).collect();
    let cutoff = model.r_cut.unwrap_or_else(|| reach(sites, model.bond));
    let every = model.r_cut.is_some();
    let chains = model.bends || model.torsions;
    let mut bonds = Vec::new();
    let mut strongest = 0.0_f64;
    for pair in pairs_in_range(&pos, cutoff, lattice)? {
        let rho = weight(sites[pair.i].row, sites[pair.j].row, pair.r);
        if every || rho >= model.bond {
            strongest = strongest.max(rho);
            bonds.push(Bond {
                i: pair.i,
                j: pair.j,
                rho,
                r: pair.r,
                e: scale3(pair.d, 1.0 / pair.r),
                strong: chains && (every || rho >= model.leg),
            });
        }
    }
    // What the other bonds of a chain can add at most.
    let others = if model.torsions {
        strongest.max(strongest * strongest)
    } else {
        strongest
    };
    for bond in &mut bonds {
        bond.strong &= bond.rho * others >= model.least();
    }
    Ok(bonds)
}

/// A strong bond as one of its atoms sees it.
#[derive(Clone)]
struct Leg {
    site: usize,
    /// Twice the number of the bond, plus one at its second atom.
    end: usize,
    rho: f64,
    r: f64,
    /// Unit vector away from the vertex.
    e: [f64; 3],
}

/// The legs of every atom, sorted by the atom they lead to.
struct Legs {
    start: Vec<usize>,
    legs: Vec<Leg>,
}

impl Legs {
    fn new(bonds: &[Bond], sites: usize) -> Self {
        let strong = || bonds.iter().enumerate().filter(|(_, bond)| bond.strong);
        let mut start = vec![0usize; sites + 1];
        for (_, bond) in strong() {
            start[bond.i + 1] += 1;
            start[bond.j + 1] += 1;
        }
        for v in 0..sites {
            start[v + 1] += start[v];
        }
        // The bonds come in the order of their first atom, then of their
        // second. Every atom thus receives its lower partners first.
        let mut next = start.clone();
        let unset = Leg {
            site: 0,
            end: 0,
            rho: 0.0,
            r: 0.0,
            e: [0.0; 3],
        };
        let mut legs = vec![unset; start[sites]];
        for (number, bond) in strong() {
            for (end, vertex, site, sign) in [(0, bond.i, bond.j, 1.0), (1, bond.j, bond.i, -1.0)] {
                legs[next[vertex]] = Leg {
                    site,
                    end: 2 * number + end,
                    rho: bond.rho,
                    r: bond.r,
                    e: scale3(bond.e, sign),
                };
                next[vertex] += 1;
            }
        }
        Self { start, legs }
    }

    fn sites(&self) -> usize {
        self.start.len() - 1
    }

    fn at(&self, vertex: usize) -> &[Leg] {
        &self.legs[self.start[vertex]..self.start[vertex + 1]]
    }
}

/// The legs at both ends of the strong bond `number` that end one of its
/// torsions. A leg does when the product with the bond and the strongest leg at
/// the other end is at least `least`.
fn torsion_legs<'a>(
    bond: &Bond,
    number: usize,
    legs: &'a Legs,
    least: f64,
) -> [impl Iterator<Item = &'a Leg> + Clone; 2] {
    let ends = [(bond.i, 2 * number), (bond.j, 2 * number + 1)];
    let others = |side: usize| {
        let (vertex, own) = ends[side];
        legs.at(vertex).iter().filter(move |leg| leg.end != own)
    };
    std::array::from_fn(|side| {
        let strongest = others(1 - side).fold(0.0_f64, |most, leg| most.max(leg.rho));
        let across = bond.rho * strongest;
        others(side).filter(move |leg| leg.rho * across >= least)
    })
}

/// The blocks that the terms reach.
fn pattern(bonds: &[Bond], legs: &Legs, free: usize, model: &Model) -> Pattern {
    let least = model.least();
    let mut partners = Partners::new(free);
    let mut note = |s: usize, t: usize| {
        if s != t && s.max(t) < free {
            partners.note(s, t);
        }
    };
    for bond in bonds {
        note(bond.i, bond.j);
    }
    if model.bends {
        for v in 0..legs.sites() {
            let at = legs.at(v);
            for (a, one) in at.iter().enumerate() {
                for two in &at[a + 1..] {
                    if one.rho * two.rho >= least {
                        note(one.site, two.site);
                    }
                }
            }
        }
    }
    if model.torsions {
        for (number, bond) in bonds.iter().enumerate().filter(|(_, bond)| bond.strong) {
            let [left, right] = torsion_legs(bond, number, legs, least);
            for one in left {
                note(one.site, bond.j);
                for two in right.clone() {
                    note(one.site, two.site);
                }
            }
            for two in right {
                note(two.site, bond.i);
            }
        }
    }
    partners.pattern()
}

fn add_stretches(upper: &mut Upper, bonds: &[Bond], constant: f64) {
    for bond in bonds {
        // An atom and its own image keep their distance.
        if bond.i != bond.j {
            let block = outer(constant * bond.rho, bond.e, bond.e);
            upper.add_diagonal(bond.i, &block);
            upper.add_diagonal(bond.j, &block);
            upper.add_pair(bond.i, bond.j, &negative(&block));
        }
    }
}

/// Every pair of legs at every vertex whose product is at least `least`.
///
/// The derivative at the vertex is the opposite of the sum over the two ends.
/// The blocks of the vertex are therefore sums over its legs, and they are
/// added once for each leg.
fn add_bends(upper: &mut Upper, legs: &Legs, free: usize, constant: f64, least: f64) {
    /// What the bends of one vertex add for one leg.
    #[derive(Clone, Default)]
    struct End {
        /// Block of the end with itself.
        own: Block,
        /// Blocks of the end with the other ends.
        others: Block,
    }
    let mut ends: Vec<End> = Vec::new();
    for v in 0..legs.sites() {
        let at = legs.at(v);
        // Two frozen ends at a frozen vertex give no term. Frozen atoms have
        // the higher numbers, so their legs come last.
        let first = if v < free {
            at.len()
        } else {
            at.partition_point(|leg| leg.site < free)
        };
        if first == 0 || at.len() < 2 {
            continue;
        }
        ends.clear();
        ends.resize(at.len(), End::default());
        for a in 0..first {
            for b in a + 1..at.len() {
                let product = at[a].rho * at[b].rho;
                if product < least {
                    continue;
                }
                let k = constant * product;
                let mut between = Block::default();
                for plane in bend(at[a].e, at[a].r, at[b].e, at[b].r) {
                    if plane.weight > 0.0 {
                        let k = k * plane.weight;
                        add_to(&mut ends[a].own, &outer(k, plane.a, plane.a));
                        add_to(&mut ends[b].own, &outer(k, plane.b, plane.b));
                        add_to(&mut between, &outer(k, plane.a, plane.b));
                    }
                }
                upper.add_pair(at[a].site, at[b].site, &between);
                add_to(&mut ends[a].others, &between);
                add_to(&mut ends[b].others, &transposed(&between));
            }
        }
        let mut vertex = Block::default();
        for (leg, end) in at.iter().zip(&mut ends) {
            upper.add_diagonal(leg.site, &end.own);
            add_to(&mut end.others, &end.own);
            add_to(&mut vertex, &end.others);
            upper.add_pair(leg.site, v, &negative(&end.others));
        }
        upper.add_diagonal(v, &vertex);
    }
}

/// The torsion ends on one side of a bond.
#[derive(Default)]
struct Side {
    /// The end atom and its derivative. The weight holds the one of the leg.
    ends: Vec<(usize, TorsionEnd)>,
    /// Sum of the weights.
    weight: f64,
    /// Weighted sum of the derivatives at the centre of this side.
    near: [f64; 3],
    /// Weighted sum of the derivatives at the other centre.
    far: [f64; 3],
}

impl Side {
    /// `axis` leads from the vertex of `legs` to the other centre at the
    /// distance `d`.
    fn fill<'a>(&mut self, legs: impl Iterator<Item = &'a Leg>, axis: [f64; 3], d: f64) {
        self.ends.clear();
        self.weight = 0.0;
        self.near = [0.0; 3];
        self.far = [0.0; 3];
        for leg in legs {
            if let Some(mut end) = torsion_end(leg.e, leg.r, axis, d) {
                end.weight *= leg.rho;
                self.weight += end.weight;
                for (k, row) in end.row.iter().enumerate() {
                    self.near[k] += end.weight * end.near * row;
                    self.far[k] += end.weight * end.far * row;
                }
                self.ends.push((leg.site, end));
            }
        }
    }
}

/// The torsions about every strong bond between the legs of [`torsion_legs`].
///
/// The derivative of a torsion is the sum `D_i + D_l` over its two ends, and
/// its weight is a product over them. With `S = Σ w D` and `W = Σ w` on each
/// side of the bond, the torsions about it add up to
/// `W_R Σ w D_i D_i^T + W_L Σ w D_l D_l^T + S_L S_R^T + S_R S_L^T`.
/// The ends of a three-membered ring are one atom, and their derivatives
/// cancel there.
fn add_torsions(
    upper: &mut Upper,
    bonds: &[Bond],
    legs: &Legs,
    free: usize,
    constant: f64,
    least: f64,
) {
    let mut left = Side::default();
    let mut right = Side::default();
    for (number, bond) in bonds.iter().enumerate().filter(|(_, bond)| bond.strong) {
        let back = scale3(bond.e, -1.0);
        let [at_i, at_j] = torsion_legs(bond, number, legs, least);
        left.fill(at_i, bond.e, bond.r);
        right.fill(at_j, back, bond.r);
        let (Some(first_i), Some(first_l)) = (left.ends.first(), right.ends.first()) else {
            continue;
        };
        // Frozen atoms have the higher numbers.
        if bond.i.min(first_i.0).min(first_l.0) >= free {
            continue;
        }
        let k = constant * bond.rho;
        let centres = [bond.i, bond.j];
        let mut at_centre = [Block::default(); 2];
        let mut between = outer(k, left.near, right.near);
        add_to(&mut between, &outer(k, right.far, left.far));
        for (c, side, across) in [(0, &left, &right), (1, &right, &left)] {
            for (site, end) in &side.ends {
                let k = k * end.weight;
                let with = |share: f64, sum: [f64; 3]| {
                    std::array::from_fn(|x| across.weight * share * end.row[x] + sum[x])
                };
                let near = outer(k, end.row, with(end.near, across.far));
                let far = outer(k, end.row, with(end.far, across.near));
                upper.add_pair(*site, centres[c], &near);
                upper.add_pair(*site, centres[1 - c], &far);
                let own = outer(k * across.weight, end.row, end.row);
                upper.add_diagonal(*site, &own);
                add_scaled(&mut at_centre[c], end.near * end.near, &own);
                add_scaled(&mut at_centre[1 - c], end.far * end.far, &own);
                add_scaled(&mut between, end.near * end.far, &own);
            }
        }
        upper.add_diagonal(bond.i, &at_centre[0]);
        upper.add_diagonal(bond.j, &at_centre[1]);
        upper.add_pair(bond.i, bond.i, &outer(k, left.near, right.far));
        upper.add_pair(bond.j, bond.j, &outer(k, left.far, right.near));
        upper.add_pair(bond.i, bond.j, &between);
        for (i, one) in &left.ends {
            for (l, two) in &right.ends {
                let block = outer(k * one.weight * two.weight, one.row, two.row);
                upper.add_pair(*i, *l, &block);
            }
        }
    }
}

/// The model Hessian of the first `free` sites with `c_stab` on its diagonal,
/// and the largest nearest-neighbour distance of a bonded free atom.
/// Without a bond, the free sites and their images set the scale.
pub(crate) fn assemble_model(
    sites: &[Site],
    free: usize,
    lattice: &Lattice,
    model: &Model,
) -> Result<(Blocks, f64)> {
    if sites.iter().flat_map(|s| s.pos).any(|v| !v.is_finite()) {
        return Err(Error::Precon {
            what: "a coordinate is not finite",
        });
    }
    let bonds = bonds(sites, lattice, model)?;
    let mut nearest = vec![f64::INFINITY; sites.len()];
    for bond in &bonds {
        for s in [bond.i, bond.j] {
            nearest[s] = nearest[s].min(bond.r);
        }
    }
    let legs = Legs::new(&bonds, sites.len());
    let least = model.least();
    let mut upper = Upper::new(pattern(&bonds, &legs, free, model));
    add_stretches(&mut upper, &bonds, model.energy * K_STRETCH / BOHR2);
    if model.bends {
        add_bends(&mut upper, &legs, free, model.energy * K_BEND, least);
    }
    if model.torsions {
        let constant = model.energy * K_TORSION;
        add_torsions(&mut upper, &bonds, &legs, free, constant, least);
    }
    let distance = match largest_finite(&nearest[..free]) {
        Some(r) => r,
        None => {
            let positions: Vec<_> = sites[..free].iter().map(|s| s.pos).collect();
            super::geom::spacing(&positions, lattice)?.unwrap_or(1.0)
        }
    };
    Ok((upper.finish(model.c_stab)?, distance))
}

/// An atom with no coordinate in the free vector.
#[derive(Clone, Copy, Debug)]
pub struct Ghost {
    /// Atomic number.
    pub z: i32,
    /// Cartesian position, same frame as the free coordinates.
    pub position: [f64; 3],
}

/// Parameters of the Lindh preconditioner.
///
/// `c_stab` defaults to `0.1` eV/Å². `r_cut` `None` keeps a pair whose
/// Lindh weight is at least `1e-3`, and an angle or a torsion whose weights
/// have a product of at least `3e-3`. `angles` and `dihedrals` default on.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct LindhParams {
    /// Diagonal shift, eV/Å². Must be positive.
    pub c_stab: f64,
    /// Hard cutoff, Å. `None` uses the weight thresholds.
    pub r_cut: Option<f64>,
    /// Include the angles.
    pub angles: bool,
    /// Include the torsions.
    pub dihedrals: bool,
    /// Edges of an orthorhombic cell along x, y and z, Å.
    /// A nonpositive component leaves that axis open.
    pub lengths: Option<[f64; 3]>,
    /// Lattice vectors in rows, Å. A zero row leaves its axis open.
    /// Set this or [`Self::lengths`], not both.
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

with_setters!(LindhParams {
    with_c_stab => c_stab: val f64,
    with_r_cut => r_cut: opt f64,
    with_angles => angles: val bool,
    with_dihedrals => dihedrals: val bool,
    with_lengths => lengths: opt [f64; 3],
    with_cell => cell: opt [[f64; 3]; 3],
    with_mu => mu: opt f64,
    with_recalc_mu => recalc_mu: val bool,
    with_rtol => rtol: opt f64,
    with_warm_start => warm_start: val bool,
    with_threads => threads: opt usize,
});

impl Default for LindhParams {
    fn default() -> Self {
        Self {
            c_stab: 0.1,
            r_cut: None,
            angles: true,
            dihedrals: true,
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

impl LindhParams {
    fn check(&self) -> Result<()> {
        if !(self.c_stab.is_finite() && self.c_stab > 0.0) {
            return Err(Error::Precon {
                what: "c_stab is not positive",
            });
        }
        if let Some(cut) = self.r_cut
            && !(cut.is_finite() && cut > 0.0)
        {
            return Err(Error::Precon {
                what: "r_cut is not positive",
            });
        }
        Ok(())
    }

    fn lattice(&self) -> Result<Lattice> {
        Lattice::of(self.cell, self.lengths)
    }

    fn settings(&self) -> Result<Settings> {
        Settings::new(self.rtol, self.warm_start, self.threads)
    }

    /// The model in eV and Å with `shift` on its diagonal.
    fn model(&self, shift: f64) -> Result<Model> {
        self.check()?;
        Ok(Model {
            energy: HARTREE,
            bond: RHO_MIN,
            leg: RHO_MIN,
            chain: CHAIN_MIN,
            r_cut: self.r_cut,
            bends: self.angles,
            torsions: self.dihedrals,
            c_stab: shift,
        })
    }
}

fn check_numbers(z: &[i32], ghosts: &[Ghost]) -> Result<()> {
    if z.iter().any(|a| *a <= 0) || ghosts.iter().any(|g| g.z <= 0) {
        return Err(Error::Precon {
            what: "atomic number is not positive",
        });
    }
    Ok(())
}

/// The matrix of `model` at `positions`, and its nearest-neighbour distance.
fn blocks_at(
    lattice: &Lattice,
    positions: ArrayView1<f64>,
    z: &[i32],
    ghosts: &[Ghost],
    model: &Model,
) -> Result<(Blocks, f64)> {
    let natoms = require_atoms(positions.len())?;
    if z.len() != natoms {
        return Err(Error::Precon {
            what: "atomic numbers do not match the coordinate vector",
        });
    }
    check_numbers(z, ghosts)?;
    let coords = positions.to_vec();
    let free = z.iter().enumerate().map(|(i, z)| (*z, pos_of(&coords, i)));
    let frozen = ghosts.iter().map(|ghost| (ghost.z, ghost.position));
    let site = |(z, pos)| Site {
        row: row_of(z),
        pos,
    };
    let sites: Vec<Site> = free.chain(frozen).map(site).collect();
    assemble_model(&sites, natoms, lattice, model)
}

/// Assembled Lindh preconditioner.
#[derive(Clone, Debug)]
pub struct Lindh {
    r_nn: f64,
    metric: Metric,
}

/// Session copy. The matrix is rebuilt from the current positions.
#[derive(Clone, Debug)]
pub(crate) struct LindhState {
    z: Vec<i32>,
    ghosts: Vec<Ghost>,
    model: Model,
    lattice: Lattice,
    pub(super) held: Held,
}

impl Lindh {
    /// Build `P` at `positions`.
    ///
    /// `positions` has length `3 N` in C order. `z` has length `N`.
    /// `ghosts` are frozen atoms. A bond, an angle or a torsion that holds a
    /// ghost contributes the blocks of its free atoms, so `P` is the free
    /// block of the matrix of all atoms.
    pub fn assemble(
        positions: ArrayView1<f64>,
        z: &[i32],
        ghosts: &[Ghost],
        params: &LindhParams,
    ) -> Result<Self> {
        let (settings, lattice) = (params.settings()?, params.lattice()?);
        let model = params.model(params.c_stab)?;
        let (blocks, r_nn) = blocks_at(&lattice, positions, z, ghosts, &model)?;
        Ok(Self {
            r_nn,
            metric: Metric::of_blocks(blocks, settings),
        })
    }

    /// The model Hessian of the free atoms, eV/Å², as a dense array: the
    /// matrix of [`Self::assemble`] without `c_stab`. It is symmetric to the
    /// last bit. It is a sum of squares, so no eigenvalue is negative beyond
    /// rounding.
    pub fn hessian(
        positions: ArrayView1<f64>,
        z: &[i32],
        ghosts: &[Ghost],
        params: &LindhParams,
    ) -> Result<ndarray::Array2<f64>> {
        let (lattice, model) = (params.lattice()?, params.model(0.0)?);
        let (blocks, _) = blocks_at(&lattice, positions, z, ghosts, &model)?;
        Ok(blocks.to_dense())
    }

    /// Nearest-neighbour distance of this assembly.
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

impl LindhState {
    pub(crate) fn new(
        positions: ArrayView1<f64>,
        z: &[i32],
        ghosts: &[Ghost],
        params: &LindhParams,
    ) -> Result<Self> {
        let mut state = Self::listed(z.to_vec(), ghosts.to_vec(), params)?;
        let built = blocks_at(&state.lattice, positions, z, ghosts, &state.model)?;
        state.held.seed_model(built, positions);
        Ok(state)
    }

    /// The atoms without a matrix.
    fn listed(z: Vec<i32>, ghosts: Vec<Ghost>, params: &LindhParams) -> Result<Self> {
        let (settings, lattice) = (params.settings()?, params.lattice()?);
        Ok(Self {
            held: Held::of_model(settings, params.threads, params.mu, params.recalc_mu)?,
            z,
            ghosts,
            model: params.model(params.c_stab)?,
            lattice,
        })
    }

    #[cfg(feature = "capi")]
    pub(crate) fn deferred(z: Vec<i32>, ghosts: Vec<Ghost>, params: &LindhParams) -> Result<Self> {
        if z.is_empty() {
            return Err(Error::Precon {
                what: "atomic number is not positive",
            });
        }
        check_numbers(&z, &ghosts)?;
        Self::listed(z, ghosts, params)
    }

    /// `terms` in place of what `params` selects, without a matrix.
    pub(crate) fn with_terms(z: Vec<i32>, params: &LindhParams, terms: Model) -> Result<Self> {
        let mut state = Self::listed(z, Vec::new(), params)?;
        state.model = Model {
            energy: HARTREE,
            c_stab: params.c_stab,
            ..terms
        };
        Ok(state)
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
        let (z, ghosts, model, lattice) = (&self.z, &self.ghosts, &self.model, &self.lattice);
        self.held
            .refresh_model(positions, grad_here, lattice, grad, || {
                blocks_at(lattice, positions, z, ghosts, model)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::super::geom::reference::{add3, angle_grad, dihedral_grad};
    use super::super::geom::{cross, dot, norm, sub3};
    use super::*;
    use ndarray::array;

    fn k_stretch() -> f64 {
        K_STRETCH * HARTREE / BOHR2
    }

    fn rho(z1: i32, z2: i32, r: f64) -> f64 {
        weight(row_of(z1), row_of(z2), r)
    }

    fn constants(z1: i32, z2: i32, r: f64) -> (f64, f64) {
        (k_stretch() * rho(z1, z2, r), 0.1)
    }

    #[test]
    fn the_probe_uses_site_spacing_when_no_bond_reaches_a_free_atom() {
        let pos = array![0.0, 0.0, 0.0, 0.0, 0.0, 12.0];
        let metric = Lindh::assemble(pos.view(), &[1, 1], &[], &LindhParams::default()).unwrap();
        assert_eq!(metric.r_nn(), 12.0);
    }

    #[test]
    fn a_stretch_matches_the_reduced_bond() {
        let pos = array![0.74, 0.0, 0.0, 0.0, 0.0, 0.0];
        let z = [1, 1];
        let p = Lindh::assemble(pos.view(), &z, &[], &LindhParams::default()).unwrap();
        let (kr, c) = constants(1, 1, 0.74);
        let u = array![1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let form = u.dot(&p.apply(u.view()));
        assert!((form - (kr + c)).abs() < 1e-8, "form {form} kr {kr}");
        let t = array![1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let trans = t.dot(&p.apply(t.view()));
        assert!((trans - 2.0 * c).abs() < 1e-8, "translation {trans}");
    }

    #[test]
    fn the_matrix_is_symmetric_positive_definite() {
        let pos = array![
            0.0,
            0.0,
            0.0,
            0.96,
            0.0,
            0.0,
            0.96 * 104.5_f64.to_radians().cos(),
            0.96 * 104.5_f64.to_radians().sin(),
            0.0
        ];
        let z = [8, 1, 1];
        let p = Lindh::assemble(pos.view(), &z, &[], &LindhParams::default()).unwrap();
        let dense = p.to_dense();
        for i in 0..9 {
            for j in 0..i {
                assert!((dense[(i, j)] - dense[(j, i)]).abs() < 1e-9);
            }
        }
        let rhs = array![0.2, -0.1, 0.05, 0.0, 0.3, -0.2, -0.1, 0.0, 0.15];
        let sparse = p.solve(rhs.view()).expect("pcg");
        let dense_sol = crate::qn::solve_spd(&dense, &rhs).expect("chol");
        let err = (&sparse - &dense_sol)
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        assert!(err < 1e-6, "sparse vs dense {err}");
    }

    /// Two crossed rows of atoms. Nearly every pair is a bond of the model,
    /// so the cluster has three-membered rings and torsions about every bond.
    /// The atoms 0, 1 and 2 form an angle of 175 degrees.
    fn cluster() -> Vec<Site> {
        let atoms = [
            (6, [0.0, 0.0, 0.0]),
            (6, [1.4, 0.1, -0.1]),
            (8, [2.6, 0.27, -0.13]),
            (1, [-0.5, 0.9, 0.3]),
            (6, [1.5, 1.2, 0.8]),
            (1, [1.2, -0.8, 0.6]),
            (14, [2.9, 1.9, 0.4]),
        ];
        let site = |(z, pos)| Site {
            row: row_of(z),
            pos,
        };
        atoms.map(site).into()
    }

    /// The model as a sum over its terms, each from the closed formula of its
    /// derivative.
    fn term_by_term(sites: &[Site], model: &Model) -> ndarray::Array2<f64> {
        let n = sites.len();
        let mut h = ndarray::Array2::zeros((3 * n, 3 * n));
        let mut add = |k: f64, rows: &[(usize, [f64; 3])]| {
            for (s, a) in rows {
                for (t, b) in rows {
                    for x in 0..3 {
                        for y in 0..3 {
                            h[(3 * s + x, 3 * t + y)] += k * a[x] * b[y];
                        }
                    }
                }
            }
        };
        let at = |s: usize| sites[s].pos;
        let leg = |from: usize, to: usize| sub3(at(to), at(from));
        let rho = |s: usize, t: usize| {
            let rho = weight(sites[s].row, sites[t].row, norm(leg(s, t)));
            if s != t && rho >= RHO_MIN { rho } else { 0.0 }
        };
        let sine = |a: usize, v: usize, b: usize| {
            norm(cross(leg(v, a), leg(v, b))) / (norm(leg(v, a)) * norm(leg(v, b)))
        };
        let least = 10.0_f64.to_radians().sin();
        let full = 20.0_f64.to_radians().sin();
        for s in 0..n {
            for t in s + 1..n {
                let e = scale3(leg(s, t), 1.0 / norm(leg(s, t)));
                let k = model.energy * K_STRETCH / BOHR2 * rho(s, t);
                add(k, &[(s, e), (t, scale3(e, -1.0))]);
            }
        }
        for v in 0..n {
            for a in 0..n {
                for b in a + 1..n {
                    let product = rho(a, v) * rho(v, b);
                    if !model.bends || product == 0.0 || product < model.chain {
                        continue;
                    }
                    let k = model.energy * K_BEND * product;
                    let (ga, gv, gb) = angle_grad(at(a), at(v), at(b), None).expect("angle");
                    add(k, &[(a, ga), (v, gv), (b, gb)]);
                    let straight = 1.0 - (sine(a, v, b) / least).powi(2);
                    if straight > 0.0 {
                        // Both ends move to the same side of the line, or to
                        // opposite ones when they lie on one side of the vertex.
                        let normal = cross(leg(v, a), leg(v, b));
                        let e = scale3(normal, 1.0 / norm(normal));
                        let side = -dot(leg(v, a), leg(v, b)).signum();
                        let ga = scale3(e, 1.0 / norm(leg(v, a)));
                        let gb = scale3(e, side / norm(leg(v, b)));
                        let gv = scale3(add3(ga, gb), -1.0);
                        add(k * straight * straight, &[(a, ga), (v, gv), (b, gb)]);
                    }
                }
            }
        }
        let fade = |a: usize, v: usize, b: usize| {
            let ramp = ((sine(a, v, b) - least) / (full - least)).clamp(0.0, 1.0);
            ramp * ramp * (3.0 - 2.0 * ramp)
        };
        // The product with the strongest end at the other centre `k` of a bond.
        let best = |i: usize, j: usize, k: usize| {
            let ends = (0..n).filter(|l| *l != j && *l != k);
            let strongest = ends.map(|l| rho(k, l)).fold(0.0, f64::max);
            rho(i, j) * rho(j, k) * strongest
        };
        for j in 0..n {
            for k in j + 1..n {
                for i in (0..n).filter(|i| *i != j && *i != k) {
                    for l in (0..n).filter(|l| ![i, j, k].contains(l)) {
                        let share = rho(i, j) * rho(j, k) * rho(k, l);
                        let share = share * fade(i, j, k) * fade(l, k, j);
                        let counts = best(i, j, k).min(best(l, k, j)) >= model.chain;
                        if model.torsions && counts && share > 0.0 {
                            let g = dihedral_grad(at(i), at(j), at(k), at(l), None);
                            let g = g.expect("torsion");
                            let rows = [(i, g[0]), (j, g[1]), (k, g[2]), (l, g[3])];
                            add(model.energy * K_TORSION * share, &rows);
                        }
                    }
                }
            }
        }
        h
    }

    #[test]
    fn the_assembly_is_the_sum_of_its_terms() {
        let sites = cluster();
        let open = Lattice::orthorhombic(None).expect("open");
        for (bends, torsions) in [(false, false), (true, false), (false, true), (true, true)] {
            for chain in [0.0, CHAIN_MIN, 0.05, 0.5] {
                let model = Model {
                    energy: HARTREE,
                    bond: RHO_MIN,
                    leg: RHO_MIN,
                    chain,
                    r_cut: None,
                    bends,
                    torsions,
                    c_stab: 0.0,
                };
                let expect = term_by_term(&sites, &model);
                for free in [sites.len(), 3] {
                    let (blocks, _) = assemble_model(&sites, free, &open, &model).expect("model");
                    let found = blocks.to_dense();
                    assert_eq!(found.dim(), (3 * free, 3 * free));
                    for ((r, c), value) in found.indexed_iter() {
                        let off = (value - expect[(r, c)]).abs();
                        assert!(off < 1e-11, "{bends} {torsions} {chain} {r} {c}: {off}");
                        assert_eq!(*value, found[(c, r)]);
                    }
                }
            }
        }
    }

    #[test]
    fn weak_chains_leave_no_blocks() {
        // The two hydrogen atoms are far from each other, and each is bonded to
        // one end of a long C-C pair.
        let atoms = [
            (1, [-0.9, 0.7, 0.0]),
            (6, [0.0, 0.0, 0.0]),
            (6, [2.6, 0.0, 0.0]),
            (1, [3.5, 0.7, 0.3]),
        ];
        let site = |(z, pos)| Site {
            row: row_of(z),
            pos,
        };
        let sites: Vec<Site> = atoms.map(site).into();
        let open = Lattice::orthorhombic(None).expect("open");
        let blocks_with = |chain: f64| {
            let mut model = LindhParams::default().model(0.0).expect("model");
            model.chain = chain;
            let (blocks, _) = assemble_model(&sites, 4, &open, &model).expect("model");
            blocks.stored_nonzeros() / 9
        };
        assert_eq!([0.0, 1.0].map(blocks_with), [16, 10]);
    }

    #[test]
    fn a_ghost_bond_touches_only_the_free_atom() {
        let pos = array![0.0, 0.0, 0.0];
        let z = [1];
        let ghosts = [Ghost {
            z: 1,
            position: [0.74, 0.0, 0.0],
        }];
        let p = Lindh::assemble(pos.view(), &z, &ghosts, &LindhParams::default()).unwrap();
        assert_eq!(p.dim(), 3);
        let (kr, c) = constants(1, 1, 0.74);
        let u = array![1.0, 0.0, 0.0];
        let form = u.dot(&p.apply(u.view()));
        assert!((form - (kr + c)).abs() < 1e-8, "anchor form {form}");
    }
}
