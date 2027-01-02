# Choose and install a preconditioner

## Choose and install a preconditioner

`select_precon(kind, z, has_force_field, family)` returns the metric. `z` is one atomic number per free atom. `family` is `QuasiNewton`, `Cg`, or `Fire`. FIRE returns the identity. Exp and Lindh remain available when the caller names them.

- Bulk or surface, at least 100 atoms, L-BFGS or CG: Exp. The 100-atom line is ASE's `PreconLBFGS` rule. The bench has no bulk below 100 atoms. The copper vacancy, 2047 atoms, is the bulk row (L-BFGS 16 calls with none, 11 with Exp). Below 100 atoms the same geometries stay at the identity.
- Molecule or cluster, a force field, and every element in the Lindh set: the bonded metric. Water with a field is that case. Pt7 with the geometric metric takes more calls than none, and lj38 with it ends at a different minimum, so a metal or a noble gas does not take the field.
- Molecule or cluster, every element in {H, B, C, N, O, F, Si, P, S, Cl}, at most `N_LINDH` atoms: Lindh. Water without a field is that case (L-BFGS, 5 calls, the same as the unpreconditioned run).
- Metal or noble-gas cluster of at least 100 atoms: Exp. The 100-atom line is ASE's `PreconLBFGS` rule. The bench does not contain Cu147. Below 100 atoms the cluster stays at the identity. Ar38 is that case: Lindh on lj38 stopped at −164.88 against −167.77. Pt7 is the metal cluster below 100 atoms.

Install the choice with one call. L-BFGS takes `(μ P)^{-1}` as `H_0`, and nonlinear CG takes `μ P` as the metric of its direction. FIRE 2.0 does so with `Solver::set_fire_metric_kick(true)` and leaves the metric unused without it.

``` rust
use rgmin::{ExpParams, ExpPcKind, Neighbours, PreconSpec, Solver};

let params = ExpParams::default()
    .with_pc(ExpPcKind::BlockIc0)
    .with_warm_start(true)
    .with_threads(4);

solver.set_precon(PreconSpec::Exp {
    positions: x.view(),
    neighbours: &neigh,
    params: &params,
})?;
```

`set_exp`, `set_lindh`, and `set_ff` are the same three arms. `Solver::set_threads` sets the number of threads of a session, the calling one included, for every preconditioner whose own `threads` field is `None` (`1` is serial, the default). A system below the sizes `N_PAR_*` stays on one thread, where more of them cost time. For band drivers such as NEB (Makri, Ortner, and Kermode 2019), `Exp::assemble_batch` and `Exp::solve_batch` share the threads among the images and return the results in slice order. `Exp::stored_nonzeros` and `Exp::csr_bytes` report the size of the matrix.

`clear_precon` drops the metric. `precon_scale` is the energy scale `μ` as the last step shows it, or `None` before a step has given it one. An L-BFGS session finds that scale without an extra force call. describes how.

From C, start `rgmin_precon_t` from `rgmin_precon_init`, set the fields to change, and call `rgmin_solver_set_precon`. `RGMIN_PRECON_AUTO` uses the rule above and the session's method. A nonzero bond or angle count is the force field, and it applies only for a covalent molecule or cluster. Every index is checked against `dim / 3` in that call. Neighbour and anchor indices are `size_t`. Bond and angle indices are `uint32_t`. Morse bonds and FF torsions are Rust-only. The torsions of the Lindh metric are on after `rgmin_precon_init`, and a zero in `dihedrals` leaves them out.

``` cpp
auto p = rgmin::Precon::lindh(numbers).cell(a, b, c);
solver.set_precon(p);
```

The neighbour list for Exp is the caller's. An entry with a distance is one image of a pair. A list without distances is measured at every assembly, each pair to its nearest image. Lindh and the bonded metric find their own pairs. The bench's `-ff` arm uses unit bond curvatures and an angle curvature of 0.1. That is a bonded geometric metric rather than the parameterised field of Makri, Ortner, and Kermode 2019.

### Periodic cells and frozen atoms

`ExpParams::with_cell`, `LindhParams::with_cell` and `FfParams::with_cell` take three lattice vectors in rows, in Å, at any angle. A row of zeros leaves its direction non-periodic: a slab has two vectors, a chain one. `with_lengths` is the short form for an orthorhombic box. `bonded_terms_in_cell` finds the bonds and angles of the bonded metric in the same cell.

In a small cell where a pair of atoms has multiple images below the cutoff, the list for Exp needs the distances of all of them. A full list such as ASE's `neighbor_list` supplies them. A half list listing each bond once has to order the two atoms of a pair consistently across all of its images, since that ordering distinguishes the two directions of a bond.

In C the vectors stand beside the record:

``` c
/* A slab: the third axis is open. */
const double lattice[9] = {5.1, 0, 0, 1.3, 4.2, 0, 0, 0, 0};
rgmin_precon_t p;
rgmin_precon_init(&p, RGMIN_PRECON_LINDH);
p.numbers = numbers;
p.natoms = natoms;
rgmin_solver_set_precon_lattice(solver, &p, lattice);
```

`rgmin::Precon::lattice(rows)` is the C++ form. Set the vectors or the box lengths, not both.

Frozen atoms take part in one of two ways. Coordinates marked by `Solver::set_frozen` stay in the vector, and the session leaves them out of the matrix of every metric. Atoms that are not in the vector are the ghosts of the Lindh metric: `Ghost` in Rust, `ghost_z` and `ghost_pos` in C, `Precon::ghosts` in C++. Their bonds, angles and torsions with the free atoms count. Both ways give the free block of the matrix of all atoms.

### The model Hessian as an array

`Lindh::hessian` and `Ff::hessian` return the matrix behind the metric, without `c_stab` and `μ`. It is a start matrix for a quasi-Newton method outside rgmin, or a cheap guess of the soft directions. The Lindh matrix is in eV/Å². It is symmetric to the last bit, and no eigenvalue is negative beyond rounding.

``` rust
use rgmin::{Lindh, LindhParams};

let hessian = Lindh::hessian(x.view(), &z, &ghosts, &LindhParams::default())?;
```

``` c
/* hessian holds n * n numbers, n = 3 * natoms. A null lattice is a molecule. */
if (rgmin_precon_hessian(&p, lattice, x, n, hessian) != RGMIN_SUCCESS)
    fprintf(stderr, "%s\n", rgmin_last_error());
```

``` cpp
auto p = rgmin::Precon::lindh(numbers);
std::vector<double> hessian = p.hessian(x);
```

``` python
from rgmin import lindh_hessian

hessian = lindh_hessian(atoms.positions, atoms.numbers, cell=atoms.cell, pbc=atoms.pbc)
```

### Descriptor pullback preconditioner (`descriptor` feature)

Enable the optional `descriptor` Cargo feature to install a Riemannian pullback preconditioner (`PreconSpec::Descriptor` / `Solver::set_descriptor`) built from any `rgdesc` structural descriptor (SOAP, ACE, Morse pair, or inverse distance). By default (`DescriptorParams::default()`, `damping = 0.0`), `DescriptorPrecon` applies parameter-free Oracle Approximating Shrinkage (OAS) on the horizontal subspace, embeds the rigid kernel at unit eigenvalue, and triggers rebuilds from the physical nearest-neighbor distance scale. Its first energy scale is a Rayleigh quotient along the descent direction, which costs one gradient. After that an L-BFGS session takes the scale from its last step, as for the other metrics.
