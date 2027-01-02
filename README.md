# rgmin

<p align="center">
  <img src="https://raw.githubusercontent.com/OmniPotentRPC/rgmin/main/branding/logo/rgmin-logo-light.svg" width="420" alt="rgmin">
</p>

rgmin finds a local minimum of a smooth function from its value and gradient.
Start with the [Rust quickstart](https://rgmin.rgoswami.me/tutorials/quickstart.html) or [minimize a quadratic in Python](https://rgmin.rgoswami.me/tutorials/python.html).
The [manual](https://rgmin.rgoswami.me/) also covers C, C++, Fortran, ASE and LAMMPS.

Use `Lbfgs::minimize` when a Rust closure can supply both the value and gradient.
Use a `Solver` when a host program such as eOn drives the loop and needs one step per call.
A step can stay on a manifold such as the unit sphere or a cluster with its rigid motions removed.
The solvers use the `DifferentiableObjective` interface from [eindir](https://github.com/HaoZeke/eindir).
For saddles, bands and intrinsic reaction coordinates, see [rgsaddle](https://github.com/OmniPotentRPC/rgsaddle).

## Minimize the Rosenbrock function in Rust

Use Rust 1.91.1 or newer to create a project and install the release from crates.io.

``` bash
cargo new rosenbrock
cd rosenbrock
cargo add rgmin@=2.6.1 ndarray@0.17 eindir-core@0.8.1
```

Save this program as `src/main.rs` and run `cargo run`.

``` rust
use ndarray::array;
use rgmin::Lbfgs;

fn main() {
    let mut opt = Lbfgs::default();
    let (f, x, _) = opt.minimize(array![-1.2, 1.0].view(), 200, |x| {
        let a = 1.0 - x[0];
        let b = x[1] - x[0] * x[0];
        Some((a * a + 100.0 * b * b, array![-2.0 * a - 400.0 * x[0] * b, 200.0 * b]))
    });
    println!("{x:?} f={f}");
}
```

The starting value is 24.2. Look for a point near `[1, 1]` and a value close to zero.
For bounds, see [box-constrained L-BFGS](https://rgmin.rgoswami.me/howto/lbfgs-box.html). For changing linear constraints, see [SQNM on moving planes](https://rgmin.rgoswami.me/howto/sqnm.html).

## Choose a step

The default L-BFGS step limits the longest atomic move to 0.2.
It probes curvature on the first step and clears the stored pairs when a proposal exceeds the cap.
`LbfgsStep::Scaled` shortens the step and keeps the pairs.
`LbfgsStep::Wolfe` uses a strong Wolfe line search.
The `WarmLbfgs` adapter in [anneal](https://github.com/HaoZeke/anneal) reuses the same solver during basin hopping.

With the `highs` feature, a quadratic program projects the two-loop direction onto a box, a trust region or equality constraints.
It uses the identity Hessian and an interior point method with crossover off.
The C ABI selects IPX or HiPO through `rgmin_highs_solver_t`.
For embedded constraints, install a manifold with `set_manifold`.
The [manifold guide](https://rgmin.rgoswami.me/howto/manifolds.html) lists the sphere, SO(3), SE(3), Stiefel and positive definite matrix options.

## Solver reference

- The [solver reference](https://rgmin.rgoswami.me/reference/api.html) covers steepest descent, nonlinear and Riemannian conjugate gradients, BFGS, L-BFGS, SR1, SR2, Newton, RFO, Adam, PSO, FIRE, quick-min, MDMin, Barzilai-Borwein, ODE12r, DIIS, Powell dogleg and Steihaug-Toint Newton-CG.
  Newton, RFO and the dogleg can take a Hessian from the host.
- Conjugacy choices include Fletcher-Reeves, Polak-Ribiere, Polak-Ribiere-plus, Hestenes-Stiefel, Dai-Yuan, conjugate descent, Hager-Zhang, Liu-Storey and FR-PR.
  `Conjugacy::Hybrid` takes the maximum or minimum of two choices.
- Line searches include Brent, Armijo backtracking, Goldstein and strong Wolfe with zoom.
  `LineSearch::search_from` starts from the stored value and gradient and bounds trials by the displacement cap.
- `Solver::set_fire_variant(FireVariant::Guenole2020)` selects FIRE 2.0.
  For quick-min use `QuickMinOptions::eon()` or `QuickMinOptions::per_atom()` with `Solver::set_quickmin_options`.
- `Solver::set_precon` installs the exponential, Lindh or bonded metric.
  L-BFGS takes its inverse as the initial inverse Hessian, and nonlinear CG takes it as the metric of its direction.
  `select_precon` considers the system size, the elements in the Lindh tables and the availability of a force field.
  `Solver::set_exp` implements the exponential preconditioner of Packwood et al., J. Chem. Phys. 144, 164109 (2016).
- `Lindh::hessian` is the model Hessian of Lindh et al., Chem. Phys. Lett. 241, 423 (1995), for a molecule or a periodic cell, with atoms free or fixed.
  C has it as `rgmin_precon_hessian`, C++ as `rgmin::Precon::hessian` and Python as `rgmin.lindh_hessian`.

## Use C or C++

The [installation guide](https://rgmin.rgoswami.me/howto/install.html) covers cargo-c and Meson.
With cargo-c, `cargo cinstall --prefix=/usr/local --features capi` installs `include/rgmin.h`, the C++ wrappers and `dlpack/dlpack.h`.
Use `pkg-config` with the name `rgmin`. Check `RGMIN_H_MAJOR`, `RGMIN_H_MINOR` and `RGMIN_H_PATCH` for the header version.

The C ABI exposes `rgmin_solver_t` and `rgmin_minimize`.
The C++ RAII wrapper lives in `include/rgmin/optimize.hpp` in the `rgmin` namespace.
Older hosts can include `xts.h` and `xts/optimize.hpp`.
CPU f64 vectors cross the ABI as DLPack `DLManagedTensorVersioned` tensors from [dlpk](https://crates.io/crates/dlpk).
A non-CPU tensor returns `RGMIN_UNSUPPORTED_DEVICE`.

The caller of `rgmin_minimize_eindir` supplies the `eindir_abi_stamp_t` and keeps ownership of the `eindir_objective_t`.
Use `rgmin_minimize_eindir_opts` for `error_on_unmet` and `backward_polish`.
`rgmin_linesearch` takes the value and gradient (ABI minor 37).
`rgmin_lbfgs_direction` accepts an initial inverse Hessian (38).
`rgmin_lowest_eigenpairs` computes the lowest eigenpairs by block LOBPCG (39).

The `periodic-product` feature builds GMP, MPFR and MPC from source through `rug` and `gmp-mpfr-sys` (LGPL-3.0 or later).
Install `m4`, `make`, `diffutils` and a C compiler.
Build with `--features periodic-product`. The `capi` feature excludes this module, including under `--all-features`.

## Fortran

The Fortran 2008 modules `rgmin` and `rgmin_ffi` bind the C ABI.
`rgmin_capnp` binds `rgmin_control_from_capnp`.
Cargo builds the C ABI library with `--features capi`.
Meson then builds the Fortran modules with `-Dfortran=enabled -Drgmin_features=capi`.
The [Fortran guide on the develop branch](https://github.com/OmniPotentRPC/rgmin/blob/develop/docs/orgmode/howto/fortran.org) covers the build, the handles and the callbacks.

## Python and ASE

Install the nanobind package from PyPI. Choose the second command for the ASE optimizer.

``` bash
python -m pip install rgmin
python -m pip install "rgmin[ase]"
```

The wheel contains `rgmin._core` and `rgmin.ase.Optimizer`.
The [installation guide](https://rgmin.rgoswami.me/howto/install.html) lists supported interpreters and platforms.
A source build requires Rust, CMake 3.15 or newer and a C++17 compiler.
The [ASE drop-in](https://rgmin.rgoswami.me/howto/ase-migration.html) in `python/` builds separately with maturin.
It provides `rgmin.optimize` with `BFGS`, `LBFGS`, `FIRE` and `lowest_eigenpairs`.

## LAMMPS

The plugin in `lammps/` runs L-BFGS, FIRE, FIRE 2.0, steepest descent and Barzilai-Borwein through the C ABI.
It requires LAMMPS 22Jul2025 or later and runs under MPI.
After `plugin load rgminplugin.so`, change `min_style cg` to `min_style rgmin`.
See the [migration guide](https://rgmin.rgoswami.me/howto/lammps-migration.html) for the build and stopping rules and the [benchmark results](https://github.com/OmniPotentRPC/rgmin/blob/main/benches/lammps_minstyle/results.md) for the comparison.

## Verify and contribute

- `bench/atomistic` counts force calls on rgpot potentials. The `gate` Pixi task uses `bench/gate` to compare runs at the same stationary point with censoring.
- `validation/` checks the algebra of interpolation, the two-loop map and FIRE 2.0 with SymPy.
  The [formal verification index](https://rgmin.rgoswami.me/reference/proofs.html) links to the formal statements in [proofs/lean](https://github.com/OmniPotentRPC/rgmin/tree/main/proofs/lean).
- Edit `README.org` and the chapters in `docs/orgmode/`. Run `pixi run -e docs docs-readme` to regenerate `README.md` and `pixi run -e docs docbld` to build the manual.
  `docs/source/references.bib` supplies the [bibliography](https://rgmin.rgoswami.me/reference/bibliography.html).
- For the C reference, run `scripts/get_doxyyoda.sh` and then `doxygen docs/source/Doxyfile_doxyyoda.cfg`.
  See [doxyYoda](https://github.com/HaoZeke/doxyYoda) for the theme and [branding](https://github.com/OmniPotentRPC/rgmin/blob/main/branding/logo/README.md) for the mark.

## Citation and license

Use [CITATION.cff](https://github.com/OmniPotentRPC/rgmin/blob/main/CITATION.cff) and include the version or commit you ran.
The [citation guide](https://rgmin.rgoswami.me/howto/cite.html) includes a BibTeX entry.
Releases carry `vX.Y.Z` tags on `main`. The C++ xtensor implementation is archived at `0.0.1`.
The Rust library uses the MIT license.
