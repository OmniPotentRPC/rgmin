Fortran 2008 modules `rgmin` and `rgmin_ffi` bind the C ABI, and `rgmin_capnp` binds `rgmin_control_from_capnp` for a library built with `capi` and `conf`.
Copies of one session handle share one owner, and the first finalizer frees it.
An empty L-BFGS handle returns `RGMIN_INVALID_PARAMETER` from `push` and `count`.
`create` and `adopt` on one stale copy attach a new owner.
Other copies stay dead.
The modules follow C ABI minor 83 and layout revision 8.
`set_observer` installs a Fortran observer on `rgmin_control_t`.
`rgmin_solver_set_cell_block`, `rgmin_solver_set_fire_config` and `RGMIN_MDMIN` are bound.
