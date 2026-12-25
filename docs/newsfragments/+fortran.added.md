Fortran 2008 modules `rgmin` and `rgmin_ffi` bind the C ABI, and `rgmin_capnp`
binds `rgmin_control_from_capnp` for a library built with `capi` and `conf`.
Copies of one session handle share one owner, and the first finalizer frees it.
An empty L-BFGS handle returns `RGMIN_INVALID_PARAMETER` from `push` and
`count`.
`create` and `adopt` on one stale copy attach a new owner.
Other copies stay dead.
