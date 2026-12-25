A copied handle shares one owner, and the first finalizer frees that C session once.
An empty L-BFGS handle returns `RGMIN_INVALID_PARAMETER` from `push` and `count`.
`create` and `adopt` on one stale copy attach a new owner, and other copies stay dead.
