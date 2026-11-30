`bfgs_hessian_update` returns `()` again, as in 0.9.0. 0.9.1 changed it
to return `bool`, which broke callers that use it as an expression of
type `()`, among them rgsaddle 0.7.0. The status is now
`bfgs_hessian_update_applied`.
