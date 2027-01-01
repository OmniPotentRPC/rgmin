`try_block_lobpcg` solves block LOBPCG with a fallible product.
`BlockResidualStop` selects the relative or the absolute residual.
`BlockResidualStop::Absolute` accepts a zero tolerance.
`BlockRitzProducts` reuses the mixed images or refreshes them.
`BlockLobpcgOptions` carries both choices and the direction.
A capped solve returns its conjugate direction.
A solve that meets the residual returns none.
Passing that direction into the next solve is optional.
The old direction can raise the next residual.
