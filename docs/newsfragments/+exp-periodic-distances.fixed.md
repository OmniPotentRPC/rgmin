The exponential metric measures a pair without a distance to its nearest image in the cell of `ExpParams::lengths`, `rgmin_exp_t` or `rgmin_precon_t`. It used to take the straight distance, so the bonds across a periodic boundary had almost no weight.

A list with distances may contain multiple images of a pair, as in a small cell. Their weights add up, and an image that is listed in both directions counts once. Only the first entry of a pair used to count. The distance of an atom from its own image now counts for `r_nn`, as it does in ASE.
