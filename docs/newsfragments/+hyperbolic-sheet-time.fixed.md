Below the cliff, the sheet map puts the point on the hypot graph.
The graph keeps the spatial tail and sets time to `hypot(1, ||s||)`.
Past the cliff, a point inside the sheet guard stays bit for bit
unchanged.
The guard keeps a strictly timelike point when `|q - 1| / time^2` is at
most `8 * n * eps`, including a one-ulp gap.
On the collapsed graph and outside that guard, time moves up one ulp
when its squares fit.
The same rule applies on one axis and on a shared norm.
A component whose own square overflows still uses the hypot graph when
that graph is strictly timelike.
The origin is returned when the rebuilt graph time's square overflows.
The origin is returned when a collapsed vector's component squares do
not fit.
A finite step whose exponential image is not finite returns the origin.
The sheet map returns the origin for an infinite spatial coordinate and
no NaN.
An infinite spatial step from the origin returns the origin when the
image time is not finite.
Every other same-length infinite tangent stays NaN.
An infinite base coordinate with an infinite tangent returns NaN.
An equal pair on the cone is lifted onto the sheet.
A point whose squares fit keeps its spatial tail unless the spatial
norm's next square overflows, and then the tail moves down by the
smallest scale step that lowers the norm.
A zero step on `[1e10, 1.3407807929942596e154]` returns
`[1.3407807929942596e154, 1.3407807929942594e154]`.
One downward ulp of scale can leave a seven-component norm unchanged.
The smallest later step that lowers the norm passes the guard.
A spacelike input is lifted onto the sheet.
A lower-sheet input below the cliff is time-reflected.
Past the cliff, a finite negative time whose square fits moves to
`next_up` of the spatial norm when that candidate passes the guard.
At s = 2^26 on a length-2 axis, every such time lands on
`[next_up(s), s]`.
Positive gaps of 1 through 8 ulps on that axis are kept unchanged.
`retract([67108864.0000000447034836, 67108864], 0)` returns its input.
On that axis, nudging of positive gaps starts at 9 ulps.
A positive gap of 9 ulps lands on `[next_up(s), s]`.
A length-3 tail with the same norm keeps 12 positive ulps and nudges
the 13th to `next_up` of the norm.
The tangent length cancels the two largest squares, and the public norm
uses that length.
A NaN coordinate in a same-length base point or tangent stays NaN.
A length mismatch is checked first.
