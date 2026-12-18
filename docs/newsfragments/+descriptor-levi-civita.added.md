`DescriptorManifold` now carries the Levi-Civita geometry of the rgdesc 0.2.0
pullback metric: an exact geodesic exponential map, a curvature-adaptive
geodesic retraction (`with_geodesic_retraction`), parallel transport, and the
Christoffel contraction, plus normal, sectional, Ricci and scalar curvature
reports. `with_unit_trace` selects the unit-trace OAS-shrunk metric, and
`with_frozen_atoms` / `with_frozen_coordinates` restrict it to the free
coordinates. The `descriptor` feature now requires rgdesc-core 0.2.0.
