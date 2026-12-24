    use rand::{Rng, SeedableRng, rngs::StdRng};

    /// Half of the spacing of doubles at 1.
    const U: f64 = 0.5 * f64::EPSILON;

    /// How a request measures lengths: atoms alike, masses as the metric, or
    /// coordinates scaled by the roots of the masses.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Metric {
        Plain,
        Mass,
        Chart,
    }

    const METRICS: [Metric; 3] = [Metric::Plain, Metric::Mass, Metric::Chart];

    static MASSES: [f64; 8] = [1.0, 12.0, 16.0, 1.0, 197.0, 14.0, 32.0, 6.9];

    /// Coordinates of `x` as the metric stores them, and the request for them.
    fn stored(x: &[f64], metric: Metric) -> Vec<f64> {
        x.iter()
            .enumerate()
            .map(|(i, c)| match metric {
                Metric::Chart => MASSES[i / 3].sqrt() * c,
                _ => *c,
            })
            .collect()
    }

    fn request<'a>(pos: &'a [f64], metric: Metric, frozen: Option<&'a [u8]>) -> RigidRequest<'a> {
        let mut req = RigidRequest::cartesian(pos, RigidMode::Auto);
        if metric != Metric::Plain {
            req.masses = Some(&MASSES[..pos.len() / 3]);
        }
        req.mass_metric = metric == Metric::Mass;
        req.mass_weighted_coords = metric == Metric::Chart;
        req.frozen = frozen;
        req
    }

    /// Change of the distance between atoms `i` and `j` alone. It is
    /// orthogonal to every translation and rotation of any geometry, so a
    /// projection that takes a part of it has removed a motion that is not
    /// rigid.
    fn pair_stretch(pos: &[f64], i: usize, j: usize, metric: Metric) -> Vec<f64> {
        let x = |k: usize, d: usize| match metric {
            Metric::Chart => pos[3 * k + d] / MASSES[k].sqrt(),
            _ => pos[3 * k + d],
        };
        let weight = |k: usize| match metric {
            Metric::Plain => 1.0,
            Metric::Mass => MASSES[k],
            Metric::Chart => MASSES[k].sqrt(),
        };
        let mut v = vec![0.0; pos.len()];
        for d in 0..3 {
            let gap = x(j, d) - x(i, d);
            v[3 * i + d] = -gap / weight(i);
            v[3 * j + d] = gap / weight(j);
        }
        v
    }

    /// Change of every distance between neighbours by its own length.
    fn stretches(pos: &[f64], metric: Metric) -> Vec<f64> {
        let mut v = vec![0.0; pos.len()];
        for j in 1..pos.len() / 3 {
            for (sum, c) in v.iter_mut().zip(pair_stretch(pos, j - 1, j, metric)) {
                *sum += c;
            }
        }
        v
    }

    fn projected(ws: &mut RigidWorkspace, v: &[f64], req: &RigidRequest<'_>) -> Vec<f64> {
        let mut out = v.to_vec();
        ws.project(&mut out, req).unwrap();
        out
    }

    /// Length of `a - b` as a share of the length of `b`.
    fn change(a: &[f64], b: &[f64]) -> f64 {
        let gap: Vec<f64> = a.iter().zip(b).map(|(p, q)| p - q).collect();
        nrm(&gap) / nrm(b)
    }

    /// Orthonormal axes drawn evenly over all orientations.
    fn orientation(rng: &mut StdRng) -> [[f64; 3]; 3] {
        let mut draw = || loop {
            let v = [0, 1, 2].map(|_| rng.random_range(-1.0..1.0_f64));
            let n = nrm(&v);
            if n > 0.1 && n < 1.0 {
                return v.map(|c| c / n);
            }
        };
        let z = draw();
        let y = loop {
            let v = draw();
            let along = v[0] * z[0] + v[1] * z[1] + v[2] * z[2];
            let rest = [0, 1, 2].map(|d| v[d] - along * z[d]);
            let n = nrm(&rest);
            if n > 0.1 {
                break rest.map(|c| c / n);
            }
        };
        let x = [
            y[1] * z[2] - y[2] * z[1],
            y[2] * z[0] - y[0] * z[2],
            y[0] * z[1] - y[1] * z[0],
        ];
        [x, y, z]
    }

    /// Atoms at `at` along the third of `axes`, atom 1 moved by `bend` along
    /// the second, all shifted by `offset` along a direction off the axes.
    fn chain(axes: &[[f64; 3]; 3], at: &[f64], bend: f64, offset: f64) -> Vec<f64> {
        let mut pos = Vec::with_capacity(3 * at.len());
        for (i, t) in at.iter().enumerate() {
            let b = if i == 1 { bend } else { 0.0 };
            for d in 0..3 {
                let base = offset * [0.6, -0.48, 0.64][d];
                pos.push(base + (t * axes[2][d] + b * axes[1][d]));
            }
        }
        pos
    }

    /// Three atoms along z, the middle one `b` off the line.
    fn bent(b: f64, shift: f64) -> [f64; 9] {
        [shift, 0.0, -1.0, shift, b, 0.0, shift, 0.0, 1.0]
    }

    #[test]
    fn the_axial_rotation_follows_the_bend_down_to_the_coordinates() {
        // The coordinates and the lever have the norm sqrt(2), so the motion
        // counts above 17 u of the lever. Its own norm is sqrt(2/3) b. What
        // the projection leaves of it is the rounding of the column.
        let floor = 17.0 * U * 2.0_f64.sqrt();
        let mut ws = RigidWorkspace::new();
        for b in [
            1.0, 1e-2, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-10, 1e-12, 1e-13, 1e-14,
        ] {
            let pos = bent(b, 0.0);
            let spin = rigid_motions(&pos)[5].clone();
            let left = nrm(&projected(&mut ws, &spin, &request(&pos, Metric::Plain, None)));
            assert_eq!(ws.rank(), 6, "b={b:e}");
            let bound = floor + 1e-13 * nrm(&spin);
            assert!(left <= bound, "b={b:e} left {left:e}, bound {bound:e}");
        }
        for b in [1e-15, 1e-16] {
            let pos = bent(b, 0.0);
            let spin = rigid_motions(&pos)[5].clone();
            let left = projected(&mut ws, &spin, &request(&pos, Metric::Plain, None));
            assert_eq!(ws.rank(), 5, "b={b:e}");
            assert!(change(&left, &spin) < 1e-12, "b={b:e}: {left:?}");
        }
        assert_eq!(rank_at(&bent(0.0, 0.0)), 5);
    }

    #[test]
    fn a_tilted_axis_follows_the_same_rule() {
        // Atoms on (1, 1, 1), the middle one moved along (1, -1, 0).
        let at = |b: f64| [-1.0, -1.0, -1.0, b, -b, 0.0, 1.0, 1.0, 1.0];
        for b in [1.0, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-13, 1e-14] {
            assert_eq!(rank_at(&at(b)), 6, "b={b:e}");
        }
        for b in [1e-15, 1e-16, 0.0] {
            assert_eq!(rank_at(&at(b)), 5, "b={b:e}");
        }
    }

    #[test]
    fn a_bend_far_from_the_origin_counts_above_the_spacing_there() {
        // At `shift` the coordinates carry the roundoff `u shift` per atom.
        // The motion of the bend `b` is sqrt(2/3) b, against sqrt(3) u shift.
        for shift in [1e3, 1e6, 1e9] {
            let pitch = 3.0_f64.sqrt() * U * shift / (2.0_f64 / 3.0).sqrt();
            assert_eq!(rank_at(&bent(1.0, shift)), 6, "shift {shift:e}");
            assert_eq!(rank_at(&bent(1.1 * pitch, shift)), 6, "shift {shift:e}");
            assert_eq!(rank_at(&bent(0.9 * pitch, shift)), 5, "shift {shift:e}");
            assert_eq!(rank_at(&bent(0.0, shift)), 5, "shift {shift:e}");
        }
    }

    #[test]
    fn a_line_in_any_direction_loses_none_of_its_stretches() {
        let mut rng = StdRng::seed_from_u64(20);
        let mut ws = RigidWorkspace::new();
        let sites = [-1.3, -0.7, 0.2, 0.9, 1.6, 2.2, 3.1, 4.4];
        for atoms in [2, 3, 8] {
            for metric in METRICS {
                for offset in [0.0, 1.0, 1e3, 1e8, 1e12] {
                    for _ in 0..1000 {
                        let axes = orientation(&mut rng);
                        let x = chain(&axes, &sites[..atoms], 0.0, offset);
                        let pos = stored(&x, metric);
                        let req = request(&pos, metric, None);
                        let v = stretches(&pos, metric);
                        let lost = change(&projected(&mut ws, &v, &req), &v);
                        let case = format!("{atoms} atoms, {metric:?}, {offset:e}, {:?}", axes[2]);
                        assert_eq!(ws.rank(), 5, "{case}");
                        assert!(lost < 1e-12, "{case}: lost {lost:e}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_nearly_linear_molecule_loses_its_rotations_and_nothing_else() {
        let mut rng = StdRng::seed_from_u64(21);
        let mut ws = RigidWorkspace::new();
        let at = [-1.0, 0.0, 1.0];
        for b in [
            1e-2, 1e-3, 1e-4, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13,
        ] {
            for _ in 0..200 {
                let axes = orientation(&mut rng);
                let pos = chain(&axes, &at, b, 0.0);
                let req = request(&pos, Metric::Plain, None);
                for (k, motion) in rigid_motions(&pos).iter().enumerate() {
                    let left = nrm(&projected(&mut ws, motion, &req));
                    assert_eq!(ws.rank(), 6, "b={b:e} {axes:?}");
                    assert!(left < 1e-13, "b={b:e} {axes:?}: motion {k} left {left:e}");
                }
                let mut spin = vec![0.0; 9];
                for (d, motion) in rigid_motions(&pos)[3..].iter().enumerate() {
                    for (s, m) in spin.iter_mut().zip(motion) {
                        *s += axes[2][d] * m;
                    }
                }
                let own = nrm(&spin);
                // The column has 17 u of the lever as roundoff and the sum
                // above 5 u. They turn the motion by this angle at most.
                let turn = 22.0 * U * 2.0_f64.sqrt() / own;
                let left = nrm(&projected(&mut ws, &spin, &req)) / own;
                assert!(left < turn + 1e-13, "b={b:e} {axes:?}: axial {left:e}");
                let mut bend = vec![0.0; 9];
                for d in 0..3 {
                    bend[d] = -0.5 * axes[1][d];
                    bend[3 + d] = axes[1][d];
                    bend[6 + d] = -0.5 * axes[1][d];
                }
                let lost = change(&projected(&mut ws, &bend, &req), &bend);
                assert!(lost < turn + 1e-13, "b={b:e} {axes:?}: bend {lost:e}");
                for (i, j) in [(0, 1), (1, 2), (0, 2)] {
                    let v = pair_stretch(&pos, i, j, Metric::Plain);
                    let lost = change(&projected(&mut ws, &v, &req), &v);
                    assert!(lost < 1e-12, "b={b:e} {axes:?}: bond {i} {j} {lost:e}");
                }
            }
        }
    }

    #[test]
    fn pinned_atoms_on_a_line_leave_the_motions_that_exist() {
        let mut rng = StdRng::seed_from_u64(22);
        let mut ws = RigidWorkspace::new();
        let sites = [-1.3, -0.7, 0.2, 0.9, 1.6, 2.2, 3.1, 4.4];
        for atoms in [2, 3, 8] {
            for metric in METRICS {
                for offset in [0.0, 1.0, 1e3] {
                    for _ in 0..300 {
                        let axes = orientation(&mut rng);
                        let x = chain(&axes, &sites[..atoms], 0.0, offset);
                        let pos = stored(&x, metric);
                        let case = format!("{atoms} atoms, {metric:?}, {offset:e}, {:?}", axes[2]);
                        for pins in [1, 2] {
                            if pins == atoms {
                                continue;
                            }
                            let mut frozen = vec![0u8; 3 * atoms];
                            frozen[..3 * pins].fill(1);
                            let req = request(&pos, metric, Some(&frozen));
                            let last = atoms - 1;
                            let mut v = pair_stretch(&pos, 0, last, metric);
                            v[..3].fill(0.0);
                            let lost = change(&projected(&mut ws, &v, &req), &v);
                            let rank = if pins == 1 { 2 } else { 0 };
                            assert_eq!(ws.rank(), rank, "{case}, {pins} pinned");
                            assert!(lost < 1e-12, "{case}, {pins} pinned: lost {lost:e}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn pinned_atoms_keep_the_rotations_about_them_and_no_other() {
        let mut rng = StdRng::seed_from_u64(26);
        let mut ws = RigidWorkspace::new();
        for atoms in [3, 4, 8] {
            for _ in 0..1000 {
                let pos: Vec<f64> = (0..3 * atoms)
                    .map(|_| rng.random_range(-1.0..1.0))
                    .collect();
                let x = |i: usize| [pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]];
                let gap = |i: usize| [0, 1, 2].map(|d| x(i)[d] - x(0)[d]);
                // Pins that nearly coincide, and atoms nearly on a line, fix
                // the rotation by a small lever only.
                let (p, q) = (gap(1), gap(2));
                let normal = [
                    p[1] * q[2] - p[2] * q[1],
                    p[2] * q[0] - p[0] * q[2],
                    p[0] * q[1] - p[1] * q[0],
                ];
                if nrm(&normal) < 0.1 || nrm(&p) < 0.5 {
                    continue;
                }
                for pins in [1, 2] {
                    let mut frozen = vec![0u8; 3 * atoms];
                    frozen[..3 * pins].fill(1);
                    let req = request(&pos, Metric::Plain, Some(&frozen));
                    let axes = if pins == 1 {
                        vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
                    } else {
                        vec![p]
                    };
                    for w in axes {
                        let mut motion = vec![0.0; 3 * atoms];
                        for i in pins..atoms {
                            let r = gap(i);
                            motion[3 * i] = w[1] * r[2] - w[2] * r[1];
                            motion[3 * i + 1] = w[2] * r[0] - w[0] * r[2];
                            motion[3 * i + 2] = w[0] * r[1] - w[1] * r[0];
                        }
                        let left = nrm(&projected(&mut ws, &motion, &req)) / nrm(&motion);
                        let rank = if pins == 1 { 3 } else { 1 };
                        assert_eq!(ws.rank(), rank, "{pins} pinned, {pos:?}");
                        assert!(left < 1e-12, "{pins} pinned, {pos:?}: left {left:e}");
                    }
                    let mut v = pair_stretch(&pos, 0, 2, Metric::Plain);
                    v[..3].fill(0.0);
                    let lost = change(&projected(&mut ws, &v, &req), &v);
                    assert!(lost < 1e-12, "{pins} pinned, {pos:?}: lost {lost:e}");
                }
            }
        }
    }

    #[test]
    fn a_free_atom_near_the_line_of_two_pins_turns_about_it() {
        let mut rng = StdRng::seed_from_u64(23);
        let mut ws = RigidWorkspace::new();
        let mut frozen = [1u8; 9];
        frozen[3..6].fill(0);
        for b in [0.5, 1e-3, 1e-5, 1e-6, 1e-7, 1e-9, 1e-11, 1e-12] {
            for _ in 0..200 {
                let axes = orientation(&mut rng);
                let pos = chain(&axes, &[-1.0, 0.1, 1.0], b, 0.0);
                let req = request(&pos, Metric::Plain, Some(&frozen));
                let mut around = [0.0; 9];
                around[3..6].copy_from_slice(&axes[0]);
                let left = nrm(&projected(&mut ws, &around, &req));
                assert_eq!(ws.rank(), 1, "b={b:e} {axes:?}");
                // The stored coordinates and the columns fix the plane of
                // the three atoms to their roundoff over the bend.
                let turn = 100.0 * U / b + 1e-12;
                assert!(left < turn, "b={b:e} {axes:?}: left {left:e}");
                for kept in [axes[1], axes[2]] {
                    let mut v = [0.0; 9];
                    v[3..6].copy_from_slice(&kept);
                    let lost = change(&projected(&mut ws, &v, &req), &v);
                    assert!(lost < turn, "b={b:e} {axes:?}: lost {lost:e}");
                }
            }
        }
    }

    #[test]
    fn a_molecule_along_an_allowed_axis_has_no_rotation_about_it() {
        let rank = |pos: &[f64], broken: [bool; 3]| {
            let mut req = RigidRequest::cartesian(pos, RigidMode::Auto);
            req.broken_rotation = broken;
            let mut ws = RigidWorkspace::new();
            ws.project(&mut vec![0.0; pos.len()], &req).unwrap();
            ws.rank()
        };
        let only_z = [true, true, false];
        let not_x = [true, false, false];
        assert_eq!(rank(&bent(0.0, 0.3), only_z), 3);
        assert_eq!(rank(&bent(1e-9, 0.3), only_z), 4);
        assert_eq!(rank(&CLUSTER, only_z), 4);
        assert_eq!(rank(&CLUSTER, not_x), 5);
        // Along x both rotations move the atoms. In the plane of y and z one
        // combination of the two is about the molecule itself.
        assert_eq!(rank(&[-1.0, 0.0, 0.0, 0.1, 0.0, 0.0, 1.0, 0.0, 0.0], not_x), 5);
        let mut rng = StdRng::seed_from_u64(24);
        for _ in 0..1000 {
            let angle: f64 = rng.random_range(0.0..std::f64::consts::TAU);
            let (s, c) = angle.sin_cos();
            let axes = [[1.0, 0.0, 0.0], [0.0, -s, c], [0.0, c, s]];
            let at = [-1.0, 0.1, 1.0];
            assert_eq!(rank(&chain(&axes, &at, 0.0, 0.0), not_x), 4, "{axes:?}");
            assert_eq!(rank(&chain(&axes, &at, 1e-9, 0.0), not_x), 5, "{axes:?}");
            // Lifted out of the plane by 1e-9, the line no longer is the
            // axis of a rotation the request keeps.
            let lifted = [axes[0], axes[1], [1e-9, c, s]];
            assert_eq!(rank(&chain(&lifted, &at, 0.0, 0.0), not_x), 5, "{axes:?}");
        }
    }

    #[test]
    fn a_named_axis_adds_the_rotation_a_periodic_cell_dropped() {
        let wire = [1.0, 1.0, 1.0];
        let rank = |pos: &[f64], axis: [f64; 3]| {
            let mut req = RigidRequest::cartesian(pos, RigidMode::Auto);
            req.pbc = [true, true, true];
            let mut ws = RigidWorkspace::new();
            ws.set_kept_rotation(Some(axis));
            ws.project(&mut vec![0.0; pos.len()], &req).unwrap();
            ws.rank()
        };
        assert_eq!(rank(&CLUSTER, [0.0; 3]), 3, "a zero axis names nothing");
        assert_eq!(rank(&CLUSTER, [f64::NAN, 0.0, 1.0]), 3);
        for length in [1e-200, 1.0, 1e200] {
            assert_eq!(rank(&CLUSTER, wire.map(|c| c * length)), 4, "{length:e}");
        }
        let straight = |b: f64| [-1.0, -1.0, -1.0, b, -b, 0.0, 1.0, 1.0, 1.0];
        assert_eq!(rank(&straight(0.0), wire), 3, "a straight wire");
        assert_eq!(rank(&straight(1e-9), wire), 4, "a wire with a kink");

        // The span of the three coordinate rotations holds every axis.
        let req = RigidRequest::cartesian(&CLUSTER, RigidMode::Auto);
        let mut plain = RigidWorkspace::new();
        plain.project(&mut [0.0; 12], &req).unwrap();
        let mut named = RigidWorkspace::new();
        named.set_kept_rotation(Some(wire));
        named.project(&mut [0.0; 12], &req).unwrap();
        assert_eq!(plain.rank(), 6);
        assert_eq!(plain.basis(), named.basis());
    }

    #[test]
    fn a_tilted_line_has_five_rigid_motions_at_every_scale() {
        let mut rng = StdRng::seed_from_u64(25);
        let mut ws = RigidWorkspace::new();
        for s in SCALES {
            for _ in 0..200 {
                let axes = orientation(&mut rng);
                let pos = scaled(&chain(&axes, &[-1.0, 0.3, 1.1], 0.0, 1.0), s);
                let v = scaled(&pair_stretch(&pos, 0, 1, Metric::Plain), 1.0 / s);
                let req = request(&pos, Metric::Plain, None);
                let lost = change(&projected(&mut ws, &v, &req), &v);
                assert_eq!(ws.rank(), 5, "scale {s:e} {axes:?}");
                assert!(lost < 1e-12, "scale {s:e} {axes:?}: lost {lost:e}");
            }
        }
    }

    #[test]
    fn a_short_line_at_the_top_of_the_range_has_two_rotations() {
        // Steps of four spacings on the space diagonal: the norm of these
        // coordinates is no finite number, the line is exact.
        let base = 1.0e308_f64;
        let mut pos = [0.0; 9];
        for (i, c) in pos.iter_mut().enumerate() {
            *c = f64::from_bits(base.to_bits() + 4 * (i as u64 / 3));
        }
        assert_eq!(rank_at(&pos), 5);
    }

    #[test]
    fn atoms_closer_than_the_spacing_of_their_coordinates_do_not_turn() {
        let mut pos = [0.5; 6];
        pos[5] = f64::from_bits(0.5_f64.to_bits() + 1);
        assert_eq!(rank_at(&pos), 3);
        pos[5] = f64::from_bits(0.5_f64.to_bits() + 64);
        assert_eq!(rank_at(&pos), 5);
    }

    /// One pinned atom of a large cluster has a small share of every column,
    /// so the block it leaves is small as well.
    #[test]
    fn the_block_of_pinned_coordinates_is_diagonal_at_any_scale() {
        let bound = rgsafemath_core::gamma(192);
        for scale in [1e-20, 1.0, 1e10] {
            for n in 2..=6 {
                let mut a = [[0.0; 6]; 6];
                for row in 0..n {
                    for col in 0..n {
                        a[row][col] = scale / (row + col + 1) as f64;
                    }
                }
                let (values, vectors) = jacobi6(a, n);
                for p in 0..n {
                    for q in 0..n {
                        let image: f64 = (0..n).map(|k| a[p][k] * vectors[k][q]).sum();
                        let off = image - values[q] * vectors[p][q];
                        assert!(off.abs() <= bound * scale, "{scale:e}, {n}: {off:e}");
                        let dot: f64 = (0..n).map(|k| vectors[k][p] * vectors[k][q]).sum();
                        let unit = if p == q { 1.0 } else { 0.0 };
                        assert!((dot - unit).abs() <= bound, "{scale:e}, {n}: {dot:e}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_coordinate_that_is_not_finite_reaches_the_whole_projection() {
        let mut ws = RigidWorkspace::new();
        for bad in [f64::NAN, f64::INFINITY] {
            let mut pos = CLUSTER;
            pos[7] = bad;
            for pins in 0..3 {
                let mut frozen = [0u8; 12];
                frozen[..3 * pins].fill(1);
                let req = request(&pos, Metric::Plain, Some(&frozen));
                let out = projected(&mut ws, &[1.0; 12], &req);
                assert!(out.iter().all(|x| x.is_nan()), "{bad}, {pins} pinned: {out:?}");
            }
        }
    }
