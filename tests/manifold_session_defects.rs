//! Projector of [`rgmin::manifold::MwRigid`] for unequal masses.

use ndarray::Array1;
use rgmin::manifold::{Manifold, MwRigid, RigidQuotient};

/// SplitMix64 on [-1, 1).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(u, v)| u * v).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

fn scale(v: &[f64]) -> f64 {
    norm(v).max(1.0)
}

/// Cartesian `x` from `q_i = sqrt(m_i) x_i`, then the q-chart null vectors.
fn chart_nulls(q: &[f64], masses: &[f64], periodic: bool) -> Vec<Vec<f64>> {
    let n = masses.len();
    let mut x = vec![0.0; q.len()];
    for i in 0..n {
        let s = masses[i].sqrt();
        for d in 0..3 {
            x[3 * i + d] = if s > 0.0 { q[3 * i + d] / s } else { 0.0 };
        }
    }
    let mut total = 0.0;
    let mut com = [0.0; 3];
    for i in 0..n {
        total += masses[i];
        for d in 0..3 {
            com[d] += masses[i] * x[3 * i + d];
        }
    }
    for c in &mut com {
        *c /= total;
    }
    let mut modes = Vec::new();
    for axis in 0..3 {
        let mut t = vec![0.0; 3 * n];
        for i in 0..n {
            t[3 * i + axis] = masses[i].sqrt();
        }
        modes.push(t);
    }
    if periodic {
        return modes;
    }
    for axis in 0..3 {
        let mut w = [0.0; 3];
        w[axis] = 1.0;
        let mut r = vec![0.0; 3 * n];
        for i in 0..n {
            let rx = x[3 * i] - com[0];
            let ry = x[3 * i + 1] - com[1];
            let rz = x[3 * i + 2] - com[2];
            let cx = w[1] * rz - w[2] * ry;
            let cy = w[2] * rx - w[0] * rz;
            let cz = w[0] * ry - w[1] * rx;
            let s = masses[i].sqrt();
            r[3 * i] = s * cx;
            r[3 * i + 1] = s * cy;
            r[3 * i + 2] = s * cz;
        }
        modes.push(r);
    }
    modes
}

fn q_from_cartesian(x: &[f64], masses: &[f64]) -> Vec<f64> {
    let mut q = vec![0.0; x.len()];
    for i in 0..masses.len() {
        let s = masses[i].sqrt();
        for d in 0..3 {
            q[3 * i + d] = s * x[3 * i + d];
        }
    }
    q
}

fn cluster(seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut rng = Rng(seed);
    let n = 5;
    let base = [
        [0.0, 0.0, 0.0],
        [1.2, 0.1, 0.0],
        [0.2, 1.3, 0.15],
        [0.1, 0.25, 1.4],
        [0.8, 0.7, 0.6],
    ];
    let mut masses = vec![0.0; n];
    let mut cart = vec![0.0; 3 * n];
    for i in 0..n {
        masses[i] = 0.3 + (rng.next() + 1.0) * 1.7;
        for d in 0..3 {
            cart[3 * i + d] = base[i][d] + 0.05 * rng.next();
        }
    }
    (q_from_cartesian(&cart, &masses), masses)
}

fn linear_molecule(seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut rng = Rng(seed);
    let z = [0.4, 1.1, 1.9, 3.2];
    let masses: Vec<f64> = z.iter().map(|_| 0.4 + (rng.next() + 1.0)).collect();
    let mut cart = vec![0.0; 3 * z.len()];
    for (i, &zi) in z.iter().enumerate() {
        cart[3 * i + 2] = zi;
    }
    (q_from_cartesian(&cart, &masses), masses)
}

fn random_vec(seed: u64, n: usize) -> Vec<f64> {
    let mut rng = Rng(seed);
    (0..n).map(|_| rng.next()).collect()
}

fn assert_chart(q: &[f64], masses: &[f64], periodic: bool, expect_modes: usize) {
    let geometry = if periodic {
        MwRigid::periodic(masses)
    } else {
        MwRigid::with_masses(masses)
    };
    let point = Array1::from_vec(q.to_vec());
    let modes = chart_nulls(q, masses, periodic);
    let mut kept = 0;
    for mode in &modes {
        let length = norm(mode);
        if length <= 1e-12 {
            continue;
        }
        kept += 1;
        let projected = geometry.project(&point, &Array1::from_vec(mode.clone()));
        let left = norm(projected.as_slice().unwrap());
        assert!(
            left <= 1e-8 * scale(mode),
            "a chart null of length {length} survives with length {left}"
        );
    }
    assert_eq!(kept, expect_modes, "independent chart nulls");

    let u = random_vec(19, q.len());
    let v = random_vec(23, q.len());
    let pu = geometry.project(&point, &Array1::from_vec(u.clone()));
    let pv = geometry.project(&point, &Array1::from_vec(v.clone()));
    let ppu = geometry.project(&point, &pu);
    let idem = norm(
        &ppu.iter()
            .zip(pu.iter())
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>(),
    );
    assert!(
        idem <= 1e-8 * scale(pu.as_slice().unwrap()),
        "idempotence {idem}"
    );
    let sym = (dot(pu.as_slice().unwrap(), &v) - dot(&u, pv.as_slice().unwrap())).abs();
    assert!(
        sym <= 1e-8 * scale(&u) * scale(&v),
        "symmetry residual {sym}"
    );
    for mode in &modes {
        if norm(mode) <= 1e-12 {
            continue;
        }
        let gap = dot(pu.as_slice().unwrap(), mode).abs();
        assert!(
            gap <= 1e-8 * scale(pu.as_slice().unwrap()) * scale(mode),
            "projected vector meets a chart null by {gap}"
        );
    }

    let grad = invariant_q_gradient(q, masses);
    let projected = geometry.project(&point, &Array1::from_vec(grad.clone()));
    let change = norm(
        &projected
            .iter()
            .zip(grad.iter())
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>(),
    );
    assert!(
        change <= 1e-8 * scale(&grad),
        "an invariant gradient changed by {change}"
    );
}

/// Euclidean gradient in `q` of the sum of squared Cartesian distances.
fn invariant_q_gradient(q: &[f64], masses: &[f64]) -> Vec<f64> {
    let n = masses.len();
    let mut x = vec![0.0; q.len()];
    for i in 0..n {
        let s = masses[i].sqrt();
        for d in 0..3 {
            x[3 * i + d] = q[3 * i + d] / s;
        }
    }
    let mut gx = vec![0.0; q.len()];
    for i in 0..n {
        for j in (i + 1)..n {
            for d in 0..3 {
                let rij = x[3 * i + d] - x[3 * j + d];
                gx[3 * i + d] += 2.0 * rij;
                gx[3 * j + d] -= 2.0 * rij;
            }
        }
    }
    let mut gq = vec![0.0; q.len()];
    for i in 0..n {
        let s = masses[i].sqrt();
        for d in 0..3 {
            gq[3 * i + d] = gx[3 * i + d] / s;
        }
    }
    gq
}

#[test]
fn unit_mass_matches_the_rigid_quotient() {
    let x = Array1::from(vec![
        0.0, 0.0, 0.0, 1.1, 0.2, 0.0, 0.1, 1.3, 0.4, 0.2, 0.2, 1.5,
    ]);
    let v = Array1::from(vec![
        0.2, -0.1, 0.3, 0.0, 0.4, -0.2, -0.3, 0.1, 0.2, 0.1, -0.4, 0.0,
    ]);
    let left = MwRigid::new().project(&x, &v);
    let right = RigidQuotient.project(&x, &v);
    for (a, b) in left.iter().zip(right.iter()) {
        assert!((a - b).abs() <= 1e-12);
    }
}

#[test]
fn a_short_mass_table_does_not_project_as_unit_mass() {
    let x = Array1::from(vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    let v = Array1::from(vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    let short = MwRigid::with_masses(&[12.0, 1.0]);
    let projected = short.project(&x, &v);
    for (a, b) in projected.iter().zip(v.iter()) {
        assert_eq!(*a, *b, "a short table still projected the vector");
    }
    assert_eq!(short.required_dim(9), Err(9));
    assert_eq!(short.required_dim(6), Ok(()));
    assert_eq!(MwRigid::new().required_dim(9), Ok(()));
}

#[test]
fn unequal_masses_use_the_chart_nullspace() {
    for seed in [1_u64, 2, 3, 4] {
        let (q, masses) = cluster(seed);
        assert!(
            masses.windows(2).any(|w| (w[0] - w[1]).abs() > 1e-6),
            "the draw produced equal masses"
        );
        assert_chart(&q, &masses, false, 6);
    }
}

#[test]
fn a_linear_molecule_drops_the_dependent_rotation() {
    let (q, masses) = linear_molecule(9);
    assert_chart(&q, &masses, false, 5);
}

#[test]
fn a_periodic_cell_removes_only_translations() {
    let (q, masses) = cluster(5);
    assert_chart(&q, &masses, true, 3);
    let geometry = MwRigid::periodic(&masses);
    let point = Array1::from_vec(q.clone());
    let mut spin = chart_nulls(&q, &masses, false);
    let rotation = spin.pop().expect("rotation");
    let projected = geometry.project(&point, &Array1::from_vec(rotation.clone()));
    let left = norm(projected.as_slice().unwrap());
    assert!(
        left > 1e-3 * norm(&rotation),
        "a periodic cell removed a rotation, length {left}"
    );
}
