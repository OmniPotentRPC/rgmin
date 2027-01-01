//! Morse and LJ oracles, the `.con` reader and run helpers shared by the
//! dogleg and Newton-CG campaigns.

#![allow(dead_code)]

use std::path::PathBuf;
use std::sync::OnceLock;

use eindir_core::{Bounds, DifferentiableObjective, Gradient, Objective};
use ndarray::{Array1, Array2, ArrayView1, array};
use rgmin::Control;

pub const MORSE_D0: f64 = 0.7102;
pub const MORSE_ALPHA: f64 = 1.6047;
pub const MORSE_R0: f64 = 2.897;
pub const MORSE_CUTOFF: f64 = 7.0;

pub const LJ_EPSILON: f64 = 1.0;
pub const LJ_SIGMA: f64 = 1.0;
pub const LJ_CUTOFF: f64 = 40.0;

/// Three Morse atoms displaced from the equilateral minimum.
pub struct MorseTrimer;

impl Objective<f64> for MorseTrimer {
    fn dim(&self) -> usize {
        9
    }

    fn bounds(&self) -> &Bounds<f64> {
        static BOX: OnceLock<Bounds<f64>> = OnceLock::new();
        BOX.get_or_init(|| Bounds::new(Array1::from_elem(9, -1e3), Array1::from_elem(9, 1e3), 0.0))
    }

    fn eval(&self, x: ArrayView1<f64>) -> f64 {
        self.value_and_gradient(x).0
    }
}

impl Gradient<f64> for MorseTrimer {
    fn dim(&self) -> usize {
        9
    }

    fn grad(&self, x: ArrayView1<f64>) -> Array1<f64> {
        self.value_and_gradient(x).1
    }
}

impl DifferentiableObjective<f64> for MorseTrimer {
    fn value_and_gradient(&self, x: ArrayView1<f64>) -> (f64, Array1<f64>) {
        morse_value_grad(x, [100.0; 3])
    }
}

pub fn morse_start() -> Array1<f64> {
    let r = MORSE_R0 * 1.12;
    array![
        0.0,
        0.0,
        0.0,
        r,
        0.0,
        0.0,
        0.5 * r + 0.2,
        0.866 * r - 0.1,
        0.05
    ]
}

fn morse_pair(r2: f64) -> (f64, f64, f64) {
    // rgpot writes the exponent as rho * (1 - r / r0).
    rgpot_pair::morse_pair(MORSE_D0, MORSE_ALPHA * MORSE_R0, MORSE_R0, r2)
}

fn lj_pair(r2: f64) -> (f64, f64, f64) {
    rgpot_pair::lj_pair(LJ_EPSILON, LJ_SIGMA, r2)
}

fn pairs(
    pos: ArrayView1<f64>,
    box_l: Option<[f64; 3]>,
    cutoff: f64,
    mut visit: impl FnMut(usize, usize, [f64; 3], f64),
) {
    let cell = box_l.map(|[x, y, z]| minimage::Cell::ortho(x, y, z).expect("orthorhombic box"));
    let point = |i: usize| [pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]];
    let n = pos.len() / 3;
    for i in 0..n {
        let pi = point(i);
        for j in i + 1..n {
            let pj = point(j);
            let diff = match &cell {
                Some(c) => c.displacement(pj, pi),
                None => std::array::from_fn(|a| pi[a] - pj[a]),
            };
            let r2 = diff.iter().map(|d| d * d).sum::<f64>();
            if r2 > 0.0 && r2 < cutoff * cutoff {
                visit(i, j, diff, r2);
            }
        }
    }
}

pub fn morse_value_grad(pos: ArrayView1<f64>, box_l: [f64; 3]) -> (f64, Array1<f64>) {
    let shift = morse_pair(MORSE_CUTOFF * MORSE_CUTOFF).0;
    let mut energy = 0.0;
    let mut grad = Array1::<f64>::zeros(pos.len());
    pairs(pos, Some(box_l), MORSE_CUTOFF, |i, j, diff, r2| {
        let (value, slope, _) = morse_pair(r2);
        energy += value - shift;
        for a in 0..3 {
            let piece = slope * diff[a];
            grad[3 * i + a] += piece;
            grad[3 * j + a] -= piece;
        }
    });
    (energy, grad)
}

pub fn lj_value_grad(pos: ArrayView1<f64>) -> (f64, Array1<f64>) {
    let mut grad = Array1::zeros(pos.len());
    let energy = rgpot_pair::lj_gradient(
        LJ_EPSILON,
        LJ_SIGMA,
        LJ_CUTOFF,
        pos.as_standard_layout().as_slice().unwrap(),
        grad.as_slice_mut().unwrap(),
    );
    (energy, grad)
}

fn pair_block(diff: [f64; 3], r2: f64, s: f64, second: f64) -> [[f64; 3]; 3] {
    let outer_scale = (second - s) / r2;
    let mut block = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            block[a][b] = -outer_scale * diff[a] * diff[b];
            if a == b {
                block[a][b] -= s;
            }
        }
    }
    block
}

fn scatter_block(hessian: &mut Array2<f64>, i: usize, j: usize, block: [[f64; 3]; 3]) {
    for (a, row) in block.iter().enumerate() {
        for (b, &value) in row.iter().enumerate() {
            let ia = 3 * i + a;
            let ib = 3 * i + b;
            let ja = 3 * j + a;
            let jb = 3 * j + b;
            hessian[(ia, jb)] += value;
            hessian[(jb, ia)] += value;
            hessian[(ia, ib)] -= value;
            hessian[(ja, jb)] -= value;
        }
    }
}

fn apply_block(hv: &mut Array1<f64>, v: ArrayView1<f64>, i: usize, j: usize, block: [[f64; 3]; 3]) {
    let mut dv = [0.0; 3];
    for a in 0..3 {
        dv[a] = v[3 * j + a] - v[3 * i + a];
    }
    let mut bdv = [0.0; 3];
    for (bdv_a, row) in bdv.iter_mut().zip(&block) {
        for (block_ab, dv_b) in row.iter().zip(&dv) {
            *bdv_a += block_ab * dv_b;
        }
    }
    for a in 0..3 {
        hv[3 * i + a] += bdv[a];
        hv[3 * j + a] -= bdv[a];
    }
}

fn symmetrize(hessian: &mut Array2<f64>) {
    let dim = hessian.nrows();
    for i in 0..dim {
        for j in (i + 1)..dim {
            let m = 0.5 * (hessian[(i, j)] + hessian[(j, i)]);
            hessian[(i, j)] = m;
            hessian[(j, i)] = m;
        }
    }
}

fn hessian(pos: ArrayView1<f64>, box_l: Option<[f64; 3]>) -> Array2<f64> {
    let mut result = Array2::zeros((pos.len(), pos.len()));
    blocks(pos, box_l, |i, j, block| {
        scatter_block(&mut result, i, j, block)
    });
    symmetrize(&mut result);
    result
}

fn product(pos: ArrayView1<f64>, v: ArrayView1<f64>, box_l: Option<[f64; 3]>) -> Array1<f64> {
    let mut result = Array1::zeros(pos.len());
    blocks(pos, box_l, |i, j, block| {
        apply_block(&mut result, v, i, j, block)
    });
    result
}

fn blocks(
    pos: ArrayView1<f64>,
    box_l: Option<[f64; 3]>,
    mut visit: impl FnMut(usize, usize, [[f64; 3]; 3]),
) {
    let cutoff = if box_l.is_some() {
        MORSE_CUTOFF
    } else {
        LJ_CUTOFF
    };
    pairs(pos, box_l, cutoff, |i, j, diff, r2| {
        let (_, slope, curvature) = if box_l.is_some() {
            morse_pair(r2)
        } else {
            lj_pair(r2)
        };
        visit(i, j, pair_block(diff, r2, slope, curvature));
    });
}

pub fn morse_hessian(pos: ArrayView1<f64>, box_l: [f64; 3]) -> Array2<f64> {
    hessian(pos, Some(box_l))
}

pub fn morse_hvp(pos: ArrayView1<f64>, v: ArrayView1<f64>, box_l: [f64; 3]) -> Array1<f64> {
    product(pos, v, Some(box_l))
}

pub fn lj_hessian(pos: ArrayView1<f64>) -> Array2<f64> {
    hessian(pos, None)
}

pub fn lj_hvp(pos: ArrayView1<f64>, v: ArrayView1<f64>) -> Array1<f64> {
    product(pos, v, None)
}

pub fn read_con(text: &str) -> (Array1<f64>, [f64; 3]) {
    let frame = readcon_core::iterators::read_nth_frame_from_text(text, 0).expect("CON frame");
    assert!(
        frame
            .header
            .angles
            .iter()
            .all(|angle| (angle - 90.0).abs() < 1e-4)
    );
    let coords = frame.positions.f64_slice().expect("binary64 coordinates");
    assert_eq!(coords.len(), 3 * frame.atom_data.len());
    (Array1::from_vec(coords.to_vec()), frame.header.boxl)
}

pub fn load_fixture(name: &str) -> (Array1<f64>, [f64; 3]) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {path:?}: {err}"));
    read_con(&text)
}

pub fn max_atom_step(before: &Array1<f64>, after: &Array1<f64>) -> f64 {
    let n = before.len();
    let mut m = 0.0_f64;
    let mut i = 0;
    while i + 3 <= n {
        let dx = after[i] - before[i];
        let dy = after[i + 1] - before[i + 1];
        let dz = after[i + 2] - before[i + 2];
        m = m.max((dx * dx + dy * dy + dz * dz).sqrt());
        i += 3;
    }
    m
}

pub fn euclid(v: &Array1<f64>) -> f64 {
    v.iter().map(|t| t * t).sum::<f64>().sqrt()
}

pub fn control(gtol: f64, maxiter: usize) -> Control {
    Control::default()
        .with_maxiter(maxiter)
        .with_gtol(gtol)
        .with_istep(0.1)
        .with_maxmove(None)
}

pub fn worker_count(n: usize) -> usize {
    let cores = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(4);
    cores.min(n.max(1))
}
