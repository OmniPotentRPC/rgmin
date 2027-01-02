# Saddle

## Saddle

A partitioned rational function step climbs one mode of the Hessian and goes down along all others. `SaddleClimb` picks the mode. It leaves out the turns and shifts of the whole cluster, which cost no energy, and it stays on the mode that the last step climbed.

`RigidRequest` says which turns and shifts there are. Held atoms go into its `frozen` field, and periodic lattice flags into `pbc`.

The search needs a Hessian at each step. Sessions for bands, reaction paths and saddles without a Hessian live in `rgsaddle`.

The listing is `examples/tutorial_saddle.rs`, whole. Continuous integration executes this exact file.

``` rust
//! From four Pt atoms near a tetrahedron to a first-order saddle.
//!
//! The cluster is free, so its turns and shifts cost no energy. The search
//! must not climb them, and the count at the end leaves them out.
//!
//! `cargo run --example tutorial_saddle`

use ndarray::{Array1, Array2, ArrayView1, array};
use rgmin::{RigidMode, RigidRequest, RigidWorkspace, SaddleClimb, StopNorm, symmetric_eigh};

/// Morse parameters for Pt: eV, 1/Å, Å.
const D0: f64 = 0.7102;
const ALPHA: f64 = 1.6047;
const R0: f64 = 2.897;

const ATOMS: usize = 4;
const DIM: usize = 3 * ATOMS;

fn morse(x: ArrayView1<f64>) -> (f64, Array1<f64>, Array2<f64>) {
    let mut energy = 0.0;
    let mut gradient = Array1::zeros(DIM);
    let mut hessian = Array2::zeros((DIM, DIM));
    for i in 0..ATOMS {
        for j in i + 1..ATOMS {
            let apart = [0, 1, 2].map(|a| x[3 * i + a] - x[3 * j + a]);
            let r = apart.iter().map(|d| d * d).sum::<f64>().sqrt();
            let decay = (-ALPHA * (r - R0)).exp();
            energy += D0 * (decay * decay - 2.0 * decay);
            let slope = 2.0 * D0 * ALPHA * decay * (1.0 - decay);
            let bend = 2.0 * D0 * ALPHA * ALPHA * decay * (2.0 * decay - 1.0);
            for a in 0..3 {
                let along = apart[a] / r;
                gradient[3 * i + a] += slope * along;
                gradient[3 * j + a] -= slope * along;
                for b in 0..3 {
                    let across = if a == b { slope / r } else { 0.0 };
                    let value = (bend - slope / r) * along * apart[b] / r + across;
                    hessian[(3 * i + a, 3 * i + b)] += value;
                    hessian[(3 * j + a, 3 * j + b)] += value;
                    hessian[(3 * i + a, 3 * j + b)] -= value;
                    hessian[(3 * j + a, 3 * i + b)] -= value;
                }
            }
        }
    }
    (energy, gradient, hessian)
}

/// Negative curvatures of the cluster apart from its turns and shifts.
fn negative_curvatures(hessian: &Array2<f64>, request: &RigidRequest<'_>) -> usize {
    let mut inner: Vec<f64> = hessian.iter().copied().collect();
    RigidWorkspace::new()
        .project_hessian(&mut inner, request)
        .unwrap();
    let values = symmetric_eigh(&inner, DIM).unwrap().values;
    values.iter().filter(|&&value| value < -1e-6).count()
}

fn main() {
    let mut x = array![
        13.544, 13.505, 13.621, 13.541, 11.394, 11.529, 11.670, 13.667, 11.369, 11.285, 11.381,
        13.532,
    ];
    let mut climb = SaddleClimb::new(1);
    let mut negative = None;
    for step in 0..300 {
        let (energy, gradient, hessian) = morse(x.view());
        let force = StopNorm::MaxAtom.of(gradient.view());
        println!("step {step:3}  energy {energy:.6} eV  force {force:.6} eV/Å");
        let point = x.to_vec();
        let request = RigidRequest::cartesian(&point, RigidMode::Auto);
        if force < 1e-5 {
            negative = Some(negative_curvatures(&hessian, &request));
            break;
        }
        x += &climb.step(&hessian, &gradient, 0.2, &request).unwrap();
    }
    println!("negative curvatures at the end: {negative:?}");
    assert_eq!(negative, Some(1));
}
```
