//! Partitioned RFO steps that keep climbing the same mode of a cluster.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::error::Error;
use crate::hvp::sym_eig_jacobi;
use crate::rigid::{RigidRequest, RigidWorkspace};
use crate::sella_step::prfo_restricted;
use crate::vecops::dot;

/// A search for a saddle of a given order with [`prfo_restricted`].
///
/// It picks the modes that the step climbs, and keeps them from step to step:
///
/// * A turn or a shift of all the atoms together is never climbed. Away from
///   a stationary point such a turn has a curvature with the size of the
///   force, which can be the lowest one. The [`RigidRequest`] says which turns
///   and shifts there are. As many modes as it has are set aside, those with
///   the largest part in its basis. Held atoms leave fewer of them, or none.
/// * The first step climbs the lowest of the other modes. A later step
///   chooses among those and every other mode with a negative curvature, and
///   takes the ones closest to what the last step climbed. Without that, two
///   negative curvatures of about the same size take turns as the lowest, and
///   the search goes back and forth between them.
///
/// ```
/// use ndarray::{array, Array2};
/// use rgmin::{RigidMode, RigidRequest, SaddleClimb};
///
/// // x^2 / 2 - y^2 / 2 + y^4 / 4 has its saddle at the origin.
/// let mut x = array![0.4_f64, 0.3];
/// let mut climb = SaddleClimb::new(1);
/// for _ in 0..20 {
///     let gradient = array![x[0], x[1].powi(3) - x[1]];
///     let hessian = Array2::from_diag(&array![1.0, 3.0 * x[1] * x[1] - 1.0]);
///     // Two coordinates are no atoms, so nothing is set aside.
///     let point = x.to_vec();
///     let request = RigidRequest::cartesian(&point, RigidMode::Off);
///     x += &climb.step(&hessian, &gradient, 0.1, &request)?;
/// }
/// assert!(x.iter().all(|value| value.abs() < 1e-9));
/// # Ok::<(), rgmin::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct SaddleClimb {
    order: usize,
    climbed: Option<Array2<f64>>,
    rigid: RigidWorkspace,
}

impl SaddleClimb {
    /// A search for a saddle with `order` negative curvatures, 1 for a
    /// transition state.
    pub fn new(order: usize) -> Self {
        Self {
            order,
            climbed: None,
            rigid: RigidWorkspace::new(),
        }
    }

    /// The modes that the last step climbed, one in each column, or `None`
    /// before the first step.
    pub fn climbed(&self) -> Option<ArrayView2<'_, f64>> {
        self.climbed.as_ref().map(|modes| modes.view())
    }

    /// Forget what was climbed, for a new search.
    pub fn reset(&mut self) {
        self.climbed = None;
    }

    /// The next step, at most `delta` long.
    ///
    /// `hessian`, `gradient` and `request.pos` belong to the same point and
    /// the same coordinates: either Cartesian, or all of them mass weighted
    /// with [`RigidRequest::mass_weighted_coords`]. The step leaves each
    /// coordinate of [`RigidRequest::frozen`] where it is and does not read
    /// its force or its row of the Hessian. [`RigidRequest::mass_metric`] has
    /// no meaning here and is not read.
    ///
    /// [`Error::Dim`] when the sizes differ, and the errors of
    /// [`RigidWorkspace::project`]. Neither changes what is climbed.
    pub fn step(
        &mut self,
        hessian: &Array2<f64>,
        gradient: &Array1<f64>,
        delta: f64,
        request: &RigidRequest<'_>,
    ) -> Result<Array1<f64>, Error> {
        let dim = gradient.len();
        let frozen = request.frozen.unwrap_or(&[]);
        for got in [hessian.nrows(), hessian.ncols(), request.pos.len()] {
            if got != dim {
                return Err(Error::Dim { got, dim });
            }
        }
        if request.frozen.is_some() && frozen.len() != dim {
            let got = frozen.len();
            return Err(Error::Dim { got, dim });
        }
        let request = RigidRequest {
            mass_metric: false,
            ..*request
        };
        self.rigid.project(&mut vec![0.0; dim], &request)?;

        let free: Vec<usize> = (0..dim)
            .filter(|&i| frozen.get(i).is_none_or(|&held| held == 0))
            .collect();
        let n = free.len();
        let g = Array1::from_shape_fn(n, |i| gradient[free[i]]);
        let h = Array2::from_shape_fn((n, n), |(i, j)| hessian[(free[i], free[j])]);
        let (values, vectors) = sym_eig_jacobi(h);
        let mut modes = Array2::zeros((dim, n));
        for (i, &row) in free.iter().enumerate() {
            modes.row_mut(row).assign(&vectors.row(i));
        }

        let climbed = self.choose(&values, &modes);
        let rest = (0..n).filter(|mode| !climbed.contains(mode));
        let order: Vec<usize> = climbed.iter().copied().chain(rest).collect();
        let values = Array1::from_shape_fn(n, |i| values[order[i]]);
        let vectors = Array2::from_shape_fn((n, n), |(i, j)| vectors[(i, order[j])]);
        let short = prfo_restricted(&values, &vectors, &g, climbed.len(), delta);

        self.climbed = Some(Array2::from_shape_fn((dim, climbed.len()), |(i, j)| {
            modes[(i, climbed[j])]
        }));
        let mut step = Array1::zeros(dim);
        for (&i, &value) in free.iter().zip(&short) {
            step[i] = value;
        }
        Ok(step)
    }

    /// The columns of `modes` to climb.
    fn choose(&self, values: &Array1<f64>, modes: &Array2<f64>) -> Vec<usize> {
        let dim = modes.nrows();
        let rigid_rows: Vec<ArrayView1<'_, f64>> = if dim == 0 {
            Vec::new()
        } else {
            self.rigid
                .basis()
                .chunks_exact(dim)
                .take(self.rigid.rank())
                .map(ArrayView1::from)
                .collect()
        };
        let mut own = by_part(0..modes.ncols(), modes, &rigid_rows).split_off(rigid_rows.len());
        own.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
        if let Some(last) = &self.climbed
            && last.nrows() == dim
        {
            let low = own.iter().take_while(|&&mode| values[mode] < 0.0).count();
            own.truncate(low.max(self.order));
            let last_rows: Vec<ArrayView1<'_, f64>> = last.columns().into_iter().collect();
            own = by_part(own, modes, &last_rows);
        }
        own.truncate(self.order);
        own
    }
}

/// `columns` of `modes`, the one with the largest part in `span` first.
fn by_part(
    columns: impl IntoIterator<Item = usize>,
    modes: &Array2<f64>,
    span: &[ArrayView1<'_, f64>],
) -> Vec<usize> {
    let mut parts: Vec<(f64, usize)> = columns
        .into_iter()
        .map(|mode| {
            let part = span.iter().map(|row| dot(*row, modes.column(mode)).powi(2));
            (part.sum(), mode)
        })
        .collect();
    parts.sort_by(|a, b| b.0.total_cmp(&a.0));
    parts.into_iter().map(|(_, mode)| mode).collect()
}
