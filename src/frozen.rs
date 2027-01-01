//! One rule for a frozen coordinate.
//!
//! A nonzero mask byte is not a degree of freedom. [`Hold`] keeps the values
//! of these coordinates through a step. Whatever point a method tries, the
//! objective is asked about it with the kept values and its force there is
//! zero, so a value and a gradient belong to a point the step can end at.
//! [`FrozenMask`] clears the same coordinates in what a method forms itself,
//! before a manifold map, a preconditioner or a Hessian step, so a negative
//! curvature there moves nothing either. The kept bits are copied back at the
//! end: a retraction and rounding both write the coordinate, and the stop must
//! still see the caller's value.

use ndarray::{Array1, Array2, ArrayView1, CowArray, Ix1};

/// Nonzero bytes of a session mask. An empty mask, a mask of another
/// length, and a mask of only zero bytes are no mask.
#[derive(Clone, Copy)]
pub(crate) struct FrozenMask<'a> {
    bytes: &'a [u8],
}

impl<'a> FrozenMask<'a> {
    /// `None` when `mask` does not freeze a coordinate of a vector of length `n`.
    pub(crate) fn new(mask: Option<&'a [u8]>, n: usize) -> Option<Self> {
        let bytes = mask?;
        if bytes.len() != n || bytes.iter().all(|byte| *byte == 0) {
            return None;
        }
        Some(Self { bytes })
    }

    /// The mask bytes. The length is the vector this mask was built for.
    pub(crate) fn bytes(self) -> &'a [u8] {
        self.bytes
    }

    /// The frozen coordinates in ascending order.
    pub(crate) fn slots(self) -> impl Iterator<Item = usize> + 'a {
        let marked = self
            .bytes
            .iter()
            .enumerate()
            .filter(|(_, byte)| **byte != 0);
        marked.map(|(k, _)| k)
    }

    /// Whether coordinate `k` is frozen.
    pub(crate) fn holds(mask: Option<&[u8]>, k: usize) -> bool {
        mask.and_then(|bytes| bytes.get(k).copied())
            .is_some_and(|byte| byte != 0)
    }

    /// Zero every frozen slot of `v`.
    pub(crate) fn clear(&self, v: &mut Array1<f64>) {
        let n = v.len().min(self.bytes.len());
        for k in 0..n {
            if self.bytes[k] != 0 {
                v[k] = 0.0;
            }
        }
    }

    /// Drop frozen rows and columns and set those diagonal entries to one.
    ///
    /// The free block is unchanged. A negative eigenvalue on a frozen
    /// coordinate is then not a mode a Newton, RFO, dogleg or saddle step
    /// can follow, and a zero force on that coordinate stays a zero step.
    pub(crate) fn hold_hessian(&self, hess: &mut Array2<f64>) {
        let n = hess.nrows();
        if hess.ncols() != n || n != self.bytes.len() {
            return;
        }
        for k in 0..n {
            if self.bytes[k] == 0 {
                continue;
            }
            for j in 0..n {
                hess[(k, j)] = 0.0;
                hess[(j, k)] = 0.0;
            }
            hess[(k, k)] = 1.0;
        }
    }
}

/// The frozen coordinates of a step with the values they keep.
#[derive(Clone, Debug)]
pub(crate) struct Hold {
    /// Length of the vectors the mask belongs to.
    len: usize,
    kept: Vec<(usize, f64)>,
}

impl Hold {
    /// `None` when `mask` freezes no coordinate of `start`.
    pub(crate) fn new(mask: Option<&[u8]>, start: &Array1<f64>) -> Option<Self> {
        let mask = FrozenMask::new(mask, start.len())?;
        Some(Self {
            len: start.len(),
            kept: mask.slots().map(|k| (k, start[k])).collect(),
        })
    }

    /// `x` with the kept values, copied only when it has other bits there.
    pub(crate) fn point<'x>(&self, x: ArrayView1<'x, f64>) -> CowArray<'x, f64, Ix1> {
        let mut x = CowArray::from(x);
        if x.len() == self.len {
            for &(k, value) in &self.kept {
                if x[k].to_bits() != value.to_bits() {
                    x[k] = value;
                }
            }
        }
        x
    }

    /// Write the kept values into `x`. A vector of another length is left
    /// alone: a brief report stores no coordinates.
    pub(crate) fn restore(&self, x: &mut Array1<f64>) {
        if x.len() == self.len {
            for &(k, value) in &self.kept {
                x[k] = value;
            }
        }
    }

    /// Whether `x` has the kept values.
    pub(crate) fn agrees(&self, x: &Array1<f64>) -> bool {
        x.len() == self.len && self.kept.iter().all(|&(k, value)| x[k] == value)
    }

    /// Zero the frozen coordinates of a force.
    pub(crate) fn clear(&self, force: &mut Array1<f64>) {
        if force.len() == self.len {
            for &(k, _) in &self.kept {
                force[k] = 0.0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn a_point_is_copied_only_when_a_kept_value_has_other_bits() {
        let start = array![1.0, -0.0, 3.0];
        let hold = Hold::new(Some(&[0, 1, 1]), &start).unwrap();
        let kept = array![5.0, -0.0, 3.0];
        assert!(hold.point(kept.view()).is_view());
        let bits = |x: ArrayView1<f64>| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for tried in [array![5.0, 0.0, 3.0], array![5.0, -0.0, 4.0]] {
            assert_eq!(bits(hold.point(tried.view()).view()), bits(kept.view()));
        }
        for none in [&[0_u8, 0, 0][..], &[1, 1], &[]] {
            assert!(Hold::new(Some(none), &start).is_none());
        }
    }
}
