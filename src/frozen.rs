//! One rule for a frozen coordinate.
//!
//! A nonzero mask byte is not a degree of freedom. The Euclidean force on
//! that coordinate is cleared before a manifold map, a preconditioner or a
//! Hessian step, so a force or a negative curvature there cannot move it.
//! The bits the step started from are copied back afterwards: a retraction
//! and rounding both write the coordinate, and the stop must still see the
//! caller's value.

use ndarray::{Array1, Array2};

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

    /// Copy the frozen slots of `origin` onto `v`.
    ///
    /// A shorter vector is left alone: a brief report stores no coordinates.
    pub(crate) fn restore(&self, origin: &Array1<f64>, v: &mut Array1<f64>) {
        if v.len() != origin.len() || origin.len() != self.bytes.len() {
            return;
        }
        for k in 0..v.len() {
            if self.bytes[k] != 0 {
                v[k] = origin[k];
            }
        }
    }

    /// Whether `v` has the values of `origin` in every frozen slot.
    pub(crate) fn agrees(&self, origin: &Array1<f64>, v: &Array1<f64>) -> bool {
        self.bytes
            .iter()
            .zip(origin.iter().zip(v))
            .all(|(byte, (a, b))| *byte == 0 || a == b)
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
