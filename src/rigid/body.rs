//! Rigid motions of a molecule and the projection that removes them.
//!
//! The candidates are the translations and the rotations that a request
//! keeps. A molecule has three rotations, and one on a line has two: the
//! rotation about the line moves its atoms by the rounding of their
//! coordinates, and a projection must not remove that direction.
//! `shape_of` looks for such an axis, `push_line_rotation` compares the
//! motion about it with the roundoff, and the factorization in `cpqr` then
//! has no small column left to decide. A periodic cell drops the coordinate
//! rotations and can name one axis that stays.

use std::cell::RefCell;

use ndarray::{Array1, ArrayView1};

include!("mode.rs");
include!("helpers.rs");
include!("linear.rs");
include!("cpqr.rs");
include!("jacobi6.rs");
include!("rebuild.rs");
include!("project.rs");
include!("horizontal.rs");
include!("align.rs");
#[cfg(test)]
include!("tests_util.rs");
#[cfg(test)]
include!("tests_mod.rs");
