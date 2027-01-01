//! Central composite designs, Gauss–Legendre rules and Lobatto shape functions.
//!
//! [`gauss_legendre`](crate::quadrature::gauss_legendre) takes its rule from
//! the `gauss-jacobi-quad` crate, where every node and weight is a
//! double-double value rounded once. The rule integrates polynomials of degree
//! `2n − 1` exactly.
//!
//! The Lobatto shape functions of degree `p` are the two vertex hats
//! `(1 ∓ ξ)/2` and the `p − 1` bubbles
//! `φ_k = (P_k − P_{k−2}) / √(2(2k − 1))`, `k = 2, …, p`, the normalised
//! integrals of `P_{k−1}` (Szabó and Babuška 1991, §3.1). The bubbles
//! vanish at `ξ = ±1`, their derivatives `√((2k − 1)/2) P_{k−1}` are
//! orthonormal on `[-1, 1]`, and they are orthogonal to the hat
//! derivatives, so the stiffness matrix of `−d²/dξ²` is diagonal on the
//! bubbles.

use gauss_jacobi_quad::rules;
use thiserror::Error;

/// A rule or shape-function request that could not be honoured.
#[derive(Debug, Clone, Copy, PartialEq, Error)]
#[non_exhaustive]
pub enum QuadratureError {
    /// The dimension, point count or radius cannot form a finite design.
    #[error("invalid central composite dimension, point count or radius")]
    InvalidDesign,
    /// The point index lies outside the design.
    #[error("central composite point index is out of range")]
    InvalidDesignPoint,
    /// A rule needs at least one node.
    #[error("a Gauss–Legendre rule needs at least one node")]
    EmptyRule,
    /// A rule that fixes both endpoints needs at least two nodes.
    #[error("a Lobatto rule needs at least two nodes")]
    MissingEndpoint,
    /// A rule has at most `i32::MAX` nodes.
    #[error("a Gauss–Legendre rule of {count} nodes is too large")]
    TooManyNodes {
        /// Number of nodes requested.
        count: usize,
    },
    /// The iteration for the nodes did not settle on the roots of `P_n`.
    #[error("the nodes of the {count}-point rule did not converge")]
    NodeDidNotConverge {
        /// Index of the node in the half rule. [`gauss_legendre`] computes the
        /// rule as a whole and gives zero.
        node: usize,
        /// Number of nodes requested.
        count: usize,
    },
    /// A node or weight came out non-finite or outside `(-1, 1)`.
    #[error("node {node} of the {count}-point rule is not a valid abscissa")]
    InvalidNode {
        /// Index of the node in the half rule.
        node: usize,
        /// Number of nodes requested.
        count: usize,
    },
    /// Lobatto shape functions need degree at least one.
    #[error("Lobatto shape functions need degree at least one")]
    ZeroDegree,
    /// The reference coordinate is not a finite point of `[-1, 1]`.
    #[error("the reference coordinate {xi} is not in [-1, 1]")]
    OutsideReference {
        /// Requested coordinate.
        xi: f64,
    },
}

/// Points in the independent coordinates of a central composite design.
///
/// The centre is followed by a positive and a negative probe on each axis.
/// Each optional corner has the same norm as an axial probe. Bit zero of
/// the corner number selects the sign on the first axis. The caller maps
/// the points into physical coordinates and supplies the quadrature weights.
#[derive(Clone, Copy, Debug)]
pub struct CentralComposite {
    dimension: usize,
    points: usize,
    corners: usize,
    radius: f64,
    corner_coordinate: f64,
}

impl CentralComposite {
    /// Construct a design without materialising the hypercube.
    ///
    /// A nonpositive radius selects `sqrt(dimension + 2)`. In one dimension
    /// the two axial points already include both corners.
    ///
    /// # Errors
    /// The dimension must fit a nonempty slice of doubles, the radius must
    /// be finite and the point count must fit `usize`.
    pub fn new(
        dimension: usize,
        radius: f64,
        include_corners: bool,
    ) -> Result<Self, QuadratureError> {
        let invalid = QuadratureError::InvalidDesign;
        if dimension == 0
            || dimension > isize::MAX as usize / size_of::<f64>()
            || !radius.is_finite()
        {
            return Err(invalid);
        }
        let radius = if radius > 0.0 {
            radius
        } else {
            (dimension as f64 + 2.0).sqrt()
        };
        let corners = if include_corners && dimension > 1 {
            let shift = u32::try_from(dimension).map_err(|_| invalid)?;
            1usize.checked_shl(shift).ok_or(invalid)?
        } else {
            0
        };
        let points = (2 * dimension + 1).checked_add(corners).ok_or(invalid)?;
        let corner_coordinate = if corners == 0 {
            0.0
        } else {
            radius / (dimension as f64).sqrt()
        };
        Ok(Self {
            dimension,
            points,
            corners,
            radius,
            corner_coordinate,
        })
    }

    /// Total including the centre, axial probes and corners.
    pub fn point_count(&self) -> usize {
        self.points
    }

    /// Number of distinct factorial corners beyond the axial probes.
    pub fn corner_count(&self) -> usize {
        self.corners
    }

    /// Euclidean distance of each noncentral point from the origin.
    pub fn radius(&self) -> f64 {
        self.radius
    }

    /// Stream one zero-based point in axis order.
    ///
    /// # Errors
    /// The index must be smaller than [Self::point_count].
    pub fn point(
        &self,
        index: usize,
    ) -> Result<impl ExactSizeIterator<Item = f64> + '_, QuadratureError> {
        if index >= self.points {
            return Err(QuadratureError::InvalidDesignPoint);
        }
        let first_corner = self.points - self.corners;
        Ok((0..self.dimension).map(move |axis| {
            if index >= first_corner {
                let mask = index - first_corner;
                if (mask >> axis) & 1 == 1 {
                    self.corner_coordinate
                } else {
                    -self.corner_coordinate
                }
            } else if index == 0 || (index - 1) / 2 != axis {
                0.0
            } else if index & 1 == 1 {
                self.radius
            } else {
                -self.radius
            }
        }))
    }
}

/// Nodes in ascending order and their weights on `[-1, 1]`.
///
/// The struct is non-exhaustive, so a field added later is not a breaking
/// change. [`gauss_legendre`] and [`gauss_lobatto_legendre`] build it.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct GaussLegendre {
    /// Abscissae, ascending.
    pub nodes: Vec<f64>,
    /// Positive weights summing to two.
    pub weights: Vec<f64>,
}

/// The `count`-point Gauss–Legendre rule.
///
/// The rule is symmetric: `nodes[i] = −nodes[count − 1 − i]` and the two
/// weights agree bit for bit, and the middle node of an odd rule is zero.
///
/// # Errors
///
/// [`QuadratureError::EmptyRule`] for no node,
/// [`QuadratureError::TooManyNodes`] for more than `i32::MAX` nodes, and
/// [`QuadratureError::NodeDidNotConverge`] when the iteration for a node does
/// not settle.
pub fn gauss_legendre(count: usize) -> Result<GaussLegendre, QuadratureError> {
    legendre_rule(count, false)
}

/// The `count`-point Gauss-Lobatto-Legendre rule, including both endpoints.
///
/// The weights integrate every polynomial through degree `2 * count - 3`
/// on `[-1, 1]` in exact arithmetic.
///
/// # Errors
///
/// Two endpoints require at least two nodes. The upper bound and
/// convergence errors are the same as for [`gauss_legendre`].
pub fn gauss_lobatto_legendre(count: usize) -> Result<GaussLegendre, QuadratureError> {
    legendre_rule(count, true)
}

fn legendre_rule(count: usize, endpoints: bool) -> Result<GaussLegendre, QuadratureError> {
    if count == 0 {
        return Err(QuadratureError::EmptyRule);
    }
    if endpoints && count < 2 {
        return Err(QuadratureError::MissingEndpoint);
    }
    let rule = if endpoints {
        rules::gauss_lobatto(count, 0.0, 0.0)
    } else {
        rules::gauss_legendre(count)
    }
    .map_err(|error| match error {
        rules::RuleError::Npts { .. } => QuadratureError::TooManyNodes { count },
        _ => QuadratureError::NodeDidNotConverge { node: 0, count },
    })?;
    Ok(GaussLegendre {
        nodes: rule.nodes,
        weights: rule.weights,
    })
}

/// Values and `ξ`-derivatives of the Lobatto shape functions at one point.
///
/// Index 0 is the left hat `(1 − ξ)/2`, index 1 the right hat `(1 + ξ)/2`,
/// and index `k ≥ 2` the bubble `φ_k`.
///
/// The struct is non-exhaustive, so a field added later is not a breaking
/// change. [`lobatto_shapes`] builds it.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct LobattoShapes {
    /// Shape values, `degree + 1` of them.
    pub values: Vec<f64>,
    /// Derivatives with respect to `ξ`.
    pub derivatives: Vec<f64>,
}

/// The degree-`degree` Lobatto shape functions at `xi ∈ [-1, 1]`.
pub fn lobatto_shapes(degree: usize, xi: f64) -> Result<LobattoShapes, QuadratureError> {
    if degree == 0 {
        return Err(QuadratureError::ZeroDegree);
    }
    if !(xi.is_finite() && (-1.0..=1.0).contains(&xi)) {
        return Err(QuadratureError::OutsideReference { xi });
    }
    let mut values = Vec::with_capacity(degree + 1);
    let mut derivatives = Vec::with_capacity(degree + 1);
    values.push(0.5 * (1.0 - xi));
    values.push(0.5 * (1.0 + xi));
    derivatives.push(-0.5);
    derivatives.push(0.5);
    // legendre[k] = P_k(ξ) for k = 0, …, degree.
    let mut legendre = Vec::with_capacity(degree + 1);
    legendre.push(1.0);
    legendre.push(xi);
    for k in 1..degree {
        let kf = k as f64;
        let next = ((2.0 * kf + 1.0) * xi * legendre[k] - kf * legendre[k - 1]) / (kf + 1.0);
        legendre.push(next);
    }
    for k in 2..=degree {
        let order = (2 * k - 1) as f64;
        values.push((legendre[k] - legendre[k - 2]) / (2.0 * order).sqrt());
        derivatives.push((0.5 * order).sqrt() * legendre[k - 1]);
    }
    Ok(LobattoShapes {
        values,
        derivatives,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rules_integrate_their_degree_exactly() -> Result<(), QuadratureError> {
        for count in 1..=40 {
            let rule = gauss_legendre(count)?;
            for power in 0..(2 * count) {
                let sum: f64 = rule
                    .nodes
                    .iter()
                    .zip(&rule.weights)
                    .map(|(x, w)| w * x.powi(power as i32))
                    .sum();
                let exact = if power % 2 == 1 {
                    0.0
                } else {
                    2.0 / (power as f64 + 1.0)
                };
                assert!(
                    (sum - exact).abs() <= 64.0 * f64::EPSILON,
                    "n {count} power {power}: {sum} against {exact}"
                );
            }
            assert!(rule.nodes.windows(2).all(|pair| pair[0] < pair[1]));
        }
        Ok(())
    }

    #[test]
    fn known_three_point_rule() -> Result<(), QuadratureError> {
        let rule = gauss_legendre(3)?;
        let root = (0.6f64).sqrt();
        assert!((rule.nodes[0] + root).abs() <= 2.0 * f64::EPSILON);
        assert_eq!(rule.nodes[1], 0.0);
        assert!((rule.weights[0] - 5.0 / 9.0).abs() <= 4.0 * f64::EPSILON);
        assert!((rule.weights[1] - 8.0 / 9.0).abs() <= 4.0 * f64::EPSILON);
        Ok(())
    }

    /// Values from a calculation with fifty digits, rounded once: the first
    /// node at or above the centre of a rule and its outermost node.
    #[test]
    fn nodes_and_weights_are_correctly_rounded() -> Result<(), QuadratureError> {
        for (count, index, node, weight) in [
            (4, 2, 0.33998104358485626, 0.6521451548625461),
            (4, 3, 0.8611363115940526, 0.34785484513745385),
            (5, 2, 0.0, 0.5688888888888889),
            (5, 4, 0.906179845938664, 0.23692688505618908),
            (16, 8, 0.09501250983763744, 0.1894506104550685),
            (16, 15, 0.9894009349916499, 0.027152459411754096),
            (65, 32, 0.0, 0.04796184939446662),
            (65, 64, 0.9993260970754129, 0.0017292582513002508),
            (118, 59, 0.013255159021578748, 0.0265087652921378),
            (118, 117, 0.9997940873731903, 0.0005284201594894705),
            (200, 100, 0.00783429114230637, 0.015668261715832254),
            (200, 199, 0.99992807128507, 0.00018459009747129744),
        ] {
            let rule = gauss_legendre(count)?;
            assert_eq!(rule.nodes[index], node, "node {index} of {count}");
            assert_eq!(rule.weights[index], weight, "weight {index} of {count}");
        }
        Ok(())
    }

    #[test]
    fn a_rule_is_symmetric_bit_for_bit() -> Result<(), QuadratureError> {
        for count in 1..=200 {
            let rule = gauss_legendre(count)?;
            assert_eq!(rule.nodes.len(), count);
            assert_eq!(rule.weights.len(), count);
            for left in 0..count / 2 {
                let right = count - 1 - left;
                assert!(rule.nodes[left] < 0.0);
                assert_eq!(rule.nodes[left], -rule.nodes[right], "n {count}");
                assert_eq!(rule.weights[left], rule.weights[right], "n {count}");
            }
            if count % 2 == 1 {
                assert_eq!(rule.nodes[count / 2], 0.0);
            }
        }
        Ok(())
    }

    #[test]
    fn empty_rules_and_bad_shapes_are_refused() {
        assert_eq!(gauss_legendre(0), Err(QuadratureError::EmptyRule));
        let count = i32::MAX as usize + 1;
        assert_eq!(
            gauss_legendre(count),
            Err(QuadratureError::TooManyNodes { count })
        );
        assert_eq!(lobatto_shapes(0, 0.0), Err(QuadratureError::ZeroDegree));
        assert!(matches!(
            lobatto_shapes(3, 1.5),
            Err(QuadratureError::OutsideReference { .. })
        ));
        assert!(matches!(
            lobatto_shapes(3, f64::NAN),
            Err(QuadratureError::OutsideReference { .. })
        ));
    }

    #[test]
    fn bubbles_vanish_at_the_ends_and_have_orthonormal_derivatives() -> Result<(), QuadratureError>
    {
        let degree = 9;
        for end in [-1.0, 1.0] {
            let shapes = lobatto_shapes(degree, end)?;
            for value in &shapes.values[2..] {
                assert!(value.abs() <= 8.0 * f64::EPSILON, "bubble {value} at {end}");
            }
        }
        let rule = gauss_legendre(degree + 1)?;
        let mut gram = vec![0.0; (degree + 1) * (degree + 1)];
        for (x, w) in rule.nodes.iter().zip(&rule.weights) {
            let shapes = lobatto_shapes(degree, *x)?;
            for i in 0..=degree {
                for j in 0..=degree {
                    gram[i * (degree + 1) + j] += w * shapes.derivatives[i] * shapes.derivatives[j];
                }
            }
        }
        for i in 2..=degree {
            for j in 0..=degree {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (gram[i * (degree + 1) + j] - expected).abs() <= 32.0 * f64::EPSILON,
                    "derivative Gram ({i}, {j}) = {}",
                    gram[i * (degree + 1) + j]
                );
            }
        }
        Ok(())
    }
}
