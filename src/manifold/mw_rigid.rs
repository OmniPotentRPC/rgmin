//! Mass-weighted \(R^{3N}/\mathrm{SE}(3)\) (Eckart / Page–McIver).
//!
//! The coordinates are `q_i = sqrt(m_i) x_i`, not raw Cartesians.
//! Sella IRC and gpr_optim `IRCDriver` use that chart
//! (`x_mw = sqrt(m) x`; Page and McIver, J. Chem. Phys. 88, 922 (1988),
//! doi:10.1063/1.454172; Ishida, Morokuma, Komornicki 1977,
//! doi:10.1063/1.434152). In `q` the Eckart product is Euclidean.
//! A translation is `sqrt(m_i) d` and a rotation is `w × q_i`.
//! [`MwRigid::new`] stores no masses, so every atom has mass one and
//! the chart agrees with [`super::RigidQuotient`]. `project` removes
//! the motions of the stored masses: `sqrt(m_i) d` and `w × q_i`.

use std::sync::Arc;

use ndarray::Array1;

use super::Manifold;

/// Eckart frame in `q = sqrt(m) x`.
///
/// The mass table and the periodic flag are stored here. An empty
/// table is unit mass. `project` removes translations `sqrt(m_i) d`
/// and, unless the cell is periodic, rotations `w × q_i`. A table
/// whose length is not the atom count leaves the vector unchanged, and
/// [`Manifold::required_dim`] refuses that length.
#[derive(Clone, Debug)]
pub struct MwRigid {
    masses: Option<Arc<[f64]>>,
    periodic: bool,
}

impl Default for MwRigid {
    fn default() -> Self {
        Self::new()
    }
}

impl MwRigid {
    /// Unit mass, with rotations removed. Same chart as [`super::RigidQuotient`].
    pub fn new() -> Self {
        Self {
            masses: None,
            periodic: false,
        }
    }

    /// Per-atom masses, length `N` for a vector of length `3N`.
    /// Empty is unit mass.
    pub fn with_masses(masses: &[f64]) -> Self {
        Self {
            masses: table(masses),
            periodic: false,
        }
    }

    /// Periodic cell. Rotations stay in the tangent space.
    /// Empty is unit mass.
    pub fn periodic(masses: &[f64]) -> Self {
        Self {
            masses: table(masses),
            periodic: true,
        }
    }

    /// Stored masses. `None` is unit mass.
    pub fn masses(&self) -> Option<&[f64]> {
        self.masses.as_deref()
    }

    /// `true` when rotations stay in the tangent space.
    pub fn is_periodic(&self) -> bool {
        self.periodic
    }
}

fn table(masses: &[f64]) -> Option<Arc<[f64]>> {
    if masses.is_empty() {
        None
    } else {
        Some(Arc::from(masses))
    }
}

impl Manifold for MwRigid {
    fn required_dim(&self, n: usize) -> Result<(), usize> {
        let fits = match &self.masses {
            Some(masses) => masses.len().checked_mul(3) == Some(n),
            None => n >= 3 && n.is_multiple_of(3),
        };
        if fits { Ok(()) } else { Err(n) }
    }

    fn project(&self, x: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
        if x.len() != v.len() || !x.len().is_multiple_of(3) {
            return v.clone();
        }
        let mut w = v.clone();
        if crate::rigid::project_chart(&mut w, x.view(), self.masses.as_deref(), !self.periodic)
            .is_err()
        {
            return v.clone();
        }
        w
    }

    fn retract(&self, x: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
        x + v
    }

    fn transport(&self, _x_from: &Array1<f64>, x_to: &Array1<f64>, v: &Array1<f64>) -> Array1<f64> {
        self.project(x_to, v)
    }
}
