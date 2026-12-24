impl RigidWorkspace {
    /// Empty buffers.
    pub fn new() -> Self {
        Self::default()
    }

    /// Modes kept on the last [`Self::project`] or [`Self::project_hessian`].
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Rotation about `axis` that stays a rigid motion when the three
    /// coordinate rotations are not all built. Periodicity drops those
    /// rotations; a wire along `axis` still has this one. A zero or
    /// non-finite axis clears it. The stored axis is scaled to unit length.
    pub fn set_kept_rotation(&mut self, axis: Option<[f64; 3]>) {
        self.kept_rotation = axis.and_then(|a| {
            let n = scaled_norm(&a);
            if n > 0.0 && n.is_finite() {
                Some([a[0] / n, a[1] / n, a[2] / n])
            } else {
                None
            }
        });
    }

    /// Orthonormal basis, `rank` vectors of length `n`, in the active metric.
    pub fn basis(&self) -> &[f64] {
        let n = self.rank.saturating_mul(self.n);
        &self.basis[..n.min(self.basis.len())]
    }

    /// Copy `pos` so a later call can project without the geometry argument.
    pub fn set_anchor(&mut self, pos: &[f64]) {
        if self.anchor.len() < pos.len() {
            self.anchor.resize(pos.len(), 0.0);
        }
        self.anchor[..pos.len()].copy_from_slice(pos);
        self.anchor_n = pos.len();
    }

    /// `P v` at `req.pos`. Rebuilds the basis.
    ///
    /// [`crate::Error::MassCount`] leaves `v` unchanged.
    pub fn project(&mut self, v: &mut [f64], req: &RigidRequest<'_>) -> Result<(), crate::Error> {
        if v.len() != req.pos.len() || !req.pos.len().is_multiple_of(3) {
            self.rank = 0;
            return Ok(());
        }
        self.rebuild(req)?;
        let n = self.n;
        for k in 0..self.rank {
            let e = &self.basis[k * n..(k + 1) * n];
            let d = metric_dot(v, e, req);
            for i in 0..n {
                v[i] -= d * e[i];
            }
        }
        Ok(())
    }

    /// Project `v` at the stored anchor.
    #[allow(clippy::too_many_arguments)]
    pub fn project_at_anchor(
        &mut self,
        v: &mut [f64],
        masses: Option<&[f64]>,
        frozen: Option<&[u8]>,
        mass_weighted_coords: bool,
        mass_metric: bool,
        mode: RigidMode,
        pbc: [bool; 3],
        broken_translation: [bool; 3],
        broken_rotation: [bool; 3],
    ) -> Result<(), crate::Error> {
        let n = self.anchor_n;
        let anchor = std::mem::take(&mut self.anchor);
        let result = if n > 0 && anchor.len() >= n && v.len() == n {
            let req = RigidRequest {
                pos: &anchor[..n],
                masses,
                mass_weighted_coords,
                mass_metric,
                mode,
                pbc,
                frozen,
                broken_translation,
                broken_rotation,
            };
            self.project(v, &req)
        } else {
            Ok(())
        };
        self.anchor = anchor;
        result
    }

    /// `P H P` at the stored anchor. Row-major `n x n`.
    #[allow(clippy::too_many_arguments)]
    pub fn project_hessian_at_anchor(
        &mut self,
        h: &mut [f64],
        masses: Option<&[f64]>,
        frozen: Option<&[u8]>,
        mass_weighted_coords: bool,
        mass_metric: bool,
        mode: RigidMode,
        pbc: [bool; 3],
        broken_translation: [bool; 3],
        broken_rotation: [bool; 3],
    ) -> Result<(), crate::Error> {
        let n = self.anchor_n;
        let anchor = std::mem::take(&mut self.anchor);
        let result = if n > 0 && anchor.len() >= n && h.len() == n * n {
            let req = RigidRequest {
                pos: &anchor[..n],
                masses,
                mass_weighted_coords,
                mass_metric,
                mode,
                pbc,
                frozen,
                broken_translation,
                broken_rotation,
            };
            self.project_hessian(h, &req)
        } else {
            Ok(())
        };
        self.anchor = anchor;
        result
    }

    /// Replace row-major `H` with `P H P` in the active metric.
    ///
    /// [`crate::Error::MassCount`] leaves `h` unchanged.
    pub fn project_hessian(
        &mut self,
        h: &mut [f64],
        req: &RigidRequest<'_>,
    ) -> Result<(), crate::Error> {
        let n = req.pos.len();
        if n == 0 || h.len() != n * n {
            return Ok(());
        }
        self.rebuild(req)?;
        let rank = self.rank;
        if rank == 0 {
            return Ok(());
        }
        if self.hess.len() < n * n {
            self.hess.resize(n * n, 0.0);
        }
        if self.he.len() < n * 6 {
            self.he.resize(n * 6, 0.0);
        }
        if self.sh.len() < 6 * n {
            self.sh.resize(6 * n, 0.0);
        }
        self.hess[..n * n].copy_from_slice(h);
        for k in 0..rank {
            for i in 0..n {
                self.he[i * 6 + k] = crate::vecops::dot_slice(
                    &self.hess[i * n..(i + 1) * n],
                    &self.basis[k * n..(k + 1) * n],
                );
            }
            for j in 0..n {
                let mut acc = crate::vecops::Acc::new();
                for i in 0..n {
                    acc.add_prod(weight(req, i) * self.basis[k * n + i], self.hess[i * n + j]);
                }
                self.sh[k * n + j] = acc.value();
            }
        }
        let mut she = [0.0; 36];
        for k in 0..rank {
            for q in 0..rank {
                she[k * 6 + q] = crate::vecops::dot_slice(
                    &self.sh[k * n..(k + 1) * n],
                    &self.basis[q * n..(q + 1) * n],
                );
            }
        }
        for i in 0..n {
            for j in 0..n {
                let mut acc = crate::vecops::Acc::from_value(self.hess[i * n + j]);
                let wj = weight(req, j);
                for k in 0..rank {
                    acc.sub_prod(self.he[i * 6 + k], wj * self.basis[k * n + j]);
                    acc.sub_prod(self.basis[k * n + i], self.sh[k * n + j]);
                }
                for k in 0..rank {
                    for q in 0..rank {
                        acc.add_prod(
                            self.basis[k * n + i] * she[k * 6 + q],
                            wj * self.basis[q * n + j],
                        );
                    }
                }
                h[i * n + j] = acc.value();
            }
        }
        Ok(())
    }
}
