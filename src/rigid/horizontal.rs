/// eOn `projectOutRotTrans`. Unit-mass Eckart, translation and rotation.
pub(crate) fn project_out_rot_trans(vec: &mut Array1<f64>, pos: ArrayView1<f64>) {
    let _ = project_horizontal(vec, pos, None, true);
}

/// [`RigidWorkspace::project`] with a workspace of this thread.
///
/// A mass table that does not fit leaves `vec` unchanged and returns
/// [`crate::Error::MassCount`].
pub(crate) fn project_out_rigid(
    vec: &mut Array1<f64>,
    req: &RigidRequest<'_>,
    axis: Option<[f64; 3]>,
) -> Result<(), crate::Error> {
    let Some(vs) = vec.as_slice_mut() else {
        return Ok(());
    };
    thread_local! {
        static WS: RefCell<RigidWorkspace> = RefCell::new(RigidWorkspace::new());
    }
    WS.with(|ws| {
        let mut ws = ws.borrow_mut();
        // The workspace is reused. Clearing the axis here stops one call
        // from keeping a rotation the next call did not name.
        ws.set_kept_rotation(axis);
        ws.project(vs, req)
    })
}

/// Horizontal space of `R^{3N}/SE(3)` or `R^{3N}/T(3)`.
///
/// `rotate` true removes translations and rotations. `rotate` false removes
/// translations only and keeps rotations. Masses, when present, select the
/// mass metric. A Cartesian force should pass `None`. A table whose length
/// is not the atom count leaves `vec` unchanged and returns
/// [`crate::Error::MassCount`].
pub(crate) fn project_horizontal(
    vec: &mut Array1<f64>,
    pos: ArrayView1<f64>,
    masses: Option<&[f64]>,
    rotate: bool,
) -> Result<(), crate::Error> {
    let Some(ps) = pos.as_slice() else {
        return Ok(());
    };
    let mut req = RigidRequest::cartesian(
        ps,
        if rotate {
            RigidMode::TranslationRotation
        } else {
            RigidMode::Translation
        },
    );
    req.masses = masses;
    req.mass_metric = masses.is_some();
    project_out_rigid(vec, &req, None)
}

/// Eckart projection in the chart `q_i = sqrt(m_i) x_i`.
///
/// A translation is `sqrt(m_i) d` and a rotation is `w × q_i`. The product
/// stays Euclidean, so the mass metric stays off. `rotate` false keeps
/// rotations, which is the periodic cell. A table whose length is not the
/// atom count leaves `vec` unchanged and returns [`crate::Error::MassCount`].
/// `None` is unit mass.
pub(crate) fn project_chart(
    vec: &mut Array1<f64>,
    pos: ArrayView1<f64>,
    masses: Option<&[f64]>,
    rotate: bool,
) -> Result<(), crate::Error> {
    let Some(ps) = pos.as_slice() else {
        return Ok(());
    };
    let mut req = RigidRequest::cartesian(
        ps,
        if rotate {
            RigidMode::TranslationRotation
        } else {
            RigidMode::Translation
        },
    );
    req.masses = masses;
    req.mass_weighted_coords = true;
    req.mass_metric = false;
    project_out_rigid(vec, &req, None)
}
