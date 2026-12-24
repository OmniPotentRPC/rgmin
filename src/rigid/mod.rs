mod body;
mod superpose;

pub use body::{RigidMode, RigidRequest, RigidWorkspace, align_rigid};
pub(crate) use body::{
    project_chart, project_horizontal, project_out_rigid, project_out_rot_trans,
};
pub use superpose::{
    SuperpositionError, quaternion_from_spectrum, rigid_quaternion, rigid_rotation,
    rotation_about_origin,
};
