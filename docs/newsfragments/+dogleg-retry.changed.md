Dogleg reuses the Hessian when it shrinks the trust radius at an unchanged
Cartesian point. Moving even one coordinate by a single bit or clearing the
evaluation cache forces a fresh Hessian. Call `forget_evaluation` when the
objective changes at fixed coordinates.
