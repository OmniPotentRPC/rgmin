program test_handles
  use, intrinsic :: iso_c_binding
  use rgmin
  implicit none
  type(rgmin_control_t), target :: ctrl
  integer(c_int32_t) :: status

  ctrl = rgmin_control_default()
  call once(ctrl)
  call pairs_and_rigid()
  call empty_frees()
  status = RGMIN_SUCCESS
  if (status /= RGMIN_SUCCESS) stop 1

contains

  subroutine once(ctrl)
    type(rgmin_control_t), intent(in) :: ctrl
    type(solver_handle) :: first
    type(solver_handle) :: second
    integer(c_int32_t) :: status
    call first%create(RGMIN_LBFGS, ctrl, 2_c_size_t, status)
    if (status /= RGMIN_SUCCESS) stop 2
    call second%move_from(first)
    call first%release()
    call second%release()
    call second%release()
  end subroutine once

  subroutine pairs_and_rigid()
    type(lbfgs_pairs_handle) :: pairs
    type(lbfgs_pairs_handle) :: moved
    type(rigid_workspace_handle) :: rigid
    integer(c_int32_t) :: status
    call pairs%create(4_c_size_t, 3_c_size_t, status)
    if (status /= RGMIN_SUCCESS) stop 3
    call moved%move_from(pairs)
    call moved%release()
    call rigid%create(status)
    if (status /= RGMIN_SUCCESS) stop 4
    call rigid%release()
  end subroutine pairs_and_rigid

  subroutine empty_frees()
    type(solver_handle) :: solver
    type(constraints_handle) :: constraints
    type(linesearch_handle) :: linesearch
    type(lbfgs_pairs_handle) :: pairs
    type(rigid_workspace_handle) :: rigid
    type(manifold_handle) :: manifold
    type(objective_handle) :: objective
    call solver%release()
    call constraints%release()
    call linesearch%release()
    call pairs%release()
    call rigid%release()
    call manifold%release()
    call objective%release()
    call solver%adopt(c_null_ptr)
    call objective%adopt(c_null_ptr)
    call manifold%adopt(c_null_ptr)
  end subroutine empty_frees
end program test_handles
