program test_handles
  use, intrinsic :: iso_c_binding
  use rgmin
  implicit none
  type(rgmin_control_t), target :: ctrl
  integer(c_int32_t) :: status
  integer :: kept_hits

  kept_hits = 0
  ctrl = rgmin_control_default()
  call once(ctrl)
  call pairs_and_rigid()
  call empty_frees()
  call empty_pair_queries()
  call failed_recreate(ctrl)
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

  subroutine failed_recreate(ctrl)
    type(rgmin_control_t), intent(in) :: ctrl
    type(rgmin_control_t), target :: local
    type(solver_handle) :: session
    type(lbfgs_pairs_handle) :: pairs
    type(rgmin_report_t) :: report
    real(c_double) :: x(2)
    real(c_double) :: s(4)
    real(c_double) :: y(4)
    integer(c_int32_t) :: status
    integer(c_int32_t) :: stored
    integer(c_size_t) :: nkept
    kept_hits = 0
    local = ctrl
    local%maxiter = 4_c_size_t
    local%gtol = 1.0e-12_c_double
    local%istep = 0.1_c_double
    local%memory = 4_c_size_t
    call session%create(RGMIN_LBFGS, local, 2_c_size_t, status)
    if (status /= RGMIN_SUCCESS) stop 5
    call session%create(RGMIN_LBFGS, local, 0_c_size_t, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 6
    x = [0.2_c_double, 0.3_c_double]
    call session%step(keep_eval, keep_grad, x, report, status)
    if (status /= RGMIN_SUCCESS .and. status /= RGMIN_NOT_CONVERGED) stop 7
    if (kept_hits < 1) stop 8
    call session%release()
    s = 0.0_c_double
    y = 0.0_c_double
    s(1) = 1.0_c_double
    y(1) = 1.0_c_double
    call pairs%create(4_c_size_t, 3_c_size_t, status)
    if (status /= RGMIN_SUCCESS) stop 9
    call pairs%push(s, y, stored, status)
    if (status /= RGMIN_SUCCESS .or. stored /= 1_c_int32_t) stop 11
    call pairs%count(nkept, status)
    if (status /= RGMIN_SUCCESS .or. nkept /= 1_c_size_t) stop 12
    call pairs%create(0_c_size_t, 3_c_size_t, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 10
    call pairs%count(nkept, status)
    if (status /= RGMIN_SUCCESS .or. nkept /= 1_c_size_t) stop 13
    call pairs%push(s, y, stored, status)
    if (status /= RGMIN_SUCCESS .or. stored /= 1_c_int32_t) stop 14
    call pairs%count(nkept, status)
    if (status /= RGMIN_SUCCESS .or. nkept /= 2_c_size_t) stop 15
    call pairs%release()
  end subroutine failed_recreate

  subroutine empty_pair_queries()
    type(lbfgs_pairs_handle) :: pairs
    real(c_double) :: s(4)
    real(c_double) :: y(4)
    integer(c_int32_t) :: status
    integer(c_int32_t) :: stored
    integer(c_size_t) :: nkept
    s = 1.0_c_double
    y = 1.0_c_double
    call pairs%count(nkept, status)
    if (status /= RGMIN_INVALID_PARAMETER .or. nkept /= 0_c_size_t) stop 16
    call pairs%push(s, y, stored, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 17
    call pairs%release()
    call pairs%count(nkept, status)
    if (status /= RGMIN_INVALID_PARAMETER .or. nkept /= 0_c_size_t) stop 18
    call pairs%push(s, y, stored, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 19
  end subroutine empty_pair_queries

  subroutine keep_eval(point, value, stat, user)
    real(c_double), intent(in) :: point(:)
    real(c_double), intent(out) :: value
    integer(c_int32_t), intent(out) :: stat
    type(c_ptr), intent(in) :: user
    kept_hits = kept_hits + 1
    value = point(1) * point(1) + point(2) * point(2)
    stat = RGMIN_SUCCESS
    if (c_associated(user)) stat = RGMIN_SUCCESS
  end subroutine keep_eval

  subroutine keep_grad(point, gradient, stat, user)
    real(c_double), intent(in) :: point(:)
    real(c_double), intent(inout) :: gradient(:)
    integer(c_int32_t), intent(out) :: stat
    type(c_ptr), intent(in) :: user
    gradient(1) = 2.0_c_double * point(1)
    gradient(2) = 2.0_c_double * point(2)
    stat = RGMIN_SUCCESS
    if (size(point) < 1 .or. c_associated(user)) stat = RGMIN_SUCCESS
  end subroutine keep_grad
end program test_handles
