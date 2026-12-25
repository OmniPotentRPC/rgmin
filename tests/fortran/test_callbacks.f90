program test_callbacks
  use, intrinsic :: iso_c_binding
  use rgmin
  implicit none
  real(c_double), target :: x(2)
  real(c_double), target :: inner_x(2)
  type(rgmin_control_t), target :: ctrl
  type(rgmin_control_t), target :: inner_ctrl
  type(rgmin_report_t), target :: report
  type(solver_handle) :: session
  integer(c_int32_t), target :: token
  integer(c_int32_t), target :: inner_token
  integer(c_int32_t) :: status
  integer :: outer_hits
  integer :: inner_hits
  integer :: fail_hits
  integer :: after
  real(c_double) :: held(2)
  character(len=:), allocatable :: text

  outer_hits = 0
  inner_hits = 0
  fail_hits = 0
  token = 17_c_int32_t
  inner_token = 29_c_int32_t
  x = [-1.2_c_double, 1.0_c_double]
  ctrl = rgmin_control_default()
  ctrl%maxiter = 4_c_size_t
  ctrl%gtol = 1.0e-12_c_double
  ctrl%istep = 0.1_c_double
  ctrl%memory = 4_c_size_t
  inner_ctrl = ctrl
  inner_ctrl%maxiter = 2_c_size_t
  call minimize(outer_eval, outer_grad, x, ctrl, RGMIN_LBFGS, report, status, c_loc(token))
  if (outer_hits < 2) stop 1
  if (inner_hits < 1) stop 2
  if (token /= 17_c_int32_t) stop 3
  if (status /= RGMIN_SUCCESS .and. status /= RGMIN_NOT_CONVERGED) stop 4

  x = [0.2_c_double, -0.3_c_double]
  ctrl%maxiter = 3_c_size_t
  call minimize(fail_eval, outer_grad, x, ctrl, RGMIN_LBFGS, report, status, c_loc(token))
  if (status /= RGMIN_INTERNAL_ERROR) stop 5
  if (fail_hits < 1) stop 6

  call session%create(RGMIN_LBFGS, ctrl, 2_c_size_t, status)
  if (status /= RGMIN_SUCCESS) stop 7
  after = outer_hits
  call session%step(outer_eval, outer_grad, x, report, status, c_loc(token))
  if (outer_hits <= after) stop 8
  after = outer_hits
  call session%release()
  if (outer_hits /= after) stop 9
  if (token /= 17_c_int32_t) stop 10

  call session%create(RGMIN_LBFGS, ctrl, 2_c_size_t, status)
  if (status /= RGMIN_SUCCESS) stop 11
  call session%move_from(session)
  after = outer_hits
  call session%step(outer_eval, outer_grad, x, report, status, c_loc(token))
  if (status /= RGMIN_SUCCESS .and. status /= RGMIN_NOT_CONVERGED) stop 12
  if (outer_hits <= after) stop 13
  if (token /= 17_c_int32_t) stop 14
  call session%release()
  call session%move_from(session)

  held = [0.4_c_double, 0.2_c_double]
  x = held
  call minimize(constraint_eval, outer_grad, x, ctrl, RGMIN_LBFGS, report, status, c_loc(token))
  if (status /= RGMIN_CONSTRAINT_ERROR) stop 15
  if (abs(x(1) - held(1)) > 0.0_c_double .or. abs(x(2) - held(2)) > 0.0_c_double) stop 16
  text = last_error_string()
  if (len(text) == 0) stop 17
  if (token /= 17_c_int32_t) stop 18

contains

  subroutine outer_eval(point, value, status, user)
    real(c_double), intent(in) :: point(:)
    real(c_double), intent(out) :: value
    integer(c_int32_t), intent(out) :: status
    type(c_ptr), intent(in) :: user
    integer(c_int32_t), pointer :: got
    real(c_double) :: gap
    type(rgmin_report_t) :: inner_report
    integer(c_int32_t) :: inner_status
    type(solver_handle) :: nested
    real(c_double) :: nested_x(2)
    type(rgmin_report_t) :: nested_report
    integer(c_int32_t) :: nested_status
    outer_hits = outer_hits + 1
    call c_f_pointer(user, got)
    if (.not. associated(got)) then
      status = RGMIN_INVALID_PARAMETER
      value = 0.0_c_double
      return
    end if
    if (got /= 17_c_int32_t) then
      status = RGMIN_INTERNAL_ERROR
      value = 0.0_c_double
      return
    end if
    if (outer_hits == 1) then
      inner_x = [0.4_c_double, 0.4_c_double]
      call minimize( &
        inner_eval, inner_grad, inner_x, inner_ctrl, RGMIN_LBFGS, &
        inner_report, inner_status, c_loc(inner_token))
      if (inner_status /= RGMIN_SUCCESS .and. inner_status /= RGMIN_NOT_CONVERGED) then
        status = inner_status
        value = 0.0_c_double
        return
      end if
      if (got /= 17_c_int32_t .or. inner_token /= 29_c_int32_t) then
        status = RGMIN_INTERNAL_ERROR
        value = 0.0_c_double
        return
      end if
      nested_x = [0.3_c_double, 0.2_c_double]
      call nested%create(RGMIN_LBFGS, inner_ctrl, 2_c_size_t, nested_status)
      if (nested_status /= RGMIN_SUCCESS) then
        status = nested_status
        value = 0.0_c_double
        return
      end if
      call nested%step( &
        inner_eval, inner_grad, nested_x, nested_report, nested_status, c_loc(inner_token))
      if (nested_status /= RGMIN_SUCCESS .or. nested_report%steps < 1_c_size_t) then
        status = RGMIN_INTERNAL_ERROR
        value = 0.0_c_double
        call nested%release()
        return
      end if
      call nested%release()
      if (got /= 17_c_int32_t .or. inner_token /= 29_c_int32_t) then
        status = RGMIN_INTERNAL_ERROR
        value = 0.0_c_double
        return
      end if
    end if
    gap = point(2) - point(1) * point(1)
    value = 100.0_c_double * gap * gap + (1.0_c_double - point(1))**2
    status = RGMIN_SUCCESS
  end subroutine outer_eval

  subroutine outer_grad(point, gradient, status, user)
    real(c_double), intent(in) :: point(:)
    real(c_double), intent(inout) :: gradient(:)
    integer(c_int32_t), intent(out) :: status
    type(c_ptr), intent(in) :: user
    integer(c_int32_t), pointer :: got
    real(c_double) :: gap
    call c_f_pointer(user, got)
    if (.not. associated(got)) then
      status = RGMIN_INVALID_PARAMETER
      return
    end if
    if (got /= 17_c_int32_t) then
      status = RGMIN_INTERNAL_ERROR
      return
    end if
    gap = point(2) - point(1) * point(1)
    gradient(1) = -400.0_c_double * point(1) * gap + 2.0_c_double * (point(1) - 1.0_c_double)
    gradient(2) = 200.0_c_double * gap
    status = RGMIN_SUCCESS
  end subroutine outer_grad

  subroutine inner_eval(point, value, status, user)
    real(c_double), intent(in) :: point(:)
    real(c_double), intent(out) :: value
    integer(c_int32_t), intent(out) :: status
    type(c_ptr), intent(in) :: user
    integer(c_int32_t), pointer :: got
    inner_hits = inner_hits + 1
    call c_f_pointer(user, got)
    if (.not. associated(got)) then
      status = RGMIN_INVALID_PARAMETER
      value = 0.0_c_double
      return
    end if
    if (got /= 29_c_int32_t) then
      status = RGMIN_INTERNAL_ERROR
      value = 0.0_c_double
      return
    end if
    value = point(1) * point(1) + point(2) * point(2)
    status = RGMIN_SUCCESS
  end subroutine inner_eval

  subroutine inner_grad(point, gradient, status, user)
    real(c_double), intent(in) :: point(:)
    real(c_double), intent(inout) :: gradient(:)
    integer(c_int32_t), intent(out) :: status
    type(c_ptr), intent(in) :: user
    integer(c_int32_t), pointer :: got
    call c_f_pointer(user, got)
    if (.not. associated(got)) then
      status = RGMIN_INVALID_PARAMETER
      return
    end if
    if (got /= 29_c_int32_t) then
      status = RGMIN_INTERNAL_ERROR
      return
    end if
    gradient(1) = 2.0_c_double * point(1)
    gradient(2) = 2.0_c_double * point(2)
    status = RGMIN_SUCCESS
  end subroutine inner_grad

  subroutine fail_eval(point, value, status, user)
    real(c_double), intent(in) :: point(:)
    real(c_double), intent(out) :: value
    integer(c_int32_t), intent(out) :: status
    type(c_ptr), intent(in) :: user
    integer(c_int32_t), pointer :: got
    fail_hits = fail_hits + 1
    value = 0.0_c_double
    call c_f_pointer(user, got)
    if (.not. associated(got)) then
      status = RGMIN_INVALID_PARAMETER
      return
    end if
    if (size(point) /= 2 .or. got /= 17_c_int32_t) then
      status = RGMIN_INVALID_PARAMETER
      return
    end if
    status = RGMIN_INTERNAL_ERROR
  end subroutine fail_eval

  subroutine constraint_eval(point, value, status, user)
    real(c_double), intent(in) :: point(:)
    real(c_double), intent(out) :: value
    integer(c_int32_t), intent(out) :: status
    type(c_ptr), intent(in) :: user
    integer(c_int32_t), pointer :: got
    value = 0.0_c_double
    call c_f_pointer(user, got)
    if (.not. associated(got) .or. got /= 17_c_int32_t .or. size(point) /= 2) then
      status = RGMIN_INVALID_PARAMETER
      return
    end if
    status = RGMIN_CONSTRAINT_ERROR
  end subroutine constraint_eval
end program test_callbacks
