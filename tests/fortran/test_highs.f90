program test_highs
  use, intrinsic :: iso_c_binding
  use rgmin
  implicit none
  type(rgmin_control_t), target :: ctrl
  type(rgmin_report_t), target :: report
  type(solver_handle) :: session
  real(c_double), target :: point(2)
  integer(c_int32_t) :: status
  integer :: hits
  integer :: eval_hits
  character(len=:), allocatable :: text
  integer(c_int32_t), target :: token

  hits = 0
  eval_hits = 0
  token = 5_c_int32_t
  ctrl = rgmin_control_default()
  call session%create(RGMIN_LBFGS, ctrl, 2_c_size_t, status)
  if (status /= RGMIN_SUCCESS) stop 1
  call session%set_highs_callback(status, on_highs, c_loc(token))
  if (status /= 1_c_int32_t) stop 2
  text = last_error_string()
  if (index(text, "highs") == 0) stop 3
  if (hits /= 0) stop 4
  point = [0.2_c_double, -0.3_c_double]
  call session%step(step_eval, step_grad, point, report, status, c_loc(token))
  if (status /= RGMIN_SUCCESS .and. status /= RGMIN_NOT_CONVERGED) stop 5
  if (hits /= 0) stop 6
  if (eval_hits < 1) stop 7
  if (token /= 5_c_int32_t) stop 8
  call session%set_highs_callback(status)
  if (status /= 1_c_int32_t) stop 9
  call session%release()
  if (hits /= 0) stop 10
  if (.not. c_associated(callback_funptr("highs"))) stop 11

contains

  subroutine on_highs(kind, message, interrupt, user)
    integer(c_int32_t), intent(in) :: kind
    character(len=*), intent(in) :: message
    integer(c_int32_t), intent(out) :: interrupt
    type(c_ptr), intent(in) :: user
    integer(c_int32_t), pointer :: got
    hits = hits + 1
    interrupt = 0_c_int32_t
    call c_f_pointer(user, got)
    if (.not. associated(got)) interrupt = 1_c_int32_t
    if (kind /= kind) interrupt = 1_c_int32_t
    if (len(message) < 0) interrupt = 1_c_int32_t
  end subroutine on_highs

  subroutine step_eval(point, value, status, user)
    real(c_double), intent(in) :: point(:)
    real(c_double), intent(out) :: value
    integer(c_int32_t), intent(out) :: status
    type(c_ptr), intent(in) :: user
    integer(c_int32_t), pointer :: got
    eval_hits = eval_hits + 1
    call c_f_pointer(user, got)
    if (.not. associated(got) .or. got /= 5_c_int32_t .or. size(point) /= 2) then
      status = RGMIN_INVALID_PARAMETER
      value = 0.0_c_double
      return
    end if
    value = point(1) * point(1) + point(2) * point(2)
    status = RGMIN_SUCCESS
  end subroutine step_eval

  subroutine step_grad(point, gradient, status, user)
    real(c_double), intent(in) :: point(:)
    real(c_double), intent(inout) :: gradient(:)
    integer(c_int32_t), intent(out) :: status
    type(c_ptr), intent(in) :: user
    integer(c_int32_t), pointer :: got
    call c_f_pointer(user, got)
    if (.not. associated(got) .or. got /= 5_c_int32_t .or. size(point) /= 2 &
        .or. size(gradient) /= 2) then
      status = RGMIN_INVALID_PARAMETER
      return
    end if
    gradient(1) = 2.0_c_double * point(1)
    gradient(2) = 2.0_c_double * point(2)
    status = RGMIN_SUCCESS
  end subroutine step_grad
end program test_highs
