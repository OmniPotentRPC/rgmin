program test_minimize
  use, intrinsic :: iso_c_binding
  use, intrinsic :: ieee_arithmetic, only: ieee_is_nan
  use rgmin
  implicit none
  real(c_double), target :: x(2)
  type(rgmin_control_t), target :: ctrl
  type(rgmin_report_t), target :: report
  type(solver_handle) :: session
  type(rgmin_callbacks), target :: box
  type(c_ptr) :: raw
  integer(c_int32_t) :: status
  integer(c_int32_t), target :: seen
  integer :: step

  x = [-1.2_c_double, 1.0_c_double]
  ctrl = rgmin_control_default()
  ctrl%maxiter = 200_c_size_t
  ctrl%gtol = 1.0e-10_c_double
  ctrl%istep = 0.1_c_double
  ctrl%memory = 10_c_size_t
  ctrl%maxmove = 0.0_c_double
  ctrl%noise_eps = 0.0_c_double
  ctrl%noise_c = 0.0_c_double
  ctrl%require_convergence = 0_c_int32_t
  ctrl%noise_eps_f = 0.0_c_double
  call minimize(rosen_eval, rosen_grad, x, ctrl, RGMIN_LBFGS, report, status)
  if (status /= RGMIN_SUCCESS) stop 1
  if (report%value >= 1.0e-6_c_double) stop 2
  if (abs(x(1) - 1.0_c_double) >= 1.0e-3_c_double) stop 3
  if (abs(x(2) - 1.0_c_double) >= 1.0e-3_c_double) stop 4

  x = [-1.2_c_double, 1.0_c_double]
  ctrl%maxiter = 1_c_size_t
  call session%create(RGMIN_LBFGS, ctrl, 2_c_size_t, status)
  if (status /= RGMIN_SUCCESS) stop 5
  do step = 1, 200
    call session%step(rosen_eval, rosen_grad, x, report, status)
    if (status /= RGMIN_SUCCESS) stop 6
    if (abs(x(1) - 1.0_c_double) < 1.0e-3_c_double .and. &
        abs(x(2) - 1.0_c_double) < 1.0e-3_c_double) exit
  end do
  if (step > 200) stop 7
  if (report%value >= 1.0e-6_c_double) stop 8
  call session%release()

  ctrl = rgmin_control_default()
  if (c_associated(ctrl%observer) .or. c_associated(ctrl%observer_user)) stop 9
  ctrl%maxiter = 200_c_size_t
  ctrl%gtol = 1.0e-10_c_double
  ctrl%istep = 0.1_c_double
  seen = 0_c_int32_t
  call set_observer(ctrl, box, on_step, c_loc(seen))
  if (.not. c_associated(ctrl%observer)) stop 10
  x = [-1.2_c_double, 1.0_c_double]
  call minimize(rosen_eval, rosen_grad, x, ctrl, RGMIN_LBFGS, report, status)
  if (report%stop /= RGMIN_STOP_OBSERVER .and. status /= RGMIN_SUCCESS) stop 11
  if (report%stop /= RGMIN_STOP_OBSERVER) stop 12
  if (seen /= 2_c_int32_t) stop 13
  call set_observer(ctrl, box)
  if (c_associated(ctrl%observer) .or. c_associated(ctrl%observer_user)) stop 14

  x = [-1.2_c_double, 1.0_c_double]
  call minimize(rosen_eval, rosen_grad, x, ctrl, RGMIN_MDMIN, report, status)
  if (status /= RGMIN_SUCCESS) stop 15
  if (report%value >= 24.2_c_double) stop 16

  raw = rgmin_solver_create(RGMIN_FIRE, c_loc(ctrl), 3_c_size_t)
  if (.not. c_associated(raw)) stop 17
  status = rgmin_solver_set_fire_config(raw, 0.1_c_double, 1.0_c_double, 5_c_size_t, &
    1.1_c_double, 0.5_c_double, 0.0_c_double, 0.99_c_double)
  if (status /= 0_c_int32_t) stop 18
  status = rgmin_solver_set_fire_config(raw, -0.1_c_double, 1.0_c_double, 5_c_size_t, &
    1.1_c_double, 0.5_c_double, 0.0_c_double, 0.99_c_double)
  if (status /= 1_c_int32_t) stop 19
  status = rgmin_solver_set_cell_block(raw, 3_c_size_t, 0.01_c_double)
  if (status /= RGMIN_SUCCESS) stop 20
  status = rgmin_solver_set_cell_block(raw, 2_c_size_t, 0.01_c_double)
  if (status /= RGMIN_INVALID_PARAMETER) stop 21
  call rgmin_solver_free(raw)

contains

  subroutine on_step(iteration, x, value, grad_norm, step_length, action, user)
    integer(c_size_t), intent(in) :: iteration
    real(c_double), intent(in) :: x(:)
    real(c_double), intent(in) :: value
    real(c_double), intent(in) :: grad_norm
    real(c_double), intent(in) :: step_length
    integer(c_int32_t), intent(out) :: action
    type(c_ptr), intent(in) :: user
    integer(c_int32_t), pointer :: count
    action = RGMIN_OBSERVER_CONTINUE
    if (size(x) /= 2 .or. value < 0.0_c_double .or. iteration > 1000_c_size_t) then
      action = RGMIN_OBSERVER_STOP
      return
    end if
    if (ieee_is_nan(grad_norm) .or. step_length < 0.0_c_double) then
      action = RGMIN_OBSERVER_STOP
      return
    end if
    call c_f_pointer(user, count)
    count = count + 1_c_int32_t
    if (count >= 2_c_int32_t) action = RGMIN_OBSERVER_STOP
  end subroutine on_step

  subroutine rosen_eval(x, value, status, user)
    real(c_double), intent(in) :: x(:)
    real(c_double), intent(out) :: value
    integer(c_int32_t), intent(out) :: status
    type(c_ptr), intent(in) :: user
    real(c_double) :: gap
    if (size(x) /= 2) then
      status = RGMIN_INVALID_PARAMETER
      value = 0.0_c_double
      return
    end if
    if (c_associated(user)) then
      status = RGMIN_INVALID_PARAMETER
      value = 0.0_c_double
      return
    end if
    gap = x(2) - x(1) * x(1)
    value = 100.0_c_double * gap * gap + (1.0_c_double - x(1))**2
    status = RGMIN_SUCCESS
  end subroutine rosen_eval

  subroutine rosen_grad(x, gradient, status, user)
    real(c_double), intent(in) :: x(:)
    real(c_double), intent(inout) :: gradient(:)
    integer(c_int32_t), intent(out) :: status
    type(c_ptr), intent(in) :: user
    real(c_double) :: gap
    if (size(x) /= 2 .or. size(gradient) /= 2) then
      status = RGMIN_INVALID_PARAMETER
      return
    end if
    if (c_associated(user)) then
      status = RGMIN_INVALID_PARAMETER
      return
    end if
    gap = x(2) - x(1) * x(1)
    gradient(1) = -400.0_c_double * x(1) * gap + 2.0_c_double * (x(1) - 1.0_c_double)
    gradient(2) = 200.0_c_double * gap
    status = RGMIN_SUCCESS
  end subroutine rosen_grad
end program test_minimize
