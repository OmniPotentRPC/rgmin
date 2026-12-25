program test_minimize
  use, intrinsic :: iso_c_binding
  use rgmin
  implicit none
  real(c_double), target :: x(2)
  type(rgmin_control_t), target :: ctrl
  type(rgmin_report_t), target :: report
  type(solver_handle) :: session
  integer(c_int32_t) :: status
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

contains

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
