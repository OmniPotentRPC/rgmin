program test_errors
  use, intrinsic :: iso_c_binding
  use rgmin
  implicit none
  real(c_double), target :: x(2)
  real(c_double), target :: none(0)
  type(rgmin_control_t), target :: ctrl
  type(rgmin_report_t), target :: report
  type(c_ptr) :: tensor
  integer(c_int32_t) :: status
  integer(c_int32_t) :: sentinel
  character(len=:), allocatable :: text
  type(solver_handle) :: empty

  x = [0.0_c_double, 0.0_c_double]
  ctrl = rgmin_control_default()
  report%value = -1.0_c_double
  tensor = rgmin_tensor_borrow_cpu_f64(c_loc(x), 2_c_size_t)
  if (.not. c_associated(tensor)) stop 1

  status = rgmin_minimize( &
    c_null_funptr, c_funloc(dummy_grad), c_null_ptr, tensor, c_loc(ctrl), &
    RGMIN_LBFGS, c_loc(report))
  if (status /= RGMIN_INVALID_PARAMETER) stop 2
  text = last_error_string()
  if (index(text, "eval") == 0) stop 3

  status = rgmin_minimize( &
    c_funloc(dummy_eval), c_null_funptr, c_null_ptr, tensor, c_loc(ctrl), &
    RGMIN_LBFGS, c_loc(report))
  if (status /= RGMIN_INVALID_PARAMETER) stop 4
  text = last_error_string()
  if (index(text, "grad") == 0) stop 5

  status = rgmin_minimize( &
    c_funloc(dummy_eval), c_funloc(dummy_grad), c_null_ptr, tensor, c_null_ptr, &
    RGMIN_LBFGS, c_loc(report))
  if (status /= RGMIN_INVALID_PARAMETER) stop 6
  text = last_error_string()
  if (len(text) == 0) stop 7

  status = rgmin_minimize( &
    c_funloc(dummy_eval), c_funloc(dummy_grad), c_null_ptr, c_null_ptr, c_loc(ctrl), &
    RGMIN_LBFGS, c_loc(report))
  if (status /= RGMIN_INVALID_PARAMETER) stop 8
  text = last_error_string()
  if (index(text, "null") == 0 .and. index(text, "NULL") == 0) stop 9

  status = rgmin_solver_step( &
    c_null_ptr, c_funloc(dummy_eval), c_funloc(dummy_grad), c_null_ptr, tensor, c_loc(report))
  if (status /= RGMIN_INVALID_PARAMETER) stop 10
  text = last_error_string()
  if (index(text, "null") == 0 .and. index(text, "NULL") == 0) stop 11

  sentinel = 17_c_int32_t
  status = rgmin_control_init(c_null_ptr, c_sizeof(ctrl))
  if (status /= RGMIN_INVALID_PARAMETER) stop 12
  status = rgmin_control_init(c_loc(ctrl), 3_c_size_t)
  if (status /= RGMIN_INVALID_PARAMETER) stop 13
  text = last_error_string()
  if (len(text) == 0) stop 14

  call rgmin_solver_free(c_null_ptr)
  call rgmin_constraints_free(c_null_ptr)
  call rgmin_linesearch_free(c_null_ptr)
  call rgmin_lbfgs_pairs_free(c_null_ptr)
  call rgmin_rigid_workspace_free(c_null_ptr)
  call rgmin_manifold_free(c_null_ptr)
  call eindir_objective_free(c_null_ptr)
  call empty%release()
  if (sentinel /= 17_c_int32_t) stop 15

  call minimize(c_null_funptr, c_null_funptr, none, ctrl, RGMIN_LBFGS, report, status)
  if (status /= RGMIN_INVALID_PARAMETER) stop 16
  text = last_error_string()
  if (index(text, "empty") == 0) stop 17

  call rgmin_tensor_free(tensor)
  call rgmin_tensor_free(c_null_ptr)

contains

  function dummy_eval(user, x, value_out) bind(C) result(status)
    type(c_ptr), value :: user
    type(c_ptr), value :: x
    real(c_double), intent(out) :: value_out
    integer(c_int32_t) :: status
    value_out = 0.0_c_double
    status = RGMIN_SUCCESS
    if (.not. c_associated(user) .and. .not. c_associated(x)) status = RGMIN_SUCCESS
  end function dummy_eval

  function dummy_grad(user, x, grad_out) bind(C) result(status)
    type(c_ptr), value :: user
    type(c_ptr), value :: x
    type(c_ptr), value :: grad_out
    integer(c_int32_t) :: status
    status = RGMIN_SUCCESS
    if (.not. c_associated(user) .and. .not. c_associated(x) .and. .not. c_associated(grad_out)) then
      status = RGMIN_SUCCESS
    end if
  end function dummy_grad
end program test_errors
