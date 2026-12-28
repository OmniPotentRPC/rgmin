program test_eindir
  use, intrinsic :: iso_c_binding
  use rgmin
  implicit none
  type(rgmin_callbacks), target :: box
  type(eindir_abi_stamp_t), target :: stamp
  type(eindir_abi_stamp_t), target :: newer
  type(rgmin_control_t), target :: ctrl
  type(rgmin_report_t), target :: report
  type(objective_handle) :: owned
  real(c_double), target :: x(2)
  real(c_double), target :: low(2)
  real(c_double), target :: high(2)
  integer(c_int32_t), target :: hits
  integer(c_int32_t) :: status
  type(c_ptr) :: objective
  type(c_ptr) :: tensor
  type(c_ptr) :: low_tensor
  type(c_ptr) :: high_tensor
  character(len=:), allocatable :: family
  real(c_double), parameter :: tol = 1.0e-3_c_double

  family = borrowed_text(eindir_core_abi_family())
  if (family /= "eindir.objective") stop 1
  if (len(borrowed_text(eindir_core_version())) == 0) stop 2
  stamp = eindir_core_abi_stamp()
  if (stamp%abi_major /= 1_c_int32_t) stop 3
  newer = stamp
  newer%abi_major = stamp%abi_major + 1_c_int32_t
  if (eindir_core_abi_compatible(c_loc(stamp)) == 0_c_int32_t) stop 4
  if (eindir_core_abi_compatible(c_loc(newer)) /= 0_c_int32_t) stop 5
  low = -2.0_c_double
  high = 2.0_c_double
  hits = 0_c_int32_t
  box%eval => rosen_eval
  box%grad => rosen_grad
  box%user = c_loc(hits)
  box%failed = RGMIN_SUCCESS
  low_tensor = rgmin_tensor_borrow_cpu_f64(c_loc(low), 2_c_size_t)
  high_tensor = rgmin_tensor_borrow_cpu_f64(c_loc(high), 2_c_size_t)
  if (.not. c_associated(low_tensor) .or. .not. c_associated(high_tensor)) stop 6
  objective = eindir_objective_new( &
    2_c_size_t, low_tensor, high_tensor, &
    callback_funptr("eval"), callback_funptr("grad"), c_loc(box), c_null_funptr)
  call rgmin_tensor_free(low_tensor)
  call rgmin_tensor_free(high_tensor)
  if (.not. c_associated(objective)) stop 7
  if (eindir_objective_dim(objective) /= 2_c_size_t) stop 8
  if (eindir_objective_has_grad(objective) == 0_c_int32_t) stop 9
  x = [-1.2_c_double, 1.0_c_double]
  ctrl = rgmin_control_default()
  ctrl%maxiter = 2000_c_size_t
  ctrl%gtol = 1.0e-8_c_double
  tensor = rgmin_tensor_borrow_cpu_f64(c_loc(x), 2_c_size_t)
  if (.not. c_associated(tensor)) stop 10
  status = rgmin_minimize_eindir( &
    objective, c_loc(stamp), tensor, c_loc(ctrl), RGMIN_LBFGS, c_loc(report))
  call rgmin_tensor_free(tensor)
  if (status /= RGMIN_SUCCESS) stop 11
  if (abs(x(1) - 1.0_c_double) > tol) stop 12
  if (abs(x(2) - 1.0_c_double) > tol) stop 13
  if (hits < 1_c_int32_t) stop 14
  if (box%failed /= RGMIN_SUCCESS) stop 15
  call owned%adopt(objective)
  call owned%release()
  write(*, "(a,1x,es12.4,1x,es12.4,1x,i0)") "PASS eindir", x(1), x(2), hits

contains

  subroutine rosen_eval(point, value, status, user)
    real(c_double), intent(in) :: point(:)
    real(c_double), intent(out) :: value
    integer(c_int32_t), intent(out) :: status
    type(c_ptr), intent(in) :: user
    integer(c_int32_t), pointer :: got
    real(c_double) :: gap
    call c_f_pointer(user, got)
    if (.not. associated(got) .or. size(point) /= 2) then
      status = RGMIN_INVALID_PARAMETER
      value = 0.0_c_double
      return
    end if
    got = got + 1_c_int32_t
    gap = point(2) - point(1) * point(1)
    value = 100.0_c_double * gap * gap + (1.0_c_double - point(1))**2
    status = RGMIN_SUCCESS
  end subroutine rosen_eval

  subroutine rosen_grad(point, gradient, status, user)
    real(c_double), intent(in) :: point(:)
    real(c_double), intent(inout) :: gradient(:)
    integer(c_int32_t), intent(out) :: status
    type(c_ptr), intent(in) :: user
    integer(c_int32_t), pointer :: got
    real(c_double) :: gap
    call c_f_pointer(user, got)
    if (.not. associated(got) .or. size(point) /= 2 .or. size(gradient) /= 2) then
      status = RGMIN_INVALID_PARAMETER
      return
    end if
    gap = point(2) - point(1) * point(1)
    gradient(1) = -400.0_c_double * point(1) * gap + 2.0_c_double * (point(1) - 1.0_c_double)
    gradient(2) = 200.0_c_double * gap
    status = RGMIN_SUCCESS
  end subroutine rosen_grad

  function borrowed_text(raw) result(text)
    type(c_ptr), intent(in) :: raw
    character(len=:), allocatable :: text
    character(kind=c_char), pointer :: bytes(:)
    character(kind=c_char), pointer :: ch
    type(c_ptr) :: letter
    integer(c_intptr_t) :: addr
    integer :: n
    integer :: i
    if (.not. c_associated(raw)) then
      text = ""
      return
    end if
    n = 0
    addr = transfer(raw, addr)
    do
      letter = transfer(addr, letter)
      call c_f_pointer(letter, ch)
      if (ch == c_null_char) exit
      n = n + 1
      addr = addr + 1_c_intptr_t
      if (n >= 4096) exit
    end do
    allocate(character(len=n) :: text)
    if (n == 0) return
    call c_f_pointer(raw, bytes, [n])
    do i = 1, n
      text(i:i) = bytes(i)
    end do
  end function borrowed_text
end program test_eindir
