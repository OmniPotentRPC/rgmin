program test_highs
  use, intrinsic :: iso_c_binding
  use rgmin
  implicit none
  type(rgmin_control_t), target :: ctrl
  type(solver_handle) :: session
  integer(c_int32_t) :: status
  integer :: hits
  character(len=:), allocatable :: text
  integer(c_int32_t), target :: token

  hits = 0
  token = 5_c_int32_t
  ctrl = rgmin_control_default()
  call session%create(RGMIN_LBFGS, ctrl, 2_c_size_t, status)
  if (status /= RGMIN_SUCCESS) stop 1
  call session%set_highs_callback(status, on_highs, c_loc(token))
  if (status /= 1_c_int32_t) stop 2
  text = last_error_string()
  if (index(text, "highs") == 0) stop 3
  if (hits /= 0) stop 4
  call session%set_highs_callback(status)
  if (status /= 1_c_int32_t) stop 5
  call session%release()
  if (hits /= 0) stop 6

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
end program test_highs
