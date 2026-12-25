module rgmin_capnp
  use, intrinsic :: iso_c_binding
  use rgmin_ffi, only: rgmin_control_t
  implicit none
  private
  public :: rgmin_control_from_capnp

  interface
    function rgmin_control_from_capnp(bytes, nbytes, out) &
        bind(C, name="rgmin_control_from_capnp") result(fn_result)
      import :: c_ptr, c_size_t, c_int32_t
      type(c_ptr), value :: bytes
      integer(c_size_t), value :: nbytes
      type(c_ptr), value :: out
      integer(c_int32_t) :: fn_result
    end function rgmin_control_from_capnp
  end interface
end module rgmin_capnp
