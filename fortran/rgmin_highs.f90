submodule (rgmin) rgmin_highs
  implicit none
contains
  module procedure highs_funptr
    fun = c_funloc(highs_trampoline)
  end procedure highs_funptr

  module procedure c_string
    character(kind=c_char), pointer :: bytes(:)
    character(kind=c_char), pointer :: ch
    type(c_ptr) :: letter
    integer(c_intptr_t) :: addr
    integer :: n, i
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
      if (n >= 1048576) exit
    end do
    allocate(character(len=n) :: text)
    if (n == 0) return
    call c_f_pointer(raw, bytes, [n])
    do i = 1, n
      text(i:i) = bytes(i)
    end do
  end procedure c_string

  recursive subroutine highs_trampoline(kind, message, interrupt, user) &
      bind(C, name="rgmin_fortran_highs_trampoline")
    integer(c_int32_t), value :: kind
    type(c_ptr), value :: message
    integer(c_int32_t), intent(inout) :: interrupt
    type(c_ptr), value :: user
    type(rgmin_callbacks), pointer :: box
    character(len=:), allocatable :: text
    call c_f_pointer(user, box)
    if (.not. associated(box)) return
    if (.not. associated(box%highs)) return
    text = c_string(message)
    call box%highs(kind, text, interrupt, box%user)
  end subroutine highs_trampoline
end submodule rgmin_highs
