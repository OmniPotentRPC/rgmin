program test_abi
  use, intrinsic :: iso_c_binding
  use rgmin
  implicit none
  type(rgmin_abi_stamp_t), target :: stamp
  type(rgmin_abi_stamp_t), target :: bad
  type(eindir_abi_stamp_t) :: embedded
  character(len=:), allocatable :: text
  character(len=32) :: release
  integer(c_int32_t) :: compatible
  integer(c_size_t), target :: points, corners
  real(c_double), target :: radius, z(2), w(2)

  if (RGMIN_ABI_VERSION_MAJOR /= 1_c_int32_t) stop 1
  if (RGMIN_ABI_VERSION_MINOR /= 87_c_int32_t) stop 2
  if (RGMIN_ABI_LAYOUT_REVISION /= 8_c_int32_t) stop 3
  if (RGMIN_CONTROL_REVISION7_SIZE /= 72_c_size_t) stop 4

  compatible = rgmin_ccd_layout(2_c_size_t, 0.0_c_double, 1_c_int32_t, c_loc(points), c_loc(corners), c_loc(radius))
  if (compatible /= RGMIN_SUCCESS .or. points /= 9 .or. corners /= 4) stop 51
  compatible = rgmin_ccd_point(2_c_size_t, radius, 1_c_int32_t, 3_c_size_t, c_loc(z), size(z, kind=c_size_t))
  if (compatible /= RGMIN_SUCCESS) stop 52
  if (transfer(z(1), 0_c_int64_t) /= 0_c_int64_t .or. &
      transfer(z(2), 0_c_int64_t) /= transfer(2.0_c_double, 0_c_int64_t)) stop 53

  compatible = rgmin_legendre_rule(2_c_size_t, 1_c_int32_t, c_loc(z), c_loc(w), size(z, kind=c_size_t))
  if (compatible /= RGMIN_SUCCESS) stop 56
  if (any(transfer(z, [0_c_int64_t]) /= transfer([-1.0_c_double, 1.0_c_double], [0_c_int64_t]))) stop 57
  if (any(transfer(w, [0_c_int64_t]) /= transfer(1.0_c_double, 0_c_int64_t))) stop 58

  z = [3.0_c_double, 4.0_c_double]
  compatible = rgmin_solver_unresolved_curvature(c_null_ptr, c_loc(z(1)), c_loc(z(2)), c_null_ptr)
  if (compatible /= 0_c_int32_t) stop 54
  if (nint(z(1)) /= 3 .or. nint(z(2)) /= 4) stop 55

  stamp = rgmin_abi_stamp()
  if (int(stamp%abi_major, c_int32_t) /= RGMIN_ABI_VERSION_MAJOR) stop 7
  if (int(stamp%abi_minor, c_int32_t) /= RGMIN_ABI_VERSION_MINOR) stop 8
  if (int(stamp%layout_revision, c_int32_t) /= RGMIN_ABI_LAYOUT_REVISION) stop 9
  compatible = rgmin_abi_compatible(c_loc(stamp))
  if (compatible == 0_c_int32_t) stop 10

  bad = stamp
  bad%abi_major = 9_c_int16_t
  compatible = rgmin_abi_compatible(c_loc(bad))
  if (compatible /= 0_c_int32_t) stop 11

  bad = stamp
  bad%abi_minor = 0_c_int16_t
  compatible = rgmin_abi_compatible(c_loc(bad))
  if (compatible == 0_c_int32_t) stop 12

  bad = stamp
  bad%layout_revision = 1_c_int16_t
  compatible = rgmin_abi_compatible(c_loc(bad))
  if (compatible /= 0_c_int32_t) stop 13

  text = version_string()
  write (release, "(i0,a,i0,a,i0)") RGMIN_H_MAJOR, ".", RGMIN_H_MINOR, ".", RGMIN_H_PATCH
  if (text /= trim(release)) stop 14

  embedded = eindir_core_abi_stamp()
  if (embedded%abi_major /= 1_c_int32_t) stop 15
  if (embedded%dlpack_major /= 1_c_int32_t) stop 16
  if (c_sizeof(embedded) /= 48_c_size_t) stop 17
  call check_lattice()

contains

  subroutine check_lattice()
    type(rgmin_precon_t), target :: p
    type(rgmin_control_t), target :: ctrl
    type(c_ptr) :: solver
    integer(c_int32_t), target :: numbers(2)
    integer(c_int32_t) :: status
    real(c_double), target :: cell(3, 3), x(3, 2), h(6, 6)

    ! The bond lies along x only after crossing the skew lattice vector.
    cell = 0.0_c_double
    cell(:, 1) = [4.0_c_double, 1.0_c_double, 0.0_c_double]
    x(:, 1) = 0.0_c_double
    x(:, 2) = [3.26_c_double, 1.0_c_double, 0.0_c_double]
    numbers = 1_c_int32_t
    call rgmin_precon_init(c_loc(p), RGMIN_PRECON_LINDH)
    p%numbers = c_loc(numbers)
    p%natoms = 2_c_size_t
    ctrl = rgmin_control_default()
    solver = rgmin_solver_create(RGMIN_LBFGS, c_loc(ctrl), size(x, kind=c_size_t))
    if (.not. c_associated(solver)) stop 61
    status = rgmin_solver_set_precon_lattice(solver, c_loc(p), c_loc(cell))
    call rgmin_solver_free(solver)
    if (status /= RGMIN_SUCCESS) stop 62
    status = rgmin_precon_hessian(c_loc(p), c_loc(cell), c_loc(x), size(x, kind=c_size_t), c_loc(h))
    if (status /= RGMIN_SUCCESS) stop 63
    if (.not. (h(1, 1) > 0.0_c_double .and. h(1, 4) < 0.0_c_double)) stop 64
    if (any(abs(h - transpose(h)) > 0.0_c_double)) stop 65
    if (any(abs(h(:, 1:3) + h(:, 4:6)) > 0.0_c_double)) stop 66
    if (any(abs(h(:, 2:3)) > 0.0_c_double)) stop 67

    ! Conflicting cells must leave the output untouched.
    p%cell(1) = 4.0_c_double
    h = -1.0_c_double
    status = rgmin_precon_hessian(c_loc(p), c_loc(cell), c_loc(x), size(x, kind=c_size_t), c_loc(h))
    if (status == RGMIN_SUCCESS .or. any(abs(h + 1.0_c_double) > 0.0_c_double)) stop 68
  end subroutine check_lattice
end program test_abi
