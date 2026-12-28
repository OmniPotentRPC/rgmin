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

  if (RGMIN_ABI_VERSION_MAJOR /= 1_c_int32_t) stop 1
  if (RGMIN_ABI_VERSION_MINOR /= 83_c_int32_t) stop 2
  if (RGMIN_ABI_LAYOUT_REVISION /= 8_c_int32_t) stop 3
  if (RGMIN_CONTROL_REVISION7_SIZE /= 72_c_size_t) stop 4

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
end program test_abi
