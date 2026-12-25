program test_assign
  use, intrinsic :: iso_c_binding
  use rgmin
  implicit none
  character(len=32) :: which
  type(rgmin_control_t), target :: ctrl
  integer(c_int32_t) :: status

  call get_command_argument(1, which)
  ctrl = rgmin_control_default()
  select case (trim(which))
  case ("solver-empty")
    block
      type(solver_handle) :: a, b
      b = a
    end block
  case ("solver-live")
    block
      type(solver_handle) :: a, b
      call a%create(RGMIN_LBFGS, ctrl, 2_c_size_t, status)
      if (status /= RGMIN_SUCCESS) stop 2
      b = a
    end block
  case ("constraints")
    block
      type(constraints_handle) :: a, b
      b = a
    end block
  case ("linesearch")
    block
      type(linesearch_handle) :: a, b
      b = a
    end block
  case ("lbfgs")
    block
      type(lbfgs_pairs_handle) :: a, b
      b = a
    end block
  case ("rigid")
    block
      type(rigid_workspace_handle) :: a, b
      b = a
    end block
  case ("manifold")
    block
      type(manifold_handle) :: a, b
      b = a
    end block
  case ("objective")
    block
      type(objective_handle) :: a, b
      b = a
    end block
  case default
    stop 3
  end select
  stop 4
end program test_assign
