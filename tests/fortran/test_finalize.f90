program test_finalize
  use, intrinsic :: iso_c_binding
  use rgmin
  implicit none

  interface
    function free_counter_solver() bind(C, name="free_counter_solver") result(n)
      import :: c_int
      integer(c_int) :: n
    end function free_counter_solver
    function free_counter_lbfgs() bind(C, name="free_counter_lbfgs") result(n)
      import :: c_int
      integer(c_int) :: n
    end function free_counter_lbfgs
    function free_counter_rigid() bind(C, name="free_counter_rigid") result(n)
      import :: c_int
      integer(c_int) :: n
    end function free_counter_rigid
    function free_counter_constraints() bind(C, name="free_counter_constraints") result(n)
      import :: c_int
      integer(c_int) :: n
    end function free_counter_constraints
    function free_counter_linesearch() bind(C, name="free_counter_linesearch") result(n)
      import :: c_int
      integer(c_int) :: n
    end function free_counter_linesearch
    function free_counter_manifold() bind(C, name="free_counter_manifold") result(n)
      import :: c_int
      integer(c_int) :: n
    end function free_counter_manifold
    function free_counter_objective() bind(C, name="free_counter_objective") result(n)
      import :: c_int
      integer(c_int) :: n
    end function free_counter_objective
  end interface

  call scalar_scope()
  if (free_counter_solver() /= 1) stop 1
  call rank1_scope()
  if (free_counter_solver() /= 4) stop 2
  call rank2_scope()
  if (free_counter_solver() /= 8) stop 3
  call partial_scope()
  if (free_counter_solver() /= 9) stop 4
  call other_handles_scope()
  if (free_counter_lbfgs() /= 2) stop 5
  if (free_counter_rigid() /= 3) stop 6
  call adopted_scope()
  if (free_counter_constraints() /= 2) stop 10
  if (free_counter_linesearch() /= 2) stop 11
  if (free_counter_manifold() /= 2) stop 12
  if (free_counter_objective() /= 2) stop 13

contains

  subroutine scalar_scope()
    type(solver_handle) :: session
    call open_solver(session)
  end subroutine scalar_scope

  subroutine rank1_scope()
    type(solver_handle) :: sessions(3)
    integer :: i
    do i = 1, size(sessions)
      call open_solver(sessions(i))
    end do
  end subroutine rank1_scope

  subroutine rank2_scope()
    type(solver_handle) :: sessions(2, 2)
    integer :: i, j
    do j = 1, 2
      do i = 1, 2
        call open_solver(sessions(i, j))
      end do
    end do
  end subroutine rank2_scope

  subroutine partial_scope()
    type(solver_handle) :: sessions(3)
    call open_solver(sessions(2))
  end subroutine partial_scope

  subroutine other_handles_scope()
    type(lbfgs_pairs_handle) :: pairs(2)
    type(rigid_workspace_handle) :: spaces(3)
    integer(c_int32_t) :: status
    integer :: i
    do i = 1, size(pairs)
      call pairs(i)%create(2_c_size_t, 3_c_size_t, status)
      if (status /= RGMIN_SUCCESS) stop 7
    end do
    do i = 1, size(spaces)
      call spaces(i)%create(status)
      if (status /= RGMIN_SUCCESS) stop 8
    end do
  end subroutine other_handles_scope

  subroutine adopted_scope()
    type(constraints_handle) :: constraints(2)
    type(linesearch_handle) :: searches(2)
    type(manifold_handle) :: manifolds(2)
    type(objective_handle) :: objectives(2)
    type(rgmin_callbacks), target :: box
    real(c_double), target :: low(2)
    real(c_double), target :: high(2)
    real(c_double), target :: origin(1)
    real(c_double), target :: step(1)
    integer(c_int32_t), target :: pair_i(1)
    integer(c_int32_t), target :: pair_j(1)
    real(c_double), target :: bond(1)
    type(c_ptr) :: low_tensor
    type(c_ptr) :: high_tensor
    type(c_ptr) :: ptr
    integer :: i
    pair_i(1) = 0_c_int32_t
    pair_j(1) = 1_c_int32_t
    bond(1) = 1.0_c_double
    origin(1) = 0.0_c_double
    step(1) = 1.0_c_double
    low = -2.0_c_double
    high = 2.0_c_double
    box%eval => plain_eval
    box%grad => plain_grad
    box%user = c_null_ptr
    box%failed = RGMIN_SUCCESS
    low_tensor = rgmin_tensor_borrow_cpu_f64(c_loc(low), 2_c_size_t)
    high_tensor = rgmin_tensor_borrow_cpu_f64(c_loc(high), 2_c_size_t)
    if (.not. c_associated(low_tensor) .or. .not. c_associated(high_tensor)) stop 14
    do i = 1, 2
      ptr = rgmin_constraints_create( &
        c_loc(pair_i), c_loc(pair_j), c_loc(bond), 1_c_size_t)
      if (.not. c_associated(ptr)) stop 15
      call constraints(i)%adopt(ptr)
      ptr = rgmin_linesearch_create( &
        RGMIN_LINESEARCH_BRENT, c_loc(origin), c_loc(step), 1_c_size_t, &
        1.0_c_double, 1.0e-4_c_double, 0.9_c_double, 0.5_c_double, &
        20_c_size_t, 1.0e-8_c_double)
      if (.not. c_associated(ptr)) stop 16
      call searches(i)%adopt(ptr)
      ptr = rgmin_manifold_spd_f(2_c_size_t, RGMIN_SPD_AFFINE_INVARIANT)
      if (.not. c_associated(ptr)) stop 17
      call manifolds(i)%adopt(ptr)
      ptr = eindir_objective_new( &
        2_c_size_t, low_tensor, high_tensor, &
        callback_funptr("eval"), callback_funptr("grad"), c_loc(box), c_null_funptr)
      if (.not. c_associated(ptr)) stop 18
      call objectives(i)%adopt(ptr)
    end do
    call rgmin_tensor_free(low_tensor)
    call rgmin_tensor_free(high_tensor)
  end subroutine adopted_scope

  subroutine open_solver(session)
    type(solver_handle), intent(inout) :: session
    type(rgmin_control_t), target :: ctrl
    integer(c_int32_t) :: status
    ctrl = rgmin_control_default()
    call session%create(RGMIN_LBFGS, ctrl, 2_c_size_t, status)
    if (status /= RGMIN_SUCCESS) stop 9
  end subroutine open_solver

  subroutine plain_eval(point, value, status, user)
    real(c_double), intent(in) :: point(:)
    real(c_double), intent(out) :: value
    integer(c_int32_t), intent(out) :: status
    type(c_ptr), intent(in) :: user
    value = point(1) * point(1)
    status = RGMIN_SUCCESS
    if (c_associated(user)) status = RGMIN_SUCCESS
  end subroutine plain_eval

  subroutine plain_grad(point, gradient, status, user)
    real(c_double), intent(in) :: point(:)
    real(c_double), intent(inout) :: gradient(:)
    integer(c_int32_t), intent(out) :: status
    type(c_ptr), intent(in) :: user
    gradient(1) = 2.0_c_double * point(1)
    status = RGMIN_SUCCESS
    if (size(point) < 1 .or. c_associated(user)) status = RGMIN_SUCCESS
  end subroutine plain_grad
end program test_finalize
