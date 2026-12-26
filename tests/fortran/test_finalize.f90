module finalize_probes
  use, intrinsic :: iso_c_binding
  use rgmin
  implicit none
contains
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
end module finalize_probes

program test_finalize
  use, intrinsic :: iso_c_binding
  use rgmin
  use finalize_probes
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
  call alloc_scope()
  if (free_counter_solver() /= 11) stop 19
  call alias_scope()
  if (free_counter_solver() /= 13) stop 20
  call mold_scope()
  if (free_counter_solver() /= 15) stop 21
  call dead_move_scope()
  if (free_counter_solver() /= 16) stop 22
  call alias_lbfgs()
  if (free_counter_lbfgs() /= 3) stop 30
  call alias_rigid()
  if (free_counter_rigid() /= 4) stop 31
  call alias_adopted()
  if (free_counter_constraints() /= 3) stop 32
  if (free_counter_linesearch() /= 3) stop 33
  if (free_counter_manifold() /= 3) stop 34
  if (free_counter_objective() /= 3) stop 35
  call failed_create_share()
  if (free_counter_solver() /= 17) stop 36
  call dead_move_live()
  if (free_counter_solver() /= 19) stop 37
  call stale_scope()
  if (free_counter_solver() /= 87) stop 38
  call move_from_empty()
  if (free_counter_solver() /= 88) stop 93
  call live_alias_move()
  if (free_counter_solver() /= 89) stop 94
  call release_then_move()
  if (free_counter_solver() /= 91) stop 105
  call move_onto_empty()
  if (free_counter_solver() /= 92) stop 109
  call move_onto_released()
  if (free_counter_solver() /= 94) stop 113
  call move_two_live()
  if (free_counter_solver() /= 96) stop 117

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

  subroutine alloc_scope()
    type(solver_handle) :: src(2)
    type(solver_handle), allocatable :: sessions(:)
    integer :: i
    allocate(sessions, source=src)
    do i = 1, size(sessions)
      call open_solver(sessions(i))
    end do
    deallocate(sessions)
  end subroutine alloc_scope

  subroutine alias_scope()
    type(solver_handle) :: src(2)
    type(solver_handle), allocatable :: dst(:)
    type(rgmin_report_t) :: report
    real(c_double) :: x(2)
    integer(c_int32_t) :: status
    integer :: before
    integer :: i
    do i = 1, 2
      call open_solver(src(i))
    end do
    allocate(dst, source=src)
    before = free_counter_solver()
    deallocate(dst)
    if (free_counter_solver() - before /= 2) stop 23
    x = [0.2_c_double, 0.3_c_double]
    call src(1)%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 24
    call src(2)%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 25
  end subroutine alias_scope

  subroutine mold_scope()
    type(solver_handle) :: proto
    type(solver_handle), allocatable :: sessions(:)
    integer :: n
    integer :: i
    n = 2
    allocate(sessions(n), mold=proto)
    do i = 1, n
      call open_solver(sessions(i))
    end do
    deallocate(sessions)
  end subroutine mold_scope

  subroutine dead_move_scope()
    type(solver_handle) :: src
    type(solver_handle) :: other
    type(solver_handle), allocatable :: dst
    type(rgmin_report_t) :: report
    real(c_double) :: x(2)
    integer(c_int32_t) :: status
    integer :: before
    call open_solver(src)
    allocate(dst, source=src)
    before = free_counter_solver()
    deallocate(dst)
    if (free_counter_solver() - before /= 1) stop 26
    before = free_counter_solver()
    call other%move_from(src)
    x = [0.2_c_double, 0.3_c_double]
    call other%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 27
    call src%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 28
    call src%release()
    call other%release()
    if (free_counter_solver() /= before) stop 29
  end subroutine dead_move_scope

  subroutine alias_lbfgs()
    type(lbfgs_pairs_handle) :: src
    type(lbfgs_pairs_handle), allocatable :: dst
    real(c_double) :: s(2)
    real(c_double) :: y(2)
    integer(c_int32_t) :: status
    integer(c_int32_t) :: stored
    integer(c_size_t) :: nkept
    integer :: before
    s = 1.0_c_double
    y = 1.0_c_double
    call src%create(2_c_size_t, 3_c_size_t, status)
    if (status /= RGMIN_SUCCESS) stop 40
    call src%push(s, y, stored, status)
    if (status /= RGMIN_SUCCESS .or. stored /= 1_c_int32_t) stop 41
    allocate(dst, source=src)
    before = free_counter_lbfgs()
    call src%create(0_c_size_t, 3_c_size_t, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 42
    call dst%count(nkept, status)
    if (status /= RGMIN_SUCCESS .or. nkept /= 1_c_size_t) stop 43
    call src%count(nkept, status)
    if (status /= RGMIN_SUCCESS .or. nkept /= 1_c_size_t) stop 44
    if (free_counter_lbfgs() /= before) stop 45
    deallocate(dst)
    if (free_counter_lbfgs() - before /= 1) stop 46
    call src%count(nkept, status)
    if (status /= RGMIN_INVALID_PARAMETER .or. nkept /= 0_c_size_t) stop 47
    call src%push(s, y, stored, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 48
    call src%release()
    if (free_counter_lbfgs() - before /= 1) stop 49
  end subroutine alias_lbfgs

  subroutine alias_rigid()
    type(rigid_workspace_handle) :: src
    type(rigid_workspace_handle), allocatable :: dst
    integer(c_int32_t) :: status
    integer :: before
    call src%create(status)
    if (status /= RGMIN_SUCCESS) stop 50
    allocate(dst, source=src)
    before = free_counter_rigid()
    deallocate(dst)
    if (free_counter_rigid() - before /= 1) stop 51
    call src%release()
    if (free_counter_rigid() - before /= 1) stop 52
  end subroutine alias_rigid

  subroutine alias_adopted()
    type(constraints_handle) :: constraints
    type(linesearch_handle) :: search
    type(manifold_handle) :: manifold
    type(objective_handle) :: objective
    type(constraints_handle), allocatable :: constraints_copy
    type(linesearch_handle), allocatable :: search_copy
    type(manifold_handle), allocatable :: manifold_copy
    type(objective_handle), allocatable :: objective_copy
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
    integer :: constraints_before
    integer :: linesearch_before
    integer :: manifold_before
    integer :: objective_before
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
    if (.not. c_associated(low_tensor) .or. .not. c_associated(high_tensor)) stop 53
    ptr = rgmin_constraints_create( &
      c_loc(pair_i), c_loc(pair_j), c_loc(bond), 1_c_size_t)
    if (.not. c_associated(ptr)) stop 54
    call constraints%adopt(ptr)
    ptr = rgmin_linesearch_create( &
      RGMIN_LINESEARCH_BRENT, c_loc(origin), c_loc(step), 1_c_size_t, &
      1.0_c_double, 1.0e-4_c_double, 0.9_c_double, 0.5_c_double, &
      20_c_size_t, 1.0e-8_c_double)
    if (.not. c_associated(ptr)) stop 55
    call search%adopt(ptr)
    ptr = rgmin_manifold_spd_f(2_c_size_t, RGMIN_SPD_AFFINE_INVARIANT)
    if (.not. c_associated(ptr)) stop 56
    call manifold%adopt(ptr)
    ptr = eindir_objective_new( &
      2_c_size_t, low_tensor, high_tensor, &
      callback_funptr("eval"), callback_funptr("grad"), c_loc(box), c_null_funptr)
    if (.not. c_associated(ptr)) stop 57
    call objective%adopt(ptr)
    call rgmin_tensor_free(low_tensor)
    call rgmin_tensor_free(high_tensor)
    allocate(constraints_copy, source=constraints)
    allocate(search_copy, source=search)
    allocate(manifold_copy, source=manifold)
    allocate(objective_copy, source=objective)
    constraints_before = free_counter_constraints()
    linesearch_before = free_counter_linesearch()
    manifold_before = free_counter_manifold()
    objective_before = free_counter_objective()
    deallocate(constraints_copy)
    deallocate(search_copy)
    deallocate(manifold_copy)
    deallocate(objective_copy)
    if (free_counter_constraints() - constraints_before /= 1) stop 58
    if (free_counter_linesearch() - linesearch_before /= 1) stop 59
    if (free_counter_manifold() - manifold_before /= 1) stop 60
    if (free_counter_objective() - objective_before /= 1) stop 61
    call constraints%release()
    call search%release()
    call manifold%release()
    call objective%release()
    if (free_counter_constraints() - constraints_before /= 1) stop 62
    if (free_counter_linesearch() - linesearch_before /= 1) stop 63
    if (free_counter_manifold() - manifold_before /= 1) stop 64
    if (free_counter_objective() - objective_before /= 1) stop 65
  end subroutine alias_adopted

  subroutine failed_create_share()
    type(solver_handle) :: src
    type(solver_handle), allocatable :: dst
    type(rgmin_control_t), target :: ctrl
    type(rgmin_report_t) :: report
    real(c_double) :: x(2)
    integer(c_int32_t) :: status
    integer :: before
    ctrl = rgmin_control_default()
    call open_solver(src)
    allocate(dst, source=src)
    before = free_counter_solver()
    call src%create(RGMIN_LBFGS, ctrl, 0_c_size_t, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 66
    x = [0.2_c_double, 0.3_c_double]
    call src%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_SUCCESS .and. status /= RGMIN_NOT_CONVERGED) stop 67
    call dst%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_SUCCESS .and. status /= RGMIN_NOT_CONVERGED) stop 68
    if (free_counter_solver() /= before) stop 69
    deallocate(dst)
    if (free_counter_solver() - before /= 1) stop 70
    call src%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 71
  end subroutine failed_create_share

  subroutine dead_move_live()
    type(solver_handle) :: src
    type(solver_handle) :: live
    type(solver_handle), allocatable :: copy
    type(rgmin_report_t) :: report
    real(c_double) :: x(2)
    integer(c_int32_t) :: status
    integer :: before
    call open_solver(live)
    call open_solver(src)
    allocate(copy, source=src)
    deallocate(copy)
    before = free_counter_solver()
    call live%move_from(src)
    if (free_counter_solver() /= before) stop 72
    x = [0.2_c_double, 0.3_c_double]
    call live%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_SUCCESS .and. status /= RGMIN_NOT_CONVERGED) stop 73
    call src%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 74
    call live%release()
  end subroutine dead_move_live

  subroutine stale_scope()
    type(solver_handle) :: src
    type(solver_handle) :: churn
    type(solver_handle), allocatable :: first
    type(solver_handle), allocatable :: second
    type(rgmin_control_t), target :: ctrl
    type(rgmin_report_t) :: report
    real(c_double) :: x(2)
    integer(c_int32_t) :: status
    integer :: before
    integer :: i
    type(c_ptr) :: ptr
    ctrl = rgmin_control_default()
    call open_solver(src)
    allocate(first, source=src)
    allocate(second, source=src)
    before = free_counter_solver()
    deallocate(first)
    if (free_counter_solver() - before /= 1) stop 75
    x = [0.2_c_double, 0.3_c_double]
    call second%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 76
    call src%create(RGMIN_LBFGS, ctrl, 0_c_size_t, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 77
    call second%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 78
    if (free_counter_solver() /= before + 1) stop 79
    call src%create(RGMIN_LBFGS, ctrl, 2_c_size_t, status)
    if (status /= RGMIN_SUCCESS) stop 80
    call second%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 81
    do i = 1, 64
      call churn%create(RGMIN_LBFGS, ctrl, 2_c_size_t, status)
      if (status /= RGMIN_SUCCESS) stop 82
      call churn%release()
    end do
    call second%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 83
    call src%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_SUCCESS .and. status /= RGMIN_NOT_CONVERGED) stop 84
    before = free_counter_solver()
    deallocate(second)
    if (free_counter_solver() /= before) stop 85
    call src%release()
    if (free_counter_solver() - before /= 1) stop 86
    call open_solver(src)
    allocate(first, source=src)
    allocate(second, source=src)
    before = free_counter_solver()
    deallocate(first)
    if (free_counter_solver() - before /= 1) stop 87
    ptr = rgmin_solver_create(RGMIN_LBFGS, c_loc(ctrl), 2_c_size_t)
    if (.not. c_associated(ptr)) stop 88
    call src%adopt(ptr)
    call src%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_SUCCESS .and. status /= RGMIN_NOT_CONVERGED) stop 89
    call second%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 90
    before = free_counter_solver()
    deallocate(second)
    if (free_counter_solver() /= before) stop 91
    call src%release()
    if (free_counter_solver() - before /= 1) stop 92
  end subroutine stale_scope

  subroutine move_from_empty()
    type(solver_handle) :: empty
    type(solver_handle) :: live
    type(rgmin_report_t) :: report
    real(c_double) :: x(2)
    integer(c_int32_t) :: status
    integer :: before
    call open_solver(live)
    before = free_counter_solver()
    call live%move_from(empty)
    if (free_counter_solver() - before /= 1) stop 95
    x = [0.2_c_double, 0.3_c_double]
    call live%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 96
  end subroutine move_from_empty

  subroutine live_alias_move()
    type(solver_handle) :: src
    type(solver_handle), allocatable :: dst
    type(rgmin_report_t) :: report
    real(c_double) :: x(2)
    integer(c_int32_t) :: status
    integer :: before
    call open_solver(src)
    allocate(dst, source=src)
    before = free_counter_solver()
    call src%move_from(dst)
    if (free_counter_solver() /= before) stop 97
    x = [0.2_c_double, 0.3_c_double]
    call src%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_SUCCESS .and. status /= RGMIN_NOT_CONVERGED) stop 98
    call dst%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_SUCCESS .and. status /= RGMIN_NOT_CONVERGED) stop 99
    deallocate(dst)
    if (free_counter_solver() - before /= 1) stop 100
    call src%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 101
  end subroutine live_alias_move

  subroutine release_then_move()
    type(solver_handle) :: src
    type(solver_handle) :: live
    type(rgmin_report_t) :: report
    real(c_double) :: x(2)
    integer(c_int32_t) :: status
    integer :: before
    call open_solver(src)
    call open_solver(live)
    call src%release()
    before = free_counter_solver()
    call live%move_from(src)
    if (free_counter_solver() /= before) stop 102
    x = [0.2_c_double, 0.3_c_double]
    call live%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_SUCCESS .and. status /= RGMIN_NOT_CONVERGED) stop 103
    call src%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 104
    call live%release()
  end subroutine release_then_move

  subroutine move_onto_empty()
    type(solver_handle) :: src
    type(solver_handle) :: dst
    type(rgmin_report_t) :: report
    real(c_double) :: x(2)
    integer(c_int32_t) :: status
    integer :: before
    call open_solver(src)
    before = free_counter_solver()
    call dst%move_from(src)
    if (free_counter_solver() /= before) stop 106
    x = [0.2_c_double, 0.3_c_double]
    call dst%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_SUCCESS .and. status /= RGMIN_NOT_CONVERGED) stop 107
    call src%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 108
    call dst%release()
  end subroutine move_onto_empty

  subroutine move_onto_released()
    type(solver_handle) :: src
    type(solver_handle) :: dst
    type(rgmin_report_t) :: report
    real(c_double) :: x(2)
    integer(c_int32_t) :: status
    integer :: before
    call open_solver(src)
    call open_solver(dst)
    call dst%release()
    before = free_counter_solver()
    call dst%move_from(src)
    if (free_counter_solver() /= before) stop 110
    x = [0.2_c_double, 0.3_c_double]
    call dst%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_SUCCESS .and. status /= RGMIN_NOT_CONVERGED) stop 111
    call src%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 112
    call dst%release()
  end subroutine move_onto_released

  subroutine move_two_live()
    type(solver_handle) :: src
    type(solver_handle) :: dst
    type(rgmin_report_t) :: report
    real(c_double) :: x(2)
    integer(c_int32_t) :: status
    integer :: before
    call open_solver(src)
    call open_solver(dst)
    before = free_counter_solver()
    call dst%move_from(src)
    if (free_counter_solver() - before /= 1) stop 114
    x = [0.2_c_double, 0.3_c_double]
    call dst%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_SUCCESS .and. status /= RGMIN_NOT_CONVERGED) stop 115
    call src%step(plain_eval, plain_grad, x, report, status)
    if (status /= RGMIN_INVALID_PARAMETER) stop 116
    call dst%release()
  end subroutine move_two_live

  subroutine open_solver(session)
    type(solver_handle), intent(inout) :: session
    type(rgmin_control_t), target :: ctrl
    integer(c_int32_t) :: status
    ctrl = rgmin_control_default()
    call session%create(RGMIN_LBFGS, ctrl, 2_c_size_t, status)
    if (status /= RGMIN_SUCCESS) stop 9
  end subroutine open_solver
end program test_finalize
