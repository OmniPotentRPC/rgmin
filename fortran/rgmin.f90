module rgmin
  use, intrinsic :: iso_c_binding
  use rgmin_ffi
  implicit none

  integer, parameter, public :: RGMIN_HANDLE_NOT_ASSIGNABLE = 17

  abstract interface
    subroutine eval_proc(x, value, status, user)
      import :: c_double, c_int32_t, c_ptr
      real(c_double), intent(in) :: x(:)
      real(c_double), intent(out) :: value
      integer(c_int32_t), intent(out) :: status
      type(c_ptr), intent(in) :: user
    end subroutine eval_proc
    subroutine grad_proc(x, gradient, status, user)
      import :: c_double, c_int32_t, c_ptr
      real(c_double), intent(in) :: x(:)
      real(c_double), intent(inout) :: gradient(:)
      integer(c_int32_t), intent(out) :: status
      type(c_ptr), intent(in) :: user
    end subroutine grad_proc
    subroutine hess_proc(x, hessian, status, user)
      import :: c_double, c_int32_t, c_ptr
      real(c_double), intent(in) :: x(:)
      real(c_double), intent(inout) :: hessian(:)
      integer(c_int32_t), intent(out) :: status
      type(c_ptr), intent(in) :: user
    end subroutine hess_proc
    subroutine evalgrad_proc(x, value, gradient, status, user)
      import :: c_double, c_int32_t, c_ptr
      real(c_double), intent(in) :: x(:)
      real(c_double), intent(out) :: value
      real(c_double), intent(inout) :: gradient(:)
      integer(c_int32_t), intent(out) :: status
      type(c_ptr), intent(in) :: user
    end subroutine evalgrad_proc
    subroutine curv_proc(x, direction, curvature, status, user)
      import :: c_double, c_int32_t, c_ptr
      real(c_double), intent(in) :: x(:)
      real(c_double), intent(in) :: direction(:)
      real(c_double), intent(out) :: curvature
      integer(c_int32_t), intent(out) :: status
      type(c_ptr), intent(in) :: user
    end subroutine curv_proc
    subroutine hvp_proc(x, vector, product, status, user)
      import :: c_double, c_int32_t, c_ptr
      real(c_double), intent(in) :: x(:)
      real(c_double), intent(in) :: vector(:)
      real(c_double), intent(inout) :: product(:)
      integer(c_int32_t), intent(out) :: status
      type(c_ptr), intent(in) :: user
    end subroutine hvp_proc
    subroutine precond_proc(block, out, status, user)
      import :: c_double, c_int32_t, c_ptr
      real(c_double), intent(in) :: block(:)
      real(c_double), intent(inout) :: out(:)
      integer(c_int32_t), intent(out) :: status
      type(c_ptr), intent(in) :: user
    end subroutine precond_proc
    subroutine vec_precond_proc(residual, solution, status, user)
      import :: c_double, c_int32_t, c_ptr
      real(c_double), intent(in) :: residual(:)
      real(c_double), intent(inout) :: solution(:)
      integer(c_int32_t), intent(out) :: status
      type(c_ptr), intent(in) :: user
    end subroutine vec_precond_proc
    subroutine h0_proc(vector, out, status, user)
      import :: c_double, c_int32_t, c_ptr
      real(c_double), intent(in) :: vector(:)
      real(c_double), intent(inout) :: out(:)
      integer(c_int32_t), intent(out) :: status
      type(c_ptr), intent(in) :: user
    end subroutine h0_proc
    subroutine highs_proc(kind, message, interrupt, user)
      import :: c_int32_t, c_ptr
      integer(c_int32_t), intent(in) :: kind
      character(len=*), intent(in) :: message
      integer(c_int32_t), intent(out) :: interrupt
      type(c_ptr), intent(in) :: user
    end subroutine highs_proc
  end interface

  type, public :: rgmin_callbacks
    procedure(eval_proc), pointer, nopass :: eval => null()
    procedure(grad_proc), pointer, nopass :: grad => null()
    procedure(hess_proc), pointer, nopass :: hess => null()
    procedure(evalgrad_proc), pointer, nopass :: evalgrad => null()
    procedure(curv_proc), pointer, nopass :: curv => null()
    procedure(hvp_proc), pointer, nopass :: hvp => null()
    procedure(precond_proc), pointer, nopass :: precond => null()
    procedure(vec_precond_proc), pointer, nopass :: vec_precond => null()
    procedure(h0_proc), pointer, nopass :: h0 => null()
    procedure(highs_proc), pointer, nopass :: highs => null()
    type(c_ptr) :: user = c_null_ptr
    integer(c_int32_t) :: failed = RGMIN_SUCCESS
  end type rgmin_callbacks

  type, public :: solver_handle
    private
    type(c_ptr), allocatable :: raw
    type(c_ptr), allocatable :: highs_box
  contains
    final :: solver_final
    procedure, private :: assign_solver
    generic, public :: assignment(=) => assign_solver
    procedure, public :: create => solver_create
    procedure, public :: adopt => adopt_solver
    procedure, public :: step => solver_step_f
    procedure, public :: step_c => solver_step_c
    procedure, public :: set_highs_callback => solver_set_highs
    procedure, public :: release => release_solver
    procedure, public :: move_from => move_solver
  end type solver_handle

  type, public :: constraints_handle
    private
    type(c_ptr), allocatable :: raw
  contains
    final :: constraints_final
    procedure, private :: assign_constraints
    generic, public :: assignment(=) => assign_constraints
    procedure, public :: adopt => adopt_constraints
    procedure, public :: release => release_constraints
    procedure, public :: move_from => move_constraints
  end type constraints_handle

  type, public :: linesearch_handle
    private
    type(c_ptr), allocatable :: raw
  contains
    final :: linesearch_final
    procedure, private :: assign_linesearch
    generic, public :: assignment(=) => assign_linesearch
    procedure, public :: adopt => adopt_linesearch
    procedure, public :: release => release_linesearch
    procedure, public :: move_from => move_linesearch
  end type linesearch_handle

  type, public :: lbfgs_pairs_handle
    private
    type(c_ptr), allocatable :: raw
  contains
    final :: lbfgs_final
    procedure, private :: assign_lbfgs
    generic, public :: assignment(=) => assign_lbfgs
    procedure, public :: create => lbfgs_create
    procedure, public :: push => lbfgs_push
    procedure, public :: count => lbfgs_count
    procedure, public :: adopt => adopt_lbfgs
    procedure, public :: release => release_lbfgs
    procedure, public :: move_from => move_lbfgs
  end type lbfgs_pairs_handle

  type, public :: rigid_workspace_handle
    private
    type(c_ptr), allocatable :: raw
  contains
    final :: rigid_final
    procedure, private :: assign_rigid
    generic, public :: assignment(=) => assign_rigid
    procedure, public :: create => rigid_create
    procedure, public :: adopt => adopt_rigid
    procedure, public :: release => release_rigid
    procedure, public :: move_from => move_rigid
  end type rigid_workspace_handle

  type, public :: manifold_handle
    private
    type(c_ptr), allocatable :: raw
  contains
    final :: manifold_final
    procedure, private :: assign_manifold
    generic, public :: assignment(=) => assign_manifold
    procedure, public :: adopt => adopt_manifold
    procedure, public :: release => release_manifold
    procedure, public :: move_from => move_manifold
  end type manifold_handle

  type, public :: objective_handle
    private
    type(c_ptr), allocatable :: raw
  contains
    final :: objective_final
    procedure, private :: assign_objective
    generic, public :: assignment(=) => assign_objective
    procedure, public :: adopt => adopt_objective
    procedure, public :: release => release_objective
    procedure, public :: move_from => move_objective
  end type objective_handle

  interface minimize
    module procedure minimize_fortran
    module procedure minimize_cfun
  end interface minimize

  interface minimize_hess
    module procedure minimize_hess_fortran
    module procedure minimize_hess_cfun
  end interface minimize_hess

  interface minimize_hvp
    module procedure minimize_hvp_fortran
    module procedure minimize_hvp_cfun
  end interface minimize_hvp

  interface
    module function highs_funptr() result(fun)
      type(c_funptr) :: fun
    end function highs_funptr
  end interface

  private :: minimize_fortran, minimize_cfun
  private :: minimize_hess_fortran, minimize_hess_cfun
  private :: minimize_hvp_fortran, minimize_hvp_cfun
  private :: raw_ptr, store_raw, note_failure, view_f64, c_string
  private :: borrow_vector, user_ptr, drop_highs, highs_funptr
  private :: eval_proc, grad_proc, hess_proc, evalgrad_proc, curv_proc
  private :: hvp_proc, precond_proc, vec_precond_proc, h0_proc, highs_proc
  private :: eval_trampoline, grad_trampoline, hess_trampoline
  private :: evalgrad_trampoline, curv_trampoline, hvp_trampoline
  private :: precond_trampoline, vec_precond_trampoline, h0_trampoline
  private :: solver_create, solver_step_f, solver_step_c, solver_set_highs
  private :: lbfgs_create, lbfgs_push, lbfgs_count, rigid_create
  private :: adopt_solver, adopt_constraints, adopt_linesearch, adopt_lbfgs
  private :: adopt_rigid, adopt_manifold, adopt_objective
  private :: release_solver, release_constraints, release_linesearch
  private :: release_lbfgs, release_rigid, release_manifold, release_objective
  private :: move_solver, move_constraints, move_linesearch, move_lbfgs
  private :: move_rigid, move_manifold, move_objective
  private :: assign_solver, assign_constraints, assign_linesearch, assign_lbfgs
  private :: assign_rigid, assign_manifold, assign_objective
  private :: solver_finalize, constraints_finalize, linesearch_finalize
  private :: lbfgs_finalize, rigid_finalize, manifold_finalize
  private :: objective_finalize
  private :: solver_final, constraints_final, linesearch_final, lbfgs_final
  private :: rigid_final, manifold_final, objective_final

contains

  recursive function version_string() result(text)
    character(len=:), allocatable :: text
    text = c_string(rgmin_version())
  end function version_string

  recursive function last_error_string() result(text)
    character(len=:), allocatable :: text
    text = c_string(rgmin_last_error())
  end function last_error_string

  recursive function callback_funptr(which) result(fun)
    character(len=*), intent(in) :: which
    type(c_funptr) :: fun
    select case (which)
    case ("eval")
      fun = c_funloc(eval_trampoline)
    case ("grad")
      fun = c_funloc(grad_trampoline)
    case ("hess")
      fun = c_funloc(hess_trampoline)
    case ("evalgrad")
      fun = c_funloc(evalgrad_trampoline)
    case ("curv")
      fun = c_funloc(curv_trampoline)
    case ("hvp")
      fun = c_funloc(hvp_trampoline)
    case ("precond")
      fun = c_funloc(precond_trampoline)
    case ("vec_precond")
      fun = c_funloc(vec_precond_trampoline)
    case ("h0")
      fun = c_funloc(h0_trampoline)
    case ("highs")
      fun = highs_funptr()
    case default
      fun = c_null_funptr
    end select
  end function callback_funptr

  recursive subroutine minimize_fortran(eval, grad, x, ctrl, method, report, status, user)
    procedure(eval_proc) :: eval
    procedure(grad_proc) :: grad
    real(c_double), intent(inout), target, contiguous :: x(:)
    type(rgmin_control_t), intent(in), target :: ctrl
    integer(c_int32_t), intent(in) :: method
    type(rgmin_report_t), intent(out), target :: report
    integer(c_int32_t), intent(out) :: status
    type(c_ptr), intent(in), optional :: user
    type(rgmin_callbacks), target :: box
    type(c_ptr) :: tensor
    box%eval => eval
    box%grad => grad
    box%user = user_ptr(user)
    box%failed = RGMIN_SUCCESS
    tensor = borrow_vector(x, status)
    if (status /= RGMIN_SUCCESS) return
    status = rgmin_minimize( &
      c_funloc(eval_trampoline), c_funloc(grad_trampoline), c_loc(box), &
      tensor, c_loc(ctrl), method, c_loc(report))
    call rgmin_tensor_free(tensor)
    if (box%failed /= RGMIN_SUCCESS) status = box%failed
  end subroutine minimize_fortran

  recursive subroutine minimize_cfun(eval, grad, x, ctrl, method, report, status, user)
    type(c_funptr), intent(in) :: eval
    type(c_funptr), intent(in) :: grad
    real(c_double), intent(inout), target, contiguous :: x(:)
    type(rgmin_control_t), intent(in), target :: ctrl
    integer(c_int32_t), intent(in) :: method
    type(rgmin_report_t), intent(out), target :: report
    integer(c_int32_t), intent(out) :: status
    type(c_ptr), intent(in), optional :: user
    type(c_ptr) :: tensor
    tensor = borrow_vector(x, status)
    if (status /= RGMIN_SUCCESS) return
    status = rgmin_minimize( &
      eval, grad, user_ptr(user), tensor, c_loc(ctrl), method, c_loc(report))
    call rgmin_tensor_free(tensor)
  end subroutine minimize_cfun

  recursive subroutine minimize_hess_fortran(eval, grad, hess, x, ctrl, method, report, status, user)
    procedure(eval_proc) :: eval
    procedure(grad_proc) :: grad
    procedure(hess_proc) :: hess
    real(c_double), intent(inout), target, contiguous :: x(:)
    type(rgmin_control_t), intent(in), target :: ctrl
    integer(c_int32_t), intent(in) :: method
    type(rgmin_report_t), intent(out), target :: report
    integer(c_int32_t), intent(out) :: status
    type(c_ptr), intent(in), optional :: user
    type(rgmin_callbacks), target :: box
    type(c_ptr) :: tensor
    box%eval => eval
    box%grad => grad
    box%hess => hess
    box%user = user_ptr(user)
    box%failed = RGMIN_SUCCESS
    tensor = borrow_vector(x, status)
    if (status /= RGMIN_SUCCESS) return
    status = rgmin_minimize_hess( &
      c_funloc(eval_trampoline), c_funloc(grad_trampoline), c_funloc(hess_trampoline), &
      c_loc(box), tensor, c_loc(ctrl), method, c_loc(report))
    call rgmin_tensor_free(tensor)
    if (box%failed /= RGMIN_SUCCESS) status = box%failed
  end subroutine minimize_hess_fortran

  recursive subroutine minimize_hess_cfun(eval, grad, hess, x, ctrl, method, report, status, user)
    type(c_funptr), intent(in) :: eval
    type(c_funptr), intent(in) :: grad
    type(c_funptr), intent(in) :: hess
    real(c_double), intent(inout), target, contiguous :: x(:)
    type(rgmin_control_t), intent(in), target :: ctrl
    integer(c_int32_t), intent(in) :: method
    type(rgmin_report_t), intent(out), target :: report
    integer(c_int32_t), intent(out) :: status
    type(c_ptr), intent(in), optional :: user
    type(c_ptr) :: tensor
    tensor = borrow_vector(x, status)
    if (status /= RGMIN_SUCCESS) return
    status = rgmin_minimize_hess( &
      eval, grad, hess, user_ptr(user), tensor, c_loc(ctrl), method, c_loc(report))
    call rgmin_tensor_free(tensor)
  end subroutine minimize_hess_cfun

  recursive subroutine minimize_hvp_fortran(eval, grad, hvp, x, ctrl, method, report, status, user)
    procedure(eval_proc) :: eval
    procedure(grad_proc) :: grad
    procedure(hvp_proc) :: hvp
    real(c_double), intent(inout), target, contiguous :: x(:)
    type(rgmin_control_t), intent(in), target :: ctrl
    integer(c_int32_t), intent(in) :: method
    type(rgmin_report_t), intent(out), target :: report
    integer(c_int32_t), intent(out) :: status
    type(c_ptr), intent(in), optional :: user
    type(rgmin_callbacks), target :: box
    type(c_ptr) :: tensor
    box%eval => eval
    box%grad => grad
    box%hvp => hvp
    box%user = user_ptr(user)
    box%failed = RGMIN_SUCCESS
    tensor = borrow_vector(x, status)
    if (status /= RGMIN_SUCCESS) return
    status = rgmin_minimize_hvp( &
      c_funloc(eval_trampoline), c_funloc(grad_trampoline), c_funloc(hvp_trampoline), &
      c_loc(box), tensor, c_loc(ctrl), method, c_loc(report))
    call rgmin_tensor_free(tensor)
    if (box%failed /= RGMIN_SUCCESS) status = box%failed
  end subroutine minimize_hvp_fortran

  recursive subroutine minimize_hvp_cfun(eval, grad, hvp, x, ctrl, method, report, status, user)
    type(c_funptr), intent(in) :: eval
    type(c_funptr), intent(in) :: grad
    type(c_funptr), intent(in) :: hvp
    real(c_double), intent(inout), target, contiguous :: x(:)
    type(rgmin_control_t), intent(in), target :: ctrl
    integer(c_int32_t), intent(in) :: method
    type(rgmin_report_t), intent(out), target :: report
    integer(c_int32_t), intent(out) :: status
    type(c_ptr), intent(in), optional :: user
    type(c_ptr) :: tensor
    tensor = borrow_vector(x, status)
    if (status /= RGMIN_SUCCESS) return
    status = rgmin_minimize_hvp( &
      eval, grad, hvp, user_ptr(user), tensor, c_loc(ctrl), method, c_loc(report))
    call rgmin_tensor_free(tensor)
  end subroutine minimize_hvp_cfun

  recursive subroutine solver_create(self, method, ctrl, dim, status)
    class(solver_handle), intent(inout) :: self
    integer(c_int32_t), intent(in) :: method
    type(rgmin_control_t), intent(in), target :: ctrl
    integer(c_size_t), intent(in) :: dim
    integer(c_int32_t), intent(out) :: status
    type(c_ptr) :: ptr
    ptr = rgmin_solver_create(method, c_loc(ctrl), dim)
    if (.not. c_associated(ptr)) then
      status = RGMIN_INVALID_PARAMETER
      return
    end if
    call solver_finalize(self)
    call store_raw(self%raw, ptr)
    status = RGMIN_SUCCESS
  end subroutine solver_create

  recursive subroutine solver_step_f(self, eval, grad, x, report, status, user)
    class(solver_handle), intent(inout) :: self
    procedure(eval_proc) :: eval
    procedure(grad_proc) :: grad
    real(c_double), intent(inout), target, contiguous :: x(:)
    type(rgmin_report_t), intent(out), target :: report
    integer(c_int32_t), intent(out) :: status
    type(c_ptr), intent(in), optional :: user
    type(rgmin_callbacks), target :: box
    type(c_ptr) :: tensor
    box%eval => eval
    box%grad => grad
    box%user = user_ptr(user)
    box%failed = RGMIN_SUCCESS
    tensor = borrow_vector(x, status)
    if (status /= RGMIN_SUCCESS) return
    status = rgmin_solver_step( &
      raw_ptr(self%raw), c_funloc(eval_trampoline), c_funloc(grad_trampoline), &
      c_loc(box), tensor, c_loc(report))
    call rgmin_tensor_free(tensor)
    if (box%failed /= RGMIN_SUCCESS) status = box%failed
  end subroutine solver_step_f

  recursive subroutine solver_step_c(self, eval, grad, x, report, status, user)
    class(solver_handle), intent(inout) :: self
    type(c_funptr), intent(in) :: eval
    type(c_funptr), intent(in) :: grad
    real(c_double), intent(inout), target, contiguous :: x(:)
    type(rgmin_report_t), intent(out), target :: report
    integer(c_int32_t), intent(out) :: status
    type(c_ptr), intent(in), optional :: user
    type(c_ptr) :: tensor
    tensor = borrow_vector(x, status)
    if (status /= RGMIN_SUCCESS) return
    status = rgmin_solver_step( &
      raw_ptr(self%raw), eval, grad, user_ptr(user), tensor, c_loc(report))
    call rgmin_tensor_free(tensor)
  end subroutine solver_step_c

  recursive subroutine solver_set_highs(self, status, callback, user)
    class(solver_handle), intent(inout) :: self
    integer(c_int32_t), intent(out) :: status
    procedure(highs_proc), optional :: callback
    type(c_ptr), intent(in), optional :: user
    type(rgmin_callbacks), pointer :: fresh
    type(c_ptr) :: fresh_ptr
    if (.not. present(callback)) then
      status = rgmin_solver_set_highs_callback( &
        raw_ptr(self%raw), c_null_funptr, c_null_ptr)
      if (status == 0) call drop_highs(self)
      return
    end if
    allocate(fresh)
    fresh%highs => callback
    fresh%user = user_ptr(user)
    fresh%failed = RGMIN_SUCCESS
    fresh_ptr = c_loc(fresh)
    status = rgmin_solver_set_highs_callback( &
      raw_ptr(self%raw), highs_funptr(), fresh_ptr)
    if (status /= 0) then
      deallocate(fresh)
      return
    end if
    call drop_highs(self)
    allocate(self%highs_box)
    self%highs_box = fresh_ptr
  end subroutine solver_set_highs

  recursive subroutine lbfgs_create(self, n, capacity, status)
    class(lbfgs_pairs_handle), intent(inout) :: self
    integer(c_size_t), intent(in) :: n
    integer(c_size_t), intent(in) :: capacity
    integer(c_int32_t), intent(out) :: status
    type(c_ptr) :: ptr
    ptr = rgmin_lbfgs_pairs_create(n, capacity)
    if (.not. c_associated(ptr)) then
      status = RGMIN_INVALID_PARAMETER
      return
    end if
    call lbfgs_finalize(self)
    call store_raw(self%raw, ptr)
    status = RGMIN_SUCCESS
  end subroutine lbfgs_create

  recursive subroutine lbfgs_push(self, s, y, stored, status)
    class(lbfgs_pairs_handle), intent(inout) :: self
    real(c_double), intent(in), target, contiguous :: s(:)
    real(c_double), intent(in), target, contiguous :: y(:)
    integer(c_int32_t), intent(out), target :: stored
    integer(c_int32_t), intent(out) :: status
    stored = 0_c_int32_t
    if (.not. allocated(self%raw) .or. .not. c_associated(self%raw)) then
      status = RGMIN_INVALID_PARAMETER
      return
    end if
    if (size(s) == 0 .or. size(s) /= size(y)) then
      status = RGMIN_INVALID_PARAMETER
      return
    end if
    status = rgmin_lbfgs_pairs_push( &
      self%raw, c_loc(s), c_loc(y), int(size(s), c_size_t), c_loc(stored))
  end subroutine lbfgs_push

  recursive subroutine lbfgs_count(self, n, status)
    class(lbfgs_pairs_handle), intent(in) :: self
    integer(c_size_t), intent(out) :: n
    integer(c_int32_t), intent(out) :: status
    if (.not. allocated(self%raw) .or. .not. c_associated(self%raw)) then
      n = 0_c_size_t
      status = RGMIN_INVALID_PARAMETER
      return
    end if
    n = rgmin_lbfgs_pairs_count(self%raw)
    status = RGMIN_SUCCESS
  end subroutine lbfgs_count

  recursive subroutine rigid_create(self, status)
    class(rigid_workspace_handle), intent(inout) :: self
    integer(c_int32_t), intent(out) :: status
    type(c_ptr) :: ptr
    call rigid_finalize(self)
    ptr = rgmin_rigid_workspace_new()
    if (.not. c_associated(ptr)) then
      status = RGMIN_INVALID_PARAMETER
      return
    end if
    call store_raw(self%raw, ptr)
    status = RGMIN_SUCCESS
  end subroutine rigid_create

  recursive subroutine adopt_solver(self, ptr)
    class(solver_handle), intent(inout) :: self
    type(c_ptr), intent(in) :: ptr
    call solver_finalize(self)
    call store_raw(self%raw, ptr)
  end subroutine adopt_solver

  recursive subroutine adopt_constraints(self, ptr)
    class(constraints_handle), intent(inout) :: self
    type(c_ptr), intent(in) :: ptr
    call constraints_finalize(self)
    call store_raw(self%raw, ptr)
  end subroutine adopt_constraints

  recursive subroutine adopt_linesearch(self, ptr)
    class(linesearch_handle), intent(inout) :: self
    type(c_ptr), intent(in) :: ptr
    call linesearch_finalize(self)
    call store_raw(self%raw, ptr)
  end subroutine adopt_linesearch

  recursive subroutine adopt_lbfgs(self, ptr)
    class(lbfgs_pairs_handle), intent(inout) :: self
    type(c_ptr), intent(in) :: ptr
    call lbfgs_finalize(self)
    call store_raw(self%raw, ptr)
  end subroutine adopt_lbfgs

  recursive subroutine adopt_rigid(self, ptr)
    class(rigid_workspace_handle), intent(inout) :: self
    type(c_ptr), intent(in) :: ptr
    call rigid_finalize(self)
    call store_raw(self%raw, ptr)
  end subroutine adopt_rigid

  recursive subroutine adopt_manifold(self, ptr)
    class(manifold_handle), intent(inout) :: self
    type(c_ptr), intent(in) :: ptr
    call manifold_finalize(self)
    call store_raw(self%raw, ptr)
  end subroutine adopt_manifold

  recursive subroutine adopt_objective(self, ptr)
    class(objective_handle), intent(inout) :: self
    type(c_ptr), intent(in) :: ptr
    call objective_finalize(self)
    call store_raw(self%raw, ptr)
  end subroutine adopt_objective

  recursive subroutine release_solver(self)
    class(solver_handle), intent(inout) :: self
    call solver_finalize(self)
  end subroutine release_solver

  recursive subroutine release_constraints(self)
    class(constraints_handle), intent(inout) :: self
    call constraints_finalize(self)
  end subroutine release_constraints

  recursive subroutine release_linesearch(self)
    class(linesearch_handle), intent(inout) :: self
    call linesearch_finalize(self)
  end subroutine release_linesearch

  recursive subroutine release_lbfgs(self)
    class(lbfgs_pairs_handle), intent(inout) :: self
    call lbfgs_finalize(self)
  end subroutine release_lbfgs

  recursive subroutine release_rigid(self)
    class(rigid_workspace_handle), intent(inout) :: self
    call rigid_finalize(self)
  end subroutine release_rigid

  recursive subroutine release_manifold(self)
    class(manifold_handle), intent(inout) :: self
    call manifold_finalize(self)
  end subroutine release_manifold

  recursive subroutine release_objective(self)
    class(objective_handle), intent(inout) :: self
    call objective_finalize(self)
  end subroutine release_objective

  recursive subroutine move_solver(self, src)
    class(solver_handle), intent(inout) :: self
    type(solver_handle), intent(inout) :: src
    if (c_associated(raw_ptr(self%raw), raw_ptr(src%raw))) return
    call solver_finalize(self)
    if (allocated(src%raw)) call move_alloc(src%raw, self%raw)
    if (allocated(src%highs_box)) call move_alloc(src%highs_box, self%highs_box)
  end subroutine move_solver

  recursive subroutine move_constraints(self, src)
    class(constraints_handle), intent(inout) :: self
    type(constraints_handle), intent(inout) :: src
    if (c_associated(raw_ptr(self%raw), raw_ptr(src%raw))) return
    call constraints_finalize(self)
    if (allocated(src%raw)) call move_alloc(src%raw, self%raw)
  end subroutine move_constraints

  recursive subroutine move_linesearch(self, src)
    class(linesearch_handle), intent(inout) :: self
    type(linesearch_handle), intent(inout) :: src
    if (c_associated(raw_ptr(self%raw), raw_ptr(src%raw))) return
    call linesearch_finalize(self)
    if (allocated(src%raw)) call move_alloc(src%raw, self%raw)
  end subroutine move_linesearch

  recursive subroutine move_lbfgs(self, src)
    class(lbfgs_pairs_handle), intent(inout) :: self
    type(lbfgs_pairs_handle), intent(inout) :: src
    if (c_associated(raw_ptr(self%raw), raw_ptr(src%raw))) return
    call lbfgs_finalize(self)
    if (allocated(src%raw)) call move_alloc(src%raw, self%raw)
  end subroutine move_lbfgs

  recursive subroutine move_rigid(self, src)
    class(rigid_workspace_handle), intent(inout) :: self
    type(rigid_workspace_handle), intent(inout) :: src
    if (c_associated(raw_ptr(self%raw), raw_ptr(src%raw))) return
    call rigid_finalize(self)
    if (allocated(src%raw)) call move_alloc(src%raw, self%raw)
  end subroutine move_rigid

  recursive subroutine move_manifold(self, src)
    class(manifold_handle), intent(inout) :: self
    type(manifold_handle), intent(inout) :: src
    if (c_associated(raw_ptr(self%raw), raw_ptr(src%raw))) return
    call manifold_finalize(self)
    if (allocated(src%raw)) call move_alloc(src%raw, self%raw)
  end subroutine move_manifold

  recursive subroutine move_objective(self, src)
    class(objective_handle), intent(inout) :: self
    type(objective_handle), intent(inout) :: src
    if (c_associated(raw_ptr(self%raw), raw_ptr(src%raw))) return
    call objective_finalize(self)
    if (allocated(src%raw)) call move_alloc(src%raw, self%raw)
  end subroutine move_objective

  recursive subroutine assign_solver(lhs, rhs)
    class(solver_handle), intent(inout) :: lhs
    class(solver_handle), intent(in) :: rhs
    if (c_associated(raw_ptr(lhs%raw), raw_ptr(rhs%raw))) error stop RGMIN_HANDLE_NOT_ASSIGNABLE
    error stop RGMIN_HANDLE_NOT_ASSIGNABLE
  end subroutine assign_solver

  recursive subroutine assign_constraints(lhs, rhs)
    class(constraints_handle), intent(inout) :: lhs
    class(constraints_handle), intent(in) :: rhs
    if (c_associated(raw_ptr(lhs%raw), raw_ptr(rhs%raw))) error stop RGMIN_HANDLE_NOT_ASSIGNABLE
    error stop RGMIN_HANDLE_NOT_ASSIGNABLE
  end subroutine assign_constraints

  recursive subroutine assign_linesearch(lhs, rhs)
    class(linesearch_handle), intent(inout) :: lhs
    class(linesearch_handle), intent(in) :: rhs
    if (c_associated(raw_ptr(lhs%raw), raw_ptr(rhs%raw))) error stop RGMIN_HANDLE_NOT_ASSIGNABLE
    error stop RGMIN_HANDLE_NOT_ASSIGNABLE
  end subroutine assign_linesearch

  recursive subroutine assign_lbfgs(lhs, rhs)
    class(lbfgs_pairs_handle), intent(inout) :: lhs
    class(lbfgs_pairs_handle), intent(in) :: rhs
    if (c_associated(raw_ptr(lhs%raw), raw_ptr(rhs%raw))) error stop RGMIN_HANDLE_NOT_ASSIGNABLE
    error stop RGMIN_HANDLE_NOT_ASSIGNABLE
  end subroutine assign_lbfgs

  recursive subroutine assign_rigid(lhs, rhs)
    class(rigid_workspace_handle), intent(inout) :: lhs
    class(rigid_workspace_handle), intent(in) :: rhs
    if (c_associated(raw_ptr(lhs%raw), raw_ptr(rhs%raw))) error stop RGMIN_HANDLE_NOT_ASSIGNABLE
    error stop RGMIN_HANDLE_NOT_ASSIGNABLE
  end subroutine assign_rigid

  recursive subroutine assign_manifold(lhs, rhs)
    class(manifold_handle), intent(inout) :: lhs
    class(manifold_handle), intent(in) :: rhs
    if (c_associated(raw_ptr(lhs%raw), raw_ptr(rhs%raw))) error stop RGMIN_HANDLE_NOT_ASSIGNABLE
    error stop RGMIN_HANDLE_NOT_ASSIGNABLE
  end subroutine assign_manifold

  recursive subroutine assign_objective(lhs, rhs)
    class(objective_handle), intent(inout) :: lhs
    class(objective_handle), intent(in) :: rhs
    if (c_associated(raw_ptr(lhs%raw), raw_ptr(rhs%raw))) error stop RGMIN_HANDLE_NOT_ASSIGNABLE
    error stop RGMIN_HANDLE_NOT_ASSIGNABLE
  end subroutine assign_objective

  recursive subroutine solver_finalize(self)
    type(solver_handle), intent(inout) :: self
    if (allocated(self%raw)) then
      if (c_associated(self%raw)) call rgmin_solver_free(self%raw)
      deallocate(self%raw)
    end if
    call drop_highs(self)
  end subroutine solver_finalize

  recursive subroutine constraints_finalize(self)
    type(constraints_handle), intent(inout) :: self
    if (allocated(self%raw)) then
      if (c_associated(self%raw)) call rgmin_constraints_free(self%raw)
      deallocate(self%raw)
    end if
  end subroutine constraints_finalize

  recursive subroutine linesearch_finalize(self)
    type(linesearch_handle), intent(inout) :: self
    if (allocated(self%raw)) then
      if (c_associated(self%raw)) call rgmin_linesearch_free(self%raw)
      deallocate(self%raw)
    end if
  end subroutine linesearch_finalize

  recursive subroutine lbfgs_finalize(self)
    type(lbfgs_pairs_handle), intent(inout) :: self
    if (allocated(self%raw)) then
      if (c_associated(self%raw)) call rgmin_lbfgs_pairs_free(self%raw)
      deallocate(self%raw)
    end if
  end subroutine lbfgs_finalize

  recursive subroutine rigid_finalize(self)
    type(rigid_workspace_handle), intent(inout) :: self
    if (allocated(self%raw)) then
      if (c_associated(self%raw)) call rgmin_rigid_workspace_free(self%raw)
      deallocate(self%raw)
    end if
  end subroutine rigid_finalize

  recursive subroutine manifold_finalize(self)
    type(manifold_handle), intent(inout) :: self
    if (allocated(self%raw)) then
      if (c_associated(self%raw)) call rgmin_manifold_free(self%raw)
      deallocate(self%raw)
    end if
  end subroutine manifold_finalize

  recursive subroutine objective_finalize(self)
    type(objective_handle), intent(inout) :: self
    if (allocated(self%raw)) then
      if (c_associated(self%raw)) call eindir_objective_free(self%raw)
      deallocate(self%raw)
    end if
  end subroutine objective_finalize

  impure elemental subroutine solver_final(self)
    type(solver_handle), intent(inout) :: self
    call solver_finalize(self)
  end subroutine solver_final

  impure elemental subroutine constraints_final(self)
    type(constraints_handle), intent(inout) :: self
    call constraints_finalize(self)
  end subroutine constraints_final

  impure elemental subroutine linesearch_final(self)
    type(linesearch_handle), intent(inout) :: self
    call linesearch_finalize(self)
  end subroutine linesearch_final

  impure elemental subroutine lbfgs_final(self)
    type(lbfgs_pairs_handle), intent(inout) :: self
    call lbfgs_finalize(self)
  end subroutine lbfgs_final

  impure elemental subroutine rigid_final(self)
    type(rigid_workspace_handle), intent(inout) :: self
    call rigid_finalize(self)
  end subroutine rigid_final

  impure elemental subroutine manifold_final(self)
    type(manifold_handle), intent(inout) :: self
    call manifold_finalize(self)
  end subroutine manifold_final

  impure elemental subroutine objective_final(self)
    type(objective_handle), intent(inout) :: self
    call objective_finalize(self)
  end subroutine objective_final

  recursive subroutine drop_highs(self)
    class(solver_handle), intent(inout) :: self
    type(rgmin_callbacks), pointer :: box
    if (.not. allocated(self%highs_box)) return
    if (c_associated(self%highs_box)) then
      call c_f_pointer(self%highs_box, box)
      if (associated(box)) deallocate(box)
    end if
    deallocate(self%highs_box)
  end subroutine drop_highs

  recursive function eval_trampoline(user, x, value_out) bind(C) result(status)
    type(c_ptr), value :: user
    type(c_ptr), value :: x
    real(c_double), intent(out) :: value_out
    integer(c_int32_t) :: status
    type(rgmin_callbacks), pointer :: box
    real(c_double), pointer :: coords(:)
    integer(c_size_t) :: n
    value_out = 0.0_c_double
    status = RGMIN_INVALID_PARAMETER
    call c_f_pointer(user, box)
    if (.not. associated(box)) return
    if (.not. associated(box%eval)) return
    call view_f64(x, coords, n, status)
    if (status /= RGMIN_SUCCESS) then
      call note_failure(box, status)
      return
    end if
    call box%eval(coords, value_out, status, box%user)
    call note_failure(box, status)
  end function eval_trampoline

  recursive function grad_trampoline(user, x, grad_out) bind(C) result(status)
    type(c_ptr), value :: user
    type(c_ptr), value :: x
    type(c_ptr), value :: grad_out
    integer(c_int32_t) :: status
    type(rgmin_callbacks), pointer :: box
    real(c_double), pointer :: coords(:)
    real(c_double), pointer :: gradient(:)
    integer(c_size_t) :: n
    status = RGMIN_INVALID_PARAMETER
    call c_f_pointer(user, box)
    if (.not. associated(box)) return
    if (.not. associated(box%grad)) return
    call view_f64(x, coords, n, status)
    if (status /= RGMIN_SUCCESS) then
      call note_failure(box, status)
      return
    end if
    call view_f64(grad_out, gradient, n, status)
    if (status /= RGMIN_SUCCESS) then
      call note_failure(box, status)
      return
    end if
    call box%grad(coords, gradient, status, box%user)
    call note_failure(box, status)
  end function grad_trampoline

  recursive function hess_trampoline(user, x, hess_out) bind(C) result(status)
    type(c_ptr), value :: user
    type(c_ptr), value :: x
    type(c_ptr), value :: hess_out
    integer(c_int32_t) :: status
    type(rgmin_callbacks), pointer :: box
    real(c_double), pointer :: coords(:)
    real(c_double), pointer :: hessian(:)
    integer(c_size_t) :: n
    status = RGMIN_INVALID_PARAMETER
    call c_f_pointer(user, box)
    if (.not. associated(box)) return
    if (.not. associated(box%hess)) return
    call view_f64(x, coords, n, status)
    if (status /= RGMIN_SUCCESS) then
      call note_failure(box, status)
      return
    end if
    call view_f64(hess_out, hessian, n, status)
    if (status /= RGMIN_SUCCESS) then
      call note_failure(box, status)
      return
    end if
    call box%hess(coords, hessian, status, box%user)
    call note_failure(box, status)
  end function hess_trampoline

  recursive function evalgrad_trampoline(user, x, value_out, grad_out) bind(C) result(status)
    type(c_ptr), value :: user
    type(c_ptr), value :: x
    real(c_double), intent(out) :: value_out
    type(c_ptr), value :: grad_out
    integer(c_int32_t) :: status
    type(rgmin_callbacks), pointer :: box
    real(c_double), pointer :: coords(:)
    real(c_double), pointer :: gradient(:)
    integer(c_size_t) :: n
    value_out = 0.0_c_double
    status = RGMIN_INVALID_PARAMETER
    call c_f_pointer(user, box)
    if (.not. associated(box)) return
    if (.not. associated(box%evalgrad)) return
    call view_f64(x, coords, n, status)
    if (status /= RGMIN_SUCCESS) then
      call note_failure(box, status)
      return
    end if
    call view_f64(grad_out, gradient, n, status)
    if (status /= RGMIN_SUCCESS) then
      call note_failure(box, status)
      return
    end if
    call box%evalgrad(coords, value_out, gradient, status, box%user)
    call note_failure(box, status)
  end function evalgrad_trampoline

  recursive function curv_trampoline(user, x, direction, curv_out) bind(C) result(status)
    type(c_ptr), value :: user
    type(c_ptr), value :: x
    type(c_ptr), value :: direction
    real(c_double), intent(out) :: curv_out
    integer(c_int32_t) :: status
    type(rgmin_callbacks), pointer :: box
    real(c_double), pointer :: coords(:)
    real(c_double), pointer :: dir(:)
    integer(c_size_t) :: n
    curv_out = 0.0_c_double
    status = RGMIN_INVALID_PARAMETER
    call c_f_pointer(user, box)
    if (.not. associated(box)) return
    if (.not. associated(box%curv)) return
    call view_f64(x, coords, n, status)
    if (status /= RGMIN_SUCCESS) then
      call note_failure(box, status)
      return
    end if
    call view_f64(direction, dir, n, status)
    if (status /= RGMIN_SUCCESS) then
      call note_failure(box, status)
      return
    end if
    call box%curv(coords, dir, curv_out, status, box%user)
    call note_failure(box, status)
  end function curv_trampoline

  recursive function hvp_trampoline(user, x, vector, product) bind(C) result(status)
    type(c_ptr), value :: user
    type(c_ptr), value :: x
    type(c_ptr), value :: vector
    type(c_ptr), value :: product
    integer(c_int32_t) :: status
    type(rgmin_callbacks), pointer :: box
    real(c_double), pointer :: coords(:)
    real(c_double), pointer :: vec(:)
    real(c_double), pointer :: hv(:)
    integer(c_size_t) :: n
    status = RGMIN_INVALID_PARAMETER
    call c_f_pointer(user, box)
    if (.not. associated(box)) return
    if (.not. associated(box%hvp)) return
    call view_f64(x, coords, n, status)
    if (status /= RGMIN_SUCCESS) then
      call note_failure(box, status)
      return
    end if
    call view_f64(vector, vec, n, status)
    if (status /= RGMIN_SUCCESS) then
      call note_failure(box, status)
      return
    end if
    call view_f64(product, hv, n, status)
    if (status /= RGMIN_SUCCESS) then
      call note_failure(box, status)
      return
    end if
    call box%hvp(coords, vec, hv, status, box%user)
    call note_failure(box, status)
  end function hvp_trampoline

  recursive function precond_trampoline(user, block, out) bind(C) result(status)
    type(c_ptr), value :: user
    type(c_ptr), value :: block
    type(c_ptr), value :: out
    integer(c_int32_t) :: status
    type(rgmin_callbacks), pointer :: box
    real(c_double), pointer :: src(:)
    real(c_double), pointer :: dst(:)
    integer(c_size_t) :: n
    status = RGMIN_INVALID_PARAMETER
    call c_f_pointer(user, box)
    if (.not. associated(box)) return
    if (.not. associated(box%precond)) return
    call view_f64(block, src, n, status)
    if (status /= RGMIN_SUCCESS) then
      call note_failure(box, status)
      return
    end if
    call view_f64(out, dst, n, status)
    if (status /= RGMIN_SUCCESS) then
      call note_failure(box, status)
      return
    end if
    call box%precond(src, dst, status, box%user)
    call note_failure(box, status)
  end function precond_trampoline

  recursive function vec_precond_trampoline(user, residual, solution) bind(C) result(status)
    type(c_ptr), value :: user
    type(c_ptr), value :: residual
    type(c_ptr), value :: solution
    integer(c_int32_t) :: status
    type(rgmin_callbacks), pointer :: box
    real(c_double), pointer :: src(:)
    real(c_double), pointer :: dst(:)
    integer(c_size_t) :: n
    status = RGMIN_INVALID_PARAMETER
    call c_f_pointer(user, box)
    if (.not. associated(box)) return
    if (.not. associated(box%vec_precond)) return
    call view_f64(residual, src, n, status)
    if (status /= RGMIN_SUCCESS) then
      call note_failure(box, status)
      return
    end if
    call view_f64(solution, dst, n, status)
    if (status /= RGMIN_SUCCESS) then
      call note_failure(box, status)
      return
    end if
    call box%vec_precond(src, dst, status, box%user)
    call note_failure(box, status)
  end function vec_precond_trampoline

  recursive function h0_trampoline(user, vector, out, n) bind(C) result(status)
    type(c_ptr), value :: user
    type(c_ptr), value :: vector
    type(c_ptr), value :: out
    integer(c_size_t), value :: n
    integer(c_int32_t) :: status
    type(rgmin_callbacks), pointer :: box
    real(c_double), pointer :: src(:)
    real(c_double), pointer :: dst(:)
    integer :: count
    real(c_double) :: empty(0)
    status = 1_c_int32_t
    call c_f_pointer(user, box)
    if (.not. associated(box)) return
    if (.not. associated(box%h0)) return
    if (n > int(huge(0), c_size_t)) return
    count = int(n)
    if (count == 0) then
      call box%h0(empty, empty, status, box%user)
      call note_failure(box, status)
      return
    end if
    if (.not. c_associated(vector) .or. .not. c_associated(out)) return
    call c_f_pointer(vector, src, [count])
    call c_f_pointer(out, dst, [count])
    call box%h0(src, dst, status, box%user)
    call note_failure(box, status)
  end function h0_trampoline

  recursive subroutine note_failure(box, status)
    type(rgmin_callbacks), intent(inout) :: box
    integer(c_int32_t), intent(in) :: status
    if (box%failed == RGMIN_SUCCESS .and. status /= RGMIN_SUCCESS) box%failed = status
  end subroutine note_failure

  recursive subroutine view_f64(tensor, view, n, status)
    type(c_ptr), intent(in) :: tensor
    real(c_double), pointer, intent(out) :: view(:)
    integer(c_size_t), intent(out) :: n
    integer(c_int32_t), intent(out) :: status
    type(DLManagedTensorVersioned), pointer :: managed
    integer(c_int64_t), pointer :: shape(:)
    integer(c_int64_t) :: count
    integer(c_intptr_t) :: addr
    type(c_ptr) :: data
    integer :: rank, i
    nullify(view)
    n = 0_c_size_t
    if (.not. c_associated(tensor)) then
      status = RGMIN_INVALID_PARAMETER
      return
    end if
    call c_f_pointer(tensor, managed)
    rank = managed%dl_tensor%ndim
    if (rank < 0) then
      status = RGMIN_INVALID_PARAMETER
      return
    end if
    if (rank == 0) then
      count = 1_c_int64_t
    else
      if (.not. c_associated(managed%dl_tensor%shape)) then
        status = RGMIN_INVALID_PARAMETER
        return
      end if
      call c_f_pointer(managed%dl_tensor%shape, shape, [rank])
      count = 1_c_int64_t
      do i = 1, rank
        if (shape(i) < 0_c_int64_t) then
          status = RGMIN_INVALID_PARAMETER
          return
        end if
        if (shape(i) /= 0_c_int64_t .and. count > huge(count) / shape(i)) then
          status = RGMIN_INVALID_PARAMETER
          return
        end if
        count = count * shape(i)
      end do
    end if
    if (count > int(huge(0), c_int64_t)) then
      status = RGMIN_INVALID_PARAMETER
      return
    end if
    if (count == 0_c_int64_t) then
      view => null()
      n = 0_c_size_t
      status = RGMIN_SUCCESS
      return
    end if
    if (.not. c_associated(managed%dl_tensor%data)) then
      status = RGMIN_INVALID_PARAMETER
      return
    end if
    addr = transfer(managed%dl_tensor%data, addr)
    addr = addr + int(managed%dl_tensor%byte_offset, c_intptr_t)
    data = transfer(addr, data)
    call c_f_pointer(data, view, [int(count)])
    n = int(count, c_size_t)
    status = RGMIN_SUCCESS
  end subroutine view_f64

  recursive function borrow_vector(x, status) result(tensor)
    real(c_double), intent(in), target, contiguous :: x(:)
    integer(c_int32_t), intent(out) :: status
    type(c_ptr) :: tensor
    if (size(x) == 0) then
      tensor = rgmin_tensor_borrow_cpu_f64(c_null_ptr, 0_c_size_t)
    else
      tensor = rgmin_tensor_borrow_cpu_f64(c_loc(x), int(size(x), c_size_t))
    end if
    if (c_associated(tensor)) then
      status = RGMIN_SUCCESS
    else
      status = RGMIN_INVALID_PARAMETER
    end if
  end function borrow_vector

  recursive function user_ptr(user) result(ptr)
    type(c_ptr), intent(in), optional :: user
    type(c_ptr) :: ptr
    if (present(user)) then
      ptr = user
    else
      ptr = c_null_ptr
    end if
  end function user_ptr

  recursive function c_string(raw) result(text)
    type(c_ptr), intent(in) :: raw
    character(len=:), allocatable :: text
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
  end function c_string

  pure recursive function raw_ptr(slot) result(ptr)
    type(c_ptr), allocatable, intent(in) :: slot
    type(c_ptr) :: ptr
    if (allocated(slot)) then
      ptr = slot
    else
      ptr = c_null_ptr
    end if
  end function raw_ptr

  recursive subroutine store_raw(slot, ptr)
    type(c_ptr), allocatable, intent(inout) :: slot
    type(c_ptr), intent(in) :: ptr
    if (allocated(slot)) deallocate(slot)
    if (c_associated(ptr)) then
      allocate(slot)
      slot = ptr
    end if
  end subroutine store_raw

end module rgmin

submodule (rgmin) rgmin_highs
  implicit none
contains
  module procedure highs_funptr
    fun = c_funloc(highs_trampoline)
  end procedure highs_funptr

  recursive subroutine highs_trampoline(kind, message, interrupt, user) bind(C)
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
