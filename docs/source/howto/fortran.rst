========================
Use the Fortran bindings
========================


The optional Fortran layer is Fortran 2008 and uses ``iso_c_binding``.
Module ``rgmin_ffi`` owns the ``bind(C)`` interfaces.
It also owns the ``bind(C)`` derived types and the C constants.
Module ``rgmin`` uses that module.
It adds Fortran arrays, session handles and callback trampolines.
``use rgmin`` is the interface a program should use.
Module ``rgmin_capnp`` binds ``rgmin_control_from_capnp``.
That binding is its own object file.
A program that uses only ``rgmin`` still links a ``capi`` library.
The ``conf`` feature is not required for that program.

Build and link
--------------

The ``fortran`` feature is off by default in the top-level ``meson.build``.
Build the C ABI library with Cargo.
Then configure meson with the Fortran feature enabled.

.. code:: sh

    cargo build --locked --features capi
    meson setup build -Dfortran=enabled -Drgmin_features=capi --buildtype=debug --prefix "$PWD/dist" --libdir=lib
    meson compile -C build
    meson install -C build

The install layout under ``--prefix`` contains:

- ``<libdir>/librgmin_fortran.a`` is the compiled Fortran wrapper archive.

- Module files are ``rgmin_ffi.mod``, ``rgmin.mod`` and ``rgmin_capnp.mod``.

- Those files are installed under ``<includedir>/rgmin/fortran/``.

- ``<libdir>/pkgconfig/rgmin-fortran.pc`` is the pkg-config metadata.

- It names ``-lrgmin_fortran`` and ``-lrgmin``.

- ``<libdir>/cmake/rgminFortran/`` holds ``rgminFortranConfig.cmake``.

- The version file sits next to that config.

- The package defines the imported target ``rgmin::fortran``.

Fortran ``.mod`` files are specific to the compiler vendor and major version.
Configure meson with the same Fortran compiler (``FC=...``) as the consumer.
Or compile ``fortran/rgmin_ffi.f90`` and then ``fortran/rgmin.f90``.
Compile ``fortran/rgmin_highs.f90`` after those two.
Compile them directly alongside the consumer sources.
``ci/fortran_abi.sh`` does that for ``flang`` and ``ifx``.
It does so when those compilers are on ``PATH``.
``librgmin`` is built by cargo, not by the Fortran objects.
The command is ``cargo build --locked --features capi``.
``rgmin_control_from_capnp`` is exported only with ``capi`` and ``conf``.
A program that uses ``rgmin_capnp`` must link that library.
All three build-system integrations reference the library.

- **pkg-config** passes ``-L`` for the directory that holds ``librgmin``.
  A shared build also passes ``-Wl,-rpath,`` for that directory.
  Put the directory before ``$(pkg-config --libs rgmin-fortran)``.
  After a prefix move, pass ``--define-prefix`` to ``pkg-config``.
  ``${prefix}`` is then recomputed from the ``.pc`` file path.

- **CMake** calls ``find_package(rgminFortran REQUIRED)``.
  Link the imported target ``rgmin::fortran``.
  Paths in ``rgminFortranConfig.cmake`` are relative to that file.
  Pass ``-DrgminFortran_CAPI_LIBRARY="$PWD/target/debug/librgmin.so"``.
  Do that when ``librgmin`` is not on the default search path.

.. code:: cmake

    cmake_minimum_required(VERSION 3.16)
    project(app LANGUAGES Fortran)
    find_package(rgminFortran REQUIRED)
    add_executable(app main.f90)
    target_link_libraries(app PRIVATE rgmin::fortran)

- **Meson** resolves ``dependency('rgmin-fortran')`` from ``PKG_CONFIG_PATH``.
  Also pass the link directory for ``librgmin``.

The same checks are ``ci/fortran_abi.sh`` and the pixi task ``fortran-abi``.

What the modules export
-----------------------

``rgmin_ffi`` binds every exported ``rgmin_`` symbol.
The inventory is ``scripts/abi_baseline.txt``.
Fourteen header-inline names are not bound that way.
``rgmin_control_from_capnp`` is not bound in ``rgmin_ffi`` either.
The header-inline names are Fortran procedures in ``rgmin_ffi``.
Those procedures call the ``_sized`` symbols.
They pass ``c_sizeof`` of ``rgmin_control_t``.
The legacy plain-name symbols stay unbound.
``rgmin_control_default`` calls ``rgmin_control_init``.
The call passes the address and size of a ``rgmin_control_t``.
``rgmin_control_from_capnp`` is the only procedure in ``rgmin_capnp``.
C ``enum`` values are ``integer(c_int32_t)``.
Unsigned C integers are signed Fortran integers of the same width.
The bit pattern is unchanged.
``RGMIN_ABI_VERSION_MAJOR`` is 1.
``RGMIN_ABI_VERSION_MINOR`` is 79.
``RGMIN_ABI_LAYOUT_REVISION`` is 7.
``rgmin_abi_stamp`` returns that record by value.
``rgmin_abi_compatible`` accepts a pointer to that record.
It rejects a different major or layout revision.
``rgmin_version`` and ``rgmin_last_error`` are borrowed C strings.
``version_string`` and ``last_error_string`` copy them.
The copies are allocatable Fortran character strings.
The library retains that borrowed C pointer.
``last_error`` stays valid until the next rgmin call on the thread.

Three C enumerators differ from three C functions only by case.
The enumerators are ``RGMIN_MANIFOLD_STIEFEL`` and ``RGMIN_MANIFOLD_SPD``.
The third enumerator is ``RGMIN_MANIFOLD_RIGID_QUOTIENT``.
The functions are ``rgmin_manifold_stiefel`` and ``rgmin_manifold_spd``.
The third function is ``rgmin_manifold_rigid_quotient``.
Fortran has one spelling for each of those pairs.
The procedures are ``rgmin_manifold_stiefel_f`` and ``rgmin_manifold_spd_f``.
The third procedure is ``rgmin_manifold_rigid_quotient_f``.
Each procedure's binding name is that C symbol.
The enumerator parameters keep the C names.

Arrays, indices and callbacks
-----------------------------

``minimize``, ``minimize_hess`` and ``minimize_hvp`` take contiguous arrays.
The arrays have kind ``real(c_double)``.
They borrow each array with ``rgmin_tensor_borrow_cpu_f64``.
They free the tensor with ``rgmin_tensor_free`` before returning.
The Fortran array must stay allocated and unmoved for that call.
An empty array returns ``RGMIN_INVALID_PARAMETER`` without a callback.
An omitted optional ``user`` pointer becomes ``c_null_ptr``.
A null session is passed to the C function.
That call returns ``RGMIN_INVALID_PARAMETER`` and stores ``rgmin_last_error``.
The null check belongs to that C function.
C array indices are zero-based.
The ``i``, ``j`` and ``vertex`` fields of ``rgmin_bond_t`` are zero-based.
The same fields of ``rgmin_angle_t`` are zero-based.
Fortran arrays are one-based.
A callback receives the tensor elements in storage order.
The view is a rank-1 Fortran array.

A Fortran procedure and a raw ``c_funptr`` are both accepted.
The Fortran procedure is reached through a ``bind(C)`` trampoline.
An internal procedure needs that trampoline before ``c_funloc`` can take it.
The procedure and its user pointer need to stay valid only for that call.
gfortran passes an internal procedure through a trampoline on the stack.
The linker then warns that the program requires an executable stack.
A module procedure as the callback needs no trampoline.
``callback_funptr`` returns the trampoline for one of ten names.
The names are ``eval``, ``grad``, ``hess``, ``evalgrad`` and ``curv``.
They also include ``hvp``, ``precond``, ``vec_precond``, ``h0`` and ``highs``.
The C ``user`` argument is the address of an ``rgmin_callbacks`` value.
The matching procedure pointer of that value is associated.
There is no module-level callback.
A nested ``minimize`` keeps its own ``rgmin_callbacks`` value.
The caller's callback value stays in place.
A Fortran procedure may return a status other than ``RGMIN_SUCCESS``.
That status is the status the caller observes.
``solver_handle%set_highs_callback`` stores a HiGHS callback.
A later call clears it, and releasing the session clears it too.
The callback may run on any thread that steps the session.
The procedure and the user pointer stay valid for that whole lifetime.
Release leaves that callback idle.
A library built without the ``highs`` feature returns 1.
The session keeps the callback it already had.
The heap record for that callback is dropped when the setter fails.

Handles
-------

``solver_handle`` and ``constraints_handle`` each own one C pointer.
``linesearch_handle`` and ``lbfgs_pairs_handle`` each own one C pointer.
``rigid_workspace_handle`` and ``manifold_handle`` each own one C pointer.
``objective_handle`` also owns one C pointer.
``create`` is available where the C constructor takes no extra buffers.
That covers a solver, an L-BFGS pair store and a rigid workspace.
A failed solver or L-BFGS ``create`` leaves that handle unchanged.
``lbfgs_pairs_handle%push`` appends one pair to that handle.
``lbfgs_pairs_handle%count`` reports how many pairs that handle stores.
Either call returns ``RGMIN_INVALID_PARAMETER`` when the handle is empty.
``adopt`` takes ownership of a pointer the program already obtained.
Assigning one handle to another stops with ``error stop``.
The stop code is ``RGMIN_HANDLE_NOT_ASSIGNABLE``.
The process exits with code 17, including when both handles are empty.
``allocate(copy, source=live)`` shares that session's owner.
The first finalizer frees the session.
A dead copy returns ``RGMIN_INVALID_PARAMETER`` from step, push, and count.
``set_highs_callback`` on a dead copy returns the same status.
A later move or release leaves that session freed.
``create`` on one copy attaches a new owner.
``adopt`` does the same.
The other copies of the old owner stay dead.
A move of a handle onto itself does nothing.
A move between two live copies of one owner does nothing.
``move_from`` and ``release`` return no status.
A move from a dead copy leaves a live destination in place.
The source and the destination stay as they are.
A move from a handle that was never created frees the destination.
That move transfers nothing.
If ``a`` has a different live owner, ``b%move_from(a)`` leaves ``a`` empty.
That call transfers the session from ``a``.
When ``b`` holds a live session, that call frees ``b``'s session first.
``call a%release()`` frees the session and marks that owner dead.
A later move from the released handle leaves a live destination in place.
Freeing a null pointer is a no-op.
A runtime-sized array uses ``allocate(items(n), mold=proto)``.
``proto`` is an empty scalar of that handle type.
gfortran with ``-std=f2008 -Werror`` rejects ``allocate(items(n))``.
It also rejects ``type(solver_handle) :: items(n)`` when ``n`` is not constant.
Under Fortran 2008 a local variable of a procedure is finalized on return.
Each element of an array of handles is finalized the same way.
A variable in the main program is not finalized.
Call ``release`` in a main program when the session must be freed before exit.
``eindir_abi_stamp_t`` is a value returned by ``eindir_core_abi_stamp``.
It is a plain value.
Assignment copies that value.
The objective handle's finalizer calls ``eindir_objective_free``.
The caller of ``rgmin_minimize_eindir`` keeps ownership of the objective.

Rosenbrock
----------

This program minimizes the Rosenbrock function from ``(-1.2, 1)``.
The function is two-dimensional, and the method is L-BFGS.
It expects ``RGMIN_SUCCESS`` and a point near ``(1, 1)``.

.. code:: fortran

    program rgmin_rosenbrock
      use, intrinsic :: iso_c_binding
      use rgmin
      implicit none
      real(c_double), target :: x(2)
      type(rgmin_control_t), target :: ctrl
      type(rgmin_report_t), target :: report
      integer(c_int32_t) :: status
      x = [-1.2_c_double, 1.0_c_double]
      ctrl = rgmin_control_default()
      ctrl%maxiter = 200_c_size_t
      ctrl%gtol = 1.0e-10_c_double
      ctrl%istep = 0.1_c_double
      ctrl%memory = 10_c_size_t
      ctrl%maxmove = 0.0_c_double
      ctrl%noise_eps = 0.0_c_double
      ctrl%noise_c = 0.0_c_double
      ctrl%require_convergence = 0_c_int32_t
      ctrl%noise_eps_f = 0.0_c_double
      call minimize(rosen_eval, rosen_grad, x, ctrl, RGMIN_LBFGS, report, status)
      if (status /= RGMIN_SUCCESS) stop 1
      if (report%value >= 1.0e-6_c_double) stop 2
      if (abs(x(1) - 1.0_c_double) >= 1.0e-3_c_double) stop 3
      if (abs(x(2) - 1.0_c_double) >= 1.0e-3_c_double) stop 4
    contains
      subroutine rosen_eval(point, value, status, user)
        real(c_double), intent(in) :: point(:)
        real(c_double), intent(out) :: value
        integer(c_int32_t), intent(out) :: status
        type(c_ptr), intent(in) :: user
        real(c_double) :: gap
        if (c_associated(user) .or. size(point) /= 2) then
          status = RGMIN_INVALID_PARAMETER
          value = 0.0_c_double
          return
        end if
        gap = point(2) - point(1) * point(1)
        value = 100.0_c_double * gap * gap + (1.0_c_double - point(1))**2
        status = RGMIN_SUCCESS
      end subroutine rosen_eval
      subroutine rosen_grad(point, gradient, status, user)
        real(c_double), intent(in) :: point(:)
        real(c_double), intent(inout) :: gradient(:)
        integer(c_int32_t), intent(out) :: status
        type(c_ptr), intent(in) :: user
        real(c_double) :: gap
        if (c_associated(user) .or. size(point) /= 2 .or. size(gradient) /= 2) then
          status = RGMIN_INVALID_PARAMETER
          return
        end if
        gap = point(2) - point(1) * point(1)
        gradient(1) = -400.0_c_double * point(1) * gap + 2.0_c_double * (point(1) - 1.0_c_double)
        gradient(2) = 200.0_c_double * gap
        status = RGMIN_SUCCESS
      end subroutine rosen_grad
    end program rgmin_rosenbrock
