========================
Use the Fortran bindings
========================


The optional Fortran layer is Fortran 2008 and uses ``iso_c_binding``.
Module ``rgmin_ffi`` owns the ``bind(C)`` interfaces, the ``bind(C)`` derived types
and the C constants.
Module ``rgmin`` uses that module and adds Fortran arrays, session handles and
callback trampolines.
``use rgmin`` is the interface a program should use.
Module ``rgmin_capnp`` binds ``rgmin_control_from_capnp`` in its own object file, so
a program that uses only ``rgmin`` still links a library built with the ``capi``
feature alone.

Build and link
--------------

The ``fortran`` feature is off by default in the top-level ``meson.build``.
Build the C ABI library with Cargo, then configure meson with the Fortran
feature enabled.

.. code:: sh

    cargo build --locked --features capi
    meson setup build -Dfortran=enabled -Drgmin_features=capi --buildtype=debug --prefix "$PWD/dist" --libdir=lib
    meson compile -C build
    meson install -C build

The install layout under ``--prefix`` contains:

- ``<libdir>/librgmin_fortran.a``, the compiled Fortran wrapper archive

- ``<includedir>/rgmin/fortran/rgmin_ffi.mod``, ``rgmin.mod`` and ``rgmin_capnp.mod``

- ``<libdir>/pkgconfig/rgmin-fortran.pc``, pkg-config metadata naming
  ``-lrgmin_fortran`` and ``-lrgmin``

- ``<libdir>/cmake/rgminFortran/rgminFortranConfig.cmake`` and its version file,
  defining the ``rgmin::fortran`` imported target

Fortran ``.mod`` files are specific to the compiler vendor and major version.
Configure meson with the same Fortran compiler (``FC=...``) that builds the
consumer, or compile ``fortran/rgmin_ffi.f90`` and then ``fortran/rgmin.f90``
directly alongside the consumer sources.
``ci/fortran_abi.sh`` does that for ``flang`` and ``ifx`` when those compilers are on
``PATH``.
``librgmin`` is built by cargo (``cargo build --locked --features capi``), not by
the Fortran objects.
``rgmin_control_from_capnp`` is exported only when the crate is built with ``capi``
and ``conf``.
A program that uses ``rgmin_capnp`` must link that library.
All three build-system integrations reference the library:

- **pkg-config**: pass ``-L`` (and ``-Wl,-rpath,`` for a shared build) for the
  directory holding ``librgmin`` before ``$(pkg-config --libs rgmin-fortran)``.
  When an installed prefix is moved, pass ``--define-prefix`` to ``pkg-config`` so
  ``${prefix}`` is recomputed from the ``.pc`` file path.

- **CMake**: call ``find_package(rgminFortran REQUIRED)`` and link ``rgmin::fortran``.
  Paths in ``rgminFortranConfig.cmake`` are computed relative to the config file.
  Pass ``-DrgminFortran_CAPI_LIBRARY="$PWD/target/debug/librgmin.so"`` when
  ``librgmin`` is not on the default search path.

.. code:: cmake

    cmake_minimum_required(VERSION 3.16)
    project(app LANGUAGES Fortran)
    find_package(rgminFortran REQUIRED)
    add_executable(app main.f90)
    target_link_libraries(app PRIVATE rgmin::fortran)

- **Meson**: resolve ``dependency('rgmin-fortran')`` from ``PKG_CONFIG_PATH`` and pass
  the link directory for ``librgmin``.

The same checks are ``ci/fortran_abi.sh`` and the pixi task ``fortran-abi``.

What the modules export
-----------------------

``rgmin_ffi`` binds every exported ``rgmin_`` symbol in
``scripts/abi_baseline.txt`` except the fourteen header-inline names and ``rgmin_control_from_capnp``.
The header-inline names are Fortran procedures in
``rgmin_ffi`` that call the ``_sized`` symbols and pass
``c_sizeof`` of ``rgmin_control_t``.
They are not a second ``bind(C)`` of the legacy plain-name symbols.
``rgmin_control_default`` calls ``rgmin_control_init`` with the address and size of
a ``rgmin_control_t``.
``rgmin_control_from_capnp`` is the only procedure in ``rgmin_capnp``.
C ``enum`` values are ``integer(c_int32_t)``.
Unsigned C integers are signed Fortran integers of the same width, and the bit
pattern is unchanged.
``RGMIN_ABI_VERSION_MAJOR`` is 1, ``RGMIN_ABI_VERSION_MINOR`` is 79 and
``RGMIN_ABI_LAYOUT_REVISION`` is 7.
``rgmin_abi_stamp`` returns that record by value.
``rgmin_abi_compatible`` accepts a pointer to it and rejects a different major or
layout revision.
``rgmin_version`` and ``rgmin_last_error`` are borrowed C strings.
``version_string`` and ``last_error_string`` copy them into allocatable Fortran
character strings.
The caller does not free the C pointer.
``last_error`` stays valid until the next rgmin call on the thread.

The C enumerators ``RGMIN_MANIFOLD_STIEFEL``, ``RGMIN_MANIFOLD_SPD`` and
``RGMIN_MANIFOLD_RIGID_QUOTIENT`` differ from the C functions ``rgmin_manifold_stiefel``, ``rgmin_manifold_spd`` and ``rgmin_manifold_rigid_quotient``
only by case.
Fortran has one spelling for each of those pairs, so the procedures are
``rgmin_manifold_stiefel_f``, ``rgmin_manifold_spd_f`` and
``rgmin_manifold_rigid_quotient_f``.
Each still has ``bind(C, name``...)= of the C symbol.
The enumerator parameters keep the C names.

Arrays, indices and callbacks
-----------------------------

``minimize``, ``minimize_hess`` and ``minimize_hvp`` take contiguous ``real(c_double)``
arrays.
They borrow each array with ``rgmin_tensor_borrow_cpu_f64`` and free the tensor
with ``rgmin_tensor_free`` before returning.
The Fortran array must stay allocated and unmoved for that call.
An omitted optional ``user`` pointer becomes ``c_null_ptr``.
A null session is passed to the C function, which returns
``RGMIN_INVALID_PARAMETER`` and stores ``rgmin_last_error``, rather than being
dereferenced in Fortran.
C array indices, and the ``i``, ``j`` and ``vertex`` fields of ``rgmin_bond_t`` and
``rgmin_angle_t``, are zero-based.
Fortran arrays are one-based.
A callback receives the tensor elements in storage order as a rank-1 Fortran
array.

A Fortran procedure and a raw ``c_funptr`` are both accepted.
The Fortran procedure is reached through a ``bind(C)`` trampoline, because
``c_funloc`` cannot take an internal procedure.
The procedure and its user pointer need to stay valid only for that call.
``callback_funptr`` returns the trampoline for ``eval``, ``grad``, ``hess``, ``evalgrad``, ``curv``, ``hvp``, ``precond``, ``vec_precond``,
``h0`` or ``highs``.
The C ``user`` argument is then the address of an ``rgmin_callbacks`` value whose
matching procedure pointer is associated.
There is no module-level callback.
A nested ``minimize`` keeps its own ``rgmin_callbacks`` value, so it does not
replace the caller's.
When the Fortran procedure returns a status other than ``RGMIN_SUCCESS``, that
status is the status the caller observes.
``solver_handle%set_highs_callback`` stores a HiGHS callback until a later call
clears it or the session is released.
The callback may run on any thread that steps the session, so the procedure and
the user pointer stay valid for that whole lifetime.
Releasing the session does not call the callback.
A library built without the ``highs`` feature returns 1 and does not store the
callback.
The heap record for that callback is dropped when the setter fails.

Handles
-------

``solver_handle``, ``constraints_handle``,
``linesearch_handle``, ``lbfgs_pairs_handle``, ``rigid_workspace_handle``, ``manifold_handle``
and ``objective_handle`` own one C pointer each.
``create`` is available where the C constructor takes no extra buffers: a solver,
an L-BFGS pair store and a rigid workspace.
``adopt`` takes ownership of a pointer the program already obtained.
Assignment (``b = a``) stops with ``error stop RGMIN_HANDLE_NOT_ASSIGNABLE`` (exit
code 17), including when both handles are empty.
``call b%move_from(a)`` frees any session ``b`` holds, transfers the pointer, and
leaves ``a`` empty.
A move of a handle onto itself does nothing.
``call a%release()`` frees the session and leaves the handle empty.
Freeing a null pointer is a no-op.
Under Fortran 2008 a local variable of a procedure is finalized when the
procedure returns, and a variable in the main program is not.
Call ``release`` in a main program when the session must be freed before the
process exits.
``eindir_abi_stamp_t`` is a value returned by ``eindir_core_abi_stamp``.
It is not a handle, and assigning it does not free anything.
The objective handle's finalizer calls ``eindir_objective_free``.
The caller of ``rgmin_minimize_eindir`` keeps ownership of the objective.

Rosenbrock
----------

This program minimizes the two-dimensional Rosenbrock function from ``(-1.2, 1)``
with L-BFGS.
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
