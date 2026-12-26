program test_layout
  use, intrinsic :: iso_c_binding
  use rgmin
  implicit none
  integer :: fail
  character(len=512) :: path
  integer :: unit, ios, nkeys
  character(len=160) :: keys(768)
  integer(c_intptr_t) :: vals(768)
  character(len=256) :: line
  character(len=64) :: tag, struct_name, field
  integer(c_intptr_t) :: number
  fail = 0
  nkeys = 0
  call get_command_argument(1, path)
  if (len_trim(path) == 0) stop 2
  open(newunit=unit, file=trim(path), status='old', action='read', iostat=ios)
  if (ios /= 0) stop 3
  do
    read(unit, '(A)', iostat=ios) line
    if (ios /= 0) exit
    if (line(1:4) == 'SIZE') then
      read(line, *) tag, struct_name, number
      nkeys = nkeys + 1
      keys(nkeys) = trim(struct_name)
      vals(nkeys) = number
    else if (line(1:3) == 'OFF') then
      read(line, *) tag, struct_name, field, number
      nkeys = nkeys + 1
      keys(nkeys) = trim(struct_name) // '.' // trim(field)
      vals(nkeys) = number
    end if
  end do
  close(unit)
  block
    type(DLPackVersion), target :: sample
    integer(c_intptr_t) :: base
    base = transfer(c_loc(sample), base)
    call expect_size('DLPackVersion', int(c_sizeof(sample), c_intptr_t), keys, vals, nkeys, fail)
    call expect_off('DLPackVersion', 'major', base, transfer(c_loc(sample%major), base), keys, &
      vals, nkeys, fail)
    call expect_off('DLPackVersion', 'minor', base, transfer(c_loc(sample%minor), base), keys, &
      vals, nkeys, fail)
  end block
  block
    type(DLDevice), target :: sample
    integer(c_intptr_t) :: base
    base = transfer(c_loc(sample), base)
    call expect_size('DLDevice', int(c_sizeof(sample), c_intptr_t), keys, vals, nkeys, fail)
    call expect_off('DLDevice', 'device_type', base, transfer(c_loc(sample%device_type), base), &
      keys, vals, nkeys, fail)
    call expect_off('DLDevice', 'device_id', base, transfer(c_loc(sample%device_id), base), keys, &
      vals, nkeys, fail)
  end block
  block
    type(DLDataType), target :: sample
    integer(c_intptr_t) :: base
    base = transfer(c_loc(sample), base)
    call expect_size('DLDataType', int(c_sizeof(sample), c_intptr_t), keys, vals, nkeys, fail)
    call expect_off('DLDataType', 'code', base, transfer(c_loc(sample%code), base), keys, vals, &
      nkeys, fail)
    call expect_off('DLDataType', 'bits', base, transfer(c_loc(sample%bits), base), keys, vals, &
      nkeys, fail)
    call expect_off('DLDataType', 'lanes', base, transfer(c_loc(sample%lanes), base), keys, vals, &
      nkeys, fail)
  end block
  block
    type(DLTensor), target :: sample
    integer(c_intptr_t) :: base
    base = transfer(c_loc(sample), base)
    call expect_size('DLTensor', int(c_sizeof(sample), c_intptr_t), keys, vals, nkeys, fail)
    call expect_off('DLTensor', 'data', base, transfer(c_loc(sample%data), base), keys, vals, &
      nkeys, fail)
    call expect_off('DLTensor', 'device', base, transfer(c_loc(sample%device), base), keys, vals, &
      nkeys, fail)
    call expect_off('DLTensor', 'ndim', base, transfer(c_loc(sample%ndim), base), keys, vals, &
      nkeys, fail)
    call expect_off('DLTensor', 'dtype', base, transfer(c_loc(sample%dtype), base), keys, vals, &
      nkeys, fail)
    call expect_off('DLTensor', 'shape', base, transfer(c_loc(sample%shape), base), keys, vals, &
      nkeys, fail)
    call expect_off('DLTensor', 'strides', base, transfer(c_loc(sample%strides), base), keys, vals, &
      nkeys, fail)
    call expect_off('DLTensor', 'byte_offset', base, transfer(c_loc(sample%byte_offset), base), &
      keys, vals, nkeys, fail)
  end block
  block
    type(DLManagedTensorVersioned), target :: sample
    integer(c_intptr_t) :: base
    base = transfer(c_loc(sample), base)
    call expect_size('DLManagedTensorVersioned', int(c_sizeof(sample), c_intptr_t), keys, vals, nkeys, fail)
    call expect_off('DLManagedTensorVersioned', 'version', base, transfer(c_loc(sample%version), &
      base), keys, vals, nkeys, fail)
    call expect_off('DLManagedTensorVersioned', 'manager_ctx', base, &
      transfer(c_loc(sample%manager_ctx), base), keys, vals, nkeys, fail)
    call expect_off('DLManagedTensorVersioned', 'deleter', base, transfer(c_loc(sample%deleter), &
      base), keys, vals, nkeys, fail)
    call expect_off('DLManagedTensorVersioned', 'flags', base, transfer(c_loc(sample%flags), base), &
      keys, vals, nkeys, fail)
    call expect_off('DLManagedTensorVersioned', 'dl_tensor', base, &
      transfer(c_loc(sample%dl_tensor), base), keys, vals, nkeys, fail)
  end block
  block
    type(eindir_abi_stamp_t), target :: sample
    integer(c_intptr_t) :: base
    base = transfer(c_loc(sample), base)
    call expect_size('eindir_abi_stamp_t', int(c_sizeof(sample), c_intptr_t), keys, vals, nkeys, fail)
    call expect_off('eindir_abi_stamp_t', 'abi_major', base, transfer(c_loc(sample%abi_major), &
      base), keys, vals, nkeys, fail)
    call expect_off('eindir_abi_stamp_t', 'abi_minor', base, transfer(c_loc(sample%abi_minor), &
      base), keys, vals, nkeys, fail)
    call expect_off('eindir_abi_stamp_t', 'objective_layout', base, &
      transfer(c_loc(sample%objective_layout), base), keys, vals, nkeys, fail)
    call expect_off('eindir_abi_stamp_t', 'objective_size', base, &
      transfer(c_loc(sample%objective_size), base), keys, vals, nkeys, fail)
    call expect_off('eindir_abi_stamp_t', 'objective_align', base, &
      transfer(c_loc(sample%objective_align), base), keys, vals, nkeys, fail)
    call expect_off('eindir_abi_stamp_t', 'dlpack_major', base, &
      transfer(c_loc(sample%dlpack_major), base), keys, vals, nkeys, fail)
    call expect_off('eindir_abi_stamp_t', 'dlpack_minor', base, &
      transfer(c_loc(sample%dlpack_minor), base), keys, vals, nkeys, fail)
    call expect_off('eindir_abi_stamp_t', 'features', base, transfer(c_loc(sample%features), base), &
      keys, vals, nkeys, fail)
  end block
  block
    type(rgmin_abi_stamp_t), target :: sample
    integer(c_intptr_t) :: base
    base = transfer(c_loc(sample), base)
    call expect_size('rgmin_abi_stamp_t', int(c_sizeof(sample), c_intptr_t), keys, vals, nkeys, fail)
    call expect_off('rgmin_abi_stamp_t', 'abi_major', base, transfer(c_loc(sample%abi_major), &
      base), keys, vals, nkeys, fail)
    call expect_off('rgmin_abi_stamp_t', 'abi_minor', base, transfer(c_loc(sample%abi_minor), &
      base), keys, vals, nkeys, fail)
    call expect_off('rgmin_abi_stamp_t', 'layout_revision', base, &
      transfer(c_loc(sample%layout_revision), base), keys, vals, nkeys, fail)
  end block
  block
    type(rgmin_control_t), target :: sample
    integer(c_intptr_t) :: base
    base = transfer(c_loc(sample), base)
    call expect_size('rgmin_control_t', int(c_sizeof(sample), c_intptr_t), keys, vals, nkeys, fail)
    call expect_off('rgmin_control_t', 'maxiter', base, transfer(c_loc(sample%maxiter), base), &
      keys, vals, nkeys, fail)
    call expect_off('rgmin_control_t', 'gtol', base, transfer(c_loc(sample%gtol), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_control_t', 'istep', base, transfer(c_loc(sample%istep), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_control_t', 'memory', base, transfer(c_loc(sample%memory), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_control_t', 'maxmove', base, transfer(c_loc(sample%maxmove), base), &
      keys, vals, nkeys, fail)
    call expect_off('rgmin_control_t', 'noise_eps', base, transfer(c_loc(sample%noise_eps), base), &
      keys, vals, nkeys, fail)
    call expect_off('rgmin_control_t', 'noise_c', base, transfer(c_loc(sample%noise_c), base), &
      keys, vals, nkeys, fail)
    call expect_off('rgmin_control_t', 'require_convergence', base, &
      transfer(c_loc(sample%require_convergence), base), keys, vals, nkeys, fail)
    call expect_off('rgmin_control_t', 'noise_eps_f', base, transfer(c_loc(sample%noise_eps_f), &
      base), keys, vals, nkeys, fail)
    call expect_off('rgmin_control_t', 'observer', base, transfer(c_loc(sample%observer), &
      base), keys, vals, nkeys, fail)
    call expect_off('rgmin_control_t', 'observer_user', base, &
      transfer(c_loc(sample%observer_user), base), keys, vals, nkeys, fail)
  end block
  block
    type(rgmin_report_t), target :: sample
    integer(c_intptr_t) :: base
    base = transfer(c_loc(sample), base)
    call expect_size('rgmin_report_t', int(c_sizeof(sample), c_intptr_t), keys, vals, nkeys, fail)
    call expect_off('rgmin_report_t', 'value', base, transfer(c_loc(sample%value), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_report_t', 'steps', base, transfer(c_loc(sample%steps), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_report_t', 'grad_norm', base, transfer(c_loc(sample%grad_norm), base), &
      keys, vals, nkeys, fail)
    call expect_off('rgmin_report_t', 'stop', base, transfer(c_loc(sample%stop), base), keys, vals, &
      nkeys, fail)
    call expect_off('rgmin_report_t', 'converged', base, transfer(c_loc(sample%converged), base), &
      keys, vals, nkeys, fail)
  end block
  block
    type(rgmin_exp_t), target :: sample
    integer(c_intptr_t) :: base
    base = transfer(c_loc(sample), base)
    call expect_size('rgmin_exp_t', int(c_sizeof(sample), c_intptr_t), keys, vals, nkeys, fail)
    call expect_off('rgmin_exp_t', 'a', base, transfer(c_loc(sample%a), base), keys, vals, nkeys, &
      fail)
    call expect_off('rgmin_exp_t', 'c_stab', base, transfer(c_loc(sample%c_stab), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_exp_t', 'mu', base, transfer(c_loc(sample%mu), base), keys, vals, nkeys, &
      fail)
    call expect_off('rgmin_exp_t', 'r_nn', base, transfer(c_loc(sample%r_nn), base), keys, vals, &
      nkeys, fail)
    call expect_off('rgmin_exp_t', 'r_cut', base, transfer(c_loc(sample%r_cut), base), keys, vals, &
      nkeys, fail)
    call expect_off('rgmin_exp_t', 'length_x', base, transfer(c_loc(sample%length_x), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_exp_t', 'length_y', base, transfer(c_loc(sample%length_y), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_exp_t', 'length_z', base, transfer(c_loc(sample%length_z), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_exp_t', 'recalc_mu', base, transfer(c_loc(sample%recalc_mu), base), &
      keys, vals, nkeys, fail)
  end block
  block
    type(rgmin_bond_t), target :: sample
    integer(c_intptr_t) :: base
    base = transfer(c_loc(sample), base)
    call expect_size('rgmin_bond_t', int(c_sizeof(sample), c_intptr_t), keys, vals, nkeys, fail)
    call expect_off('rgmin_bond_t', 'i', base, transfer(c_loc(sample%i), base), keys, vals, nkeys, &
      fail)
    call expect_off('rgmin_bond_t', 'j', base, transfer(c_loc(sample%j), base), keys, vals, nkeys, &
      fail)
    call expect_off('rgmin_bond_t', 'k', base, transfer(c_loc(sample%k), base), keys, vals, nkeys, &
      fail)
  end block
  block
    type(rgmin_angle_t), target :: sample
    integer(c_intptr_t) :: base
    base = transfer(c_loc(sample), base)
    call expect_size('rgmin_angle_t', int(c_sizeof(sample), c_intptr_t), keys, vals, nkeys, fail)
    call expect_off('rgmin_angle_t', 'i', base, transfer(c_loc(sample%i), base), keys, vals, nkeys, &
      fail)
    call expect_off('rgmin_angle_t', 'vertex', base, transfer(c_loc(sample%vertex), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_angle_t', 'k', base, transfer(c_loc(sample%k), base), keys, vals, nkeys, &
      fail)
    call expect_off('rgmin_angle_t', 'k_theta', base, transfer(c_loc(sample%k_theta), base), keys, &
      vals, nkeys, fail)
  end block
  block
    type(rgmin_precon_t), target :: sample
    integer(c_intptr_t) :: base
    base = transfer(c_loc(sample), base)
    call expect_size('rgmin_precon_t', int(c_sizeof(sample), c_intptr_t), keys, vals, nkeys, fail)
    call expect_off('rgmin_precon_t', 'struct_size', base, transfer(c_loc(sample%struct_size), &
      base), keys, vals, nkeys, fail)
    call expect_off('rgmin_precon_t', 'kind', base, transfer(c_loc(sample%kind), base), keys, vals, &
      nkeys, fail)
    call expect_off('rgmin_precon_t', 'c_stab', base, transfer(c_loc(sample%c_stab), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_precon_t', 'mu', base, transfer(c_loc(sample%mu), base), keys, vals, &
      nkeys, fail)
    call expect_off('rgmin_precon_t', 'r_cut', base, transfer(c_loc(sample%r_cut), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_precon_t', 'cell', base, transfer(c_loc(sample%cell), base), keys, vals, &
      nkeys, fail)
    call expect_off('rgmin_precon_t', 'numbers', base, transfer(c_loc(sample%numbers), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_precon_t', 'natoms', base, transfer(c_loc(sample%natoms), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_precon_t', 'ghost_z', base, transfer(c_loc(sample%ghost_z), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_precon_t', 'ghost_pos', base, transfer(c_loc(sample%ghost_pos), base), &
      keys, vals, nkeys, fail)
    call expect_off('rgmin_precon_t', 'nghost', base, transfer(c_loc(sample%nghost), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_precon_t', 'nbr_i', base, transfer(c_loc(sample%nbr_i), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_precon_t', 'nbr_j', base, transfer(c_loc(sample%nbr_j), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_precon_t', 'nbr_r', base, transfer(c_loc(sample%nbr_r), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_precon_t', 'npairs', base, transfer(c_loc(sample%npairs), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_precon_t', 'anchor_i', base, transfer(c_loc(sample%anchor_i), base), &
      keys, vals, nkeys, fail)
    call expect_off('rgmin_precon_t', 'anchor_r', base, transfer(c_loc(sample%anchor_r), base), &
      keys, vals, nkeys, fail)
    call expect_off('rgmin_precon_t', 'nanchor', base, transfer(c_loc(sample%nanchor), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_precon_t', 'exp_a', base, transfer(c_loc(sample%exp_a), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_precon_t', 'bonds', base, transfer(c_loc(sample%bonds), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_precon_t', 'nbonds', base, transfer(c_loc(sample%nbonds), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_precon_t', 'angles', base, transfer(c_loc(sample%angles), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_precon_t', 'nangles', base, transfer(c_loc(sample%nangles), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_precon_t', 'dihedrals', base, transfer(c_loc(sample%dihedrals), base), &
      keys, vals, nkeys, fail)
    call expect_off('rgmin_precon_t', 'geometry_kind', base, transfer(c_loc(sample%geometry_kind), &
      base), keys, vals, nkeys, fail)
  end block
  block
    type(rgmin_rcg_options_t), target :: sample
    integer(c_intptr_t) :: base
    base = transfer(c_loc(sample), base)
    call expect_size('rgmin_rcg_options_t', int(c_sizeof(sample), c_intptr_t), keys, vals, nkeys, fail)
    call expect_off('rgmin_rcg_options_t', 'beta', base, transfer(c_loc(sample%beta), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_rcg_options_t', 'transport', base, transfer(c_loc(sample%transport), &
      base), keys, vals, nkeys, fail)
    call expect_off('rgmin_rcg_options_t', 'linesearch', base, transfer(c_loc(sample%linesearch), &
      base), keys, vals, nkeys, fail)
    call expect_off('rgmin_rcg_options_t', 'grad_tol', base, transfer(c_loc(sample%grad_tol), &
      base), keys, vals, nkeys, fail)
    call expect_off('rgmin_rcg_options_t', 'max_iter', base, transfer(c_loc(sample%max_iter), &
      base), keys, vals, nkeys, fail)
    call expect_off('rgmin_rcg_options_t', 'initial_step', base, &
      transfer(c_loc(sample%initial_step), base), keys, vals, nkeys, fail)
  end block
  block
    type(rgmin_scg_params_t), target :: sample
    integer(c_intptr_t) :: base
    base = transfer(c_loc(sample), base)
    call expect_size('rgmin_scg_params_t', int(c_sizeof(sample), c_intptr_t), keys, vals, nkeys, fail)
    call expect_off('rgmin_scg_params_t', 'sigma0', base, transfer(c_loc(sample%sigma0), base), &
      keys, vals, nkeys, fail)
    call expect_off('rgmin_scg_params_t', 'lambda', base, transfer(c_loc(sample%lambda), base), &
      keys, vals, nkeys, fail)
    call expect_off('rgmin_scg_params_t', 'lambda_limit', base, &
      transfer(c_loc(sample%lambda_limit), base), keys, vals, nkeys, fail)
    call expect_off('rgmin_scg_params_t', 'tol_sol', base, transfer(c_loc(sample%tol_sol), base), &
      keys, vals, nkeys, fail)
    call expect_off('rgmin_scg_params_t', 'tol_func', base, transfer(c_loc(sample%tol_func), base), &
      keys, vals, nkeys, fail)
    call expect_off('rgmin_scg_params_t', 'conjugacy', base, transfer(c_loc(sample%conjugacy), &
      base), keys, vals, nkeys, fail)
  end block
  block
    type(rgmin_scg_options_t), target :: sample
    integer(c_intptr_t) :: base
    base = transfer(c_loc(sample), base)
    call expect_size('rgmin_scg_options_t', int(c_sizeof(sample), c_intptr_t), keys, vals, nkeys, fail)
    call expect_off('rgmin_scg_options_t', 'step_tolerance', base, &
      transfer(c_loc(sample%step_tolerance), base), keys, vals, nkeys, fail)
  end block
  block
    type(rgmin_rlbfgs_t), target :: sample
    integer(c_intptr_t) :: base
    base = transfer(c_loc(sample), base)
    call expect_size('rgmin_rlbfgs_t', int(c_sizeof(sample), c_intptr_t), keys, vals, nkeys, fail)
    call expect_off('rgmin_rlbfgs_t', 'memory', base, transfer(c_loc(sample%memory), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_rlbfgs_t', 'cautious_slope', base, &
      transfer(c_loc(sample%cautious_slope), base), keys, vals, nkeys, fail)
    call expect_off('rgmin_rlbfgs_t', 'armijo', base, transfer(c_loc(sample%armijo), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_rlbfgs_t', 'backtrack', base, transfer(c_loc(sample%backtrack), base), &
      keys, vals, nkeys, fail)
    call expect_off('rgmin_rlbfgs_t', 'linesearch_max', base, &
      transfer(c_loc(sample%linesearch_max), base), keys, vals, nkeys, fail)
    call expect_off('rgmin_rlbfgs_t', 'grad_ratio', base, transfer(c_loc(sample%grad_ratio), base), &
      keys, vals, nkeys, fail)
  end block
  block
    type(rgmin_eigen_params_t), target :: sample
    integer(c_intptr_t) :: base
    base = transfer(c_loc(sample), base)
    call expect_size('rgmin_eigen_params_t', int(c_sizeof(sample), c_intptr_t), keys, vals, nkeys, fail)
    call expect_off('rgmin_eigen_params_t', 'kind', base, transfer(c_loc(sample%kind), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_eigen_params_t', 'nev', base, transfer(c_loc(sample%nev), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_eigen_params_t', 'krylov', base, transfer(c_loc(sample%krylov), base), &
      keys, vals, nkeys, fail)
    call expect_off('rgmin_eigen_params_t', 'max_iter', base, transfer(c_loc(sample%max_iter), &
      base), keys, vals, nkeys, fail)
    call expect_off('rgmin_eigen_params_t', 'tol', base, transfer(c_loc(sample%tol), base), keys, &
      vals, nkeys, fail)
  end block
  block
    type(rgmin_lowest_mode_t), target :: sample
    integer(c_intptr_t) :: base
    base = transfer(c_loc(sample), base)
    call expect_size('rgmin_lowest_mode_t', int(c_sizeof(sample), c_intptr_t), keys, vals, nkeys, fail)
    call expect_off('rgmin_lowest_mode_t', 'value', base, transfer(c_loc(sample%value), base), &
      keys, vals, nkeys, fail)
    call expect_off('rgmin_lowest_mode_t', 'actions', base, transfer(c_loc(sample%actions), base), &
      keys, vals, nkeys, fail)
  end block
  block
    type(rgmin_eigen_options_t), target :: sample
    integer(c_intptr_t) :: base
    base = transfer(c_loc(sample), base)
    call expect_size('rgmin_eigen_options_t', int(c_sizeof(sample), c_intptr_t), keys, vals, nkeys, fail)
    call expect_off('rgmin_eigen_options_t', 'degree', base, transfer(c_loc(sample%degree), base), &
      keys, vals, nkeys, fail)
    call expect_off('rgmin_eigen_options_t', 'extra', base, transfer(c_loc(sample%extra), base), &
      keys, vals, nkeys, fail)
  end block
  block
    type(rgmin_eigenpair_t), target :: sample
    integer(c_intptr_t) :: base
    base = transfer(c_loc(sample), base)
    call expect_size('rgmin_eigenpair_t', int(c_sizeof(sample), c_intptr_t), keys, vals, nkeys, fail)
    call expect_off('rgmin_eigenpair_t', 'value', base, transfer(c_loc(sample%value), base), keys, &
      vals, nkeys, fail)
    call expect_off('rgmin_eigenpair_t', 'actions', base, transfer(c_loc(sample%actions), base), &
      keys, vals, nkeys, fail)
  end block
  block
    type(rgmin_eigenpair_ex_t), target :: sample
    integer(c_intptr_t) :: base
    base = transfer(c_loc(sample), base)
    call expect_size('rgmin_eigenpair_ex_t', int(c_sizeof(sample), c_intptr_t), keys, vals, nkeys, fail)
    call expect_off('rgmin_eigenpair_ex_t', 'value', base, transfer(c_loc(sample%value), base), &
      keys, vals, nkeys, fail)
    call expect_off('rgmin_eigenpair_ex_t', 'actions', base, transfer(c_loc(sample%actions), base), &
      keys, vals, nkeys, fail)
    call expect_off('rgmin_eigenpair_ex_t', 'residual', base, transfer(c_loc(sample%residual), &
      base), keys, vals, nkeys, fail)
    call expect_off('rgmin_eigenpair_ex_t', 'converged', base, transfer(c_loc(sample%converged), &
      base), keys, vals, nkeys, fail)
  end block
  block
    type(rgmin_rtr_tcg_result_t), target :: sample
    integer(c_intptr_t) :: base
    base = transfer(c_loc(sample), base)
    call expect_size('rgmin_rtr_tcg_result_t', int(c_sizeof(sample), c_intptr_t), keys, vals, nkeys, fail)
    call expect_off('rgmin_rtr_tcg_result_t', 'model_decrease', base, &
      transfer(c_loc(sample%model_decrease), base), keys, vals, nkeys, fail)
    call expect_off('rgmin_rtr_tcg_result_t', 'eta_norm', base, transfer(c_loc(sample%eta_norm), &
      base), keys, vals, nkeys, fail)
    call expect_off('rgmin_rtr_tcg_result_t', 'stop', base, transfer(c_loc(sample%stop), base), &
      keys, vals, nkeys, fail)
    call expect_off('rgmin_rtr_tcg_result_t', 'iterations', base, &
      transfer(c_loc(sample%iterations), base), keys, vals, nkeys, fail)
  end block
  if (fail /= 0) stop 1
contains
  subroutine expect_size(struct_name, actual, keys, vals, nkeys, fail)
    character(len=*), intent(in) :: struct_name
    integer(c_intptr_t), intent(in) :: actual
    character(len=160), intent(in) :: keys(:)
    integer(c_intptr_t), intent(in) :: vals(:)
    integer, intent(in) :: nkeys
    integer, intent(inout) :: fail
    integer(c_intptr_t) :: expect
    expect = lookup(struct_name, keys, vals, nkeys)
    if (actual /= expect) then
      write(*, '(A,A,A,I0,A,I0)') 'size ', struct_name, ' fortran ', actual, ' c ', expect
      fail = fail + 1
    end if
  end subroutine expect_size
  subroutine expect_off(struct_name, field, base, addr, keys, vals, nkeys, fail)
    character(len=*), intent(in) :: struct_name, field
    integer(c_intptr_t), intent(in) :: base, addr
    character(len=160), intent(in) :: keys(:)
    integer(c_intptr_t), intent(in) :: vals(:)
    integer, intent(in) :: nkeys
    integer, intent(inout) :: fail
    integer(c_intptr_t) :: expect, actual
    actual = addr - base
    expect = lookup(trim(struct_name) // '.' // trim(field), keys, vals, nkeys)
    if (actual /= expect) then
      write(*, '(A,A,A,A,A,I0,A,I0)') 'offset ', struct_name, '%', field, ' fortran ', actual, ' c ', expect
      fail = fail + 1
    end if
  end subroutine expect_off
  integer(c_intptr_t) function lookup(key, keys, vals, nkeys) result(found)
    character(len=*), intent(in) :: key
    character(len=160), intent(in) :: keys(:)
    integer(c_intptr_t), intent(in) :: vals(:)
    integer, intent(in) :: nkeys
    integer :: i
    do i = 1, nkeys
      if (trim(keys(i)) == trim(key)) then
        found = vals(i)
        return
      end if
    end do
    write(*, '(A,A)') 'missing probe row ', trim(key)
    stop 4
  end function lookup
end program test_layout
