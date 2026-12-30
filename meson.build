project(
    'rgmin',
    'c',
    'cpp',
    version: '2.5.0',
    meson_version: '>=1.3.0',
    default_options: ['buildtype=debugoptimized', 'warning_level=3'],
    license: 'MIT',
)

fs = import('fs')
_msproot = meson.project_source_root()
_incdir = include_directories('include')
if not fs.is_file(_msproot / 'include' / 'xts.h')
    error('missing shipped header include/xts.h')
endif

cc = meson.get_compiler('c')
cpp = meson.get_compiler('cpp')
cargo_prog = find_program('cargo', required: true)
_py = find_program('python3', 'python')

# Native Cargo dependencies share the consumer's compiler and libc ABI.
_cargo_env = {
    'CC': ' '.join(cc.cmd_array()),
    'CXX': ' '.join(cpp.cmd_array()),
    'RGMIN_NATIVE_TOOLCHAIN': cc.get_id() + ':' + cc.version() + '/' + cpp.get_id() + ':' + cpp.version(),
}

# Native Rust and C objects use one linker and libc ABI.
rustc_prog = find_program('rustc', required: true)
_rust_host = ''
foreach line : run_command(rustc_prog, '-vV', check: true).stdout().split('\n')
    if line.startswith('host: ')
        _rust_host = line.substring(6).strip()
    endif
endforeach
if _rust_host == ''
    error('rustc did not report its host target')
endif
_rust_linker_key = 'CARGO_TARGET_' + _rust_host.to_upper().replace('-', '_') + '_LINKER'
_cargo_env += {_rust_linker_key: cc.cmd_array()[-1]}

_rust_sys_deps = [dependency('threads')]
if host_machine.system() == 'linux'
    # Name-only: find_library('dl') against a pixi gcc is /usr/lib/libdl.so
    # and Meson records that host dir in the consumer's DT_RPATH.
    if cc.has_link_argument('-ldl')
        _rust_sys_deps += declare_dependency(link_args: ['-ldl'])
    else
        _rust_sys_deps += cc.find_library('dl', required: true)
    endif
    if cc.has_link_argument('-lm')
        _rust_sys_deps += declare_dependency(link_args: ['-lm'])
    else
        _rust_sys_deps += cc.find_library('m', required: true)
    endif
endif

_so = host_machine.system() == 'darwin' ? '.dylib' : '.so'
_cargo_shared = 'librgmin' + _so
_cargo_static = 'librgmin.a'
_profile = get_option('buildtype') == 'debug' ? 'debug' : 'release'

# Cargo rustc compiles src/**/*.rs and reruns on build.rs,
# cbindgen.toml, and include/. depend_files lists that set plus Cargo.lock.
_rgmin_rs_raw = run_command(
    _py,
    '-c',
    'import pathlib, sys; r = pathlib.Path(sys.argv[1]); print("\\n".join(sorted(str(p.relative_to(r)) for p in r.glob("src/**/*.rs"))))',
    _msproot,
    check: true,
).stdout().strip()
if _rgmin_rs_raw != ''
    _rgmin_rs = _rgmin_rs_raw.split('\n')
else
    _rgmin_rs = []
endif

_rgmin_meta = []
foreach _f : ['build.rs', 'cbindgen.toml']
    if not fs.is_file(_msproot / _f)
        error('missing ' + _f)
    endif
    _rgmin_meta += _f
endforeach

_rgmin_inc_raw = run_command(
    _py,
    '-c',
    'import pathlib, sys; r = pathlib.Path(sys.argv[1]); print("\\n".join(sorted(str(p.relative_to(r)) for p in list(r.glob("include/**/*.h")) + list(r.glob("include/**/*.hpp")))))',
    _msproot,
    check: true,
).stdout().strip()
if _rgmin_inc_raw != ''
    _rgmin_inc = _rgmin_inc_raw.split('\n')
else
    error('missing rgmin include headers')
endif

# Report exactly the feature tokens passed to Cargo so consumers can
# check the box and trust-region setters during configuration.
_rgmin_features = get_option('rgmin_features').replace(',', ' ').split()
rgmin_has_highs = 'highs' in _rgmin_features
if rgmin_has_highs and cpp.get_argument_syntax() != 'msvc'
    # HiGHS object files live inside the archive. A C link driver does
    # not supply the C++ runtime. Keep the toolchain's library search path.
    _cxx_runtime = cpp.has_header_symbol('cstddef', '_LIBCPP_VERSION') ? 'c++' : 'stdc++'
    _rust_sys_deps += declare_dependency(link_args: ['-l' + _cxx_runtime])
endif

# The shared library is the C ABI users link. Install it from this
# build. The static archive stays a link input and is not installed.
rgmin_cargo = custom_target(
    'rgmin-cargo',
    input: files('Cargo.toml', 'src/lib.rs'),
    depend_files: files('Cargo.lock') + files(_rgmin_meta) + files(_rgmin_rs) + files(
        _rgmin_inc,
    ),
    output: [_cargo_shared, _cargo_static],
    command: [
        _py,
        files('scripts/meson_cargo_build.py'),
        '--cargo',
        cargo_prog.full_path(),
        '--src-root',
        _msproot,
        '--target-dir',
        meson.current_build_dir() / 'cargo-target',
        '--toolchain-hash-vars',
        'CC,CXX,AR,CFLAGS,CXXFLAGS,CPPFLAGS,CMAKE_TOOLCHAIN_FILE,RGMIN_NATIVE_TOOLCHAIN',
        '--profile',
        _profile,
        '--features',
        ','.join(_rgmin_features),
        '--shared-name',
        _cargo_shared,
        '--static-name',
        _cargo_static,
        '--out-shared',
        '@OUTPUT0@',
        '--out-static',
        '@OUTPUT1@',
    ],
    env: _cargo_env,
    console: true,
    install: not meson.is_subproject(),
    install_dir: [get_option('libdir'), false],
)

# The timing helper is a thin caller of rgmin_minimize. It is not part
# of a default install. The shared library above is what the call runs.
if get_option('with_asv_helper')
    shared_library(
        'rgmin_asv',
        files('benchmarks/asv_quadratic.c'),
        include_directories: _incdir,
        link_with: rgmin_cargo[0],
        install: not meson.is_subproject(),
        install_rpath: '$ORIGIN',
        build_rpath: '$ORIGIN',
    )
endif

rgmin_dep = declare_dependency(
    include_directories: _incdir,
    link_with: rgmin_cargo[1],
    dependencies: _rust_sys_deps,
    compile_args: ['-DUSE_RGMIN'],
)
meson.override_dependency('rgmin', rgmin_dep)

if not meson.is_subproject() and 'capi' in _rgmin_features
    # Use the C linker on the archive, as a parent project does.
    test(
        'c-archive',
        executable(
            'c-archive',
            'tests/cinstall/smoke.c',
            dependencies: rgmin_dep,
        ),
    )
    install_subdir(
        'include',
        install_dir: get_option('includedir'),
        strip_directory: true,
    )
    pkg = import('pkgconfig')
    pkg.generate(
        name: 'rgmin',
        description: 'Local first-order minimization C ABI',
        libraries: ['-L${libdir}', '-lrgmin'],
        extra_cflags: ['-DUSE_RGMIN'],
        variables: {'highs': rgmin_has_highs.to_string('1', '0')},
    )
endif

fortran_opt = get_option('fortran')
if fortran_opt.enabled()
    add_languages('fortran', native: false, required: true)
    subdir('fortran')
    test_finalize = executable(
        'test_finalize',
        files('tests/fortran/test_finalize.f90', 'tests/fortran/free_counter.c'),
        include_directories: _incdir,
        fortran_args: [
            '-std=f2008',
            '-Wall',
            '-Wextra',
            '-Werror',
            '-fcheck=all',
        ],
        c_args: ['-std=c11', '-Wall', '-Wextra', '-Werror'],
        # A custom_target on link_with adds its private directory as a
        # Fortran include. That directory is never created for the Cargo
        # library, and gfortran -Werror rejects the missing path.
        link_with: rgmin_fortran_lib,
        link_depends: rgmin_cargo[0],
        link_args: [
            '-L' + meson.current_build_dir(),
            '-lrgmin',
            '-Wl,--wrap=rgmin_solver_free',
            '-Wl,--wrap=rgmin_lbfgs_pairs_free',
            '-Wl,--wrap=rgmin_rigid_workspace_free',
            '-Wl,--wrap=rgmin_constraints_free',
            '-Wl,--wrap=rgmin_linesearch_free',
            '-Wl,--wrap=rgmin_manifold_free',
            '-Wl,--wrap=eindir_objective_free',
        ],
        build_rpath: '$ORIGIN',
        override_options: ['warning_level=0'],
    )
    test('test_finalize', test_finalize)
endif
