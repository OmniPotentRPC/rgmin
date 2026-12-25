fortran_moduledir = get_option('includedir') / 'rgmin' / 'fortran'

# The parent file already defines Cargo targets, so these flags go on
# this target. The project warning level would also pass -Wpedantic.
rgmin_fortran_lib = static_library(
    'rgmin_fortran',
    files('rgmin_ffi.f90', 'rgmin.f90', 'rgmin_highs.f90', 'rgmin_capnp.f90'),
    fortran_args: ['-std=f2008', '-Wall', '-Wextra', '-Werror', '-fcheck=all'],
    override_options: ['warning_level=0'],
    install: true,
)

rgmin_fortran_dep = declare_dependency(
    include_directories: include_directories('.'),
    link_with: rgmin_fortran_lib,
    version: meson.project_version(),
)
meson.override_dependency('rgmin-fortran', rgmin_fortran_dep)

if not meson.is_subproject()
    py = find_program('python3', 'python')
    rgmin_fortran_mod = custom_target(
        'rgmin_fortran_mod',
        output: ['rgmin_ffi.mod', 'rgmin.mod', 'rgmin_capnp.mod'],
        depends: rgmin_fortran_lib,
        build_by_default: true,
        install: true,
        install_dir: fortran_moduledir,
        command: [
            py,
            '-c',
            'import os, shutil, sys\n' +
            'for dst in map(os.path.abspath, sys.argv[2:]):\n' +
            '    name = os.path.basename(dst)\n' +
            '    for dirpath, _, names in os.walk(sys.argv[1]):\n' +
            '        src = os.path.abspath(os.path.join(dirpath, name))\n' +
            '        if name in names and src != dst:\n' +
            '            shutil.copyfile(src, dst)\n' +
            '            break\n' +
            '    else:\n' +
            '        sys.exit(name + " not found under " + sys.argv[1])\n',
            meson.current_build_dir(),
            '@OUTPUT@',
        ],
    )

    pkg = import('pkgconfig')
    # `${prefix}` stays literal so pkg-config recomputes it from the
    # .pc location. `-lrgmin` is the cargo cdylib; it is not installed
    # by this Fortran target, and the link line must also have its directory.
    pkg.generate(
        name: 'rgmin-fortran',
        description: 'Fortran 2008 ISO C binding interfaces for the rgmin C ABI',
        version: meson.project_version(),
        libraries: [rgmin_fortran_lib, '-lrgmin'],
        subdirs: 'rgmin/fortran',
        variables: [
            'moduledir=${prefix}/' + fortran_moduledir,
        ],
    )

    cmake_dir = get_option('libdir') / 'cmake' / 'rgminFortran'
    _prefix_ups = []
    foreach _part : cmake_dir.split('/')
        _prefix_ups += '..'
    endforeach
    cfg = configuration_data()
    cfg.set('RGMIN_FORTRAN_VERSION', meson.project_version())
    cfg.set('RGMIN_PREFIX_FROM_CONFIG', '/'.join(_prefix_ups))
    cfg.set('RGMIN_FORTRAN_MODULE_REL', fortran_moduledir)
    cfg.set('RGMIN_FORTRAN_INCLUDE_REL', get_option('includedir'))
    cfg.set('RGMIN_FORTRAN_LIB_REL', get_option('libdir'))

    configure_file(
        input: files('cmake/rgminFortranConfig.cmake.in'),
        output: 'rgminFortranConfig.cmake',
        configuration: cfg,
        install: true,
        install_dir: cmake_dir,
    )
    configure_file(
        input: files('cmake/rgminFortranConfigVersion.cmake.in'),
        output: 'rgminFortranConfigVersion.cmake',
        configuration: cfg,
        install: true,
        install_dir: cmake_dir,
    )
endif
