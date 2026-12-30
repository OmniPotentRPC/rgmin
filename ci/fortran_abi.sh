#!/usr/bin/env bash
# Build the Fortran bindings and run the suite.
# gfortran is required and is run with -std=f2008 -fcheck=all.
# flang and ifx are used when they are on PATH. They compile the
# module from source; they cannot read a gfortran .mod.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work="$(mktemp -d)"
build_dir="$work/meson-fortran"
prefix_dir="$work/prefix"

cd "$root"

# Meson invokes Cargo through PATH. Test with the minimum version that
# Cargo.toml declares, including when PATH points to a toolchain directly.
msrv="$(sed -n 's/^rust-version = "\([0-9.]*\)"$/\1/p' Cargo.toml)"
test -n "$msrv"
if command -v rustup >/dev/null 2>&1 && toolchain_cargo="$(rustup which --toolchain "$msrv" cargo 2>/dev/null)"; then
  export PATH="$(dirname "$toolchain_cargo"):$PATH"
fi
if [[ "$(cargo --version)" != "cargo $msrv "* ]]; then
  echo "This check requires Rust $msrv. Found $(cargo --version) on PATH." >&2
  exit 1
fi

cargo build --locked --features capi
case "$(nm -D --defined-only target/debug/librgmin.so)" in
  *rgmin_control_from_capnp*)
    echo "the library built with capi alone exports rgmin_control_from_capnp" >&2
    exit 1
    ;;
esac

export FFLAGS="${FFLAGS:--std=f2008 -Wall -Wextra -fcheck=all}"
if ! echo 'int main(){return 0;}' | "${CXX:-c++}" -x c++ - -o "$work/cxx-probe" >/dev/null 2>&1; then
  if echo 'int main(){return 0;}' | g++ -x c++ - -o "$work/cxx-probe" >/dev/null 2>&1; then
    export CXX=g++
  else
    echo "no working C++ compiler for the Meson project" >&2
    exit 1
  fi
fi
meson setup "$build_dir" -Dfortran=enabled -Drgmin_features=capi --buildtype=debug --werror \
  --prefix="$prefix_dir" --libdir=lib
meson compile -C "$build_dir"
meson install -C "$build_dir"
sh "$root/tests/cinstall/check-prefix.sh" "$prefix_dir"

lib_dir="$root/target/debug"
test_dir="$root/tests/fortran"
pc_file="$prefix_dir/lib/pkgconfig/rgmin-fortran.pc"
cmake_file="$prefix_dir/lib/cmake/rgminFortran/rgminFortranConfig.cmake"
mod_dir="$prefix_dir/include/rgmin/fortran"

if [[ ! -f "$mod_dir/rgmin.mod" || ! -f "$mod_dir/rgmin_ffi.mod" ||
  ! -f "$mod_dir/rgmin_capnp.mod" || ! -f "$pc_file" || ! -f "$cmake_file" ]]; then
  echo "failed to install the Fortran package" >&2
  exit 1
fi
if grep -F "$prefix_dir" "$cmake_file"; then
  echo "CMake config contains the absolute prefix $prefix_dir" >&2
  exit 1
fi
if ! grep -q 'moduledir=\${prefix}/' "$pc_file"; then
  echo "pkg-config moduledir is not prefix-relative:" >&2
  cat "$pc_file" >&2
  exit 1
fi
if ! grep -q -- '-lrgmin' "$pc_file"; then
  echo "pkg-config does not name librgmin:" >&2
  cat "$pc_file" >&2
  exit 1
fi

moved="$work/moved-prefix"
mv "$prefix_dir" "$moved"
mod_dir="$moved/include/rgmin/fortran"
fortran_lib="$moved/lib/librgmin_fortran.a"
pc_dir="$moved/lib/pkgconfig:${moved}/share/pkgconfig"
pc_file="$moved/lib/pkgconfig/rgmin-fortran.pc"
cmake_file="$moved/lib/cmake/rgminFortran/rgminFortranConfig.cmake"

# librgmin_fortran.a links beside librgmin.
# A defined C name starts with rgmin_.
# A compiler-generated symbol starts with an underscore.
if nm -g --defined-only "$fortran_lib" | awk '$2 == "T" {print $3}' |
  grep -E '^[A-Za-z]' | grep -vE '^rgmin_' >&2; then
  echo "librgmin_fortran.a defines a C name without the rgmin_ prefix" >&2
  exit 1
fi

pc_cflags="$(PKG_CONFIG_PATH="$pc_dir" pkg-config --define-prefix --cflags rgmin-fortran)"
pc_libs="$(PKG_CONFIG_PATH="$pc_dir" pkg-config --define-prefix --libs rgmin-fortran)"
case "$pc_cflags" in
  *"$moved"*) ;;
  *)
    echo "pkg-config cflags did not follow the moved prefix: $pc_cflags" >&2
    exit 1
    ;;
esac
case "$pc_libs" in
  *"-lrgmin"*) ;;
  *)
    echo "pkg-config libs missing -lrgmin: $pc_libs" >&2
    exit 1
    ;;
esac

"${CC:-gcc}" -std=c11 -Wall -Wextra -Werror -I"$root/include" \
  -o "$work/layout_probe" "$test_dir/layout_probe.c"
"$work/layout_probe" >"$work/layout.txt"
"${CC:-gcc}" -std=c11 -Wall -Wextra -Werror -I"$root/include" \
  -c "$test_dir/enum_probe.c" -o "$work/enum_probe.o"
"${CC:-gcc}" -std=c11 -Wall -Wextra -Werror -I"$root/include" \
  -c "$test_dir/free_counter.c" -o "$work/free_counter.o"
"${CC:-gcc}" -std=c11 -Wall -Wextra -Werror -I"$root/include" \
  -DCOUNT_WITHOUT_WRAP \
  -c "$test_dir/free_counter.c" -o "$work/free_counter_plain.o"

declare -a tests=(
  test_layout
  test_abi
  test_minimize
  test_eindir
  test_errors
  test_callbacks
  test_handles
  test_highs
  test_enums
  test_finalize
)
declare -a assign_tests=(
  test_assign
)

pass=0
fail=0

compile_and_run() {
  local fc="$1"
  local name="$2"
  shift 2
  local exe="$work/${name}.${fc##*/}.x"
  # shellcheck disable=SC2086
  "$fc" "$@" -o "$exe"
  if [[ "$name" == "test_layout" ]]; then
    if "$exe" "$work/layout.txt"; then
      pass=$((pass + 1))
    else
      echo "FAIL $fc $name" >&2
      fail=$((fail + 1))
    fi
  elif "$exe"; then
    pass=$((pass + 1))
  else
    echo "FAIL $fc $name" >&2
    fail=$((fail + 1))
  fi
}

run_assign() {
  local fc="$1"
  local exe="$2"
  shift 2
  local kind rc
  for kind in "$@"; do
    set +e
    "$exe" "$kind"
    rc=$?
    set -e
    if [[ "$rc" -eq 17 ]]; then
      pass=$((pass + 1))
    else
      echo "FAIL $fc assign $kind rc=$rc" >&2
      fail=$((fail + 1))
    fi
  done
}

link_runtime() {
  printf '%s\n' -L"$lib_dir" -lrgmin -Wl,-rpath,"$lib_dir"
}

link_objects() {
  if [[ "$1" == "test_enums" ]]; then
    printf '%s\n' "$work/enum_probe.o"
  fi
}

run_finalize() {
  local fc="$1"
  local allow_plain="$2"
  shift 2
  local exe="$work/test_finalize.${fc##*/}.x"
  local -a pre=()
  local -a post=()
  local -a wrap_flags=(
    -Wl,--wrap=rgmin_solver_free
    -Wl,--wrap=rgmin_lbfgs_pairs_free
    -Wl,--wrap=rgmin_rigid_workspace_free
    -Wl,--wrap=rgmin_constraints_free
    -Wl,--wrap=rgmin_linesearch_free
    -Wl,--wrap=rgmin_manifold_free
    -Wl,--wrap=eindir_objective_free
  )
  local arg seen=0 rc
  for arg in "$@"; do
    if [[ "$seen" -eq 0 && "$arg" == -L* ]] || [[ "$seen" -eq 0 && "$arg" == -l* ]]; then
      seen=1
    fi
    if [[ "$seen" -eq 0 ]]; then
      pre+=("$arg")
    else
      post+=("$arg")
    fi
  done
  if [[ "$allow_plain" -eq 0 ]]; then
    "$fc" "${pre[@]}" "$work/free_counter.o" "${wrap_flags[@]}" "${post[@]}" -o "$exe"
  else
    set +e
    "$fc" "${pre[@]}" "$work/free_counter.o" "${wrap_flags[@]}" "${post[@]}" -o "$exe"
    rc=$?
    set -e
    if [[ "$rc" -ne 0 ]]; then
      echo "linker cannot wrap; counting frees without --wrap" >&2
      "$fc" "${pre[@]}" "$work/free_counter_plain.o" "${post[@]}" -ldl -o "$exe"
    fi
  fi
  if "$exe"; then
    pass=$((pass + 1))
  else
    echo "FAIL $fc test_finalize" >&2
    fail=$((fail + 1))
  fi
}

module_sources() {
  echo "$root/fortran/rgmin_ffi.f90"
  echo "$root/fortran/rgmin.f90"
  echo "$root/fortran/rgmin_highs.f90"
  if grep -q '^ *use rgmin_capnp' "$1"; then
    echo "$root/fortran/rgmin_capnp.f90"
  fi
}

sources() {
  echo "$test_dir/$1.f90"
}

assign_kinds() {
  echo solver-empty solver-live constraints linesearch lbfgs rigid manifold objective
}

check_plain_counter() {
  local exe="$work/test_finalize.gfortran.plain.x"
  local rc
  # shellcheck disable=SC2086
  gfortran -std=f2008 -Wall -Wextra -Werror -fcheck=all \
    -J"$work/gfortran-mods" \
    $pc_cflags \
    "$test_dir/test_finalize.f90" \
    "$work/free_counter_plain.o" \
    $(link_runtime) \
    $pc_libs \
    -ldl \
    -o "$exe"
  if "$exe"; then
    pass=$((pass + 1))
  else
    echo "FAIL gfortran test_finalize plain counter" >&2
    fail=$((fail + 1))
  fi
  cat >"$work/free_counter_missing.c" <<'EOF'
#include "rgmin.h"
int main(void) {
    rgmin_solver_free(0);
    return 0;
}
EOF
  gcc -std=c11 -Wall -Wextra -Werror -I"$root/include" -DCOUNT_WITHOUT_WRAP \
    "$test_dir/free_counter.c" "$work/free_counter_missing.c" -ldl \
    -o "$work/free_counter_missing"
  set +e
  "$work/free_counter_missing"
  rc=$?
  set -e
  if [[ "$rc" -eq 134 ]]; then
    pass=$((pass + 1))
  else
    echo "FAIL plain counter continued without the real free rc=$rc" >&2
    fail=$((fail + 1))
  fi
}

if ! command -v gfortran >/dev/null 2>&1; then
  echo "missing gfortran" >&2
  exit 1
fi

mkdir -p "$work/gfortran-mods"
for name in "${tests[@]}"; do
  if [[ "$name" == "test_finalize" ]]; then
    # shellcheck disable=SC2046
    run_finalize gfortran 0 \
      -std=f2008 -Wall -Wextra -Werror -fcheck=all \
      -J"$work/gfortran-mods" \
      $pc_cflags \
      $(sources "$name") \
      $(link_runtime) \
      $pc_libs
    check_plain_counter
    continue
  fi
  # shellcheck disable=SC2046
  compile_and_run gfortran "$name" \
    -std=f2008 -Wall -Wextra -Werror -fcheck=all \
    -J"$work/gfortran-mods" \
    $pc_cflags \
    $(sources "$name") \
    $(link_objects "$name") \
    $(link_runtime) \
    $pc_libs
done
for name in "${assign_tests[@]}"; do
  # shellcheck disable=SC2046
  gfortran -std=f2008 -Wall -Wextra -Werror -fcheck=all \
    -J"$work/gfortran-mods" \
    $pc_cflags \
    $(sources "$name") \
    $(link_runtime) \
    $pc_libs \
    -o "$work/$name.gfortran.x"
  # shellcheck disable=SC2046
  run_assign gfortran "$work/$name.gfortran.x" $(assign_kinds)
done

hide_module_name() {
  local name="$1"
  cat >"$work/hide-${name}.f90" <<EOF
program hide_${name}
  use rgmin, only: ${name}
  implicit none
end program hide_${name}
EOF
  if gfortran -std=f2008 -Wall -Wextra -Werror -fcheck=all \
      -I"$mod_dir" \
      -c "$work/hide-${name}.f90" -o "$work/hide-${name}.o" \
      >"$work/hide-${name}.err" 2>&1; then
    echo "FAIL ${name} is visible from module rgmin" >&2
    fail=$((fail + 1))
  elif grep -q "not found in module" "$work/hide-${name}.err"; then
    pass=$((pass + 1))
  else
    echo "FAIL ${name} visibility check did not report a missing module symbol" >&2
    cat "$work/hide-${name}.err" >&2
    fail=$((fail + 1))
  fi
}

# Every procedure and abstract interface defined in fortran/rgmin.f90 is
# hidden except the documented helpers in public_procs.
public_procs=" version_string last_error_string callback_funptr set_observer "
hidden_names="$(
  sed -n -E 's/^ *((pure|impure|elemental|recursive|module) +)*(function|subroutine) +([a-z_0-9]+).*/\4/p' \
    "$root/fortran/rgmin.f90" | sort -u
)"
hidden_count=0
for name in $hidden_names; do
  case "$public_procs" in
    *" $name "*) continue ;;
  esac
  hide_module_name "$name"
  hidden_count=$((hidden_count + 1))
done
if [[ "$hidden_count" -lt 70 ]]; then
  echo "FAIL visibility sweep found only $hidden_count names in fortran/rgmin.f90" >&2
  fail=$((fail + 1))
fi

cat >"$work/show-public.f90" <<'EOF'
program show_public
  use rgmin, only: version_string, last_error_string, callback_funptr, &
    minimize, minimize_hess, minimize_hvp, rgmin_callbacks, solver_handle, &
    constraints_handle, linesearch_handle, lbfgs_pairs_handle, &
    rigid_workspace_handle, manifold_handle, objective_handle, &
    RGMIN_HANDLE_NOT_ASSIGNABLE, rgmin_control_t, rgmin_minimize_rcg, set_observer
  implicit none
end program show_public
EOF
if gfortran -std=f2008 -Wall -Wextra -Werror -Wno-unused-parameter -fcheck=all \
    -I"$mod_dir" -c "$work/show-public.f90" -o "$work/show-public.o"; then
  pass=$((pass + 1))
else
  echo "FAIL a documented name of module rgmin is not visible" >&2
  fail=$((fail + 1))
fi

mkdir -p "$work/doc-examples" "$work/doc-mods"
python3 - "$root/docs/orgmode/howto/fortran.org" "$work/doc-examples" <<'PY'
import pathlib, re, sys

doc = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
out_dir = pathlib.Path(sys.argv[2])
count = 0
for block in re.findall(r"#\+begin_src fortran\n(.*?)#\+end_src", doc, flags=re.S):
    match = re.search(r"(?m)^\s*end\s+program\s+([A-Za-z0-9_]+)\s*$", block)
    if match:
        (out_dir / f"{match.group(1)}.f90").write_text(block, encoding="utf-8")
        count += 1
if count == 0:
    raise SystemExit("no runnable Fortran program found in howto/fortran.org")
PY
for doc_src in "$work/doc-examples"/*.f90; do
  doc_name="$(basename "$doc_src" .f90)"
  # shellcheck disable=SC2046
  compile_and_run gfortran "doc_${doc_name}" \
    -std=f2008 -Wall -Wextra -Werror -fcheck=all \
    -J"$work/doc-mods" \
    $pc_cflags \
    "$doc_src" \
    $(link_runtime) \
    $pc_libs
done

abi_minor="$(
  sed -n 's/^#define RGMIN_ABI_VERSION_MINOR \([0-9][0-9]*\)$/\1/p' include/rgmin.h
)"
if [[ -z "${abi_minor}" ]]; then
  echo "include/rgmin.h does not define RGMIN_ABI_VERSION_MINOR" >&2
  exit 1
fi

cat >"$work/smoke.f90" <<EOF
program smoke
  use, intrinsic :: iso_c_binding
  use rgmin
  implicit none
  type(rgmin_abi_stamp_t) :: stamp
  stamp = rgmin_abi_stamp()
  if (int(stamp%abi_major, c_int32_t) /= RGMIN_ABI_VERSION_MAJOR) stop 1
  if (int(stamp%abi_minor, c_int32_t) /= ${abi_minor}) stop 2
  if (int(stamp%layout_revision, c_int32_t) /= RGMIN_ABI_LAYOUT_REVISION) stop 3
end program smoke
EOF

cmake_src="$work/cmake-consumer"
mkdir -p "$cmake_src"
cp "$work/smoke.f90" "$cmake_src/smoke.f90"
cat >"$cmake_src/CMakeLists.txt" <<EOF
cmake_minimum_required(VERSION 3.16)
project(rgmin_fortran_consumer LANGUAGES Fortran)
find_package(rgminFortran REQUIRED)
add_executable(smoke smoke.f90)
target_link_libraries(smoke PRIVATE rgmin::fortran)
EOF
cmake -S "$cmake_src" -B "$work/cmake-build" \
  -DCMAKE_PREFIX_PATH="$moved" \
  -DrgminFortran_CAPI_LIBRARY="$lib_dir/librgmin.so"
cmake --build "$work/cmake-build"
if LD_LIBRARY_PATH="$lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$work/cmake-build/smoke"; then
  pass=$((pass + 1))
else
  echo "FAIL cmake consumer" >&2
  fail=$((fail + 1))
fi

meson_src="$work/meson-consumer"
mkdir -p "$meson_src"
cp "$work/smoke.f90" "$meson_src/smoke.f90"
cat >"$meson_src/meson.build" <<EOF
project('rgmin_fortran_consumer', 'fortran', default_options: ['warning_level=0'])
dep = dependency('rgmin-fortran', required: true)
executable('smoke', 'smoke.f90', dependencies: dep, link_args: ['-L$lib_dir'], build_rpath: '$lib_dir')
EOF
cat >"$work/pkg-config-define-prefix" <<'EOF'
#!/bin/sh
# pkgconf treats --version plus another flag as a package version query.
if [ "$#" -eq 1 ] && [ "$1" = --version ]; then
  exec pkg-config --version
fi
exec pkg-config --define-prefix "$@"
EOF
chmod +x "$work/pkg-config-define-prefix"
PKG_CONFIG="$work/pkg-config-define-prefix" PKG_CONFIG_PATH="$pc_dir" LIBRARY_PATH="$lib_dir" \
  meson setup "$work/meson-consumer-build" "$meson_src" --wrap-mode=nofallback
LIBRARY_PATH="$lib_dir" meson compile -C "$work/meson-consumer-build"
if LD_LIBRARY_PATH="$lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$work/meson-consumer-build/smoke"; then
  pass=$((pass + 1))
else
  echo "FAIL meson consumer" >&2
  fail=$((fail + 1))
fi

# flang 20 rejects -std=f2008 and accepts -std=f2018.
# The gfortran loop above is the Fortran 2008 check.
if command -v flang >/dev/null 2>&1 || command -v flang-20 >/dev/null 2>&1; then
  flang_bin="$(command -v flang-20 || command -v flang)"
  mkdir -p "$work/flang-mods"
  for name in "${tests[@]}"; do
    if [[ "$name" == "test_finalize" ]]; then
      # shellcheck disable=SC2046
      run_finalize "$flang_bin" 1 \
        -module-dir "$work/flang-mods" \
        $(module_sources "$test_dir/$name.f90") \
        $(sources "$name") \
        $(link_runtime)
      continue
    fi
    # shellcheck disable=SC2046
    compile_and_run "$flang_bin" "$name" \
      -module-dir "$work/flang-mods" \
      $(module_sources "$test_dir/$name.f90") \
      $(sources "$name") \
      $(link_objects "$name") \
      $(link_runtime)
  done
fi

if command -v ifx >/dev/null 2>&1; then
  mkdir -p "$work/ifx-mods"
  for name in "${tests[@]}"; do
    if [[ "$name" == "test_finalize" ]]; then
      # shellcheck disable=SC2046
      run_finalize ifx 1 \
        -stand f08 \
        -module "$work/ifx-mods" \
        $(module_sources "$test_dir/$name.f90") \
        $(sources "$name") \
        $(link_runtime)
      continue
    fi
    # shellcheck disable=SC2046
    compile_and_run ifx "$name" \
      -stand f08 \
      -module "$work/ifx-mods" \
      $(module_sources "$test_dir/$name.f90") \
      $(sources "$name") \
      $(link_objects "$name") \
      $(link_runtime)
  done
fi

mkdir -p "$work/archive-mods"
# shellcheck disable=SC2046
gfortran -std=f2008 -Wall -Wextra -Werror -fcheck=all \
  -J"$work/archive-mods" -I"$mod_dir" \
  "$work/smoke.f90" \
  "$fortran_lib" \
  $(link_runtime) \
  -o "$work/smoke.archive.x"
if "$work/smoke.archive.x"; then
  pass=$((pass + 1))
else
  echo "FAIL static archive smoke" >&2
  fail=$((fail + 1))
fi

if python3 "$root/ci/verify_fortran_independent.py"; then
  pass=$((pass + 1))
else
  echo "FAIL independent layout" >&2
  fail=$((fail + 1))
fi

if ! meson test -C "$build_dir" --no-rebuild --print-errorlogs test_finalize; then
  echo "FAIL meson test_finalize" >&2
  fail=$((fail + 1))
fi

echo "fortran-tests passed=$pass failed=$fail"
if [[ "$fail" -ne 0 ]]; then
  exit 1
fi
