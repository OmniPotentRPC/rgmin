#!/usr/bin/env python3
"""Independent Fortran ABI check.

This program parses include/rgmin.h itself, asks the C compiler for
sizeof and offsetof, and compares those numbers with c_sizeof and
c_loc on module rgmin. It does not compile or run tests/fortran.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//.*?$", " ", text, flags=re.M)
    return text


def drop_inlines(text: str) -> str:
    out = []
    index = 0
    token = "static inline"
    while True:
        start = text.find(token, index)
        if start < 0:
            out.append(text[index:])
            break
        out.append(text[index:start])
        brace = text.find("{", start)
        if brace < 0:
            break
        depth = 0
        end = brace
        for cursor in range(brace, len(text)):
            if text[cursor] == "{":
                depth += 1
            elif text[cursor] == "}":
                depth -= 1
                if depth == 0:
                    end = cursor + 1
                    break
        index = end
    return "".join(out)


def field_names(body: str) -> list[str]:
    names: list[str] = []
    for raw in body.split(";"):
        stmt = " ".join(re.sub(r"\b(?:const|volatile|restrict)\b", " ", raw).split())
        if not stmt:
            continue
        pointer = re.search(r"\(\s*\*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)", stmt)
        if pointer:
            names.append(pointer.group(1))
            continue
        match = re.match(
            r"^(?P<typ>.+?)\s*(?P<rest>\**\s*[A-Za-z_][A-Za-z0-9_]*(?:\s*\[[^\]]*\])?"
            r"(?:\s*,\s*\**\s*[A-Za-z_][A-Za-z0-9_]*(?:\s*\[[^\]]*\])?)*)$",
            stmt,
        )
        if not match:
            raise SystemExit(f"unparsed field: {stmt}")
        for piece in match.group("rest").split(","):
            ident = re.search(r"[A-Za-z_][A-Za-z0-9_]*", piece)
            if ident is None:
                raise SystemExit(f"unparsed name: {piece}")
            names.append(ident.group(0))
    return names


def struct_bodies(text: str) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    cursor = 0
    while True:
        match = re.search(r"(?:typedef\s+)?struct(?:\s+([A-Za-z_][A-Za-z0-9_]*))?\s*\{", text[cursor:])
        if not match:
            break
        start = cursor + match.end()
        depth = 1
        end = start
        while end < len(text) and depth:
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
            end += 1
        body = text[start : end - 1]
        tail = text[end : end + 80]
        typedef_name = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*;", tail)
        name = typedef_name.group(1) if typedef_name else match.group(1)
        if name:
            found.append((name, body))
        cursor = end
    return found


def typedef_structs(text: str) -> list[tuple[str, list[str]]]:
    found: list[tuple[str, list[str]]] = []
    seen: set[str] = set()
    for name, body in struct_bodies(text):
        if name in seen:
            continue
        found.append((name, field_names(body)))
        seen.add(name)
    return found


def header_macros(text: str) -> dict[str, str]:
    wanted = (
        "RGMIN_ABI_VERSION_MAJOR",
        "RGMIN_ABI_VERSION_MINOR",
        "RGMIN_ABI_LAYOUT_REVISION",
        "RGMIN_H_MAJOR",
        "RGMIN_H_MINOR",
        "RGMIN_H_PATCH",
    )
    values = {}
    for name in wanted:
        match = re.search(rf"^#define\s+{name}\s+(\d+)\s*$", text, flags=re.M)
        if not match:
            raise SystemExit(f"missing #define {name}")
        values[name] = match.group(1)
    return values


def fold(line: str, limit: int = 100) -> list[str]:
    parts = [line]
    while len(parts[-1]) > limit:
        current = parts[-1]
        point = current.rfind(", ", 0, limit)
        if point < 20:
            break
        parts[-1] = current[: point + 1].rstrip() + " &"
        parts.append("    " + current[point + 1 :].lstrip())
    return parts


def c_probe(structs: list[tuple[str, list[str]]], stamp: str) -> str:
    rows = []
    for name, fields in structs:
        rows.append(f'    {{"{name}", "", sizeof({name})}},')
        for field in fields:
            rows.append(f'    {{"{name}", "{field}", offsetof({name}, {field})}},')
    table = "\n".join(rows)
    return f"""#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
{stamp}
#include "rgmin.h"

struct row {{
    const char *type;
    const char *field;
    long long bytes;
}};

static const struct row rows[] = {{
{table}
}};

int main(void) {{
    rgmin_abi_stamp_t stamp = rgmin_abi_stamp();
    size_t i;
    printf("STAMP %u %u %u\\n", stamp.abi_major, stamp.abi_minor, stamp.layout_revision);
    printf("COMPATIBLE %d\\n", rgmin_abi_compatible(&stamp));
    stamp.abi_major = (uint16_t)(stamp.abi_major + 1u);
    printf("REJECT_MAJOR %d\\n", rgmin_abi_compatible(&stamp));
    for (i = 0; i < sizeof rows / sizeof rows[0]; i++) {{
        printf("ROW %s %s %lld\\n", rows[i].type, rows[i].field[0] ? rows[i].field : "-", rows[i].bytes);
    }}
    return 0;
}}
"""


def fortran_probe(structs: list[tuple[str, list[str]]]) -> str:
    decls = []
    checks = []
    for name, fields in structs:
        var = "v_" + name
        decls.append(f"  type({name}), target :: {var}")
        checks.extend(
            fold(
                f"  call check_type('{name}', c_loc({var}), c_sizeof({var}))"
            )
        )
        for field in fields:
            checks.extend(fold(f"  call check_field('{field}', c_loc({var}%{field}))"))
    declarations = "\n".join(decls)
    checks_text = "\n".join(checks)
    return declarations, checks_text


def fortran_source(structs: list[tuple[str, list[str]]]) -> str:
    declarations, checks_text = fortran_probe(structs)
    return f"""program verify_fortran_independent
  use, intrinsic :: iso_c_binding
  use rgmin
  implicit none
  type(rgmin_abi_stamp_t), target :: stamp, other
  type(rgmin_control_t) :: ctrl
  type(rgmin_report_t) :: report
  type(solver_handle) :: solver
  real(c_double) :: x(2)
  integer(c_int32_t) :: status, compatible
  integer :: layout_checks
  character(len=64) :: type_name
  integer(c_intptr_t) :: type_address
{declarations}
  layout_checks = 0
  type_name = ''
  type_address = 0_c_intptr_t
{checks_text}
  stamp = rgmin_abi_stamp()
  print '(a,1x,i0,1x,i0,1x,i0)', 'STAMP', stamp%abi_major, stamp%abi_minor, stamp%layout_revision
  compatible = rgmin_abi_compatible(c_loc(stamp))
  print '(a,1x,i0)', 'COMPATIBLE', compatible
  other = stamp
  other%abi_major = int(int(stamp%abi_major, c_int32_t) + 1_c_int32_t, c_int16_t)
  print '(a,1x,i0)', 'REJECT_MAJOR', rgmin_abi_compatible(c_loc(other))
  print '(a,1x,i0)', 'CHECKS', layout_checks
  ctrl = rgmin_control_default()
  ctrl%maxiter = 200_c_size_t
  ctrl%gtol = 1.0e-10_c_double
  ctrl%istep = 0.1_c_double
  ctrl%memory = 10_c_size_t
  x(1) = -1.2_c_double
  x(2) = 1.0_c_double
  call minimize(rosen_eval, rosen_grad, x, ctrl, RGMIN_LBFGS, report, status)
  if (status /= RGMIN_SUCCESS) stop 2
  if (max(abs(x(1) - 1.0_c_double), abs(x(2) - 1.0_c_double)) > 1.0e-3_c_double) stop 3
  print '(a,1x,f25.16,1x,f25.16,1x,i0)', 'ROSENBROCK', x(1), x(2), report%steps
  x(1) = -1.2_c_double
  x(2) = 1.0_c_double
  ctrl%maxiter = 1_c_size_t
  call solver%create(RGMIN_LBFGS, ctrl, 2_c_size_t, status)
  if (status /= RGMIN_SUCCESS) stop 4
  call solver%step(rosen_eval, rosen_grad, x, report, status)
  if (status /= RGMIN_SUCCESS) stop 5
  print '(a,1x,i0)', 'SESSION', report%steps
  call solver%release()
contains
  subroutine rosen_eval(point, value, status, user)
    real(c_double), intent(in) :: point(:)
    real(c_double), intent(out) :: value
    integer(c_int32_t), intent(out) :: status
    type(c_ptr), intent(in) :: user
    real(c_double) :: a, b
    a = point(1)
    b = point(2)
    value = 100.0_c_double * (b - a * a)**2 + (1.0_c_double - a)**2
    status = RGMIN_SUCCESS
    if (c_associated(user) .and. size(point) < 0) status = RGMIN_INVALID_PARAMETER
  end subroutine rosen_eval

  subroutine rosen_grad(point, gradient, status, user)
    real(c_double), intent(in) :: point(:)
    real(c_double), intent(inout) :: gradient(:)
    integer(c_int32_t), intent(out) :: status
    type(c_ptr), intent(in) :: user
    real(c_double) :: a, b, gap
    a = point(1)
    b = point(2)
    gap = b - a * a
    gradient(1) = -400.0_c_double * a * gap + 2.0_c_double * (a - 1.0_c_double)
    gradient(2) = 200.0_c_double * gap
    status = RGMIN_SUCCESS
    if (c_associated(user) .and. size(point) < 0) status = RGMIN_INVALID_PARAMETER
  end subroutine rosen_grad

  subroutine check_type(name, address, bytes)
    character(len=*), intent(in) :: name
    type(c_ptr), intent(in) :: address
    integer(c_size_t), intent(in) :: bytes
    type_name = name
    type_address = transfer(address, type_address)
    call compare('-', int(bytes, c_int64_t))
  end subroutine check_type

  subroutine check_field(field, address)
    character(len=*), intent(in) :: field
    type(c_ptr), intent(in) :: address
    call compare(field, int(transfer(address, type_address) - type_address, c_int64_t))
  end subroutine check_field

  subroutine compare(field, got)
    character(len=*), intent(in) :: field
    integer(c_int64_t), intent(in) :: got
    integer(c_int64_t) :: expected
    interface
      integer(c_int64_t) function c_layout(type_arg, field_arg) bind(C, name="rgmin_independent_layout")
        import :: c_char, c_int64_t
        character(kind=c_char), intent(in) :: type_arg(*)
        character(kind=c_char), intent(in) :: field_arg(*)
      end function c_layout
    end interface
    expected = c_layout(trim(type_name) // c_null_char, trim(field) // c_null_char)
    if (got /= expected) then
      write(*, '(a,1x,a,1x,a,1x,i0,1x,i0)') 'MISMATCH', trim(type_name), trim(field), got, expected
      flush(6)
      stop 1
    end if
    layout_checks = layout_checks + 1
  end subroutine compare
end program verify_fortran_independent
"""


def main() -> int:
    header = (ROOT / "include" / "rgmin.h").read_text()
    macros = header_macros(header)
    dlpack = strip_comments((ROOT / "include" / "dlpack" / "dlpack.h").read_text())
    body = drop_inlines(strip_comments(header))
    structs = typedef_structs(dlpack) + typedef_structs(body)
    eindir = strip_comments((ROOT / "tests" / "c_eindir.c").read_text())
    extra_bodies = dict(struct_bodies(eindir))
    extra = typedef_structs(eindir)
    have = {name for name, _ in structs}
    stamp_def = ""
    for name, fields in extra:
        if name == "eindir_abi_stamp_t" and name not in have:
            structs.append((name, fields))
            stamp_def = "struct eindir_abi_stamp_t {\n" + extra_bodies[name] + "\n};\n"
    bound = set(
        re.findall(
            r"type, bind\(C\), public :: ([A-Za-z_][A-Za-z0-9_]*)",
            (ROOT / "fortran" / "rgmin_ffi.f90").read_text(),
        )
    )
    structs = [item for item in structs if item[0] in bound]
    wanted = {
        "DLPackVersion",
        "DLDevice",
        "DLDataType",
        "DLTensor",
        "DLManagedTensorVersioned",
        "rgmin_abi_stamp_t",
        "rgmin_control_t",
        "rgmin_report_t",
        "eindir_abi_stamp_t",
    }
    missing = sorted(wanted - {name for name, _ in structs})
    if missing:
        raise SystemExit(f"parser missed {missing}")
    unparsed = sorted(bound - {name for name, _ in structs})
    if unparsed:
        raise SystemExit(f"no C layout for {unparsed}")

    lib = ROOT / "target" / "debug"
    shared = lib / "librgmin.so"
    if not shared.is_file():
        raise SystemExit(f"missing {shared}; build with cargo build --locked --features capi")

    with tempfile.TemporaryDirectory(prefix="rgmin-independent-") as tmp:
        work = Path(tmp)
        (work / "probe.c").write_text(c_probe(structs, stamp_def))
        (work / "verify.f90").write_text(fortran_source(structs))
        (work / "layout.c").write_text(layout_unit(structs, stamp_def))
        compile = [
            "gcc",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{ROOT / 'include'}",
            str(work / "probe.c"),
            f"-L{lib}",
            "-lrgmin",
            "-o",
            str(work / "probe"),
        ]
        subprocess.run(compile, check=True)
        env = {"LD_LIBRARY_PATH": str(lib)}
        c_out = subprocess.run(
            [str(work / "probe")], check=True, text=True, capture_output=True, env=env
        ).stdout
        subprocess.run(
            [
                "gcc",
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{ROOT / 'include'}",
                "-c",
                str(work / "layout.c"),
                "-o",
                str(work / "layout.o"),
            ],
            check=True,
        )
        subprocess.run(
            [
                "gfortran",
                "-std=f2008",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fcheck=all",
                str(ROOT / "fortran" / "rgmin_ffi.f90"),
                str(ROOT / "fortran" / "rgmin.f90"),
                str(ROOT / "fortran" / "rgmin_highs.f90"),
                str(work / "verify.f90"),
                str(work / "layout.o"),
                f"-J{work}",
                f"-L{lib}",
                "-lrgmin",
                "-o",
                str(work / "verify"),
            ],
            check=True,
            cwd=work,
        )
        f_out = subprocess.run(
            [str(work / "verify")], check=True, text=True, capture_output=True, env=env
        ).stdout

    c_rows = {}
    c_stamp = None
    c_compat = None
    c_reject = None
    for line in c_out.splitlines():
        parts = line.split()
        if parts[0] == "ROW":
            c_rows[(parts[1], parts[2])] = int(parts[3])
        elif parts[0] == "STAMP":
            c_stamp = tuple(int(part) for part in parts[1:])
        elif parts[0] == "COMPATIBLE":
            c_compat = int(parts[1])
        elif parts[0] == "REJECT_MAJOR":
            c_reject = int(parts[1])
    f_stamp = None
    f_compat = None
    f_reject = None
    checks = None
    rosen = None
    session = None
    for line in f_out.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "STAMP":
            f_stamp = tuple(int(part) for part in parts[1:])
        elif parts[0] == "COMPATIBLE":
            f_compat = int(parts[1])
        elif parts[0] == "REJECT_MAJOR":
            f_reject = int(parts[1])
        elif parts[0] == "CHECKS":
            checks = int(parts[1])
        elif parts[0] == "ROSENBROCK":
            rosen = (float(parts[1]), float(parts[2]), int(parts[3]))
        elif parts[0] == "SESSION":
            session = int(parts[1])
        elif parts[0] == "MISMATCH":
            raise SystemExit(line)
    expect = (
        int(macros["RGMIN_ABI_VERSION_MAJOR"]),
        int(macros["RGMIN_ABI_VERSION_MINOR"]),
        int(macros["RGMIN_ABI_LAYOUT_REVISION"]),
    )
    if c_stamp != expect or f_stamp != expect:
        raise SystemExit(f"stamp C {c_stamp} Fortran {f_stamp} header {expect}")
    if c_compat == 0 or f_compat == 0 or c_reject != 0 or f_reject != 0:
        raise SystemExit(f"compatible C {c_compat}/{c_reject} Fortran {f_compat}/{f_reject}")
    if checks != len(c_rows):
        raise SystemExit(f"Fortran checks {checks} C rows {len(c_rows)}")
    if rosen is None or session is None or session < 1:
        raise SystemExit("missing minimization result")
    print(
        "independent_summary"
        f" structs={len(structs)} rows={len(c_rows)} mismatches=0"
        f" abi_major={expect[0]} abi_minor={expect[1]} layout={expect[2]}"
        f" header={macros['RGMIN_H_MAJOR']}.{macros['RGMIN_H_MINOR']}.{macros['RGMIN_H_PATCH']}"
        f" rosenbrock_x={rosen[0]:.16f} rosenbrock_y={rosen[1]:.16f} steps={rosen[2]}"
        f" session_steps={session}"
    )
    return 0


def layout_unit(structs: list[tuple[str, list[str]]], stamp: str) -> str:
    rows = []
    for name, fields in structs:
        rows.append(f'    {{"{name}", "-", sizeof({name})}},')
        for field in fields:
            rows.append(f'    {{"{name}", "{field}", offsetof({name}, {field})}},')
    table = "\n".join(rows)
    return f"""#include <stddef.h>
#include <stdint.h>
#include <string.h>
{stamp}
#include "rgmin.h"

struct row {{
    const char *type;
    const char *field;
    long long bytes;
}};

static const struct row rows[] = {{
{table}
}};

long long rgmin_independent_layout(const char *type, const char *field) {{
    size_t i;
    for (i = 0; i < sizeof rows / sizeof rows[0]; i++) {{
        if (strcmp(rows[i].type, type) == 0 && strcmp(rows[i].field, field) == 0) {{
            return rows[i].bytes;
        }}
    }}
    return -1;
}}
"""


if __name__ == "__main__":
    sys.exit(main())
