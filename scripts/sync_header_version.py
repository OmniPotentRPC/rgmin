#!/usr/bin/env python3
"""Keep RGMIN_H_{MAJOR,MINOR,PATCH} in include/rgmin.h matched to Cargo.toml.

The same constants in fortran/rgmin_ffi.f90 are kept matched too.

Usage:
    python3 scripts/sync_header_version.py
    python3 scripts/sync_header_version.py --check
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADER = ROOT / "include" / "rgmin.h"
FORTRAN = ROOT / "fortran" / "rgmin_ffi.f90"


def crate_parts() -> tuple[str, str, str, str]:
    manifest = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    version = manifest["package"]["version"]
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)", version)
    if match is None:
        raise SystemExit(f"Cargo.toml version {version!r} does not start with X.Y.Z")
    return version, match.group(1), match.group(2), match.group(3)


def sync(text: str, pattern: str, replacement: str, name: str, macro: str) -> str:
    updated, count = re.subn(pattern, replacement, text, count=1, flags=re.MULTILINE)
    if count != 1:
        raise SystemExit(f"{name} does not define {macro}")
    return updated


def main(argv: list[str]) -> int:
    if argv not in ([], ["--check"]):
        print("usage: sync_header_version.py [--check]", file=sys.stderr)
        return 2
    version, major, minor, patch = crate_parts()
    parts = (
        ("RGMIN_H_MAJOR", major),
        ("RGMIN_H_MINOR", minor),
        ("RGMIN_H_PATCH", patch),
    )
    header = HEADER.read_text(encoding="utf-8")
    header_new = header
    fortran = FORTRAN.read_text(encoding="utf-8")
    fortran_new = fortran
    for macro, value in parts:
        header_new = sync(
            header_new,
            rf"^(#define {macro} )\d+$",
            rf"\g<1>{value}",
            "include/rgmin.h",
            macro,
        )
        fortran_new = sync(
            fortran_new,
            rf"^(  integer\(c_int32_t\), parameter, public :: {macro} = )\d+(_c_int32_t)$",
            rf"\g<1>{value}\g<2>",
            "fortran/rgmin_ffi.f90",
            macro,
        )
    stale = []
    if header_new != header:
        stale.append((HEADER, header_new, "include/rgmin.h"))
    if fortran_new != fortran:
        stale.append((FORTRAN, fortran_new, "fortran/rgmin_ffi.f90"))
    if not stale:
        print(f"include/rgmin.h and fortran/rgmin_ffi.f90 match {version}")
        return 0
    if argv == ["--check"]:
        for _, _, name in stale:
            print(f"{name} RGMIN_H_* values differ from {version}", file=sys.stderr)
        print("run: python3 scripts/sync_header_version.py", file=sys.stderr)
        return 1
    for path, body, name in stale:
        path.write_text(body, encoding="utf-8")
        print(f"updated {name} to {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
