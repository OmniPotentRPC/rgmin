#!/usr/bin/env python3
"""Keep RGMIN_H_{MAJOR,MINOR,PATCH} in include/rgmin.h matched to Cargo.toml.

Usage:
    python3 scripts/sync_header_version.py
    python3 scripts/sync_header_version.py --check
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "include" / "rgmin.h"


def crate_parts() -> tuple[str, str, str, str]:
    manifest = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    version = manifest["package"]["version"]
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)", version)
    if match is None:
        raise SystemExit(f"Cargo.toml version {version!r} does not start with X.Y.Z")
    return version, match.group(1), match.group(2), match.group(3)


def main(argv: list[str]) -> int:
    if argv not in ([], ["--check"]):
        print("usage: sync_header_version.py [--check]", file=sys.stderr)
        return 2
    version, major, minor, patch = crate_parts()
    text = HEADER.read_text(encoding="utf-8")
    updated = text
    for macro, value in (
        ("RGMIN_H_MAJOR", major),
        ("RGMIN_H_MINOR", minor),
        ("RGMIN_H_PATCH", patch),
    ):
        updated, count = re.subn(
            rf"^(#define {macro} )\d+$",
            rf"\g<1>{value}",
            updated,
            count=1,
            flags=re.MULTILINE,
        )
        if count != 1:
            print(f"include/rgmin.h does not define {macro}", file=sys.stderr)
            return 1
    if updated == text:
        print(f"include/rgmin.h matches {version}")
        return 0
    if argv == ["--check"]:
        print(f"include/rgmin.h RGMIN_H_* macros differ from {version}", file=sys.stderr)
        print("run: python3 scripts/sync_header_version.py", file=sys.stderr)
        return 1
    HEADER.write_text(updated, encoding="utf-8")
    print(f"updated include/rgmin.h to {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
