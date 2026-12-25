#!/usr/bin/env python3
"""Fail when Cargo.lock or python/Cargo.lock names another version of rgmin."""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCKS = {
    "Cargo.lock": ["rgmin"],
    "python/Cargo.lock": ["rgmin", "rgmin-py"],
}


def main(argv: list[str]) -> int:
    if argv not in ([], ["--check"]):
        print("usage: check_lock_versions.py [--check]", file=sys.stderr)
        return 2
    version = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]
    wrong = []
    for name, packages in LOCKS.items():
        lock = tomllib.loads((ROOT / name).read_text(encoding="utf-8"))
        local = {p["name"]: p["version"] for p in lock.get("package", []) if "source" not in p}
        for package in packages:
            found = local.get(package)
            if found != version:
                wrong.append(f"{name}: {package} is {found}, not {version}")
    for line in wrong:
        print(line, file=sys.stderr)
    if wrong:
        print("run: cargo update --workspace --offline (at the top and in python/)", file=sys.stderr)
        return 1
    print(f"Cargo.lock and python/Cargo.lock name {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
