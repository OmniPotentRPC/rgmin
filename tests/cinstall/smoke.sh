#!/bin/sh
# Install rgmin with cargo cinstall and compile C and C++ against that prefix.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/../.." && pwd)
cd "$root"
prefix=${1:-$root/target/rgmin-cinstall}
rm -rf "$prefix"
mkdir -p "$prefix"

cargo cinstall --locked --debug --prefix "$prefix" --features capi

exec sh tests/cinstall/check-prefix.sh "$prefix"
