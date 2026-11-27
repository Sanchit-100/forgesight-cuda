#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
build_dir="${1:-build}"
if (( $# > 0 )); then shift; fi
cmake -S . -B "$build_dir" -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build "$build_dir" --parallel 2
ctest --test-dir "$build_dir" --output-on-failure
