#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
results="${1:-results}"
archive="${2:-artifacts/forgesight-execution.tar.gz}"
if [[ ! -d "$results" || -e "$archive" ]]; then
  echo "Results must exist and the destination archive must not exist." >&2
  exit 1
fi
mkdir -p "$(dirname "$archive")"
tar -czf "$archive" -C "$results" .
echo "Upload $archive as proof of execution."
