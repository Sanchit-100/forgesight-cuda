#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
build_dir="${1:-build}"
output="${2:-results/run_$(date +%Y%m%d_%H%M%S)}"
count="${3:-256}"
width="${4:-256}"
height="${5:-256}"
batch_size="${6:-32}"
dataset="data/surfaces-${count}-${width}x${height}-seed42"
exe="$build_dir/forgesight"

if [[ -e "$output" ]]; then
  echo "Refusing to overwrite $output; choose a fresh results directory." >&2
  exit 1
fi
mkdir -p "$output"
log_command() {
  printf '%q ' "$@" | tee -a "$output/commands.txt"
  printf '\n' | tee -a "$output/commands.txt"
}
log_command ctest --test-dir "$build_dir" --output-on-failure
ctest --test-dir "$build_dir" --output-on-failure 2>&1 | tee "$output/tests.log"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi > "$output/environment.log"
fi
if [[ ! -d "$dataset" ]]; then
  log_command "$exe" generate --output "$dataset" --count "$count" \
    --width "$width" --height "$height" --seed 42
  "$exe" generate --output "$dataset" --count "$count" \
    --width "$width" --height "$height" --seed 42 2>&1 | tee "$output/generate.log"
else
  echo "Reusing dataset: $dataset" | tee "$output/generate.log"
fi
actual_count="$(find "$dataset" -maxdepth 1 -type f -name '*.pgm' | wc -l)"
if (( actual_count != count )); then
  echo "Existing dataset has $actual_count images; expected $count." >&2
  exit 1
fi
cp "$dataset/manifest.csv" "$output/dataset_manifest.csv"
log_command "$exe" inspect --input "$dataset" --output "$output/inspection" \
  --batch-size "$batch_size" --preview-count 9 --verify
"$exe" inspect --input "$dataset" --output "$output/inspection" \
  --batch-size "$batch_size" --preview-count 9 --verify 2>&1 | tee "$output/inspect.log"
echo "Evidence ready: $output/inspection/report.html"
