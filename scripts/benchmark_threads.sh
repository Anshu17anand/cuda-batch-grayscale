#!/usr/bin/env bash
# Sweeps the CUDA threads-per-block setting and prints a table of measured
# times. Files are read but not written and no CPU verification is done, so
# the numbers reflect decoding + GPU work only.
#
#   scripts/benchmark_threads.sh [INPUT_DIR] [REPEATS]   (default: images, 3)
#
# Each configuration is run REPEATS times; the table lists every run so that
# run-to-run variation is visible. The first run of the first configuration
# also warms the operating system's file cache.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

INPUT="${1:-images}"
REPEATS="${2:-3}"
BINARY="build/convert_batch"
[[ -x "$BINARY" ]] || { echo "Build first: make" >&2; exit 1; }

printf '%-8s %-4s %16s %16s %16s %16s\n' \
  threads run "kernel_ms" "gpu_total_ms" "total_wall_ms" "Gpixel/s(kernel)"
for threads in 32 64 128 256 512 1024; do
  for run in $(seq 1 "$REPEATS"); do
    out="$("$BINARY" --input "$INPUT" --no-write --quiet \
             --threads "$threads")"
    # Lines look like: "    grayscale kernel:          1.234 ms".
    kernel="$(awk '/grayscale kernel:/ {print $3}' <<<"$out")"
    gpu_total="$(awk '/GPU processing time:/ {print $4}' <<<"$out")"
    wall="$(awk '/Total execution time:/ {print $4}' <<<"$out")"
    rate="$(awk '/Kernel throughput:/ {print $3}' <<<"$out")"
    printf '%-8s %-4s %16s %16s %16s %16s\n' \
      "$threads" "$run" "$kernel" "$gpu_total" "$wall" "$rate"
  done
done
