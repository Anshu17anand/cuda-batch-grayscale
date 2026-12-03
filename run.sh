#!/usr/bin/env bash
# Builds the project (if needed), prepares the dataset (if needed), runs the
# batch conversion with CPU verification and records everything in a log file.
#
#   ./run.sh                          # images/ -> output/, 256 threads/block
#   ./run.sh -t 512 --max-images 20
#   ./run.sh --with-tests             # also run unit + CLI tests into the log
#   ./run.sh INPUT_DIR OUTPUT_DIR [THREADS]     # legacy positional form
#
# Options:
#   -i, --input DIR      input directory       (default: images)
#   -o, --output DIR     output directory      (default: output)
#   -t, --threads N      threads per block     (default: 256)
#       --max-images N   process at most N images
#       --no-verify      skip the CPU-reference check
#       --with-tests     run `make test` and tests/cli_tests.sh first
#       --log FILE       log file              (default: execution_log.txt)
#   -h, --help
#
# The log is the proof of execution: it starts with the machine, GPU and
# toolkit description and ends with the program's own summary.

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

INPUT="images"
OUTPUT="output"
THREADS=256
LOG="execution_log.txt"
VERIFY=1
WITH_TESTS=0
EXTRA_ARGS=()

usage() { sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; }

POSITIONAL=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -i|--input) INPUT="${2:?missing value for $1}"; shift 2 ;;
    -o|--output) OUTPUT="${2:?missing value for $1}"; shift 2 ;;
    -t|--threads) THREADS="${2:?missing value for $1}"; shift 2 ;;
    --max-images) EXTRA_ARGS+=(--max-images "${2:?missing value for $1}")
                  shift 2 ;;
    --log) LOG="${2:?missing value for $1}"; shift 2 ;;
    --no-verify) VERIFY=0; shift ;;
    --with-tests) WITH_TESTS=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
    *) POSITIONAL+=("$1"); shift ;;
  esac
done
if [[ ${#POSITIONAL[@]} -ge 2 ]]; then
  INPUT="${POSITIONAL[0]}"
  OUTPUT="${POSITIONAL[1]}"
  [[ ${#POSITIONAL[@]} -ge 3 ]] && THREADS="${POSITIONAL[2]}"
elif [[ ${#POSITIONAL[@]} -eq 1 ]]; then
  echo "Positional form needs INPUT_DIR and OUTPUT_DIR" >&2
  exit 1
fi

BINARY="build/convert_batch"

# --- Preconditions ---------------------------------------------------------
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1
then
  echo "ERROR: no NVIDIA GPU detected (nvidia-smi failed)." >&2
  echo "Run this script on a machine with a CUDA-capable GPU." >&2
  exit 1
fi

echo "== Building =="
make -j"$(nproc 2>/dev/null || echo 2)" all || exit 1

# --- Dataset ---------------------------------------------------------------
shopt -s nullglob
tiffs=("$INPUT"/*.tif "$INPUT"/*.tiff "$INPUT"/*.TIF "$INPUT"/*.TIFF)
shopt -u nullglob
if [[ ${#tiffs[@]} -eq 0 ]]; then
  echo "== No TIFF files in '$INPUT'; downloading the dataset =="
  bash scripts/download_dataset.sh "$INPUT" || exit 1
  shopt -s nullglob
  tiffs=("$INPUT"/*.tif "$INPUT"/*.tiff "$INPUT"/*.TIF "$INPUT"/*.TIFF)
  shopt -u nullglob
fi

# --- Log header ------------------------------------------------------------
{
  echo "=============== EXECUTION LOG ==============="
  echo "Date (UTC):    $(date -u '+%Y-%m-%d %H:%M:%S')"
  echo "Host:          $(hostname) / $(uname -srm)"
  echo "Git commit:    $(git rev-parse --short HEAD 2>/dev/null || echo n/a)"
  echo "Working tree:  $(git status --porcelain 2>/dev/null | wc -l) \
modified/untracked file(s)"
  echo
  echo "--- nvidia-smi ---"
  nvidia-smi
  echo
  echo "--- nvcc --version ---"
  nvcc --version 2>&1 || "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" --version
  echo
  echo "--- Dataset ---"
  echo "Directory:     $INPUT"
  echo "TIFF files:    ${#tiffs[@]}"
  echo "Size on disk:  $(du -sh "$INPUT" | cut -f1)"
  echo "================================================"
} 2>&1 | tee "$LOG"

status=0

if [[ "$WITH_TESTS" -eq 1 ]]; then
  {
    echo
    echo "== make test (host tests + GPU correctness tests) =="
    make test
    echo "make test exit status: $?"
    echo
    echo "== CLI end-to-end tests =="
    BINARY="$BINARY" bash tests/cli_tests.sh
    echo "cli_tests exit status: $?"
  } 2>&1 | tee -a "$LOG"
fi

ARGS=(--input "$INPUT" --output "$OUTPUT" --threads "$THREADS")
[[ "$VERIFY" -eq 1 ]] && ARGS+=(--verify)
ARGS+=(${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"})

{
  echo
  echo "== Running: $BINARY ${ARGS[*]} =="
} | tee -a "$LOG"

"$BINARY" "${ARGS[@]}" 2>&1 | tee -a "$LOG"
status=${PIPESTATUS[0]}

{
  echo
  echo "Program exit status: $status"
  echo "Output files in $OUTPUT: $(find "$OUTPUT" -name '*_gray.tiff' 2>/dev/null | wc -l)"
} | tee -a "$LOG"

echo "Log written to $LOG"
exit "$status"
