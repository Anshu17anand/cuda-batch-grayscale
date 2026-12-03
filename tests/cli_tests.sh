#!/usr/bin/env bash
# End-to-end tests of the command-line program.
#
#   BINARY=build/convert_batch bash tests/cli_tests.sh
#
# Tests that only exercise argument/directory validation run anywhere. Tests
# that convert images need a working CUDA GPU (or the CPU-emulated development
# binary) and are reported as SKIPPED if the GPU cannot be initialized.

set -u
BINARY="${BINARY:-build/convert_batch}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

passed=0
failed=0
skipped=0

pass() { echo "  PASS: $1"; passed=$((passed + 1)); }
fail() { echo "  FAIL: $1"; failed=$((failed + 1)); }

# expect_exit NAME EXPECTED_CODE -- command...
# Runs the command, stores combined output in $OUT and checks the exit code.
expect_exit() {
  local name="$1" expected="$2"
  shift 3
  OUT="$("$@" 2>&1)"
  local code=$?
  if [[ "$code" -eq "$expected" ]]; then
    pass "$name (exit $code)"
  else
    fail "$name (expected exit $expected, got $code)"
    echo "$OUT" | sed 's/^/        /'
  fi
}

# NAME REGEX (extended regex, searched in $OUT). Runs of spaces in the
# pattern match any amount of whitespace, so column alignment is irrelevant.
expect_contains() {
  local pattern
  pattern="$(sed -E 's/ +/[[:space:]]+/g' <<<"$2")"
  if grep -qE -- "$pattern" <<<"$OUT"; then
    pass "$1"
  else
    fail "$1 (missing text: $2)"
  fi
}

if [[ ! -x "$BINARY" ]]; then
  echo "Binary not found: $BINARY (run 'make' first)"
  exit 1
fi

PYTHON=""
for candidate in python3 python; do
  if command -v "$candidate" >/dev/null 2>&1 &&
     "$candidate" -c 'import sys; sys.exit(sys.version_info[0] < 3)' \
       2>/dev/null; then
    PYTHON="$candidate"
    break
  fi
done
[[ -n "$PYTHON" ]] || { echo "python3 is required for test data"; exit 1; }

echo "== Argument and directory validation =="
expect_exit "--help succeeds" 0 -- "$BINARY" --help
expect_contains "--help prints usage" "Usage:"
expect_exit "no arguments is an error" 1 -- "$BINARY"
expect_contains "no arguments mentions the problem" "missing input directory"
expect_exit "unknown option is an error" 1 -- "$BINARY" -i a -o b --bogus
expect_contains "unknown option is named" "--bogus"
expect_exit "threads=0 is rejected" 1 -- "$BINARY" -i a -o b -t 0
expect_exit "threads=abc is rejected" 1 -- "$BINARY" -i a -o b -t abc
expect_exit "missing option value is rejected" 1 -- "$BINARY" -i a -o
expect_exit "nonexistent input dir" 1 -- "$BINARY" -i "$WORK/nope" -o "$WORK/o"
expect_contains "nonexistent input dir message" "does not exist"
touch "$WORK/afile"
expect_exit "input path is a file" 1 -- "$BINARY" -i "$WORK/afile" -o "$WORK/o"
expect_contains "input-is-file message" "not a directory"
mkdir "$WORK/empty"
expect_exit "empty input dir" 1 -- "$BINARY" -i "$WORK/empty" -o "$WORK/o"
expect_contains "empty input dir message" "no [.]tif/[.]tiff images found"

# Test data: 12 valid synthetic images, one corrupt .tif, one non-TIFF file.
"$PYTHON" "$ROOT/scripts/make_synthetic_dataset.py" "$WORK/in" 12 48 32 \
  >/dev/null
echo "this is not a tiff" >"$WORK/in/corrupt.tif"
echo "notes" >"$WORK/in/readme.txt"

expect_exit "input and output dir must differ" 1 -- \
  "$BINARY" -i "$WORK/in" -o "$WORK/in"
expect_contains "same-dir message" "must differ"

echo "== Batch processing =="
# Probe whether a GPU (or the emulation) is usable.
PROBE="$("$BINARY" -i "$WORK/in" -o "$WORK/probe" --max-images 1 2>&1)"
if grep -q "GPU initialization failed" <<<"$PROBE"; then
  echo "  SKIPPED: no usable GPU ($(grep 'GPU initialization failed' \
    <<<"$PROBE" | head -1))"
  skipped=$((skipped + 1))
else
  expect_exit "batch with one corrupt file exits 2" 2 -- \
    "$BINARY" -i "$WORK/in" -o "$WORK/out" -t 128 --verify
  expect_contains "reports discovered" "Images discovered: 13"
  expect_contains "reports succeeded" "Images successfully processed: 12"
  expect_contains "reports failed" "Images failed: 1"
  expect_contains "reports skipped non-TIFF" "Non-TIFF files skipped: 1"
  expect_contains "reports total pixels" "Total pixels processed: 18,432"
  expect_contains "names the corrupt file" "corrupt.tif"
  expect_contains "reports verification" "12 image[(]s[)] within"
  expect_contains "prints GPU name" "GPU name:"
  expect_contains "prints GPU time" "GPU processing time:"
  expect_contains "prints total time" "Total execution time:"
  count="$(find "$WORK/out" -name '*_gray.tiff' | wc -l | tr -d ' ')"
  if [[ "$count" -eq 12 ]]; then
    pass "12 output files written"
  else
    fail "expected 12 output files, found $count"
  fi

  mkdir "$WORK/good"
  cp "$WORK"/in/synthetic_*.tif "$WORK/good/"
  expect_exit "clean batch exits 0" 0 -- \
    "$BINARY" -i "$WORK/good" -o "$WORK/out_good" --verify -q
  expect_contains "clean batch reports success" "RESULT: SUCCESS"
  expect_exit "legacy positional form" 0 -- \
    "$BINARY" "$WORK/good" "$WORK/out_legacy" -t 512
  expect_exit "--max-images limits the batch" 0 -- \
    "$BINARY" -i "$WORK/good" -o "$WORK/out_max" --max-images 5 -q
  expect_contains "--max-images count" "Images discovered: 5"
  expect_exit "--no-write succeeds" 0 -- \
    "$BINARY" -i "$WORK/good" --no-write -q
  if [[ ! -e "$WORK/out_nowrite" ]]; then pass "--no-write wrote nothing"; fi
  expect_exit "invalid device index" 1 -- \
    "$BINARY" -i "$WORK/good" -o "$WORK/out_dev" -d 99
  expect_contains "invalid device message" "GPU initialization failed"

  # Independent pixel-level check of one output file, if Pillow is present.
  if "$PYTHON" -c 'import PIL' 2>/dev/null; then
    if "$PYTHON" - "$WORK/good/synthetic_0003.tif" \
         "$WORK/out_good/synthetic_0003_gray.tiff" <<'EOF'
import sys
from PIL import Image
src = Image.open(sys.argv[1]).convert("RGB")
out = Image.open(sys.argv[2])
assert out.mode == "L", out.mode
assert out.size == src.size, (out.size, src.size)
worst = 0
for y in range(src.size[1]):
    for x in range(src.size[0]):
        r, g, b = src.getpixel((x, y))
        expected = int(0.299 * r + 0.587 * g + 0.114 * b + 0.5)
        worst = max(worst, abs(expected - out.getpixel((x, y))))
sys.exit(0 if worst <= 1 else 1)
EOF
    then
      pass "output pixels match the formula (Pillow, +/-1)"
    else
      fail "output pixels differ from the formula"
    fi
  else
    echo "  SKIPPED: Pillow not installed, pixel-level check not run"
    skipped=$((skipped + 1))
  fi
fi

echo
echo "Summary: $passed passed, $failed failed, $skipped skipped"
[[ "$failed" -eq 0 ]]
