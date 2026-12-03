#!/usr/bin/env bash
# Downloads the USC-SIPI image database collections used for the demo and
# flattens them into one directory of TIFF files.
#
#   scripts/download_dataset.sh [DEST_DIR]      (default DEST_DIR: images)
#
# Collections (https://sipi.usc.edu/database/):
#   aerials   38 TIFFs  (mostly RGB aerial photographs, 512-2250 px)
#   misc      39 TIFFs  (classic test images; RGB and gray, 256-1024 px)
#   textures  64 TIFFs  (gray textures, 512 px)
# Total: 141 images. Files are renamed <collection>_<original-name>.tiff.
#
# The images are provided by USC-SIPI "for research purposes"; USC-SIPI does
# not own the copyright of most of them. They are therefore downloaded on
# demand and are NOT committed to this repository.
#
# Requires: curl or wget; unzip or python3; sha256sum or shasum.

set -euo pipefail

BASE_URL="https://sipi.usc.edu/database"
DEST_DIR="${1:-images}"
CACHE_DIR="${DATASET_CACHE:-.cache/sipi}"

# collection : expected SHA-256 of <collection>.zip : expected TIFF count
COLLECTIONS=(
  "aerials:3cda6546518bb38b49dbb0ea62ad5547eb23e034ad0071a18199d23de4130af1:38"
  "misc:cc7186ff5197aaaee6384364f4177ad78773cc147ed134a19384b8b20ce4bacf:39"
  "textures:24ec9447a98f7c789147b7b43c266fe171c2cbbd3765af811fe77bb3583a457a:64"
)

die() { echo "ERROR: $*" >&2; exit 1; }

download() {  # url, output file
  if command -v curl >/dev/null 2>&1; then
    curl -fL --progress-bar --retry 3 --connect-timeout 20 -o "$2" "$1"
  elif command -v wget >/dev/null 2>&1; then
    wget -q --tries=3 -O "$2" "$1"
  else
    die "neither curl nor wget is installed"
  fi
}

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | cut -d' ' -f1
  else
    die "neither sha256sum nor shasum is installed"
  fi
}

extract() {  # zip file, destination directory
  mkdir -p "$2"
  if command -v unzip >/dev/null 2>&1; then
    unzip -q -o "$1" -d "$2"
  elif command -v python3 >/dev/null 2>&1; then
    python3 -m zipfile -e "$1" "$2"
  else
    die "neither unzip nor python3 is installed"
  fi
}

mkdir -p "$CACHE_DIR" "$DEST_DIR"
total=0
for entry in "${COLLECTIONS[@]}"; do
  IFS=: read -r name expected_sha expected_count <<<"$entry"
  zip_file="$CACHE_DIR/$name.zip"

  if [[ ! -f "$zip_file" ]]; then
    echo "Downloading $name.zip ..."
    download "$BASE_URL/$name.zip" "$zip_file"
  else
    echo "Using cached $zip_file"
  fi

  actual_sha="$(sha256_of "$zip_file")"
  if [[ "$actual_sha" != "$expected_sha" ]]; then
    echo "Checksum mismatch for $name.zip" >&2
    echo "  expected $expected_sha" >&2
    echo "  actual   $actual_sha" >&2
    if [[ "${ALLOW_CHECKSUM_MISMATCH:-0}" != "1" ]]; then
      die "delete $zip_file and retry, or set ALLOW_CHECKSUM_MISMATCH=1 if" \
          "USC-SIPI has changed the file"
    fi
  fi

  extract_dir="$CACHE_DIR/extracted_$name"
  rm -rf "$extract_dir"
  extract "$zip_file" "$extract_dir"

  count=0
  while IFS= read -r -d '' file; do
    base="$(basename "$file")"
    cp "$file" "$DEST_DIR/${name}_${base%.*}.tiff"
    count=$((count + 1))
  done < <(find "$extract_dir" -type f \( -iname '*.tif' -o -iname '*.tiff' \) \
             -print0)
  echo "  $name: $count TIFF file(s)"
  if [[ "$count" -ne "$expected_count" ]]; then
    echo "  WARNING: expected $expected_count files" >&2
  fi
  total=$((total + count))
done

echo "Prepared $total image(s) in $DEST_DIR/"
