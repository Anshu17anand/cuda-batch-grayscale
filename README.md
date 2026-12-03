# cuda-batch-grayscale

Batch conversion of RGB TIFF images to 8-bit grayscale on the GPU with CUDA.

Course project for *CUDA at Scale for the Enterprise*. A longer write-up is in
[PROJECT_DESCRIPTION.md](PROJECT_DESCRIPTION.md).

> **Status.** The code was built and run on an NVIDIA Tesla T4 (Google Colab,
> CUDA 13.0): all tests pass and all 141 demo images were converted. The raw
> logs are [`execution_log.txt`](execution_log.txt) and
> [`execution_log_no_verify.txt`](execution_log_no_verify.txt); see
> [Results](#results). This was **not** run on the Coursera lab environment.

## Overview

The program scans a directory for `.tif` / `.tiff` images, sends each one to
the GPU, converts every pixel to a gray level with a CUDA kernel, and writes the
result as `<name>_gray.tiff`. One execution processes the whole directory
(the demo dataset has 141 images, about 80.7 million pixels) and ends with a
summary of what was processed and how long the GPU work took.

## Problem statement

Converting a large collection of images to grayscale is a typical first step
for image-processing pipelines (edge detection, feature extraction, OCR,
compression). The operation is identical and independent for every pixel, so
it maps naturally onto thousands of GPU threads. The goal of this project is to
build a reliable command-line tool that performs the conversion for a whole
batch of images in one run, checks every CUDA call, verifies the GPU output
against a CPU reference, and reports meaningful execution statistics.

## Features

- Batch processing of every TIFF in an input directory in a single execution.
- CUDA kernel with one thread per pixel (grid-stride loop for very large
  images); device buffers are reused across images.
- Command-line interface with long and short options, input validation and
  distinct exit codes (see [Usage](#usage)).
- Error handling that keeps the batch going: unreadable or corrupt files are
  reported and counted, the other images are still converted.
- Every CUDA runtime call is checked; messages include the call, file, line
  and CUDA error name.
- Optional `--verify`: each GPU result is compared with an independent
  double-precision CPU implementation.
- Statistics: GPU name, images discovered / succeeded / failed, total pixels,
  GPU time (host-to-device, kernel, device-to-host measured with CUDA events),
  host I/O time, and total wall-clock time.
- Unit tests (host + GPU), CLI end-to-end tests, a `compute-sanitizer` target.
- Code follows the Google C++ Style Guide; `cpplint` reports no findings with
  the project's `CPPLINT.cfg`.

## CUDA algorithm

### Grayscale formula

For each pixel the luma is computed with the ITU-R BT.601 weights:

```
Y = 0.299 * R + 0.587 * G + 0.114 * B
```

The result is rounded to the nearest integer (`Y + 0.5`, truncated) and clamped
to 0-255. Alpha is ignored. (The upstream project used 0.30 / 0.59 / 0.11; see
[Attribution](#attribution-and-contributions).)

### GPU parallelization

Per image:

1. **Decode** the TIFF on the CPU with libtiff into a packed 32-bit RGBA raster
   (`TIFFReadRGBAImageOriented`, row 0 = top row). Palette, gray and other
   color models are expanded to RGBA by libtiff.
2. **Copy** the raster to the GPU (`cudaMemcpy`, host to device).
3. **Launch** the kernel. The pixel array is treated as a flat 1-D array of
   `N = width * height` elements:

   ```cuda
   __global__ void RgbaToGrayKernel(const uint32_t* rgba, uint8_t* gray,
                                    size_t num_pixels) {
     const size_t stride = (size_t)gridDim.x * blockDim.x;
     for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
          i < num_pixels; i += stride) {
       gray[i] = RgbaToGray(rgba[i]);   // 3 multiply-adds on R, G, B
     }
   }
   ```

   The grid has `ceil(N / threads_per_block)` blocks, so each thread handles
   exactly one pixel for ordinary images; the grid-stride loop only matters if
   the grid would exceed the hardware limit. The bounds check `i < num_pixels`
   makes the last, partially filled block safe. Neighbouring threads read
   neighbouring 4-byte words and write neighbouring bytes, so global-memory
   accesses are coalesced. Pixels are independent, so there is no
   synchronization or shared memory.
4. **Copy** the 8-bit result back (device to host).
5. **Encode** an uncompressed 8-bit grayscale TIFF with libtiff.

Between images the program keeps the device buffers and grows them only when a
larger image arrives, instead of allocating and freeing per image.

## Project structure

```
.
├── include/                    Headers
│   ├── grayscale_common.h        Shared host/device formula (RgbaToGray)
│   ├── gpu_grayscaler.h          GPU interface (no CUDA headers needed)
│   ├── cuda_utils.h              CUDA error-check macro
│   ├── cpu_reference.h           CPU reference + comparison
│   ├── tiff_io.h                 libtiff read/write
│   ├── file_utils.h              Directory scan, helpers
│   ├── cli_options.h             Command-line parsing
│   └── batch_runner.h            Batch loop + statistics
├── src/
│   ├── gpu_grayscaler.cu         CUDA kernel, memory, timing events
│   ├── batch_runner.cc, cli_options.cc, tiff_io.cc, file_utils.cc,
│   │   cpu_reference.cc, main.cc
├── tests/
│   ├── host_tests.cc             Formula, TIFF layout, CLI parsing, listing
│   ├── gpu_tests.cc              GPU vs CPU: all 2^24 colors, many sizes
│   ├── cli_tests.sh              End-to-end CLI tests
│   ├── test_util.h
│   └── cpu_emulation/            CPU stand-in for GPU-less development only
├── scripts/
│   ├── download_dataset.sh       Downloads the 141-image dataset
│   ├── make_synthetic_dataset.py Synthetic images for smoke tests
│   └── benchmark_threads.sh      Threads-per-block sweep
├── images/                     Input images (not committed; see images/README.md)
├── output/                     Results (not committed)
├── screenshots/                Proof-of-execution screenshots (see its README)
├── Makefile
├── run.sh                      Build + run + write execution_log.txt
├── execution_log.txt           Log of the T4 run with tests and --verify
├── execution_log_no_verify.txt Log of the T4 run without verification
├── results/                    Block-size sweep output
├── PROJECT_DESCRIPTION.md
└── CPPLINT.cfg
```

## Requirements

| Requirement | Notes |
|-------------|-------|
| NVIDIA GPU + driver | Any CUDA-capable GPU |
| CUDA Toolkit 11.0 or newer | `nvcc` must support `-std=c++17` |
| C++17 host compiler | `g++` 9 or newer (older GCC needs `-lstdc++fs`) |
| libtiff development files | Ubuntu/Debian: `sudo apt install libtiff-dev` |
| GNU make, bash | |
| `curl` or `wget`, and `unzip` or `python3` | Only for `download_dataset.sh` |
| `compute-sanitizer`, `cpplint` | Optional (`make sanitize`, `make lint`) |
| Pillow | Optional; enables the pixel-level check in `cli_tests.sh` |

The Makefile uses `nvcc` from `PATH` (or `$CUDA_HOME/bin/nvcc`). It selects the
GPU architecture with `-arch=native` when `nvcc` accepts it; otherwise it
falls back to `nvcc`'s default. Override with `make CUDA_ARCH=sm_75` (use your
GPU's compute capability, e.g. from `nvidia-smi --query-gpu=compute_cap
--format=csv`).

## Dataset

141 TIFF images from the USC-SIPI Image Database (collections `aerials`,
`misc`, `textures`), 80,691,044 pixels in total, measured with Pillow on the
downloaded files. They are downloaded on demand (not committed):

```bash
bash scripts/download_dataset.sh images
```

Details, composition and the license note are in
[images/README.md](images/README.md). The images are "intended for research
purposes"; USC-SIPI does not own the copyright of most of them. Note that 90 of
the 141 files are stored as single-channel gray, so for those the conversion
returns the same gray level; 51 are true RGB.

## Build

```bash
make            # produces build/convert_batch
```

Other targets: `make test`, `make test-host`, `make test-gpu`,
`make sanitize`, `make lint`, `make clean`.

## Usage

```
build/convert_batch --input DIR --output DIR [options]
build/convert_batch DIR_IN DIR_OUT [-t N]            (legacy positional form)

  -i, --input DIR       Directory containing input TIFF images.
  -o, --output DIR      Directory for results (created if missing).
  -t, --threads N       CUDA threads per block, 1-1024 (default 256).
  -d, --device N        CUDA device index (default 0).
      --max-images N    Process at most N images (default: all).
      --verify          Check every GPU result against a CPU reference.
      --no-write        Do not write output files.
  -q, --quiet           Print only the final summary.
  -h, --help            Show this help and exit.
```

Exit status: `0` all images converted, `1` invalid usage or fatal error
(missing directory, no images, no GPU), `2` the batch ran but at least one
image failed.

Examples:

```bash
build/convert_batch --input images --output output
build/convert_batch -i images -o output -t 512 --verify
build/convert_batch -i images -o output --max-images 10 --quiet
bash run.sh                       # build, download dataset if needed, run, log
bash run.sh --with-tests          # additionally run all tests into the log
```

### Expected output

Per image, then a summary. Values in `<angle brackets>` are placeholders
showing the format, **not measurements**. The dataset-derived values (141
images, 80,691,044 pixels, 256x256 to 2250x2250) are what a fully successful run
on the demo dataset should report; they were computed independently with
Pillow, not taken from this program:

```
Using GPU 0: <GPU model> (compute capability <x.y>)
Found 141 TIFF image(s) in images
[  1/141] OK   aerials_2.1.01.tiff  512x512  262,144 px  GPU <t> ms (kernel <t> ms)  verify: max diff <d>
...
================ Batch Grayscale Summary ================
GPU name:                      <GPU model>
Compute capability:            <x.y> (<n> SMs, <n> MiB)
CUDA runtime / driver:         <x.y> / <x.y>
Threads per block:             256
Input directory:               images
Output directory:              output
Non-TIFF files skipped:        0
Images discovered:             141
Images successfully processed: 141
Images failed:                 0
Total pixels processed:        80,691,044
Image size range (WxH):        256x256 to 2250x2250
RGBA data sent to GPU:         <n> MiB
GPU processing time:           <t> ms  (host-to-device + kernel + device-to-host)
    host-to-device copy:       <t> ms
    grayscale kernel:          <t> ms
    device-to-host copy:       <t> ms
Host TIFF read time:           <t> ms
Host TIFF write time:          <t> ms
CUDA initialization time:      <t> ms
CPU verification time:         <t> ms (not part of GPU time)
Total execution time:          <t> ms  (wall clock, includes file I/O)
Kernel throughput:             <x> Gpixel/s (kernel only)
End-to-end throughput:         <x> images/s, <x> Mpixel/s
Verification vs CPU reference: 141 image(s) within +/-1 gray level, 0 outside; ...
=========================================================
RESULT: SUCCESS
```

A failed image prints `[ n/N] FAIL <file>: <reason>` and is listed again at
the end of the summary. `images discovered`, `succeeded` and `failed` always
add up.

## Performance measurement methodology

- **GPU processing time** is the sum, over all successfully processed images,
  of three intervals measured with `cudaEvent_t` on the default stream:
  host-to-device copy, kernel, device-to-host copy. The kernel time alone is
  reported separately.
- The CUDA context is created before the first image (`cudaFree(0)` in
  `Initialize`), and its cost is reported as *CUDA initialization time*, so it
  is not attributed to the first image.
- **Total execution time** is wall-clock time (`std::chrono::steady_clock`)
  from the start of directory scanning to the end of the last image. It
  includes file decoding and encoding, and, when `--verify` is on, the CPU
  verification. For a number that excludes verification, run without
  `--verify` (`bash run.sh --no-verify`).
- Files are processed one after another; the program does not overlap I/O
  with GPU work, so total time is expected to be dominated by host I/O rather
  than by the kernel. This is a hypothesis to check against the measured
  *Host TIFF read time* and *kernel* lines, not a result.
- `bash scripts/benchmark_threads.sh images 3` repeats the run (read-only, no
  writing, no verification) for 32 to 1024 threads per block, three times
  each, and prints every measurement.
- No speed-up over the CPU or over the upstream project is claimed. The CPU
  reference time is printed as *CPU verification time*, but it is a
  correctness check (double precision, includes the comparison), not a tuned
  CPU baseline.

## Results

Measured on 2026-12-03 on a **Google Colab** runtime: Tesla T4 (compute
capability 7.5, 40 SMs, 15 GB), driver 580.82.07, CUDA 13.0, input = the 141
demo images (80,691,044 pixels, 307.81 MiB as RGBA). Raw data:
`execution_log.txt` (tests + `--verify`), `execution_log_no_verify.txt`,
`results/benchmark_threads_colab_T4.txt`. Each configuration was run once (the
sweep three times); Colab is a shared VM, so treat differences of a few
percent, and larger swings in file I/O, as noise.

| Quantity | With `--verify` | Without `--verify` |
|----------|----------------:|-------------------:|
| Images discovered / processed / failed | 141 / 141 / 0 | 141 / 141 / 0 |
| Total pixels processed | 80,691,044 | 80,691,044 |
| GPU processing time (H2D + kernel + D2H) | 106.642 ms | 106.437 ms |
| - host-to-device copy | 83.565 ms | 78.632 ms |
| - grayscale kernel | 2.598 ms | 3.312 ms |
| - device-to-host copy | 20.479 ms | 24.492 ms |
| Host TIFF read / write | 148.3 / 90.1 ms | 182.1 / 183.3 ms |
| CUDA initialization | 156.3 ms | 257.8 ms |
| CPU verification | 790.4 ms | not run |
| **Total execution time** | **1303.2 ms** | **744.2 ms** |
| Kernel throughput | 31.1 Gpixel/s | 24.4 Gpixel/s |
| End-to-end throughput | 108 images/s | 189 images/s |

Tests on the same machine: host tests 92 checks, GPU tests 213 checks, CLI
tests 39 passed; 0 failures, 0 skipped.

Verification: all 141 images are within +/-1 gray level of the CPU reference;
the maximum difference is 1 and 5,215 of 80,691,044 pixels (0.0065 %) differ.
The same effect appears in the all-2^24-colors GPU test (3,693 differing
values; the host's float formula differs in 3,712). The cause is rounding at
exact .5 boundaries between single- and double-precision arithmetic.

What the numbers show (single runs, so approximate):

- **Transfers, not arithmetic, dominate the GPU time.** About 97 % of the GPU
  processing time is the two copies; the kernel is about 2.4-3.1 %.
- **The GPU is a small part of the wall-clock time.** Without verification,
  GPU work is about 14 % of the 744 ms, TIFF read and write about 49 %, and
  CUDA initialization about 35 %.
- **Block size:** with 32 threads per block the kernel was clearly slower
  (5.1-7.7 ms for the whole dataset); 64, 128, 256 and 512 were
  indistinguishable (about 2.6-3.0 ms); 1024 was slightly slower (3.1-3.3 ms).
  The default of 256 is in the best group, but the sweep does not show it to be
  uniquely best.
- **Kernel throughput** of 24-31 Gpixel/s corresponds, at 5 bytes moved per
  pixel (4 read, 1 written), to roughly 120-155 GB/s of memory traffic. That
  is a back-of-the-envelope estimate, and the per-image kernels (10-40 us) are
  short enough that timer resolution matters.
- No speed-up over a CPU is claimed: the CPU time above is a double-precision
  verification pass, not an optimized baseline.

## Correctness testing

```bash
make test-host    # no GPU needed
make test-gpu     # needs a GPU
make test         # both
bash tests/cli_tests.sh          # end-to-end CLI tests (build first)
make sanitize     # run under compute-sanitizer (memcheck): out-of-bounds, leaks
```

What is covered:

- **Formula / reference** (`host_tests`): known values (black, white, pure
  channels, alpha ignored); exhaustive comparison of the float formula with the
  double reference over all 2^24 colors.
- **Memory layout** (`host_tests`): a 3x2 image with all-distinct pixels is
  written, read back through `ReadTiffAsRgba`, and every pixel is checked, so
  a flipped or transposed layout would fail.
- **GPU kernel** (`gpu_tests`): all 2^24 RGB values on the GPU against the CPU
  reference; 12 image sizes (1 pixel up to ~4 M pixels, including sizes just
  below/above multiples of the block size) with 5 block sizes (1 to 1024);
  a canary region after the output buffer to catch over-long copies; buffer
  reuse while shrinking and growing; error paths (bad device index, bad block
  size, zero pixels, uninitialized object).
- **CLI** (`cli_tests.sh`): invalid arguments, missing/empty/invalid
  directories, same input/output directory, a batch containing a corrupt TIFF
  and a non-TIFF file (exit 2, correct counts), `--verify`, `--max-images`,
  `--no-write`, the legacy positional form, and (with Pillow) a pixel-level
  check of an output file against the formula.
- **Device-side bounds**: `make sanitize` runs the real program under
  `compute-sanitizer --tool memcheck`.

## Known limitations

- Only the first page/directory of a TIFF is read; other formats (PNG, JPEG)
  are not supported. Compressed TIFFs work only if the installed libtiff was
  built with that codec.
- Output is always 8-bit, single-channel, uncompressed. 16-bit inputs are
  reduced to 8 bits by libtiff before conversion. Alpha is ignored (not
  un-premultiplied).
- Images with more than 2^31 - 1 pixels are rejected.
- Images are processed sequentially on one stream with pageable-memory copies;
  there is no overlap of transfers, kernels and file I/O (possible future
  work, not implemented).
- Input names that differ only by extension (`a.tif`, `a.tiff`) would map to
  the same output name; the second one is reported as a failure.
- The directory scan is not recursive.
- Results were measured on a single GPU model (Tesla T4, Google Colab) and on
  single runs; they are not a rigorous benchmark.

## Attribution and contributions

This project **started from** the upstream repository
<https://github.com/Ashwin-996/High-Performance-Image-Grayscale-Conversion-CUDA>
(by Ashwin-996), which I used as a reference. The upstream repository has no
license file, so it is credited here and used for coursework only.

What came from upstream (ideas and structure, preserved where sensible):

- The overall design: libtiff read -> pack to RGBA -> one GPU thread per pixel
  -> write `<name>_gray.tiff`; the `_gray.tiff` naming; the `-t` threads
  option and the positional `<input_dir> <output_dir>` form; use of
  `TIFFReadRGBAImageOriented` and scanline writing.

What this submission changed or added (in this repository's commits):

- Replaced the single-file implementation with a modular, Google-style layout
  (`include/`, `src/`).
- Standard BT.601 weights (0.299 / 0.587 / 0.114) with rounding, replacing
  0.30 / 0.59 / 0.11 with truncation.
- Full CUDA error checking, `size_t` indexing, bounds-safe grid-stride kernel,
  device-buffer reuse, RAII cleanup (the upstream code leaked host memory when
  an image failed to load and ignored all CUDA errors).
- Robust CLI (`--input/--output/--threads/--device/--max-images/--verify/
  --no-write/--quiet/--help`), validation, exit codes.
- Batch statistics, CUDA-event timing, CPU reference verification.
- Tests, `Makefile` (the upstream Makefile referenced a non-existent source
  file), `run.sh`, dataset script, synthetic-data script, benchmark script,
  documentation, `.gitignore`, `.gitattributes`, `CPPLINT.cfg`.
- The committed upstream Linux binary was removed.

AI assistance: this restructuring and documentation were produced with the
help of the Claude Code AI assistant, under my direction. I am responsible for
reviewing and submitting it.

## References

- NVIDIA, *CUDA C++ Programming Guide* and *CUDA C++ Best Practices Guide*.
- libtiff: <http://www.libtiff.org/>
- ITU-R Recommendation BT.601 (luma coefficients 0.299, 0.587, 0.114).
- Google C++ Style Guide: <https://google.github.io/styleguide/cppguide.html>
- USC-SIPI Image Database: <https://sipi.usc.edu/database/>
