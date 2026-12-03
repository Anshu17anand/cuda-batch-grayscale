# Project Description: Batch Grayscale Conversion with CUDA

Course: *CUDA at Scale for the Enterprise*.
Repository: <https://github.com/Anshu17anand/cuda-batch-grayscale>

> The measurements below come from a run on a Tesla T4 on Google Colab
> (CUDA 13.0), not from the Coursera lab environment.

## Purpose

The project converts a whole directory of color TIFF images to 8-bit grayscale
in one program run, using the GPU for the pixel computation. Grayscale
conversion is a common preprocessing step for edge detection, feature
extraction and OCR, and it becomes a throughput problem when there are many
images. The deliverable is a tool that is reliable (it validates input, checks
every CUDA call, survives bad files), verifiable (it can compare every GPU
result against a CPU reference) and measurable (it reports image counts,
pixel counts and GPU and wall-clock times).

It builds on a reference implementation from another student's repository
(credited in the README); the restructuring, correctness and tooling work is
this submission's contribution.

## Image-processing algorithm

For each pixel, the luma value is the weighted sum of its channels (ITU-R
BT.601):

```
Y = 0.299 R + 0.587 G + 0.114 B
```

The sum is rounded to the nearest integer and clamped to 0-255; the alpha
channel is ignored. The weights add up to 1, so a neutral gray pixel keeps its
value and white stays 255. The output is an uncompressed 8-bit single-channel
TIFF.

## CUDA kernel and GPU parallelism

Every pixel is independent of every other pixel, which makes this a
data-parallel problem with no communication between threads. Per image, the
program decodes the TIFF into a flat array of `N = width x height` packed
32-bit RGBA values, copies it to the GPU, runs one kernel and copies `N` bytes
back.

The kernel assigns **one thread to one pixel**: thread
`i = blockIdx.x * blockDim.x + threadIdx.x` reads `rgba[i]`, unpacks R, G and B
with shifts and masks, evaluates the formula in single precision, and writes
`gray[i]`. The launch uses `ceil(N / threads_per_block)` blocks (256 threads per
block by default, configurable with `--threads`), so the grid always covers the
image; a bounds check handles the final partial block, and a grid-stride loop
keeps the kernel correct even if an image needs more blocks than the hardware
allows in a grid. Consecutive threads touch consecutive memory (4-byte reads,
1-byte writes), so global-memory accesses coalesce. There is no shared memory or
synchronization, because there is nothing to share. The arithmetic per pixel is
tiny, so the kernel is expected to be limited by memory bandwidth and the
host-device copies rather than by compute; the measured timings below are what
confirm or refute that.

## Batch processing

`RunBatch` scans the input directory (sorted, `.tif`/`.tiff`, case-insensitive),
initializes the GPU once, and then, for each file: decodes it with libtiff,
converts it on the GPU, optionally verifies it against a double-precision CPU
implementation, and writes `<name>_gray.tiff`. A file that cannot be decoded,
cannot be converted, fails verification or cannot be written is recorded with
its reason and counted as failed; the batch continues. Device buffers are
allocated once and grown only when a larger image appears. Timings come from
CUDA events (copy in, kernel, copy out) and from a wall-clock timer around the
entire run. The final summary reports the GPU name, images discovered /
processed / failed, total pixels, GPU time and total time.

## Dataset and scale

141 TIFF images from the USC-SIPI Image Database (collections *aerials*,
*misc*, *textures*): 80,691,044 pixels in total (computed with Pillow on the
downloaded files), image sizes from 256x256 to 2250x2250. 51 files are stored
as RGB and 90 as single-channel gray (texture images and some classic test
images), which the program accepts and converts to the same gray level. About
323 MB (308 MiB) of RGBA data (80.7 M pixels x 4 bytes) is sent to the GPU in
one run.
The images are fetched by `scripts/download_dataset.sh` with checksum
verification and are not stored in the repository; the SIPI terms
("intended for research purposes") are noted in `images/README.md`.

## Correctness

- The CPU reference shares no code with the kernel: it is an independent
  double-precision implementation of the formula.
- Tests compare the GPU with the reference for all 2^24 RGB values, for image
  sizes around block-size boundaries, for five block sizes, and for buffer
  reuse; the CLI tests cover bad input and partial failure.
- Measured on the host while developing: float vs double differs by at most 1
  gray level, for 3,353 of 16,777,216 colors. Verification therefore allows
  +/-1 and reports the observed maximum.

Results on the T4: host tests 92 checks, GPU tests 213 checks (including all
2^24 colors) and CLI tests 39 passed, with 0 failures.

## Results and performance measurements

Run on 2026-12-03 on Google Colab with a Tesla T4 (compute capability 7.5,
40 SMs), driver 580.82.07, CUDA 13.0. One execution processed all 141 images
(80,691,044 pixels, 307.81 MiB of RGBA data); none failed. Raw logs are in the
repository (`execution_log.txt`, `execution_log_no_verify.txt`,
`results/benchmark_threads_colab_T4.txt`).

| Quantity | With `--verify` | Without `--verify` |
|----------|----------------:|-------------------:|
| Images discovered / succeeded / failed | 141 / 141 / 0 | 141 / 141 / 0 |
| GPU processing time (H2D + kernel + D2H) | 106.6 ms | 106.4 ms |
| Kernel time alone | 2.6 ms | 3.3 ms |
| Host TIFF read / write | 148 / 90 ms | 182 / 183 ms |
| Total execution time | 1303 ms | 744 ms |
| Kernel throughput | 31.1 Gpixel/s | 24.4 Gpixel/s |
| Verification | all within +/-1, max difference 1 | not run |

Interpretation (single runs on a shared VM, so approximate):

- The kernel itself is only 2-3 ms for 80.7 million pixels. About 97 % of the
  GPU processing time is the host-to-device and device-to-host copies, so the
  operation is limited by data movement, as expected for so little arithmetic
  per pixel.
- The GPU is a small part of the total. Without verification the 744 ms
  splits roughly into 14 % GPU work, 49 % TIFF decoding and encoding on the
  CPU, and 35 % one-time CUDA initialization. The run is I/O-bound.
- Threads per block: 32 was clearly slower; 64 to 512 were indistinguishable;
  1024 was slightly slower. The default (256) is in the best group.
- The GPU output matches the double-precision CPU reference within one gray
  level for every pixel; 5,215 pixels (0.0065 %) differ by exactly one level,
  due to single- versus double-precision rounding at exact .5 boundaries.
- No speed-up over a CPU is claimed; the CPU pass is a verification step, not an
  optimized baseline.

## Challenges addressed (found by inspecting the starting code)

These are engineering problems found while reviewing the reference
implementation, not experiences from running it:

- The Makefile built a source file that does not exist, and the README
  described a `run.sh` and an `images/` folder that were absent, so the project
  could not be built from the repository as published.
- No CUDA call was checked, so a failed allocation or kernel launch would
  silently produce garbage or a partially written file.
- A failed image load leaked host memory, and pixel counts were held in `int`,
  which overflows for very large images.
- The luma weights were 0.30 / 0.59 / 0.11 with truncation instead of the
  standard 0.299 / 0.587 / 0.114 with rounding.
- There was no way to tell how many images succeeded or how much work was done.

## Challenges encountered while running it, and lessons learned

Challenges (each of these actually happened while producing the results):

- **No local GPU and no lab terminal.** The code was developed on a Windows
  PC without an NVIDIA GPU or `nvcc`, and I could not find a lab terminal in
  the Coursera course, so none of the CUDA code could be built or run until I
  moved to Google Colab (Tesla T4). Everything before that, including the
  GPU tests, was written but unexecuted.
- **Wrong runtime and toolchain setup on Colab.** My first notebook ran on a
  CPU runtime, so `nvidia-smi` and `nvcc` were both "command not found".
  After switching the runtime type to a T4 GPU, `nvidia-smi` worked and
  `nvcc` (CUDA 13.0) was found in `/usr/local/cuda/bin`.
- **Running lab commands on the wrong machine.** I first ran the proof-packaging
  commands in Windows PowerShell, where `images/`, `output/` and `/dev/null`
  do not exist, and nearly packaged a template log as "proof". The lesson was
  that proof must be generated on the GPU machine from a real run.
- **A bug in my run script's log.** The first real log reported
  `TIFF files: 0` in its dataset header, because the script counted the files
  before the dataset had been downloaded. I fixed `run.sh` to count after the
  download and re-ran, so the submitted log is consistent.
- **Reading the results correctly.** The kernel finished the whole dataset in
  about 3 ms, which made the end-to-end time look disappointing until the
  breakdown showed where the time went (below).

Lessons learned:

- For an operation this simple, the GPU kernel is not the bottleneck. About
  97 % of the GPU time is host-device copying, and without verification only
  about 14 % of the wall-clock time is GPU work; TIFF decoding and encoding
  (49 %) and CUDA initialization (35 %) dominate. Making the kernel faster
  would not help; overlapping copies and file I/O with CUDA streams, pinned
  memory and reading the next image while the GPU works would.
- Measure before tuning: threads per block mattered only at the extremes
  (32 was clearly slower; 64 to 512 were indistinguishable), and per-image
  kernel times of 10-40 microseconds are close to the timer's resolution.
- Single-precision GPU arithmetic and a double-precision reference disagree
  by at most one gray level, and only for 0.0065 % of pixels; a correctness
  check needs an explicit tolerance and should report the real maximum
  difference instead of hiding it.
- Error checking, verification and tests were worth the effort: with every
  CUDA call checked and the kernel compared against a reference for all 2^24
  colors, the first execution on a GPU passed all 92 + 213 + 39 checks.
- Reproducibility needs scripts for the dataset, build and logging
  (`download_dataset.sh`, `Makefile`, `run.sh`), so that anyone can rerun the
  experiment and regenerate the same kind of evidence.
