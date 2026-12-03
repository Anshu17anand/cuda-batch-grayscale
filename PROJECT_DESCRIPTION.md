# Project Description: Batch Grayscale Conversion with CUDA

Course: *CUDA at Scale for the Enterprise*.
Repository: <https://github.com/Anshu17anand/cuda-batch-grayscale>

> Sections marked **TO COMPLETE IN THE LAB** need real measurements or
> personal observations from the CUDA lab and are deliberately left empty
> rather than filled with invented values.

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

Results of the GPU tests: **TO COMPLETE IN THE LAB** (copy the pass counts
from `execution_log.txt`).

## Results and performance measurements

**TO COMPLETE IN THE LAB.** Run `bash run.sh --with-tests`, then
`bash scripts/benchmark_threads.sh images 3`, and fill in:

| Quantity | Measured value |
|----------|----------------|
| GPU model, driver, CUDA version | |
| Images discovered / succeeded / failed | |
| Total pixels processed | |
| GPU processing time (H2D + kernel + D2H) | |
| Kernel time alone / kernel throughput (Gpixel/s) | |
| Host TIFF read / write time | |
| Total execution time (with `--verify`) | |
| Total execution time (without `--verify`) | |
| Best threads-per-block from the sweep | |
| Verification: images within tolerance / max difference | |

Report only these measured numbers; do not state a speed-up unless a baseline
was measured in the same run.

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

## Challenges encountered in the lab and lessons learned

**TO COMPLETE BY THE AUTHOR** from real experience with the lab run (build
issues, driver/toolkit versions, anything surprising in the measurements). No
entries have been invented here.

Points the code and measurements are set up to let you comment on: how much of
the total time is host I/O versus GPU work; how block size affects kernel time;
and what the difference between GPU processing time and total execution time
says about where to optimize next (for example overlapping transfers and file
I/O with CUDA streams and pinned memory, which is not implemented).
