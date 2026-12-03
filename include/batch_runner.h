// Batch driver: converts every TIFF in a directory and gathers statistics.

#ifndef INCLUDE_BATCH_RUNNER_H_
#define INCLUDE_BATCH_RUNNER_H_

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

#include "cli_options.h"
#include "gpu_grayscaler.h"

namespace grayscale {

struct FailedImage {
  std::string path;
  std::string reason;
};

struct BatchStats {
  size_t images_discovered = 0;
  size_t images_succeeded = 0;
  size_t files_skipped = 0;  // Non-TIFF files in the input directory.
  uint64_t total_pixels = 0;  // Successfully processed images only.
  uint64_t total_input_bytes = 0;  // RGBA bytes copied to the GPU.
  uint32_t min_width = 0;   // Smallest / largest dimensions seen among
  uint32_t min_height = 0;  // successfully processed images.
  uint32_t max_width = 0;
  uint32_t max_height = 0;
  GpuTiming gpu;              // Sum over all successful images.
  double read_ms = 0.0;       // Host: decoding input TIFFs.
  double write_ms = 0.0;      // Host: encoding output TIFFs.
  double init_ms = 0.0;       // CUDA device/context initialization.
  double verify_ms = 0.0;     // Host: CPU reference + comparison.
  double total_ms = 0.0;      // Wall clock for the whole run.
  // Verification (only meaningful when Options::verify is set).
  size_t images_verified = 0;
  size_t images_verify_failed = 0;
  int max_abs_diff = 0;
  uint64_t pixels_different = 0;
  std::vector<FailedImage> failures;
};

// Runs the whole batch described by `options`, printing progress and the
// final summary to `out` and fatal problems to `err`. Returns the process
// exit status (0 success, 1 fatal error, 2 some images failed).
int RunBatch(const Options& options, std::ostream& out, std::ostream& err,
             BatchStats* stats);

}  // namespace grayscale

#endif  // INCLUDE_BATCH_RUNNER_H_
