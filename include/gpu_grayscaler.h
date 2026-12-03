// GPU RGBA -> 8-bit grayscale conversion.
//
// This header deliberately does not include any CUDA header so that plain C++
// translation units can use it. All CUDA state lives in the private Impl
// defined in gpu_grayscaler.cu.

#ifndef INCLUDE_GPU_GRAYSCALER_H_
#define INCLUDE_GPU_GRAYSCALER_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace grayscale {

struct GpuDeviceInfo {
  std::string name;
  int device_index = 0;
  int compute_major = 0;
  int compute_minor = 0;
  int multiprocessor_count = 0;
  size_t total_memory_bytes = 0;
  int runtime_version = 0;  // As returned by cudaRuntimeGetVersion().
  int driver_version = 0;   // As returned by cudaDriverGetVersion().
};

// Per-conversion GPU timings measured with CUDA events, in milliseconds.
struct GpuTiming {
  double h2d_ms = 0.0;     // Host-to-device copy of the RGBA raster.
  double kernel_ms = 0.0;  // Grayscale kernel execution.
  double d2h_ms = 0.0;     // Device-to-host copy of the gray image.
  double TotalMs() const { return h2d_ms + kernel_ms + d2h_ms; }
};

class GpuGrayscaler {
 public:
  GpuGrayscaler();
  ~GpuGrayscaler();
  GpuGrayscaler(const GpuGrayscaler&) = delete;
  GpuGrayscaler& operator=(const GpuGrayscaler&) = delete;

  // Selects the CUDA device, creates the context and timing events.
  // `threads_per_block` must be in [1, device limit]. Returns false and sets
  // `*error` on failure.
  bool Initialize(int device_index, int threads_per_block, std::string* error);

  const GpuDeviceInfo& device_info() const;

  // Converts `num_pixels` packed RGBA pixels (see grayscale_common.h) to
  // 8-bit gray. `gray` must have room for `num_pixels` bytes. Device buffers
  // are allocated lazily and reused (grown if needed) across calls.
  bool Convert(const uint32_t* rgba, size_t num_pixels, uint8_t* gray,
               GpuTiming* timing, std::string* error);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace grayscale

#endif  // INCLUDE_GPU_GRAYSCALER_H_
