// DEVELOPMENT-ONLY stand-in for src/gpu_grayscaler.cu.
//
// It implements the GpuGrayscaler interface on the CPU so the host-side code
// (CLI, directory scan, TIFF I/O, statistics, verification) can be tested on
// machines that have no NVIDIA GPU or CUDA toolkit. It is NOT a GPU
// implementation: it is only built by `make emulated`, it reports its device
// name as "CPU EMULATION (no GPU)", and no performance numbers obtained with
// it may be used as GPU results.

#include "gpu_grayscaler.h"

#include <chrono>
#include <string>

#include "grayscale_common.h"

namespace grayscale {

struct GpuGrayscaler::Impl {
  GpuDeviceInfo info;
};

GpuGrayscaler::GpuGrayscaler() : impl_(new Impl) {}
GpuGrayscaler::~GpuGrayscaler() = default;

const GpuDeviceInfo& GpuGrayscaler::device_info() const { return impl_->info; }

bool GpuGrayscaler::Initialize(int device_index, int threads_per_block,
                               std::string* error) {
  if (device_index != 0) {
    *error = "device index " + std::to_string(device_index) +
             " is out of range (found 1 emulated device)";
    return false;
  }
  if (threads_per_block < 1 || threads_per_block > 1024) {
    *error = "threads per block must be in [1, 1024]";
    return false;
  }
  impl_->info.name = "CPU EMULATION (no GPU)";
  return true;
}

bool GpuGrayscaler::Convert(const uint32_t* rgba, size_t num_pixels,
                            uint8_t* gray, GpuTiming* timing,
                            std::string* error) {
  if (num_pixels == 0) {
    *error = "image has no pixels";
    return false;
  }
  const auto start = std::chrono::steady_clock::now();
  for (size_t i = 0; i < num_pixels; ++i) gray[i] = RgbaToGray(rgba[i]);
  if (timing != nullptr) {
    timing->kernel_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - start)
                            .count();
  }
  return true;
}

}  // namespace grayscale
