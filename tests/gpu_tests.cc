// GPU correctness tests: compares the CUDA kernel with the CPU reference.
// Requires an NVIDIA GPU. Uses only the public GpuGrayscaler interface, so
// it contains no CUDA code itself.

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "cpu_reference.h"
#include "gpu_grayscaler.h"
#include "test_util.h"

using grayscale::CompareGray;
using grayscale::GpuGrayscaler;
using grayscale::GpuTiming;
using grayscale::RgbaToGrayCpu;

namespace {

constexpr uint8_t kCanary = 0xA5;
constexpr size_t kCanaryBytes = 64;

// Deterministic pseudo-random pixels (xorshift32).
std::vector<uint32_t> RandomPixels(size_t count, uint32_t seed) {
  std::vector<uint32_t> pixels(count);
  uint32_t state = seed;
  for (size_t i = 0; i < count; ++i) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    pixels[i] = state;
  }
  return pixels;
}

// Converts on the GPU and checks against the CPU reference, including that
// nothing was written past the end of the output buffer.
void CheckConversion(GpuGrayscaler* gpu, const std::vector<uint32_t>& rgba,
                     const char* label) {
  const size_t n = rgba.size();
  std::vector<uint8_t> out(n + kCanaryBytes, kCanary);
  std::vector<uint8_t> expected(n);
  RgbaToGrayCpu(rgba.data(), n, expected.data());

  GpuTiming timing;
  std::string error;
  const bool ok = gpu->Convert(rgba.data(), n, out.data(), &timing, &error);
  if (!ok) std::printf("  [%s] Convert failed: %s\n", label, error.c_str());
  TEST_CHECK(ok);
  if (!ok) return;

  const grayscale::GrayComparison c =
      CompareGray(expected.data(), out.data(), n);
  if (c.num_out_of_tolerance != 0 || c.max_abs_diff > 0) {
    std::printf("  [%s] n=%zu max diff %d, %zu differ, %zu out of tolerance\n",
                label, n, c.max_abs_diff, c.num_different,
                c.num_out_of_tolerance);
  }
  TEST_CHECK_EQ(0, c.num_out_of_tolerance);
  for (size_t i = 0; i < kCanaryBytes; ++i) {
    if (out[n + i] != kCanary) {
      TEST_CHECK(false && "output canary overwritten");
      break;
    }
  }
  TEST_CHECK(timing.kernel_ms >= 0.0 && timing.h2d_ms >= 0.0 &&
             timing.d2h_ms >= 0.0);
}

void TestSizesAndBlockSizes() {
  std::printf("TestSizesAndBlockSizes\n");
  const size_t sizes[] = {1,   2,   31,   32,   33,         255,
                          256, 257, 1000, 4097, 262144 + 7, (1 << 22) + 13};
  const int block_sizes[] = {1, 32, 96, 256, 1024};
  for (int threads : block_sizes) {
    GpuGrayscaler gpu;
    std::string error;
    TEST_CHECK(gpu.Initialize(0, threads, &error));
    if (!error.empty()) std::printf("  init error: %s\n", error.c_str());
    for (size_t n : sizes) {
      // 1 thread per block with millions of blocks is slow but valid; skip the
      // largest case for it to keep the test quick.
      if (threads == 1 && n > 100000) continue;
      CheckConversion(&gpu, RandomPixels(n, 12345u + threads), "sizes");
    }
  }
}

void TestBufferReuse() {
  std::printf("TestBufferReuse\n");
  GpuGrayscaler gpu;
  std::string error;
  TEST_CHECK(gpu.Initialize(0, 256, &error));
  // Shrinking and growing sequence on one instance.
  for (size_t n : {size_t{100000}, size_t{10}, size_t{500000}, size_t{1},
                   size_t{500000}, size_t{600001}}) {
    CheckConversion(&gpu, RandomPixels(n, static_cast<uint32_t>(n) + 7),
                    "reuse");
  }
}

void TestAllRgbColors() {
  std::printf("TestAllRgbColors (all 2^24 RGB values)\n");
  GpuGrayscaler gpu;
  std::string error;
  TEST_CHECK(gpu.Initialize(0, 256, &error));
  const size_t n = size_t{1} << 24;
  std::vector<uint32_t> rgba(n);
  for (size_t i = 0; i < n; ++i) {
    // Alpha varies with the index to confirm it never influences the result.
    rgba[i] = static_cast<uint32_t>(i) | (static_cast<uint32_t>(i * 7) << 24);
  }
  CheckConversion(&gpu, rgba, "all-colors");
}

void TestErrorHandling() {
  std::printf("TestErrorHandling\n");
  std::string error;
  {
    GpuGrayscaler gpu;
    TEST_CHECK(!gpu.Initialize(999, 256, &error));
    TEST_CHECK(!error.empty());
  }
  {
    GpuGrayscaler gpu;
    error.clear();
    TEST_CHECK(!gpu.Initialize(0, 0, &error));
    TEST_CHECK(!error.empty());
    error.clear();
    TEST_CHECK(!gpu.Initialize(0, 100000, &error));
    TEST_CHECK(!error.empty());
  }
  {
    GpuGrayscaler gpu;  // Never initialized.
    uint32_t pixel = 0;
    uint8_t out = 0;
    error.clear();
    TEST_CHECK(!gpu.Convert(&pixel, 1, &out, nullptr, &error));
    TEST_CHECK(!error.empty());
  }
  {
    GpuGrayscaler gpu;
    TEST_CHECK(gpu.Initialize(0, 256, &error));
    uint32_t pixel = 0;
    uint8_t out = 0;
    error.clear();
    TEST_CHECK(!gpu.Convert(&pixel, 0, &out, nullptr, &error));
    TEST_CHECK(!error.empty());
  }
}

}  // namespace

int main() {
  {
    GpuGrayscaler probe;
    std::string error;
    if (!probe.Initialize(0, 256, &error)) {
      std::printf("No usable CUDA GPU, cannot run GPU tests: %s\n",
                  error.c_str());
      return 1;
    }
    const grayscale::GpuDeviceInfo& info = probe.device_info();
    std::printf("Running GPU tests on: %s (compute capability %d.%d)\n",
                info.name.c_str(), info.compute_major, info.compute_minor);
  }
  TestErrorHandling();
  TestSizesAndBlockSizes();
  TestBufferReuse();
  TestAllRgbColors();
  TEST_REPORT_AND_RETURN();
}
