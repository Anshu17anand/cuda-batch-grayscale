#include "gpu_grayscaler.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>

#include "cuda_utils.h"
#include "grayscale_common.h"

namespace grayscale {
namespace {

// Largest grid size we launch. The kernel uses a grid-stride loop, so images
// with more pixels than blocks * threads are still handled correctly.
constexpr size_t kMaxBlocks = 0x7FFFFFFFu;

// One thread converts one pixel (grid-stride loop for very large inputs).
//   rgba: num_pixels packed RGBA values, row-major, top row first.
//   gray: num_pixels output bytes in the same order.
__global__ void RgbaToGrayKernel(const uint32_t* __restrict__ rgba,
                                 uint8_t* __restrict__ gray,
                                 size_t num_pixels) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < num_pixels; i += stride) {
    gray[i] = RgbaToGray(rgba[i]);
  }
}

}  // namespace

struct GpuGrayscaler::Impl {
  ~Impl() {
    // Best-effort cleanup; errors cannot be reported from a destructor.
    if (device_rgba != nullptr) cudaFree(device_rgba);
    if (device_gray != nullptr) cudaFree(device_gray);
    if (event_start != nullptr) cudaEventDestroy(event_start);
    if (event_h2d != nullptr) cudaEventDestroy(event_h2d);
    if (event_kernel != nullptr) cudaEventDestroy(event_kernel);
    if (event_d2h != nullptr) cudaEventDestroy(event_d2h);
  }

  // Makes sure both device buffers can hold `num_pixels` pixels.
  bool EnsureCapacity(size_t num_pixels, std::string* error) {
    if (num_pixels <= capacity_pixels) return true;
    if (device_rgba != nullptr) cudaFree(device_rgba);
    if (device_gray != nullptr) cudaFree(device_gray);
    device_rgba = nullptr;
    device_gray = nullptr;
    capacity_pixels = 0;
    GRAYSCALE_CUDA_CHECK(
        cudaMalloc(reinterpret_cast<void**>(&device_rgba),
                   num_pixels * sizeof(uint32_t)),
        error);
    GRAYSCALE_CUDA_CHECK(
        cudaMalloc(reinterpret_cast<void**>(&device_gray),
                   num_pixels * sizeof(uint8_t)),
        error);
    capacity_pixels = num_pixels;
    return true;
  }

  GpuDeviceInfo info;
  int threads_per_block = 256;
  bool initialized = false;
  uint32_t* device_rgba = nullptr;
  uint8_t* device_gray = nullptr;
  size_t capacity_pixels = 0;
  cudaEvent_t event_start = nullptr;
  cudaEvent_t event_h2d = nullptr;
  cudaEvent_t event_kernel = nullptr;
  cudaEvent_t event_d2h = nullptr;
};

GpuGrayscaler::GpuGrayscaler() : impl_(new Impl) {}
GpuGrayscaler::~GpuGrayscaler() = default;

const GpuDeviceInfo& GpuGrayscaler::device_info() const { return impl_->info; }

bool GpuGrayscaler::Initialize(int device_index, int threads_per_block,
                               std::string* error) {
  int device_count = 0;
  const cudaError_t count_status = cudaGetDeviceCount(&device_count);
  if (count_status != cudaSuccess) {
    *error = FormatCudaError("cudaGetDeviceCount", count_status, __FILE__,
                             __LINE__) +
             ". Is an NVIDIA driver installed and a GPU visible?";
    return false;
  }
  if (device_count == 0) {
    *error = "no CUDA-capable GPU found";
    return false;
  }
  if (device_index < 0 || device_index >= device_count) {
    *error = "device index " + std::to_string(device_index) +
             " is out of range (found " + std::to_string(device_count) +
             " device(s))";
    return false;
  }

  GRAYSCALE_CUDA_CHECK(cudaSetDevice(device_index), error);
  cudaDeviceProp prop;
  GRAYSCALE_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_index), error);
  if (threads_per_block < 1 || threads_per_block > prop.maxThreadsPerBlock) {
    *error = "threads per block must be in [1, " +
             std::to_string(prop.maxThreadsPerBlock) + "] for " + prop.name;
    return false;
  }

  Impl& impl = *impl_;
  impl.info.name = prop.name;
  impl.info.device_index = device_index;
  impl.info.compute_major = prop.major;
  impl.info.compute_minor = prop.minor;
  impl.info.multiprocessor_count = prop.multiProcessorCount;
  impl.info.total_memory_bytes = prop.totalGlobalMem;
  GRAYSCALE_CUDA_CHECK(cudaRuntimeGetVersion(&impl.info.runtime_version),
                       error);
  GRAYSCALE_CUDA_CHECK(cudaDriverGetVersion(&impl.info.driver_version), error);
  impl.threads_per_block = threads_per_block;

  // Force context creation now so its one-time cost is not attributed to the
  // first image.
  GRAYSCALE_CUDA_CHECK(cudaFree(nullptr), error);
  GRAYSCALE_CUDA_CHECK(cudaEventCreate(&impl.event_start), error);
  GRAYSCALE_CUDA_CHECK(cudaEventCreate(&impl.event_h2d), error);
  GRAYSCALE_CUDA_CHECK(cudaEventCreate(&impl.event_kernel), error);
  GRAYSCALE_CUDA_CHECK(cudaEventCreate(&impl.event_d2h), error);
  impl.initialized = true;
  return true;
}

bool GpuGrayscaler::Convert(const uint32_t* rgba, size_t num_pixels,
                            uint8_t* gray, GpuTiming* timing,
                            std::string* error) {
  Impl& impl = *impl_;
  if (!impl.initialized) {
    *error = "GpuGrayscaler::Initialize() has not succeeded";
    return false;
  }
  if (num_pixels == 0) {
    *error = "image has no pixels";
    return false;
  }
  if (!impl.EnsureCapacity(num_pixels, error)) return false;

  const size_t threads = static_cast<size_t>(impl.threads_per_block);
  const size_t blocks =
      std::min((num_pixels + threads - 1) / threads, kMaxBlocks);

  GRAYSCALE_CUDA_CHECK(cudaEventRecord(impl.event_start), error);
  GRAYSCALE_CUDA_CHECK(cudaMemcpy(impl.device_rgba, rgba,
                                  num_pixels * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice),
                       error);
  GRAYSCALE_CUDA_CHECK(cudaEventRecord(impl.event_h2d), error);

  RgbaToGrayKernel<<<static_cast<unsigned int>(blocks),
                     static_cast<unsigned int>(threads)>>>(
      impl.device_rgba, impl.device_gray, num_pixels);
  GRAYSCALE_CUDA_CHECK(cudaGetLastError(), error);  // Launch errors.
  GRAYSCALE_CUDA_CHECK(cudaEventRecord(impl.event_kernel), error);

  GRAYSCALE_CUDA_CHECK(cudaMemcpy(gray, impl.device_gray,
                                  num_pixels * sizeof(uint8_t),
                                  cudaMemcpyDeviceToHost),
                       error);
  GRAYSCALE_CUDA_CHECK(cudaEventRecord(impl.event_d2h), error);
  // Execution errors from the kernel surface here.
  GRAYSCALE_CUDA_CHECK(cudaEventSynchronize(impl.event_d2h), error);

  float h2d = 0.0f;
  float kernel = 0.0f;
  float d2h = 0.0f;
  GRAYSCALE_CUDA_CHECK(
      cudaEventElapsedTime(&h2d, impl.event_start, impl.event_h2d), error);
  GRAYSCALE_CUDA_CHECK(
      cudaEventElapsedTime(&kernel, impl.event_h2d, impl.event_kernel),
      error);
  GRAYSCALE_CUDA_CHECK(
      cudaEventElapsedTime(&d2h, impl.event_kernel, impl.event_d2h), error);
  if (timing != nullptr) {
    timing->h2d_ms = h2d;
    timing->kernel_ms = kernel;
    timing->d2h_ms = d2h;
  }
  return true;
}

}  // namespace grayscale
