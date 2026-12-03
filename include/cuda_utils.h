// CUDA error-checking helpers. Include only from .cu files.

#ifndef INCLUDE_CUDA_UTILS_H_
#define INCLUDE_CUDA_UTILS_H_

#include <cuda_runtime.h>

#include <string>

namespace grayscale {

// Builds a message such as "cudaMalloc(&d, n) failed at file.cu:42: out of
// memory (cudaErrorMemoryAllocation)".
inline std::string FormatCudaError(const char* expression, cudaError_t status,
                                   const char* file, int line) {
  std::string message = expression;
  message += " failed at ";
  message += file;
  message += ":" + std::to_string(line) + ": ";
  message += cudaGetErrorString(status);
  message += " (";
  message += cudaGetErrorName(status);
  message += ")";
  return message;
}

}  // namespace grayscale

// Evaluates a CUDA runtime call. On failure stores a description in
// `*error_out` and returns false from the enclosing function.
#define GRAYSCALE_CUDA_CHECK(call, error_out)                              \
  do {                                                                     \
    const cudaError_t grayscale_status = (call);                           \
    if (grayscale_status != cudaSuccess) {                                 \
      *(error_out) = ::grayscale::FormatCudaError(#call, grayscale_status, \
                                                  __FILE__, __LINE__);     \
      return false;                                                        \
    }                                                                      \
  } while (0)

#endif  // INCLUDE_CUDA_UTILS_H_
