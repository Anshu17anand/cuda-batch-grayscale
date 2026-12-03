// Shared definition of the RGB -> grayscale formula.
//
// The same inline function is compiled for the host (used by tests) and for
// the device (used by the CUDA kernel), so both sides use identical weights.

#ifndef INCLUDE_GRAYSCALE_COMMON_H_
#define INCLUDE_GRAYSCALE_COMMON_H_

#include <cstdint>

#ifdef __CUDACC__
#define GRAYSCALE_HOST_DEVICE __host__ __device__
#else
#define GRAYSCALE_HOST_DEVICE
#endif

namespace grayscale {

// ITU-R BT.601 luma weights: Y = 0.299 R + 0.587 G + 0.114 B.
constexpr float kRedWeight = 0.299f;
constexpr float kGreenWeight = 0.587f;
constexpr float kBlueWeight = 0.114f;

// Pixels use libtiff's packed raster layout (TIFFGetR/G/B/A): the red channel
// is in bits 0-7, green in 8-15, blue in 16-23 and alpha in 24-31. Alpha is
// ignored.
GRAYSCALE_HOST_DEVICE inline uint8_t RgbaToGray(uint32_t pixel) {
  const float r = static_cast<float>(pixel & 0xFFu);
  const float g = static_cast<float>((pixel >> 8) & 0xFFu);
  const float b = static_cast<float>((pixel >> 16) & 0xFFu);
  // Adding 0.5 rounds to the nearest integer. The weights sum to 1, so the
  // result cannot exceed 255 by more than float rounding error; clamp anyway.
  const float y = kRedWeight * r + kGreenWeight * g + kBlueWeight * b + 0.5f;
  return static_cast<uint8_t>(y > 255.0f ? 255.0f : y);
}

}  // namespace grayscale

#endif  // INCLUDE_GRAYSCALE_COMMON_H_
