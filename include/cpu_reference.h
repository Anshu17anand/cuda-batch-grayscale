// Independent CPU reference implementation, used only to verify GPU output.

#ifndef INCLUDE_CPU_REFERENCE_H_
#define INCLUDE_CPU_REFERENCE_H_

#include <cstddef>
#include <cstdint>

namespace grayscale {

// Largest per-pixel difference (in gray levels) accepted by the verifier.
// The GPU kernel works in single precision while the reference uses double
// precision, so values that fall almost exactly on a rounding boundary may
// differ by one level.
constexpr int kVerifyTolerance = 1;

// Converts `num_pixels` packed RGBA pixels to gray using double precision:
// round(0.299 R + 0.587 G + 0.114 B).
void RgbaToGrayCpu(const uint32_t* rgba, size_t num_pixels, uint8_t* gray);

struct GrayComparison {
  int max_abs_diff = 0;
  size_t num_different = 0;        // Pixels with any difference.
  size_t num_out_of_tolerance = 0;  // Pixels differing by > kVerifyTolerance.
};

// Compares two gray buffers of `num_pixels` elements.
GrayComparison CompareGray(const uint8_t* expected, const uint8_t* actual,
                           size_t num_pixels);

}  // namespace grayscale

#endif  // INCLUDE_CPU_REFERENCE_H_
