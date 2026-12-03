#include "cpu_reference.h"

#include <cmath>
#include <cstdlib>

namespace grayscale {

void RgbaToGrayCpu(const uint32_t* rgba, size_t num_pixels, uint8_t* gray) {
  for (size_t i = 0; i < num_pixels; ++i) {
    const uint32_t pixel = rgba[i];
    const double r = static_cast<double>(pixel & 0xFFu);
    const double g = static_cast<double>((pixel >> 8) & 0xFFu);
    const double b = static_cast<double>((pixel >> 16) & 0xFFu);
    const double y = std::floor(0.299 * r + 0.587 * g + 0.114 * b + 0.5);
    gray[i] = static_cast<uint8_t>(y > 255.0 ? 255.0 : y);
  }
}

GrayComparison CompareGray(const uint8_t* expected, const uint8_t* actual,
                           size_t num_pixels) {
  GrayComparison result;
  for (size_t i = 0; i < num_pixels; ++i) {
    const int diff = std::abs(static_cast<int>(expected[i]) -
                              static_cast<int>(actual[i]));
    if (diff == 0) continue;
    ++result.num_different;
    if (diff > kVerifyTolerance) ++result.num_out_of_tolerance;
    if (diff > result.max_abs_diff) result.max_abs_diff = diff;
  }
  return result;
}

}  // namespace grayscale
