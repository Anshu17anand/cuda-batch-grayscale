// TIFF reading and writing built on libtiff.

#ifndef INCLUDE_TIFF_IO_H_
#define INCLUDE_TIFF_IO_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace grayscale {

// A decoded image in libtiff's packed RGBA layout (see grayscale_common.h),
// stored row-major with the top row first.
struct RgbaImage {
  uint32_t width = 0;
  uint32_t height = 0;
  std::unique_ptr<uint32_t[]> pixels;
  size_t NumPixels() const { return static_cast<size_t>(width) * height; }
};

// Makes libtiff report problems through the `error` strings returned below
// instead of printing to stderr. Call once at program start.
void InitTiffErrorHandling();

// Reads the first page of `path` and converts any supported color model
// (RGB, palette, gray, ...) to RGBA. Returns false and sets `*error` on
// failure.
bool ReadTiffAsRgba(const std::string& path, RgbaImage* image,
                    std::string* error);

// Writes `gray` (width * height bytes, row-major) as an uncompressed 8-bit
// grayscale TIFF. On failure the partial file is removed.
bool WriteGrayTiff(const std::string& path, uint32_t width, uint32_t height,
                   const uint8_t* gray, std::string* error);

}  // namespace grayscale

#endif  // INCLUDE_TIFF_IO_H_
