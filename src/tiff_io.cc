#include "tiff_io.h"

#include <tiffio.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <system_error>
#include <utility>

namespace grayscale {
namespace {

// Last error message reported by libtiff on this thread.
std::string& LastLibtiffError() {
  static thread_local std::string message;
  return message;
}

void LibtiffErrorHandler(const char* module, const char* format,
                         va_list args) {
  char buffer[512];
  std::vsnprintf(buffer, sizeof(buffer), format, args);
  std::string& message = LastLibtiffError();
  message = module != nullptr ? std::string(module) + ": " : std::string();
  message += buffer;
}

void LibtiffWarningHandler(const char* /*module*/, const char* /*format*/,
                           va_list /*args*/) {}

// Appends libtiff's last error (if any) to `base`.
std::string WithLibtiffDetail(const std::string& base) {
  const std::string& detail = LastLibtiffError();
  return detail.empty() ? base : base + " (" + detail + ")";
}

struct TiffCloser {
  void operator()(TIFF* tif) const {
    if (tif != nullptr) TIFFClose(tif);
  }
};
using TiffHandle = std::unique_ptr<TIFF, TiffCloser>;

}  // namespace

void InitTiffErrorHandling() {
  TIFFSetErrorHandler(LibtiffErrorHandler);
  TIFFSetWarningHandler(LibtiffWarningHandler);
}

bool ReadTiffAsRgba(const std::string& path, RgbaImage* image,
                    std::string* error) {
  LastLibtiffError().clear();
  TiffHandle tif(TIFFOpen(path.c_str(), "r"));
  if (!tif) {
    *error = WithLibtiffDetail("cannot open as a TIFF file");
    return false;
  }

  uint32_t width = 0;
  uint32_t height = 0;
  if (!TIFFGetField(tif.get(), TIFFTAG_IMAGEWIDTH, &width) ||
      !TIFFGetField(tif.get(), TIFFTAG_IMAGELENGTH, &height)) {
    *error = "TIFF has no width/height tags";
    return false;
  }
  if (width == 0 || height == 0) {
    *error = "TIFF has zero width or height";
    return false;
  }
  const uint64_t num_pixels = static_cast<uint64_t>(width) * height;
  if (num_pixels > std::numeric_limits<size_t>::max() / sizeof(uint32_t) ||
      num_pixels > std::numeric_limits<int32_t>::max()) {
    *error = "image is too large (" + std::to_string(width) + "x" +
             std::to_string(height) + ")";
    return false;
  }

  std::unique_ptr<uint32_t[]> pixels(
      new (std::nothrow) uint32_t[static_cast<size_t>(num_pixels)]);
  if (!pixels) {
    *error = "out of host memory for " + std::to_string(width) + "x" +
             std::to_string(height) + " image";
    return false;
  }
  // ORIENTATION_TOPLEFT makes row 0 the top row regardless of the file's
  // own orientation tag.
  if (!TIFFReadRGBAImageOriented(tif.get(), width, height, pixels.get(),
                                 ORIENTATION_TOPLEFT, /*stop_on_error=*/0)) {
    *error = WithLibtiffDetail("unsupported or corrupt TIFF image data");
    return false;
  }

  image->width = width;
  image->height = height;
  image->pixels = std::move(pixels);
  return true;
}

bool WriteGrayTiff(const std::string& path, uint32_t width, uint32_t height,
                   const uint8_t* gray, std::string* error) {
  LastLibtiffError().clear();
  bool ok = false;
  {
    TiffHandle tif(TIFFOpen(path.c_str(), "w"));
    if (!tif) {
      *error = WithLibtiffDetail("cannot create output file");
      return false;
    }
    TIFFSetField(tif.get(), TIFFTAG_IMAGEWIDTH, width);
    TIFFSetField(tif.get(), TIFFTAG_IMAGELENGTH, height);
    TIFFSetField(tif.get(), TIFFTAG_SAMPLESPERPIXEL, 1);
    TIFFSetField(tif.get(), TIFFTAG_BITSPERSAMPLE, 8);
    TIFFSetField(tif.get(), TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
    TIFFSetField(tif.get(), TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    TIFFSetField(tif.get(), TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(tif.get(), TIFFTAG_COMPRESSION, COMPRESSION_NONE);
    TIFFSetField(tif.get(), TIFFTAG_ROWSPERSTRIP,
                 TIFFDefaultStripSize(tif.get(), 0));

    ok = true;
    for (uint32_t row = 0; row < height && ok; ++row) {
      // TIFFWriteScanline takes a non-const buffer but does not modify it.
      void* scanline = const_cast<uint8_t*>(gray) +
                       static_cast<size_t>(row) * width;
      if (TIFFWriteScanline(tif.get(), scanline, row, 0) < 0) {
        *error = WithLibtiffDetail("failed writing row " +
                                   std::to_string(row));
        ok = false;
      }
    }
  }  // The handle is closed here, flushing the file.

  if (!ok) {
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
  }
  return ok;
}

}  // namespace grayscale
