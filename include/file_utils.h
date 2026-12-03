// Filesystem helpers for batch processing.

#ifndef INCLUDE_FILE_UTILS_H_
#define INCLUDE_FILE_UTILS_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace grayscale {

struct TiffListing {
  std::vector<std::string> tiff_files;  // Sorted paths ending in .tif/.tiff.
  size_t skipped_files = 0;             // Regular files with other extensions.
};

// Lists the regular files directly inside `directory` (not recursive). The
// extension match is case-insensitive. Returns false and sets `*error` if the
// directory does not exist, is not a directory, or cannot be read.
bool ListTiffFiles(const std::string& directory, TiffListing* listing,
                   std::string* error);

// Creates `directory` (and parents) if needed.
bool EnsureDirectory(const std::string& directory, std::string* error);

// True if both paths exist and refer to the same directory.
bool SameDirectory(const std::string& a, const std::string& b);

// Formats an integer with thousands separators, e.g. 1234567 -> "1,234,567".
std::string FormatWithCommas(uint64_t value);

}  // namespace grayscale

#endif  // INCLUDE_FILE_UTILS_H_
