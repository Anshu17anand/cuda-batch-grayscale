#include "file_utils.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

namespace grayscale {
namespace fs = std::filesystem;

bool ListTiffFiles(const std::string& directory, TiffListing* listing,
                   std::string* error) {
  std::error_code ec;
  if (!fs::exists(directory, ec)) {
    *error = "input directory does not exist: " + directory;
    return false;
  }
  if (!fs::is_directory(directory, ec)) {
    *error = "input path is not a directory: " + directory;
    return false;
  }

  listing->tiff_files.clear();
  listing->skipped_files = 0;
  fs::directory_iterator it(directory, ec);
  if (ec) {
    *error = "cannot read directory " + directory + ": " + ec.message();
    return false;
  }
  for (const fs::directory_entry& entry : it) {
    std::error_code entry_ec;
    if (!entry.is_regular_file(entry_ec)) continue;
    std::string ext = entry.path().extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
      return static_cast<char>(std::tolower(c));
    });
    if (ext == ".tif" || ext == ".tiff") {
      listing->tiff_files.push_back(entry.path().string());
    } else {
      ++listing->skipped_files;
    }
  }
  std::sort(listing->tiff_files.begin(), listing->tiff_files.end());
  return true;
}

bool EnsureDirectory(const std::string& directory, std::string* error) {
  std::error_code ec;
  fs::create_directories(directory, ec);
  if (ec || !fs::is_directory(directory, ec)) {
    *error = "cannot create output directory " + directory +
             (ec ? ": " + ec.message() : std::string());
    return false;
  }
  return true;
}

bool SameDirectory(const std::string& a, const std::string& b) {
  std::error_code ec;
  return fs::exists(a, ec) && fs::exists(b, ec) && fs::equivalent(a, b, ec);
}

std::string FormatWithCommas(uint64_t value) {
  std::string digits = std::to_string(value);
  std::string result;
  const size_t length = digits.size();
  for (size_t i = 0; i < length; ++i) {
    if (i > 0 && (length - i) % 3 == 0) result += ',';
    result += digits[i];
  }
  return result;
}

}  // namespace grayscale
