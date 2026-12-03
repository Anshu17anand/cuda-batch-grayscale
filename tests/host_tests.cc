// Tests that need neither a GPU nor CUDA: the grayscale formula, the CPU
// reference, TIFF reading/writing and memory layout, file listing and
// command-line parsing.

#include <tiffio.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "cli_options.h"
#include "cpu_reference.h"
#include "file_utils.h"
#include "grayscale_common.h"
#include "test_util.h"
#include "tiff_io.h"

namespace fs = std::filesystem;
using grayscale::CompareGray;
using grayscale::Options;
using grayscale::ParseOptions;
using grayscale::RgbaImage;
using grayscale::RgbaToGray;
using grayscale::RgbaToGrayCpu;

namespace {

// Packs channels into libtiff's raster layout (R in the low byte).
uint32_t Pack(uint32_t r, uint32_t g, uint32_t b, uint32_t a = 255) {
  return r | (g << 8) | (b << 16) | (a << 24);
}

void TestKnownValues() {
  std::printf("TestKnownValues\n");
  uint8_t gray[8];
  const uint32_t pixels[8] = {
      Pack(0, 0, 0),        Pack(255, 255, 255), Pack(255, 0, 0),
      Pack(0, 255, 0),      Pack(0, 0, 255),     Pack(100, 100, 100),
      Pack(255, 255, 255, 0) /* alpha must be ignored */,
      Pack(10, 20, 30, 77)};
  RgbaToGrayCpu(pixels, 8, gray);
  TEST_CHECK_EQ(0, gray[0]);
  TEST_CHECK_EQ(255, gray[1]);
  TEST_CHECK_EQ(76, gray[2]);   // 0.299 * 255 = 76.245
  TEST_CHECK_EQ(150, gray[3]);  // 0.587 * 255 = 149.685
  TEST_CHECK_EQ(29, gray[4]);   // 0.114 * 255 = 29.07
  TEST_CHECK_EQ(100, gray[5]);  // Neutral gray is preserved.
  TEST_CHECK_EQ(255, gray[6]);
  TEST_CHECK_EQ(18, gray[7]);   // 2.99 + 11.74 + 3.42 = 18.15
}

void TestFloatFormulaMatchesReferenceForAllColors() {
  std::printf("TestFloatFormulaMatchesReferenceForAllColors\n");
  // Exhaustively compares the float formula used by the kernel with the
  // double-precision reference for all 2^24 RGB values.
  const size_t kChunk = 1 << 20;
  std::vector<uint32_t> rgba(kChunk);
  std::vector<uint8_t> expected(kChunk);
  int max_diff = 0;
  size_t different = 0;
  for (uint32_t base = 0; base < (1u << 24); base += kChunk) {
    for (uint32_t i = 0; i < kChunk; ++i) rgba[i] = base + i;  // A = 0.
    RgbaToGrayCpu(rgba.data(), kChunk, expected.data());
    for (uint32_t i = 0; i < kChunk; ++i) {
      const int diff = std::abs(static_cast<int>(RgbaToGray(rgba[i])) -
                                static_cast<int>(expected[i]));
      if (diff != 0) ++different;
      if (diff > max_diff) max_diff = diff;
    }
  }
  std::printf("  host float vs double: max diff %d, %zu of 16777216 differ\n",
              max_diff, different);
  TEST_CHECK(max_diff <= grayscale::kVerifyTolerance);
}

void TestCompareGray() {
  std::printf("TestCompareGray\n");
  const uint8_t a[4] = {1, 2, 3, 4};
  const uint8_t b[4] = {1, 3, 3, 9};
  const grayscale::GrayComparison c = CompareGray(a, b, 4);
  TEST_CHECK_EQ(5, c.max_abs_diff);
  TEST_CHECK_EQ(2, c.num_different);
  TEST_CHECK_EQ(1, c.num_out_of_tolerance);
}

// Writes a small RGB TIFF with libtiff directly (independent of tiff_io.cc).
bool WriteRgbTiff(const std::string& path, uint32_t w, uint32_t h,
                  const std::vector<uint8_t>& rgb) {
  TIFF* tif = TIFFOpen(path.c_str(), "w");
  if (tif == nullptr) return false;
  TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, w);
  TIFFSetField(tif, TIFFTAG_IMAGELENGTH, h);
  TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 3);
  TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 8);
  TIFFSetField(tif, TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
  TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_RGB);
  TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
  TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, 1);
  for (uint32_t row = 0; row < h; ++row) {
    TIFFWriteScanline(tif, const_cast<uint8_t*>(rgb.data()) + row * w * 3, row,
                      0);
  }
  TIFFClose(tif);
  return true;
}

void TestTiffRoundTripAndLayout(const fs::path& dir) {
  std::printf("TestTiffRoundTripAndLayout\n");
  // 3 x 2 image, every pixel distinct, so a transposed/flipped layout would
  // be detected. Pixel (x, y) = R:10*x+y, G:50+x, B:100+y.
  const uint32_t w = 3;
  const uint32_t h = 2;
  std::vector<uint8_t> rgb;
  for (uint32_t y = 0; y < h; ++y) {
    for (uint32_t x = 0; x < w; ++x) {
      rgb.push_back(static_cast<uint8_t>(10 * x + y));
      rgb.push_back(static_cast<uint8_t>(50 + x));
      rgb.push_back(static_cast<uint8_t>(100 + y));
    }
  }
  const std::string in_path = (dir / "layout.tif").string();
  TEST_CHECK(WriteRgbTiff(in_path, w, h, rgb));

  RgbaImage image;
  std::string error;
  TEST_CHECK(grayscale::ReadTiffAsRgba(in_path, &image, &error));
  TEST_CHECK_EQ(w, image.width);
  TEST_CHECK_EQ(h, image.height);
  for (uint32_t y = 0; y < h; ++y) {
    for (uint32_t x = 0; x < w; ++x) {
      const uint32_t expected =
          Pack(10 * x + y, 50 + x, 100 + y);  // Opaque alpha.
      TEST_CHECK_EQ(expected, image.pixels[y * w + x]);
    }
  }

  // Convert and write, then read the gray TIFF back.
  std::vector<uint8_t> gray(image.NumPixels());
  RgbaToGrayCpu(image.pixels.get(), image.NumPixels(), gray.data());
  const std::string out_path = (dir / "layout_gray.tiff").string();
  TEST_CHECK(grayscale::WriteGrayTiff(out_path, w, h, gray.data(), &error));
  RgbaImage back;
  TEST_CHECK(grayscale::ReadTiffAsRgba(out_path, &back, &error));
  TEST_CHECK_EQ(w, back.width);
  TEST_CHECK_EQ(h, back.height);
  for (size_t i = 0; i < gray.size(); ++i) {
    TEST_CHECK_EQ(Pack(gray[i], gray[i], gray[i]), back.pixels[i]);
  }
  uint16_t samples = 0;
  uint16_t bits = 0;
  TIFF* tif = TIFFOpen(out_path.c_str(), "r");
  TEST_CHECK(tif != nullptr);
  if (tif != nullptr) {
    TIFFGetField(tif, TIFFTAG_SAMPLESPERPIXEL, &samples);
    TIFFGetField(tif, TIFFTAG_BITSPERSAMPLE, &bits);
    TIFFClose(tif);
  }
  TEST_CHECK_EQ(1, samples);
  TEST_CHECK_EQ(8, bits);
}

void TestTiffErrors(const fs::path& dir) {
  std::printf("TestTiffErrors\n");
  RgbaImage image;
  std::string error;
  TEST_CHECK(!grayscale::ReadTiffAsRgba((dir / "missing.tif").string(),
                                        &image, &error));
  TEST_CHECK(!error.empty());

  const std::string bad = (dir / "bad.tif").string();
  std::ofstream(bad) << "this is not a TIFF file";
  error.clear();
  TEST_CHECK(!grayscale::ReadTiffAsRgba(bad, &image, &error));
  TEST_CHECK(!error.empty());

  error.clear();
  const uint8_t pixel = 0;
  TEST_CHECK(!grayscale::WriteGrayTiff(
      (dir / "no_such_dir" / "x.tiff").string(), 1, 1, &pixel, &error));
  TEST_CHECK(!error.empty());
}

void TestListTiffFiles(const fs::path& dir) {
  std::printf("TestListTiffFiles\n");
  const fs::path list_dir = dir / "list";
  fs::create_directories(list_dir);
  for (const char* name : {"b.tif", "a.TIFF", "c.txt", "d.png", "e.Tif"}) {
    std::ofstream(list_dir / name) << "x";
  }
  fs::create_directories(list_dir / "sub.tif");  // Directories are ignored.

  grayscale::TiffListing listing;
  std::string error;
  TEST_CHECK(grayscale::ListTiffFiles(list_dir.string(), &listing, &error));
  TEST_CHECK_EQ(3, listing.tiff_files.size());
  TEST_CHECK_EQ(2, listing.skipped_files);
  TEST_CHECK(fs::path(listing.tiff_files[0]).filename() == "a.TIFF");
  TEST_CHECK(fs::path(listing.tiff_files[2]).filename() == "e.Tif");

  TEST_CHECK(!grayscale::ListTiffFiles((dir / "nope").string(), &listing,
                                       &error));
  TEST_CHECK(!error.empty());
  TEST_CHECK(!grayscale::ListTiffFiles((list_dir / "c.txt").string(), &listing,
                                       &error));
  TEST_CHECK(grayscale::SameDirectory(list_dir.string(),
                                      (list_dir / ".." / "list").string()));
  TEST_CHECK(!grayscale::SameDirectory(list_dir.string(), dir.string()));
}

void TestFormatWithCommas() {
  std::printf("TestFormatWithCommas\n");
  TEST_CHECK(grayscale::FormatWithCommas(0) == "0");
  TEST_CHECK(grayscale::FormatWithCommas(999) == "999");
  TEST_CHECK(grayscale::FormatWithCommas(1000) == "1,000");
  TEST_CHECK(grayscale::FormatWithCommas(1234567) == "1,234,567");
}

bool Parse(const std::vector<std::string>& args, Options* options,
           std::string* error) {
  *options = Options();
  error->clear();
  return ParseOptions(args, options, error);
}

void TestParseOptions() {
  std::printf("TestParseOptions\n");
  Options o;
  std::string e;
  TEST_CHECK(Parse({"--input", "in", "--output", "out"}, &o, &e));
  TEST_CHECK(o.input_dir == "in" && o.output_dir == "out");
  TEST_CHECK_EQ(256, o.threads_per_block);
  TEST_CHECK(o.write_output && !o.verify && !o.quiet);

  TEST_CHECK(Parse({"-i", "in", "-o", "out", "-t", "128", "-d", "1",
                    "--verify", "-q", "--max-images=7"}, &o, &e));
  TEST_CHECK_EQ(128, o.threads_per_block);
  TEST_CHECK_EQ(1, o.device);
  TEST_CHECK_EQ(7, o.max_images);
  TEST_CHECK(o.verify && o.quiet);

  // Legacy positional form from the original project.
  TEST_CHECK(Parse({"in", "out", "-t", "512"}, &o, &e));
  TEST_CHECK(o.input_dir == "in" && o.output_dir == "out");
  TEST_CHECK_EQ(512, o.threads_per_block);

  TEST_CHECK(Parse({"--input=in", "--no-write"}, &o, &e));
  TEST_CHECK(!o.write_output);

  TEST_CHECK(Parse({"--help"}, &o, &e) && o.show_help);

  // Invalid input must be rejected with a message.
  const std::vector<std::vector<std::string>> bad_cases = {
      {},                                         // Nothing.
      {"-i", "in"},                               // Missing output.
      {"-i", "in", "-o", "out", "-t", "0"},       // Too few threads.
      {"-i", "in", "-o", "out", "-t", "2048"},    // Too many threads.
      {"-i", "in", "-o", "out", "-t", "abc"},     // Not a number.
      {"-i", "in", "-o", "out", "-t", "12x"},     // Trailing junk.
      {"-i", "in", "-o", "out", "-t"},            // Missing value.
      {"-i", "in", "-o", "out", "--bogus"},       // Unknown option.
      {"-i", "in", "-o", "out", "--max-images", "0"},
      {"a", "b", "c"},                            // Too many positionals.
      {"-i", "in", "a", "b"},                     // Mixed forms.
  };
  for (const auto& args : bad_cases) {
    TEST_CHECK(!Parse(args, &o, &e));
    TEST_CHECK(!e.empty());
  }
}

}  // namespace

int main() {
  grayscale::InitTiffErrorHandling();
  const fs::path dir = fs::temp_directory_path() / "grayscale_host_tests";
  fs::remove_all(dir);
  fs::create_directories(dir);

  TestKnownValues();
  TestCompareGray();
  TestFormatWithCommas();
  TestParseOptions();
  TestTiffRoundTripAndLayout(dir);
  TestTiffErrors(dir);
  TestListTiffFiles(dir);
  TestFloatFormulaMatchesReferenceForAllColors();

  fs::remove_all(dir);
  TEST_REPORT_AND_RETURN();
}
