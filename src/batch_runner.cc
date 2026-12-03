#include "batch_runner.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <memory>
#include <new>
#include <set>
#include <string>

#include "cpu_reference.h"
#include "file_utils.h"
#include "gpu_grayscaler.h"
#include "tiff_io.h"

namespace grayscale {
namespace fs = std::filesystem;
namespace {

using Clock = std::chrono::steady_clock;

double ElapsedMs(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

std::string FormatMs(double ms) {
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "%.3f ms", ms);
  return buffer;
}

std::string FormatFixed(double value, int digits) {
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "%.*f", digits, value);
  return buffer;
}

std::string FormatCudaVersion(int version) {
  if (version <= 0) return "unknown";
  return std::to_string(version / 1000) + "." +
         std::to_string((version % 1000) / 10);
}

// Result of processing one image, before it is folded into BatchStats.
struct ImageResult {
  uint32_t width = 0;
  uint32_t height = 0;
  GpuTiming gpu;
  double read_ms = 0.0;
  double write_ms = 0.0;
  double verify_ms = 0.0;
  GrayComparison comparison;
};

// Reads, converts (and optionally verifies and writes) a single image.
bool ProcessImage(const std::string& input_path,
                  const std::string& output_path, const Options& options,
                  GpuGrayscaler* gpu, ImageResult* result,
                  std::string* error) {
  RgbaImage image;
  Clock::time_point start = Clock::now();
  const bool read_ok = ReadTiffAsRgba(input_path, &image, error);
  result->read_ms = ElapsedMs(start);
  if (!read_ok) return false;
  result->width = image.width;
  result->height = image.height;

  const size_t num_pixels = image.NumPixels();
  std::unique_ptr<uint8_t[]> gray(new (std::nothrow) uint8_t[num_pixels]);
  if (!gray) {
    *error = "out of host memory for the gray image";
    return false;
  }
  if (!gpu->Convert(image.pixels.get(), num_pixels, gray.get(), &result->gpu,
                    error)) {
    return false;
  }

  if (options.verify) {
    start = Clock::now();
    std::unique_ptr<uint8_t[]> reference(
        new (std::nothrow) uint8_t[num_pixels]);
    if (!reference) {
      *error = "out of host memory for the verification buffer";
      return false;
    }
    RgbaToGrayCpu(image.pixels.get(), num_pixels, reference.get());
    result->comparison =
        CompareGray(reference.get(), gray.get(), num_pixels);
    result->verify_ms = ElapsedMs(start);
    if (result->comparison.num_out_of_tolerance > 0) {
      *error = "GPU output differs from CPU reference by up to " +
               std::to_string(result->comparison.max_abs_diff) +
               " gray levels in " +
               FormatWithCommas(result->comparison.num_out_of_tolerance) +
               " pixels";
      return false;
    }
  }

  if (options.write_output) {
    start = Clock::now();
    const bool write_ok = WriteGrayTiff(output_path, image.width,
                                        image.height, gray.get(), error);
    result->write_ms = ElapsedMs(start);
    if (!write_ok) return false;
  }
  return true;
}

void PrintSummary(const Options& options, const GpuDeviceInfo& device,
                  const BatchStats& stats, std::ostream& out) {
  const size_t failed = stats.images_discovered - stats.images_succeeded;
  out << "\n"
      << "================ Batch Grayscale Summary ================\n"
      << "GPU name:                      " << device.name << "\n"
      << "Compute capability:            " << device.compute_major << "."
      << device.compute_minor << " (" << device.multiprocessor_count
      << " SMs, " << device.total_memory_bytes / (1024 * 1024) << " MiB)\n"
      << "CUDA runtime / driver:         "
      << FormatCudaVersion(device.runtime_version) << " / "
      << FormatCudaVersion(device.driver_version) << "\n"
      << "Threads per block:             " << options.threads_per_block
      << "\n"
      << "Input directory:               " << options.input_dir << "\n"
      << "Output directory:              "
      << (options.write_output ? options.output_dir : "(not written)") << "\n"
      << "Non-TIFF files skipped:        " << stats.files_skipped << "\n"
      << "Images discovered:             " << stats.images_discovered << "\n"
      << "Images successfully processed: " << stats.images_succeeded << "\n"
      << "Images failed:                 " << failed << "\n"
      << "Total pixels processed:        "
      << FormatWithCommas(stats.total_pixels) << "\n";
  if (stats.images_succeeded > 0) {
    out << "Image size range (WxH):        " << stats.min_width << "x"
        << stats.min_height << " to " << stats.max_width << "x"
        << stats.max_height << "\n";
  }
  out << "RGBA data sent to GPU:         "
      << FormatFixed(static_cast<double>(stats.total_input_bytes) /
                         (1024.0 * 1024.0),
                     2)
      << " MiB\n"
      << "GPU processing time:           " << FormatMs(stats.gpu.TotalMs())
      << "  (host-to-device + kernel + device-to-host)\n"
      << "    host-to-device copy:       " << FormatMs(stats.gpu.h2d_ms)
      << "\n"
      << "    grayscale kernel:          " << FormatMs(stats.gpu.kernel_ms)
      << "\n"
      << "    device-to-host copy:       " << FormatMs(stats.gpu.d2h_ms)
      << "\n"
      << "Host TIFF read time:           " << FormatMs(stats.read_ms) << "\n"
      << "Host TIFF write time:          " << FormatMs(stats.write_ms)
      << "\n"
      << "CUDA initialization time:      " << FormatMs(stats.init_ms) << "\n";
  if (options.verify) {
    out << "CPU verification time:         " << FormatMs(stats.verify_ms)
        << " (not part of GPU time)\n";
  }
  out << "Total execution time:          " << FormatMs(stats.total_ms)
      << "  (wall clock, includes file I/O)\n";
  if (stats.gpu.kernel_ms > 0.0) {
    out << "Kernel throughput:             "
        << FormatFixed(static_cast<double>(stats.total_pixels) /
                           (stats.gpu.kernel_ms * 1e6),
                       3)
        << " Gpixel/s (kernel only)\n";
  }
  if (stats.total_ms > 0.0) {
    out << "End-to-end throughput:         "
        << FormatFixed(stats.images_succeeded / (stats.total_ms / 1000.0), 2)
        << " images/s, "
        << FormatFixed(static_cast<double>(stats.total_pixels) /
                           (stats.total_ms * 1e3),
                       2)
        << " Mpixel/s\n";
  }
  if (options.verify) {
    out << "Verification vs CPU reference: " << stats.images_verified
        << " image(s) within +/-" << kVerifyTolerance << " gray level, "
        << stats.images_verify_failed << " outside; max difference "
        << stats.max_abs_diff << ", differing pixels "
        << FormatWithCommas(stats.pixels_different) << "\n";
  }
  if (!stats.failures.empty()) {
    out << "\nFailed images:\n";
    for (const FailedImage& failure : stats.failures) {
      out << "  " << failure.path << ": " << failure.reason << "\n";
    }
  }
  out << "=========================================================\n"
      << (failed == 0 ? "RESULT: SUCCESS" : "RESULT: COMPLETED WITH FAILURES")
      << "\n";
}

}  // namespace

int RunBatch(const Options& options, std::ostream& out, std::ostream& err,
             BatchStats* stats) {
  const Clock::time_point run_start = Clock::now();
  std::string error;

  TiffListing listing;
  if (!ListTiffFiles(options.input_dir, &listing, &error)) {
    err << "ERROR: " << error << "\n";
    return 1;
  }
  stats->files_skipped = listing.skipped_files;
  if (options.max_images > 0 &&
      listing.tiff_files.size() > static_cast<size_t>(options.max_images)) {
    listing.tiff_files.resize(static_cast<size_t>(options.max_images));
  }
  stats->images_discovered = listing.tiff_files.size();
  if (listing.tiff_files.empty()) {
    err << "ERROR: no .tif/.tiff images found in " << options.input_dir
        << "\n";
    return 1;
  }

  if (options.write_output) {
    if (SameDirectory(options.input_dir, options.output_dir)) {
      err << "ERROR: input and output directories must differ\n";
      return 1;
    }
    if (!EnsureDirectory(options.output_dir, &error)) {
      err << "ERROR: " << error << "\n";
      return 1;
    }
  }

  GpuGrayscaler gpu;
  Clock::time_point start = Clock::now();
  if (!gpu.Initialize(options.device, options.threads_per_block, &error)) {
    err << "ERROR: GPU initialization failed: " << error << "\n";
    return 1;
  }
  stats->init_ms = ElapsedMs(start);
  const GpuDeviceInfo& device = gpu.device_info();
  out << "Using GPU " << device.device_index << ": " << device.name
      << " (compute capability " << device.compute_major << "."
      << device.compute_minor << ")\n"
      << "Found " << stats->images_discovered << " TIFF image(s) in "
      << options.input_dir << "\n";

  std::set<std::string> used_output_names;
  const size_t total = listing.tiff_files.size();
  for (size_t index = 0; index < total; ++index) {
    const std::string& input_path = listing.tiff_files[index];
    const fs::path input(input_path);
    const std::string name = input.filename().string();
    const std::string output_name = input.stem().string() + "_gray.tiff";
    const std::string output_path =
        (fs::path(options.output_dir) / output_name).string();

    char prefix[48];
    std::snprintf(prefix, sizeof(prefix), "[%*zu/%zu] ",
                  static_cast<int>(std::to_string(total).size()), index + 1,
                  total);

    ImageResult result;
    bool ok = true;
    if (!used_output_names.insert(output_name).second) {
      error = "output name '" + output_name +
              "' collides with another input in this run";
      ok = false;
    } else {
      ok = ProcessImage(input_path, output_path, options, &gpu, &result,
                        &error);
    }

    // Host-side time is spent whether or not the image succeeded.
    stats->read_ms += result.read_ms;
    stats->write_ms += result.write_ms;
    stats->verify_ms += result.verify_ms;

    if (!ok) {
      stats->failures.push_back({input_path, error});
      if (result.comparison.num_out_of_tolerance > 0) {
        ++stats->images_verify_failed;
        if (result.comparison.max_abs_diff > stats->max_abs_diff) {
          stats->max_abs_diff = result.comparison.max_abs_diff;
        }
      }
      out << prefix << "FAIL " << name << ": " << error << std::endl;
      continue;
    }

    const uint64_t pixels =
        static_cast<uint64_t>(result.width) * result.height;
    if (stats->images_succeeded == 0) {
      stats->min_width = stats->max_width = result.width;
      stats->min_height = stats->max_height = result.height;
    } else {
      stats->min_width = std::min(stats->min_width, result.width);
      stats->min_height = std::min(stats->min_height, result.height);
      stats->max_width = std::max(stats->max_width, result.width);
      stats->max_height = std::max(stats->max_height, result.height);
    }
    ++stats->images_succeeded;
    stats->total_pixels += pixels;
    stats->total_input_bytes += pixels * sizeof(uint32_t);
    stats->gpu.h2d_ms += result.gpu.h2d_ms;
    stats->gpu.kernel_ms += result.gpu.kernel_ms;
    stats->gpu.d2h_ms += result.gpu.d2h_ms;
    if (options.verify) {
      ++stats->images_verified;
      stats->pixels_different += result.comparison.num_different;
      if (result.comparison.max_abs_diff > stats->max_abs_diff) {
        stats->max_abs_diff = result.comparison.max_abs_diff;
      }
    }

    if (!options.quiet) {
      out << prefix << "OK   " << name << "  " << result.width << "x"
          << result.height << "  " << FormatWithCommas(pixels) << " px  GPU "
          << FormatMs(result.gpu.TotalMs()) << " (kernel "
          << FormatMs(result.gpu.kernel_ms) << ")";
      if (options.verify) {
        out << "  verify: max diff " << result.comparison.max_abs_diff;
      }
      out << std::endl;
    }
  }

  stats->total_ms = ElapsedMs(run_start);
  PrintSummary(options, device, *stats, out);
  return stats->failures.empty() ? 0 : 2;
}

}  // namespace grayscale
