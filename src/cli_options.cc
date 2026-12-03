#include "cli_options.h"

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace grayscale {
namespace {

// Parses a base-10 integer in [min_value, max_value]. No exceptions.
bool ParseInt(const std::string& text, int64_t min_value,
              int64_t max_value, int64_t* value) {
  if (text.empty()) return false;
  errno = 0;
  char* end = nullptr;
  const int64_t parsed = std::strtoll(text.c_str(), &end, 10);
  if (errno != 0 || end == text.c_str() || *end != '\0') return false;
  if (parsed < min_value || parsed > max_value) return false;
  *value = parsed;
  return true;
}

}  // namespace

std::string UsageText(const std::string& program) {
  return "Usage:\n"
         "  " + program + " --input DIR --output DIR [options]\n"
         "  " + program + " DIR_IN DIR_OUT [-t N]      (legacy form)\n"
         "\n"
         "Converts every .tif/.tiff image in the input directory to an 8-bit\n"
         "grayscale TIFF on the GPU. Output files are named "
         "<name>_gray.tiff.\n"
         "\n"
         "Options:\n"
         "  -i, --input DIR       Directory containing input TIFF images.\n"
         "  -o, --output DIR      Directory for results (created if missing).\n"
         "  -t, --threads N       CUDA threads per block, 1-1024 "
         "(default 256).\n"
         "  -d, --device N        CUDA device index (default 0).\n"
         "      --max-images N    Process at most N images (default: all).\n"
         "      --verify          Check every GPU result against a CPU "
         "reference.\n"
         "      --no-write        Do not write output files.\n"
         "  -q, --quiet           Print only the final summary.\n"
         "  -h, --help            Show this help and exit.\n"
         "\n"
         "Exit status: 0 = all images converted, 1 = invalid usage or fatal\n"
         "error, 2 = at least one image failed.\n";
}

bool ParseOptions(const std::vector<std::string>& args, Options* options,
                  std::string* error) {
  std::vector<std::string> positional;
  for (size_t i = 0; i < args.size(); ++i) {
    std::string arg = args[i];
    std::string inline_value;
    bool has_inline_value = false;
    if (arg.rfind("--", 0) == 0) {
      const size_t eq = arg.find('=');
      if (eq != std::string::npos) {
        inline_value = arg.substr(eq + 1);
        arg = arg.substr(0, eq);
        has_inline_value = true;
      }
    }

    // Fetches the value of an option that requires one.
    auto take_value = [&](std::string* out) -> bool {
      if (has_inline_value) {
        *out = inline_value;
        return true;
      }
      if (i + 1 >= args.size()) {
        *error = "option " + arg + " requires a value";
        return false;
      }
      *out = args[++i];
      return true;
    };

    std::string value;
    int64_t number = 0;
    if (arg == "-h" || arg == "--help") {
      options->show_help = true;
    } else if (arg == "-i" || arg == "--input") {
      if (!take_value(&options->input_dir)) return false;
    } else if (arg == "-o" || arg == "--output") {
      if (!take_value(&options->output_dir)) return false;
    } else if (arg == "-t" || arg == "--threads") {
      if (!take_value(&value)) return false;
      if (!ParseInt(value, 1, 1024, &number)) {
        *error = "invalid thread count '" + value + "' (expected 1-1024)";
        return false;
      }
      options->threads_per_block = static_cast<int>(number);
    } else if (arg == "-d" || arg == "--device") {
      if (!take_value(&value)) return false;
      if (!ParseInt(value, 0, 1024, &number)) {
        *error = "invalid device index '" + value + "'";
        return false;
      }
      options->device = static_cast<int>(number);
    } else if (arg == "--max-images") {
      if (!take_value(&value)) return false;
      if (!ParseInt(value, 1, 1000000000, &number)) {
        *error = "invalid image count '" + value + "' (expected >= 1)";
        return false;
      }
      options->max_images = static_cast<int>(number);
    } else if (arg == "--verify") {
      options->verify = true;
    } else if (arg == "--no-write") {
      options->write_output = false;
    } else if (arg == "-q" || arg == "--quiet") {
      options->quiet = true;
    } else if (arg.size() > 1 && arg[0] == '-') {
      *error = "unknown option '" + arg + "'";
      return false;
    } else {
      positional.push_back(arg);
    }
  }

  if (options->show_help) return true;

  // Legacy form: first two positionals are the input and output directories.
  if (!positional.empty()) {
    if (positional.size() > 2) {
      *error = "too many positional arguments";
      return false;
    }
    if (!options->input_dir.empty() ||
        (positional.size() > 1 && !options->output_dir.empty())) {
      *error = "positional directories conflict with --input/--output";
      return false;
    }
    options->input_dir = positional[0];
    if (positional.size() > 1) options->output_dir = positional[1];
  }

  if (options->input_dir.empty()) {
    *error = "missing input directory (use --input DIR)";
    return false;
  }
  if (options->output_dir.empty() && options->write_output) {
    *error = "missing output directory (use --output DIR or --no-write)";
    return false;
  }
  return true;
}

}  // namespace grayscale
