// Command-line parsing.

#ifndef INCLUDE_CLI_OPTIONS_H_
#define INCLUDE_CLI_OPTIONS_H_

#include <string>
#include <vector>

namespace grayscale {

struct Options {
  std::string input_dir;
  std::string output_dir;
  int threads_per_block = 256;
  int device = 0;
  int max_images = 0;  // 0 means no limit.
  bool verify = false;
  bool write_output = true;
  bool quiet = false;
  bool show_help = false;
};

// Parses `args` (argv without the program name). Both
//   convert_batch --input IN --output OUT [options]
// and the legacy positional form
//   convert_batch IN OUT [-t N]
// are accepted. Returns false and sets `*error` on invalid input.
bool ParseOptions(const std::vector<std::string>& args, Options* options,
                  std::string* error);

// Multi-line usage text.
std::string UsageText(const std::string& program);

}  // namespace grayscale

#endif  // INCLUDE_CLI_OPTIONS_H_
