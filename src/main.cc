// Batch RGB -> grayscale converter for TIFF images, accelerated with CUDA.
// See README.md for usage.

#include <iostream>
#include <string>
#include <vector>

#include "batch_runner.h"
#include "cli_options.h"
#include "tiff_io.h"

int main(int argc, char** argv) {
  const std::string program = argc > 0 ? argv[0] : "convert_batch";
  const std::vector<std::string> args(argv + 1, argv + argc);

  grayscale::Options options;
  std::string error;
  if (!grayscale::ParseOptions(args, &options, &error)) {
    std::cerr << "ERROR: " << error << "\n\n"
              << grayscale::UsageText(program);
    return 1;
  }
  if (options.show_help) {
    std::cout << grayscale::UsageText(program);
    return 0;
  }

  grayscale::InitTiffErrorHandling();
  grayscale::BatchStats stats;
  return grayscale::RunBatch(options, std::cout, std::cerr, &stats);
}
