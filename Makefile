# Makefile for cuda-batch-grayscale.
#
# Targets:
#   make               build build/convert_batch (needs nvcc, libtiff)
#   make test          build and run host tests and GPU tests
#   make test-host     tests that need no GPU
#   make test-gpu      GPU-vs-CPU correctness tests (needs an NVIDIA GPU)
#   make sanitize      run the program under compute-sanitizer (needs a GPU)
#   make emulated      CPU-emulated build for GPU-less development ONLY
#   make lint          run cpplint (Google C++ Style Guide) if installed
#   make clean
#
# Variables you may override:
#   CUDA_HOME   CUDA install prefix (default /usr/local/cuda)
#   NVCC        nvcc executable (default: nvcc from PATH, else $(CUDA_HOME))
#   CUDA_ARCH   e.g. sm_75; default is -arch=native when nvcc supports it,
#               otherwise nvcc's default architecture
#   CXX         host C++17 compiler for non-CUDA files (default g++)

CUDA_HOME ?= /usr/local/cuda
CXX       ?= g++

ifndef NVCC
  ifeq ($(shell command -v nvcc 2>/dev/null),)
    ifneq ($(wildcard $(CUDA_HOME)/bin/nvcc),)
      NVCC := $(CUDA_HOME)/bin/nvcc
    endif
  endif
  NVCC ?= nvcc
endif

ifdef CUDA_ARCH
  ARCH_FLAGS := -arch=$(CUDA_ARCH)
else
  ifneq ($(shell $(NVCC) -arch=native --dryrun -x cu /dev/null -o /dev/null \
        >/dev/null 2>&1 && echo yes),)
    ARCH_FLAGS := -arch=native
  endif
endif

TIFF_CFLAGS := $(shell pkg-config --cflags libtiff-4 2>/dev/null)
TIFF_LIBS   := $(or $(shell pkg-config --libs libtiff-4 2>/dev/null),-ltiff)

BUILD    := build
CXXFLAGS ?= -O2
CXXFLAGS += -std=c++17 -Wall -Wextra -Iinclude $(TIFF_CFLAGS)
NVCCFLAGS ?= -O2
NVCCFLAGS += -std=c++17 $(ARCH_FLAGS) -Iinclude -Xcompiler -Wall

# Host-only sources shared by the program and the tests.
COMMON_NAMES := cli_options file_utils tiff_io cpu_reference
COMMON_OBJS  := $(COMMON_NAMES:%=$(BUILD)/%.o)
APP_OBJS     := $(COMMON_OBJS) $(BUILD)/batch_runner.o $(BUILD)/main.o
GPU_OBJ      := $(BUILD)/gpu_grayscaler.o
EMU_OBJ      := $(BUILD)/gpu_grayscaler_emulated.o

TARGET  := $(BUILD)/convert_batch
HEADERS := $(wildcard include/*.h tests/*.h)

.PHONY: all test test-host test-gpu sanitize emulated test-emulated lint clean

all: $(TARGET)

$(TARGET): $(APP_OBJS) $(GPU_OBJ)
	$(NVCC) $(ARCH_FLAGS) $^ -o $@ $(TIFF_LIBS)

$(BUILD)/%.o: src/%.cc $(HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/%.o: src/%.cu $(HEADERS) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/%.o: tests/%.cc $(HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(EMU_OBJ): tests/cpu_emulation/gpu_grayscaler_emulated.cc $(HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD):
	mkdir -p $(BUILD)

# --- Tests ------------------------------------------------------------------

$(BUILD)/host_tests: $(BUILD)/host_tests.o $(COMMON_OBJS)
	$(CXX) $^ -o $@ $(TIFF_LIBS)

$(BUILD)/gpu_tests: $(BUILD)/gpu_tests.o $(BUILD)/cpu_reference.o $(GPU_OBJ)
	$(NVCC) $(ARCH_FLAGS) $^ -o $@

test-host: $(BUILD)/host_tests
	./$(BUILD)/host_tests

test-gpu: $(BUILD)/gpu_tests
	./$(BUILD)/gpu_tests

test: test-host test-gpu

sanitize: $(TARGET)
	@test -d images || { echo "Run scripts/download_dataset.sh first."; exit 1; }
	compute-sanitizer --tool memcheck --error-exitcode 1 \
	    ./$(TARGET) --input images --output output/sanitize --max-images 5 \
	    --verify

# --- CPU-emulated build (development only, never a GPU result) ---------------

$(BUILD)/convert_batch_emulated: $(APP_OBJS) $(EMU_OBJ)
	$(CXX) $^ -o $@ $(TIFF_LIBS)

emulated: $(BUILD)/convert_batch_emulated

# Runs the CLI end-to-end tests against the emulated binary.
test-emulated: $(BUILD)/convert_batch_emulated
	BINARY=$(BUILD)/convert_batch_emulated bash tests/cli_tests.sh

# --- Style -------------------------------------------------------------------

lint:
	cpplint --recursive src include tests

clean:
	rm -rf $(BUILD)

