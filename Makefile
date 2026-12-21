BACKEND ?= cpu
BUILD_DIR := build/$(BACKEND)
IMAGE ?= tests/upstream/moge/example_images/02_Office.jpg
PYTHON ?= python

backend_cpu := -DGGML_METAL=OFF
backend_cuda := -DGGML_CUDA=ON
backend_rocm := -DGGML_HIP=ON
backend_vulkan := -DGGML_VULKAN=ON
backend_metal := -DGGML_METAL=ON

ifeq ($(backend_$(BACKEND)),)
$(error Unknown BACKEND '$(BACKEND)'. Choose cpu, cuda, rocm, vulkan or metal)
endif

.PHONY: build help init setup-references configure test run session regression benchmark clean

build: configure
	cmake --build "$(BUILD_DIR)"

help:
	@echo 'Run make in the development shell for BACKEND=cpu (default), cuda, rocm, vulkan or metal.'
	@echo '  make init                             Initialize the ggml submodule'
	@echo '  make setup-references                 Fetch pinned sources into tests/upstream'
	@echo '  make configure                        Configure CMake with optional CMAKE_ARGS'
	@echo '  make build                            Build the library, CLI and tests (default)'
	@echo '  make test BACKEND=cuda                Build and run CTest'
	@echo '  make test ARGS="-R api"               Run selected tests'
	@echo '  make run ARGS="--help"                Run imaging-cli'
	@echo '  make session MODEL=models/model.gguf  Run C API session checks'
	@echo '  make regression ARGS="--f16"          Run reference comparisons'
	@echo '  make benchmark ARGS="--runs 10"       Benchmark F32 and F16 on CPU or CUDA'
	@echo '  make clean                            Remove the entire build/ directory for all backends'
	@echo 'Regression and benchmark input: IMAGE=$(IMAGE)'

init:
	git submodule update --init external/ggml

setup-references:
	$(PYTHON) tests/references.py

configure: $(BUILD_DIR)/build.ninja

ifneq ($(strip $(CMAKE_ARGS) $(filter configure,$(MAKECMDGOALS))),)
.PHONY: $(BUILD_DIR)/build.ninja
endif

$(BUILD_DIR)/build.ninja: Makefile
	cmake -S . -B "$(BUILD_DIR)" -G Ninja -DCMAKE_BUILD_TYPE=Release \
		-DIMAGING_BUILD_CLI=ON -DIMAGING_BUILD_TESTS=ON $(backend_$(BACKEND)) $(CMAKE_ARGS)

test: build
	ctest --test-dir "$(BUILD_DIR)" --output-on-failure $(ARGS)

run: build
	"$(BUILD_DIR)/imaging-cli" --backend $(BACKEND) $(ARGS)

session: build
	"$(BUILD_DIR)/test-session" "$(or $(MODEL),$(error Set MODEL to a GGUF file))" $(BACKEND)

regression benchmark: build
	$(PYTHON) tests/$@.py "$(IMAGE)" --backend $(BACKEND) $(ARGS)

clean:
	cmake -E rm -rf build
