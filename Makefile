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

.PHONY: format format-check lint sanitize build help init setup-references configure test run session regression benchmark clean

build: configure
	cmake --build "$(BUILD_DIR)"

quality_sources = find src include tools/cli tests -path tests/upstream -prune -o -type f
LINT_JOBS ?= 4

format format-check:
	$(quality_sources) \( -name '*.c' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' \) \
		-exec clang-format $(if $(filter format,$@),-i,--dry-run --Werror) {} +

lint: configure
	$(quality_sources) \( -name '*.c' -o -name '*.cpp' \) -print0 | \
		xargs -0 -n1 -P $(LINT_JOBS) clang-tidy -quiet -p "$(BUILD_DIR)" --warnings-as-errors='*'

sanitize:
	cmake -S . -B build/sanitize -G Ninja -DCMAKE_BUILD_TYPE=Debug -DGGML_METAL=OFF \
		-DIMAGING_BUILD_TESTS=ON -DIMAGING_SANITIZE=ON $(CMAKE_ARGS)
	cmake --build build/sanitize
	ctest --test-dir build/sanitize --output-on-failure $(ARGS)

help:
	@echo 'Run make in the development shell for BACKEND=cpu (default), cuda, rocm, vulkan or metal.'
	@echo '  make format                           Format C and C++ sources'
	@echo '  make format-check                     Check formatting'
	@echo '  make lint                             Run clang-tidy (LINT_JOBS=4)'
	@echo '  make sanitize                         Run CPU tests with ASan and UBSan'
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
	if test ! -e compile_commands.json || test -L compile_commands.json; then \
		cmake -E create_symlink "$(BUILD_DIR)/compile_commands.json" compile_commands.json; \
	fi

ifneq ($(strip $(CMAKE_ARGS) $(filter configure lint,$(MAKECMDGOALS))),)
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
