# Building imaging.cpp

Use a C++17 compiler, CMake, and Ninja. The CLI links against libpng and libjpeg. The converters use Python, PyTorch, NumPy, and safetensors.

## CPU

From the repository root, initialize ggml and enter the Nix development shell.

```sh
git submodule update --init external/ggml
nix develop .#cpu
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DIMAGING_BUILD_TESTS=ON
cmake --build build/cpu
ctest --test-dir build/cpu --output-on-failure
```

Run [the Depth Anything 3 example](models/depth_anything3.md#run) or link the [C API](api.md) into your application.

## C and C++ checks

Run these commands in the CPU development shell.

```sh
make format        # Apply clang-format
make format-check  # Check formatting
make lint          # Run clang-tidy (LINT_JOBS=4)
make sanitize      # Run CPU tests with ASan and UBSan in build/sanitize
```

`make configure BACKEND=cpu` links `compile_commands.json` for clangd to the selected build directory.
Set `-DIMAGING_WARNINGS_AS_ERRORS=ON` to treat compiler warnings as errors.

## GPU backends

Use a separate build directory for each backend. Select the backend again at runtime with `--backend` or `imaging_options_set`.

| Backend | Nix shell              | CMake flag         |
| ------- | ---------------------- | ------------------ |
| CUDA    | `nix develop .#cuda`   | `-DGGML_CUDA=ON`   |
| ROCm    | `nix develop .#rocm`   | `-DGGML_HIP=ON`    |
| Vulkan  | `nix develop .#vulkan` | `-DGGML_VULKAN=ON` |
| Metal   | `nix develop .#metal`  | `-DGGML_METAL=ON`  |

Run CMake in the selected backend's Nix shell, including when rebuilding an existing build directory.

```sh
nix develop .#cuda
cmake -S . -B build/cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DIMAGING_BUILD_TESTS=ON -DGGML_CUDA=ON
cmake --build build/cuda
ctest --test-dir build/cuda --output-on-failure
```

See [backend results](backends.md) for hardware coverage.

## Library options

| CMake setting                                       | Effect                                             |
| --------------------------------------------------- | -------------------------------------------------- |
| `-DIMAGING_BUILD_CLI=OFF`                           | Omit the CLI and its image codec dependencies      |
| `-DIMAGING_BUILD_TESTS=ON`                          | Build CTest targets and `test-session`             |
| `-DBUILD_SHARED_LIBS=OFF -DIMAGING_BUILD_SHARED=ON` | Link ggml statically into a shared imaging library |
| `-DIMAGING_GGML_SOURCE_DIR=/path/to/ggml`           | Use an alternative ggml source tree                |

## Shared library for embedding

```sh
cmake -S . -B build/shared -G Ninja -DCMAKE_BUILD_TYPE=Release -DIMAGING_BUILD_CLI=OFF -DBUILD_SHARED_LIBS=OFF -DIMAGING_BUILD_SHARED=ON -DGGML_NATIVE=OFF
cmake --build build/shared --target imaging
python tests/check_exports.py build/shared/libimaging.so
```

For CUDA, append `-DGGML_CUDA=ON` and set `CMAKE_CUDA_ARCHITECTURES` to the required target list. For ROCm, pass the contents of `HIPARCHS` as both `GPU_TARGETS` and `CMAKE_HIP_ARCHITECTURES` with `-DGGML_HIP=ON`. Vulkan uses `-DGGML_VULKAN=ON`.

The export check compares every public function in [imaging.h](../include/imaging.h) against the shared library. On Windows, use `python tests/check_exports.py build/shared/bin/imaging.dll` from a Visual Studio developer shell with `dumpbin` on PATH.

## Windows

Open PowerShell from a Visual Studio x64 Native Tools Command Prompt with CMake and Ninja available. These examples build the library and tests without the CLI. Run the setup block in each shell. The session checks use F32 GGUF files from the [MoGe-2](models/moge2.md) and [Depth Anything 3](models/depth_anything3.md) guides.

```powershell
$models = "models"
$moge = "$models/moge-2-vitl-normal-f32.gguf"
$da = "$models/depth-anything-3-small-f32.gguf"
$base = @("-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DIMAGING_BUILD_TESTS=ON", "-DIMAGING_BUILD_CLI=OFF", "-DBUILD_SHARED_LIBS=ON")
```

### Vulkan

Use the Vulkan SDK loader, headers, and `glslc`.

```powershell
cmake -S . -B build/vulkan @base -DGGML_VULKAN=ON
cmake --build build/vulkan
ctest --test-dir build/vulkan --output-on-failure
build/vulkan/bin/test-session.exe $moge vulkan 0
build/vulkan/bin/test-session.exe $da vulkan 0
```

### ROCm

For Radeon 8060S, use the ROCm SDK 10.1.0 core, devel, libraries, and device-gfx1151 packages. Use a separate shell from Vulkan.

```powershell
python -m rocm_sdk init
$env:HIPARCHS = "gfx1151"
$env:ROCM_PATH = python -m rocm_sdk path --root
$env:HIP_PATH = $env:ROCM_PATH
$env:HIP_DEVICE_LIB_PATH = Join-Path (python -c "import _rocm_sdk_core as sdk; print(sdk.__path__[0])") "lib/llvm/amdgcn/bitcode"
$env:CMAKE_PREFIX_PATH = python -m rocm_sdk path --cmake
$env:PATH = "$(python -m rocm_sdk path --bin);$env:PATH"
$env:CC = "$env:ROCM_PATH/lib/llvm/bin/clang.exe"
$env:CXX = "$env:ROCM_PATH/lib/llvm/bin/clang++.exe"
cmake -S . -B build/rocm @base -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 -DGGML_HIP_RCCL=OFF -DGGML_CUDA_FA=OFF -DGGML_OPENMP=OFF -DCMAKE_C_FLAGS=-Wno-error=incompatible-pointer-types
cmake --build build/rocm
ctest --test-dir build/rocm --output-on-failure
build/rocm/bin/test-session.exe $moge rocm 0
build/rocm/bin/test-session.exe $da rocm 0
```

## macOS / Apple Silicon

Use the Xcode Metal toolchain. This configuration has not been verified on hardware.

```sh
nix develop .#metal
cmake -S . -B build/metal -G Ninja -DCMAKE_BUILD_TYPE=Release -DIMAGING_BUILD_TESTS=ON -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_OPENMP=OFF
cmake --build build/metal
ctest --test-dir build/metal --output-on-failure
build/metal/test-session "models/moge-2-vitl-normal-f32.gguf" metal 0
build/metal/test-session "models/depth-anything-3-small-f32.gguf" metal 0
```
