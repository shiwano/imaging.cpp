---
name: imaging-add-model
description: Use when porting a model to imaging.cpp or adding or updating a checkpoint for an existing family. Covers GGUF conversion, ggml inference, C API and CLI integration, reference comparisons, and documentation.
---

# Add a model to imaging.cpp

Paths below are relative to the repository root. Check the task and applicable project instructions for acceptance criteria, available backends, and model storage. For research-only requests, stop after reporting findings.

## Identify what changes

Pin the reference implementation and checkpoint revisions separately. Check whether the upstream code license is compatible with the project. Separately verify that the weight license permits conversion and any intended redistribution. Preserve attribution, identify modifications, and update `THIRD_PARTY_NOTICES.md` and `licenses/` as applicable.

Compare tensor names and shapes, operators, preprocessing, postprocessing, and input and output contracts with the closest supported model. Preserve existing defaults.

| Change                           | Examples                                              | What to check                                                                                                                            |
| -------------------------------- | ----------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| New checkpoint, same graph       | `scripts/convert/birefnet.py`, `src/models/birefnet/` | Select the variant explicitly in the converter when shapes are identical, as with Standard and Matting. Check postprocessing separately. |
| New backbone, same task          | `src/models/sam/`, `scripts/convert/sam2.py`          | Preserve prompt and result contracts. Isolate variant-specific graphs and coordinate transforms.                                         |
| Extra input for an existing task | `src/models/vitmatte/`, `tests/compare_vitmatte.py`   | Validate the format in the request setter. Enforce family-specific requirements and exclusions at run time.                              |
| New task or multiple uses        | `src/models/nafnet/`, `tests/test_nafnet.py`          | Define output names, types, dimensions, ranges, and coordinates. Check whether existing accessors can represent them.                    |

## Connect conversion to inference

- Use `gguf_writer.save_gguf` from `scripts/convert/<model>.py`. The writer reverses PyTorch dimensions for ggml's `ne[]`. In F16 mode it converts only 2D and 4D tensors ending in `.weight`. Match names, axis order, and types to `Weights::tensor` and `Weights::matrix`. Write updates to a fresh path because the writer uses exclusive creation.
- In `src/core/api.cpp`, select the variant from `general.architecture` and other metadata in `imaging_model_load`. Validate required tensors for each branch that uses distinct weights, including resolution-specific branches.
- For a new family, check `Family`, `task_for`, `supports_task`, and build declarations in `src/core/internal.hpp`, `prepare` and `execute` in `src/core/backend.cpp`, and `IMAGING_SOURCES` in `CMakeLists.txt`. For a new task, keep `Task` and `task_names` in the same order.
- Implement the graph in `src/models/<family>/`. Look for tensor operations in `src/modules/`, architecture blocks in `src/blocks/`, and image processing in `src/io/`. The session reuses a plan when width, height, cols, and rows match. Include any additional parameters that change the graph in the reuse check. Refresh per-request inputs such as masks and prompts in `configure` or `populate` even when reusing a plan.
- In `read`, store outputs in memory owned by the result. Check result enumeration, metadata, and typed accessors in `src/core/api.cpp` alongside task selection, argument validation, and output handling in `tools/cli/main.cpp`. For new public functions, check `include/imaging.h`, the ABI version, and `tests/check_exports.py`.

## Verify the implementation

Follow the [build guide](../../../docs/building.md) and [testing guide](../../../docs/testing.md). Locate the upstream checkpoint and check how the comparison and benchmark scripts resolve model paths. Use the same GGUF paths for both scripts. If weights live elsewhere, use supported path options or link the files into the expected layout. Name test weights `<name>-f32.gguf` and `<name>-f16.gguf` using the model key from `tests/benchmark.py`. This key can differ from `general.architecture`.

1. Compare the CLI and reference implementation with identical images, prompts, and settings. Isolate F32 differences at preprocessing, graph output, and postprocessing, then measure F16. Check interpolation, padding, cropping, normalization, and rounding order. For masked outputs, evaluate fixed pixels separately from predicted regions.
2. Extend `tests/api.c` and `tests/session.cpp` as applicable. Cover odd dimensions, padded strides, invalid inputs, changed inputs on a reused session, retry after cancellation, and result lifetime. Run `test-session MODEL.gguf BACKEND` with real weights.
3. Register the model in `tests/regression.py` and `tests/benchmark.py`. Run CTest for the relevant builds and regression checks for models sharing changed code. Save comparison outputs under `tests/reference/`.
4. On Linux CPU and CUDA, use `python tests/benchmark.py IMAGE --backend BACKEND --model NAME`. The CLI excludes one warm-up run. Record the input, precision, thread count, fallback settings, and run count. Distinguish session weights and workspace from process RSS and device-wide VRAM. Record results and untested backends in `docs/backends.md`.

## Choose the recommended GGUF

Default to F32 per checkpoint. Compare reference errors, median latency on CPU and CUDA, file size, session weights and workspace at representative input sizes. Report absolute savings in MiB or GiB. Repeat noisy benchmarks before using a speed difference to choose the default.

Keep F32 when results are close or mixed, especially for models of a few hundred MiB that run as fast or faster in F32. Halving the file size alone is insufficient. Recommend F16 only when it meets accuracy targets and a measured speedup, a substantial absolute download saving or a target device's memory limit outweighs the trade-offs. Record the deciding measurements in `docs/backends.md`.

Choose distribution files separately. Preserve other validated variants when changing the recommendation. List each distributed file, size and SHA-256 on the model card. Mark the recommendation and use it in CLI examples. When ggen integration is in scope, match its default file, URL and SHA-256 to that GGUF.

## Update documentation

Update `README.md`, `docs/models/<model>.md`, `docs/testing.md`, and the relevant sections of `docs/api.md` and `docs/cli.md`. Verify example filenames, CLI arguments, and output names against an actual run.
