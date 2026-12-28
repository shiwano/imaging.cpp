# imaging.cpp

imaging.cpp runs non-diffusion vision and image processing models with ggml. Diffusion and flow sampling, VLMs other than dedicated captioning models, and audio are out of scope.

- Keep the library and CLI free of Python runtime dependencies.
- Use the public C API in `include/imaging.h` for CLI inference. Keep image file I/O in `tools/cli/` and pass decoded buffers to the library.
- Share read-only weights across sessions on the same model and device. Keep workspaces and input-derived caches private to each session.
- Target CPU, CUDA, ROCm, Vulkan, and Metal. Allow CPU fallback only when explicitly enabled.
- Check code and weight licenses separately, including GGUF redistribution rights.

## Build and test

- Run `make init` once after cloning to initialize ggml.
- Run `make test` for CPU or `make test BACKEND=cuda` for CUDA in the matching [development shell](docs/building.md).
- For inference changes, compare F32 and F16 outputs against [PyTorch references](docs/testing.md#reference-comparisons).
- Use [session checks](docs/testing.md#session-checks) to verify byte-identical outputs across reuse and reloads with fixed inputs, weights, and execution settings.
