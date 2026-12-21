# imaging.cpp

imaging.cpp is a C++ library for running computer vision and image processing models locally with [ggml](https://github.com/ggml-org/ggml). The library supports CPU and GPU inference without a Python runtime.

## Why imaging.cpp?

[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) brings many diffusion models together in one C++ library. I wanted something similar for non-diffusion models, but I couldn't find a single library for depth estimation, background removal, and upscaling.

I built imaging.cpp so I could use all three in the same application without managing separate Python environments.

## How to use imaging.cpp

- **For automatic setup**, use [`ggen run`](https://github.com/shiwano/ggen#shell). It downloads the model weights and selects a backend for your hardware.
- **To run locally with `imaging-cli`**, [build it from source](#building-from-source) and [choose a model](#supported-models).
- **To embed imaging.cpp in an application**, use the [C API](docs/api.md) to process images in memory and access masks, depth maps, and embeddings.

## Supported models

All models support F32 and F16 GGUF weights. Each model guide includes F16 downloads, CLI examples, and conversion instructions.

| Family                                              | Task                              | Variants                          | Output                                                     |
| --------------------------------------------------- | --------------------------------- | --------------------------------- | ---------------------------------------------------------- |
| [MoGe](docs/models/moge.md)                         | 3D geometry estimation            | MoGe-2 ViT-L Normal, MoGe-3 ViT-L | Metric depth, normals, 3D points, mask, camera intrinsics  |
| [Depth Anything V2](docs/models/depth_anything2.md) | Depth estimation                  | V2 Small                          | Relative inverse depth                                     |
| [Depth Anything 3](docs/models/depth_anything3.md)  | 3D geometry estimation            | Small, Base                       | Relative Z depth, confidence, 3D points, camera intrinsics |
| [BEN2](docs/models/ben2.md)                         | Background removal                | Base                              | RGBA image and alpha mask                                  |
| [BiRefNet](docs/models/birefnet.md)                 | Background removal                | Standard, Lite                    | RGBA image and alpha mask                                  |
| [SAM](docs/models/sam.md)                           | Segmentation with points or a box | ViT-B                             | Binary mask                                                |
| [LaMa](docs/models/lama.md)                         | Inpainting                        | big-lama                          | RGB image                                                  |
| [Real-ESRGAN](docs/models/realesrgan.md)            | Super-resolution                  | General x4v3, AnimeVideo v3       | RGB image at 4× the input resolution                       |
| [SigLIP 2](docs/models/siglip.md)                   | Image and text embedding          | Base, 16×16 patches, 256 px       | 768-dimensional vector                                     |

**Which model would you like to see next?** Open a GitHub issue with a link to the model and a brief description of your use case. Pull requests are welcome too.

## Building from source

To build the library and CLI for CPU inference on Linux or macOS, run these commands from the repository root with Nix installed.

```sh
git submodule update --init external/ggml
nix develop .#cpu
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF
cmake --build build/cpu
```

## Documentation

- [Building](docs/building.md) (dependencies, Nix shells, and CMake options)
- [CLI](docs/cli.md) (downloads, inference, conversion, and benchmarking)
- [C API](docs/api.md) (requests, result buffers, and session lifetime)
- [Testing](docs/testing.md) (CTest, reference comparisons, and regression tests)
- [Backend results](docs/backends.md) (accuracy, latency, and memory use)

## License

[Apache-2.0](LICENSE) · [NOTICE](NOTICE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

Model weights are distributed separately. See the [model guides](#supported-models) for individual weight licenses.
