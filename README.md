# imaging.cpp

imaging.cpp is a C++ library for running computer vision and image processing models locally with [ggml](https://github.com/ggml-org/ggml). The library supports CPU and GPU inference without a Python runtime.

## Motivation

[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) brings many diffusion models together in one C++ library. I wanted something similar for non-diffusion models.

I built imaging.cpp so I could run a variety of computer vision and image processing models in the same application without managing separate Python environments.

## Getting started

- **For automatic setup**, use [`ggen run`](https://github.com/shiwano/ggen#shell). It downloads the model weights and selects a backend for your hardware.
- **To run locally with `imaging-cli`**, [build it from source](#building-from-source) and [choose a model](#supported-models).
- **To embed imaging.cpp in an application**, use the [C API](docs/api.md) to process images in memory and access masks, depth maps, and embeddings.

## Supported models

All models support F32 and F16 GGUF weights. Each model guide includes GGUF downloads, CLI examples, and conversion instructions.

| Family                                                                  | Task                                      | Variants                                                     | Output                                                     |
| ----------------------------------------------------------------------- | ----------------------------------------- | ------------------------------------------------------------ | ---------------------------------------------------------- |
| [GIT-base](docs/models/git.md)                                          | Image and video captioning                | COCO image, VATEX 6 frames, 224 × 224 px                     | English text                                               |
| [MatAnyone2](docs/models/matanyone2.md)                                 | Video matting                             | Person mask on the first frame                               | Per-frame alpha                                            |
| [FastDVDnet](docs/models/fastdvdnet.md)                                 | Video denoising                           | Clipped Gaussian noise                                       | RGB8 sequence                                              |
| [FGT](docs/models/fgt.md)                                               | Video inpainting                          | FGT + LAFC with RAFT Small or SEA-RAFT                       | RGB8 sequence                                              |
| [SEA-RAFT](docs/models/sea_raft.md)                                     | Optical flow                              | Spring S, M, L                                               | X and Y displacement maps in pixels                        |
| [RAFT](docs/models/raft.md)                                             | Optical flow                              | Small C_T_V2                                                 | X and Y displacement maps in pixels                        |
| [RIFE](docs/models/rife.md)                                             | Frame interpolation                       | 4.26                                                         | RGB8 midpoint or 2× frame rate video                       |
| [Depth Anything 3](docs/models/depth_anything3.md#video-reconstruction) | Video reconstruction                      | Small video                                                  | Relative Z, world points, intrinsics and extrinsics        |
| [Video Depth Anything](docs/models/video_depth_anything.md)             | Offline video depth estimation            | Small, Metric Small                                          | Relative inverse depth or metric Z per frame               |
| [CoTracker3](docs/models/cotracker3.md)                                 | Offline point tracking                    | Scaled offline, 512 × 384 px                                 | Pixel coordinates and visibility per point and frame       |
| [VideoMAE](docs/models/videomae.md)                                     | Action classification                     | Base, Kinetics-400, 16 frames at 224 × 224 px                | 400 class probabilities                                    |
| [VideoPrism-LvT-B](docs/models/videoprism.md)                           | Video and text embedding                  | 16 frames, 288 × 288 px                                      | 768-dimensional vector                                     |
| [TransNet V2](docs/models/transnetv2.md)                                | Shot boundary detection                   | Single-frame head                                            | Frame probabilities and shot intervals                     |
| [MoGe-2](docs/models/moge2.md)                                          | 3D geometry estimation                    | ViT-L Normal                                                 | Metric depth, normals, 3D points, mask, camera intrinsics  |
| [MoGe-3](docs/models/moge3.md)                                          | 3D geometry estimation                    | ViT-L                                                        | Metric depth, normals, 3D points, mask, camera intrinsics  |
| [Depth Anything 3](docs/models/depth_anything3.md)                      | 3D geometry estimation                    | Small, Base                                                  | Relative Z depth, confidence, 3D points, camera intrinsics |
| [BEN2](docs/models/ben2.md)                                             | Background removal                        | Base                                                         | RGBA image and alpha mask                                  |
| [BiRefNet](docs/models/birefnet.md)                                     | Background removal                        | Standard, Lite, Matting                                      | RGBA image and alpha mask                                  |
| [ViTMatte](docs/models/vitmatte.md)                                     | Matting with a trimap or mask             | Small, Composition-1k                                        | RGBA image and alpha mask                                  |
| [SAM](docs/models/sam.md)                                               | Segmentation with points or a box         | ViT-B                                                        | Binary mask                                                |
| [SAM 2.1](docs/models/sam2_1.md)                                        | Image segmentation and tracking           | Hiera Tiny                                                   | Binary mask per image or video frame                       |
| [SAM 3.1 Video](docs/models/sam3.md#video-tracking)                     | Tracking with a text prompt               | Object Multiplex                                             | Frame indices, track IDs, masks and scores                 |
| [SAM 3 / 3.1](docs/models/sam3.md)                                      | Segmentation with a text prompt           | Image detector                                               | Instance masks, boxes and scores                           |
| [LaMa](docs/models/lama.md)                                             | Image and video inpainting                | big-lama, with RAFT Small or SEA-RAFT for video              | RGB image or RGB8 sequence                                 |
| [TOPIQ-NR](docs/models/topiq.md)                                        | No-reference quality assessment           | KonIQ, ResNet-50                                             | One quality score per image                                |
| [SwinIR](docs/models/swinir.md)                                         | JPEG artifact reduction                   | Color JPEG quality 10, 20, 30, 40                            | RGB image at input resolution                              |
| [DDColor](docs/models/ddcolor.md)                                       | Photo colorization                        | Tiny                                                         | RGB image at input resolution                              |
| [RTMPose-m](docs/models/rtmpose.md)                                     | Whole-body pose estimation                | 256×192                                                      | 133 keypoints per person and OpenPose control image        |
| [RTMW-L](docs/models/rtmw.md)                                           | Whole-body pose estimation                | 384×288                                                      | 133 keypoints per person and OpenPose control image        |
| [DWPose-L](docs/models/dwpose.md)                                       | Whole-body pose estimation                | 384×288                                                      | 133 keypoints per person and OpenPose control image        |
| [MediaPipe Face Landmarker](docs/models/face_landmarker.md)             | Facial landmark and expression estimation | Float16 bundle v1                                            | 478 3D landmarks and 52 blendshape coefficients            |
| [YuNet](docs/models/yunet.md)                                           | Face detection                            | 2023mar                                                      | Boxes, five landmarks and scores                           |
| [RF-DETR](docs/models/rf_detr.md)                                       | Object detection and tracking             | Nano                                                         | Boxes, COCO class IDs, scores and track IDs                |
| [Anyline](docs/models/anyline.md)                                       | Line art extraction                       | MTEED                                                        | White lines on black, 1280 px short side by default        |
| [NAFNet](docs/models/nafnet.md)                                         | Denoising and deblurring                  | SIDD and GoPro, width32 / width64                            | RGB image at the input resolution                          |
| [Real-CUGAN](docs/models/real_cugan.md)                                 | Anime super-resolution                    | Conservative 2× and 4×                                       | RGB image at 2× or 4× the input resolution                 |
| [Real-ESRGAN](docs/models/realesrgan.md)                                | Super-resolution                          | x2plus, x4plus, x4plus_anime_6B, General x4v3, AnimeVideo v3 | RGB image at 2× or 4× the input resolution                 |
| [DINOv2](docs/models/dinov2.md)                                         | Image embedding                           | Small, 14×14 patches, 224 px                                 | 384-dimensional vector                                     |
| [SigLIP 2](docs/models/siglip2.md)                                      | Image and text embedding                  | Base, 16×16 patches, 256 px                                  | 768-dimensional vector                                     |

**Which model would you like to see next?** Open a GitHub issue with a link to the model and a brief description of your use case. Pull requests are welcome too.

## Building from source

To build the library and CLI for CPU inference on Linux or macOS, run these commands from the repository root with Nix installed.

```sh
nix develop .#cpu
make init
make
```

## Documentation

- [Building](docs/building.md) (dependencies, Nix shells, and CMake options)
- [CLI](docs/cli.md) (downloads, inference, conversion, and benchmarking)
- [C API](docs/api.md) (requests, result buffers, and session lifetime)
- [Testing](docs/testing.md) (CTest, reference comparisons, and regression tests)
- [Backend results](docs/backends.md) (accuracy, latency, and memory use)

## License

Copyright 2026 The imaging.cpp contributors

[Apache-2.0](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

Model weights are distributed separately. See the [model guides](#supported-models) for individual weight licenses.
