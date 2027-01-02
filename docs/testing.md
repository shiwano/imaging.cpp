# Testing and benchmarking

Run commands from the repository root. Configure the [build](building.md) with `-DIMAGING_BUILD_TESTS=ON`.

`make clean` removes the entire `build/` directory for all backends.

## CTest

```sh
ctest --test-dir build/cpu --output-on-failure
ctest --test-dir build/cuda --output-on-failure
```

Run the command for the build you configured. CTest needs no downloaded checkpoints. On Linux with the CLI enabled, it compares synthetic MoGe and Real-ESRGAN weights against PyTorch. CUDA builds also exercise the GPU.

## Session checks

`test-session MODEL.gguf [backend [device]]` exercises the C API with real weights without Python or the CLI. It checks progress, cancellation, retry, and byte equality of every output across repeated runs, a fresh session, and a full model reload. Real-ESRGAN and Real-CUGAN also check cancellation between tiles. MoGe-3 checks cancellation between refinement steps. It exits with 0 on success.

```sh
build/cpu/test-session models/depth-anything-3-small-f32.gguf cpu 0
```

See the [Windows](building.md#windows) and [macOS](building.md#macos--apple-silicon) instructions for platform-specific commands.

## Reference comparisons

Run `make setup-references` to fetch the pinned sources into `tests/upstream/`. The command reuses matching checkouts and verifies the SHA-256 of BEN2 and BiRefNet sources. Comparison outputs go to `tests/reference/`.

Except for MediaPipe Face Landmarker, VideoPrism reference generation, MoGe-3, RF-DETR Nano and SAM 3 / 3.1, use Python 3.14 in `.venv/` with the [reference dependencies](../tests/requirements-reference.txt). The Python comparison and benchmark scripts look for models under `../ggen/models/`. Keep each checkpoint and its converted GGUF together unless listed separately. Use the architecture name followed by `-f32.gguf` or `-f16.gguf`. Pass `--f16` to compare half-precision weights.

| Guide                                                             | Directory relative to `../ggen/models/`                                                  |
| ----------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| [CoTracker3 offline](models/cotracker3.md) checkpoint             | `huggingface.co/facebook/cotracker3/scaled_offline.pth`                                  |
| CoTracker3 GGUF                                                   | `huggingface.co/shiwano/cotracker3-gguf/cotracker3-offline-{f32,f16}.gguf`               |
| [GIT-base](models/git.md) checkpoints                             | `huggingface.co/microsoft/git-base-{coco,vatex}/`                                        |
| GIT-base GGUF                                                     | `huggingface.co/shiwano/git-gguf/git-base-{coco,vatex}-{f32,f16}.gguf`                   |
| [VideoMAE Base Kinetics-400](models/videomae.md) checkpoint       | `huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics/`                               |
| VideoMAE GGUF                                                     | `huggingface.co/shiwano/videomae-gguf/videomae-base-kinetics-{f32,f16}.gguf`             |
| [VideoPrism-LvT-B](models/videoprism.md) checkpoint and tokenizer | `huggingface.co/google/videoprism-lvt-base-f16r288/`                                     |
| VideoPrism GGUF                                                   | `huggingface.co/shiwano/videoprism-gguf/videoprism-lvt-base-{f32,f16}.gguf`              |
| [RAFT Small](models/raft.md) checkpoint                           | `huggingface.co/hr16/RAFT-v2/raft_small_C_T_V2-01064c6d.pth`                             |
| [SEA-RAFT](models/sea_raft.md) checkpoints                        | `huggingface.co/MemorySlices/Tartan-C-T-TSKH-spring540x960-{S,M}/model.safetensors`      |
| SEA-RAFT GGUF                                                     | `huggingface.co/shiwano/sea-raft-gguf/sea-raft-{s,m}-{f32,f16}.gguf`                     |
| RAFT GGUF                                                         | `huggingface.co/shiwano/raft-gguf/raft-small-{f32,f16}.gguf`                             |
| [RIFE 4.26](models/rife.md) checkpoint                            | `huggingface.co/hzwer/RIFE/RIFEv4.26_0921/`                                              |
| RIFE GGUF                                                         | `huggingface.co/shiwano/rife-gguf/rife-{f32,f16}.gguf`                                   |
| [Video Depth Anything Small](models/video_depth_anything.md)      | `huggingface.co/depth-anything/Video-Depth-Anything-Small/video_depth_anything_vits.pth` |
| Metric Video Depth Anything Small                                 | `huggingface.co/depth-anything/Metric-Video-Depth-Anything-Small/`                       |
| Video Depth Anything GGUF                                         | `huggingface.co/shiwano/video-depth-anything-gguf/`                                      |
| [TransNet V2](models/transnetv2.md) PyTorch checkpoint            | `github.com/soCzech/TransNetV2/transnetv2-pytorch-weights.pth`                           |
| TransNet V2 GGUF                                                  | `huggingface.co/shiwano/transnetv2-gguf/`                                                |
| [TOPIQ-NR](models/topiq.md) checkpoint                            | `huggingface.co/chaofengc/IQA-PyTorch-Weights/`                                          |
| TOPIQ-NR GGUF                                                     | `huggingface.co/shiwano/topiq-gguf/`                                                     |
| [SwinIR](models/swinir.md) checkpoints                            | `github.com/JingyunLiang/SwinIR/`                                                        |
| SwinIR GGUF                                                       | `huggingface.co/shiwano/swinir-gguf/`                                                    |
| [DDColor Tiny](models/ddcolor.md) checkpoint and config           | `huggingface.co/piddnad/ddcolor_paper_tiny/`                                             |
| DDColor GGUF                                                      | `huggingface.co/shiwano/ddcolor-gguf/`                                                   |
| [RTMPose-m](models/rtmpose.md) checkpoint                         | `download.openmmlab.com/mmpose/v1/projects/rtmposev1/`                                   |
| RTMPose-m GGUF                                                    | `huggingface.co/shiwano/rtmpose-gguf/`                                                   |
| [RTMW-L](models/rtmw.md) checkpoint                               | `huggingface.co/akore/rtmw-l-384x288/`                                                   |
| RTMW-L GGUF                                                       | `huggingface.co/shiwano/rtmw-gguf/`                                                      |
| [DWPose-L](models/dwpose.md) checkpoint                           | `huggingface.co/yzd-v/DWPose/`                                                           |
| DWPose-L GGUF                                                     | `huggingface.co/shiwano/dwpose-gguf/`                                                    |
| [MediaPipe Face Landmarker](models/face_landmarker.md) bundle     | `huggingface.co/litert-community/MediaPipe-FaceLandmarker/`                              |
| MediaPipe Face Landmarker GGUF                                    | `huggingface.co/shiwano/mediapipe-face-landmarker-gguf/`                                 |
| [YuNet](models/yunet.md) ONNX                                     | `huggingface.co/opencv/face_detection_yunet/`                                            |
| YuNet GGUF                                                        | `huggingface.co/shiwano/yunet-gguf/`                                                     |
| [RF-DETR Nano](models/rf_detr.md) checkpoint                      | `huggingface.co/Roboflow/rf-detr-nano/`                                                  |
| RF-DETR Nano GGUF                                                 | `huggingface.co/shiwano/rf-detr-gguf/`                                                   |
| [MoGe-3](models/moge3.md)                                         | `huggingface.co/microsoft/moge-3-vitl/`                                                  |
| [MoGe-2](models/moge2.md)                                         | `huggingface.co/microsoft/moge-2-vitl-normal/`                                           |
| [ViTMatte-S](models/vitmatte.md) checkpoint                       | `huggingface.co/hustvl/vitmatte-small-composition-1k/`                                   |
| ViTMatte-S GGUF                                                   | `huggingface.co/shiwano/vitmatte-gguf/`                                                  |
| [BEN2](models/ben2.md)                                            | `huggingface.co/PramaLLC/BEN2/`                                                          |
| [BiRefNet](models/birefnet.md)                                    | `huggingface.co/ZhengPeng7/{BiRefNet,BiRefNet_lite}/`                                    |
| BiRefNet-matting checkpoint                                       | `huggingface.co/ZhengPeng7/BiRefNet-matting/`                                            |
| BiRefNet-matting GGUF                                             | `huggingface.co/shiwano/birefnet-gguf/`                                                  |
| [Anyline](models/anyline.md) checkpoint                           | `huggingface.co/TheMistoAI/MistoLine/Anyline/`                                           |
| Anyline GGUF                                                      | `huggingface.co/shiwano/anyline-gguf/`                                                   |
| [NAFNet](models/nafnet.md) checkpoints                            | `huggingface.co/nyanko7/nafnet-models/`                                                  |
| NAFNet GGUF                                                       | `huggingface.co/shiwano/nafnet-gguf/`                                                    |
| [Real-CUGAN](models/real_cugan.md) checkpoints                    | `github.com/bilibili/ailab/Real-CUGAN/updated_weights/`                                  |
| Real-CUGAN GGUF                                                   | `huggingface.co/shiwano/real-cugan-gguf/`                                                |
| [Real-ESRGAN](models/realesrgan.md) checkpoints                   | `github.com/xinntao/Real-ESRGAN/<release>/`                                              |
| Real-ESRGAN GGUF                                                  | `huggingface.co/shiwano/realesrgan-gguf/`                                                |
| [SAM 3](models/sam3.md) checkpoint                                | `huggingface.co/facebook/sam3/`                                                          |
| [SAM 3.1](models/sam3.md) checkpoint                              | `huggingface.co/facebook/sam3.1/`                                                        |
| SAM 3 / 3.1 GGUF                                                  | `huggingface.co/shiwano/sam3-gguf/`                                                      |
| [SAM 2.1 Tiny](models/sam2_1.md) checkpoint                       | `huggingface.co/facebook/sam2.1-hiera-tiny/`                                             |
| SAM 2.1 Hiera Tiny GGUF                                           | `huggingface.co/shiwano/sam2-gguf/`                                                      |
| [SAM ViT-B](models/sam.md)                                        | `huggingface.co/facebook/sam-vit-base/`                                                  |
| [LaMa](models/lama.md)                                            | `huggingface.co/smartywu/big-lama/` with `big-lama/models/best.ckpt` inside              |
| [DINOv2 Small](models/dinov2.md) checkpoint                       | `huggingface.co/facebook/dinov2-small/`                                                  |
| DINOv2 Small GGUF                                                 | `huggingface.co/shiwano/dinov2-gguf/`                                                    |
| [SigLIP 2](models/siglip2.md)                                     | `huggingface.co/google/siglip2-base-patch16-256/`                                        |

### MoGe-2

```sh
python tests/compare_moge.py input.png --cli build/cpu/imaging-cli --tokens 1200 --trace
```

`--trace` compares preprocessing, encoder, and head outputs. It requires `test-trace` alongside the CLI. The comparison saves reference outputs, SHA-256 hashes, and settings under `tests/reference/`.

### MoGe-3

Use `.venv-moge3/` with CUDA-enabled PyTorch and the [upstream dependencies](https://github.com/microsoft/MoGe/blob/7ff472ddecc2f05fa2efc5396337b3e0de5f7247/pyproject.toml), including FlexGEMM. The reference uses CUDA for refinement even when testing the CPU backend. Use `--trace` only with `--refine-steps 0` for MoGe-3.

```sh
python tests/compare_moge.py input.png --moge-3 --cli build/cpu/imaging-cli --refine-steps 0 --trace
python tests/compare_moge.py input.png --moge-3 --cli build/cuda/imaging-cli --backend cuda
```

### Depth Anything 3

Under `../ggen/models/huggingface.co/`, save `config.json` and `model.safetensors` in each of `depth-anything/DA3-SMALL/` and `depth-anything/DA3-BASE/`. Put the F32 and F16 GGUF files in `shiwano/depth-anything-gguf/`.

```sh
python tests/compare_depth_anything3.py input.png --cli build/cpu/imaging-cli
python tests/compare_depth_anything3.py input.png --cli build/cuda/imaging-cli --backend cuda
```

For `video.reconstruct`, use `depth-anything-3-small-video-{f32,f16}.gguf` in the same directory. The comparison uses seven lossless crops of a textured plane, PyTorch with `ref_view_strategy="first"` and windows of 2, 3 and 4 frames. It checks depth, K, world-to-camera poses and point reprojection. See [trajectory metrics](backends.md#videoreconstruct).

```sh
python tests/compare_reconstruction.py tests/upstream/moge/example_images/02_Office.jpg --cli build/cpu/imaging-cli
python tests/compare_reconstruction.py tests/upstream/moge/example_images/02_Office.jpg --cli build/cuda/imaging-cli --backend cuda --f16 --benchmark
```

### ViTMatte-S

Save `model.safetensors`, `config.json` and `preprocessor_config.json` from [6a58ad7](https://huggingface.co/hustvl/vitmatte-small-composition-1k/tree/6a58ad7646403c1df626fbd746900aec7361ea1d). The test compares binary mask conversion with an explicit trimap and checks unknown alpha against Transformers.

```sh
python tests/compare_vitmatte.py input.png --cli build/cpu/imaging-cli
python tests/compare_vitmatte.py input.png --cli build/cuda/imaging-cli --backend cuda --input-size 1024 --f16
```

### BEN2

```sh
python tests/compare_ben2.py input.png --cli build/cpu/imaging-cli --input-size 512
python tests/compare_ben2.py input.png --cli build/cuda/imaging-cli --backend cuda
```

### BiRefNet

```sh
python tests/compare_birefnet.py input.png --cli build/cpu/imaging-cli
python tests/compare_birefnet.py input.png --cli build/cuda/imaging-cli --backend cuda --standard
python tests/compare_birefnet.py input.png --cli build/cuda/imaging-cli --backend cuda --matting --f16
```

### SAM 2.1 video

Use ffmpeg and ffprobe with the pinned SAM 2 checkout. The comparison uses the 200 frames of `notebooks/videos/bedroom.mp4` and PyTorch `track_step` with postprocessing disabled. It reports mask IoU across occlusion, reappearance and a box restart at frame 120. Use `--frames N` for a prefix.

```sh
python tests/compare_sam2_video.py --backend cuda
python tests/compare_sam2_video.py --backend cuda --f16
python tests/benchmark.py tests/upstream/sam2/notebooks/videos/bedroom.mp4 --backend cuda --model sam2.1-hiera-tiny-video --runs 200
```

### MatAnyone2

Place `config.json` and `model.safetensors` in `../ggen/models/huggingface.co/PeiqingYang/MatAnyone2/` and [convert](models/matanyone2.md#convert-weights) both precisions into `../ggen/models/huggingface.co/shiwano/matanyone2-gguf/`.

```sh
python tests/compare_matanyone2.py --backend cpu --frames 30
python tests/compare_matanyone2.py --backend cuda --frames 30 --f16
python tests/evaluate_video_matte.py --backend cuda --track-id 0
```

The comparison uses seven frames by default. The [pipeline evaluation](backends.md#videomatte) also needs SAM 2.1 Tiny video, SAM 3.1 video, ViTMatte-S and BiRefNet Matting F16 plus RAFT Small F32. It writes alpha arrays and black and white composites to `tests/reference/video_matte/<backend>/`.

### FastDVDnet

Check out [FastDVDnet](https://github.com/m-tassano/fastdvdnet/tree/c8fdf6182a0340e89dd18f5df25b47337cbede6f) under `tests/upstream/fastdvdnet/`. Place `model_clipped_noise.pth` in `../ggen/models/github.com/m-tassano/fastdvdnet/` and [convert](models/fastdvdnet.md#convert-weights) both precisions under `../ggen/models/huggingface.co/shiwano/fastdvdnet-gguf/`. Use PyTorch, Pillow, NumPy, ffmpeg and ffprobe.

```sh
python tests/compare_fastdvdnet.py tests/upstream/moge/example_images/02_Office.jpg --backend cpu
python tests/compare_fastdvdnet.py tests/upstream/moge/example_images/02_Office.jpg --backend cuda --f16
```

The comparison uses 1, 2, 4 and 7 lossless FFV1 frames and an 805 × 17 tile test. Add `--quality` with scikit-image and both F32 NAFNet SIDD models under `../ggen/models/huggingface.co/shiwano/nafnet-gguf/` for [denoising metrics](backends.md#videodenoise).

### Video inpainting

Use [the converter](models/fgt.md#convert-weights) with the checkpoints and both configuration YAML files under `../ggen/models/huggingface.co/hitachinsk/FGT/`. Store `fgt-lafc-{f32,f16}.gguf` under `../ggen/models/huggingface.co/shiwano/fgt-gguf/`. Check out [FGT at b6b01e3](https://github.com/hitachinsk/FGT/tree/b6b01e3fc82931e050cf4d7062f3879f70677bad) under `tests/upstream/FGT/`. Install PyTorch, PyYAML, NumPy, Pillow and FFmpeg.

```sh
python tests/compare_fgt.py --backend cpu
python tests/compare_fgt.py --backend cuda --f16
python tests/benchmark.py first.png --backend cuda --model fgt-lafc
build/cuda/test-session models/fgt-lafc-f16.gguf cuda 0 models/raft-small-f16.gguf
build/cuda/test-session models/big-lama-f16.gguf cuda 0 models/raft-small-f16.gguf
```

The comparison runs LAFC and FGT separately on three 120 × 48 frames and checks single-frame completion and overwrite protection through the CLI. The session checks exercise padded strides, chunk splits, cancellation, model reloads, empty masks and result lifetime. For FGT, they also check that a static background behind a moving mask is restored at the original resolution.

### RAFT

Use FFmpeg and the pinned MoGe and SAM 2 checkouts. The comparison checks the central median displacement of identical and translated Office images (257 × 145, 24-pixel border excluded). It measures full-frame mean endpoint error against Torchvision for both pairs and three consecutive pairs from `01_dog.mp4` (256 × 144).

```sh
.venv/bin/python tests/compare_raft.py
.venv/bin/python tests/compare_raft.py --backend cuda --f16
.venv/bin/python tests/benchmark.py first.png --backend cuda --model raft-small
```

### SEA-RAFT

Use the [RAFT](#raft) pairs with the pinned SEA-RAFT checkout, SciPy, huggingface_hub and safetensors. Compare the final full-resolution flow against PyTorch with `--sea s`, `--sea m` or `--sea l` (M with 12 updates).

```sh
.venv/bin/python tests/compare_raft.py --sea s
.venv/bin/python tests/compare_raft.py --sea l --backend cuda --f16
.venv/bin/python tests/benchmark.py first.png --backend cuda --model sea-raft-s --model sea-raft-m
build/cuda/test-session models/sea-raft-m-f32.gguf cuda
build/cuda/test-session models/fgt-lafc-f32.gguf cuda 0 models/sea-raft-s-f32.gguf
```

### RIFE

Install FFmpeg and ffprobe. Keep the extracted [4.26 checkpoint and Python files](models/rife.md#convert-weights) together. The comparison checks a static pair, panning, occlusion, fast motion, two cuts, fractional fps, PTS, frame count and duration. It restores four odd frames from the first nine frames of the SAM 2 demo `01_dog.mp4` at 256 × 144 and reports RGB8 PSNR and error against PyTorch.

```sh
.venv/bin/python tests/compare_rife.py tests/upstream/moge/example_images/02_Office.jpg
.venv/bin/python tests/compare_rife.py tests/upstream/moge/example_images/02_Office.jpg --backend cuda --f16
```

### Video Depth Anything Small

Install FFmpeg and [convert the checkpoint](models/video_depth_anything.md#convert-weights). The comparison uses 5, 25 and 55 lossless RGB frames with a moving patch over a fixed background. It measures mean absolute differences between adjacent maps in the static top 55 rows and across each eight-frame blend, including both edges. Add `--metric` for Metric Small, `--streaming` to compare the upstream causal model or `--input-size 518` for the default inference resolution.

```sh
.venv/bin/python tests/compare_video_depth_anything.py tests/upstream/moge/example_images/02_Office.jpg
.venv/bin/python tests/compare_video_depth_anything.py tests/upstream/moge/example_images/02_Office.jpg --metric
```

For metric MAE and AbsRel, extract [Open3D SampleRedwoodRGBDImages](https://github.com/isl-org/open3d_downloads/releases/download/20220301-data/SampleRedwoodRGBDImages.zip) into `tests/reference/redwood/`. The comparison uses all five RGB-D pairs, skips zero depth and converts millimeters to meters without fitting scale or shift.

```sh
.venv/bin/python tests/compare_video_depth_anything.py --metric --redwood tests/reference/redwood --backend cuda --input-size 518
```

### TransNet V2

Install FFmpeg and [convert the checkpoint](models/transnetv2.md#convert-weights). The comparison covers a static clip, a seven-frame clip, hard cuts and a fade across the 50-frame stride. Add `--search` to rank shot midpoints with SigLIP 2 and save thumbnails and `search.json` under `tests/reference/`. This requires `huggingface.co/shiwano/siglip-gguf/siglip2-base-patch16-256-f16.gguf`.

```sh
.venv/bin/python tests/compare_transnetv2.py tests/upstream/moge/example_images/02_Office.jpg --search
```

### ByteTrack

Use the Python 3.14 reference environment and `make setup-references`. Compare identical detections with the upstream tracker per class for crossing, occlusion, empty frames, exit, overlapping classes and threshold boundaries. Check IDs and filtered boxes per frame and byte equality across reset, session recreation and model reload.

```sh
.venv/bin/python tests/compare_bytetrack.py --backend cpu
.venv/bin/python tests/compare_bytetrack.py --backend cuda --f16
```

### TOPIQ-NR

Use the [KonIQ checkpoint and GGUF files](models/topiq.md#conversion). The [external reference](https://github.com/chaofengc/IQA-PyTorch/tree/0fdf6d5b12b2e536e81331b2aa066ccb02db3d9c) has [non-commercial terms](../licenses/IQA-PyTorch.txt).

```sh
python tests/compare_topiq.py tests/upstream/moge/example_images/02_Office.jpg --backend cpu --degradations
python tests/compare_topiq.py tests/upstream/moge/example_images/02_Office.jpg --backend cuda --f16
```

The script passes the same decoded RGB pixels to CFANet and the CLI. It saves scores and absolute errors under `tests/reference/topiq-*`. `--degradations` adds a 321 × 213 copy and three levels each of blur, noise and JPEG compression. For multiple inputs it reports how many ranks differ from PyTorch. The limit is 0.0001 for CPU F32 and 0.002 for F16 and GPU runs.

### SwinIR

Use all four colorCAR checkpoints and the NAFNet SIDD width32 F32 GGUF. The script resizes each image to 127 × 91, encodes JPEG at qualities 10, 20, 30 and 40 with OpenCV and passes identical decoded pixels to PyTorch and the CLI. It checks RGB8 errors across the image and at 7 × 7 window edges. JPEG20 also covers two-stage padding on a 14 × 2 input. See [restoration metrics](backends.md#swinir).

```sh
python tests/compare_swinir.py tests/upstream/moge/example_images/02_Office.jpg tests/upstream/moge/example_images/08_CatGirl.png --backend cuda
```

### DDColor Tiny

Download `config.json` and `pytorch_model.bin` from [ddcolor_paper_tiny](https://huggingface.co/piddnad/ddcolor_paper_tiny/tree/cf9fd99c1d7472689ec7413441c1b799a51866a3).

```sh
python tests/compare_ddcolor.py tests/upstream/moge/example_images/05_Mountain.jpg --backend cpu
python tests/compare_ddcolor.py "tests/upstream/DDColor/assets/test_images/Audrey Hepburn.jpg" --backend cuda --f16
```

The script converts each input to grayscale and compares the CLI with the upstream PyTorch `ColorizationPipeline`. Mean ΔE76 must be below 1 and the 99th percentile below 5. It reports mean absolute L* change from the input and mean a*b* distance from the reference within two pixels of Canny edges (thresholds 80 and 160). Inputs and outputs are saved under `tests/reference/ddcolor-*`.

### RTMPose-m

Use the [WholeBody checkpoint](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.pth) and `rtmpose-m-256-{f32,f16}.gguf`. Follow the [DWPose-L](#dwpose-l) OpenCV version guidance. For optional `--onnx` verification, extract `end2end.onnx` from the [official export](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.zip) beside the checkpoint and rename it to `rtmpose-m_simcc-ucoco_dw-ucoco_270e-256x192-c8b76419_20230728.onnx`.

```sh
.venv/bin/python tests/compare_dwpose.py input.jpg --rtmpose --backend cpu
.venv/bin/python tests/compare_dwpose.py input.jpg --rtmpose --backend cuda --f16
```

The comparison covers full-frame and central crops, all scores, visible coordinates and the rendered image dimensions. It reports separate face and hand errors for reference scores above 0.3.

### RTMW-L

Use [model.safetensors](https://huggingface.co/akore/rtmw-l-384x288/tree/b9c6ee33a186e3becb1ca8c2ed596bb22d14b1a4) and `rtmw-l-384-{f32,f16}.gguf`. Use the [DWPose comparison](#dwpose-l) with `--rtmw` for the RTMW neck, two-resolution head and normalized scores.

```sh
.venv/bin/python tests/compare_dwpose.py input.jpg --rtmw --backend cpu
.venv/bin/python tests/compare_dwpose.py input.jpg --rtmw --backend cuda --f16
```

### DWPose-L

Use [dw-ll_ucoco_384.pth](https://huggingface.co/yzd-v/DWPose/tree/1a7144101628d69ee7a3768d1ee3a094070dc388) and `dwpose-l-384-{f32,f16}.gguf`. The script compares scores and visible keypoint coordinates against PyTorch for the full image and a central box. Add `--onnx` with `dw-ll_ucoco_384.onnx` beside the checkpoint to compare SimCC outputs with the upstream export. The C++ affine sampler matches OpenCV 4.12. OpenCV 5.1 uses different interpolation rounding. For the [reported measurements](backends.md#dwpose-l), install `opencv-python-headless==4.12.0.88` in a separate reference environment.

```sh
.venv/bin/python tests/compare_dwpose.py input.jpg --backend cpu
.venv/bin/python tests/compare_dwpose.py input.jpg --backend cuda --f16
```

### MediaPipe Face Landmarker

Use `face_landmarker.task` and `mediapipe-face-landmarker-{f32,f16}.gguf`. Install the [reference dependencies](../tests/requirements-face-landmarker.txt) in a separate Python 3.12 environment (`.venv-face-landmarker/`, override with `--face-landmarker-python` in `regression.py`). The five cases cover a blank image and scikit-image's astronaut at full size, in portrait and landscape crops and rotated 27 degrees. The test compares all coordinates and named coefficients with MediaPipe IMAGE mode and checks the mixer separately with PyTorch on the CLI landmarks.

```sh
.venv-face-landmarker/bin/python tests/compare_face_landmarker.py --backend cpu
.venv-face-landmarker/bin/python tests/compare_face_landmarker.py --backend cuda --f16
```

### YuNet

```sh
python tests/compare_yunet.py --backend cpu
python tests/compare_yunet.py --backend cuda --f16
```

The comparison decodes the ONNX heads with PyTorch, applies OpenCV NMS and checks against `FaceDetectorYN` 5.1.0. Cases include a blank image, scikit-image's astronaut, a mirrored pair and a crop at the left edge at three scales. The CLI must match face counts with one-to-one box IoU > 0.99, landmark distance < 0.25 px and absolute score error < 0.005. Results are saved under `tests/reference/yunet/`.

### RF-DETR Nano

Save `config.json` and `model.safetensors` from [9f20157](https://huggingface.co/Roboflow/rf-detr-nano/tree/9f201577d9415f0378084748d27e68586e6b3600). Use the Nix development shell (Python 3.14, PyTorch 2.12 and NumPy) with a separate environment for Transformers 5.

```sh
python -m venv --without-pip --system-site-packages .venv-rf-detr
uv pip install --python .venv-rf-detr/bin/python pillow transformers==5.9.0 tokenizers==0.22.2 safetensors
.venv-rf-detr/bin/python tests/compare_rf_detr.py input.jpg --backend cpu
.venv-rf-detr/bin/python tests/compare_rf_detr.py input.jpg --backend cuda --f16 --sam
```

The test compares detection counts, COCO class IDs, integer box edges and scores above 0.5. `--sam` runs SAM ViT-B on each box and saves distinct, nonempty masks. Use `tests/regression.py --rf-detr-python PATH` to select another interpreter for this comparison.

### Anyline

```sh
python tests/compare_anyline.py input.png --backend cpu
python tests/compare_anyline.py input.png --backend cuda --f16
```

The reference runs TEDDetector and LineartStandardDetector from comfyui_controlnet_aux with MTEED.pth. With scikit-image 0.26, `max_size=35` removes components smaller than 36 voxels across the three channels. The comparison reports GRAY8 MAE and the fractions of all pixels missing or added at a threshold of 128. Use `--input-size` to change the short side.

### NAFNet

Compare all four checkpoints with PyTorch on a 405 × 389 image. `--large` compares CUDA F16 and F32 at 1280 × 768 and 1920 × 1080 using noisy and motion-blurred inputs.

```sh
python tests/test_nafnet.py build/cpu/imaging-cli cpu build/cpu/test-session --real input.png
python tests/test_nafnet.py build/cuda/imaging-cli cuda build/cuda/test-session --real input.png --f16
python tests/test_nafnet.py build/cuda/imaging-cli cuda build/cuda/test-session --real input.png --large
```

### Real-CUGAN

Compare both conservative checkpoints with untiled PyTorch at 81 × 63 and 257 × 259. The larger case checks eight-pixel strips across both tile boundaries.

```sh
python tests/compare_real_cugan.py input.png --backend cpu
python tests/compare_real_cugan.py input.png --backend cuda
```

### Real-ESRGAN

Compare all five checkpoints against untiled PyTorch output. The test checks RGB8 dimensions, tile seams and image edges.

```sh
python tests/test_realesrgan.py build/cpu/imaging-cli cpu build/cpu/test-session --real
python tests/test_realesrgan.py build/cuda/imaging-cli cuda build/cuda/test-session --real --f16
```

### DINOv2 Small

Keep `config.json` and `preprocessor_config.json` beside `model.safetensors`. Use `--retrieval video` for four frames from each SAM 2 demo video or `--retrieval photos` for the MoGe examples and two Depth Anything 3 views of the same scene. Each gallery includes the input image. The script excludes self-matches and prints the top three neighbors for PyTorch, DINOv2 and SigLIP 2. Both GGUF models use the same precision.

```sh
python tests/compare_dinov2.py input.png --cli build/cpu/imaging-cli
python tests/compare_dinov2.py tests/upstream/moge/example_images/02_Office.jpg --cli build/cuda/imaging-cli --backend cuda --f16 --retrieval video
```

### SAM 3

Use the Transformers 5.9.0 environment from the RF-DETR comparison. Keep `config.json` and `tokenizer.json` beside `model.safetensors` (SAM 3, default) or `sam3.1_multiplex.pt` (SAM 3.1). Use `--model sam3.1` for the latter with either script or the benchmark. The default comparison requires a chair detection. Repeat `--text` for additional prompts. For SAM 3.1 the test verifies the detector against a digest of independently extracted tensors, checks descending scores and matches instances one-to-one by score, box and mask IoU.

```sh
.venv-rf-detr/bin/python tests/compare_sam3_tokens.py build/cuda/test-trace
.venv-rf-detr/bin/python tests/compare_sam3.py tests/upstream/moge/example_images/02_Office.jpg --backend cuda --f16
.venv-rf-detr/bin/python tests/compare_sam3.py tests/upstream/moge/example_images/03_Traffic.jpg --model sam3.1 --backend cuda --f16 --text car
```

### SAM 3.1 Object Multiplex

Generate RGB lossless fixtures and references with the upstream environment below. Compare the CLI in both precisions. Use `--case 1`, `16`, `17` or `change` to select a clip. The last clip adds a seventeenth car, occludes and restores a car, and removes another. The comparison checks frame order, unique IDs, binary masks and initial scores. It fixes a one-to-one ID mapping at first appearance. It reports residual predictions for the removed car separately and checks all visible objects. For a nonempty session test, pass the first three decoded RGB24 frames from `1.mkv` as a raw file after the device index. Use `--batch` and `--history` to vary grounding and retained frames. Add `--measure` on Linux for peak RSS and CUDA device memory.

```sh
PYTHONPATH=tests/upstream/sam3 python tests/compare_sam3_video.py --reference
python tests/compare_sam3_video.py --backend cuda
python tests/compare_sam3_video.py --backend cuda --f16
ffmpeg -i tests/reference/sam3.1-video/1.mkv -frames:v 3 -pix_fmt rgb24 -f rawvideo tests/reference/sam3.1-video/1.rgb
build/cuda/test-session ../ggen/models/huggingface.co/shiwano/sam3-gguf/sam3.1-video-f16.gguf cuda 0 tests/reference/sam3.1-video/1.rgb
ffmpeg -i tests/reference/sam3.1-video/17.mkv -frames:v 3 -pix_fmt rgb24 -f rawvideo tests/reference/sam3.1-video/17.rgb
build/cuda/test-session ../ggen/models/huggingface.co/shiwano/sam3-gguf/sam3.1-video-f16.gguf cuda 0 tests/reference/sam3.1-video/17.rgb 17
```

This CUDA benchmark runs the [upstream PyTorch predictor](https://github.com/facebookresearch/sam3/tree/8a0d491a3db545df8ef4a72893a01dbb5de8a33d) only. Put that revision in `tests/upstream/sam3`, including `assets/videos/0001`, and keep the MoGe image used above. Use the SAM 3.1 checkpoint from the table above, Python 3.12, CUDA PyTorch, torchvision, the upstream dependencies, `setuptools<81`, einops, OpenCV, decord and pycocotools.

```sh
PYTHONPATH=tests/upstream/sam3 python tests/benchmark_sam3_multiplex.py
```

After warm-up, the script runs three trials per car count on synthetic 32-frame clips and varies grounding batch size on the first 32 and 64 frames of `0001` with the prompt `person`. Each JSON record reports the range of output counts, distinct IDs and final bucket count. Times start after `init_state`. `prompt_ms` and `first_ms` measure time to the prompt result and first propagated result. FPS includes both prompt and propagation. Peak and final PyTorch CUDA allocations include weights and input frames.

On an RTX 5090 with PyTorch 2.13.0+cu130, BF16 autocast, eager execution and FA3 disabled, the 1008×1008 clips gave these medians. The object limit was 32, with 16 slots per bucket. Grounding and postprocessing used batches of 16 frames. All trials returned the requested number of distinct IDs and the same count per frame. Latency varied non-monotonically across trials and object counts.

| Cars | Final buckets | Prompt (ms) | First propagated (ms) | Propagation (ms/frame) |   FPS | Peak (MiB) | End (MiB) |
| ---: | ------------: | ----------: | --------------------: | ---------------------: | ----: | ---------: | --------: |
|    1 |             1 |       220.4 |                3131.7 |                  92.53 | 10.05 |      20969 |     10397 |
|    8 |             1 |       392.0 |                4799.5 |                 146.35 |  6.41 |      21120 |     10700 |
|   16 |             1 |       355.1 |                4675.7 |                 141.05 |  6.57 |      21290 |     11045 |
|   17 |             2 |       268.9 |                3807.5 |                 115.06 |  8.05 |      21355 |     11173 |
|   32 |             2 |       278.4 |                3984.4 |                 123.31 |  7.54 |      21676 |     11817 |

On the 1280×720 clip, each grounding batch size ran in a separate process with a 32-frame warm-up. Both returned four distinct IDs. The 15-frame hotstart buffer and 16-frame postprocessing batch delay the first propagated output until frame index 29. The last batch uses `is_last_batch=True` to flush pending frames.

| Grounding batch | Frames | IDs/frame | First propagated (ms) |   FPS | Peak (MiB) | End (MiB) |
| --------------: | -----: | --------: | --------------------: | ----: | ---------: | --------: |
|              16 |     32 |         4 |                3112.6 | 10.08 |      21032 |     10526 |
|              16 |     64 |       3–4 |                3105.0 | 10.28 |      21631 |     11123 |
|               1 |     32 |         4 |                3690.3 |  8.12 |       5902 |      5242 |
|               1 |     64 |       3–4 |                3642.2 |  8.35 |       6503 |      5844 |

### SAM, LaMa, and SigLIP 2

Use `--model sam2` for SAM 2.1 Tiny with `sam2.1_hiera_tiny.pt`. Place `config.json` beside each SAM ViT-B and SigLIP 2 checkpoint. For SigLIP 2, keep `tokenizer.json` and `tokenizer_config.json` beside the checkpoint and `test-trace` beside the CLI. The LaMa comparison uses the original checkpoint and PyTorch's `torch.fft`.

```sh
python tests/compare_vision.py input.png --cli build/cpu/imaging-cli
python tests/compare_vision.py input.png --cli build/cuda/imaging-cli --backend cuda --f16 --model sam
python tests/compare_vision.py input.png --cli build/cuda/imaging-cli --backend cuda --f16 --model sam2
```

### CoTracker3 offline

Use `make setup-references` for the pinned [CoTrackerPredictor](https://github.com/facebookresearch/co-tracker/tree/82e02e8029753ad4ef13cf06be7f4fc5facdda4d). The reference model and weights are for noncommercial use.

```sh
OMP_NUM_THREADS=8 python tests/compare_cotracker3.py --generate
python tests/compare_cotracker3.py --backend cpu
python tests/compare_cotracker3.py --backend cuda --f16
```

Generation saves a 25-frame occlusion clip, ten frames from `apple.mp4` at 321 × 193 and reference tracks under `tests/reference/cotracker3/`. In the first clip, the moving point passes behind an occluder. The second point stays on the background. The comparison requires exact initial points and visibility, mean EPE below 0.1 px and maximum EPE below 0.5 px after frame zero. The regression suite uses the saved reference when present.

### GIT-base

Use Transformers 4.57.3, PyTorch, Pillow, NumPy, FFmpeg and ffprobe. Keep the checkpoint JSON files and `vocab.txt` beside each `pytorch_model.bin`. Run `make setup-references` for the Office image and VideoPrism drumming clip.

```sh
image=tests/upstream/moge/example_images/02_Office.jpg
OMP_NUM_THREADS=8 python tests/compare_git.py "$image" --reference
python tests/compare_git.py "$image" --backend cuda --f16
```

The script checks exact caption equality against greedy PyTorch generation. It stores references in `tests/reference/git/`. Use `--variant coco` or `--variant vatex` to test one checkpoint.

### VideoMAE Base Kinetics-400

Keep `config.json` and `preprocessor_config.json` beside `model.safetensors` from the [checkpoint](models/videomae.md#convert-weights). Save [eating_spaghetti.mp4](https://huggingface.co/datasets/nielsr/video-demo/resolve/657fbe79a427948714ba0f45f454a494d346f75e/eating_spaghetti.mp4) under `tests/reference/videomae/`. The published results use Transformers 4.57.6.

```sh
OMP_NUM_THREADS=8 python tests/compare_videomae.py --generate
python tests/compare_videomae.py --backend cpu
python tests/compare_videomae.py --backend cuda --f16
```

Generation saves a second clip with 11 frames at 117 × 181 and PyTorch probabilities for both clips. The short clip samples frames 0, 4 and 8, then repeats frame 8. The comparison checks all 400 labels, probability sums, descending order, exact top-three IDs and maximum absolute probability error below 0.005. The regression suite uses the saved references when present. The benchmark uses the VideoPrism drumming clip.

### VideoPrism-LvT-B

Save the [checkpoint and tokenizer](models/videoprism.md#convert-weights) as `flax_lvt_base_f16r288_repeated.npz` and `sentencepiece.model`. Use Python 3.12 with `tests/upstream/videoprism/requirements.txt` for JAX/Flax reference generation.

```sh
python tests/compare_videoprism.py --generate
python tests/compare_videoprism.py --backend cpu
python tests/compare_videoprism.py --backend cuda --f16
```

Generation saves RGB8 frames from the upstream drumming clip and embeddings for the clip and six prompts under `tests/reference/videoprism/`. Comparisons use FFV1 and check the unit norm, cosine similarity above 0.9999 and maximum absolute error below 0.002. The regression suite includes this case when the reference is present. The benchmark uses the original 100-frame MP4.

## Regression suite and benchmarks

Prepare all checkpoints and reference code above. Use `--dry-run` to list commands and missing optional inputs. The suite runs DA3 image comparisons at both precisions and uses `.venv-moge3/bin/python` for MoGe-3 when available. Override that interpreter with `--moge3-python PATH`. The suite checks BEN2 with and without foreground refinement at 512 px, all three BiRefNet variants at 1024 px, and Real-ESRGAN tile boundaries with a fixed random seed.

```sh
image=tests/upstream/moge/example_images/02_Office.jpg
python tests/regression.py "$image" --backend cpu
python tests/regression.py "$image" --backend cuda --f16
python tests/benchmark.py "$image" --backend cuda --runs 10
```

On Linux, `benchmark.py` measures both F32 and F16. Use `--model ben2-base` to select a model. The script records [CLI timings](cli.md#benchmark), weight and workspace sizes, and samples process VmHWM every 20 ms. For CUDA it also samples total GPU 0 memory use with `nvidia-smi`.

See [backend results](backends.md) for measurements and comparison settings.

## CUDA memory after unload

Use a [shared library](building.md#shared-library-for-embedding) built with CUDA. Pass one or more GGUF paths in load order.

```sh
python tests/measure_vram.py build/shared/libimaging.so models/depth-anything-3-small-f32.gguf models/moge-2-vitl-normal-f32.gguf
```

For ViTMatte, the script generates a trimap from a binary mask with `trimap_radius=5`.

The script retains the primary CUDA context on device 0 and takes a baseline before creating a session. It loads each GGUF twice in the same process, runs one 263 × 173 RGB8 input per load, then frees all imaging handles. It synchronizes the device before reading `cuMemGetInfo`. The script also samples `nvidia-smi` on GPU 0. Run it with the default CUDA device ordering and no other GPU workloads.

| Field                    | Measurement in MiB                                                               |
| ------------------------ | -------------------------------------------------------------------------------- |
| `startup_delta_mib`      | Device use after context initialization minus use before library load            |
| `active_delta_mib`       | Driver memory use after inference, relative to the initialized context           |
| `unloaded_delta_mib`     | Driver memory use after freeing all handles, relative to the initialized context |
| `smi_unloaded_delta_mib` | The same unload comparison using `nvidia-smi`                                    |
