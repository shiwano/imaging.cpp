# Backend results

See [Building](building.md) for platform setup and [Testing](testing.md) for the comparison scripts. Measurements use F32 GGUF unless marked otherwise. Paired values are F32 / F16.

## Shared library exports

The Linux CPU and CUDA builds exported all 55 public functions in `imaging.h` with ABI 1.0.10. The earlier [embedding build](building.md#shared-library-for-embedding) exported 38 functions on Linux and Windows for CPU, CUDA, ROCm and Vulkan. CUDA used `75-real;80-real;86-real;89-real;90-real;100-real;120` with CUDA 12.9 on Linux and CUDA 13.2 with MSVC 14.44 on Windows. ROCm targeted `gfx1151`.

## Session lifecycle

[Session checks](testing.md#session-checks) covered 11 checkpoints in F32 and F16. For each configuration, all result buffers matched byte for byte on reuse, after recreating the session, and after freeing and reloading both model and session. Each comparison kept the input, backend, device, precision, build, and thread count fixed.

| Platform     | Backend | Device            | Passed |
| ------------ | ------- | ----------------- | ------ |
| Linux (WSL2) | CPU     | Ryzen AI MAX+ 395 | 22/22  |
| Linux (WSL2) | CUDA    | RTX 5090          | 22/22  |
| Windows      | CUDA    | RTX 5090          | 22/22  |
| Windows      | ROCm    | Radeon 8060S      | 22/22  |
| Windows      | Vulkan  | Radeon 8060S      | 22/22  |
| Windows      | Vulkan  | RTX 5090          | 22/22  |

## CUDA memory after unload

[Measurement procedure](testing.md#cuda-memory-after-unload). WSL2, RTX 5090, device 0, 16 threads. Each of two runs used a fresh process and loaded all 19 checkpoints in [benchmark order](../tests/benchmark.py), twice in F16 then twice in F32 per checkpoint. CUDA initialization increased `nvidia-smi` usage by 495 MiB in both runs.

In both runs, `cuMemGetInfo` showed +2 MiB relative to the initialized baseline after unloads 1–6 (MoGe-2 F16, MoGe-2 F32 and MoGe-3 F16) and +4 MiB after unloads 7–76. Device-wide `nvidia-smi` deltas matched those values in the first run and ranged from +21 to +65 MiB in the second.

## video.segment

### SAM 3.1 Object Multiplex

[Reference comparison](testing.md#sam-31-object-multiplex), CUDA RTX 5090, 1008 × 1008 RGB8, `car`, 4 CPU threads, no CPU fallback. Each run used the same decoded frames as the upstream BF16 predictor. Values are F32 / F16.

| Cars                        | Frames | Mean visible mask IoU | Minimum visible mask IoU | Maximum score error |
| --------------------------- | -----: | --------------------: | -----------------------: | ------------------: |
| 1                           |      4 |     0.98508 / 0.98533 |        0.98404 / 0.98433 |   0.01306 / 0.01313 |
| 16                          |      4 |     0.98482 / 0.98483 |        0.96389 / 0.96389 |   0.00913 / 0.00930 |
| 17                          |      4 |     0.98728 / 0.98729 |        0.96813 / 0.96785 |   0.00571 / 0.00551 |
| 16 → 17, occlusion and exit |     18 |     0.98475 / 0.98475 |        0.94771 / 0.94799 |   0.00913 / 0.00930 |

The comparison pairs IDs by mask IoU at first appearance and keeps each pairing fixed. Numbers matched directly for 1 and 17 cars. Seven initial IDs differed for the clips starting with 16 cars. Neither precision switched visible identities. After one car exited at frame 10, both runs omitted three reference records and emitted one extra record for that car. Including the exited car, mean IoU across paired records was 0.98160 in both runs and minimum IoU was 0.0625. Both precisions passed CUDA session reuse, reload, cancellation and chunk checks. ROCm, Vulkan and Metal were untested.

The four-frame single-car F16 case used one cold run per setting with `--measure`. Times exclude loading, decoding and writing masks. Input RGB8 occupied 12,192,768 bytes and output masks occupied 4,064,256 bytes. Session weights used 1,768,770,176 bytes and graph workspace including the image cache used 1,866,850,944 bytes. RSS includes host weights, frame buffers and tracking history. VRAM is the device-wide peak.

| Grounding batch | History | Mean IoU | Time (ms) |   FPS | Peak RSS (KiB) | Peak VRAM (MiB) |
| --------------: | ------: | -------: | --------: | ----: | -------------: | --------------: |
|               1 |      16 |  0.98533 |   11217.9 | 0.357 |        2583156 |            4200 |
|               4 |      16 |  0.98533 |   11347.3 | 0.353 |        2590268 |            4200 |
|               1 |       2 |  0.98486 |   12087.5 | 0.331 |        2577852 |            4200 |

On the AVX-512 CPU build with four threads, the same four-frame F16 clip took 173.5 s (0.023 FPS), with 4,436,856 KiB peak RSS and mean mask IoU 0.98508.

### SAM 2.1 Hiera Tiny Video

[SAM 2.1 Hiera Tiny Video](models/sam2_1.md#video-tracking), 960 × 540 RGB8 frames from `bedroom.mp4`, point (230, 250) on frame 0. [Comparison](testing.md#sam-21-video) against PyTorch F32 on CUDA, with a new box (0, 164, 174, 412) on frame 120. Values are F32 / F16.

| CUDA frames           |     Mean mask IoU |       Minimum IoU |
| --------------------- | ----------------: | ----------------: |
| 0–39                  | 0.99967 / 0.99946 | 0.99809 / 0.99512 |
| 40–99, occlusion      | 0.99842 / 0.99849 | 0.98065 / 0.98871 |
| 100–119, reappearance | 0.97576 / 0.99284 | 0.74807 / 0.93828 |
| 120–199, new box      | 0.99960 / 0.99957 | 0.99200 / 0.99214 |
| All 200               | 0.99687 / 0.99855 | 0.74807 / 0.93828 |

The lowest CUDA scores were on frames 117 / 104. Mean IoU on the first three CPU frames was 0.99991 / 0.99984. On the first four Windows frames, ROCm scored 0.99993 / 0.99846, Vulkan on Radeon 0.99964 / 0.95979 and Vulkan on NVIDIA 0.99954 / 0.99954. Radeon Vulkan F16 scored 0.84181 on frame 3 in both runs.

Timing runs used only the initial point, 10 threads, CPU fallback off, fresh sessions, no warm-up and populated GPU driver caches. The first frame and mean of remaining frames measure `imaging_session_run`, excluding decoding and output encoding. Throughput includes the first frame. Other tests ran concurrently.

| Backend                             | Frames |          First ms |     Subsequent ms |           fps | Peak workspace MiB |
| ----------------------------------- | -----: | ----------------: | ----------------: | ------------: | -----------------: |
| WSL2 CPU, Ryzen AI MAX+ 395 AVX-512 |      4 | 2377.70 / 2180.81 | 3492.59 / 3188.41 |   0.31 / 0.34 |    395.89 / 353.52 |
| WSL2 CUDA, RTX 5090                 |    200 |   402.25 / 423.49 |     59.20 / 59.54 | 16.42 / 16.30 |    652.23 / 661.92 |
| Windows ROCm, Radeon 8060S          |      4 |   756.01 / 275.38 |   400.78 / 290.68 |   2.04 / 3.49 |    395.89 / 353.52 |
| Windows Vulkan, Radeon 8060S        |      4 |  1342.10 / 464.51 |   232.62 / 230.89 |   1.96 / 3.46 |    395.89 / 353.52 |
| Windows Vulkan, RTX 5090            |      4 |  1869.21 / 572.58 |   220.14 / 200.37 |   1.58 / 3.41 |    395.89 / 353.52 |

Peak process RSS was 611 / 531 MiB on CPU and 878 / 871 MiB on CUDA. Device-wide CUDA usage peaked at 2153 / 3137 MiB. In a separate 1,000-frame CUDA F16 run (five loops without reset), peak workspace was 661.92 MiB and sampled RSS high-water marks stayed at 898.34 MiB from frame 100 through 997. All five configurations passed reset, session recreation and model reload checks in both precisions. Metal was untested.

## video.matte

[MatAnyone2](models/matanyone2.md), five copies of `02_Office.jpg` at 161 × 113 with an elliptical initial mask. Linux, 10 threads, CPU fallback off. F32 / F16. The first frame includes initialization and ten refinement passes. The median covers three shots after one warm-up, excluding decode and output. RSS is process-wide and VRAM is device-wide.

| Device            | First frame ms |       Median ms |      Frames/s |    Weights MiB | Workspace MiB | Peak RSS MiB | Peak VRAM MiB |
| ----------------- | -------------: | --------------: | ------------: | -------------: | ------------: | -----------: | ------------: |
| Ryzen AI MAX+ 395 |    4073 / 5651 |     5616 / 7488 |   0.89 / 0.67 | 134.27 / 67.31 | 73.08 / 49.40 |    219 / 178 |             — |
| RTX 5090          |    5990 / 7397 | 172.16 / 189.21 | 29.04 / 26.43 | 134.15 / 67.19 | 73.08 / 73.08 |    793 / 787 |   1965 / 1279 |

F32 is recommended for lower median latency on both devices. A separate CUDA run measured 166.28 / 201.73 ms. F16 saves 66.96 MiB on disk and 23.68 MiB of CPU workspace. ROCm, Vulkan and Metal are untested.

Against PyTorch on all 30 frames of `test-sample1` at 161 × 113, alpha MAE was 0.0000060 / 0.0000090 on CPU and 0.0000229 / 0.0000214 on CUDA. Maximum absolute errors were 0.00488 / 0.00583 and 0.00747 / 0.00729 respectively. Both precisions passed session checks on both devices.

### Person matting comparison

[Evaluation script](../tests/evaluate_video_matte.py), CUDA. The first seven frames of `test-sample1` at 320 × 180 have horizontal offsets of 0, 0, −8, −48, hidden, 0 and 0 pixels. Frame 4 is solid gray. SAM 2.1 Tiny uses three positive points. SAM 3.1 tracks `person` (ID 0). MatAnyone2 uses only the initial mask. ViTMatte-S uses each SAM 3.1 mask with radius 6 at 512 px. Missing masks return zero and reset smoothing. RAFT Small warps the previous smoothed alpha into the current frame with weight 0.25. MatAnyone2 and RAFT use F32, the other models F16.

| Method                    | MAE vs BiRefNet | Visible frames only | Edge change | Hidden mean alpha | Return mean alpha |
| ------------------------- | --------------: | ------------------: | ----------: | ----------------: | ----------------: |
| SAM 2.1 + MatAnyone2      |         0.04972 |             0.00501 |     0.09062 |                 0 |           0.25488 |
| SAM 3.1 + MatAnyone2      |         0.04981 |             0.00512 |     0.09064 |                 0 |           0.25503 |
| SAM 3.1 + ViTMatte        |         0.04903 |             0.00420 |     0.09518 |                 0 |           0.25618 |
| SAM 3.1 + ViTMatte + RAFT |         0.04924 |             0.00445 |     0.08354 |                 0 |           0.25618 |
| BiRefNet Matting          |               — |                   — |     0.08741 |           0.31797 |           0.25372 |

MAE measures disagreement with per-frame BiRefNet Matting. Ground-truth alpha is unavailable. Edge change averages absolute alpha differences after compensating for the applied shifts, within the 5 × 5 morphological gradient of each method's previous alpha thresholded at 0.5. Pairs touching frame 4 are excluded.

On black and white backgrounds both MatAnyone2 runs retained loose hair and showed no second silhouette after the 40 px shift or reappearance. The lower edge of the cup was less distinct during the shift. BiRefNet produced a visible gray patch on the hidden frame.

## video.denoise

[FastDVDnet](models/fastdvdnet.md), five copies of `02_Office.jpg` resized to 161 × 113, five-frame window, sigma 30. Linux, 10 threads, CPU fallback off. F32 / F16. First frame includes graph preparation through the first restored frame. The median covers three full shots after one warm-up. Both exclude decoding and PNG output. Peak RSS covers the CLI process. VRAM is device-wide.

| Device            | First frame ms |     Median ms |        Frames/s | Weights MiB | Workspace MiB | Peak RSS MiB | Peak VRAM MiB |
| ----------------- | -------------: | ------------: | --------------: | ----------: | ------------: | -----------: | ------------: |
| Ryzen AI MAX+ 395 |     794 / 1190 |   3815 / 6124 |     1.31 / 0.82 | 9.47 / 4.75 | 71.99 / 58.71 |     91 / 132 |             — |
| RTX 5090          |    4018 / 1652 | 30.66 / 35.90 | 163.10 / 139.26 | 9.45 / 4.73 | 71.99 / 71.99 |    564 / 423 |   1152 / 1136 |

F32 is recommended for its lower median latency on both devices. F16 reduces the file from 9.45 to 4.73 MiB and saves 13.28 MiB of CPU workspace. ROCm, Vulkan and Metal are untested.

On the seven-frame clip below, RGB8 MAE against PyTorch was 0.00001 / 0.02452 on CPU and 0.02409 / 0.04646 on CUDA. Maximum absolute error was 1 for 1, 2, 4 and 7 frames. Both precisions passed CPU and CUDA session checks.

### Synthetic noise comparison

CUDA F32, seven 161 × 113 crops of `02_Office.jpg` moving right one pixel per frame. Each channel receives independent Gaussian noise (sigma 25, NumPy seed 42), rounded and clipped to RGB8. FastDVDnet receives the known sigma. NAFNet SIDD runs per frame. PSNR uses pooled RGB error, SSIM is averaged over frames. Detail error is the MAE of horizontal and vertical first differences against the clean sequence. Flicker is the mean absolute frame-to-frame change in restoration error over corresponding pixels. Both errors use RGB8 units.

| Method              | PSNR dB ↑ | SSIM ↑ | Detail error ↓ | Flicker ↓ |
| ------------------- | --------: | -----: | -------------: | --------: |
| Noisy input         |     20.58 | 0.6229 |          26.70 |     26.60 |
| NAFNet SIDD width32 |     23.73 | 0.8021 |          11.33 |      9.78 |
| NAFNet SIDD width64 |     20.48 | 0.7034 |          11.07 |      7.75 |
| FastDVDnet          |     29.14 | 0.9265 |           6.57 |      4.71 |

## video.inpaint

[FGT + LAFC](models/fgt.md) with RAFT Small, five copies of SAM 3 `truck.jpg` resized to 161 × 113, mask at (65, 40) through (96, 72), working size 168 × 120. Linux, 10 threads, CPU fallback off. First call and median of three subsequent runs exclude decoding, mask loading and PNG output. Memory includes both models. Workspace excludes host frame buffers and flow fields.

| Device            |      First ms |     Median ms |      Frames/s |    Weights MiB |   Workspace MiB |
| ----------------- | ------------: | ------------: | ------------: | -------------: | --------------: |
| Ryzen AI MAX+ 395 | 17057 / 22490 | 16798 / 22269 |   0.30 / 0.22 | 165.62 / 83.04 | 290.79 / 285.56 |
| RTX 5090          |   5110 / 6345 |     359 / 378 | 13.93 / 13.22 | 165.49 / 82.91 | 290.79 / 285.56 |

On a 16-frame 432 × 240 pan with a slowly moving truck, CUDA mask-region RGB8 MAE against the PyTorch pipeline with RAFT Small was 0.93 / 0.98 for LaMa with propagation. Pixels outside the dilated mask matched the input exactly. Both models passed CPU and CUDA session checks. ROCm, Vulkan and Metal are untested for this task.

On the first five frames of `01_dog.mp4` at 256 × 144, the mask covered a 24 × 32 rectangle at (60 + 28t, 54) for frame t starting at zero. Masked RGB8 MAE against the source on CUDA with F32 flow weights:

| Pipeline       | RAFT Small | SEA-RAFT S | SEA-RAFT M | SEA-RAFT L |
| -------------- | ---------: | ---------: | ---------: | ---------: |
| LaMa F16       |       4.49 |       4.38 |       4.34 |       4.35 |
| FGT + LAFC F32 |       4.78 |       5.09 |       5.14 |       5.15 |

## video.flow

[RAFT Small](models/raft.md), two identical RGB8 frames resized from `02_Office.jpg`, 12 updates, 10 threads, CPU fallback off. One pair produces one flow field. First and median timings cover `imaging_session_run`, excluding file I/O. Medians use three runs after one warm-up. CUDA used a populated driver cache. Windows ran F32 then F16 in one C API probe per device. Metal is untested.

| Backend and device at 256 × 144 |         First ms |       Median ms |       Pairs/s | Weights MiB | Workspace MiB |       Mean EPE (px) |
| ------------------------------- | ---------------: | --------------: | ------------: | ----------: | ------------: | ------------------: |
| WSL2 CPU, Ryzen AI MAX+ 395     |  493.03 / 687.98 | 466.27 / 659.14 |   2.14 / 1.52 | 3.81 / 1.93 | 14.15 / 11.76 | 0.000005 / 0.001131 |
| WSL2 CUDA, RTX 5090             |  222.66 / 207.81 |   31.83 / 39.60 | 31.42 / 25.25 | 3.78 / 1.90 | 14.15 / 11.76 | 0.001115 / 0.001120 |
| Windows ROCm, Radeon 8060S      |   411.29 / 55.00 |   39.22 / 39.94 | 25.50 / 25.04 | 3.78 / 1.90 | 14.15 / 11.76 | 0.000005 / 0.001076 |
| Windows Vulkan, Radeon 8060S    | 1344.33 / 719.81 |   24.90 / 24.23 | 40.17 / 41.27 | 3.78 / 1.89 | 14.15 / 11.76 | 0.001186 / 0.001186 |
| Windows Vulkan, RTX 5090        |  2638.80 / 43.67 |   15.73 / 14.95 | 63.58 / 66.89 | 3.78 / 1.89 | 14.15 / 11.76 | 0.001129 / 0.001129 |

[Mean endpoint error](testing.md#raft) compares the first three consecutive pairs of `01_dog.mp4` against Torchvision. On the 257 × 145 Office image, CPU F32 median displacement was (0.031, 0.009) px for identical inputs and (−8.061, 5.099) px for a (−8, 5) px shift. Session checks passed for both precisions on all five configurations.

CPU peak RSS was 30,384 / 31,252 KiB at 256 × 144. CUDA peak VRAM below is device-wide. The correlation pyramid stays F32 for both weight precisions.

| CUDA resolution |        First ms |       Median ms |       Pairs/s |     Workspace MiB |    Peak RSS KiB | Peak VRAM MiB |
| --------------- | --------------: | --------------: | ------------: | ----------------: | --------------: | ------------: |
| 256 × 144       | 222.66 / 207.81 |   31.83 / 39.60 | 31.42 / 25.25 |     14.15 / 11.76 | 582936 / 527168 |     911 / 912 |
| 640 × 360       | 228.73 / 307.57 |   66.07 / 71.67 | 15.14 / 13.95 |   176.52 / 161.57 | 586116 / 591252 |   1074 / 1130 |
| 1280 × 720      | 362.77 / 388.53 | 188.62 / 204.21 |   5.30 / 4.90 | 2050.60 / 2050.60 | 601688 / 606724 |   2954 / 3087 |
| 1920 × 1080     | 690.74 / 711.06 | 428.73 / 446.86 |   2.33 / 2.24 | 9859.27 / 9859.27 | 623840 / 606220 | 10782 / 11005 |

### SEA-RAFT

[Spring S and M](models/sea_raft.md), four updates. Two identical copies of `02_Office.jpg` resized to each resolution, WSL2, 10 threads, CPU fallback off. Median of five runs after one warm-up, excluding file I/O. Weights and workspace are session allocations. ROCm, Vulkan and Metal are untested.

| Device            | Input       |       S median ms |       M median ms | Workspace MiB (both) |
| ----------------- | ----------- | ----------------: | ----------------: | -------------------: |
| Ryzen AI MAX+ 395 | 256 × 144   | 1153.09 / 1579.98 | 2049.03 / 2774.26 |        27.29 / 16.60 |
| RTX 5090          | 256 × 144   |     13.11 / 14.05 |     16.42 / 18.88 |        27.29 / 16.60 |
| RTX 5090          | 640 × 360   |     43.41 / 46.18 |     54.70 / 62.73 |      203.22 / 190.92 |
| RTX 5090          | 1280 × 720  |   156.84 / 173.31 |   187.70 / 214.34 |    2139.81 / 2125.75 |
| RTX 5090          | 1920 × 1080 |   353.63 / 391.64 |   430.31 / 487.03 |  10121.79 / 10090.15 |

CUDA weights use 33.85 / 16.95 MiB for S and 74.94 / 37.50 MiB for M. F16 saves 16.9 MiB and 37.4 MiB on disk, respectively. F32 is recommended for both checkpoints based on CPU and CUDA latency and reference accuracy.

Maximum per-pair mean endpoint error in pixels against [PyTorch](testing.md#sea-raft) over five pairs. L uses M with 12 updates. Both checkpoints passed session checks in both precisions on CPU and CUDA.

| Device            |                     S |                     M |                     L |
| ----------------- | --------------------: | --------------------: | --------------------: |
| Ryzen AI MAX+ 395 | 0.0000009 / 0.0010050 | 0.0000009 / 0.0012222 | 0.0000010 / 0.0014850 |
| RTX 5090          | 0.0004559 / 0.0009563 | 0.0004257 / 0.0011947 | 0.0004812 / 0.0015267 |

## video.interpolate

[RIFE 4.26](models/rife.md), two identical 256 × 144 RGB8 frames from the Office segment of the TransNet V2 clip below, 10 threads, CPU fallback off. Each run produces one midpoint. First-run timings cover `imaging_session_run` in a C API probe, F32 followed by F16 in one process per device. Medians use three runs after one warm-up, excluding decode and encode. CUDA used a populated driver cache. Values are F32 / F16.

| Backend and device           |          First ms |       Median ms |     Midpoints/s | Weights MiB | Workspace MiB |
| ---------------------------- | ----------------: | --------------: | --------------: | ----------: | ------------: |
| WSL2 CPU, Ryzen AI MAX+ 395  |   175.17 / 231.89 | 186.13 / 242.98 |     5.37 / 4.12 | 23.7 / 11.9 |   31.3 / 24.1 |
| WSL2 CUDA, RTX 5090          |    215.90 / 21.28 |   11.89 / 13.40 |   84.09 / 74.64 | 23.6 / 11.8 |   31.3 / 24.1 |
| Windows ROCm, Radeon 8060S   |    555.90 / 44.83 |   22.68 / 21.72 |   44.09 / 46.05 | 23.6 / 11.8 |   31.3 / 24.1 |
| Windows Vulkan, Radeon 8060S | 1465.30 / 1073.75 |   16.04 / 15.03 |   62.33 / 66.55 | 23.6 / 11.8 |   31.3 / 24.1 |
| Windows Vulkan, RTX 5090     |   2412.68 / 90.91 |     7.63 / 7.27 | 131.11 / 137.60 | 23.6 / 11.8 |   31.3 / 24.1 |

Peak CLI RSS was 66 / 62 MiB on CPU and 580 / 554 MiB on CUDA. Device-wide CUDA usage peaked at 703 / 699 MiB. All five configurations passed [session checks](testing.md#session-checks) in both precisions. Metal was untested.

[Reference comparisons](testing.md#rife) used identical decoded frames and nearest-integer RGB8 rounding. Restoring frames 1, 3, 5 and 7 of `01_dog.mp4` yielded 35.9912 dB in PyTorch, 35.9912 / 35.9873 dB on CPU and 35.9870 / 35.9870 dB on CUDA. Mean absolute RGB8 errors against PyTorch were 0.000036 / 0.002098 and 0.002378 / 0.002114 respectively.

Across the 255 × 143 synthetic cases, the largest mean absolute errors were 0.000146 / 0.080552 on CPU and 0.127181 / 0.087938 on CUDA. The fast-motion case had the largest individual errors, 1 / 9 and 14 / 11 RGB8 levels respectively. Its PyTorch PSNR was 15.7655 dB.

## video.track_points

[CoTracker3 offline](models/cotracker3.md), WSL2, F32 / F16 GGUF. [PyTorch comparison](testing.md#cotracker3-offline) with `scaled_offline.pth`, 25 RGB8 frames at 320 × 192, two points and a vertical occluder. EPE measures Euclidean distance to the predictor in input pixels over all points after frame zero, including hidden points. Visibility matched on all 50 samples. Both precisions passed the byte-identical [session checks](testing.md#session-checks) on CPU and CUDA. ROCm, Vulkan and Metal were not tested.

| Backend     |       Mean EPE px |        Max EPE px |
| ----------- | ----------------: | ----------------: |
| CPU AVX-512 | 0.00053 / 0.00077 | 0.00246 / 0.00369 |
| CUDA        | 0.00119 / 0.00597 | 0.00547 / 0.03011 |

A second comparison used the first ten frames of [apple.mp4](https://github.com/facebookresearch/co-tracker/blob/82e02e8029753ad4ef13cf06be7f4fc5facdda4d/assets/apple.mp4) resized to 321 × 193 with FFmpeg. Queries were (160, 96), (110, 85), (150, 130) and (53, 100). Mean EPE was 0.00035 / 0.00095 px on CPU and 0.00140 / 0.00475 px on CUDA. All 40 visibility flags matched.

The benchmark used five copies of `02_Office.jpg` at 161 × 113, points (80, 56) and (15, 21), a five-frame window at 512 × 384, six iterations, ten threads and CPU fallback off. First is the warm-up run. Medians cover three subsequent CPU runs or five CUDA runs, excluding decoding and file I/O. Device-wide peaks include other GPU users.

| Backend                   |          First ms |         Median ms |           FPS | Session weights MiB |   Workspace MiB |    Peak RSS KiB | Device peak MiB |
| ------------------------- | ----------------: | ----------------: | ------------: | ------------------: | --------------: | --------------: | --------------: |
| Ryzen AI MAX+ 395 AVX-512 | 2497.63 / 2277.84 | 2400.07 / 1957.59 |   2.08 / 2.55 |       97.16 / 48.88 | 223.50 / 135.75 | 380376 / 420640 |               — |
| RTX 5090 CUDA             | 4880.66 / 6092.85 |    95.82 / 118.38 | 52.18 / 42.24 |       97.09 / 48.82 | 223.50 / 135.75 | 684996 / 688208 |   27008 / 26950 |

The recommended F16 GGUF reduces the download from 97.1 to 48.8 MiB and the five-frame workspace from 223.5 to 135.8 MiB. Maximum EPE stayed below 0.031 px on both clips. F32 had lower median latency on CUDA.

## image.caption and video.caption

[GIT-base](models/git.md) on WSL2, F32 / F16. Greedy captions matched [Transformers 4.57.3](testing.md#git-base) exactly on CPU and CUDA for `02_Office.jpg` (900 × 598) and `water_bottle_drumming.mp4` (six samples at 512 × 512). Additional comparisons used a 371 × 251 copy of `04_BunnyCake.jpg` and the first three frames of the clip resized to 180 × 120. All four inputs matched in both precisions. ROCm, Vulkan and Metal were untested.

Benchmarks used the original image and clip, 10 threads, CPU fallback off and one excluded warm-up. Times cover one caption without file decoding. RSS covers the process. Device peak includes all GPU users.

| Backend                   | Model | Runs |         Median ms | Session weights MiB |   Workspace MiB |      Peak RSS KiB | Device peak MiB |
| ------------------------- | ----- | ---: | ----------------: | ------------------: | --------------: | ----------------: | --------------: |
| Ryzen AI MAX+ 395 AVX-512 | COCO  |    3 |   229.78 / 177.18 |     673.86 / 337.69 |     9.41 / 9.41 |   721760 / 377628 |               — |
| Ryzen AI MAX+ 395 AVX-512 | VATEX |    3 | 1379.81 / 1029.70 |     673.88 / 337.71 | 108.97 / 108.97 |   864416 / 520160 |               — |
| RTX 5090 CUDA             | COCO  |   10 |     56.15 / 60.11 |     673.75 / 337.58 |     9.41 / 9.41 |  1332928 / 998136 |   29692 / 29360 |
| RTX 5090 CUDA             | VATEX |   10 |    101.57 / 98.10 |     673.77 / 337.60 | 108.97 / 108.97 | 1368388 / 1030160 |   29786 / 29460 |

F16 is recommended for both checkpoints. The downloads are 338.0 MiB each versus 674.2 MiB for F32. Session weight memory fell by about half with unchanged workspace and identical tested captions.

## video.classify

[VideoMAE Base Kinetics-400](models/videomae.md), WSL2, F32 / F16 GGUF. [Reference comparisons](testing.md#videomae-base-kinetics-400) used Transformers 4.57.6 on CPU, one clip and one center crop. All 400 labels and the top three IDs matched for both clips. The table reports maximum absolute softmax error. Both precisions passed the byte-identical session checks on CPU and CUDA. ROCm, Vulkan and Metal were not tested.

| Backend     | eating_spaghetti.mp4, 640 × 360 | 11 frames, 117 × 181 |
| ----------- | ------------------------------: | -------------------: |
| CPU AVX-512 |               1.79e-7 / 1.79e-7 |    2.68e-7 / 3.58e-7 |
| CUDA        |               4.97e-5 / 2.23e-5 |    0.00105 / 0.00099 |

The benchmark used the first 61 frames of `water_bottle_drumming.mp4` at 512 × 512, 10 threads and CPU fallback off. Each run samples 16 frames at stride 4 and processes one 224 × 224 crop. FPS counts the 16 selected source frames. Times exclude decoding and file I/O. First is the warm-up run. Device peaks include other GPU users.

| Backend                   | Runs |          First ms |         Median ms |             FPS | Session weights MiB |   Workspace MiB |    Peak RSS KiB | Device peak MiB |
| ------------------------- | ---: | ----------------: | ----------------: | --------------: | ------------------: | --------------: | --------------: | --------------: |
| Ryzen AI MAX+ 395 AVX-512 |    3 | 1708.70 / 1493.26 | 1613.71 / 1396.46 |    9.92 / 11.46 |     334.80 / 169.97 | 135.52 / 135.52 | 550908 / 382192 |               — |
| RTX 5090 CUDA             |    5 | 7537.54 / 5794.79 |     49.79 / 44.15 | 321.32 / 362.36 |     334.73 / 169.90 | 135.52 / 135.52 | 982372 / 820064 |   27268 / 27130 |

The recommended F16 GGUF is 169.9 MiB versus 334.8 MiB for F32. All 74 converted weight tensors round-trip through F16 exactly. Median latency decreased on both backends.

## video.embed / text.embed

[VideoPrism-LvT-B](models/videoprism.md), WSL2, F32 / F16 GGUF. The [reference comparison](testing.md#videoprism-lvt-b) used JAX/Flax, 16 frames sampled from 19 RGB8 frames at 288 × 288 and six text inputs. Text columns report the worst case. Both tasks passed the byte-identical session checks on both backends and precisions. ROCm, Vulkan and Metal were not tested.

| Backend     |          Video cosine |        Video max abs |           Text cosine |           Text max abs |
| ----------- | --------------------: | -------------------: | --------------------: | ---------------------: |
| CPU AVX-512 |  1.000000 / 0.9999996 | 0.0000513 / 0.000136 |  1.000000 / 0.9999999 | 0.000000224 / 0.000131 |
| CUDA        | 0.9999949 / 0.9999957 |  0.000882 / 0.000776 | 0.9999998 / 0.9999998 |    0.000198 / 0.000123 |

The benchmark used the upstream 100-frame `water_bottle_drumming.mp4` at 512 × 512, 10 threads and CPU fallback off. Times cover one clip, including preprocessing of 16 selected frames and excluding frame counting and decoding. FPS counts sampled frames. First is the warm-up run. Device peaks include other GPU users.

| Backend                   | Runs |          First ms |         Median ms |             FPS | Session weights MiB |   Workspace MiB |      Peak RSS KiB | Device peak MiB |
| ------------------------- | ---: | ----------------: | ----------------: | --------------: | ------------------: | --------------: | ----------------: | --------------: |
| Ryzen AI MAX+ 395 AVX-512 |    3 | 5397.60 / 4408.43 | 5359.36 / 4245.19 |     2.99 / 3.77 |     944.97 / 473.67 | 175.50 / 175.50 |  1203676 / 721108 |               — |
| RTX 5090 CUDA             |    5 | 6955.36 / 5895.84 |     78.92 / 68.16 | 202.73 / 234.75 |     944.80 / 473.50 | 175.50 / 175.50 | 1608328 / 1133892 |   27710 / 27246 |

The recommended F16 GGUF is 480.2 MiB versus 951.5 MiB for F32. It retained video cosine similarity above 0.99999 and reduced median latency on both backends.

## video.reconstruct

[Depth Anything 3 Small video](models/depth_anything3.md#video-reconstruction), WSL2, 10 threads, CPU fallback off. Timings exclude decoding and file I/O. First output is the full first run. FPS uses the median of three further runs. Peak RSS covers the CLI process. Device peak is total GPU memory in use, including concurrent workloads. ROCm, Vulkan and Metal are untested.

Five identical 161 × 113 frames from `02_Office.jpg`, `input_size=196`, window 4, F32 / F16.

| Backend           |    First ms |   Median ms |           FPS |  Weights MiB | Workspace MiB |    Peak RSS KiB | Device peak MiB |
| ----------------- | ----------: | ----------: | ------------: | -----------: | ------------: | --------------: | --------------: |
| Ryzen AI MAX+ 395 | 1822 / 2396 | 1829 / 2372 |   2.73 / 2.11 | 100.0 / 51.2 |   41.6 / 26.5 | 161640 / 127308 |               — |
| RTX 5090 CUDA     | 7055 / 8205 |     50 / 53 | 99.11 / 93.88 |  99.9 / 51.1 |   41.6 / 26.5 | 745124 / 775016 |   28477 / 28417 |

The [seven-frame test](testing.md#depth-anything-3) moves a pinhole camera parallel to a plane textured with `02_Office.jpg` at unit Z, with 196 px focal length and 196 × 140 crops. Reprojection is mean adjacent-frame pixel error on shared pixels. ATE is camera-center RMSE after Sim(3) alignment. RPE is adjacent relative translation RMSE with the fitted scale and relative rotation RMSE in degrees. Drift is the aligned end-to-end displacement error. Translation errors use plane-distance units. Results are specific to this synthetic trajectory.

| F16 backend | Window | Reprojection px |    ATE |    RPE | RPE ° |  Drift | First ms |   FPS | Workspace MiB | Peak RSS KiB | Device peak MiB |
| ----------- | -----: | --------------: | -----: | -----: | ----: | -----: | -------: | ----: | ------------: | -----------: | --------------: |
| CPU         |      2 |           5.465 | 0.0292 | 0.0544 |  1.29 | 0.0279 |     4683 |  1.50 |          22.3 |       119792 |               — |
| CPU         |      3 |           3.663 | 0.0411 | 0.0570 |  1.38 | 0.0848 |     3629 |  2.00 |          24.3 |       122472 |               — |
| CPU         |      4 |           3.055 | 0.0300 | 0.0454 |  1.00 | 0.0668 |     3274 |  2.20 |          26.5 |       124796 |               — |
| CUDA        |      2 |           5.468 | 0.0295 | 0.0545 |  1.29 | 0.0283 |     9437 | 63.69 |          22.3 |       750396 |           29072 |
| CUDA        |      3 |           3.676 | 0.0411 | 0.0570 |  1.38 | 0.0846 |     8811 | 83.94 |          24.3 |       750772 |           30230 |
| CUDA        |      4 |           3.052 | 0.0300 | 0.0454 |  0.99 | 0.0667 |     8291 | 86.22 |          26.5 |       774956 |           28419 |

Maximum errors across window sizes against PyTorch F32, with mean absolute relative error for depth and maximum absolute element error for each matrix.

| Backend | Precision |   Depth | Extrinsics | Intrinsics / width |
| ------- | --------- | ------: | ---------: | -----------------: |
| CPU     | F32       | 3.47e-7 |    1.02e-6 |            3.90e-7 |
| CPU     | F16       | 2.03e-4 |    3.77e-4 |            2.18e-4 |
| CUDA    | F32       | 1.96e-4 |    1.85e-4 |            2.64e-4 |
| CUDA    | F16       | 5.43e-4 |    9.80e-4 |            6.61e-4 |

F32 is recommended for Small video. It had lower errors against PyTorch and lower median latency on both tested backends. F16 reduces the GGUF from 99.9 to 51.1 MiB and workspace from 41.6 to 26.5 MiB in the five-frame benchmark.

The first five 1024 × 576 frames of the upstream `robot_unitree.mp4` at the default 504 and window 4 used 252.3 MiB of CUDA workspace with F16. Across both windows, mean absolute relative depth error against PyTorch stayed below 0.026% and maximum absolute extrinsic element error below 0.00059.

## video.estimate

[Video Depth Anything Small](models/video_depth_anything.md) uses DINOv2 ViT-S/14 blocks 2, 5, 8 and 11 with interpolated positions. The DPT head applies two eight-head temporal attention layers at each of four stages. Windows contain 32 frames at stride 22. The next window reuses positions 0, 12 and 24–31. For relative depth the first two determine an affine least-squares depth alignment. Metric Small keeps scale 1 and shift 0. The other eight blend linearly from the previous window to the current one. Padding repeats the last frame.

Five identical 161 × 113 RGB8 frames from `02_Office.jpg`, `input_size=98` (140 × 98), 10 threads, CPU fallback off, F32 / F16. First output covers the entire first run. FPS uses the median of three further runs. Timings exclude decoding and file I/O. The session used 111 / 57 MiB of weights and 32.8 MiB of workspace. Windows used a C API probe. WSL2 measurements include concurrent workloads.

| Backend and device          | First output (ms) |           FPS | CLI peak RSS (MiB) | Device peak (MiB) |
| --------------------------- | ----------------: | ------------: | -----------------: | ----------------: |
| WSL2 CPU Ryzen AI MAX+ 395  |     1,298 / 1,858 |   4.12 / 2.99 |          160 / 122 |                 — |
| WSL2 CUDA RTX 5090          |    9,571 / 12,103 |   97.7 / 83.2 |          673 / 659 |    5,662 / 12,928 |
| Windows ROCm Radeon 8060S   |         518 / 126 |   77.2 / 99.9 |                  — |                 — |
| Windows Vulkan Radeon 8060S |     4,006 / 2,245 | 111.5 / 118.7 |                  — |                 — |
| Windows Vulkan RTX 5090     |       1,674 / 125 | 160.6 / 184.7 |                  — |                 — |

The [moving patch comparison](testing.md#video-depth-anything-small) uses 161 × 113 frames. MAE is against PyTorch F32. Static and seam columns give mean absolute frame-to-frame changes on the 55-frame clip. Values are relative inverse depth. Metal is untested.

| Backend      | Input size |      MAE, 5 frames |     MAE, 55 frames |            Static |              Seam |
| ------------ | ---------: | -----------------: | -----------------: | ----------------: | ----------------: |
| PyTorch CPU  |         98 |                  — |                  — |           0.01747 |           0.01960 |
| CPU          |         98 |  2.40e-6 / 0.00141 | 2.86e-6 / 0.000956 | 0.01747 / 0.01749 | 0.01960 / 0.01963 |
| CUDA         |         98 |  0.00248 / 0.00220 |  0.00210 / 0.00105 | 0.01750 / 0.01774 | 0.01961 / 0.01981 |
| PyTorch CUDA |        518 |                  — |                  — |           0.00608 |           0.00765 |
| CUDA         |        518 | 0.000524 / 0.00207 | 0.000474 / 0.00147 | 0.00608 / 0.00617 | 0.00765 / 0.00769 |

On the first 40 frames of the SAM 2 `bedroom.mp4` demo (960 × 540, lossless FFV1 intermediate), CUDA with the default input size 518 gave MAE 0.000570 / 0.00222 against PyTorch CUDA F32. First runs took 4.70 / 6.66 s. One subsequent run processed 10.05 / 10.34 fps with 1,145 MiB of session workspace.

On the 55-frame clip at input size 98, the upstream PyTorch F32 offline / streaming implementations on CUDA returned the first output after 383 / 24.9 ms and processed 144 / 54 fps after a five-frame warm-up. Peak PyTorch allocations were 255 / 179 MiB. Static changes were 0.01747 / 0.02887 and seam changes 0.01960 / 0.02520. Streaming MAE against offline was 0.200. The clip has no ground-truth depth.

### Metric Video Depth Anything Small

Five identical 161 × 113 frames from `02_Office.jpg`, `input_size=98`, one 32-frame window, 10 threads, CPU fallback off. F32 / F16, first run followed by three measured runs, median FPS, excluding video I/O. Workspace was 32.8 MiB for both precisions. Device peak includes other workloads.

| Backend and device         | First output (ms) |           FPS | CLI peak RSS (MiB) | Device peak (MiB) |
| -------------------------- | ----------------: | ------------: | -----------------: | ----------------: |
| WSL2 CPU Ryzen AI MAX+ 395 |     1,106 / 1,470 |   4.66 / 3.60 |          160 / 122 |                 — |
| WSL2 CUDA RTX 5090         |     5,825 / 7,019 | 147.8 / 128.2 |          673 / 659 |   28,905 / 28,814 |

On the same 55-frame moving patch clip at `input_size=98`, MAE compares each output with PyTorch CPU F32. Static and seam use the same pixels and frame pairs as the relative model. All values are meters, F32 / F16.

| Backend     |      MAE, 5 frames |     MAE, 55 frames |            Static |              Seam |
| ----------- | -----------------: | -----------------: | ----------------: | ----------------: |
| PyTorch CPU |                  — |                  — |           0.06441 |           0.06581 |
| CPU         | 3.09e-6 / 0.000848 | 2.45e-6 / 0.000946 | 0.06441 / 0.06446 | 0.06581 / 0.06588 |
| CUDA        |  0.00324 / 0.00703 |  0.00358 / 0.00367 | 0.06431 / 0.06476 | 0.06564 / 0.06612 |

At `input_size=518` on the 55-frame clip, CUDA F32 / F16 gave MAE 0.000724 / 0.00262 m against PyTorch CPU F32. Static changes were 0.01468 / 0.01473 m and seam changes 0.01678 / 0.01687 m (PyTorch 0.01468 and 0.01680 m). First output took 8.61 / 9.56 s. One subsequent run processed 17.36 / 19.35 fps with 919 MiB of workspace.

The [Redwood comparison](testing.md#video-depth-anything-small) uses five 640 × 480 frames at `input_size=518`. Across 1,340,711 valid sensor depths (0.955–2.702 m), PyTorch CUDA F32 gave MAE 0.629 m and AbsRel 36.01%. CUDA F32 / F16 gave MAE 0.629 / 0.628 m and AbsRel 36.00 / 35.94%. MAE against PyTorch was 0.000299 / 0.00157 m. F32 (111 MiB) is recommended for closer agreement with PyTorch and higher CPU throughput. F16 is 57 MiB. ROCm, Vulkan and Metal are untested for Metric Small.

## video.detect_shots

[TransNet V2](models/transnetv2.md), WSL2, 10 threads, CPU fallback off. The input was a 120-frame variable-rate H.264 clip with 40 frames each of `02_Office.jpg`, `05_Mountain.jpg` and `07_Breads.jpg` at 256 × 144. Times cover three inference windows per run, excluding FFmpeg decoding, with one warm-up and three measured runs. Values are F32 / F16. RSS is the CLI process peak. Device memory includes concurrent workloads.

| Device                             |          Median ms | Weights MiB | Workspace MiB |   RSS MiB | Device peak MiB |
| ---------------------------------- | -----------------: | ----------: | ------------: | --------: | --------------: |
| Ryzen AI MAX+ 395, CPU without AVX | 9844.67 / 13534.50 | 29.1 / 14.6 | 435.1 / 245.7 | 475 / 556 |               — |
| Ryzen AI MAX+ 395, AVX-512         |  1873.28 / 1917.69 | 29.1 / 14.6 | 435.1 / 245.7 | 475 / 556 |               — |
| RTX 5090, CUDA                     |      29.67 / 27.43 | 29.0 / 14.5 | 435.1 / 245.7 | 658 / 644 |      2192 / 950 |

Across the four [PyTorch comparisons](testing.md#transnet-v2), the maximum absolute probability error was 7.46e-8 / 1.21e-4 on portable CPU and 9.80e-5 / 1.85e-4 on CUDA (rounded up). All shot intervals matched. Splitting 101 frames at 1, 49, 50 or 76 produced byte-identical probabilities.

The pinned ggml revision implements direct 3D convolution on CPU, CUDA/HIP, Vulkan and Metal. TransNet V2 uses spatial 3 × 3 and dilated temporal 1 × 3 kernels with `IM2COL` and `MUL_MAT`. ROCm, Vulkan and Metal are untested for this model.

## Geometry and depth

### MoGe-2 ViT-L Normal

We decoded [02_Office.jpg](https://github.com/microsoft/MoGe/blob/7ff472ddecc2f05fa2efc5396337b3e0de5f7247/example_images/02_Office.jpg) to 900 × 598 RGB8 and compared [MoGe-2](models/moge2.md) with the upstream PyTorch implementation at 1200 tokens. CPU fallback was off.

| backend        | device                 | MoGe-2 ViT-L normal                  |
| -------------- | ---------------------- | ------------------------------------ |
| Linux cpu      | Ryzen AI MAX+ 395      | Intermediate tensors and all outputs |
| Linux cuda     | RTX 5090               | Intermediate tensors and all outputs |
| Windows rocm   | Radeon 8060S           | Intermediate tensors and all outputs |
| Windows vulkan | Radeon 8060S, RTX 5090 | Intermediate tensors and all outputs |
| macOS metal    | Untested               | Untested                             |

Windows comparisons used the C API. For each device, depth values matched before and after `imaging_trim_pools`.

### MoGe-3 ViT-L

The [MoGe-3](models/moge3.md) [comparison](testing.md#moge-3) used the same 900 × 598 image, 1200 tokens and three refinement steps. The reference ran on an RTX 5090 with Python 3.12, PyTorch 2.13.0, Triton 3.7.1 and [FlexGEMM](https://github.com/JeffreyXiang/FlexGEMM/tree/b2fadb29d41846c7981ade6801ffc689fae119cf). Values are F32 / F16.

| Platform | Backend | Device            | Mean relative depth error | Normal error (degrees) |
| -------- | ------- | ----------------- | ------------------------: | ---------------------: |
| Linux    | CPU     | Ryzen AI MAX+ 395 |         0.0374% / 0.0201% |        0.0083 / 0.0130 |
| Linux    | CUDA    | RTX 5090          |         0.0212% / 0.0737% |        0.0142 / 0.0531 |
| Windows  | ROCm    | Radeon 8060S      |         0.0373% / 0.2306% |               Untested |
| Windows  | Vulkan  | Radeon 8060S      |         0.0762% / 0.1807% |               Untested |
| Windows  | Vulkan  | RTX 5090          |         0.0484% / 0.0482% |               Untested |

Linux comparisons covered all outputs. Windows comparisons covered depth only. Depth values matched byte for byte before and after `imaging_trim_pools` on Windows. These errors measure agreement with the reference on one image. Individual pixels can differ more, especially after log depth is quantized into voxel bins. For CUDA F16, the maximum absolute depth difference was 0.914 m and the mean was 0.00216 m.

Median inference time on the same image, 10 threads, one warm-up and three measured runs per configuration. Peak GPU memory includes driver allocations and other processes.

| Model  |        CPU ms |       CUDA ms | Peak GPU MiB |
| ------ | ------------: | ------------: | -----------: |
| MoGe-2 |   5960 / 5626 |   67.6 / 61.3 |  3191 / 2263 |
| MoGe-3 | 15404 / 13123 | 359.8 / 372.1 |  3345 / 2375 |

## Linux performance

Release build, 10 threads. Pillow resized 02_Office.jpg to 256 × 170 with bicubic interpolation. MoGe used 1200 tokens and BEN2 used 512 px. The Ryzen AI MAX+ 395 build enabled AVX2, AVX512, FMA, and F16C. CUDA ran on an RTX 5090. Times are medians after one warm-up, with three CPU runs and ten CUDA runs.

| Model                |          CPU ms | CPU RSS MiB |       CUDA ms | CUDA weights + workspace MiB | Peak GPU MiB |
| -------------------- | --------------: | ----------: | ------------: | ---------------------------: | -----------: |
| MoGe-2               | 6452.6 / 5087.2 | 2415 / 2124 | 64.09 / 54.66 |                  2400 / 1432 |  3085 / 2153 |
| BEN2                 | 3150.4 / 2752.8 |  1084 / 958 | 41.82 / 40.69 |                   1062 / 644 |  2415 / 2240 |
| realesr-general-x4v3 |   849.0 / 637.4 |   130 / 176 | 15.57 / 14.45 |                     111 / 61 |    797 / 751 |
| realesr-animevideov3 |   394.8 / 333.1 |   128 / 174 | 10.13 / 10.21 |                     109 / 60 |    795 / 747 |

Sampling interval was 20 ms. RSS includes ggml temporary buffers. Device totals include Windows processes and driver allocations.

MoGe `--trace` checks all output bytes across two consecutive runs of the same request and session. Changing the backend, device, build, or weight precision can change the result. The comparison scripts define tolerances. F16 uses the same tolerances on CPU and GPU.

## image.matte

### BEN2 Base

Alpha mean absolute error (MAE) against the upstream PyTorch implementation, on a 0–255 scale. Default inference used 02_Office.jpg at 900 × 598 with CPU fallback off. RGB matched the input on every device.

| backend        | device            |      512 |     1024 |
| -------------- | ----------------- | -------: | -------: |
| Linux cpu      | Ryzen AI MAX+ 395 | 0.000054 | 0.000024 |
| Linux cuda     | RTX 5090          |   0.0552 |   0.0240 |
| Windows rocm   | Radeon 8060S      | 0.000052 | 0.000043 |
| Windows vulkan | Radeon 8060S      |   0.0372 |   0.0241 |
| Windows vulkan | RTX 5090          |   0.0573 |   0.0468 |

With `--refine-foreground` at 512 px, F16 alpha MAE was 0.0987 on Linux CUDA, 0.2257 on Windows ROCm, 0.2256 on Radeon Vulkan, and 0.0666 on RTX Vulkan. CUDA RGB MAE was 0.1483 before alpha premultiplication and 0.0358 after.

### BiRefNet

Same Linux benchmark settings as above, with 02_Office.jpg at 900 × 598 and an internal size of 1024. Alpha MAE uses the 0–255 PyTorch reference.

| Model         |        CPU ms | CPU RSS MiB |         CUDA ms | CUDA weights + workspace MiB | Peak GPU MiB |     CPU alpha MAE |    CUDA alpha MAE |
| ------------- | ------------: | ----------: | --------------: | ---------------------------: | -----------: | ----------------: | ----------------: |
| BiRefNet_lite |   5144 / 4556 | 1128 / 1160 | 144.49 / 158.21 |                   1031 / 946 |  1777 / 1857 | 0.00005 / 0.00508 | 0.00567 / 0.00962 |
| BiRefNet      | 12703 / 10582 | 1986 / 1619 | 217.67 / 209.50 |                  1820 / 1347 |  2565 / 2258 | 0.00004 / 0.00904 | 0.00865 / 0.02157 |

At 512 px, both variants produced a fully transparent image for 02_Office.jpg, including in PyTorch. For 04_BunnyCake.jpg (547 × 800), both variants and precisions had alpha MAE below 0.007 on Linux CPU and CUDA.

Both variants passed `test-session` in F32 and F16 on Windows with CPU fallback off. At 1024 px, BiRefNet_lite F32 alpha MAE was 0.00005 on ROCm (Radeon 8060S), 0.00650 on Vulkan (Radeon 8060S), and 0.00773 on Vulkan (RTX 5090).

## image.upscale

### Real-CUGAN

Linux CPU (Ryzen AI MAX+ 395) and CUDA (RTX 5090), F32 / F16. Both conservative checkpoints passed `test-session`. ROCm, Vulkan and Metal remain untested.

`tests/compare_real_cugan.py` compared `08_CatGirl.png` resized to 81 × 63 and 257 × 259 with untiled PyTorch F32. Maximum RGB8 error was 1 across both sizes and precisions. The table shows MAE at 257 × 259 and the larger MAE of the horizontal and vertical eight-pixel seam strips.

| Scale |                 CPU |            CPU seam |                CUDA |           CUDA seam |
| ----- | ------------------: | ------------------: | ------------------: | ------------------: |
| 2×    | 0.000023 / 0.035552 |        0 / 0.039173 | 0.015225 / 0.038916 | 0.016329 / 0.043275 |
| 4×    | 0.000010 / 0.026542 | 0.000040 / 0.028515 | 0.012692 / 0.028717 | 0.013132 / 0.030237 |

`tests/benchmark.py` on `02_Office.jpg` resized to 64 × 48, 10 threads, CPU fallback off, median of three runs after one warm-up. Memory covers session weights and workspace only.

| Scale | Precision | CPU ms | CUDA ms | CPU weights MiB | CUDA weights MiB | Workspace MiB |
| ----- | --------- | -----: | ------: | --------------: | ---------------: | ------------: |
| 2×    | F32       |  238.5 |    2.27 |            4.92 |             4.90 |          32.2 |
| 2×    | F16       |  326.3 |    2.51 |            2.48 |             2.46 |          20.3 |
| 4×    | F32       |  348.1 |    2.98 |            5.39 |             5.37 |          63.8 |
| 4×    | F16       |  483.0 |    3.27 |            2.71 |             2.69 |          34.9 |

### SRVGGNetCompact

`tests/test_realesrgan.py --real` compares tiled 1052 × 1036 output from a 263 × 259 RGB8 input with an untiled PyTorch reference. The table shows maximum absolute error across channels (0–255). Windows used the C API and Linux used CLI PNG output.

| backend        | device            | realesr-general-x4v3 | realesr-animevideov3 |
| -------------- | ----------------- | -------------------- | -------------------- |
| Linux cpu      | Ryzen AI MAX+ 395 | 1                    | 1                    |
| Linux cuda     | RTX 5090          | 1                    | 1                    |
| Windows rocm   | Radeon 8060S      | 1                    | 1                    |
| Windows vulkan | Radeon 8060S      | 1                    | 1                    |
| Windows vulkan | RTX 5090          | 3                    | 3                    |

### RRDBNet

Linux CPU (Ryzen AI MAX+ 395) and CUDA (RTX 5090), F32 / F16. `tests/test_realesrgan.py --real` compares RGB8 with untiled PyTorch, including a one-input-pixel strip on each side of the seams and along each image edge. The largest CUDA F16 strip MAE was 0.0770 for x2plus, 0.0402 for x4plus and 0.0627 for x4plus_anime_6B. Both precisions passed `test-session`. ROCm, Vulkan and Metal remain untested.

| Checkpoint      | CPU input |          CPU MAE | CUDA input |        CUDA MAE | CUDA max |
| --------------- | --------- | ---------------: | ---------- | --------------: | -------: |
| x2plus          | 519 × 9   |  0.0003 / 0.0334 | 519 × 515  | 0.0280 / 0.0279 |    1 / 1 |
| x4plus          | 9 × 259   |  0.0005 / 0.0391 | 263 × 259  | 0.0343 / 0.0315 |    1 / 1 |
| x4plus_anime_6B | 9 × 259   | 0.00002 / 0.0552 | 263 × 259  | 0.0277 / 0.0433 |    1 / 1 |

`tests/benchmark.py` on `02_Office.jpg` resized to 64 × 48, 10 threads, CPU fallback off, median of three runs after one warm-up. Memory covers session weights and workspace only.

| Checkpoint      |      CPU ms |     CUDA ms | CPU weights MiB | CUDA weights MiB | Workspace MiB |
| --------------- | ----------: | ----------: | --------------: | ---------------: | ------------: |
| x2plus          |  939 / 1336 | 29.3 / 32.4 |     64.0 / 32.1 |      63.7 / 31.9 |   30.8 / 17.3 |
| x4plus          | 3864 / 5600 | 28.9 / 35.1 |     63.9 / 32.1 |      63.7 / 31.9 |  123.0 / 69.0 |
| x4plus_anime_6B | 1223 / 1764 |  9.3 / 11.0 |      17.1 / 8.6 |       17.0 / 8.5 |  123.0 / 69.0 |

## image.segment / image.inpaint / image.embed / text.embed

`tests/compare_vision.py` used 02_Office.jpg in RGB8 with CPU fallback off. [SAM ViT-B](models/sam.md) used foreground and background points, with and without a box, against a single Transformers mask. LaMa used a 163 × 107 resize and compared masked RGB8 pixels against PyTorch. Every unmasked pixel matched the input. SigLIP 2 Base 256 used normalized Transformers embeddings. All six token sequences matched. Text scores are the minimum across those inputs.

| Metric                       |               Linux CPU |              Linux CUDA |
| ---------------------------- | ----------------------: | ----------------------: |
| SAM disagreement with box    |       0.0006% / 0.0299% |       0.1067% / 0.2258% |
| SAM disagreement without box |       0.0000% / 0.0006% |       0.0007% / 0.0013% |
| big-lama MAE (0–255)         |       0.00028 / 0.12174 |       0.15307 / 0.55928 |
| SigLIP 2 image cosine        | 1.00000000 / 0.99999970 | 0.99999958 / 0.99998999 |
| SigLIP 2 text cosine         | 0.99999982 / 0.99999976 | 0.99999976 / 0.99999893 |

Both precisions of all three models passed `test-session` on Linux CPU and CUDA. SAM and LaMa also passed on Windows ROCm (Radeon 8060S), and Windows Vulkan (Radeon 8060S and RTX 5090). Two runs per session produced identical output.

RTX 5090, 256 × 170, median of three runs after one warm-up. SAM and big-lama used a centered rectangle spanning half the image width and height.

| Model     | CUDA ms (F32 / F16) |
| --------- | ------------------: |
| SAM ViT-B |       54.61 / 57.52 |
| big-lama  |       20.06 / 19.87 |

### DINOv2 Small

[Reference comparison](testing.md#dinov2-small) against Transformers v4.57.3 on CPU F32. The gallery included `02_Office.jpg` and four frames per SAM 2 demo video at 1/8, 3/8, 5/8 and 7/8 of the frame count. All 21 queries matched the PyTorch top three in order on Linux CPU and CUDA in both precisions. Each query excluded itself.

| Minimum embedding cosine |  Linux CPU | Linux CUDA |
| ------------------------ | ---------: | ---------: |
| F32                      | 0.99999988 | 0.99999768 |
| F16                      | 0.99999809 | 0.99998671 |

On CUDA F16, both DINOv2 Small and SigLIP 2 Base 256 returned the other three frames from the same video for all 20 frame queries. The two models agreed on the first neighbor for 12/21 queries. Across the ten MoGe examples and two Depth Anything 3 SOH views, the models agreed on 4/12 first neighbors and shared 17/36 top-three entries. Both ranked the other SOH view first in each direction. DINOv2 matched the PyTorch top three in order for all 12 queries.

Office photo (900 × 598 RGB8), 224 × 224 center crop, 10 threads, CPU fallback off. Median of three runs after one warm-up. Linux (WSL2) used the CLI, Windows used the C API. Session workspace was 3.8 MiB for both precisions on all devices.

| Platform | Device, backend                     |     Median (ms) | Weights (MiB) | Peak RSS (MiB) | Device peak (MiB) |
| -------- | ----------------------------------- | --------------: | ------------: | -------------: | ----------------: |
| Linux    | Ryzen AI MAX+ 395, CPU without AVX  | 375.61 / 474.26 |   82.6 / 41.6 |        98 / 58 |                 — |
| Linux    | Ryzen AI MAX+ 395, CPU with AVX-512 |   59.85 / 47.87 |   82.6 / 41.6 |        98 / 58 |                 — |
| Linux    | RTX 5090, CUDA                      |     6.45 / 6.95 |   82.5 / 41.6 |      597 / 626 |         789 / 749 |
| Windows  | Radeon 8060S, ROCm                  |    12.10 / 9.52 |   82.5 / 41.6 |              — |                 — |
| Windows  | Radeon 8060S, Vulkan                |    9.48 / 10.09 |   82.5 / 41.6 |              — |                 — |
| Windows  | RTX 5090, Vulkan                    |     7.95 / 6.56 |   82.5 / 41.6 |              — |                 — |

Peak RSS covers the CLI process. Device peak covers the entire RTX 5090 during the CUDA run. Both precisions passed `test-session` on all listed devices. Metal remains untested.

### SAM 3

[Text-prompted segmentation](models/sam3.md) before embedding reuse, on `02_Office.jpg` (900 × 598), prompt `chair`, threshold 0.5, 10 CPU threads, CPU fallback off. F32 / F16. GPU medians use three runs after one warm-up. CPU uses one timed run after one warm-up. Measurements overlapped other tests. Memory columns report session weights and workspace in MiB and exclude host result buffers.

| Platform | Device                     | Backend |  Latency (ms) | Weights (MiB) | Workspace (MiB) |
| -------- | -------------------------- | ------- | ------------: | ------------: | --------------: |
| WSL2     | Ryzen AI MAX+ 395, AVX-512 | CPU     | 40587 / 33168 |   3194 / 1613 |     1766 / 1760 |
| WSL2     | RTX 5090                   | CUDA    |     271 / 253 |   3193 / 1613 |     1766 / 1760 |
| Windows  | RTX 5090                   | Vulkan  |     209 / 200 |   3193 / 1613 |     1948 / 1942 |
| Windows  | Radeon 8060S               | Vulkan  |   1508 / 1573 |   3193 / 1613 |     1948 / 1942 |
| Windows  | Radeon 8060S               | ROCm    |   4047 / 1856 |   3193 / 1613 |     1766 / 1760 |

Windows used the C API with the same RGB8 buffer. Metal was untested. Linux peak process RSS was 4993 / 4136 MiB on CPU and 3845 / 2321 MiB on CUDA. Device-wide CUDA peak usage was 9714 / 4255 MiB.

The [PyTorch comparison](testing.md#sam-3) used Transformers 5.9.0 on CPU F32. For `chair`, all four comparisons returned one instance. CPU F32 used AVX-512 and CPU F16 used the portable build.

| Backend |          Mask IoU | Maximum box edge difference (px) | Absolute score difference |
| ------- | ----------------: | -------------------------------: | ------------------------: |
| CPU     | 1.00000 / 0.99973 |                            0 / 0 |      <0.000001 / 0.000113 |
| CUDA    | 0.99973 / 0.99984 |                            1 / 1 |       0.000128 / 0.000007 |

CLIP token IDs matched `tokenizers` 0.22.2 for all 29 prompts with both GGUF precisions. On `02_Office.jpg`, PyTorch and CUDA F32 / F16 returned no instances for `椅子` and one for `CHAIR` surrounded by U+3000 spaces.

Transformers 5.9.0 passed all 31 prompt tokens plus the two special tokens through `Sam3Processor`. The text encoder rejected the 33 positions. Both Transformers and imaging.cpp accepted 30 prompt tokens and rejected 31 for ASCII digits and Japanese text.

On CUDA, `elephant` returned no instances in either precision. On CUDA F16, `car` on `03_Traffic.jpg` (2048 × 1365) matched all 15 detections in score order, with minimum mask IoU 0.99258, maximum score difference 0.00368 and maximum box edge difference 1 px. The CUDA F16 session reported the same weight and workspace sizes for 0, 1 and 15 detections. Each returned mask uses one additional byte per input pixel. CUDA passed `test-session` in both precisions.

With embedding reuse on the RTX 5090 (WSL2, CUDA), each pair of `imaging_session_run` calls toggled one RGB bit in `02_Office.jpg` before the first call and changed only the prompt for the second. Prompt order alternated between `chair` then `elephant` and the reverse. Medians cover 10 pairs after two warm-up pairs.

| Weights | Changed image (ms) | Same image, new prompt (ms) | Workspace (MiB) |
| ------- | -----------------: | --------------------------: | --------------: |
| F32     |             248.77 |                       61.14 |         1786.18 |
| F16     |             231.36 |                       61.73 |         1780.37 |

Workspace stayed constant across calls and included the 20.25 MiB embedding. The host RGB8 copy used another 1,614,600 bytes. In both precisions, `test-session` matched detections and masks byte for byte between a prompt change and a fresh run after `imaging_trim_pools`.

### SAM 3.1

[Still-image detector](models/sam3.md), `02_Office.jpg`, `chair`, threshold 0.5, 10 threads, CPU fallback off. F32 / F16. After one warm-up, WSL2 reused the image embedding for one CPU run and three CUDA runs. Windows used the C API build predating embedding reuse for three runs. GPU times are medians. Other workloads ran concurrently.

| Platform | Device                     | Backend | Latency (ms) | Weights (MiB) | Workspace (MiB) |
| -------- | -------------------------- | ------- | -----------: | ------------: | --------------: |
| WSL2     | Ryzen AI MAX+ 395, AVX-512 | CPU     |  6161 / 5494 |   3194 / 1613 |     1786 / 1780 |
| WSL2     | RTX 5090                   | CUDA    |  58.9 / 61.8 |   3193 / 1613 |     1786 / 1780 |
| Windows  | RTX 5090                   | Vulkan  |    227 / 220 |   3193 / 1613 |     1948 / 1942 |
| Windows  | Radeon 8060S               | Vulkan  |  1683 / 1448 |   3193 / 1613 |     1948 / 1942 |
| Windows  | Radeon 8060S               | ROCm    |  6252 / 3092 |   3193 / 1613 |     1766 / 1760 |

Peak process RSS was 5002 / 4144 MiB on CPU and 3834 / 2317 MiB on CUDA. Device-wide CUDA peaks including other processes were 29298 / 27794 MiB. Metal was untested.

The [Transformers 5.9.0 comparison](testing.md#sam-3) used the SAM 3.1 detector in `Sam3Model`. CPU and CUDA returned one chair in both precisions, with mask IoU above 0.9998. CUDA returned no elephants and matched all 15 cars in `03_Traffic.jpg`. For cars, minimum mask IoU was 0.99858 / 0.99107, maximum score error 0.00153 / 0.00794 and maximum box edge error 1 / 3 px. F16 reversed ranks 14 and 15. Both precisions passed CUDA `test-session` and all 29 tokenizer comparisons.

### SAM 2.1 Hiera Tiny

Pixel disagreement for [SAM 2.1 Hiera Tiny](models/sam2_1.md) with [SAM2ImagePredictor](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4) on 02_Office.jpg (900 × 598), single mask, optional postprocessing off. Points were (450, 299) foreground and (0, 0) background. The box was (225, 149, 675, 449).

| Prompt         | Linux CPU F32 / F16 | Linux CUDA F32 / F16 |
| -------------- | ------------------: | -------------------: |
| Points         |   0.0000% / 0.0004% |    0.0013% / 0.0004% |
| Box            |   0.0000% / 0.0013% |    0.0190% / 0.0134% |
| Points and box |   0.0000% / 0.0035% |    0.0039% / 0.0072% |

F16, WSL2, 16 threads, CPU fallback off. First run measures `imaging_session_run` on a fresh session after warming both models in the process. Subsequent runs alternate the box above with the same box shifted 10 px right. Times include image encoding on every request. Memory is reported by the session. Other tests ran concurrently.

| Backend                    | Model      | First run (ms) | Median of 5 new prompts (ms) | Weights (MiB) | Workspace (MiB) |
| -------------------------- | ---------- | -------------: | ---------------------------: | ------------: | --------------: |
| Ryzen AI MAX+ 395, AVX-512 | ViT-B      |        4916.32 |                      3242.42 |         192.7 |           844.0 |
| Ryzen AI MAX+ 395, AVX-512 | Hiera Tiny |        1763.24 |                      1535.67 |          82.9 |           346.4 |
| RTX 5090, CUDA             | ViT-B      |          94.07 |                        77.40 |         192.6 |           844.0 |
| RTX 5090, CUDA             | Hiera Tiny |          72.09 |                        55.07 |          82.8 |           346.4 |

On CUDA, the initial box selected 32,585 pixels with ViT-B and 27,772 with Hiera Tiny (mask IoU 0.7794). Hiera Tiny passed `test-session` in F32 and F16 on Linux CPU and CUDA. Windows ROCm and Vulkan remain untested for Hiera Tiny.

### ViTMatte-S

WSL2, 16 threads, CPU fallback off. Median of three runs after one warm-up with [zidane.jpg](https://github.com/ultralytics/yolov5/blob/master/data/images/zidane.jpg) (1280 × 720), a centered rectangular binary mask, radius 10 and 512 px input. Workspace excludes weights. Peak VRAM covers the entire device.

| Backend                    | GGUF | Median (ms) | Workspace (MiB) | Peak VRAM (MiB) |
| -------------------------- | ---- | ----------: | --------------: | --------------: |
| Ryzen AI MAX+ 395, AVX-512 | F32  |      646.50 |             780 |               — |
| Ryzen AI MAX+ 395, AVX-512 | F16  |      684.31 |             474 |               — |
| RTX 5090, CUDA             | F32  |       25.67 |             780 |            1626 |
| RTX 5090, CUDA             | F16  |       24.23 |             474 |            1276 |

[Reference comparison](testing.md#vitmatte-s) against Transformers 4.57.3 on the same photo resized to 485 × 379 with an elliptical mask. At 512 px, unknown-region alpha MAE (0–255) was 0.2422 / 0.2476 on CPU and 0.2481 / 0.3422 on CUDA (F32 / F16). CUDA F16 at 1024 px measured 0.2756. Direct trimaps and binary masks with radius 10 produced identical alpha. Both precisions passed `test-session` on CPU and CUDA. Windows ROCm and Vulkan remain untested.

### Anyline

WSL2, 10 threads, CPU fallback off. Median of three runs after one warm-up on `02_Office.jpg` (900 × 598 → 1926 × 1280). Workspace excludes weights. Peak RSS covers the CLI process and peak VRAM covers the entire device.

| Backend                | GGUF | Median (ms) | Workspace (MiB) | Peak RSS (MiB) | Peak VRAM (MiB) |
| ---------------------- | ---- | ----------: | --------------: | -------------: | --------------: |
| Ryzen AI MAX+ 395, CPU | F32  |     2749.96 |           823.4 |            893 |               — |
| Ryzen AI MAX+ 395, CPU | F16  |     3296.55 |           707.2 |           1475 |               — |
| RTX 5090, CUDA         | F32  |      185.05 |           823.4 |            652 |            1489 |
| RTX 5090, CUDA         | F16  |      180.38 |           707.2 |            551 |            1411 |

[Reference comparison](testing.md#anyline) at 1280 px short side. MAE uses GRAY8 values (0–255).

| Input            | CPU MAE (F32 / F16) | CUDA MAE (F32 / F16) | CUDA F16 missing / added at 128 |
| ---------------- | ------------------: | -------------------: | ------------------------------: |
| `02_Office.jpg`  |     0.0016 / 0.0143 |      0.0132 / 0.0389 |               0.0048% / 0.0077% |
| `08_CatGirl.png` |     0.0016 / 0.0136 |      0.0135 / 0.0437 |               0.0055% / 0.0081% |

Each 8-connected group of missing or added pixels on CUDA F16 contained at most two pixels. Both precisions passed `test-session` on CPU and CUDA. Windows ROCm and Vulkan remain untested.

### TOPIQ-NR

Linux (WSL2), `02_Office.jpg` (900 × 598), 10 threads, CPU fallback off. Medians exclude one warm-up. CPU used five runs and CUDA used 15. Values are F32 / F16. RSS covers the CLI process. Device peaks include concurrent GPU tests.

| Backend               |       Median (ms) | Session weights (bytes) | Workspace (MiB) |  Peak RSS (KiB) | Device peak (MiB) |
| --------------------- | ----------------: | ----------------------: | --------------: | --------------: | ----------------: |
| Ryzen AI MAX+ 395 CPU | 5030.79 / 7043.79 |    176598672 / 88525968 | 400.48 / 252.66 | 600064 / 665160 |                 — |
| RTX 5090 CUDA         |     19.98 / 23.62 |    176471552 / 88398848 | 400.48 / 252.66 | 786324 / 705588 |       5552 / 3052 |

F32 is recommended for its lower median latency on both devices. F16 saves 84.0 MiB in the file and session weights and 147.8 MiB of workspace. Session checks passed on both backends and precisions. ROCm, Vulkan and Metal are untested.

The [PyTorch comparison](testing.md#topiq-nr) used 15 images from the office photo. Maximum absolute errors were 0.00000038 / 0.000622 on CPU and 0.001180 / 0.000564 on CUDA. All four configurations matched the reference ranking. The set included the original, 256 × 192 and 1 × 97 crops of the resized image, and the following 12 inputs.

| Input                                              |            PyTorch score |
| -------------------------------------------------- | -----------------------: |
| Pillow resize to 321 × 213                         |                   0.6643 |
| Gaussian blur radius 1 / 2 / 4                     | 0.2312 / 0.1347 / 0.0940 |
| Gaussian noise σ 8 / 16 / 32 (RGB8, NumPy seed 42) | 0.3733 / 0.2956 / 0.2239 |
| JPEG quality 70 / 30 / 10                          | 0.5480 / 0.4009 / 0.2910 |
| σ 16, then NAFNet SIDD-width32 F16                 |                   0.2957 |
| σ 16, then Real-ESRGAN x2plus F16 (642 × 426)      |                   0.5724 |

The NAFNet score change was smaller than the maximum F16 error. Upscaling also changes the resolution evaluated by TOPIQ-NR.

A separate 17 × 33 uniform gray input (RGB 120) exceeded the 0.002 comparison tolerance on CUDA F32. PyTorch scored 0.335989, CPU F32 0.335989, CUDA F32 0.332700 and CUDA F16 0.335734. Disabling cuBLAS TF32 did not change the CUDA F32 score on this input.

### SwinIR

[SwinIR-M colorCAR](models/swinir.md) on Linux (WSL2), Ryzen AI MAX+ 395 (AVX-512 build) and RTX 5090, 10 threads, CPU fallback off. MoGe `02_Office.jpg` resized to 127 × 91 with OpenCV INTER_AREA. Medians exclude one warm-up, with three runs on CPU and eleven on CUDA (21 for the JPEG20 and JPEG40 repeats). Other tests ran concurrently. RSS is the CLI process peak and VRAM is device-wide. Pairs are F32 / F16.

| Quality |          CPU ms |       CUDA ms | CPU peak RSS (KiB) | CUDA peak RSS (KiB) | Peak VRAM (MiB) |
| ------: | --------------: | ------------: | -----------------: | ------------------: | --------------: |
|      10 | 3286.2 / 2375.1 | 28.48 / 28.78 |    186620 / 205876 |     590172 / 596692 |     3441 / 3379 |
|      20 | 3688.4 / 2563.6 | 27.84 / 28.46 |    186476 / 205940 |     589300 / 596764 |     1606 / 2159 |
|      30 | 3557.6 / 2568.5 | 27.79 / 29.91 |    186472 / 206004 |     589740 / 596088 |     1646 / 1624 |
|      40 | 3345.3 / 2355.6 | 26.75 / 30.89 |    186452 / 205924 |     590368 / 598104 |     2141 / 2039 |

Session weights were 45.9 / 24.1 MiB on CPU and 45.7 / 24.0 MiB on CUDA. Workspace was 120.6 / 80.9 MiB on both. The last two residual convolutions divide the input by 1024 and restore the scale before adding bias. Matrix products request F32 accumulation.

At 513 × 385 (same photo, JPEG quality 20), CUDA JPEG20 took 377.2 / 390.7 ms over five runs after warm-up. Workspace was 1879.2 / 1259.9 MiB. Peak RSS was 608384 / 615092 KiB and device peak was 3441 / 4053 MiB.

**F16 is recommended for all four checkpoints.** It reduced the CPU median by 28–31%, saved 21.7 MiB per file (45.7 / 24.0 MiB) and cut workspace by 619 MiB at 513 × 385. CUDA timings varied under load. F32 gave the closest match to PyTorch.

[PyTorch comparison](testing.md#swinir) on the CPU baseline build and CUDA. Maximum RGB8 mean absolute error over the two inputs per quality. Window error takes the larger MAE on the last row or column of each 7 × 7 window. Maximum absolute channel error was 1 across all runs.

| Quality |           CPU MAE |    CPU window MAE |          CUDA MAE |   CUDA window MAE |
| ------: | ----------------: | ----------------: | ----------------: | ----------------: |
|      10 | 0.00000 / 0.01128 | 0.00000 / 0.01393 | 0.00663 / 0.01185 | 0.00753 / 0.01526 |
|      20 | 0.00003 / 0.00998 | 0.00020 / 0.01050 | 0.00557 / 0.01090 | 0.00651 / 0.01151 |
|      30 | 0.00000 / 0.00828 | 0.00000 / 0.00936 | 0.00436 / 0.00854 | 0.00407 / 0.00949 |
|      40 | 0.00000 / 0.00958 | 0.00000 / 0.01211 | 0.00384 / 0.00981 | 0.00387 / 0.01070 |

Restoration against the resized image before JPEG compression, CUDA F32. Each triple is **decoded JPEG / SwinIR / NAFNet SIDD width32**. PSNR and SSIM use RGB. Block error is the MAE of horizontal and vertical grayscale differences across JPEG 8 × 8 boundaries. Line error is the MAE of grayscale contrast to the mean of two opposite neighbors, measured where the original contrast magnitude is at least 30 and the neighbors differ by at most 10. Both errors use 8-bit levels.

| Input        | Quality |             PSNR (dB) |                  SSIM |           Block error |            Line error |
| ------------ | ------: | --------------------: | --------------------: | --------------------: | --------------------: |
| `02_Office`  |      10 | 22.22 / 23.66 / 22.19 | 0.759 / 0.819 / 0.763 |  15.56 / 8.24 / 10.68 | 34.52 / 33.41 / 39.01 |
| `02_Office`  |      20 | 24.03 / 25.85 / 23.47 | 0.833 / 0.886 / 0.822 |   11.47 / 6.40 / 8.52 | 25.05 / 22.61 / 33.23 |
| `02_Office`  |      30 | 25.14 / 27.29 / 24.21 | 0.867 / 0.915 / 0.850 |    9.62 / 5.26 / 7.74 | 19.31 / 18.03 / 29.38 |
| `02_Office`  |      40 | 25.81 / 28.05 / 24.46 | 0.886 / 0.930 / 0.861 |    8.90 / 4.72 / 7.39 | 15.94 / 15.18 / 27.36 |
| `08_CatGirl` |      10 | 22.02 / 23.70 / 22.06 | 0.785 / 0.840 / 0.781 | 17.62 / 10.07 / 12.90 | 38.02 / 38.15 / 42.67 |
| `08_CatGirl` |      20 | 23.75 / 25.83 / 23.17 | 0.848 / 0.897 / 0.830 |  13.61 / 8.04 / 10.88 | 32.13 / 29.72 / 39.06 |
| `08_CatGirl` |      30 | 24.81 / 27.36 / 24.13 | 0.875 / 0.927 / 0.862 |   11.29 / 6.70 / 9.45 | 27.60 / 25.43 / 35.96 |
| `08_CatGirl` |      40 | 25.43 / 28.06 / 24.36 | 0.892 / 0.937 / 0.872 |   10.42 / 6.16 / 9.38 | 25.04 / 22.08 / 34.21 |

SwinIR improved PSNR, SSIM and block error in all eight cases. Line error improved in seven cases and increased slightly on the quality 10 illustration. Session checks passed for JPEG20 on Linux CPU and CUDA in both precisions. Additional JPEG20 CPU checks at 2 × 2, 2 × 8, 12 × 2, 4 × 3, 6 × 7, 8 × 7, 14 × 13, 14 × 14, 15 × 15, 9 × 28 and 27 × 17 matched PyTorch within one level. The 1 × 1 smoke test checked shape only.

Windows, JPEG20, same 127 × 91 input, C API, 10 threads, CPU fallback off, three runs after one warm-up. MAE compares RGB8 with Linux CPU F32. Metal was untested.

| Device               |     Median (ms) | Weights (MiB) | Workspace (MiB) |             MAE |
| -------------------- | --------------: | ------------: | --------------: | --------------: |
| ROCm, Radeon 8060S   | 212.43 / 211.74 |   45.7 / 24.0 |    120.6 / 80.9 | 0.0000 / 0.0101 |
| Vulkan, Radeon 8060S | 112.33 / 105.72 |   45.7 / 24.0 |    120.6 / 80.9 | 0.0115 / 0.0115 |
| Vulkan, RTX 5090     |   25.07 / 24.11 |   45.7 / 24.0 |    120.6 / 80.9 | 0.0121 / 0.0121 |

### DDColor Tiny

Linux (WSL2), 10 threads, CPU fallback off. Grayscale portrait (`Audrey Hepburn.jpg`, 915 × 1210), 512 × 512 model input. Medians exclude one warm-up. The CPU benchmark used three runs, CUDA used ten. A separate CPU session test ran concurrently. Peak RSS covers the CLI process. Device peaks include other GPU users. Values are F32 / F16.

| Backend               |       Median (ms) | Session weights (bytes) | Workspace (MiB) |  Peak RSS (KiB) | Device peak (MiB) |
| --------------------- | ----------------: | ----------------------: | --------------: | --------------: | ----------------: |
| Ryzen AI MAX+ 395 CPU | 6791.49 / 8714.01 |   220193840 / 110565488 | 571.20 / 562.29 | 836160 / 922284 |                 — |
| RTX 5090 CUDA         |     80.71 / 83.18 |   220020992 / 110392832 | 571.20 / 562.29 | 869180 / 821704 |     27371 / 27395 |

[PyTorch comparisons](testing.md#ddcolor-tiny) used two DDColor test photos, MoGe's mountain photo and a separate white-on-black Anyline output from `08_CatGirl.png`. Edge error measures chroma differences from PyTorch near input edges. Lightness change compares the RGB8 result with the grayscale input.

| Input              |   CPU mean ΔE76 |  CUDA mean ΔE76 | CUDA F16 mean absolute L\* change | CUDA F16 edge error |
| ------------------ | --------------: | --------------: | --------------------------------: | ------------------: |
| Audrey Hepburn     | 0.0024 / 0.0326 | 0.0341 / 0.0428 |                            0.1190 |              0.0593 |
| 05_Mountain        | 0.0004 / 0.0106 | 0.0227 / 0.0330 |                            0.1214 |              0.0391 |
| Detroit circa 1915 | 0.0004 / 0.0471 | 0.0487 / 0.0580 |                            0.1156 |              0.0516 |
| Anime line art     | 0.0003 / 0.0025 | 0.0092 / 0.0041 |                            0.0143 |              0.0075 |

The line art stayed nearly monochrome (mean Lab chroma 0.22 on CUDA F16, compared with 5.21–11.38 for photos). Across all cases the 99th percentile ΔE76 was below 0.77. GRAY8 and equivalent RGB8 inputs produced byte-identical outputs in both precisions on CPU and CUDA.

Recommended GGUF is F16 (105.3 MiB, F32 209.9 MiB). It halves the weight size and keeps mean ΔE76 below 0.06 on these inputs. F32 was faster on both backends. ROCm, Vulkan and Metal were untested.

### RTMPose-m

One full-frame box on the 280 × 158 JPEG from [DWPose-L](#dwpose-l), 10 threads, CPU fallback off, including rendering. Values are F32 / F16. Medians exclude one warm-up and cover seven CPU runs, 30 CUDA runs or three Windows C API runs.

| Platform | Backend               |     Median (ms) | Session weights (bytes) |  Workspace (bytes) |
| -------- | --------------------- | --------------: | ----------------------: | -----------------: |
| WSL2     | Ryzen AI MAX+ 395 CPU | 155.57 / 207.93 |     71815440 / 35960528 | 12976128 / 7667712 |
| WSL2     | RTX 5090 CUDA         |     6.64 / 6.13 |     71766912 / 35912192 | 12976128 / 7667712 |
| Windows  | Radeon 8060S ROCm     |     6.78 / 8.96 |     71766912 / 35912192 | 12976128 / 7667712 |
| Windows  | Radeon 8060S Vulkan   |     4.60 / 3.70 |     71765692 / 35910764 | 12976128 / 7667712 |
| Windows  | RTX 5090 Vulkan       |     2.83 / 2.60 |     71765728 / 35910800 | 12976128 / 7667712 |

Peak CLI RSS was 92468 / 62528 KiB on CPU and 693396 / 665548 KiB on CUDA. Device-wide CUDA peak was 28590 / 28525 MiB including unrelated allocations. A repeat at 31784 / 31700 MiB gave CUDA medians of 4.10 / 80.97 ms. CUDA latency was too variable to rank precisions. Both precisions passed session checks on all five configurations. Metal was untested.

The [PyTorch comparison](testing.md#rtmpose-m) used OpenCV 4.12. The largest absolute difference between PyTorch and the official ONNX SimCC outputs was 0.00000334. Linux used both the full frame and [56, 0, 224, 158] with 232 visible points, including 136 face and 58 hand points. Windows used the full frame with 99 visible points. Coordinate MAE uses reference scores above 0.3. Score error includes all points.

| Backend             |  Coordinate MAE (px) | Maximum absolute score error |
| ------------------- | -------------------: | ---------------------------: |
| CPU                 | 0.00000090 / 0.01925 |        0.00000137 / 0.003934 |
| CUDA                |    0.00629 / 0.01925 |          0.005416 / 0.003973 |
| Radeon 8060S ROCm   | 0.00000203 / 0.03683 |        0.00000089 / 0.003672 |
| Radeon 8060S Vulkan |    0.04143 / 0.03683 |          0.003539 / 0.003981 |
| RTX 5090 Vulkan     |    0.03683 / 0.03683 |          0.003771 / 0.003883 |

CUDA face MAE was 0.00335 / 0.01206 px and hand MAE was 0.01729 / 0.04086 px. F32 is recommended for lower coordinate error on CPU and CUDA and lower latency on CPU and ROCm. F16 reduces the file from 68.5 to 34.3 MiB and saves 5.1 MiB of workspace.

### RTMW-L

Linux (WSL2), 10 threads, CPU fallback off. One full-image box on the same 280 × 158 JPEG as [DWPose-L](#dwpose-l). Median of three CPU or 30 CUDA runs after one warm-up, including rendering. Values are F32 / F16. RSS covers the CLI process and device peak covers the entire GPU.

| Backend               |       Median (ms) | Session weights (bytes) |   Workspace (bytes) |  Peak RSS (KiB) | Device peak (MiB) |
| --------------------- | ----------------: | ----------------------: | ------------------: | --------------: | ----------------: |
| Ryzen AI MAX+ 395 CPU | 1127.48 / 1495.24 |   229379472 / 114808656 | 68307712 / 35793664 | 301552 / 221408 |                 — |
| RTX 5090 CUDA         |      9.35 / 10.24 |   229285376 / 114714624 | 68307712 / 35793664 | 849260 / 744448 |       1278 / 1189 |

The [PyTorch comparison](testing.md#rtmw-l) used OpenCV 4.12, the full frame and the box [56, 0, 224, 158]. All 266 reference scores exceeded 0.3.

| Backend | Coordinate MAE (px) | Maximum coordinate error (px) | Maximum absolute score error |
| ------- | ------------------: | ----------------------------: | ---------------------------: |
| CPU     | 0.0000024 / 0.00457 |              0.000007 / 0.608 |        0.00000066 / 0.000745 |
| CUDA    |   0.00845 / 0.00389 |                 0.608 / 0.608 |          0.002497 / 0.000814 |

Recommended GGUF is F32 (218.7 MiB, F16 109.4 MiB). F32 was faster on both backends and had lower CPU coordinate error. F16 reduces workspace from 65.1 to 34.1 MiB. Both precisions passed `test-session` on CPU and CUDA. ROCm, Vulkan and Metal remain untested.

### DWPose-L

Linux (WSL2), 10 threads, CPU fallback off. One full-image box on a 280 × 158 JPEG from SAM 2's `05_default_juggle.mp4`. Median of three CPU or 30 CUDA runs after one warm-up, including rendering. Values are F32 / F16. RSS covers the process and device peak covers the entire GPU.

| Backend               |     Median (ms) | Session weights (bytes) |   Workspace (bytes) |  Peak RSS (KiB) | Device peak (MiB) |
| --------------------- | --------------: | ----------------------: | ------------------: | --------------: | ----------------: |
| Ryzen AI MAX+ 395 CPU | 731.36 / 867.75 |    134428592 / 67290480 | 38928384 / 25823232 | 179788 / 132420 |                 — |
| RTX 5090 CUDA         |     6.90 / 7.98 |    134365952 / 67227904 | 38928384 / 25823232 | 756724 / 708224 |       1160 / 1184 |

The [PyTorch comparison](testing.md#dwpose-l) used OpenCV 4.12, the full frame and the box [56, 0, 224, 158]. All 266 reference scores exceeded 0.3.

| Backend | Coordinate MAE (px) | Maximum coordinate error (px) | Maximum absolute score error |
| ------- | ------------------: | ----------------------------: | ---------------------------: |
| CPU     | 0.0000024 / 0.00434 |              0.000007 / 0.608 |         0.0000011 / 0.001562 |
| CUDA    |   0.01051 / 0.00960 |                 0.608 / 0.608 |          0.004110 / 0.001630 |

Recommended GGUF is F32 (128.2 MiB, F16 64.1 MiB). F32 was faster on both backends and had lower CPU coordinate error. F16 reduces workspace from 37.1 to 24.6 MiB. Both precisions passed `test-session` on CPU and CUDA. ROCm, Vulkan and Metal remain untested.

### MediaPipe Face Landmarker

Linux (WSL2), 512 × 512 scikit-image astronaut PNG, one face, 10 threads, CPU fallback off. F32 / F16 medians from two 30-run batches, each excluding one warm-up. Memory figures are from the first batch. RSS covers the CLI process and device peak covers the entire GPU.

| Backend           | Median ms     | Repeat ms     | Session weights MiB | Workspace MiB | Peak RSS MiB  | Device peak MiB |
| ----------------- | ------------- | ------------- | ------------------- | ------------- | ------------- | --------------- |
| Ryzen AI MAX+ 395 | 20.27 / 28.52 | 20.41 / 26.67 | 6.83 / 3.52         | 3.19 / 3.00   | 21.1 / 18.8   | —               |
| RTX 5090 CUDA     | 10.65 / 10.43 | 10.57 / 11.15 | 6.69 / 3.38         | 3.19 / 3.00   | 677.2 / 700.6 | 1284 / 1282     |

Maximum absolute errors across the [reference cases](testing.md#mediapipe-face-landmarker) were 0.000083 / 0.000099 for normalized xyz and 0.00144 / 0.00220 for blendshapes on CPU, 0.000256 / 0.000104 and 0.00360 / 0.00231 on CUDA. ROCm, Vulkan and Metal are untested.

F32 is recommended. It was faster on CPU and CUDA timings overlapped. F16 saves 3.31 MiB on disk (6.71 to 3.40 MiB), 3.31 MiB in session weights and 0.19 MiB in workspace.

### YuNet

Linux (WSL2), 10 threads, CPU fallback off, threshold 0.9. Median of 10 CLI benchmark runs after one warm-up. Inputs are scikit-image's astronaut (512 × 512) and the Office photo (900 × 598). Values are F32 / F16. Peak RSS covers the process. Device peaks include other GPU users.

| Backend               | Input     |    Median (ms) | Session weights (bytes) | Workspace (MiB) |  Peak RSS (KiB) | Device peak (MiB) |
| --------------------- | --------- | -------------: | ----------------------: | --------------: | --------------: | ----------------: |
| Ryzen AI MAX+ 395 CPU | Astronaut |  44.71 / 60.20 |         252656 / 149520 |   13.75 / 10.38 |   27200 / 30732 |                 — |
| Ryzen AI MAX+ 395 CPU | Office    | 88.61 / 109.60 |         252656 / 149520 |   29.59 / 22.33 |   49136 / 56108 |                 — |
| RTX 5090 CUDA         | Astronaut |    4.23 / 4.31 |         216576 / 113792 |   13.75 / 10.38 | 537388 / 573140 |     28037 / 27372 |
| RTX 5090 CUDA         | Office    |    6.32 / 5.96 |         216576 / 113792 |   29.59 / 22.33 | 529156 / 601628 |     27378 / 27380 |

All 11 [comparison cases](testing.md#yunet) matched OpenCV 5.1.0 face counts, including zero, one and two faces. At threshold 0.9 both detectors found the full portrait and the left-edge crop at original and half size. Both missed the quarter-size faces (128 × 128 and 79 × 83 inputs) and recovered them at 0.5.

| Backend |       Minimum box IoU | Maximum landmark distance (px) | Maximum absolute score error |
| ------- | --------------------: | -----------------------------: | ---------------------------: |
| CPU     | 0.9999999 / 0.9995263 |            0.000022 / 0.037883 |        0.0000001 / 0.0000525 |
| CUDA    | 0.9990774 / 0.9994226 |            0.021005 / 0.036069 |        0.0002643 / 0.0000860 |

Recommended GGUF: F32 (221,760 bytes). F16 (118,624 bytes) used less workspace. F32 had lower CPU errors and latency on both inputs. ROCm, Vulkan and Metal were untested.

### RF-DETR Nano

Office photo (900 × 598 RGB8), 384 × 384 model input, threshold 0.5, 10 threads, CPU fallback off. Median of three `imaging_session_run` calls after one warm-up. Linux (WSL2) used the CLI, Windows used the C API. All rows show F32 / F16. Session workspace was 17.0 MiB in both precisions on every backend.

| Platform | Device, backend                     |      Median (ms) | Weights (MiB) | Peak RSS (MiB) | Device peak (MiB) |
| -------- | ----------------------------------- | ---------------: | ------------: | -------------: | ----------------: |
| Linux    | Ryzen AI MAX+ 395, CPU without AVX  | 991.56 / 1292.00 |  102.6 / 52.1 |       132 / 84 |                 — |
| Linux    | Ryzen AI MAX+ 395, CPU with AVX-512 |  154.61 / 134.76 |  102.6 / 52.1 |       133 / 85 |                 — |
| Linux    | RTX 5090, CUDA                      |    11.19 / 14.18 |  102.5 / 52.0 |      666 / 704 |         779 / 729 |
| Windows  | Radeon 8060S, ROCm                  |    22.85 / 18.74 |  102.5 / 52.0 |              — |                 — |
| Windows  | Radeon 8060S, Vulkan                |    17.89 / 16.15 |  102.5 / 52.0 |              — |                 — |
| Windows  | RTX 5090, Vulkan                    |    16.96 / 13.87 |  102.5 / 52.0 |              — |                 — |

Peak RSS covers the CLI process. Device peak covers the entire RTX 5090 during the CUDA run. Windows measurements cover session weights and workspace only. Both precisions passed `test-session` on CPU, CUDA, ROCm and both Vulkan devices. Metal remains untested.

The [PyTorch comparison](testing.md#rf-detr-nano) found two chairs in the office and one person touching the image edges in a 255 × 210 photo. Counts and class IDs matched on CPU and CUDA. Maximum absolute score errors were 0.000001 / 0.002180 on CPU and 0.001783 / 0.005532 on CUDA. All integer box edges matched except one 1 px difference on CUDA F16.

On CUDA F16 a black 311 × 207 image returned zero detections. SAM ViT-B produced separate masks for the chairs (14,605 and 11,936 foreground pixels) and the person (9,801). Reusing one SAM session through the C API reproduced both CLI chair masks byte for byte.

#### ByteTrack

First 16 frames of [palace.mp4](https://github.com/FoundationVision/ByteTrack/blob/d1bf0191adff59bc8fcfeaa0b33d3d1642552a99/videos/palace.mp4), 640 × 360 RGB8, one frame per update, detector threshold 0.1. Linux (WSL2), four threads, CPU fallback off. One C API pass from the first inference through tracking, excluding decode and file I/O. FPS includes first-frame latency. F32 / F16.

| Device, backend                    | First frame (s) |         FPS | Peak process RSS (MiB) |
| ---------------------------------- | --------------: | ----------: | ---------------------: |
| Ryzen AI MAX+ 395, CPU without AVX |     2.61 / 2.89 | 0.38 / 0.31 |               131 / 83 |
| RTX 5090, CUDA                     |   11.94 / 15.27 | 1.31 / 1.03 |              663 / 678 |

Per-class IDs and boxes matched upstream ByteTrack on the same detections (176 / 177 outputs per backend). [Synthetic sequences](testing.md#bytetrack) matched on all 78 frames. Tracking on ROCm, Vulkan and Metal remains untested.
