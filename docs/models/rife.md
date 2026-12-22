# RIFE 4.26

[Practical-RIFE](https://github.com/hzwer/Practical-RIFE) interpolates a pair of RGB8 frames. The GGUF architecture is `rife-4.26`.

## Quick start

Save [rife-f32.gguf](https://huggingface.co/shiwano/rife-gguf/resolve/main/rife-f32.gguf) (recommended) or [rife-f16.gguf](https://huggingface.co/shiwano/rife-gguf/resolve/main/rife-f16.gguf) (smaller file and workspace) under `models/`.

```sh
build/cpu/imaging-cli -m models/rife-f32.gguf -i first.png --next second.png -o output/pair
build/cpu/imaging-cli -m models/rife-f32.gguf -i input.mp4 -o output/video
```

## Output

For two images of equal dimensions, `image.png` is the midpoint. The [C API](../api.md#inputs-and-tasks) returns the same RGB8 pixels as `image`.

Video input requires `ffmpeg` and `ffprobe` on PATH and a constant frame rate. The CLI writes the first video stream to `video.avi` (lossless FFV1, no audio). For N frames at F fps, the output has 2N frames at 2F fps. Frame i has PTS i/(2F) seconds. Even indices retain the source frames. Odd indices contain midpoints, with the final frame repeated once. Duration is N/F seconds.

Pass `--cut 42` to start a new shot at zero-based source frame 42. Output frames 82 and 83 both show source frame 41. Repeat the option for additional cuts. For [TransNet V2](transnetv2.md), use the start index of each subsequent shot.

## Inference

The 4.26 archive pairs `flownet.pkl` with `IFNet_HDv3.py` and `RIFE_HDv3.py`. Its network accepts a fractional timestep between 0 and 1. imaging.cpp uses 0.5 and scales 16, 8, 4, 2 and 1. Other checkpoint versions are unsupported.

Inputs are divided by 255 and zero-padded on the right and bottom to multiples of 128. Backward warp samples (x + flow_x, y + flow_y) in pixels with bilinear interpolation and border replication, equivalent to `grid_sample` with `align_corners=True`. Pyramid resizes use `align_corners=False`. The output is cropped to the input dimensions and rounded to the nearest RGB8 value.

| [Source archive](https://huggingface.co/hzwer/RIFE/tree/01fdc7e97404120c243c3ea7b427046e5dc7643e) | Reference network | Timestep |
| --- | --- | --- |
| RIFE_train_log | [IFNet.py](https://github.com/hzwer/ECCV2022-RIFE/blob/5d8adbdd40e12c2c8f91930eff838aebe561c086/model/IFNet.py) | Midpoint |
| RIFE_m_train_log | [IFNet_m.py](https://github.com/hzwer/ECCV2022-RIFE/blob/5d8adbdd40e12c2c8f91930eff838aebe561c086/model/IFNet_m.py) | Fractional |
| RIFEv3.6_HD_preview | Bundled IFNet_HDv3.py, three blocks | Midpoint |
| RIFEv4.26_0921 | Bundled IFNet_HDv3.py, five blocks | Fractional |

## Convert weights

Use Python with PyTorch and NumPy. From the imaging.cpp root, run the following commands.

```sh
curl -fLO https://huggingface.co/hzwer/RIFE/resolve/01fdc7e97404120c243c3ea7b427046e5dc7643e/RIFEv4.26_0921.zip
unzip RIFEv4.26_0921.zip
python scripts/convert/rife.py RIFEv4.26_0921/flownet.pkl rife-f32.gguf
python scripts/convert/rife.py RIFEv4.26_0921/flownet.pkl rife-f16.gguf --f16
```

The [source and linked weights](https://github.com/hzwer/Practical-RIFE/tree/bbfd2ea90910789a860ea3e2b32a240cd577b75e) use the [MIT License](../../licenses/Practical-RIFE.txt).
