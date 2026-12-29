# FastDVDnet

[FastDVDnet](https://github.com/m-tassano/fastdvdnet) denoises one RGB8 shot with the clipped Gaussian noise checkpoint.

## Quick start

Save [fastdvdnet-f32.gguf](https://huggingface.co/shiwano/fastdvdnet-gguf/resolve/main/fastdvdnet-f32.gguf) under `models/`. Put ffmpeg and ffprobe on PATH.

```sh
build/cpu/imaging-cli -m models/fastdvdnet-f32.gguf -i shot.mkv --noise-sigma 25 -o output/shot
```

`--noise-sigma` is the standard deviation before clipping in 8-bit channel units (integer 5–55, default 30). The network receives RGB and sigma divided by 255.

## Output

`frame-0.png` through `frame-(N-1).png` are RGB8 at the original resolution. The CLI holds the full input and output in memory. Split at shot boundaries before inference.

Each output uses the center of five consecutive frames. Reflection excludes the endpoint and repeats as needed. The first window is 2, 1, 0, 1, 2 for three or more frames and 0, 1, 0, 1, 0 for two. A single frame fills all five positions.

The runtime reflects the right and bottom edges to multiples of four. Axes longer than 544 pixels use overlapping 544-pixel tiles with at least 80 pixels of context at interior edges. Output is cropped and rounded to RGB8.

## Convert weights

Download [model_clipped_noise.pth](https://github.com/m-tassano/fastdvdnet/blob/c8fdf6182a0340e89dd18f5df25b47337cbede6f/model_clipped_noise.pth). Use PyTorch and NumPy.

```sh
python scripts/convert/fastdvdnet.py model_clipped_noise.pth fastdvdnet-f32.gguf
python scripts/convert/fastdvdnet.py model_clipped_noise.pth fastdvdnet-f16.gguf --f16
```

The [upstream MIT license](../../licenses/FastDVDnet.txt) covers the code. The repository lists no separate terms for the checkpoint or explicit permission to redistribute converted weights.
