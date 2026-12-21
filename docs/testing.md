# Testing and benchmarking

Run commands from the repository root. Configure the [build](building.md) with `-DIMAGING_BUILD_TESTS=ON`.

## CTest

```sh
ctest --test-dir build/cpu --output-on-failure
ctest --test-dir build/cuda --output-on-failure
```

Run the command for the build you configured. CTest needs no downloaded checkpoints. On Linux with the CLI enabled, it compares synthetic MoGe, Depth Anything, and Real-ESRGAN weights against PyTorch. CUDA builds also exercise the GPU.

## Session checks

`test-session MODEL.gguf [backend [device]]` exercises the C API with real weights without Python or the CLI. It checks progress, cancellation, retry, and byte equality of every output across repeated runs, a fresh session, and a full model reload. Real-ESRGAN also checks cancellation between tiles. MoGe-3 checks cancellation between refinement steps. It exits with 0 on success.

```sh
build/cpu/test-session models/depth-anything-v2-vits-f32.gguf cpu 0
```

See the [Windows](building.md#windows) and [macOS](building.md#macos--apple-silicon) instructions for platform-specific commands.

## Reference comparisons

Except for MoGe-3, use Python 3.14 and the [reference dependencies](../tests/requirements-reference.txt). The Python comparison and benchmark scripts look for models under `../ggen/models/`. Keep each checkpoint and its converted GGUF together. Use the architecture name followed by `-f32.gguf` or `-f16.gguf`. Pass `--f16` to compare half-precision weights.

| Guide                                          | Directory relative to `../ggen/models/`                                              |
| ---------------------------------------------- | ------------------------------------------------------------------------------------ |
| [MoGe-3](models/moge.md)                       | `huggingface.co/microsoft/moge-3-vitl/`                                              |
| [MoGe-2](models/moge.md)                       | `huggingface.co/microsoft/moge-2-vitl-normal/`                                       |
| [Depth Anything V2](models/depth_anything2.md) | `huggingface.co/depth-anything/Depth-Anything-V2-Small/`                             |
| [BEN2](models/ben2.md)                         | `huggingface.co/PramaLLC/BEN2/`                                                      |
| [BiRefNet](models/birefnet.md)                 | `huggingface.co/ZhengPeng7/BiRefNet/` and `huggingface.co/ZhengPeng7/BiRefNet_lite/` |
| [Real-ESRGAN](models/realesrgan.md)            | `github.com/xinntao/Real-ESRGAN/v0.2.5.0/`                                           |
| [SAM](models/sam.md)                           | `huggingface.co/facebook/sam-vit-base/`                                              |
| [LaMa](models/lama.md)                         | `huggingface.co/smartywu/big-lama/` with `big-lama/models/best.ckpt` inside          |
| [SigLIP 2](models/siglip.md)                   | `huggingface.co/google/siglip2-base-patch16-256/`                                    |

### MoGe and Depth Anything

Check out the [reference revisions](../THIRD_PARTY_NOTICES.md) of MoGe in `build/research/moge` and Depth-Anything-V2 in `build/research/da`. Pyright uses these directories and the Nix shell's `build/python-packages` link.

```sh
export PYTHONPATH="$PWD/build/research/moge:$PWD/build/research/da"
python tests/compare_moge.py input.png --cli build/cpu/imaging-cli --tokens 1200 --trace
python tests/compare_moge.py input.png --cli build/cuda/imaging-cli --backend cuda --depth-anything2
```

`--trace` compares preprocessing, encoder, and head outputs. It requires `test-trace` alongside the CLI. The comparison saves reference outputs, SHA-256 hashes, and settings under `tests/reference/`.

For MoGe-3, use a separate environment with CUDA-enabled PyTorch and the [upstream dependencies](https://github.com/microsoft/MoGe/blob/7ff472ddecc2f05fa2efc5396337b3e0de5f7247/pyproject.toml), including FlexGEMM. The reference uses CUDA for refinement even when testing the CPU backend. Use `--trace` only with `--refine-steps 0` for MoGe-3.

```sh
python tests/compare_moge.py input.png --moge-3 --cli build/cpu/imaging-cli --refine-steps 0 --trace
python tests/compare_moge.py input.png --moge-3 --cli build/cuda/imaging-cli --backend cuda
```

### Depth Anything 3

Check out the [reference revision](../THIRD_PARTY_NOTICES.md) under `build/research/da3`. Under `../ggen/models/huggingface.co/`, save `config.json` and `model.safetensors` in each of `depth-anything/DA3-SMALL/` and `depth-anything/DA3-BASE/`. Put the F32 and F16 GGUF files in `shiwano/depth-anything-gguf/`.

```sh
export PYTHONPATH="$PWD/build/research/da3/src"
python tests/compare_depth_anything3.py input.png --cli build/cpu/imaging-cli
python tests/compare_depth_anything3.py input.png --cli build/cuda/imaging-cli --backend cuda
```

### BEN2

Use the matching upstream `BEN2.py`. The comparison verifies its SHA-256 before execution.

```sh
mkdir -p build/research/matte/BEN2
curl -fsSL https://huggingface.co/PramaLLC/BEN2/resolve/e48a20765fb421d19dcdb0bf3cc61e802ca5ec8f/BEN2.py -o build/research/matte/BEN2/BEN2.py
python tests/compare_ben2.py input.png --cli build/cpu/imaging-cli --input-size 512
python tests/compare_ben2.py input.png --cli build/cuda/imaging-cli --backend cuda
```

### BiRefNet

Download `birefnet.py` and `BiRefNet_config.py` for each variant.

```sh
for model in BiRefNet_lite BiRefNet; do
  rev=2ae66b9b0d60c56f52edeb37328a1fa5e425bfcc
  if [ "$model" = BiRefNet ]; then rev=ee8863f3d5a45cee9a24359528309b5b8b8ced06; fi
  mkdir -p "build/research/matte/$model"
  for file in birefnet.py BiRefNet_config.py; do
    curl -fsSL "https://huggingface.co/ZhengPeng7/$model/resolve/$rev/$file" -o "build/research/matte/$model/$file"
  done
done
python tests/compare_birefnet.py input.png --cli build/cpu/imaging-cli
python tests/compare_birefnet.py input.png --cli build/cuda/imaging-cli --backend cuda --standard
```

### Real-ESRGAN

Compare tiled inference with untiled PyTorch output.

```sh
python tests/test_realesrgan.py build/cpu/imaging-cli cpu build/cpu/test-session --real
```

### SAM, LaMa, and SigLIP 2

Place `config.json` beside each SAM and SigLIP 2 checkpoint. For SigLIP 2, keep `tokenizer.json` and `tokenizer_config.json` beside the checkpoint and `test-trace` beside the CLI. The LaMa comparison uses the original checkpoint and PyTorch's `torch.fft`.

```sh
python tests/compare_vision.py input.png --cli build/cpu/imaging-cli
python tests/compare_vision.py input.png --cli build/cuda/imaging-cli --backend cuda --f16 --model sam
```

## Regression suite and benchmarks

Prepare all checkpoints and reference code above. The suite checks BEN2 with and without foreground refinement at 512 px, both BiRefNet variants at 1024 px, and Real-ESRGAN tile boundaries with a fixed random seed.

```sh
image=build/research/moge/example_images/02_Office.jpg
python tests/regression.py "$image" --backend cpu
python tests/regression.py "$image" --backend cuda --f16
python tests/benchmark.py "$image" --backend cuda --runs 10
```

On Linux, `benchmark.py` measures both F32 and F16. Use `--model ben2-base` to select a model. The script records [CLI timings](cli.md#benchmark), weight and workspace sizes, and samples process VmHWM every 20 ms. For CUDA it also samples total GPU 0 memory use with `nvidia-smi`.

See [backend results](backends.md) for measurements and comparison settings.

## CUDA memory after unload

Use a [shared library](building.md#shared-library-for-embedding) built with CUDA. Pass one or more GGUF paths in load order.

```sh
python tests/measure_vram.py build/shared/libimaging.so models/depth-anything-v2-vits-f32.gguf models/moge-2-vitl-normal-f32.gguf
```

The script retains the primary CUDA context on device 0 and takes a baseline before creating a session. It loads each GGUF twice in the same process, runs one 263 × 173 RGB8 input per load, then frees all imaging handles. It synchronizes the device before reading `cuMemGetInfo`. The script also samples `nvidia-smi` on GPU 0. Run it with the default CUDA device ordering and no other GPU workloads.

| Field                    | Measurement in MiB                                                               |
| ------------------------ | -------------------------------------------------------------------------------- |
| `startup_delta_mib`      | Device use after context initialization minus use before library load            |
| `active_delta_mib`       | Driver memory use after inference, relative to the initialized context           |
| `unloaded_delta_mib`     | Driver memory use after freeing all handles, relative to the initialized context |
| `smi_unloaded_delta_mib` | The same unload comparison using `nvidia-smi`                                    |
