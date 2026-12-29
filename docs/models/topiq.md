# TOPIQ-NR

[TOPIQ-NR](https://arxiv.org/abs/2308.03060) predicts perceptual image quality from one image. The KonIQ checkpoint uses CFANet with a ResNet-50 backbone.

## Quick start

Save [topiq-nr-f32.gguf](https://huggingface.co/shiwano/topiq-gguf/resolve/main/topiq-nr-f32.gguf) (168.3 MiB, [recommended](../backends.md#topiq-nr)) under `models/`. The [weights](https://huggingface.co/chaofengc/IQA-PyTorch-Weights) are for **non-commercial use** under [CC BY-NC-SA 4.0](../../licenses/CC-BY-NC-SA-4.0.txt).

```sh
build/cpu/imaging-cli -m models/topiq-nr-f32.gguf -i photo.jpg -o output/quality
```

## Output

`image.quality` returns `score`, a float32 vector of length one. The CLI writes `score.npy`. Higher values indicate better predicted quality. Scores are typically around 0 to 1 and are not clipped. Changing image resolution can change the score.

The model uses the full input without resizing or cropping. GRAY8 is replicated across channels and RGBA8 alpha is ignored. RGB in [0, 1] is normalized with means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225). The regression head receives the mean of the final attention tokens.

Working memory grows with resolution. The session returns `IMAGING_ERR_INVALID_ARGUMENT` if an intermediate exceeds 2,147,483,647 elements, including the four attention heads.

## Conversion

Download [cfanet_nr_koniq_res50-9a73138b.pth](https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/f480f1d8f73dfa374670097cb4098d4a13704165/cfanet_nr_koniq_res50-9a73138b.pth). Run with PyTorch and NumPy.

```sh
python scripts/convert/topiq.py cfanet_nr_koniq_res50-9a73138b.pth topiq-nr-f32.gguf
python scripts/convert/topiq.py cfanet_nr_koniq_res50-9a73138b.pth topiq-nr-f16.gguf --f16
```
