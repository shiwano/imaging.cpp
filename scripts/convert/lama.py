import argparse
from pathlib import Path

import torch

if __package__:
    from .gguf_writer import save_gguf
else:
    from gguf_writer import save_gguf


def load_state(path):
    # Discard training metadata without importing or executing checkpoint classes.
    metadata = (
        "omegaconf.dictconfig.DictConfig",
        "omegaconf.nodes.AnyNode",
        "omegaconf.base.Metadata",
        "omegaconf.base.ContainerMetadata",
        "omegaconf.listconfig.ListConfig",
        "pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint",
        "typing.Any",
    )
    placeholders = [(type("Metadata", (), {}), name) for name in metadata]
    factory = (lambda *args: {}, "collections.defaultdict")
    with torch.serialization.safe_globals([*placeholders, factory, dict, list, int]):
        return torch.load(path, map_location="cpu", weights_only=True)["state_dict"]


def convert(state):
    out = {}

    def get(key):
        return state[f"generator.model.{key}"]

    def bn(key, name):
        scale = get(key + ".weight") / torch.sqrt(get(key + ".running_var") + 1e-5)
        out[name + ".scale"] = scale
        out[name + ".shift"] = get(key + ".bias") - get(key + ".running_mean") * scale

    for i in range(1, 5):
        name = f"encoder.{i}"
        out[name + ".weight"] = get(f"{i}.ffc.convl2l.weight")
        bn(f"{i}.bn_l", name)
    out["global.weight"] = get("4.ffc.convl2g.weight")
    bn("4.bn_g", "global")

    for i in range(18):
        for j in (1, 2):
            key = f"{i + 5}.conv{j}"
            name = f"blocks.{i}.{j}"
            for branch in ("l2l", "l2g", "g2l"):
                out[f"{name}.{branch}.weight"] = get(f"{key}.ffc.conv{branch}.weight")
            bn(key + ".bn_l", name + ".local")
            bn(key + ".bn_g", name + ".global")
            spectral = key + ".ffc.convg2g"
            for suffix, layer in (("conv1.0", "reduce"), ("fu.conv_layer", "fourier"), ("conv2", "expand")):
                out[f"{name}.{layer}.weight"] = get(f"{spectral}.{suffix}.weight").flatten(1)
            bn(spectral + ".conv1.1", name + ".reduce")
            bn(spectral + ".fu.bn", name + ".fourier")

    for i in range(3):
        key = 24 + i * 3
        name = f"decoder.{i}"
        weight = get(f"{key}.weight")
        cin, cout, _, _ = weight.shape
        # Group transposed convolution by the four output offsets of each input pixel.
        kernel = weight.new_zeros(2, 2, cout, cin, 2, 2)
        for y in range(3):
            for x in range(3):
                kernel[1 - y % 2, 1 - x % 2, :, :, int(y == 0), int(x == 0)] = weight[:, :, y, x].T
        out[name + ".weight"] = kernel.flatten(0, 2)
        out[name + ".bias"] = get(f"{key}.bias")
        bn(str(key + 1), name)
    out["rgb.weight"] = get("34.weight")
    out["rgb.bias"] = get("34.bias")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    state = load_state(args.checkpoint)
    save_gguf(args.output, convert(state), "big-lama", args.f16)


if __name__ == "__main__":
    main()
