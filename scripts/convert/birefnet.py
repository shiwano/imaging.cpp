import argparse
from pathlib import Path

import torch
from gguf_writer import save_gguf
from safetensors.torch import load_file


def convert(state):
    dim = state["bb.patch_embed.proj.weight"].shape[0]
    if dim not in (96, 192) or "decoder.decoder_block4.conv_in.weight" not in state:
        raise ValueError("Expected BiRefNet or BiRefNet_lite")
    area = 49 if dim == 96 else 144
    output = {}
    for key, value in state.items():
        if key.startswith(
            ("cls_head.", "decoder.conv_ms_spvn_", "decoder.gdt_convs_pred_")
        ):
            continue
        if key.endswith(
            (
                "relative_position_index",
                "num_batches_tracked",
                "running_mean",
                "running_var",
            )
        ):
            continue
        if key.endswith("relative_position_bias_table"):
            prefix = key.removesuffix("relative_position_bias_table")
            index = state[prefix + "relative_position_index"]
            if index.shape != (area, area):
                raise ValueError("Invalid Swin window")
            output[prefix + "bias"] = value[index.long()].permute(2, 0, 1).contiguous()
            continue
        prefix, field = key.rsplit(".", 1)
        if prefix + ".running_mean" in state:
            scale = state[prefix + ".weight"].float() / torch.sqrt(
                state[prefix + ".running_var"].float() + 1e-5
            )
            value = (
                scale
                if field == "weight"
                else value.float() - scale * state[prefix + ".running_mean"].float()
            )
        if key.endswith(".regular_conv.weight"):
            value = value.permute(0, 2, 3, 1).flatten(1)
        name = (
            key.removeprefix("decoder.")
            .replace("squeeze_module.0", "sq")
            .replace("decoder_block", "dec")
        )
        name = name.replace(".dec_att.", ".att.").replace(".atrous_conv.", ".")
        name = name.replace(".aspp_deforms.", ".branch.").replace(
            ".global_avg_pool.", ".gap."
        )
        output[name] = value
    return output, "birefnet-lite" if dim == 96 else "birefnet"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    parser.add_argument(
        "--matting", action="store_true", help="Use BiRefNet-matting alpha rounding"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    state, arch = convert(load_file(args.checkpoint))
    if args.matting:
        if arch != "birefnet":
            parser.error("--matting requires a Swin-L checkpoint")
        arch = "birefnet-matting"
    save_gguf(args.output, state, arch, args.f16)


if __name__ == "__main__":
    main()
