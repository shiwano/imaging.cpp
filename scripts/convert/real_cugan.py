import argparse
import hashlib
import io
from pathlib import Path

import torch
from gguf_writer import save_gguf

conservative = {
    "6cfe3b23687915d08ba96010f25198d9cfe8a683aa4131f1acf7eaa58ee1de93": 2,
    "a8c8185def699b0883662a02df0ef2e6db3b0275170b6cc0d28089b64b273427": 4,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--f16", action="store_true")
    args = parser.parse_args()
    data = args.checkpoint.read_bytes()
    scale = conservative.get(hashlib.sha256(data).hexdigest())
    if not scale:
        parser.error("Expected conservative 2x or 4x from updated_weights.zip")
    state = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
    for name in ("unet1.conv2_up", "unet1.conv_bottom", "unet2.conv3_up", "unet2.conv4_up"):
        # Express stride-2 transposed convolutions as convolution + PixelShuffle.
        weight = state[name + ".weight"]
        inputs, outputs, size, _ = weight.shape
        k = size // 2
        weight = weight.reshape(inputs, outputs, k, 2, k, 2)
        weight = weight.permute(1, 3, 5, 0, 2, 4).flip(-2, -1)
        state[name + ".weight"] = weight.reshape(outputs * 4, inputs, k, k)
        state[name + ".bias"] = state[name + ".bias"].repeat_interleave(4)
    save_gguf(args.output, state, f"real-cugan-x{scale}-conservative", args.f16)


if __name__ == "__main__":
    main()
